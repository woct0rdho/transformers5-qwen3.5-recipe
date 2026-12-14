"""Correctness tests for the fused QSA layer chain (prep + attention + gate + Delta).

The reference is a pure-torch transcription of the module's own operations: `(1 + weight)` RMSNorm,
partial RoPE over the first 64 dims, dense causal GQA in FP32 with the right-padding `key_end`
bound, and the sigmoid gate. Thresholds sit slightly above the bf16 rounding floor because the
fused kernel does norm and RoPE in FP32 before the single bf16 store while the module casts the norm
output to bf16 before RoPE.
"""

import math

import pytest
import torch

from qwen4_exp_qsa_prep import qsa_prep_attention_autograd

_SEQUENCE = 2048
_HEAD_DIM = 256
_ROTARY = 64
_GROUP_SIZES = (8, 12)


def _inputs(batch: int, heads: int, key_end: int, seed: int = 7):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv_heads = 2
    q_proj = torch.randn(
        batch,
        _SEQUENCE,
        heads,
        2 * _HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    ) / math.sqrt(_HEAD_DIM)
    k_proj = torch.randn(
        batch,
        _SEQUENCE,
        kv_heads,
        _HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    ) / math.sqrt(_HEAD_DIM)
    v_proj = torch.randn(
        batch,
        _SEQUENCE,
        kv_heads,
        _HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    ) / math.sqrt(_HEAD_DIM)
    q_weight = torch.zeros(_HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k_weight = torch.zeros(_HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    theta = torch.randn(
        batch,
        _SEQUENCE,
        _ROTARY // 2,
        generator=generator,
        dtype=torch.float32,
        device="cuda",
    )
    cos = torch.cat([theta.cos(), theta.cos()], dim=-1).to(torch.bfloat16)
    sin = torch.cat([theta.sin(), theta.sin()], dim=-1).to(torch.bfloat16)
    ending = torch.full((batch,), key_end, dtype=torch.int32, device="cuda")
    return q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending


def _reference_chain(
    q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, key_end, eps=1e-6
):
    batch, sequence, heads, _ = q_proj.shape
    head_dim = _HEAD_DIM
    kv_heads = k_proj.shape[2]
    group = heads // kv_heads

    def norm_rope(x, weight):
        xf = x.float()
        normed = (
            xf
            * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            * (1.0 + weight.float())
        ).type_as(x)
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        half = _ROTARY // 2
        rot_lo = (
            normed[..., :half] * c[..., :half]
            - normed[..., half:_ROTARY] * s[..., :half]
        )
        rot_hi = (
            normed[..., half:_ROTARY] * c[..., half:_ROTARY]
            + normed[..., :half] * s[..., half:_ROTARY]
        )
        return torch.cat([rot_lo, rot_hi, normed[..., _ROTARY:]], dim=-1)

    query = norm_rope(q_proj[..., :head_dim], q_weight).transpose(1, 2).float()
    key = (
        norm_rope(k_proj, k_weight)
        .transpose(1, 2)
        .float()
        .repeat_interleave(group, dim=1)
    )
    value = v_proj.transpose(1, 2).float().repeat_interleave(group, dim=1)
    gate = q_proj[..., head_dim:].reshape(batch, sequence, heads * head_dim)
    positions = torch.arange(sequence, device=q_proj.device)
    causal = positions[None, :] <= positions[:, None]
    padding = positions[None, :] < key_end[:, None]
    visible = causal[None, None] & padding[:, None, None, :]
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~visible, float("-inf"))
    output = torch.matmul(torch.softmax(scores, dim=-1), value)
    gated = output.transpose(1, 2).reshape(batch, sequence, heads * head_dim)
    return gated * torch.sigmoid(gate.float())


def _relative_rmse(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.float().flatten()
    b = right.float().flatten()
    return float((a - b).norm() / (b.norm() + 1e-12))


def _relative_cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            left.float().flatten(), right.float().flatten(), dim=0
        )
    )


@pytest.mark.parametrize("group_size", _GROUP_SIZES)
@pytest.mark.parametrize("key_end", [2048, 1234])
def test_qsa_prep_chain_matches_reference(group_size: int, key_end: int) -> None:
    heads = group_size * 2
    q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending = _inputs(
        1, heads, key_end
    )
    inputs = [t.clone().requires_grad_(True) for t in (q_proj, k_proj, v_proj)]
    output = qsa_prep_attention_autograd(
        *inputs, q_weight, k_weight, cos, sin, ending, 1e-6
    )
    grad_output = torch.randn_like(output) / math.sqrt(_HEAD_DIM)
    if key_end < _SEQUENCE:
        grad_output[:, key_end:] = 0
    gradients = torch.autograd.grad(output, inputs, grad_output)

    reference_inputs = [
        t.clone().requires_grad_(True) for t in (q_proj, k_proj, v_proj)
    ]
    reference = _reference_chain(
        *reference_inputs, q_weight, k_weight, cos, sin, ending
    )
    reference_gradients = torch.autograd.grad(reference, reference_inputs, grad_output)

    valid = torch.arange(_SEQUENCE, device="cuda") < key_end
    assert _relative_rmse(output[:, valid], reference[:, valid]) <= 0.006
    assert _relative_cosine(output[:, valid], reference[:, valid]) >= 0.9999
    for name, got, want in zip(
        ("dQ/q_proj", "dK/k_proj", "dV/v_proj"), gradients, reference_gradients
    ):
        assert _relative_rmse(got, want) <= 0.01, name
        assert _relative_cosine(got, want) >= 0.9999, name
    if key_end < _SEQUENCE:
        padding = slice(key_end, None)
        for name, got in zip(("dQ/q_proj", "dK/k_proj", "dV/v_proj"), gradients):
            assert float(got[:, padding].abs().max()) == 0.0, name


def test_qsa_prep_forward_matches_with_unstructured_rope() -> None:
    """The audit feeds random 64-wide cos/sin (no repeated halves). The forward must still match."""
    heads = 24
    key_end = 2048
    q_proj, k_proj, v_proj, q_weight, k_weight, _, _, ending = _inputs(
        1, heads, key_end
    )
    generator = torch.Generator(device="cuda").manual_seed(11)
    cos = torch.randn(
        1, _SEQUENCE, _ROTARY, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    sin = torch.randn(
        1, _SEQUENCE, _ROTARY, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    output = qsa_prep_attention_autograd(
        q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending, 1e-6
    )
    reference = _reference_chain(
        q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending
    )
    assert _relative_rmse(output, reference) <= 0.006
    assert _relative_cosine(output, reference) >= 0.9999


def test_qsa_prep_chain_is_bit_identical_across_calls() -> None:
    q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending = _inputs(1, 24, 1234)
    inputs = [t.clone().requires_grad_(True) for t in (q_proj, k_proj, v_proj)]
    grad_output = torch.randn(
        1, _SEQUENCE, 24 * _HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    grad_output[:, 1234:] = 0
    first_out = qsa_prep_attention_autograd(
        *inputs, q_weight, k_weight, cos, sin, ending, 1e-6
    )
    first_grads = torch.autograd.grad(first_out, inputs, grad_output)
    second_out = qsa_prep_attention_autograd(
        *inputs, q_weight, k_weight, cos, sin, ending, 1e-6
    )
    second_grads = torch.autograd.grad(second_out, inputs, grad_output)
    assert torch.equal(first_out, second_out)
    for left, right in zip(first_grads, second_grads):
        assert torch.equal(left, right)


def test_qsa_prep_rejects_trainable_norm_weight() -> None:
    q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending = _inputs(1, 24, 2048)
    trainable = q_weight.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen norm weights"):
        qsa_prep_attention_autograd(
            q_proj, k_proj, v_proj, trainable, k_weight, cos, sin, ending, 1e-6
        )


def test_qsa_prep_backward_supports_zeroed_norm_scale() -> None:
    """The checkpoint contains `1 + weight == 0` dims (bf16 -1.0). The backward must stay finite."""
    q_proj, k_proj, v_proj, q_weight, k_weight, cos, sin, ending = _inputs(1, 24, 2048)
    q_weight = q_weight.clone()
    k_weight = k_weight.clone()
    q_weight[0] = -1.0
    q_weight[100] = -1.0
    k_weight[1] = -1.0
    inputs = [t.clone().requires_grad_(True) for t in (q_proj, k_proj, v_proj)]
    output = qsa_prep_attention_autograd(
        *inputs, q_weight, k_weight, cos, sin, ending, 1e-6
    )
    grad_output = torch.randn_like(output) / math.sqrt(_HEAD_DIM)
    gradients = torch.autograd.grad(output, inputs, grad_output)
    reference_inputs = [
        t.clone().requires_grad_(True) for t in (q_proj, k_proj, v_proj)
    ]
    reference = _reference_chain(
        *reference_inputs, q_weight, k_weight, cos, sin, ending
    )
    reference_gradients = torch.autograd.grad(reference, reference_inputs, grad_output)
    for name, got, want in zip(
        ("dQ/q_proj", "dK/k_proj", "dV/v_proj"), gradients, reference_gradients
    ):
        assert torch.isfinite(got).all(), name
        assert _relative_rmse(got, want) <= 0.01, name
        assert _relative_cosine(got, want) >= 0.9999, name
