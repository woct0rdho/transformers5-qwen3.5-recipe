"""Accuracy, determinism, checkpointing, and memory-leak tests for `gdn_core` and head-major prep."""

import gc
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from fla.modules.norm.fused_norm_gate import LayerNormGatedFunction
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedDeltaNet

from gdn_core import (
    _SAVES_ENABLED,
    CHUNK_SIZE,
    checkpoint_context_fn,
    gdn_core_head_major,
    rms_norm_gated_head_major,
)
from gdn_fused_prep import RCP_LN2, configure_fused_preparation, fused_prep
from gdn_tiled_value_heads import configure_tiled_value_heads
from test_support import assert_close_mixed_precision


def _rrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.square().mean().sqrt().clamp_min(1e-12)
    return float((af - bf).square().mean().sqrt() / denom)


def _require_grad(leaf: torch.Tensor) -> torch.Tensor:
    """The gradient of a leaf, with the `None` case that would mean the test stopped early."""
    assert leaf.grad is not None, "leaf received no gradient"
    return leaf.grad


def _chunk_log2_cumsum_ref(
    g_tm: torch.Tensor, chunk_size: int = CHUNK_SIZE
) -> torch.Tensor:
    B, T, HV = g_tm.shape
    pad = (-T) % chunk_size
    g_p = F.pad(g_tm.float(), (0, 0, 0, pad)) if pad else g_tm.float()
    g_cs = g_p.view(B, -1, chunk_size, HV).cumsum(dim=2).view(B, -1, HV)[:, :T, :]
    return g_cs * RCP_LN2


@pytest.mark.parametrize(
    "shape",
    [
        (1, 100, 2, 4),
        (1, 256, 16, 32),
        (1, 256, 16, 48),
    ],
)
def test_gdn_core_head_major_matches_fla(shape: tuple[int, int, int, int]) -> None:
    B, T, H, HV = shape
    G = HV // H
    D = 128
    gen = torch.Generator(device="cuda").manual_seed(100 + HV)

    q_tm = F.normalize(
        torch.randn(B, T, H, D, generator=gen, device="cuda", dtype=torch.bfloat16),
        dim=-1,
    )
    k_tm = F.normalize(
        torch.randn(B, T, H, D, generator=gen, device="cuda", dtype=torch.bfloat16),
        dim=-1,
    )
    v_tm = (
        torch.randn(B, T, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    g_raw_tm = (
        -torch.rand(B, T, HV, generator=gen, device="cuda", dtype=torch.float32) * 0.25
        - 0.01
    )
    beta_tm = torch.sigmoid(
        torch.randn(B, T, HV, generator=gen, device="cuda", dtype=torch.bfloat16)
    )
    do_tm = (
        torch.randn(B, T, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )

    # FLA reference (tiled value-head repeat: q.repeat(1, 1, G, 1))
    q_ref = q_tm.detach().clone().requires_grad_(True)
    k_ref = k_tm.detach().clone().requires_grad_(True)
    v_ref = v_tm.detach().clone().requires_grad_(True)
    g_ref = g_raw_tm.detach().clone().requires_grad_(True)
    b_ref = beta_tm.detach().clone().requires_grad_(True)
    o_ref, _ = chunk_gated_delta_rule(
        q_ref.repeat(1, 1, G, 1),
        k_ref.repeat(1, 1, G, 1),
        v_ref,
        g=g_ref,
        beta=b_ref,
        use_qk_l2norm_in_kernel=False,
    )
    o_ref.backward(do_tm)

    # Head-major core under test
    q_hm = q_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    k_hm = k_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    v_hm = v_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    g_raw_hm = g_raw_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    b_hm = beta_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    do_hm = do_tm.transpose(1, 2).contiguous()

    g_in = _chunk_log2_cumsum_ref(g_raw_hm.transpose(1, 2)).transpose(1, 2).contiguous()

    o_hm = gdn_core_head_major(q_hm, k_hm, v_hm, g_in, b_hm)
    o_hm.backward(do_hm)

    assert_close_mixed_precision(
        o_hm.transpose(1, 2), o_ref, minimum_cosine=0.99999, maximum_relative_rmse=3e-3
    )
    checks = {
        "dq": (q_hm, q_ref),
        "dk": (k_hm, k_ref),
        "dv": (v_hm, v_ref),
        "dg": (g_raw_hm, g_ref),
        "dbeta": (b_hm, b_ref),
    }
    for name, (got_leaf, want_leaf) in checks.items():
        got = _require_grad(got_leaf).transpose(1, 2)
        want = _require_grad(want_leaf)
        err = _rrmse(got, want)
        assert err < 6e-3, f"{name} rrmse={err:.5f} (shape={shape})"


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("train_weight", [False, True])
@pytest.mark.parametrize("T", [100, 256])
def test_rms_norm_gated_head_major_matches_fla(
    activation: str, train_weight: bool, T: int
) -> None:
    B, HV, D = 2, 48, 128
    eps = 1e-6
    gen = torch.Generator(device="cuda").manual_seed(42 + T)
    o_tm = torch.randn(B, T, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16)
    z_tm = torch.randn(B, T, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, generator=gen, device="cuda", dtype=torch.bfloat16)
    dy_tm = torch.randn(B, T, HV, D, generator=gen, device="cuda", dtype=torch.bfloat16)

    o_ref = o_tm.detach().clone().requires_grad_(True)
    z_ref = z_tm.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(train_weight)
    y_ref = LayerNormGatedFunction.apply(
        o_ref.reshape(-1, D),
        z_ref.reshape(-1, D),
        w_ref,
        None,
        activation,
        None,
        eps,
        False,
        False,
        True,
    ).reshape(B, T, HV, D)
    y_ref.backward(dy_tm)

    o_hm = o_tm.transpose(1, 2).contiguous().detach().requires_grad_(True)
    z_in = z_tm.detach().clone().requires_grad_(True)
    w_in = w.detach().clone().requires_grad_(train_weight)
    y_hm = rms_norm_gated_head_major(o_hm, z_in, w_in, eps=eps, activation=activation)
    y_hm.backward(dy_tm)

    assert _rrmse(y_hm, y_ref) < 2e-3
    assert _rrmse(_require_grad(o_hm).transpose(1, 2), _require_grad(o_ref)) < 3e-3
    assert _rrmse(_require_grad(z_in), _require_grad(z_ref)) < 3e-3
    if train_weight:
        assert _rrmse(_require_grad(w_in), _require_grad(w_ref)) < 3e-3
    else:
        assert w_in.grad is None


@pytest.mark.parametrize("model_kind", ["qwen4_exp", "qwen3_5"])
def test_checkpointed_real_gdn_layer_matches_eager_and_is_deterministic(
    model_kind: str,
) -> None:
    """Full D=128 layer under the deployed checkpoint contract: `use_reentrant=False` with
    `checkpoint_context_fn`, so the discarded forward saves nothing and the recompute saves
    (`fused_prep` head-major -> `gdn_core_head_major` -> `rms_norm_gated_head_major`)."""
    configure_tiled_value_heads()
    torch.manual_seed(2026)
    if model_kind == "qwen4_exp":
        H, HV, hidden, act = 16, 48, 256, "sigmoid"
        cfg = SimpleNamespace(
            hidden_size=hidden,
            linear_num_value_heads=HV,
            linear_num_key_heads=H,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            hidden_act="silu",
            num_hidden_layers=1,
            output_gate_type=act,
            rms_norm_eps=1e-6,
            layer_types=["linear_attention"],
        )
        layer: torch.nn.Module = (
            Qwen4ExpTextGatedDeltaNet(cast(Any, cfg), 0).cuda().to(torch.bfloat16)
        )
    else:
        H, HV, hidden = 16, 32, 256
        cfg = SimpleNamespace(
            hidden_size=hidden,
            linear_num_value_heads=HV,
            linear_num_key_heads=H,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            hidden_act="silu",
            num_hidden_layers=1,
            rms_norm_eps=1e-6,
            layer_types=["linear_attention"],
        )
        layer = Qwen3_5MoeGatedDeltaNet(cast(Any, cfg), 0).cuda().to(torch.bfloat16)

    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(std=0.04)
        layer.A_log.normal_(mean=-1.0, std=0.1)

    gen = torch.Generator(device="cuda").manual_seed(77)
    x = torch.randn(1, 256, hidden, generator=gen, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(1, 256, hidden, generator=gen, device="cuda", dtype=torch.bfloat16)

    def run_ckpt() -> tuple[torch.Tensor, list[torch.Tensor]]:
        for p in layer.parameters():
            p.grad = None
        xi = x.detach().clone().requires_grad_(True)
        out = checkpoint(
            lambda inp: layer(inp),
            xi,
            use_reentrant=False,
            context_fn=checkpoint_context_fn,
        )
        out.backward(dy)
        grads = [_require_grad(xi).float().clone()] + [
            p.grad.float().clone()
            if p.grad is not None
            else torch.zeros_like(p, dtype=torch.float32)
            for p in layer.parameters()
        ]
        return out.float().clone(), grads

    eager_out, eager_grads = run_ckpt()

    rep = configure_fused_preparation(layer)
    assert rep["patched"] == 1

    fast_out_1, fast_grads_1 = run_ckpt()
    fast_out_2, fast_grads_2 = run_ckpt()

    # Exact bit-for-bit determinism across repeated runs
    assert torch.equal(fast_out_1, fast_out_2)
    for g1, g2 in zip(fast_grads_1, fast_grads_2, strict=True):
        assert torch.equal(g1, g2)

    assert_close_mixed_precision(
        fast_out_1, eager_out, minimum_cosine=0.99999, maximum_relative_rmse=5e-3
    )
    param_names = ["hidden_states"] + [n for n, _ in layer.named_parameters()]
    for name, got, want in zip(param_names, fast_grads_1, eager_grads, strict=True):
        err = _rrmse(got, want)
        assert err < 1.2e-2, f"{model_kind} {name} rrmse={err:.5f}"


def test_checkpoint_marks_only_the_discarded_pass() -> None:
    """`checkpoint_context_fn` suppresses saves in the forward pass and not in the recompute.

    A checkpointed block whose output graph is thrown away must not write its intermediates. The
    recompute, whose tensors are the ones the backward reads, must. `torch.is_grad_enabled()` is true
    in both, so the contract needs its own marker.
    """
    seen: list[bool] = []

    def block(x: torch.Tensor) -> torch.Tensor:
        seen.append(_SAVES_ENABLED.get())
        return torch.exp(x)

    x = torch.ones(4, device="cuda", requires_grad=True)
    out = checkpoint(block, x, use_reentrant=False, context_fn=checkpoint_context_fn)
    assert seen == [False], f"outer pass saved: {seen}"
    out.sum().backward()
    assert seen == [False, True], f"recompute did not save: {seen}"
    assert _SAVES_ENABLED.get() is True

    # No checkpoint at all: one pass, and it saves.
    seen.clear()
    eager = x.detach().clone().requires_grad_(True)
    block(eager).sum().backward()
    assert seen == [True]


def test_head_major_core_and_prep_no_memory_leak() -> None:
    B, T, H, HV, D = 1, 256, 16, 48, 128
    C = (2 * H + HV) * D
    mixed = torch.randn(B, T, C, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(C, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    a = torch.randn(B, T, HV, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, T, HV, device="cuda", dtype=torch.bfloat16) * 0.2
    a_log = torch.randn(HV, device="cuda", dtype=torch.float32) - 1.0
    dt_bias = torch.randn(HV, device="cuda", dtype=torch.bfloat16) * 0.1
    z = torch.randn(B, T, HV, D, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones(D, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(B, T, HV, D, device="cuda", dtype=torch.bfloat16)

    def step() -> None:
        m_ = mixed.detach().requires_grad_(True)
        w_ = w.detach().requires_grad_(True)
        a_ = a.detach().requires_grad_(True)
        b_ = b.detach().requires_grad_(True)
        al_ = a_log.detach().requires_grad_(True)
        dt_ = dt_bias.detach().requires_grad_(True)
        z_ = z.detach().requires_grad_(True)

        def body(mm, ww, aa, bb, al, dt, zz):
            q, k, v, g, beta = fused_prep(
                mm,
                ww,
                aa,
                bb,
                al,
                dt,
                key_heads=H,
                value_heads=HV,
                head_dim=D,
            )
            o = gdn_core_head_major(q, k, v, g, beta)
            return rms_norm_gated_head_major(o, zz, nw, activation="sigmoid")

        out = checkpoint(body, m_, w_, a_, b_, al_, dt_, z_, use_reentrant=False)
        out.backward(dy)

    step()
    torch.cuda.synchronize()
    gc.collect()
    baseline = torch.cuda.memory_allocated()

    gc.disable()
    deltas: list[int] = []
    try:
        for _ in range(4):
            step()
            torch.cuda.synchronize()
            deltas.append(torch.cuda.memory_allocated() - baseline)
    finally:
        gc.enable()
        gc.collect()
    assert max(deltas) < 1024 * 1024, f"memory grew across steps: {deltas}"
