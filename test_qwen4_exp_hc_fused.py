"""Tests for the fused Qwen4 hyper-connection and residual-injection kernels."""

from types import SimpleNamespace
from typing import Any, cast

import gguf
import numpy as np
import pytest
import torch
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.modules import GgufLinear
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextGatedResidual,
)

from qwen4_exp_hc_fused import (
    fused_injection,
    hc_fused_serves,
    hc_injection_serves,
    hc_norm_serves,
)
from qwen4_exp_liger_hc import (
    configure_qwen4_exp_hc_norm,
    reference_hc_output,
)
from qwen4_exp_profiles import QWEN4_35B, QWEN38_FLASH_NEXT

HIDDEN = 2048
HC = 4
LOWRANK = 256
FLAT = HC * HIDDEN
ROWS = 2048


def _packed_linear(weight: np.ndarray) -> GgufLinear:
    packed = torch.from_numpy(
        gguf.quantize(weight.astype(np.float32), gguf.GGMLQuantizationType.Q8_0).copy()
    ).to("cuda")
    module = GgufLinear(
        weight.shape[1],
        weight.shape[0],
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
        compute_dtype=torch.bfloat16,
    )
    module.weight = GgufQuantizedParameter(
        packed,
        quant_type=gguf.GGMLQuantizationType.Q8_0,
        logical_shape=weight.shape,
    )
    return module


@pytest.fixture(scope="module")
def packed_connection() -> tuple[Qwen4ExpTextGatedResidual, Any]:
    generator = np.random.default_rng(20261221)
    config = cast(
        "Any",
        SimpleNamespace(
            hc_count=HC,
            hidden_size=HIDDEN,
            hc_lowrank=LOWRANK,
            rms_norm_eps=1e-6,
        ),
    )
    module = Qwen4ExpTextGatedResidual(config).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        module.hc_norm.weight.copy_(
            torch.randn(FLAT, device="cuda", dtype=torch.bfloat16) * 0.1
        )
    module.input_mix_weight_down = _packed_linear(
        (generator.standard_normal((LOWRANK, FLAT)) * 0.02).astype(np.float32)
    )
    module.input_mix_weight_up = _packed_linear(
        (generator.standard_normal((FLAT, LOWRANK)) * 0.02).astype(np.float32)
    )
    module.block_inject_weight = _packed_linear(
        (generator.standard_normal((HC, FLAT)) * 0.05).astype(np.float32)
    )
    module.hc_norm.weight.requires_grad_(False)

    class _Container(torch.nn.Module):
        def __init__(self, connection: Qwen4ExpTextGatedResidual) -> None:
            super().__init__()
            self.connection = connection

    root = _Container(module)
    report = configure_qwen4_exp_hc_norm(root, profile=QWEN4_35B)
    assert report["hyper_connections"] == 1
    return module, root


def _rand(*shape: int, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float32).to(
        device="cuda", dtype=torch.bfloat16
    )


def _relative_rmse(got: torch.Tensor, want: torch.Tensor) -> float:
    left = got.float().flatten()
    right = want.float().flatten()
    difference = left - right
    return float(
        difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
    )


def test_fused_connection_matches_the_reference_forward_and_backward(
    packed_connection: tuple[Qwen4ExpTextGatedResidual, Any],
) -> None:
    module, root = packed_connection
    hyper_input = _rand(ROWS, FLAT, seed=11)
    assert hc_norm_serves(module, hyper_input)
    assert hc_fused_serves(module, hyper_input)
    assert root.connection is module

    def run(function: Any) -> tuple[torch.Tensor, ...]:
        leaf = hyper_input.detach().requires_grad_(True)
        mixed, streams, injection = function(leaf)
        (
            mixed.float().square().mean()
            + injection.float().square().mean()
            + 0.25 * streams.float().square().mean()
        ).backward()
        assert leaf.grad is not None
        return mixed.detach(), injection.detach(), leaf.grad.detach()

    expected = run(lambda sample: reference_hc_output(module, sample))
    actual = run(lambda sample: module(sample))
    for label, got, want in zip(
        ("mixed_input", "injection_weights", "input_gradient"), actual, expected
    ):
        rmse = _relative_rmse(got, want)
        cosine = float(
            torch.nn.functional.cosine_similarity(
                got.float().flatten(), want.float().flatten(), dim=0
            )
        )
        assert rmse <= 2e-2, (label, rmse)
        assert cosine >= 0.9999, (label, cosine)
    # The returned residual stream is the unmodified input.
    with torch.no_grad():
        _, streams, _ = module(hyper_input)
    assert torch.equal(streams, hyper_input)


def test_fused_connection_rejects_plain_and_mismatched_modules() -> None:
    config = cast(
        "Any",
        SimpleNamespace(
            hc_count=HC,
            hidden_size=HIDDEN,
            hc_lowrank=LOWRANK,
            rms_norm_eps=1e-6,
        ),
    )
    module = Qwen4ExpTextGatedResidual(config).to(device="cuda", dtype=torch.bfloat16)
    module.hc_norm.weight.requires_grad_(False)
    hyper_input = _rand(ROWS, FLAT, seed=12)
    # Plain nn.Linear projections keep the grouped-norm-only fallback.
    assert hc_norm_serves(module, hyper_input)
    assert not hc_fused_serves(module, hyper_input)


def test_fused_injection_matches_the_reference() -> None:
    hidden = _rand(ROWS, HIDDEN, seed=13)
    weights = _rand(ROWS, HC, seed=14)
    hyper = _rand(ROWS, FLAT, seed=15)
    cotangent = _rand(ROWS, FLAT, seed=16)
    layer = SimpleNamespace(attn_hyper_connection=None)
    assert hc_injection_serves(layer, hidden, weights, hyper)

    def run(function: Any) -> tuple[torch.Tensor, ...]:
        h = hidden.detach().requires_grad_(True)
        w = weights.detach().requires_grad_(True)
        p = hyper.detach().requires_grad_(True)
        out = function(h, w, p)
        out.backward(cotangent)
        assert h.grad is not None and w.grad is not None and p.grad is not None
        return out.detach(), h.grad, w.grad, p.grad

    def reference(h: torch.Tensor, w: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return p + (h.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)

    expected = run(reference)
    actual = run(lambda h, w, p: fused_injection(h, w, p))
    for label, got, want in zip(
        ("output", "hidden_gradient", "injection_gradient", "residual_gradient"),
        actual,
        expected,
    ):
        assert _relative_rmse(got, want) <= 1e-2, label
    assert torch.equal(actual[3], expected[3])


def test_hc_fused_predicate_rejects_other_geometries(
    packed_connection: tuple[Qwen4ExpTextGatedResidual, Any],
) -> None:
    module, _ = packed_connection
    hyper_input = _rand(ROWS, FLAT, seed=17)
    assert hc_fused_serves(module, hyper_input)
    assert not hc_fused_serves(module, hyper_input.float())
    assert not hc_fused_serves(
        module, hyper_input.reshape(1, ROWS, FLAT)[:, :, : FLAT // 2]
    )
    profile = cast("Any", QWEN4_35B)
    assert profile.hc_count == HC
    assert QWEN38_FLASH_NEXT.hidden_size == 2560
