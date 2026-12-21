"""The prepacked MMB routed-expert banks: conversion, inventory gate and fail-closed contract.

The conversion is a pure byte permutation of the canonical payload, so these tests build canonical
GGUF block payloads from random bytes (the permutation does not depend on what the bytes mean) and
check the round trip, the per-bank inventory and that the prepacked payload refuses to be
dequantized. The end-to-end unload-to-file check is `audit_gdn_payloads`/`mmb_unpack` in the
training audit, which runs against the real checkpoint.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch_ggml_ops import prepack_mmb_weight, unpack_mmb_weight
from transformers.integrations.gguf.dequant import GGML_BLOCK
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.moe import GgufExperts

from mmb_prepack import (
    MMB_PREPACKED_ATTRIBUTE,
    MMB_QUANT_TYPES,
    MmbPrepackedParameter,
    audit_mmb_prepacked_banks,
    canonical_bank,
    configure_mmb_prepack,
    require_complete_mmb_banks,
    require_complete_mmb_prepack,
)
from qwen4_exp_profiles import QWEN4_35B, QWEN38_FLASH_NEXT

_EXPERTS = 256
_HIDDEN = 2048
_INTERMEDIATE = 512
_GATE_UP_TYPE = 17  # IQ2_XS
_DOWN_TYPE = 18  # IQ3_XXS


def _packed(quant_type: int, logical_shape: tuple[int, ...]) -> GgufQuantizedParameter:
    block_elements, block_bytes = GGML_BLOCK[quant_type]
    in_features = logical_shape[-1]
    row_bytes = in_features // block_elements * block_bytes
    shape = (*logical_shape[:-1], row_bytes)
    payload = torch.randint(0, 255, shape, dtype=torch.uint8)
    return GgufQuantizedParameter(payload, quant_type, logical_shape)


def _experts(gate_up_type: int = _GATE_UP_TYPE, down_type: int = _DOWN_TYPE):
    module = GgufExperts(
        SimpleNamespace(hidden_act="silu"),
        device="cpu",
        compute_dtype=torch.bfloat16,
        num_experts=_EXPERTS,
        hidden_dim=_HIDDEN,
        intermediate_dim=_INTERMEDIATE,
        act_fn=torch.nn.functional.silu,
    )
    module.gate_proj = _packed(gate_up_type, (_EXPERTS, _INTERMEDIATE, _HIDDEN))
    module.up_proj = _packed(gate_up_type, (_EXPERTS, _INTERMEDIATE, _HIDDEN))
    module.down_proj = _packed(down_type, (_EXPERTS, _HIDDEN, _INTERMEDIATE))
    return module


class _Layer(torch.nn.Module):
    def __init__(self, experts) -> None:
        super().__init__()
        self.experts = experts


class _Model(torch.nn.Module):
    def __init__(self, experts) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(experts)])


def _model(gate_up_type: int = _GATE_UP_TYPE, down_type: int = _DOWN_TYPE):
    return _Model(_experts(gate_up_type, down_type))


def _profile(**kwargs: Any):
    return replace(QWEN4_35B, expert_modules=1, **kwargs)


@pytest.mark.parametrize("quant_type", sorted(MMB_QUANT_TYPES))
def test_prepack_matches_unpack(quant_type: int) -> None:
    block_elements, block_bytes = GGML_BLOCK[quant_type]
    out_features, in_features = 64, 512
    row_bytes = in_features // block_elements * block_bytes
    payload = torch.randint(0, 255, (4, out_features, row_bytes), dtype=torch.uint8)
    packed = prepack_mmb_weight(payload, quant_type)
    assert packed.shape == (4, out_features * row_bytes)
    assert torch.equal(
        unpack_mmb_weight(packed, quant_type, out_features, in_features), payload
    )


def test_configure_replaces_banks_in_place_and_keeps_the_canonical_bytes() -> None:
    model = _model()
    experts = model.layers[0].experts
    before = {
        projection: getattr(experts, f"{projection}_proj")
        .as_subclass(torch.Tensor)
        .clone()
        for projection in ("gate", "up", "down")
    }
    profile = _profile()
    report = configure_mmb_prepack(model, profile=profile)
    require_complete_mmb_prepack(report, profile=profile)
    assert report["enabled"] is True
    assert report["banks_prepacked"] == 3
    assert report["banks_total"] == 3
    assert report["banks_by_projection"] == {"gate": 1, "up": 1, "down": 1}
    assert report["quant_type_counts"] == {str(_GATE_UP_TYPE): 2, str(_DOWN_TYPE): 1}
    assert experts.__dict__[MMB_PREPACKED_ATTRIBUTE] is True

    for projection in ("gate", "up", "down"):
        weight = getattr(experts, f"{projection}_proj")
        assert isinstance(weight, MmbPrepackedParameter)
        assert isinstance(weight, GgufQuantizedParameter)
        # Same parameter name, shape and logical shape. Only the bytes moved.
        assert weight.shape == before[projection].shape
        assert torch.equal(
            canonical_bank(weight).to(torch.uint8), before[projection].to(torch.uint8)
        )
        assert not torch.equal(weight.as_subclass(torch.Tensor), before[projection])

    banks = audit_mmb_prepacked_banks(model)
    require_complete_mmb_banks(banks, profile=profile)
    assert banks["banks"] == 3
    assert banks["canonical_banks"] == 0

    # A second pass is a no-op that reports the banks as already converted.
    again = configure_mmb_prepack(model, profile=profile)
    assert again["banks_prepacked"] == 0
    assert again["banks_already_prepacked"] == 3
    assert again["banks_total"] == 3
    require_complete_mmb_prepack(again, profile=profile)


def test_a_prepacked_bank_refuses_to_dequantize() -> None:
    model = _model()
    configure_mmb_prepack(model, profile=_profile())
    weight = model.layers[0].experts.gate_proj
    with pytest.raises(RuntimeError, match="unpack_mmb_weight"):
        weight.dequantize()


def test_the_disabled_profile_leaves_the_banks_canonical() -> None:
    model = _model()
    report = configure_mmb_prepack(model, profile=QWEN38_FLASH_NEXT)
    assert report["enabled"] is False
    assert report["banks_total"] == 0
    require_complete_mmb_prepack(report, profile=QWEN38_FLASH_NEXT)
    # A profile that wants MMB cannot accept the disabled report or the canonical inventory.
    with pytest.raises(RuntimeError, match="incomplete"):
        require_complete_mmb_prepack(report, profile=_profile())
    banks = audit_mmb_prepacked_banks(model)
    assert banks["banks"] == 0
    assert banks["canonical_banks"] == 3
    with pytest.raises(RuntimeError, match="incomplete"):
        require_complete_mmb_banks(banks, profile=_profile())


def test_an_unsupported_quant_type_is_rejected() -> None:
    # Q8_0 (8) has grouped-MMQ kernels but no grouped MMB kernel.
    model = _model(gate_up_type=8, down_type=8)
    with pytest.raises(RuntimeError, match="no grouped MMB kernel"):
        configure_mmb_prepack(model, profile=_profile())


def test_the_expert_module_count_is_gated() -> None:
    model = _model()
    with pytest.raises(RuntimeError, match="expert modules"):
        configure_mmb_prepack(model, profile=QWEN4_35B)
