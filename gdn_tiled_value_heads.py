"""Carry the GatedDeltaNet value axis in llama.cpp's tiled order, so nothing is permuted at run time.

The GGUF file stores every value-indexed tensor with value heads outer and key heads inner, the order
llama.cpp's graph consumes. transformers' converter reorders it into the grouped layout, which would
force a per-call gather in the one tensor that consumes the axis. This module wraps that conversion so
the reorder is skipped. In the deployed single path `gdn_fused_prep` and `gdn_core_head_major` pair
value head `i_hv` with key head `i_hv % H` directly without broadcasting. The wrappers on the model
classes and kernel entry points remain for the unpatched reference path used by the correctness tests.
`in_proj_a` and `in_proj_b` keep the compiled-dequant base.

The tiled order is a training-time choice and must not leak into checkpoints, which is what
`gdn_stock_checkpoints` owns. The module patches classes, the two kernel entry points and one loader
function, so `configure_tiled_value_heads` has to run before the model is loaded.
"""

import contextlib
from collections.abc import Generator
from typing import Any

import torch
from transformers.integrations import gguf as gguf_package
from transformers.integrations.gguf import utils as gguf_utils
from transformers.integrations.gguf.gguf_conversion_mapping import (
    TiledToGroupedInputs,
    TiledToGroupedRows,
)
from transformers.integrations.gguf.modules import GgufLinear
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
from transformers.models.qwen4_exp import modeling_qwen4_exp
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedDeltaNet
from transformers.quantizers import quantizer_gguf

from module_patching import require_complete_inventory

# The architectures whose GGUF files carry llama.cpp's tiled value heads.
_TILED_ARCHITECTURES = frozenset({"qwen35", "qwen35moe", "qwen4exp"})
_VALUE_REORDER_TYPES = (TiledToGroupedRows, TiledToGroupedInputs)
# Four per-head scalars (`A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`) plus four value-axis tensors
# (`in_proj_qkv`, `in_proj_z`, `conv1d`, `out_proj`) carry a top-level reorder. A load whose mapping
# drops a different number has moved on, and the layout decision has to be revisited. `qwen4exp`
# also fuses `in_proj_qkv`/`in_proj_z` into `attn_qkv_gate` and `in_proj_a`/`in_proj_b` into
# `ssm_beta_alpha`, and those converters carry the same reorder inside `Split.post_ops`, which is the
# second entry of the expectation: the top-level and nested counts are checked separately so a
# mapping that moves a reorder from one form to the other cannot pass.
_EXPECTED_VALUE_REORDERS: dict[str, tuple[int, int]] = {
    "qwen35": (8, 0),
    "qwen35moe": (8, 0),
    "qwen4exp": (8, 4),
}
_GDN_TYPES = (Qwen4ExpTextGatedDeltaNet, Qwen3_5MoeGatedDeltaNet)
# The native model kernels read `num_v_heads // num_k_heads` and pair a value head with key head
# `value_head // groups` (grouped convention), so the unpatched reference path needs the tiled
# expansion before the kernel. The fused single path does not broadcast: it indexes `value_head % H`
# in `gdn_core`. These module globals are looked up at call time by the native layer forwards.
_GDN_MODULES = (modeling_qwen4_exp, modeling_qwen3_5_moe)
_KERNEL_NAMES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
_SUBJECT = "GatedDeltaNet value-head layout"

_STATE: dict[str, Any] = {
    "module": None,
    "rewrites": 0,
    "layers": set(),
    "enabled": True,
    "configured": False,
    "architecture": None,
    "dropped": 0,
    "post_ops_dropped": 0,
}


def _strip_post_ops(operation: Any) -> int:
    """Drop every value-head reorder nested in one `Split.post_ops`, and return how many."""

    post_ops = getattr(operation, "post_ops", None)
    if not post_ops:
        return 0
    dropped = 0
    stripped: list[list[Any]] = []
    for target_ops in post_ops:
        kept = [op for op in target_ops if not isinstance(op, _VALUE_REORDER_TYPES)]
        dropped += len(target_ops) - len(kept)
        stripped.append(kept)
    if dropped:
        # A `Split` with nothing left to apply keeps no post_ops at all, which is the state a
        # separate source tensor's converter would have been in.
        operation.post_ops = stripped if any(stripped) else None
    return dropped


def _strip_value_reorders(mapping: list[Any]) -> tuple[int, int]:
    """Drop every value-head reorder from one load's transforms.

    Returns `(top_level, post_ops)`: the reorders dropped from the operations themselves and the
    ones dropped from inside a `Split.post_ops`. Both forms are part of the same convention, so
    both are checked against the architecture's expectation rather than only their sum.
    """

    top_level = 0
    post_ops = 0
    for entry in mapping:
        operations = getattr(entry, "operations", None)
        if not operations:
            continue
        kept = []
        for operation in operations:
            if isinstance(operation, _VALUE_REORDER_TYPES):
                top_level += 1
                continue
            post_ops += _strip_post_ops(operation)
            kept.append(operation)
        if len(kept) != len(operations):
            entry.operations = kept
    return top_level, post_ops


def _conversion_mapping(original):
    def mapping(gguf_arch: str, config) -> list[Any]:
        transforms = original(gguf_arch, config)
        if gguf_arch not in _TILED_ARCHITECTURES:
            return transforms
        expected = _EXPECTED_VALUE_REORDERS[gguf_arch]
        top_level, post_ops = _strip_value_reorders(transforms)
        if (top_level, post_ops) != expected:
            raise RuntimeError(
                f"{_SUBJECT}: expected {expected[0]} top-level and {expected[1]} Split.post_ops "
                f"value-head reorders for {gguf_arch!r}, dropped {top_level} and {post_ops}. "
                f"The loader's mapping changed."
            )
        _STATE["architecture"] = gguf_arch
        _STATE["dropped"] = top_level
        _STATE["post_ops_dropped"] = post_ops
        return transforms

    return mapping


@contextlib.contextmanager
def _tiled_scope(module: torch.nn.Module) -> Generator[None]:
    previous = _STATE["module"]
    _STATE["module"] = module
    try:
        yield
    finally:
        _STATE["module"] = previous


@contextlib.contextmanager
def grouped_broadcast() -> Generator[None]:
    """Run one forward with the loader's grouped pairing, to compare against the tiled convention."""

    previous = _STATE["enabled"]
    _STATE["enabled"] = False
    try:
        yield
    finally:
        _STATE["enabled"] = previous


def _tiled_broadcast_heads(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand key heads in the tiled order when the kernel was handed the grouped head count."""

    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return query, key
    key_heads, value_heads = query.shape[2], value.shape[2]
    if value_heads <= key_heads or value_heads % key_heads:
        return query, key
    groups = value_heads // key_heads
    query = query.repeat(1, 1, groups, 1)
    key = key.repeat(1, 1, groups, 1)
    module = _STATE["module"]
    if module is not None:
        _STATE["rewrites"] += 2
        _STATE["layers"].add(module)
    return query, key


def _tiled_kernel(original):
    def kernel(query, key, value, *args, **kwargs):
        if _STATE["enabled"] and _STATE["module"] is not None:
            query, key = _tiled_broadcast_heads(query, key, value)
        return original(query, key, value, *args, **kwargs)

    return kernel


def _gdn_forward(original):
    def forward(self, *args, **kwargs):
        with _tiled_scope(self):
            return original(self, *args, **kwargs)

    return forward


def configure_tiled_value_heads() -> dict[str, Any]:
    """Install the loader and model patches for the tiled value-head convention.

    Must run before the model is loaded: the loader patch is consumed while weights are built.
    """

    if _STATE["configured"]:
        return report()

    wrapped = _conversion_mapping(gguf_utils.get_gguf_conversion_mapping)
    for module in (gguf_utils, gguf_package, quantizer_gguf):
        module.get_gguf_conversion_mapping = wrapped
    for modeling in _GDN_MODULES:
        for name in _KERNEL_NAMES:
            setattr(modeling, name, _tiled_kernel(getattr(modeling, name)))
    for gdn_type in _GDN_TYPES:
        gdn_type.forward = _gdn_forward(gdn_type.forward)
    _STATE["configured"] = True
    return report()


def record_tiled_convention(module: torch.nn.Module) -> None:
    """Record a layer that consumes the tiled value-head convention without a broadcast.

    The fused preparation and `gdn_core_head_major` index key head `i_hv % H` directly, so the
    inventory gate that counts which layers ran under the tiled convention has to be told about it.
    """

    _STATE["layers"].add(module)
    _STATE["rewrites"] += 1


def report() -> dict[str, Any]:
    """What the patches have done, for a gate to inspect after a forward."""

    return {
        "configured": _STATE["configured"],
        "value_reorders_dropped": _STATE["dropped"],
        "value_reorders_post_ops_dropped": _STATE["post_ops_dropped"],
        "tiled_rewrites": _STATE["rewrites"],
        "layers": len(_STATE["layers"]),
    }


def require_tiled_value_heads(
    model: torch.nn.Module, *, expected_gdn_layers: int
) -> dict[str, Any]:
    """Fail closed unless the model runs the tiled convention and permutes nothing.

    The structural half of the check: the patches are installed, every GatedDeltaNet layer is
    patched, the load's mapping dropped the reorders the architecture carries in both their
    top-level and `Split.post_ops` forms, and no loaded module wants an input permutation.
    `report` carries the runtime half - how many layers actually took the tiled broadcast - which
    only a forward can fill in.
    """

    gdn_layers = [
        module for module in model.modules() if isinstance(module, _GDN_TYPES)
    ]
    permuted = [
        name
        for name, module in model.named_modules()
        if isinstance(module, GgufLinear)
        and getattr(module, "input_permutation", None) is not None
    ]
    architecture = _STATE["architecture"]
    if architecture is None:
        raise RuntimeError(
            f"{_SUBJECT}: no GGUF load has resolved a conversion mapping yet"
        )
    expected_top_level, expected_post_ops = _EXPECTED_VALUE_REORDERS[architecture]
    result = {
        "gdn_layers": len(gdn_layers),
        "permuted_modules": len(permuted),
        **report(),
    }
    require_complete_inventory(
        result,
        {
            "configured": True,
            "value_reorders_dropped": expected_top_level,
            "value_reorders_post_ops_dropped": expected_post_ops,
            "gdn_layers": expected_gdn_layers,
            "permuted_modules": 0,
        },
        subject=_SUBJECT,
    )
    return result
