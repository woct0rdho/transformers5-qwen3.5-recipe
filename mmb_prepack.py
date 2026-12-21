"""Prepacked MMB layout for the GGUF routed-expert banks.

The grouped MMB kernels read a bank of shape `[experts, bytes_per_expert]` that is a pure byte
permutation of the canonical GGUF payload, produced by `torch_ggml_ops.prepack_mmb_weight` and
inverted by `unpack_mmb_weight`. Two consequences shape this module:
- The prepacked bank has exactly the canonical payload's size, so the conversion never increases
  steady-state memory. It runs once per bank after the checkpoint is loaded, one bank at a time,
  and replaces the module's parameter immediately so the canonical buffer is released before the
  next bank is converted. The transient is one bank's canonical plus prepacked copy - at most about
  0.3 GiB for the IQ3_XXS down bank against the 10.6 GiB resident set - never a second copy of
  the model.
- The bytes are no longer a GGUF payload. The parameter becomes an `MmbPrepackedParameter`, which
  is still a `GgufQuantizedParameter` with the canonical physical and logical shapes so every
  inventory, state-dict view and shape check is unchanged, but whose `dequantize()` refuses:
  recovering the canonical layout is `unpack_mmb_weight`, not a dequantizer.

Only the checkpoint whose profile sets `routed_experts_mmb` takes this path. The other `qwen4exp`
checkpoint, and every other architecture, keeps canonical grouped MMQ. `fast_moe_lora` selects
MMB purely from the module's own prepacked flag, so nothing changes for them.
"""

import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch_ggml_ops import prepack_mmb_weight, unpack_mmb_weight
from torch_ggml_ops._deployment_records import MMB_ROW_TASK_TILES
from transformers.integrations.gguf.dequant import GGML_BLOCK
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.moe import GgufExperts
from transformers.integrations.gguf.reader import read_gguf_header

from module_patching import require_complete_inventory
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile

# The quantized types with deployed grouped MMB kernels (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S).
MMB_QUANT_TYPES = frozenset({16, 17, 18, 22})
MMB_QUANT_NAMES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 22: "IQ2_S"}
MMB_PREPACKED_ATTRIBUTE = "_mmb_prepacked"
PROJECTIONS = ("gate", "up", "down")
_GGUF_EXPERTS_TYPE = cast(type[Any], GgufExperts)
_SUBJECT = "prepacked MMB routed experts"
# Routed rows the three supported physical batches produce: top-8 over 2048 tokens at B1, B4, B16.
TRAINING_ROUTED_ROWS = (16_384, 65_536, 262_144)
# Which MMB operation each projection asks for, per direction.
_PAIR_PROJECTIONS = frozenset({"gate", "up"})
_OP_FORWARD = {"pair": "grouped_pair_fwd", "single": "grouped_fwd"}
_OP_BACKWARD = {"pair": "grouped_pair_bwd", "single": "grouped_bwd"}


class MmbPrepackedParameter(GgufQuantizedParameter):
    """A packed GGUF parameter whose bytes are in the prepacked MMB layout.

    The physical shape stays canonical so the loading audit, the state-dict views and every shape
    check read the parameter exactly as before, but the bytes are the permutation
    `prepack_mmb_weight` applies. `dequantize()` raises because these bytes are not a GGUF payload.
    `unpack_mmb_weight` is the way back to the canonical layout.
    """

    def dequantize(self, dtype=None, device=None):
        raise RuntimeError(
            "An MMB-prepacked expert bank is not a GGUF payload and cannot be dequantized. "
            "Use torch_ggml_ops.unpack_mmb_weight to restore the canonical layout."
        )


def _quant_name(quant_type: int) -> str:
    return MMB_QUANT_NAMES.get(quant_type, f"type {quant_type}")


def _deployed_records() -> dict[tuple[str, int, int, int, int, int | None], int]:
    # The row-task tiles are the runtime's own deployment table, so the check below can never
    # disagree with what the launch would resolve at call time.
    return dict(MMB_ROW_TASK_TILES)


def _require_deployed(
    quant_type: int, projection: str, out_features: int, in_features: int
) -> None:
    """Fail at load, not at the first step, if a bank's MMB key was never deployed."""

    kind = "pair" if projection in _PAIR_PROJECTIONS else "single"
    records = _deployed_records()
    for rows in TRAINING_ROUTED_ROWS:
        for operation in (_OP_FORWARD[kind], _OP_BACKWARD[kind]):
            covered = any(
                op == operation
                and q == quant_type
                and n == out_features
                and k == in_features
                and m_min <= rows
                and (m_max is None or rows <= m_max)
                for (op, q, n, k, m_min, m_max) in records
            )
            if not covered:
                raise RuntimeError(
                    f"{_SUBJECT}: no deployed MMB record for {operation} {_quant_name(quant_type)} "
                    f"n={out_features} k={in_features} at {rows} rows"
                )


def _expert_modules(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, _GGUF_EXPERTS_TYPE)
    ]


def configure_mmb_prepack(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Convert every routed-expert bank of the model to the prepacked MMB layout.

    Runs once per load, after `from_pretrained` and before adapter injection. Each bank is
    replaced in place: the canonical payload and the prepacked copy coexist only for the one bank
    being converted, and the module's own parameter name and shape are unchanged. A checkpoint
    whose profile does not use MMB is left untouched.
    """

    if not profile.routed_experts_mmb:
        return {
            "enabled": False,
            "profile": profile.name,
            "expert_modules": 0,
            "banks_prepacked": 0,
            "banks_already_prepacked": 0,
            "banks_total": 0,
            "banks_by_projection": dict.fromkeys(PROJECTIONS, 0),
            "quant_type_counts": {},
        }

    modules = _expert_modules(model)
    if len(modules) != profile.expert_modules:
        raise RuntimeError(
            f"{_SUBJECT}: expected {profile.expert_modules} expert modules for "
            f"{profile.name}, found {len(modules)}"
        )
    prepacked_now = 0
    already_prepacked = 0
    by_projection = dict.fromkeys(PROJECTIONS, 0)
    quant_type_counts: dict[str, int] = {}
    prepacked_bytes = 0
    for module_name, experts in modules:
        for projection in PROJECTIONS:
            attribute = f"{projection}_proj"
            weight = getattr(experts, attribute)
            if not isinstance(weight, GgufQuantizedParameter):
                raise TypeError(
                    f"{_SUBJECT}: {module_name}.{attribute} is not a packed GGUF parameter"
                )
            quant_type = int(weight.quant_type)
            if isinstance(weight, MmbPrepackedParameter):
                already_prepacked += 1
            else:
                if quant_type not in MMB_QUANT_TYPES:
                    raise RuntimeError(
                        f"{_SUBJECT}: {module_name}.{attribute} is {_quant_name(quant_type)}, "
                        f"which has no grouped MMB kernel"
                    )
                logical_shape = weight.logical_shape
                out_features = int(logical_shape[-2])
                in_features = int(logical_shape[-1])
                _require_deployed(quant_type, projection, out_features, in_features)
                payload = weight.as_subclass(torch.Tensor)
                packed = prepack_mmb_weight(payload, quant_type)
                replacement = MmbPrepackedParameter(
                    packed.reshape(weight.shape), quant_type, weight.logical_shape
                )
                # Drop the canonical references before the assignment so the old buffer is
                # released as soon as the module stops pointing at it.
                del payload, packed, weight
                setattr(experts, attribute, replacement)
                prepacked_now += 1
            prepacked_bytes += getattr(experts, attribute).numel()
            by_projection[projection] += 1
            key = str(quant_type)
            quant_type_counts[key] = quant_type_counts.get(key, 0) + 1
        experts.__dict__[MMB_PREPACKED_ATTRIBUTE] = True
    return {
        "enabled": True,
        "profile": profile.name,
        "expert_modules": len(modules),
        "banks_prepacked": prepacked_now,
        "banks_already_prepacked": already_prepacked,
        "banks_total": prepacked_now + already_prepacked,
        "banks_by_projection": by_projection,
        "quant_type_counts": quant_type_counts,
        "prepacked_bytes": prepacked_bytes,
    }


def require_complete_mmb_prepack(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> None:
    """Fail closed unless the routed banks are in the layout the profile expects."""

    if not profile.routed_experts_mmb:
        require_complete_inventory(report, {"enabled": False}, subject=_SUBJECT)
        return
    require_complete_inventory(
        report,
        {
            "enabled": True,
            "expert_modules": profile.expert_modules,
            "banks_total": len(PROJECTIONS) * profile.expert_modules,
            "banks_by_projection": dict.fromkeys(PROJECTIONS, profile.expert_modules),
        },
        subject=_SUBJECT,
    )


def _bank_bytes(weight: GgufQuantizedParameter) -> int:
    """The canonical payload size of one expert bank, which the prepacked bank must match."""

    logical_shape = weight.logical_shape
    block_elements, block_bytes = GGML_BLOCK[int(weight.quant_type)]
    num_experts, out_features, in_features = (
        int(logical_shape[0]),
        int(logical_shape[-2]),
        int(logical_shape[-1]),
    )
    if in_features % block_elements:
        raise RuntimeError(
            f"{_SUBJECT}: bank in_features {in_features} is not a whole number of blocks"
        )
    return num_experts * out_features * (in_features // block_elements) * block_bytes


def canonical_bank(weight: GgufQuantizedParameter) -> torch.Tensor:
    """One prepacked bank in the canonical GGUF layout, as a plain uint8 tensor."""

    quant_type = int(weight.quant_type)
    logical_shape = weight.logical_shape
    num_experts, out_features, in_features = (
        int(logical_shape[0]),
        int(logical_shape[-2]),
        int(logical_shape[-1]),
    )
    prepacked = weight.as_subclass(torch.Tensor).reshape(num_experts, -1)
    return unpack_mmb_weight(prepacked, quant_type, out_features, in_features)


def audit_mmb_prepacked_banks(model: torch.nn.Module) -> dict[str, Any]:
    """Count the prepacked banks and prove the layout invariants the audit gates on."""

    modules = _expert_modules(model)
    banks = 0
    canonical_banks = 0
    modules_flagged = 0
    by_projection = dict.fromkeys(PROJECTIONS, 0)
    quant_type_counts: dict[str, int] = {}
    errors: list[str] = []
    for module_name, experts in modules:
        if experts.__dict__.get(MMB_PREPACKED_ATTRIBUTE, False):
            modules_flagged += 1
        for projection in PROJECTIONS:
            weight = getattr(experts, f"{projection}_proj")
            if not isinstance(weight, MmbPrepackedParameter):
                canonical_banks += 1
                continue
            banks += 1
            by_projection[projection] += 1
            key = str(int(weight.quant_type))
            quant_type_counts[key] = quant_type_counts.get(key, 0) + 1
            if int(weight.quant_type) not in MMB_QUANT_TYPES:
                errors.append(
                    f"{module_name}.{projection}_proj has {_quant_name(int(weight.quant_type))}"
                )
            expected = _bank_bytes(weight)
            observed = weight.numel() * weight.element_size()
            if observed != expected:
                errors.append(
                    f"{module_name}.{projection}_proj holds {observed} bytes, expected {expected}"
                )
            if not weight.as_subclass(torch.Tensor).is_contiguous():
                errors.append(f"{module_name}.{projection}_proj is not contiguous")
    if errors:
        raise RuntimeError(f"{_SUBJECT} audit failed: " + "; ".join(errors))
    return {
        "banks": banks,
        "canonical_banks": canonical_banks,
        "modules_flagged": modules_flagged,
        "by_projection": by_projection,
        "quant_type_counts": quant_type_counts,
        "expert_modules": len(modules),
    }


def require_complete_mmb_banks(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> None:
    """Fail closed unless every routed bank holds prepacked bytes and none stays canonical."""

    require_complete_inventory(
        report,
        {
            "banks": len(PROJECTIONS) * profile.expert_modules,
            "canonical_banks": 0,
            "modules_flagged": profile.expert_modules,
            "expert_modules": profile.expert_modules,
            "by_projection": dict.fromkeys(PROJECTIONS, profile.expert_modules),
        },
        subject=_SUBJECT,
    )


def _expert_bank_file_tensor(name: str) -> str:
    """Map one routed-expert parameter name to the GGUF tensor the file stores it as."""

    match = re.search(
        r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(gate|up|down)_proj$", name
    )
    if match is None:
        raise RuntimeError(
            f"{_SUBJECT}: {name!r} is not a routed-expert bank parameter"
        )
    layer, projection = int(match.group(1)), match.group(2)
    return f"blk.{layer}.ffn_{projection}_exps.weight"


def _read_file_tensor(
    gguf_path: Path,
    extra_files: Sequence[Path],
    tensor_name: str,
) -> torch.Tensor:
    header = read_gguf_header(str(gguf_path), [str(path) for path in extra_files])
    for info in header.tensors:
        if info.name != tensor_name:
            continue
        source = getattr(info, "file", None)
        path = Path(source.path) if source is not None else Path(header.path)
        data_start = (
            int(source.data_start) if source is not None else int(header.data_start)
        )
        payload = bytearray()
        fd = os.open(path, os.O_RDONLY)
        try:
            offset = data_start + int(info.offset)
            remaining = int(info.nbytes)
            while remaining:
                chunk = os.pread(fd, remaining, offset)
                if not chunk:
                    raise RuntimeError(
                        f"{_SUBJECT}: {tensor_name} ended early in {path}"
                    )
                payload.extend(chunk)
                offset += len(chunk)
                remaining -= len(chunk)
        finally:
            os.close(fd)
        return torch.frombuffer(payload, dtype=torch.uint8)
    raise RuntimeError(f"{_SUBJECT}: {tensor_name} is not in {gguf_path}")


def mmb_canonical_identity(model: torch.nn.Module) -> dict[str, Any]:
    """Identify one unpacked routed bank of every prepacked quant type.

    The identity is taken on the canonical layout, recovered with `unpack_mmb_weight`, so a gate
    can compare it across an update and against the checkpoint file without ever treating the
    prepacked bytes as a GGUF payload.
    """

    selected: dict[int, tuple[str, dict[str, Any]]] = {}
    for name, parameter in model.named_parameters():
        if not isinstance(parameter, MmbPrepackedParameter):
            continue
        quant_type = int(parameter.quant_type)
        if quant_type in selected:
            continue
        canonical = canonical_bank(parameter).detach().reshape(-1).cpu()
        chunk = min(canonical.numel(), 1024)
        middle = max((canonical.numel() - chunk) // 2, 0)
        sample = torch.cat(
            (canonical[:chunk], canonical[middle : middle + chunk], canonical[-chunk:])
        ).numpy()
        selected[quant_type] = (
            name,
            {
                "name": name,
                "sample_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
                "bytes": int(canonical.numel()),
                "quant_type": quant_type,
                "logical_shape": list(parameter.logical_shape),
            },
        )
    return {
        str(quant_type): entry
        for quant_type, (_name, entry) in sorted(selected.items())
    }


def verify_mmb_unpack_against_file(
    model: torch.nn.Module,
    gguf_path: Path,
    extra_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Prove one prepacked bank per quant type unpacks to the checkpoint's own payload bytes."""

    verified: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        if not isinstance(parameter, MmbPrepackedParameter):
            continue
        quant_type = int(parameter.quant_type)
        if str(quant_type) in verified:
            continue
        canonical = canonical_bank(parameter).detach().reshape(-1).cpu()
        file_tensor = _expert_bank_file_tensor(name)
        expected = _read_file_tensor(gguf_path, extra_files, file_tensor)
        if canonical.numel() != expected.numel() or not torch.equal(
            canonical.to(torch.uint8), expected
        ):
            raise RuntimeError(
                f"{_SUBJECT}: {name} does not unpack to the payload of {file_tensor}"
            )
        verified[str(quant_type)] = {
            "parameter": name,
            "file_tensor": file_tensor,
            "bytes": int(canonical.numel()),
            "canonical_sha256": hashlib.sha256(
                canonical.to(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        }
    return verified
