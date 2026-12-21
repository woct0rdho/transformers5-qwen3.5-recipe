"""Instance-local Liger, FLA and project kernels for the Qwen4 norms.

Transformers can route both norm classes through the `kernels` hub, but that mapping is only
registered when a model is loaded with the opt-in `use_kernels=True`, and the `kernels-community/fla`
layer that owns the gated kernel is not part of this environment. TRL's `use_liger_kernel` would patch
the plain norms from `TrainingArguments`, which hides the decision in the trainer. This repository
installs the kernels on the module instances instead, so the exact configuration is visible to the
audit and to the trainer.

Semantics preserved:
- `Qwen4ExpTextRMSNorm` computes `x_norm * (1 + weight)` in FP32 and returns the input dtype. Liger's
  contract for that is `offset=1.0` and `casting_mode="gemma"`. `in_place=False` keeps the residual
  stream readable after the norm.
- The same class with a `group_size` normalizes each group of the last dimension on its own. Liger has
  no group dimension, so those sites run the grouped kernel below, which is `dX`-only and therefore
  requires the frozen weight the checkpoint has.
The 36 gated recurrent norms are not patched here: `gdn_fused_prep`'s head-major layer runs
`gdn_core.rms_norm_gated_head_major` on them directly, so this module never sees those sites and
patching them would install a forward nothing calls.

The 97 grouped norms inside the hyper-connections are served by that module's own forward, which owns
the whole module, so this module counts them as skipped. What it serves is the 48 plain norms (24
attention Q/K head, 24 indexer) and the three PLE grouped norms (the counts are the
`Qwen3.8-Flash-Next` ones. `Qwen4-35B-A3B` has 40, 30 and 81 in the same roles). The patched module
classes, parameter names, shapes and dtypes are unchanged, so PEFT serialization, the frozen-base
contract and the audit inventories stay valid.

The group width is read from the norm module. Both `qwen4exp` checkpoints set it to the hidden size,
2560 on `Qwen3.8-Flash-Next` and 2048 on `Qwen4-35B-A3B`. 2560 is not a power of two, so its tile is
the 4096-wide masked one. 2048 is, so the launch is an unmasked 2048-wide tile, one width less
register pressure and no predicate on the loads and stores.
"""

from typing import Any

import torch
import triton
import triton.language as tl
from liger_kernel.ops import LigerRMSNormFunction
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
    require_cuda_weight,
)
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile

# The `Qwen3.8-Flash-Next` inventories, kept as names for the tests. The gates read the profile.
_EXPECTED_RMSNORMS = QWEN38_FLASH_NEXT.plain_rmsnorms
_EXPECTED_GROUPED_RMSNORMS = QWEN38_FLASH_NEXT.grouped_rmsnorms
_EXPECTED_SKIPPED_HYPER_CONNECTION_RMSNORMS = (
    QWEN38_FLASH_NEXT.hyper_connection_rmsnorms
)
_SUBJECT = "Qwen4-Exp fused norm"
# The `Qwen3.8-Flash-Next` grouped geometry, which is what the tests build with. The kernels take
# the group from each module and serve both hidden sizes below.
_GROUP = QWEN38_FLASH_NEXT.hidden_size
_GROUPED_WIDTH = QWEN38_FLASH_NEXT.hidden_size * QWEN38_FLASH_NEXT.hc_count
_SUPPORTED_GROUPS = frozenset({2048, 2560})
_SUPPORTED_ROWS = frozenset({2048, 8192, 32768})
# One program per (row, group) pair. A group is 2560 wide, which is not a power of two, so the tile is
# 4096 with a mask. One launch configuration serves every supported row count.
_NUM_WARPS = 2
_NUM_STAGES = 1
_LIGER_OFFSET = 1.0
_LIGER_CASTING_MODE = "gemma"
_LIGER_IN_PLACE = False
_HYPER_CONNECTION_SUFFIX = ".hc_norm"
_REFERENCE_ATTRIBUTE = "_qwen4_rmsnorm_reference"


@triton.jit
def _grouped_rms_norm_forward_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    invr_ptr,
    eps,
    stride_row,
    groups,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < GROUP
    column = group * GROUP + offs
    if MASKED:
        x = tl.load(x_ptr + row * stride_row + column, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        x = tl.load(x_ptr + row * stride_row + column).to(tl.float32)
    invr = tl.rsqrt(tl.sum(x * x, axis=0) / GROUP + eps)
    tl.store(invr_ptr + row * groups + group, invr)
    if MASKED:
        weight = tl.load(weight_ptr + column, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + row * stride_row + column,
            (x * invr * (1.0 + weight)).to(out_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        weight = tl.load(weight_ptr + column).to(tl.float32)
        tl.store(
            out_ptr + row * stride_row + column,
            (x * invr * (1.0 + weight)).to(out_ptr.dtype.element_ty),
        )


@triton.jit
def _grouped_rms_norm_backward_kernel(
    dout_ptr,
    x_ptr,
    weight_ptr,
    invr_ptr,
    dx_ptr,
    stride_row,
    groups,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < GROUP
    column = group * GROUP + offs
    offset = row * stride_row + column
    invr = tl.load(invr_ptr + row * groups + group)
    if MASKED:
        x_norm = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32) * invr
        dout = tl.load(dout_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + column, mask=mask, other=0.0).to(tl.float32)
    else:
        x_norm = tl.load(x_ptr + offset).to(tl.float32) * invr
        dout = tl.load(dout_ptr + offset).to(tl.float32)
        weight = tl.load(weight_ptr + column).to(tl.float32)
    # The whole group is in this program, so the norm's mean is a register reduction and dX needs no
    # second pass over the stream. The scale vector belongs inside the reduction: it is free within a
    # group, so the unweighted `mean(dout * x_norm)` is the gradient of a different function.
    scaled_dout = (1.0 + weight) * dout
    coefficient = tl.sum(scaled_dout * x_norm, axis=0) / GROUP
    dx = invr * (scaled_dout - x_norm * coefficient)
    if MASKED:
        tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty))


def _rows_and_shapes(x: torch.Tensor, group: int) -> tuple[int, int, int]:
    rows = x.numel() // x.shape[-1]
    groups = x.shape[-1] // group
    return rows, groups, x.shape[-1]


def grouped_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, group: int
) -> torch.Tensor:
    """Grouped RMSNorm with the `(1 + weight)` contract the Qwen4 checkpoint uses."""

    return _GroupedRMSNormFunction.apply(x, weight, float(eps), int(group))


class _GroupedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float, group: int
    ) -> torch.Tensor:
        rows, groups, width = _rows_and_shapes(x, group)
        out = torch.empty_like(x)
        invr = torch.empty((rows, groups), dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(group)
        _grouped_rms_norm_forward_kernel[(rows, groups)](
            x,
            weight,
            out,
            invr,
            eps,
            width,
            groups,
            GROUP=group,
            BLOCK=block,
            MASKED=block != group,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
        ctx.save_for_backward(x, weight, invr)
        ctx.group = group
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):  # ty: ignore[incompatible-method-override]
        x, weight, invr = ctx.saved_tensors
        group = ctx.group
        rows, groups, width = _rows_and_shapes(x, group)
        # Autograd hands the incoming cotangent in whatever layout the next op produced, often an
        # expanded or otherwise strided tensor, and the kernel indexes rows with a linear stride.
        dout = dout.contiguous()
        dx = torch.empty_like(x)
        block = triton.next_power_of_2(group)
        _grouped_rms_norm_backward_kernel[(rows, groups)](
            dout,
            x,
            weight,
            invr,
            dx,
            width,
            groups,
            GROUP=group,
            BLOCK=block,
            MASKED=block != group,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
        return dx, None, None, None


def grouped_rms_norm_serves(
    x: torch.Tensor, weight: torch.Tensor, group_size: int | None
) -> bool:
    """Whether the grouped kernel serves this call as it stands.

    Anything outside this contract falls back to the module's own forward. The audit requires the
    predicate to be true on the loaded model, so a shape, dtype or frozen-weight mismatch shows up as
    a gate failure instead of a silent fall back to the reference.
    """

    if group_size not in _SUPPORTED_GROUPS:
        return False
    if not weight.is_floating_point() or weight.requires_grad:
        return False
    if weight.ndim != 1 or weight.numel() % group_size:
        return False
    if x.ndim == 0 or x.shape[-1] != weight.numel():
        return False
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return False
    return x.numel() // weight.numel() in _SUPPORTED_ROWS


def _liger_rmsnorm_forward(
    self: Qwen4ExpTextRMSNorm, hidden_states: torch.Tensor
) -> torch.Tensor:
    return LigerRMSNormFunction.apply(
        hidden_states,
        self.weight,
        self.eps,
        _LIGER_OFFSET,
        _LIGER_CASTING_MODE,
        _LIGER_IN_PLACE,
        None,
    )


def _grouped_rmsnorm_forward(
    self: Qwen4ExpTextRMSNorm, hidden_states: torch.Tensor
) -> torch.Tensor:
    group = self.group_size
    if group is None or not grouped_rms_norm_serves(hidden_states, self.weight, group):
        reference = getattr(self, _REFERENCE_ATTRIBUTE, None)
        if reference is None:
            raise RuntimeError(
                "Qwen4-Exp grouped RMSNorm has no reference forward to fall back to"
            )
        return reference(hidden_states)
    return grouped_rms_norm(hidden_states, self.weight, self.eps, group)


def _validate_rmsnorm(name: str, module: Qwen4ExpTextRMSNorm) -> None:
    require_cuda_weight(name, module, subject=_SUBJECT)


def _validate_grouped_rmsnorm(name: str, module: Qwen4ExpTextRMSNorm) -> None:
    require_cuda_weight(name, module, subject=_SUBJECT)
    if module.group_size is None:
        raise RuntimeError(f"Qwen4-Exp grouped RMSNorm {name!r} has no group size")


def _is_grouped_rmsnorm(name: str, module: Qwen4ExpTextRMSNorm) -> bool:
    del name
    return module.group_size is not None


def _is_plain_rmsnorm(name: str, module: Qwen4ExpTextRMSNorm) -> bool:
    del name
    return module.group_size is None


def _is_served_grouped_rmsnorm(name: str, module: Qwen4ExpTextRMSNorm) -> bool:
    del module
    return not name.endswith(_HYPER_CONNECTION_SUFFIX)


def _keep_reference(name: str, module: Qwen4ExpTextRMSNorm) -> None:
    """Keep the module's own forward, once, for the calls the grouped kernel does not serve.

    This runs on every pass, including passes over already-patched modules, so it must not capture the
    patched forward as its own reference.
    """

    if not hasattr(module, _REFERENCE_ATTRIBUTE):
        setattr(module, _REFERENCE_ATTRIBUTE, module.forward)


def _specs(profile: Qwen4ExpProfile) -> tuple[ModulePatchSpec[Any], ...]:
    grouped_width = profile.hidden_size * profile.hc_count

    def validate_grouped(name: str, module: Qwen4ExpTextRMSNorm) -> None:
        _validate_grouped_rmsnorm(name, module)
        if module.group_size != profile.hidden_size:
            raise RuntimeError(
                f"Qwen4-Exp grouped RMSNorm {name!r} has group size {module.group_size}, "
                f"expected {profile.hidden_size}"
            )
        if module.weight.numel() != grouped_width:
            raise RuntimeError(
                f"Qwen4-Exp grouped RMSNorm {name!r} is {module.weight.numel()} wide, "
                f"expected {grouped_width}"
            )

    return (
        ModulePatchSpec(
            module_type=Qwen4ExpTextRMSNorm,
            forward=_grouped_rmsnorm_forward,
            handled_key="grouped_rmsnorms",
            matches=_is_grouped_rmsnorm,
            accept=_is_served_grouped_rmsnorm,
            skip_key="skipped_hyper_connection_rmsnorms",
            validate=validate_grouped,
            prepare=_keep_reference,
        ),
        ModulePatchSpec(
            module_type=Qwen4ExpTextRMSNorm,
            forward=_liger_rmsnorm_forward,
            handled_key="rmsnorms",
            matches=_is_plain_rmsnorm,
            validate=_validate_rmsnorm,
        ),
    )


def configure_qwen4_exp_fused_norms(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Install the fused norm kernels on one loaded Qwen4-Exp model instance."""

    report = patch_module_forwards(model, _specs(profile))
    report["liger"] = {
        "offset": _LIGER_OFFSET,
        "casting_mode": _LIGER_CASTING_MODE,
        "in_place": _LIGER_IN_PLACE,
    }
    report["group"] = profile.hidden_size
    report["grouped_width"] = profile.hidden_size * profile.hc_count
    report["rows"] = sorted(_SUPPORTED_ROWS)
    return report


def require_complete_qwen4_exp_fused_norms(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> None:
    """Fail closed unless the fixed Qwen4-Exp norm inventory was handled."""

    require_complete_inventory(
        report,
        {
            "rmsnorms": profile.plain_rmsnorms,
            "grouped_rmsnorms": profile.grouped_rmsnorms,
            "skipped_hyper_connection_rmsnorms": profile.hyper_connection_rmsnorms,
            "group": profile.hidden_size,
            "grouped_width": profile.hidden_size * profile.hc_count,
        },
        subject=_SUBJECT,
    )
