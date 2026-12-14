"""Instance-local Liger RMSNorm for Qwen3.5-MoE training.

Transformers wires both norms through the `kernels` hub, but the hub mapping is only registered
when a model is loaded with the opt-in `use_kernels=True`, and the `kernels-community/fla` layer
that owns the gated kernel is not part of this environment. TRL's `use_liger_kernel` would patch
the plain norms from `TrainingArguments`, which hides the decision in the trainer. This repository
installs both kernels here instead, on the module instances, so the exact configuration is visible
to the audit and to the trainer.

Semantics preserved:
- `Qwen3_5MoeRMSNorm` computes `x_norm * (1 + weight)` in FP32 and returns the input dtype.
  Liger's contract for that is `offset=1.0`, `casting_mode="gemma"`. `in_place=False` keeps the
  residual stream readable after the norm.
The 30 gated recurrent norms are not patched here: `gdn_fused_prep`'s head-major layer runs
`gdn_core.rms_norm_gated_head_major` on them directly, so this module never sees those sites and
patching them would install a forward nothing calls.

The patched module classes, parameter names, shapes, and dtypes are unchanged, so PEFT
serialization, the frozen-base contract, and the audit inventories stay valid. The shared
patching protocol lives in `module_patching.py`.
"""

from typing import Any

import torch
from liger_kernel.ops import LigerRMSNormFunction
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeRMSNorm,
)

from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
    require_cuda_weight,
)

# Text-only Qwen3.5-MoE: 40 input + 40 post-attention + 1 final + 10x2 Q/K head norms.
EXPECTED_RMSNORMS = 101
_SUBJECT = "Qwen3.5 fused norm"
_LIGER_OFFSET = 1.0
_LIGER_CASTING_MODE = "gemma"
_LIGER_IN_PLACE = False


def _liger_rmsnorm_forward(
    self: Qwen3_5MoeRMSNorm, hidden_states: torch.Tensor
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


def _validate_rmsnorm(name: str, module: Qwen3_5MoeRMSNorm) -> None:
    require_cuda_weight(name, module, subject=_SUBJECT)


_SPECS = (
    ModulePatchSpec(
        module_type=Qwen3_5MoeRMSNorm,
        forward=_liger_rmsnorm_forward,
        handled_key="rmsnorms",
        validate=_validate_rmsnorm,
    ),
)


def configure_qwen35_fused_norms(model: torch.nn.Module) -> dict[str, Any]:
    """Install the Liger RMSNorm on one loaded Qwen3.5-MoE model."""

    report = patch_module_forwards(model, _SPECS)
    report["liger"] = {
        "offset": _LIGER_OFFSET,
        "casting_mode": _LIGER_CASTING_MODE,
        "in_place": _LIGER_IN_PLACE,
    }
    return report


def require_complete_qwen35_fused_norms(
    report: dict[str, Any],
    *,
    expected_rmsnorms: int = EXPECTED_RMSNORMS,
) -> None:
    """Fail closed unless the fixed Qwen3.5-MoE norm inventory was handled."""

    require_complete_inventory(
        report,
        {
            "rmsnorms": expected_rmsnorms,
        },
        subject=_SUBJECT,
    )
