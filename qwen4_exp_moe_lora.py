"""Qwen4-Exp routed-expert LoRA on grouped MMQ with AITER factors.

`fast_moe_lora.py` owns the shared routed-expert adapter: routing plan, route gather, one
full-cover `group_sizes` vector, gate/up and down factor families through AITER `gmm`, factor
gradients through AITER `ptgmm`, and the route combine. The frozen base projections are its
default grouped-MMQ entry points, or the prepacked MMB entry points when the checkpoint's routed
banks were converted with `mmb_prepack.configure_mmb_prepack()` (`Qwen4-35B-A3B`, whose IQ2_XS and
IQ3_XXS experts have no grouped-MMQ decode. All six routed `(operation, quant_type)` combinations
are deployed for MMB at 16384 / 65536 / 262144 rows).

This module therefore only declares what is Qwen4-Exp-specific:
- the experts implementation name, registered on the model so `GgufExperts` dispatches here,
- the expert prior, which selects the measured AITER entries of `moe_gmm_configs.py` for the
  fitted route law of this checkpoint (`qwen3.8-learned` or `qwen4-35b-learned`),
- the regex-excluding target pattern this architecture is registered with, which the shared
  registration does not accept as a string,
- and the profile check that a checkpoint trained on MMB has its banks prepacked before the
  wrapper is built, so a forgotten prepack cannot silently run grouped MMQ on some layers.
"""

from typing import Any, cast

import torch
from peft import LoraConfig
from transformers.integrations.gguf.moe import ALL_GGUF_EXPERTS_FUNCTIONS, GgufExperts

from fast_moe_lora import (
    _LORA_WEIGHTS_KWARG,
    FastGgufMoeLora,
    _ExpertLoraWeights,
    gguf_mmq_aiter_lora_forward,
)
from mmb_prepack import MMB_PREPACKED_ATTRIBUTE
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile

QWEN4_EXP_EXPERTS_IMPLEMENTATION = "qwen4_exp_gguf_mmq_aiter_lora"
_GGUF_EXPERTS_TYPE = cast(type[Any], GgufExperts)


class Qwen4ExpGgufMoeLora(FastGgufMoeLora):
    """PEFT wrapper for all gate, up, and down adapters of one Qwen4-Exp MoE layer."""

    def forward(
        self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        adapter_names = kwargs.pop("adapter_names", None)
        lora_weights = self._active_lora_weights(adapter_names)
        experts = self.get_base_layer()
        if not isinstance(experts, _GGUF_EXPERTS_TYPE):
            raise TypeError(
                "Qwen4-Exp expert LoRA requires GgufExperts, got "
                f"{type(experts).__name__}."
            )
        if experts.config._experts_implementation != QWEN4_EXP_EXPERTS_IMPLEMENTATION:
            raise RuntimeError(
                "Qwen4-Exp expert LoRA requires experts_implementation="
                f"{QWEN4_EXP_EXPERTS_IMPLEMENTATION!r}, "
                f"got {experts.config._experts_implementation!r}."
            )
        kwargs[_LORA_WEIGHTS_KWARG] = lora_weights
        return self.base_layer(hidden_states, *args, **kwargs)


def qwen4_exp_gguf_mmq_aiter_lora_forward(
    self: Any,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    _gguf_moe_lora_weights: _ExpertLoraWeights | None = None,
) -> torch.Tensor:
    """Run packed grouped base MMQ and AITER LoRA grouped MM."""

    if not isinstance(self, _GGUF_EXPERTS_TYPE):
        raise TypeError(
            f"{QWEN4_EXP_EXPERTS_IMPLEMENTATION} requires GgufExperts, "
            f"got {type(self).__name__}."
        )
    return gguf_mmq_aiter_lora_forward(
        self,
        hidden_states,
        top_k_index,
        top_k_weights,
        _gguf_moe_lora_weights,
    )


def register_qwen4_exp_moe_lora(
    lora_config: LoraConfig,
    model: torch.nn.Module,
    *,
    expert_prior: str,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> LoraConfig:
    """Register the grouped-MMQ expert backend and bind one routed law.

    The law is declared by the checkpoint's owner, never inferred: Qwen3.8-Flash-Next passes
    `qwen3.8-learned` and Qwen4-35B-A3B passes `qwen4-35b-learned`. Both are 256- or 512-expert
    top-k laws of `expert_distribution_prior.py`, and the prior selects the exact-target GMM and PTGMM
    entries of `moe_gmm_configs.py`. A profile that runs its routed banks on MMB requires them to
    be prepacked already. `configure_mmb_prepack` is the only thing that sets that flag.
    """

    register = getattr(lora_config, "_register_custom_module", None)
    if register is None:
        raise RuntimeError(
            "This PEFT version has no LoraConfig._register_custom_module API. "
            "Cannot install the Qwen4-Exp expert LoRA without a global monkey patch."
        )
    if lora_config.target_parameters:
        raise ValueError(
            "Persistent GGUF expert LoRA targets the complete 'experts' module, not target_parameters."
        )
    if not isinstance(lora_config.target_modules, str):
        raise TypeError(
            "Qwen4-Exp LoRA uses one explicit pattern that selects the complete 'experts' module."
        )
    if "experts" not in lora_config.target_modules:
        raise TypeError(
            "The explicit target pattern must select the complete 'experts' module."
        )
    ALL_GGUF_EXPERTS_FUNCTIONS[QWEN4_EXP_EXPERTS_IMPLEMENTATION] = (
        qwen4_exp_gguf_mmq_aiter_lora_forward
    )
    cast(Any, model).set_experts_implementation(QWEN4_EXP_EXPERTS_IMPLEMENTATION)
    # The prior selects the exact-target GMM and PTGMM entries of moe_gmm_configs.py.
    for module in model.modules():
        if isinstance(module, _GGUF_EXPERTS_TYPE):
            if profile.routed_experts_mmb and not module.__dict__.get(
                MMB_PREPACKED_ATTRIBUTE, False
            ):
                raise RuntimeError(
                    f"{profile.name} runs its routed experts on prepacked MMB kernels, but "
                    "this expert module is not prepacked. Call configure_mmb_prepack() "
                    "after loading the checkpoint and before injecting adapters."
                )
            module.__dict__["_aiter_expert_prior"] = expert_prior
    register({GgufExperts: Qwen4ExpGgufMoeLora})
    return lora_config
