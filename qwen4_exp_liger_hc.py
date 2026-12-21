"""Fused kernels for the Qwen4 hyper-connections and their residual injections.

The module's reference forward runs the grouped RMSNorm, two frozen packed projections with their
SiLU/sigmoid chain, the stream multiply and mean, and the 4-row `block_inject_weight` projection as
separate eager ops. `qwen4_exp_hc_fused.py` replaces that whole chain with one custom autograd
Function and a fixed kernel schedule. This module installs the patched forward on the module
instances and gates the inventory. The old grouped-norm-only path stays as the fallback for
geometries or weight layouts the fused Function does not serve (for example the floating
hyper-connection projections of `Qwen3.8-Flash-Next` or the plain `nn.Linear` modules the unit
tests build), and the module's own forward stays as the final reference.

The residual injection in `Qwen4ExpTextDecoderLayer.forward` (multiply `hidden_states` by the four
injection weights, flatten and add to the residual stream) sits outside the `GatedResidual` module
span, so the same module also installs a decoder-layer forward that routes both injection sites
through the fused injection Function while keeping the layer's gradient checkpointing contract
(the original class wraps `forward` at class creation time, so an instance forward must call
`self._gradient_checkpointing_func` itself).
"""

from functools import partial
from typing import Any, cast

import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
)

from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
)
from qwen4_exp_fused_norms import grouped_rms_norm
from qwen4_exp_hc_fused import (
    fused_hyper_connection_forward,
    fused_injection,
    hc_fused_serves,
    hc_injection_serves,
    hc_norm_serves,
)
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile

# The `Qwen3.8-Flash-Next` geometry, kept as names for the tests. The gates read the profile.
# `Qwen4-35B-A3B` has 4 streams of 2048 (flat 8192) and 81 sites.
_HC = QWEN38_FLASH_NEXT.hc_count
_HIDDEN = QWEN38_FLASH_NEXT.hidden_size
_FLAT = _HC * _HIDDEN
_EXPECTED_CONNECTIONS = QWEN38_FLASH_NEXT.hyper_connections
_SUBJECT = "Qwen4-Exp hyper-connections"
_MARKER = "_patched_qwen4_hc_norm"
_REFERENCE_ATTRIBUTE = "_qwen4_hc_forward_reference"
_DECODER_SUBJECT = "Qwen4-Exp decoder-layer injection"
_DECODER_MARKER = "_patched_qwen4_hc_injection"
_DECODER_REFERENCE_ATTRIBUTE = "_qwen4_decoder_forward_reference"


def _qwen4_hc_norm_forward(
    self: Qwen4ExpTextGatedResidual, hyper_input: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grouped-norm-only fast path kept for served-norm, non-fused weight layouts."""

    hc_count = self.hc_count
    hidden_size = self.hidden_size
    group = self.hc_norm.group_size
    if group is None:
        raise RuntimeError("Qwen4-Exp hyper-connection has no norm group size")
    hyper_input_normed = grouped_rms_norm(
        hyper_input, self.hc_norm.weight, self.hc_norm.eps, group
    )
    input_mix_weight = torch.nn.functional.silu(
        self.input_mix_weight_down(hyper_input_normed) / hc_count
    )
    input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
    input_mix_weight = input_mix_weight.unflatten(-1, (hc_count, hidden_size))
    mixed_input = (
        input_mix_weight * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))
    ).mean(dim=-2)
    if self.block_inject_weight is None:
        return mixed_input
    injection_weights = 2 * torch.sigmoid(
        self.block_inject_weight(hyper_input_normed) / hc_count
    )
    return mixed_input, hyper_input, injection_weights


def _qwen4_hc_forward(
    self: Qwen4ExpTextGatedResidual, hyper_input: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reference = getattr(self, _REFERENCE_ATTRIBUTE, None)
    if reference is None:
        raise RuntimeError(
            "Qwen4-Exp hyper-connection has no reference forward to fall back to"
        )
    if hc_fused_serves(self, hyper_input):
        return fused_hyper_connection_forward(self, hyper_input)
    if not hc_norm_serves(self, hyper_input):
        return reference(hyper_input)
    return _qwen4_hc_norm_forward(self, hyper_input)


def reference_hc_output(
    module: Qwen4ExpTextGatedResidual, hyper_input: torch.Tensor
) -> Any:
    """Run the module's own forward, the one the patch replaces.

    The audit uses this to prove the fused path agrees with the module's reference on real
    activations, forward and backward.
    """

    reference = getattr(module, _REFERENCE_ATTRIBUTE, None)
    if reference is None:
        raise RuntimeError(
            "Qwen4-Exp hyper-connection was not patched, so it has no reference forward"
        )
    return reference(hyper_input)


def _validate_qwen4_hc(
    name: str, module: Qwen4ExpTextGatedResidual, profile: Qwen4ExpProfile
) -> None:
    if module.hc_count != profile.hc_count or module.hidden_size != profile.hidden_size:
        raise RuntimeError(
            f"Qwen4-Exp hyper-connection {name!r} has {module.hc_count} streams of "
            f"{module.hidden_size}, expected {profile.hc_count} of {profile.hidden_size}."
        )
    if module.hc_norm.group_size != module.hidden_size:
        raise RuntimeError(
            f"Qwen4-Exp hyper-connection {name!r} norm group {module.hc_norm.group_size} "
            f"does not match hidden size {module.hidden_size}."
        )
    flat = profile.hc_count * profile.hidden_size
    if module.hc_norm.weight.numel() != flat:
        raise RuntimeError(
            f"Qwen4-Exp hyper-connection {name!r} norm has "
            f"{module.hc_norm.weight.numel()} weights, expected {flat}."
        )


def _prepare_qwen4_hc(name: str, module: Qwen4ExpTextGatedResidual) -> None:
    """Keep the module's own forward, once, before it is replaced.

    This runs on every pass, including passes over already-patched modules, so it must not capture
    the patched forward as its own reference.
    """

    if not hasattr(module, _REFERENCE_ATTRIBUTE):
        setattr(module, _REFERENCE_ATTRIBUTE, module.forward)


def _specs(profile: Qwen4ExpProfile) -> tuple[ModulePatchSpec[Any], ...]:
    def validate(name: str, module: Qwen4ExpTextGatedResidual) -> None:
        _validate_qwen4_hc(name, module, profile)

    return (
        ModulePatchSpec(
            module_type=Qwen4ExpTextGatedResidual,
            forward=_qwen4_hc_forward,
            handled_key="hyper_connections",
            validate=validate,
            prepare=_prepare_qwen4_hc,
            marker=_MARKER,
            freeze_weight=False,
        ),
    )


def configure_qwen4_exp_hc_norm(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Install the fused hyper-connection forward on one loaded Qwen4-Exp model instance."""

    report = patch_module_forwards(model, _specs(profile))
    report["group_size"] = profile.hidden_size
    report["flat_size"] = profile.hc_count * profile.hidden_size
    return report


def require_complete_qwen4_exp_hc_norm(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> None:
    """Fail closed unless every hyper-connection was configured."""

    require_complete_inventory(
        report,
        {
            "hyper_connections": profile.hyper_connections,
            "group_size": profile.hidden_size,
            "flat_size": profile.hc_count * profile.hidden_size,
        },
        subject=_SUBJECT,
    )


def _inject_reference(
    hidden_states: torch.Tensor,
    injection_weights: torch.Tensor,
    hyper_input: torch.Tensor,
) -> torch.Tensor:
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def _inject_fused_if_served(
    module: Qwen4ExpTextDecoderLayer,
    hidden_states: torch.Tensor,
    injection_weights: torch.Tensor,
    hyper_input: torch.Tensor,
) -> torch.Tensor:
    if hc_injection_serves(module, hidden_states, injection_weights, hyper_input):
        return fused_injection(hidden_states, injection_weights, hyper_input)
    return _inject_reference(hidden_states, injection_weights, hyper_input)


def _qwen4_decoder_body(
    self: Qwen4ExpTextDecoderLayer,
    hidden_states: torch.Tensor,
    position_embeddings: Any,
    attention_mask: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any = None,
    ple_input_ids: torch.LongTensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if self.ple is not None:
        hidden_states = hidden_states + self.ple(
            hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
        )
    hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(
        hidden_states
    )
    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states, cache=cache, attention_mask=conv_mask, **kwargs
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    hidden_states = _inject_fused_if_served(
        self, hidden_states, injection_weights, hyper_input
    )
    hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(
        hidden_states
    )
    hidden_states = self.mlp(hidden_states)
    return _inject_fused_if_served(self, hidden_states, injection_weights, hyper_input)


def _qwen4_decoder_forward(
    self: Qwen4ExpTextDecoderLayer,
    hidden_states: torch.Tensor,
    position_embeddings: Any,
    attention_mask: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any = None,
    ple_input_ids: torch.LongTensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    reference = getattr(self, _DECODER_REFERENCE_ATTRIBUTE, None)
    if reference is None:
        raise RuntimeError(
            "Qwen4-Exp decoder layer has no reference forward to fall back to"
        )
    body_kwargs = dict(kwargs)
    if (
        getattr(self, "gradient_checkpointing", False)
        and self.training
        and torch.is_grad_enabled()
    ):
        if not getattr(self, "_can_checkpoint_with_cache", False):
            if cache is not None:
                cache = None
            if body_kwargs.get("use_cache"):
                body_kwargs["use_cache"] = False
            if body_kwargs.get("layer_past") is not None:
                body_kwargs["layer_past"] = None
        body_kwargs.update(
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            cache=cache,
            ple_input_ids=ple_input_ids,
        )
        checkpoint_function = cast("Any", self._gradient_checkpointing_func)
        return checkpoint_function(
            partial(_qwen4_decoder_body, self, **body_kwargs),
            hidden_states,
            position_embeddings,
        )
    return _qwen4_decoder_body(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=attention_mask,
        conv_mask=conv_mask,
        cache=cache,
        ple_input_ids=ple_input_ids,
        **kwargs,
    )


def _validate_qwen4_decoder_layer(
    name: str, module: Qwen4ExpTextDecoderLayer, profile: Qwen4ExpProfile
) -> None:
    for attribute in ("attn_hyper_connection", "mlp_hyper_connection"):
        connection = getattr(module, attribute, None)
        if not isinstance(connection, Qwen4ExpTextGatedResidual):
            raise TypeError(
                f"Qwen4-Exp decoder layer {name!r} has no {attribute} GatedResidual"
            )
        _validate_qwen4_hc(f"{name}.{attribute}", connection, profile)


def _prepare_qwen4_decoder_layer(name: str, module: Qwen4ExpTextDecoderLayer) -> None:
    if not hasattr(module, _DECODER_REFERENCE_ATTRIBUTE):
        setattr(module, _DECODER_REFERENCE_ATTRIBUTE, module.forward)


def configure_qwen4_exp_hc_injection(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Install the fused residual-injection forward on the Qwen4-Exp decoder layers."""

    def validate(name: str, module: Qwen4ExpTextDecoderLayer) -> None:
        _validate_qwen4_decoder_layer(name, module, profile)

    spec = ModulePatchSpec(
        module_type=Qwen4ExpTextDecoderLayer,
        forward=_qwen4_decoder_forward,
        handled_key="decoder_layers",
        validate=validate,
        prepare=_prepare_qwen4_decoder_layer,
        marker=_DECODER_MARKER,
        freeze_weight=False,
    )
    report = patch_module_forwards(model, (spec,))
    report["hidden_size"] = profile.hidden_size
    report["hc_count"] = profile.hc_count
    return report


def injection_patch_installed(module: Qwen4ExpTextDecoderLayer) -> bool:
    """Whether the fused residual-injection forward was installed on this layer."""

    return bool(getattr(module, _DECODER_MARKER, False))


def require_complete_qwen4_exp_hc_injection(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> None:
    """Fail closed unless every decoder layer was configured."""

    require_complete_inventory(
        report,
        {
            "decoder_layers": profile.decoder_layers,
            "hidden_size": profile.hidden_size,
            "hc_count": profile.hc_count,
        },
        subject=_DECODER_SUBJECT,
    )
