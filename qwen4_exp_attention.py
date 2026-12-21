"""Run the Qwen4-Exp QSA attention on the project's QSA kernels.

At `S = 2048` the indexed-attention layers are dense causal grouped-query attention: 24 query heads
over 2 KV heads (`Qwen3.8-Flash-Next`) or 16 over 2 (`Qwen4-35B-A3B`), `head_dim` 256, a partial RoPE
rotation of 64 applied before the call, and a sigmoid gate on the attention output. The patch replaces the whole `Qwen4ExpTextAttention` forward:
the three projections and `o_proj` stay, and everything between them - q/k RMSNorm, partial RoPE, the
attention kernel, the sigmoid gate, and their backward - is the fused chain in
`qwen4_exp_qsa_prep.qsa_prep_attention_autograd`, so no intermediate tensor is copied or transposed
outside the kernels.

The indexer is skipped entirely: its selection is exhaustive at this length, which
`audit_qwen4_exp_training_step.py`'s `qsa_indexer_skip` phase proves against the module's own indexer.
The per-sample key bound comes from the cumulative counts the model hands the layer.

There is no second path. A batch, sequence length, dtype or cache the fixed-shape kernels do not serve
raises, because the trainers and the audits only ever run the shapes the kernels were built for.
Right padding is served natively: the audit's collator masks the padded rows' labels, so their incoming
gradient is exactly zero, which is the contract the backward's pad handling assumes.
"""

from typing import Any

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention

from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
)
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile
from qwen4_exp_qsa_prep import qsa_prep_attention_autograd

# The `Qwen3.8-Flash-Next` count, kept as a name for the tests. The gates read the profile.
EXPECTED_QSA_LAYERS = QWEN38_FLASH_NEXT.qsa_layers
EXPECTED_SEQUENCE_LENGTH = 2048
EXPECTED_HEAD_DIM = 256
SUPPORTED_BATCHES = frozenset({1, 4, 16})
SUPPORTED_GROUP_SIZES = frozenset({8, 12})

_SUBJECT = "Qwen4-Exp QSA attention"
_MARKER = "_patched_qwen4_qsa_attention"


def _key_end_from_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    """The per-sample key bound the kernels take as `key_end`.

    The indexed-attention layer is handed the cumulative valid-token counts,
    `[batch, sequence + 1]` int, whose last entry per sample is the number of keys that sample may
    see. That is exactly the right-padding bound the kernels cap the visible keys with. Causality
    comes from the kernel's own loop bound.
    """

    if not torch.is_tensor(attention_mask):
        return None
    if attention_mask.dim() != 2 or attention_mask.shape[-1] not in (
        EXPECTED_SEQUENCE_LENGTH + 1,
        EXPECTED_SEQUENCE_LENGTH,
    ):
        raise RuntimeError(
            f"Qwen4-Exp indexed attention expects the cumulative counts "
            f"[batch, {EXPECTED_SEQUENCE_LENGTH + 1}], got "
            f"{tuple(attention_mask.shape)} of {attention_mask.dtype}"
        )
    if attention_mask.is_floating_point() or attention_mask.dtype == torch.bool:
        raise RuntimeError(
            "Qwen4-Exp indexed attention expects integer cumulative counts, got "
            f"{attention_mask.dtype}"
        )
    return attention_mask[:, -1].to(torch.int32)


def _require_served(
    hidden_states: torch.Tensor,
    cache: Cache | None,
) -> None:
    """Reject a call the fixed-shape kernels do not serve, instead of running another path."""

    if cache is not None:
        raise RuntimeError(
            "the Qwen4-Exp QSA kernels serve training only. A decode cache needs the model's path"
        )
    batch, sequence_length, _ = hidden_states.shape
    if batch not in SUPPORTED_BATCHES:
        raise RuntimeError(
            f"the Qwen4-Exp QSA kernels serve batches {sorted(SUPPORTED_BATCHES)}, got {batch}"
        )
    if sequence_length != EXPECTED_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"the Qwen4-Exp QSA kernels serve sequence length {EXPECTED_SEQUENCE_LENGTH}, "
            f"got {sequence_length}"
        )
    if hidden_states.dtype != torch.bfloat16:
        raise RuntimeError(
            f"the Qwen4-Exp QSA kernels serve bfloat16, got {hidden_states.dtype}"
        )


def _qwen4_qsa_attention_forward(
    self: Qwen4ExpTextAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache: Cache | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _require_served(hidden_states, cache)
    key_end = _key_end_from_mask(attention_mask)
    if key_end is None:
        raise RuntimeError(
            "the Qwen4-Exp QSA kernels need the model's cumulative-count attention mask"
        )

    # The model passes the full positions because the indexer needs them. The attention itself
    # wants the current window. `qsa_prep_attention_autograd` does the whole layer between the
    # projections and `o_proj`: q/k RMSNorm, partial RoPE, the attention kernel, the gate and its
    # backward, and the v/k transpose copies, with no extra passes over the tensors.
    current_length = hidden_states.shape[1]
    cos, sin = (value[:, -current_length:, :] for value in position_embeddings)
    input_shape = hidden_states.shape[:-1]
    q_proj_out = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2)
    k_proj_out = self.k_proj(hidden_states).view(*input_shape, -1, self.head_dim)
    v_proj_out = self.v_proj(hidden_states).view(*input_shape, -1, self.head_dim)

    attention_output = qsa_prep_attention_autograd(
        q_proj_out,
        k_proj_out,
        v_proj_out,
        self.q_norm.weight,
        self.k_norm.weight,
        cos,
        sin,
        key_end,
        float(self.q_norm.eps),
    )
    return self.o_proj(attention_output), None


def reference_attention_output(
    module: Qwen4ExpTextAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Run the module's own forward, the one the patch replaces.

    The patch replaces the instance's `forward`, so the class method is still the model's own path.
    The audit uses it to prove that the patched forward agrees with the model's SDPA chain on the
    same inputs, with a right-padded case included.
    """

    return Qwen4ExpTextAttention.forward(
        module, hidden_states, position_embeddings, attention_mask, None
    )[0]


def _validate_qwen4_attention(
    name: str, module: Qwen4ExpTextAttention, profile: Qwen4ExpProfile
) -> None:
    if module.head_dim != EXPECTED_HEAD_DIM:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has head dim {module.head_dim}, "
            f"expected {EXPECTED_HEAD_DIM}."
        )
    expected_group = profile.query_heads // profile.kv_heads
    if module.num_key_value_groups != expected_group:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has {module.num_key_value_groups} query heads per "
            f"KV head, expected {expected_group} for {profile.name}."
        )
    if module.num_key_value_groups not in SUPPORTED_GROUP_SIZES:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has {module.num_key_value_groups} query heads per "
            f"KV head, expected one of {sorted(SUPPORTED_GROUP_SIZES)}."
        )
    if float(module.attention_dropout) != 0.0:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has dropout {module.attention_dropout}, expected 0."
        )


def _specs(profile: Qwen4ExpProfile) -> tuple[ModulePatchSpec[Any], ...]:
    def validate(name: str, module: Qwen4ExpTextAttention) -> None:
        _validate_qwen4_attention(name, module, profile)

    return (
        ModulePatchSpec(
            module_type=Qwen4ExpTextAttention,
            forward=_qwen4_qsa_attention_forward,
            handled_key="attention_layers",
            validate=validate,
            marker=_MARKER,
            freeze_weight=False,
        ),
    )


def configure_qwen4_exp_qsa_attention(
    model: torch.nn.Module,
    *,
    sequence_length: int = EXPECTED_SEQUENCE_LENGTH,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Enable the QSA kernels on one already-loaded Qwen4-Exp model instance.

    The report carries the lengths the kernels serve, so an audit can fail closed when the run is
    outside them instead of quietly paying the reference path.
    """

    report = patch_module_forwards(model, _specs(profile))
    report["sequence_length"] = EXPECTED_SEQUENCE_LENGTH
    report["batches"] = sorted(SUPPORTED_BATCHES)
    report["applied"] = sequence_length == EXPECTED_SEQUENCE_LENGTH
    return report


def require_complete_qwen4_exp_qsa_attention(
    report: dict[str, Any],
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
    sequence_length: int | None = None,
) -> None:
    """Fail closed unless every Qwen4-Exp indexed attention layer was configured."""

    expected: dict[str, Any] = {
        "attention_layers": profile.qsa_layers,
        "sequence_length": EXPECTED_SEQUENCE_LENGTH,
    }
    if sequence_length is not None:
        expected["applied"] = sequence_length == EXPECTED_SEQUENCE_LENGTH
    require_complete_inventory(report, expected, subject=_SUBJECT)
