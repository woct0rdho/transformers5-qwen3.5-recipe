"""Run the Qwen4-Exp QSA attention on the project's QSA kernels.

At `S = 2048` the twelve indexed-attention layers are dense causal grouped-query attention: 24 query
heads over 2 KV heads, `head_dim` 256, a partial RoPE rotation of 64 applied before the call, and a
sigmoid gate on the attention output. That is exactly the contract `qwen4_exp_qsa_attention_autograd`
implements, and it is what the model's own path reaches through masked SDPA.

The patch replaces the forward of each `Qwen4ExpTextAttention`. It skips the indexer entirely - its
selection is exhaustive at this length, which `audit_qwen4_exp_training_step.py`'s `qsa_indexer_skip`
phase proves against the module's own indexer - reads the per-sample key bound from the cumulative
counts the model hands the layer, and calls the kernels for the attention itself. Everything else in
the module forward is unchanged: the same projections, the same q/k RMSNorm, the same partial RoPE,
the same gate and the same `o_proj`.

There is no second path. A batch, sequence length, dtype or cache the fixed-shape kernels do not serve
raises, because the trainers and the audits only ever run the shapes the kernels were built for.
Right padding is served natively: the audit's collator masks the padded rows' labels, so their incoming
gradient is exactly zero, which is the contract the backward's pad handling assumes.
"""

from typing import Any

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    apply_rotary_pos_emb,
)

from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
)
from qwen4_exp_qsa_attention import qwen4_exp_qsa_attention_autograd

EXPECTED_QSA_LAYERS = 12
EXPECTED_SEQUENCE_LENGTH = 2048
EXPECTED_QUERY_HEADS = 24
EXPECTED_KV_HEADS = 2
EXPECTED_HEAD_DIM = 256
EXPECTED_QUERY_FEATURES = EXPECTED_QUERY_HEADS * EXPECTED_HEAD_DIM
SUPPORTED_BATCHES = frozenset({1, 4, 16})

_SUBJECT = "Qwen4-Exp QSA attention"
_MARKER = "_patched_qwen4_qsa_attention"
# Public alias: the indexer patch has to see whether this module's forward owns its attention.
ATTENTION_MARKER = _MARKER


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
    module: Qwen4ExpTextAttention,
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
    _require_served(self, hidden_states, cache)
    key_end = _key_end_from_mask(attention_mask)
    if key_end is None:
        raise RuntimeError(
            "the Qwen4-Exp QSA kernels need the model's cumulative-count attention mask"
        )

    # The model passes the full positions because the indexer needs them. The attention itself wants
    # the current window. The kernel takes the gate-free output in the `o_proj` input layout, so the
    # gate is applied here and nothing else changes relative to the module's own forward.
    current_length = hidden_states.shape[1]
    cos, sin = (value[:, -current_length:, :] for value in position_embeddings)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(
        1, 2
    )
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # The kernels take contiguous BHSD. The module's own path works on the transposed projection
    # views, so the three tensors are copied once here rather than converted per operand.
    query_states = query_states.contiguous()
    key_states = key_states.contiguous()
    value_states = value_states.contiguous()

    attn_output = qwen4_exp_qsa_attention_autograd(
        query_states, key_states, value_states, key_end
    )
    attn_output = attn_output * torch.sigmoid(gate)
    return self.o_proj(attn_output), None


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


def _validate_qwen4_attention(name: str, module: Qwen4ExpTextAttention) -> None:
    if module.head_dim != EXPECTED_HEAD_DIM:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has head dim {module.head_dim}, "
            f"expected {EXPECTED_HEAD_DIM}."
        )
    if module.num_key_value_groups != EXPECTED_QUERY_HEADS // EXPECTED_KV_HEADS:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has {module.num_key_value_groups} query heads per "
            f"KV head, expected {EXPECTED_QUERY_HEADS // EXPECTED_KV_HEADS}."
        )
    if float(module.attention_dropout) != 0.0:
        raise RuntimeError(
            f"Qwen4-Exp QSA attention {name!r} has dropout {module.attention_dropout}, expected 0."
        )


_SPECS = (
    ModulePatchSpec(
        module_type=Qwen4ExpTextAttention,
        forward=_qwen4_qsa_attention_forward,
        handled_key="attention_layers",
        validate=_validate_qwen4_attention,
        marker=_MARKER,
        freeze_weight=False,
    ),
)


def configure_qwen4_exp_qsa_attention(
    model: torch.nn.Module, *, sequence_length: int = EXPECTED_SEQUENCE_LENGTH
) -> dict[str, Any]:
    """Enable the QSA kernels on one already-loaded Qwen4-Exp model instance.

    The report carries the lengths the kernels serve, so an audit can fail closed when the run is
    outside them instead of quietly paying the reference path.
    """

    report = patch_module_forwards(model, _SPECS)
    report["sequence_length"] = EXPECTED_SEQUENCE_LENGTH
    report["batches"] = sorted(SUPPORTED_BATCHES)
    report["applied"] = sequence_length == EXPECTED_SEQUENCE_LENGTH
    return report


def require_complete_qwen4_exp_qsa_attention(
    report: dict[str, Any],
    *,
    expected_layers: int = EXPECTED_QSA_LAYERS,
    sequence_length: int | None = None,
) -> None:
    """Fail closed unless every Qwen4-Exp indexed attention layer was configured."""

    expected: dict[str, Any] = {
        "attention_layers": expected_layers,
        "sequence_length": EXPECTED_SEQUENCE_LENGTH,
    }
    if sequence_length is not None:
        expected["applied"] = sequence_length == EXPECTED_SEQUENCE_LENGTH
    require_complete_inventory(report, expected, subject=_SUBJECT)
