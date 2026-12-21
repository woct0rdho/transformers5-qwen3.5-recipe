"""Dense QSA forward and backward for the Qwen4-Exp training shapes.

At `S=2048` the indexer's selection is exhaustive, so the indexed-attention layers are ordinary
causal grouped-query attention: `head_dim` 256, a partial RoPE applied before the call, and a
per-head sigmoid gate on the attention output. This module owns exactly that contract for the
batches the training uses, plus the two geometries that reach it: 24 query heads over 2 KV heads
(`Qwen3.8-Flash-Next`) and 16 over 2 (`Qwen4-35B-A3B`).

The owners are the Gluon kernels in `qwen4_exp_qsa_gluon.py`: the forward kernel, the dK/dV owner
that also writes the bf16 `dS` tile to a triangular workspace, and the dQ owner that computes
`dQ = dS @ K` from that workspace as a single GEMM (the deterministic 5-GEMM backward). There is no
second implementation and no fallback: a batch, sequence length, dtype, head ratio or padding bound
the kernels do not serve raises, because the trainers and the audits only run the shapes they were
built for. Right padding is served natively through the per-sample `key_end` bound, and every
gradient element is written by exactly one program, so a replay is bit-identical.
"""

import math
from typing import Any

import torch

from qwen4_exp_qsa_gluon import (
    QSA_DKDV_CONFIG,
    QSA_DQ_CONFIG,
    QSA_FORWARD_CONFIG,
    qsa_dkdv_gluon,
    qsa_dq_gluon,
    qsa_ds_workspace,
    qsa_forward_gluon,
)

_SEQUENCE_LENGTH = 2048
_HEAD_DIM = 256
_QUERY_HEADS = 24
_KV_HEADS = 2
_GROUP_SIZE = _QUERY_HEADS // _KV_HEADS
_QUERY_FEATURES = _QUERY_HEADS * _HEAD_DIM
_SOFTMAX_SCALE = 1.0 / math.sqrt(_HEAD_DIM)
_SUPPORTED_BATCHES = frozenset({1, 4, 16})
_SUPPORTED_QUERY_HEADS = frozenset({16, 24})

# Exact-shape launch tables, one per batch so an audit can read the geometry the step actually ran.
_FORWARD_CONFIGS: dict[int, dict[str, Any]] = {
    batch: {
        "block_m": QSA_FORWARD_CONFIG["bm_tok"],
        "block_n": QSA_FORWARD_CONFIG["block_n"],
        "head_group": QSA_FORWARD_CONFIG["head_group"],
        "num_warps": QSA_FORWARD_CONFIG["num_warps"],
        "waves_per_eu": QSA_FORWARD_CONFIG["waves_per_eu"],
    }
    for batch in _SUPPORTED_BATCHES
}
_BACKWARD_CONFIGS: dict[int, dict[str, dict[str, Any]]] = {
    batch: {
        "dq": dict(QSA_DQ_CONFIG),
        "dkdv": dict(QSA_DKDV_CONFIG),
    }
    for batch in _SUPPORTED_BATCHES
}


def _require_int32_offsets(name: str, tensor: torch.Tensor) -> None:
    if tensor.numel() > 2**31 - 1:
        raise ValueError(
            f"{name} needs offsets beyond signed int32 ({tensor.numel()} elements)"
        )


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None,
    key_end: torch.Tensor | None,
) -> torch.Tensor:
    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if tensor.dim() != 4:
            raise ValueError(f"{name} must be a rank-4 BHSD tensor")
    batch = query.shape[0]
    if batch not in _SUPPORTED_BATCHES:
        raise ValueError(f"batch {batch} is not one of {sorted(_SUPPORTED_BATCHES)}")
    if query.shape[1] not in _SUPPORTED_QUERY_HEADS:
        raise ValueError(
            f"query must have one of {sorted(_SUPPORTED_QUERY_HEADS)} heads, got {query.shape[1]}"
        )
    if key.shape[1] != _KV_HEADS:
        raise ValueError(f"key must have {_KV_HEADS} heads, got {key.shape[1]}")
    if tuple(query.shape) != (batch, query.shape[1], _SEQUENCE_LENGTH, _HEAD_DIM):
        raise ValueError(
            f"query must be [{batch}, {query.shape[1]}, {_SEQUENCE_LENGTH}, {_HEAD_DIM}], "
            f"got {tuple(query.shape)}"
        )
    if tuple(key.shape) != (batch, _KV_HEADS, _SEQUENCE_LENGTH, _HEAD_DIM):
        raise ValueError(
            f"key must be [{batch}, {_KV_HEADS}, {_SEQUENCE_LENGTH}, {_HEAD_DIM}]"
        )
    if tuple(value.shape) != tuple(key.shape):
        raise ValueError("key and value must share a shape")
    if (
        query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
    ):
        raise ValueError("query, key and value must be bfloat16")
    # BHSD only, and contiguous. The kernels take every stride from the caller, so a transposed
    # layout would run, but a tile row is then `heads * head_dim` from the next instead of `head_dim`,
    # which measures slower end to end at every batch.
    if not (query.is_contiguous() and key.is_contiguous() and value.is_contiguous()):
        raise ValueError("query, key and value must be contiguous BHSD")
    if not (query.device == key.device == value.device):
        raise ValueError("query, key and value must share a device")
    if gate is not None:
        if tuple(gate.shape) != (batch, _SEQUENCE_LENGTH, query.shape[1] * _HEAD_DIM):
            raise ValueError(
                f"gate must be [{batch}, {_SEQUENCE_LENGTH}, {query.shape[1] * _HEAD_DIM}], "
                f"got {tuple(gate.shape)}"
            )
        if gate.dtype != torch.bfloat16 or not gate.is_contiguous():
            raise ValueError("gate must be contiguous bfloat16")
        if gate.device != query.device:
            raise ValueError("gate must share the query device")
    for name, tensor in (
        ("query", query),
        ("key", key),
        ("value", value),
        ("gate", gate),
    ):
        if tensor is not None:
            _require_int32_offsets(name, tensor)
    if key_end is None:
        key_end = torch.full(
            (batch,), _SEQUENCE_LENGTH, device=query.device, dtype=torch.int32
        )
    else:
        if tuple(key_end.shape) != (batch,) or key_end.dtype != torch.int32:
            raise ValueError(f"key_end must be int32 of shape [{batch}]")
        if key_end.device != query.device:
            raise ValueError("key_end must share the query device")
        if bool((key_end < 1).any()) or bool((key_end > _SEQUENCE_LENGTH).any()):
            raise ValueError(f"key_end values must be in [1, {_SEQUENCE_LENGTH}]")
    return key_end


def _qsa_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None,
    key_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads = query.shape[0], query.shape[1]
    output = torch.empty(
        (batch, _SEQUENCE_LENGTH, heads * _HEAD_DIM),
        device=query.device,
        dtype=query.dtype,
    )
    softmax_lse = torch.empty(
        (batch, heads, _SEQUENCE_LENGTH),
        device=query.device,
        dtype=torch.float32,
    )
    qsa_forward_gluon(query, key, value, gate, key_end, output, softmax_lse)
    return output, softmax_lse


def qwen4_exp_qsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None = None,
    key_end: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense causal QSA forward for the training shapes.

    Returns the attention output in the `o_proj` input layout `[B, S, heads * 256]` and the softmax
    LSE in `[B, heads, S]` FP32 for the backward. `gate` is `[B, S, heads * 256]` and is applied as
    `out * sigmoid(gate)` when given. `key_end` is `[B]` int32 and caps the visible keys per sample
    for right padding. The default is the full sequence.
    """
    key_end = _validate_inputs(query, key, value, gate, key_end)
    return _qsa_forward(query, key, value, gate, key_end)


def qwen4_exp_qsa_attention_configuration(
    query_heads: int = _QUERY_HEADS,
) -> dict[str, Any]:
    """The contract these kernels claim, for inventory and completeness checks."""
    if query_heads not in _SUPPORTED_QUERY_HEADS:
        raise ValueError(
            f"query heads {query_heads} is not one of {sorted(_SUPPORTED_QUERY_HEADS)}"
        )
    return {
        "batches": sorted(_SUPPORTED_BATCHES),
        "sequence_length": _SEQUENCE_LENGTH,
        "query_heads": query_heads,
        "supported_query_heads": sorted(_SUPPORTED_QUERY_HEADS),
        "kv_heads": _KV_HEADS,
        "head_dim": _HEAD_DIM,
        "group_size": query_heads // _KV_HEADS,
        "scale": _SOFTMAX_SCALE,
        "dtype": "bfloat16",
        "configs": {batch: dict(config) for batch, config in _FORWARD_CONFIGS.items()},
        "backward_configs": {
            batch: {kind: dict(config) for kind, config in batch_config.items()}
            for batch, batch_config in _BACKWARD_CONFIGS.items()
        },
    }


def _reference_qsa_attention_fp32(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None = None,
    key_end: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None,
    row_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blockwise FP32 oracle: exact causal softmax per head, in float32, never the kernel's math."""
    batch, heads, sequence, head_dim = query.shape
    kv_heads = key.shape[1]
    group_size = heads // kv_heads
    if key_end is None:
        key_end = torch.full((batch,), sequence, device=query.device, dtype=torch.int32)
    positions = torch.arange(sequence, device=query.device)
    if row_indices is None:
        row_indices = torch.arange(sequence, device=query.device)
    output = torch.empty(
        (batch, sequence, heads * head_dim), device=query.device, dtype=torch.float32
    )
    lse = torch.empty(
        (batch, heads, sequence), device=query.device, dtype=torch.float32
    )
    key_f32 = key.float().view(batch, kv_heads, 1, sequence, head_dim)
    value_f32 = value.float().view(batch, kv_heads, 1, sequence, head_dim)
    for start in range(0, row_indices.numel(), row_chunk):
        rows = row_indices[start : start + row_chunk]
        query_f32 = (
            query[:, :, rows, :].float().view(batch, kv_heads, group_size, -1, head_dim)
        )
        scores = torch.matmul(query_f32, key_f32.transpose(-1, -2)) * _SOFTMAX_SCALE
        scores = scores.reshape(batch, heads, -1, sequence)
        visible = positions[None, :] <= positions[rows][:, None]
        visible = visible[None, None, :, :] & (
            positions[None, None, None, :] < key_end[:, None, None, None]
        )
        scores = scores.masked_fill(~visible, float("-inf"))
        lse[:, :, rows] = torch.logsumexp(scores, dim=-1)
        probabilities = torch.softmax(scores, dim=-1).view(
            batch, kv_heads, group_size, -1, sequence
        )
        chunk = torch.matmul(probabilities, value_f32).reshape(
            batch, heads, -1, head_dim
        )
        if gate is not None:
            gate_chunk = (
                gate[:, rows, :]
                .float()
                .reshape(batch, -1, heads, head_dim)
                .transpose(1, 2)
            )
            chunk = chunk * torch.sigmoid(gate_chunk)
        output[:, rows, :] = chunk.transpose(1, 2).reshape(batch, -1, heads * head_dim)
    return output, lse


def _qsa_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    doutput: torch.Tensor,
    softmax_lse: torch.Tensor,
    key_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = query.shape[0]
    heads = query.shape[1]
    device = query.device
    dquery = torch.empty_like(query)
    dkey = torch.empty_like(key)
    dvalue = torch.empty_like(value)
    # The gate backward runs in `qwen4_exp_attention.py`, so `doutput` here is already the gradient
    # the attention output multiplies. This standalone test path computes the rowsum directly. The
    # model path fuses it into `qwen4_exp_qsa_prep._qsa_gate_delta_kernel`.
    delta = (
        (
            output.float().view(batch, _SEQUENCE_LENGTH, heads, _HEAD_DIM)
            * doutput.float().view(batch, _SEQUENCE_LENGTH, heads, _HEAD_DIM)
        )
        .sum(dim=-1)
        .transpose(1, 2)
        .contiguous()
    )
    ds_workspace = qsa_ds_workspace(batch, heads, _SEQUENCE_LENGTH, device)
    qsa_dkdv_gluon(
        query,
        key,
        value,
        doutput,
        delta,
        softmax_lse,
        key_end,
        dkey,
        dvalue,
        ds_workspace,
    )
    qsa_dq_gluon(ds_workspace, key, key_end, dquery)
    return dquery, dkey, dvalue, delta


class _QsaAttentionFunction(torch.autograd.Function):
    """Differentiable wrapper: the forward kernel, then Delta, dK/dV+dS and dQ from dS."""

    @staticmethod
    def forward(ctx, query, key, value, key_end):
        output, softmax_lse = _qsa_forward(query, key, value, None, key_end)
        ctx.save_for_backward(query, key, value, output, softmax_lse, key_end)
        return output

    @staticmethod
    def backward(ctx, doutput):  # ty: ignore[incompatible-method-override]
        query, key, value, output, softmax_lse, key_end = ctx.saved_tensors
        dquery, dkey, dvalue, _ = _qsa_backward(
            query, key, value, output, doutput.contiguous(), softmax_lse, key_end
        )
        return dquery, dkey, dvalue, None


def qwen4_exp_qsa_attention_autograd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_end: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable QSA attention: the forward kernel, then Delta, dK/dV+dS and dQ from dS.

    `key_end` is `[B]` int32 and caps the visible keys per sample. The default is the full sequence.
    Pad rows are expected to carry no loss, which is what the collator's masked labels give them, so
    their incoming gradient is zero and the backward skips their contribution. Their positions in
    `dQ`, `dK` and `dV` are still written as exact zeros by the owners, so a recycled allocation can
    never reach the next kernel.
    """
    key_end = _validate_inputs(query, key, value, None, key_end)
    return _QsaAttentionFunction.apply(query, key, value, key_end)
