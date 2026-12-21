"""Architecture-owned audit passes shared by the two `qwen4exp` audits.

`Qwen3.8-Flash-Next` and `Qwen4-35B-A3B` are two checkpoints of one architecture: the module
classes, the patched forwards, the kernel wiring and the reference oracles are the same code. The
passes that compare a patched forward against the model's own, or that read an inventory off the
wiring modules, are therefore architecture-owned and live here once. The per-checkpoint constants
arrive through `qwen4_exp_profiles.Qwen4ExpProfile`. A clone would duplicate every correctness fix
to two places.

The checkpoint-owned parts stay in each audit: the argument defaults, the static-configuration
block, the gate order in `main()`, the load inventory expectations, the accepted baselines.
"""

import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.modules import (
    GgufEmbedding,
    GgufQwen4ExpIndexerLinear,
)
from transformers.integrations.gguf.reader import read_gguf_header
from transformers.masking_utils import build_selection_mask, create_compression_mask
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRMSNormGated,
    Qwen4ExpTextTopKRouter,
)

from fast_lora import FastGgufLoraLinear, FastLoraLinear
from gdn_core import rms_norm_gated_head_major
from ple_disk_residency import disk_state
from qwen4_exp_attention import reference_attention_output
from qwen4_exp_fused_norms import (
    grouped_rms_norm,
    grouped_rms_norm_serves,
)
from qwen4_exp_hc_fused import (
    fused_injection,
    hc_fused_serves,
    hc_injection_serves,
    hc_norm_serves,
)
from qwen4_exp_liger_hc import injection_patch_installed, reference_hc_output
from qwen4_exp_lora import is_qwen4_exp_target
from qwen4_exp_moe_lora import QWEN4_EXP_EXPERTS_IMPLEMENTATION, Qwen4ExpGgufMoeLora
from qwen4_exp_profiles import QWEN38_FLASH_NEXT, Qwen4ExpProfile

# `qwen4exp` checkpoints carry one PLE site. Its index and table geometry are the profile's.
_PLE_SITES = 1
# ggml float types that reach the recurrent projections (F32, F16, BF16).
_GGUF_FLOAT_DTYPES = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}

# Fragments that must never carry a trainable adapter on this architecture.
_FORBIDDEN_TRAINABLE_FRAGMENTS = (
    ".self_attn.indexer.",
    ".ple.",
    "hyper_connection",
    ".mlp.gate.",
    ".shared_expert_gate.",
    "embed_tokens",
    "lm_head",
    "A_log",
    "dt_bias",
    ".conv1d.",
    "norm",
)


def packed_identity(name: str, parameter: GgufQuantizedParameter) -> dict[str, Any]:
    """Identify one packed payload so an update cannot silently rewrite it."""

    payload = parameter.as_subclass(torch.Tensor).detach().reshape(-1)
    chunk = min(payload.numel(), 1024)
    middle = max((payload.numel() - chunk) // 2, 0)
    sample = torch.cat(
        (
            payload[:chunk].cpu(),
            payload[middle : middle + chunk].cpu(),
            payload[-chunk:].cpu(),
        )
    ).numpy()
    return {
        "name": name,
        "data_ptr": parameter.data_ptr(),
        "version": parameter._version,
        "sample_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        "bytes": parameter.numel() * parameter.element_size(),
        "quant_type": int(parameter.quant_type),
        "logical_shape": list(parameter.logical_shape),
    }


def audit_ple_table(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Validate the single PLE site, its n-gram table, and the table's frozen state."""

    ple_layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextPLELayer)
    ]
    errors = []
    if len(ple_layers) != _PLE_SITES:
        errors.append(f"expected {_PLE_SITES} PLE sites, found {len(ple_layers)}")
    name, layer = ple_layers[0]
    expected_name = f"model.layers.{profile.ple_layer_index}.ple"
    if not name.endswith(expected_name):
        errors.append(f"PLE site is {name!r}, expected a site at {expected_name!r}")
    embedding = layer.ple_embedding
    table = embedding.ngram_embedding
    weight = table.weight
    if not isinstance(table, GgufEmbedding):
        errors.append(
            f"PLE n-gram table is {type(table).__name__}, expected GgufEmbedding"
        )
    state = disk_state()
    if state is not None:
        # The payload is in the file: the parameter is an empty placeholder and the table's geometry is the
        # one the reader resolved from the checkpoint header.
        if weight.numel():
            errors.append(
                f"PLE table still holds {weight.numel()} payload bytes while it is served from disk"
            )
        if int(state.geometry.ggml_type) != profile.ple_table_quant_type:
            errors.append(
                f"PLE table quant type is {int(state.geometry.ggml_type)}, "
                f"expected {profile.ple_table_quant_type}"
            )
        if (state.geometry.rows, state.geometry.columns) != (
            profile.ple_table_rows,
            profile.ple_table_dim,
        ):
            errors.append(
                f"PLE table is [{state.geometry.rows}, {state.geometry.columns}], "
                f"expected {[profile.ple_table_rows, profile.ple_table_dim]}"
            )
    elif not isinstance(weight, GgufQuantizedParameter):
        errors.append("PLE n-gram table is not a packed parameter")
    else:
        if int(weight.quant_type) != profile.ple_table_quant_type:
            errors.append(
                f"PLE table quant type is {int(weight.quant_type)}, "
                f"expected {profile.ple_table_quant_type}"
            )
        if list(weight.logical_shape) != [
            profile.ple_table_rows,
            profile.ple_table_dim,
        ]:
            errors.append(
                f"PLE table logical shape is {list(weight.logical_shape)}, "
                f"expected {[profile.ple_table_rows, profile.ple_table_dim]}"
            )
    if (
        table.num_embeddings != profile.ple_table_rows
        or table.embedding_dim != profile.ple_table_dim
    ):
        errors.append(
            f"PLE table is [{table.num_embeddings}, {table.embedding_dim}], "
            f"expected {[profile.ple_table_rows, profile.ple_table_dim]}"
        )
    if weight.requires_grad:
        errors.append("PLE n-gram table must stay frozen")
    if embedding.ngram_size != profile.ple_ngram_size:
        errors.append(
            f"PLE ngram_size is {embedding.ngram_size}, expected {profile.ple_ngram_size}"
        )
    if embedding.heads_per_ngram != profile.ple_heads_per_ngram:
        errors.append(
            f"PLE heads_per_ngram is {embedding.heads_per_ngram}, "
            f"expected {profile.ple_heads_per_ngram}"
        )
    if errors:
        raise RuntimeError("Qwen4-Exp PLE audit failed: " + "; ".join(errors))
    return {
        "site": name,
        "decoder_layer_index": profile.ple_layer_index,
        "ngram_size": embedding.ngram_size,
        "heads_per_ngram": embedding.heads_per_ngram,
        "context_len": embedding.context_len,
        "head_vocab_sizes": len(embedding.head_vocab_sizes),
        "table_rows": table.num_embeddings,
        "table_dim": table.embedding_dim,
        "table_quant_type": int(weight.quant_type)
        if state is None
        else int(state.geometry.ggml_type),
        "table_payload_bytes": state.geometry.nbytes
        if (state := disk_state()) is not None
        else weight.numel() * weight.element_size(),
        "table_disk_backed": state is not None,
        "identity": state.identity
        if state is not None
        else packed_identity(f"{name}.ple_embedding.ngram_embedding.weight", weight),
    }


def audit_qsa_indexer_skip(
    model: torch.nn.Module,
    config: Any,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Prove the premise the QSA kernels rely on: the selection is the causal-padding set.

    The QSA attention patch replaces the whole module forward, so it never runs the indexer and never
    builds a selection. What licenses that is this: at this length the module's own selection covers
    exactly the causal-minus-padding set, which the kernels apply from their own loop bounds. The gate
    builds the model's real cumulative-count compression mask, runs the module's own indexer,
    scatters its indices with the attention's own `build_selection_mask`, and compares the result
    against the causal-plus-padding set. Rows the collator pads out carry no gradient and are not
    compared.
    """

    text_config = getattr(config, "text_config", config)
    indexers = [
        (name, module)
        for name, module in model.named_modules()
        if name.endswith(".self_attn.indexer")
    ]
    if len(indexers) != profile.qsa_layers:
        raise RuntimeError(
            f"expected {profile.qsa_layers} QSA indexers, found {len(indexers)}"
        )
    name, indexer = indexers[0]
    hidden_size = int(text_config.hidden_size)
    head_dim = int(text_config.head_dim)
    rope_parameters = getattr(text_config, "rope_parameters", None) or {}
    rotary_dim = int(head_dim * rope_parameters.get("partial_rotary_factor", 1.0))
    if rotary_dim > int(indexer.index_head_dim):
        raise RuntimeError(
            f"Qwen4-Exp attention rotary dim {rotary_dim} does not fit the index head "
            f"{indexer.index_head_dim}"
        )
    parameter = next(indexer.parameters())
    device, dtype = parameter.device, parameter.dtype
    generator = torch.Generator(device="cpu").manual_seed(19_260_817)
    hidden_states = torch.randn(
        (1, sequence_length, hidden_size), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    cos = torch.randn(
        (1, sequence_length, rotary_dim), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    sin = torch.randn(
        (1, sequence_length, rotary_dim), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    positions = torch.arange(sequence_length, device=device)
    causal = positions[:, None] >= positions[None, :]
    cases = {
        "all_visible": torch.ones(
            (1, sequence_length), dtype=torch.bool, device=device
        ),
        "right_padded": (positions < sequence_length - 64)[None, :],
    }
    report: dict[str, Any] = {"indexer": name, "sequence_length": sequence_length}
    for label, valid in cases.items():
        compression_mask = create_compression_mask(
            config,
            hidden_states,
            valid,
            group_size=int(indexer.compress_ratio),
        )
        indices = indexer(hidden_states, (cos, sin), compression_mask, None)
        selected = build_selection_mask(indices, sequence_length)
        # `build_selection_mask` keeps the selection's leading shape, which for this module is
        # `[batch, sequence]` with no head axis, so the causal reference has to match it.
        expected = causal[None] & valid[:, None, :]
        if selected.shape != expected.shape:
            raise RuntimeError(
                f"QSA indexer selection is {tuple(selected.shape)}, "
                f"expected {tuple(expected.shape)}"
            )
        live = valid[0]
        rows_live = int(live.sum())
        matches_selection = bool(torch.equal(selected[:, live], expected[:, live]))
        if not matches_selection:
            raise RuntimeError(
                f"the QSA indexer's selection is not the causal-padding set for {label}, so the "
                f"dense attention kernels are not equivalent to the model's path"
            )
        report[label] = {
            "rows_compared": rows_live,
            "selection_is_causal": matches_selection,
        }
    return report


def audit_qsa_attention_equivalence(
    model: torch.nn.Module,
    config: Any,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Prove the QSA kernels agree with the model's SDPA path on the same inputs.

    Both paths take the same tensor, the cumulative-count compression mask the model builds for this
    layer type: the module's forward hands it to its indexer, and the patched forward reads the
    per-sample key bound from its last entry. The right-padded case is what the collator produces
    for a short sample, and only the rows that carry an incoming gradient are compared, because the
    collator masks the labels of the padded rows.
    """

    text_config = getattr(config, "text_config", config)
    attentions = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextAttention)
    ]
    if len(attentions) != profile.qsa_layers:
        raise RuntimeError(
            f"expected {profile.qsa_layers} QSA attention layers, found {len(attentions)}"
        )
    name, attention = attentions[0]
    head_dim = int(text_config.head_dim)
    rope_parameters = getattr(text_config, "rope_parameters", None) or {}
    rotary_dim = int(head_dim * rope_parameters.get("partial_rotary_factor", 1.0))
    # The layer's parameters are GGUF-quantized bytes, so the activation dtype comes from the load
    # instead: the audit loads bf16 and the QSA kernels only serve bf16.
    device = next(attention.parameters()).device
    dtype = torch.bfloat16
    generator = torch.Generator(device="cpu").manual_seed(19_260_818)
    hidden_states = torch.randn(
        (1, sequence_length, int(text_config.hidden_size)),
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    cos = torch.randn(
        (1, sequence_length, rotary_dim), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    sin = torch.randn(
        (1, sequence_length, rotary_dim), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    positions = torch.arange(sequence_length, device=device)
    cases = {
        "all_visible": torch.ones(
            (1, sequence_length), dtype=torch.bool, device=device
        ),
        "right_padded": (positions < sequence_length - 64)[None, :],
    }
    report: dict[str, Any] = {"attention": name, "sequence_length": sequence_length}
    for label, valid in cases.items():
        compression_mask = create_compression_mask(
            config,
            hidden_states,
            valid,
            group_size=int(text_config.index_group_size),
        )
        with torch.no_grad():
            patched = attention(hidden_states, (cos, sin), compression_mask, None)[0]
            reference = reference_attention_output(
                attention, hidden_states, (cos, sin), compression_mask
            )
        rows = int(valid.sum())
        left = patched[:, :rows].float().flatten()
        right = reference[:, :rows].float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        if rmse > 0.02 or cosine < 0.999:
            raise RuntimeError(
                f"QSA attention disagrees with the reference on {label}: "
                f"rmse {rmse}, cosine {cosine}"
            )
        report[label] = {"rmse": rmse, "cosine": cosine}
    return report


def audit_hc_norm_equivalence(
    model: torch.nn.Module,
    config: Any,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Prove the fused grouped RMSNorm is as accurate as the module's own norm.

    Three checks. The kernel's output and `dX` are compared against an fp64 truth taken from autograd
    on a transcription of the module's own expression, because both the kernel and the module sit on
    the bf16 store floor there and a truth that repeats the kernel's algebra agrees with any error of
    its own. The module forward and gradients are then compared against the module's kept reference
    with a loose RMSE and a tight cosine, which is what catches a wiring mistake such as a wrong
    group, a dropped `(1 + weight)` or a transposed layout. Finally the kernel predicate is required,
    so a silent fall back cannot pass this gate.
    """

    connections = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextGatedResidual)
    ]
    if len(connections) != profile.hyper_connections:
        raise RuntimeError(
            f"expected {profile.hyper_connections} Qwen4-Exp hyper-connections, "
            f"found {len(connections)}"
        )
    name, connection = connections[0]
    device = next(connection.parameters()).device
    weight = connection.hc_norm.weight
    group = connection.hc_norm.group_size
    eps = float(connection.hc_norm.eps)
    flat = int(weight.numel())
    rows = sequence_length
    if group is None or flat % group != 0:
        raise RuntimeError(f"{name!r} has no usable group size")
    if group != profile.hidden_size or flat != profile.hc_count * profile.hidden_size:
        raise RuntimeError(
            f"{name!r} norm is {flat} wide in groups of {group}, expected "
            f"{profile.hc_count * profile.hidden_size} in groups of {profile.hidden_size}"
        )
    generator = torch.Generator(device="cpu").manual_seed(19_260_819)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )

    hyper_input = rand(rows, flat)
    if not hc_norm_serves(connection, hyper_input):
        raise RuntimeError(
            f"the fused grouped RMSNorm does not serve {name!r}: the hyper-connection is outside "
            f"the shapes, the dtype or the frozen weight the kernel requires"
        )
    down_weight = getattr(
        getattr(connection, "input_mix_weight_down", None), "weight", None
    )
    packed_projections = isinstance(down_weight, GgufQuantizedParameter)
    fused_serves = hc_fused_serves(connection, hyper_input)
    if packed_projections and not fused_serves:
        raise RuntimeError(
            f"the fused hyper-connection Function does not serve packed module {name!r}: "
            f"the projection layout, geometry or dtype is outside its contract"
        )

    report: dict[str, Any] = {
        "connection": name,
        "rows": rows,
        "connections": len(connections),
        "group_size": group,
        "fused_serves": fused_serves,
        "packed_projections": packed_projections,
    }

    # The norm kernel against fp64 truth, forward and backward, where the truth is autograd on the
    # module's own expression rather than a second transcription of the kernel's algebra: a
    # transcription that leaves the scale vector out of the mean agrees with itself.
    cotangent = rand(rows, flat)
    leaf = hyper_input.detach().requires_grad_(True)
    fused_norm = grouped_rms_norm(leaf, weight, eps, group)
    fused_norm.backward(cotangent)
    x64 = hyper_input.double().view(rows, -1, group).requires_grad_(True)
    w64 = 1.0 + weight.double().view(-1, group)
    truth_leaf = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps) * w64
    truth_leaf.backward(cotangent.double().view(rows, -1, group))
    truth_norm = truth_leaf.detach().view(rows, flat)
    truth_dx = x64.grad.view(rows, flat)
    for label, got, want in (
        ("norm_output_vs_fp64", fused_norm.detach(), truth_norm),
        ("norm_dx_vs_fp64", leaf.grad, truth_dx),
    ):
        left = got.float().flatten()
        right = want.float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        if rmse > 5e-3 or cosine < 0.99999:
            raise RuntimeError(
                f"fused grouped RMSNorm is not within the bf16 floor of fp64 on {label}: "
                f"rmse {rmse}, cosine {cosine}"
            )
        report[label] = {"rmse": rmse, "cosine": cosine}

    # The reference chain's own distance from fp64, for context on the loose threshold below.
    reference_leaf = hyper_input.detach().requires_grad_(True)
    connection.hc_norm(reference_leaf).backward(cotangent)
    reference_dx = reference_leaf.grad.float().flatten()
    report["reference_norm_dx_vs_fp64"] = float(
        (reference_dx - truth_dx.float().flatten()).square().mean().sqrt()
        / (truth_dx.float().square().mean().sqrt() + 1e-12)
    )

    # The patched module against its kept reference, on the same activations.
    def run(function):
        sample = hyper_input.detach().requires_grad_(True)
        mixed, streams, injection = function(sample)
        (
            mixed.float().square().mean()
            + injection.float().square().mean()
            + 0.25 * streams.float().square().mean()
        ).backward()
        return mixed.detach(), injection.detach(), sample.grad

    reference = run(lambda sample: reference_hc_output(connection, sample))
    fused = run(lambda sample: connection(sample))
    for label, got, want in (
        ("mixed_input", fused[0], reference[0]),
        ("injection_weights", fused[1], reference[1]),
        ("input_gradient", fused[2], reference[2]),
    ):
        left = got.float().flatten()
        right = want.float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        if rmse > 3e-2 or cosine < 0.9999:
            raise RuntimeError(
                f"patched hyper-connection disagrees with its reference on {label}: "
                f"rmse {rmse}, cosine {cosine}"
            )
        report[label] = {"rmse": rmse, "cosine": cosine}
    return report


def audit_hc_injection_equivalence(
    model: torch.nn.Module,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Compare the fused residual injection against the decoder layer's expression.

    The injection arithmetic lives in `Qwen4ExpTextDecoderLayer.forward`, outside the
    `GatedResidual` module, and is replaced by its own custom autograd Function. This pass checks
    the serving predicate on the loaded layer geometry and compares the forward output and all
    three input gradients against the reference expression on real activation shapes.
    """

    layers = [
        module
        for module in model.modules()
        if isinstance(module, Qwen4ExpTextDecoderLayer)
    ]
    if len(layers) != profile.decoder_layers:
        raise RuntimeError(
            f"expected {profile.decoder_layers} Qwen4-Exp decoder layers, found {len(layers)}"
        )
    uninstalled = [
        index
        for index, layer in enumerate(layers)
        if not injection_patch_installed(layer)
    ]
    if uninstalled:
        raise RuntimeError(
            f"the fused residual injection is not installed on decoder layers {uninstalled[:6]}"
        )
    first = layers[0]
    device = next(first.parameters()).device
    rows = sequence_length
    hidden = profile.hidden_size
    hc = profile.hc_count
    flat = hc * hidden
    generator = torch.Generator(device="cpu").manual_seed(19_260_821)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )

    hidden_states = rand(rows, hidden)
    injection_weights = rand(rows, hc)
    hyper_input = rand(rows, flat)
    cotangent = rand(rows, flat)
    if not hc_injection_serves(first, hidden_states, injection_weights, hyper_input):
        raise RuntimeError(
            "the fused residual injection does not serve the loaded decoder layer: "
            "shape, dtype or contiguity is outside its contract"
        )

    def run(function: Any) -> tuple[torch.Tensor, ...]:
        hidden_leaf = hidden_states.detach().requires_grad_(True)
        weights_leaf = injection_weights.detach().requires_grad_(True)
        hyper_leaf = hyper_input.detach().requires_grad_(True)
        output = function(hidden_leaf, weights_leaf, hyper_leaf)
        output.backward(cotangent)
        assert (
            hidden_leaf.grad is not None
            and weights_leaf.grad is not None
            and hyper_leaf.grad is not None
        )
        return (
            output.detach(),
            hidden_leaf.grad,
            weights_leaf.grad,
            hyper_leaf.grad,
        )

    def reference(h: torch.Tensor, w: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return p + (h.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)

    expected = run(reference)
    actual = run(lambda h, w, p: fused_injection(h, w, p))
    report: dict[str, Any] = {
        "decoder_layers": len(layers),
        "rows": rows,
        "hidden_size": hidden,
        "hc_count": hc,
        "serves": True,
    }
    for label, got, want in zip(
        ("output", "hidden_gradient", "injection_gradient", "residual_gradient"),
        actual,
        expected,
        strict=True,
    ):
        left = got.float().flatten()
        right = want.float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        if rmse > 1e-2 or cosine < 0.9999:
            raise RuntimeError(
                f"fused residual injection disagrees with the reference on {label}: "
                f"rmse {rmse}, cosine {cosine}"
            )
        report[label] = {"rmse": rmse, "cosine": cosine}
    return report


def audit_fused_norm_equivalence(
    model: torch.nn.Module,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Check the three norm contracts the layer runs.

    The plain and grouped norms go through `qwen4_exp_fused_norms`, and the 36 gated recurrent norms go
    through `gdn_core.rms_norm_gated_head_major` because the fused GatedDeltaNet layer calls it
    directly. Every contract is compared against autograd on an fp64 transcription of the module's own
    expression, forward and backward, so the check cannot repeat the algebra of the kernel it checks.
    The scale vector is what all three have in common and where they differ: the module upcasts it, and
    it is `1 + weight` for the plain and grouped norms but a plain `weight` for the gated one. The
    grouped sites must also satisfy the kernel's predicate, so a silent fall back cannot pass.
    """

    plain = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextRMSNorm) and module.group_size is None
    ]
    grouped = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextRMSNorm)
        and module.group_size is not None
        and not name.endswith(".hc_norm")
    ]
    gated = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextRMSNormGated)
    ]
    expected_sites = {
        "plain": profile.plain_rmsnorms,
        "grouped": profile.grouped_rmsnorms,
        "gated": profile.gated_rmsnorms,
    }
    for label, sites in (("plain", plain), ("grouped", grouped), ("gated", gated)):
        if len(sites) != expected_sites[label]:
            raise RuntimeError(
                f"expected {expected_sites[label]} Qwen4-Exp {label} norms, found {len(sites)}"
            )

    device = next(model.parameters()).device
    generator = torch.Generator(device="cpu").manual_seed(19_260_819)
    report: dict[str, Any] = {
        "plain_sites": len(plain),
        "grouped_sites": len(grouped),
        "gated_sites": len(gated),
    }

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )

    def activation_of(module: Qwen4ExpTextRMSNormGated):
        if module.activation in ("swish", "silu"):
            return torch.nn.functional.silu
        if module.activation == "sigmoid":
            return torch.sigmoid
        raise RuntimeError(f"unsupported activation {module.activation!r}")

    def truth(x, weight, cotangent, eps, group, offset, gate, activation):
        rows = x.numel() // x.shape[-1]
        x64 = x.double().view(rows, -1, group).requires_grad_(True)
        scale = offset + weight.double().view(-1, group)
        x_norm = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps)
        output = x_norm * scale
        gate64 = None
        if gate is not None:
            gate64 = gate.double().view(rows, -1, group).requires_grad_(True)
            output = output * activation(gate64)
        output.backward(cotangent.double().view(rows, -1, group))
        return (
            output.detach().view(rows, -1),
            x64.grad.view(rows, -1),
            None if gate64 is None else gate64.grad.view(rows, -1),
        )

    def compare(label, got, want):
        left, right = got.float().flatten(), want.float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        if rmse > 5e-3 or cosine < 0.99999:
            raise RuntimeError(
                f"fused norm {label} is not within the bf16 floor of fp64: "
                f"rmse {rmse}, cosine {cosine}"
            )
        return {"rmse": rmse, "cosine": cosine}

    def check_site(
        label,
        name,
        module,
        group,
        offset,
        eps,
        gate=None,
        activation=None,
        run=None,
    ):
        width = int(module.weight.numel())
        x = rand(sequence_length, width)
        cotangent = rand(sequence_length, width)
        leaf = x.detach().requires_grad_(True)
        gate_leaf = None if gate is None else gate.detach().requires_grad_(True)
        if run is None:
            output = module(leaf) if gate_leaf is None else module(leaf, gate_leaf)
        else:
            output = run(module.weight, leaf, gate_leaf)
        output.backward(cotangent)
        want, want_dx, want_dgate = truth(
            x, module.weight, cotangent, eps, group, offset, gate, activation
        )
        entry: dict[str, Any] = {
            "site": name,
            "rows": sequence_length,
            "width": width,
        }
        entry["output_vs_fp64"] = compare(f"{label} output", output.detach(), want)
        entry["input_gradient_vs_fp64"] = compare(
            f"{label} input gradient", leaf.grad, want_dx
        )
        if gate_leaf is not None:
            entry["gate_gradient_vs_fp64"] = compare(
                f"{label} gate gradient", gate_leaf.grad, want_dgate
            )
        return entry

    name, module = plain[0]
    report["plain"] = check_site(
        "plain", name, module, int(module.weight.numel()), 1.0, float(module.eps)
    )

    name, module = gated[0]
    width = int(module.weight.numel())
    activation = activation_of(module)

    def run_gated(weight, x, gate):
        # The layer hands the kernel one head-major value head, `[B, HV, T, D]`, and the gate's own
        # axis as the token-major `[B, T, HV, D]`, so the audit drives it the same way.
        head_dim = width
        head_major = x.reshape(1, 1, sequence_length, head_dim)
        z = gate.reshape(1, sequence_length, 1, head_dim)
        # `activation` above is the callable the fp64 truth uses. The kernel takes the config name.
        out = rms_norm_gated_head_major(
            head_major,
            z,
            weight,
            eps=float(module.variance_epsilon),
            activation=str(module.activation),
        )
        return out.reshape(sequence_length, width)

    report["gated"] = check_site(
        "gated",
        name,
        module,
        width,
        0.0,
        float(module.variance_epsilon),
        gate=rand(sequence_length, width),
        activation=activation,
        run=run_gated,
    )
    report["gated"]["activation"] = module.activation
    report["gated"]["kernel"] = "gdn_core.rms_norm_gated_head_major"

    name, module = grouped[0]
    group = module.group_size
    if group is None:
        raise RuntimeError(f"{name!r} has no group size")
    if not grouped_rms_norm_serves(
        rand(sequence_length, int(module.weight.numel())), module.weight, group
    ):
        raise RuntimeError(
            f"the grouped kernel does not serve {name!r}: the site is outside the shapes, the "
            f"dtype or the frozen weight the kernel requires"
        )
    report["grouped"] = check_site(
        "grouped", name, module, group, 1.0, float(module.eps)
    )
    return report


def _read_file_tensor(
    gguf_path: Path, extra_files: Sequence[Path], tensor_name: str
) -> torch.Tensor:
    """One tensor's bytes straight out of the checkpoint, as a CPU uint8 tensor."""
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
                    raise RuntimeError(f"GDN payload audit: {tensor_name} ended early")
                payload.extend(chunk)
                offset += len(chunk)
                remaining -= len(chunk)
        finally:
            os.close(fd)
        return torch.frombuffer(payload, dtype=torch.uint8)
    raise RuntimeError(
        f"GDN payload audit: {tensor_name} is not in {gguf_path} or its extra files"
    )


def audit_gdn_payloads(
    model: torch.nn.Module,
    gguf_path: Path,
    extra_files: Sequence[Path] = (),
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Prove the tiled value-head convention through the loader: the payloads equal the file's.

    The file stores its recurrent projections in llama.cpp's tiled value-head order. The loader
    mapping would reorder them into the grouped layout. The loader patch strips those reorders, and
    for the `qwen4exp` files that fuse `attn_qkv_gate` and `ssm_beta_alpha` the reorder sits inside
    the split's `post_ops`. This pass reads the checkpoint's own bytes, takes the row slice each
    split target owns, and requires the loaded packed payload to equal it byte for byte. `out_proj`
    must keep `input_permutation = None` (its input is the tiled value axis the recurrent core
    produces), and the caller's `tiled_rewrites` gate requires every GatedDeltaNet layer to have
    taken the tiled convention.
    """

    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpTextGatedDeltaNet)
    ]
    if len(layers) != profile.gated_delta_net_layers:
        raise RuntimeError(
            f"expected {profile.gated_delta_net_layers} GatedDeltaNet layers, "
            f"found {len(layers)}"
        )
    name, layer = layers[0]
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if match is None:
        raise RuntimeError(f"cannot read a layer index from {name!r}")
    layer_index = int(match.group(1))
    prefix = f"blk.{layer_index}."
    header = read_gguf_header(str(gguf_path), [str(path) for path in extra_files])
    present = header.ggml_types
    shapes = header.tensor_shapes

    def compare(
        label: str, module: torch.nn.Module, file_tensor: str, rows: slice
    ) -> dict[str, Any]:
        weight = cast(Any, module).weight
        if weight is None:
            raise TypeError(f"GDN payload audit: {name}.{label} has no weight")
        raw = _read_file_tensor(gguf_path, extra_files, file_tensor)
        file_rows = int(shapes[file_tensor][0])
        if raw.numel() % file_rows:
            raise RuntimeError(
                f"GDN payload audit: {file_tensor} holds {raw.numel()} bytes, not "
                f"{file_rows} equal rows"
            )
        row_bytes = raw.numel() // file_rows
        selected_rows = len(range(*rows.indices(file_rows)))
        if isinstance(weight, GgufQuantizedParameter):
            actual = weight.as_subclass(torch.Tensor).detach().cpu()
            if int(actual.shape[1]) != row_bytes:
                raise RuntimeError(
                    f"GDN payload audit: {name}.{label} rows are {actual.shape[1]} bytes, "
                    f"{file_tensor} rows are {row_bytes}"
                )
            expected = raw.reshape(file_rows, row_bytes)[rows]
            matched = actual.shape == expected.shape and torch.equal(
                actual.to(torch.uint8), expected.to(torch.uint8)
            )
        else:
            if not weight.is_floating_point():
                raise TypeError(
                    f"GDN payload audit: {name}.{label} is neither packed nor floating"
                )
            dtype = _GGUF_FLOAT_DTYPES.get(int(header.ggml_types[file_tensor]))
            if dtype is None:
                raise RuntimeError(
                    f"GDN payload audit: {file_tensor} is not a floating tensor"
                )
            expected = raw.view(dtype).reshape(file_rows, -1)[rows]
            actual = weight.detach().cpu()
            matched = actual.shape == expected.shape and torch.equal(
                actual.to(dtype), expected
            )
        if not matched:
            raise RuntimeError(
                f"GDN payload audit: {name}.{label} does not equal {file_tensor} rows "
                f"[{rows.start}:{rows.stop}]"
            )
        return {
            "file_tensor": file_tensor,
            "rows": [rows.start, rows.stop],
            "bytes": selected_rows * row_bytes,
        }

    checks: dict[str, Any] = {}
    fused_qkv = f"{prefix}attn_qkv_gate.weight"
    if fused_qkv in present:
        qkv_out = int(layer.in_proj_qkv.out_features)
        z_out = int(layer.in_proj_z.out_features)
        if qkv_out + z_out != int(shapes[fused_qkv][0]):
            raise RuntimeError(
                f"GDN payload audit: {fused_qkv} has {shapes[fused_qkv][0]} rows, "
                f"expected {qkv_out} + {z_out}"
            )
        checks["in_proj_qkv"] = compare(
            "in_proj_qkv", layer.in_proj_qkv, fused_qkv, slice(0, qkv_out)
        )
        checks["in_proj_z"] = compare(
            "in_proj_z", layer.in_proj_z, fused_qkv, slice(qkv_out, qkv_out + z_out)
        )
    else:
        checks["in_proj_qkv"] = compare(
            "in_proj_qkv",
            layer.in_proj_qkv,
            f"{prefix}attn_qkv.weight",
            slice(0, int(shapes[f"{prefix}attn_qkv.weight"][0])),
        )
        checks["in_proj_z"] = compare(
            "in_proj_z",
            layer.in_proj_z,
            f"{prefix}attn_gate.weight",
            slice(0, int(shapes[f"{prefix}attn_gate.weight"][0])),
        )

    fused_beta = f"{prefix}ssm_beta_alpha.weight"
    if fused_beta in present:
        b_out = int(layer.in_proj_b.out_features)
        a_out = int(layer.in_proj_a.out_features)
        if b_out + a_out != int(shapes[fused_beta][0]):
            raise RuntimeError(
                f"GDN payload audit: {fused_beta} has {shapes[fused_beta][0]} rows, "
                f"expected {b_out} + {a_out}"
            )
        checks["in_proj_b"] = compare(
            "in_proj_b", layer.in_proj_b, fused_beta, slice(0, b_out)
        )
        checks["in_proj_a"] = compare(
            "in_proj_a", layer.in_proj_a, fused_beta, slice(b_out, b_out + a_out)
        )
    else:
        checks["in_proj_b"] = compare(
            "in_proj_b",
            layer.in_proj_b,
            f"{prefix}ssm_beta.weight",
            slice(0, int(shapes[f"{prefix}ssm_beta.weight"][0])),
        )
        checks["in_proj_a"] = compare(
            "in_proj_a",
            layer.in_proj_a,
            f"{prefix}ssm_alpha.weight",
            slice(0, int(shapes[f"{prefix}ssm_alpha.weight"][0])),
        )

    checks["out_proj"] = compare(
        "out_proj",
        layer.out_proj,
        f"{prefix}ssm_out.weight",
        slice(0, int(shapes[f"{prefix}ssm_out.weight"][0])),
    )
    if getattr(layer.out_proj, "input_permutation", None) is not None:
        raise RuntimeError(
            f"GDN payload audit: {name}.out_proj reorders its input. The tiled value axis "
            "must reach it unpermuted"
        )
    return {
        "layer": layer_index,
        "module": name,
        "gdn_layers": len(layers),
        "fused_sources": [t for t in (fused_qkv, fused_beta) if t in present],
        "out_proj_input_permutation": None,
        "checks": checks,
    }


# Router logits are FP32 by contract: the selection runs in FP32 and narrows to the activation
# dtype on the way out, so the gate module is the one place a non-BF16 tensor is expected.
_AUTOCAST_FP32_MODULES = ("mlp.gate", "indexer", "lm_head", "loss")


def audit_autocast_dtypes(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Run one update under the trainer's autocast and require one activation dtype.

    `train_qwen4_exp.py` trains with `bf16=True`, so accelerate runs the model under
    `torch.autocast`, and a custom op has no autocast policy: whatever dtype reaches it is what its
    kernel validates. Autocast's FP32 list includes the reductions, so an op like `sum` can promote
    an activation and take the whole residual stream with it - which is how the PLE once turned
    every layer after it FP32 and failed the packed projections' BF16 contract.

    Every leaf module's forward outputs and their cotangents are checked, so a promotion is caught
    wherever it appears rather than in whatever kernel happens to validate first. The cotangents are
    read with output-tensor hooks rather than with full backward hooks, which would make every
    module input require a gradient and cost tens of gigabytes. The router gate is allowed to be
    FP32, because its selection is FP32 by contract and it narrows on the way out. The gradients
    this pass creates are cleared before the measured updates.

    The gate has to run in the trainer's own state, so the caller runs it with the adapters injected
    and gradient checkpointing on. Without checkpointing the same pass holds every layer's
    activations and peaks about 39 GiB above the model instead of three.
    """

    offenders: dict[str, list[str]] = {"forward": [], "backward": []}
    checked = {"forward": 0, "backward": 0}
    names: dict[int, str] = {}

    def allowed(name: str) -> bool:
        return any(fragment in name for fragment in _AUTOCAST_FP32_MODULES)

    def record(where: str, name: str, dtype: torch.dtype) -> None:
        if dtype == torch.bfloat16 or allowed(name):
            return
        entry = f"{name} ({dtype})"
        if entry not in offenders[where]:
            offenders[where].append(entry)

    def forward_hook(module, args, output):
        name = names[id(module)]
        values = output if isinstance(output, (tuple, list)) else (output,)
        for value in values:
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                continue
            checked["forward"] += 1
            record("forward", name, value.dtype)
            if value.requires_grad:
                value.register_hook(cotangent_hook(name))

    def cotangent_hook(name: str):
        def hook(gradient: torch.Tensor) -> None:
            checked["backward"] += 1
            record("backward", name, gradient.dtype)

        return hook

    handles = []
    for name, module in model.named_modules():
        if list(module.children()):
            continue
        names[id(module)] = name
        handles.append(module.register_forward_hook(forward_hook))

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(**batch, use_cache=False)
        loss = output.loss
        if loss is None:
            raise RuntimeError("the autocast gate needs a forward that returns a loss")
        loss.backward()
    loss_value = float(loss.detach())

    for handle in handles:
        handle.remove()
    model.zero_grad(set_to_none=True)

    if offenders["forward"] or offenders["backward"]:
        raise RuntimeError(
            "the autocast pass produced an activation outside the model's BF16 contract: "
            f"forward {offenders['forward'][:6]}, backward {offenders['backward'][:6]}"
        )
    return {
        "loss": loss_value,
        "tokens": int(batch["input_ids"].shape[-1]),
        "leaf_modules": len(names),
        "tensors_checked": checked,
        "non_bf16": offenders,
        "allowed_fp32_modules": list(_AUTOCAST_FP32_MODULES),
    }


def audit_qsa_indexer(
    model: torch.nn.Module,
    config: Any,
    sequence_length: int,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    """Report the QSA schedule and whether its selection is exhaustive at this length.

    With `indexer_budget // compress_ratio` block slots and at most
    `sequence_length // compress_ratio` complete blocks, the `topk` selects every complete block, so
    the returned mask equals the causal-plus-padding mask and the indexer is a no-op at this shape.
    The reference stack relies on the same property to delete the equivalent work in DeepSeek V4.
    """

    qsa_layers = [
        index
        for index, kind in enumerate(config.layer_types)
        if kind == "indexed_attention"
    ]
    if len(qsa_layers) != profile.qsa_layers:
        raise RuntimeError(
            f"expected {profile.qsa_layers} QSA layers, found {len(qsa_layers)}"
        )
    ratio = int(config.indexer_compress_ratio)
    budget = int(config.indexer_budget)
    block_topk = budget // ratio
    max_complete_blocks = sequence_length // ratio
    exhaustive = block_topk >= max_complete_blocks
    indexer_parameters = [
        name
        for name, parameter in model.named_parameters()
        if ".self_attn.indexer." in name
    ]
    indexer_linears = [
        name
        for name, module in model.named_modules()
        if isinstance(module, GgufQwen4ExpIndexerLinear)
    ]
    if len(indexer_linears) != len(qsa_layers):
        raise RuntimeError(
            f"expected one indexer projection per QSA layer, found "
            f"{len(indexer_linears)} for {len(qsa_layers)} layers"
        )
    # Whether these parameters are frozen is checked after adapter injection, where the whole
    # non-adapter surface must be frozen. At load time floating parameters still require grad.
    return {
        "qsa_layers": len(qsa_layers),
        "qsa_layer_indices": qsa_layers,
        "compress_ratio": ratio,
        "indexer_budget": budget,
        "block_topk": block_topk,
        "max_complete_blocks": max_complete_blocks,
        "selection_exhaustive_at_sequence_length": exhaustive,
        "indexer_parameters": len(indexer_parameters),
        "indexer_linears": len(indexer_linears),
    }


def attach_ranking_value_check(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
):
    """Compare the installed selection with the model's own selection on real router logits.

    The installed selection is deterministic, which gradient checkpointing needs, but it is not
    required to reproduce `torch.topk`'s choice among tied experts. Expert ids are therefore counted
    and never compared: the gate is the selected weights against the model's own, with a tolerance,
    and the requirement that every selected score is at or above the kth threshold.
    """

    state = {
        "layers": 0,
        "rows": 0,
        "weight_squared_error": 0.0,
        "weight_squared_reference": 0.0,
        "threshold_violations": 0,
        "id_differences": 0,
        "rows_with_id_differences": 0,
    }
    handles = []

    def make_hook(module: Qwen4ExpTextTopKRouter):
        if (
            module.num_experts != profile.router_experts
            or module.top_k != profile.router_top_k
            or module.hidden_dim != profile.hidden_size
        ):
            raise RuntimeError(
                f"router {module.num_experts} experts top-{module.top_k} over "
                f"{module.hidden_dim} hidden does not match {profile.name}"
            )

        def hook(_module, _args, output):
            logits, weights, indices = output
            probabilities = torch.softmax(logits.detach().float(), dim=-1)
            native_values, native_indices = torch.topk(
                probabilities, module.top_k, dim=-1
            )
            native_weights = native_values / native_values.sum(dim=-1, keepdim=True)
            candidate = weights.detach().float()
            reference = native_weights.to(weights.dtype).float()
            state["layers"] += 1
            state["rows"] += int(candidate.shape[0])
            difference = candidate - reference
            state["weight_squared_error"] += float(difference.square().sum())
            state["weight_squared_reference"] += float(reference.square().sum())
            selected = probabilities.gather(1, indices)
            state["threshold_violations"] += int(
                (selected < native_values[:, -1:]).sum().item()
            )
            id_difference = native_indices != indices
            state["id_differences"] += int(id_difference.sum().item())
            state["rows_with_id_differences"] += int(
                id_difference.any(dim=-1).sum().item()
            )

        return hook

    for _name, module in model.named_modules():
        if isinstance(module, Qwen4ExpTextTopKRouter):
            handles.append(module.register_forward_hook(make_hook(module)))
    return state, handles


def audit_adapter_injection(
    model: torch.nn.Module,
    *,
    profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT,
) -> dict[str, Any]:
    get_base_model = getattr(model, "get_base_model", None)
    base = get_base_model() if callable(get_base_model) else model
    ordinary = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, FastLoraLinear)
    ]
    native_ordinary = [
        (name, module)
        for name, module in ordinary
        if isinstance(module, FastGgufLoraLinear) and module.uses_packed_mmq()
    ]
    experts = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Qwen4ExpGgufMoeLora)
    ]
    wrapped = {
        name
        for name, module in model.named_modules()
        if isinstance(module, FastLoraLinear | Qwen4ExpGgufMoeLora)
    }
    targeted = {name for name, _ in model.named_modules() if is_qwen4_exp_target(name)}
    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    errors = []
    counts = {
        "ordinary_wrappers": len(ordinary),
        "native_mmq_ordinary_wrappers": len(native_ordinary),
        "generic_packed_ordinary_wrappers": len(ordinary) - len(native_ordinary),
        "expert_wrappers": len(experts),
        "trainable_tensors": len(trainable),
        "trainable_parameters": sum(parameter.numel() for _, parameter in trainable),
        "targeted_modules": len(targeted),
    }
    expected = {
        "ordinary_wrappers": profile.ordinary_wrappers,
        "native_mmq_ordinary_wrappers": profile.native_mmq_ordinary_wrappers,
        "generic_packed_ordinary_wrappers": (
            profile.ordinary_wrappers - profile.native_mmq_ordinary_wrappers
        ),
        "expert_wrappers": profile.expert_wrappers,
        "trainable_tensors": profile.adapter_tensors,
        "trainable_parameters": profile.trainable_parameters,
        "targeted_modules": profile.ordinary_wrappers + profile.expert_wrappers,
    }
    errors.extend(
        f"{key}: expected {value}, found {counts[key]}"
        for key, value in expected.items()
        if counts[key] != value
    )
    missed = sorted(targeted - wrapped)
    extra = sorted(wrapped - targeted)
    if missed:
        errors.append(f"targeted modules without an adapter: {missed[:8]}")
    if extra:
        errors.append(f"adapters outside the target pattern: {extra[:8]}")
    implementation = getattr(base.config, "_experts_implementation", None)
    if implementation != QWEN4_EXP_EXPERTS_IMPLEMENTATION:
        errors.append(
            f"experts implementation is {implementation!r}, "
            f"expected {QWEN4_EXP_EXPERTS_IMPLEMENTATION!r}"
        )
    invalid = [name for name, _ in trainable if ".lora_" not in name]
    forbidden = [
        name
        for name, _ in trainable
        if any(fragment in name for fragment in _FORBIDDEN_TRAINABLE_FRAGMENTS)
    ]
    non_bf16 = [
        name for name, parameter in trainable if parameter.dtype != torch.bfloat16
    ]
    non_cuda = [
        name for name, parameter in trainable if parameter.device.type != "cuda"
    ]
    packed_trainable = [
        name
        for name, parameter in model.named_parameters()
        if isinstance(parameter, GgufQuantizedParameter) and parameter.requires_grad
    ]
    if invalid:
        errors.append(f"non-adapter trainable tensors: {invalid[:8]}")
    if forbidden:
        errors.append(f"frozen-family trainable tensors: {forbidden[:8]}")
    if non_bf16:
        errors.append(f"non-BF16 adapters: {non_bf16[:8]}")
    if non_cuda:
        errors.append(f"adapters outside cuda:0: {non_cuda[:8]}")
    if packed_trainable:
        errors.append(f"trainable packed parameters: {packed_trainable[:8]}")
    if errors:
        raise RuntimeError("Qwen4-Exp adapter audit failed: " + "; ".join(errors))
    return counts | {
        "adapter_dtypes": ["torch.bfloat16"],
        "device": "cuda:0",
        "experts_implementation": implementation,
    }
