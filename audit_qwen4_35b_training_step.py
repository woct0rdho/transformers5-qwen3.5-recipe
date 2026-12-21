#!/usr/bin/env python3
"""Qwen4-35B-A3B full-step correctness, memory, gradient, and profiling audit."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import gc
import json
import math
import re
from pathlib import Path
from typing import Any, cast

import torch
from datasets import Dataset, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from torch_ggml_ops import grouped_mmb_prepacked, grouped_mmb_prepacked_pair
from transformers import AutoModelForCausalLM
from transformers.core_model_loading import WeightConverter
from transformers.integrations.gguf import utils as gguf_utils
from transformers.integrations.gguf.dequant import GGML_BLOCK, dequantize
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.modules import (
    GgufEmbedding,
    GgufLinear,
    GgufQwen4ExpIndexerLinear,
)
from transformers.integrations.gguf.moe import GgufExperts
from transformers.integrations.gguf.reader import GgufHeader, read_gguf_header
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
)
from transformers.quantizers.quantizer_gguf import _persistent_conversion_mapping

from adamw_8bit_sr import AdamW8bitSR
from fast_moe_ranking import configure_fast_moe_ranking
from gdn_core import checkpoint_context_fn
from gdn_fused_prep import (
    configure_fused_preparation,
    count_gdn_layers,
    require_fused_preparation,
)
from gdn_tiled_value_heads import configure_tiled_value_heads, require_tiled_value_heads
from gdn_tiled_value_heads import report as tiled_value_head_report
from gguf_dequant_compile import configure_compiled_gguf_dequantize
from mmb_prepack import (
    audit_mmb_prepacked_banks,
    canonical_bank,
    configure_mmb_prepack,
    mmb_canonical_identity,
    require_complete_mmb_banks,
    require_complete_mmb_prepack,
    verify_mmb_unpack_against_file,
)
from ple_disk_residency import (
    configure_ple_disk_residency,
    disk_state,
    require_ple_disk_residency,
)
from qwen4_exp_attention import (
    configure_qwen4_exp_qsa_attention,
    require_complete_qwen4_exp_qsa_attention,
)
from qwen4_exp_audit_passes import (
    attach_ranking_value_check,
    audit_adapter_injection,
    audit_autocast_dtypes,
    audit_fused_norm_equivalence,
    audit_gdn_payloads,
    audit_hc_injection_equivalence,
    audit_hc_norm_equivalence,
    audit_ple_table,
    audit_qsa_attention_equivalence,
    audit_qsa_indexer,
    audit_qsa_indexer_skip,
)
from qwen4_exp_fused_norms import (
    configure_qwen4_exp_fused_norms,
    require_complete_qwen4_exp_fused_norms,
)
from qwen4_exp_liger_hc import (
    configure_qwen4_exp_hc_injection,
    configure_qwen4_exp_hc_norm,
    require_complete_qwen4_exp_hc_injection,
    require_complete_qwen4_exp_hc_norm,
)
from qwen4_exp_liger_loss import apply_qwen4_exp_liger_fused_linear_cross_entropy
from qwen4_exp_lora import (
    QWEN4_EXP_TARGET_MODULES_PATTERN,
    configure_qwen4_exp_frozen_mmq,
    register_qwen4_exp_adapters,
    require_complete_qwen4_exp_frozen_mmq,
)
from qwen4_exp_moe_lora import QWEN4_EXP_EXPERTS_IMPLEMENTATION
from qwen4_exp_profiler import profile_warmed_training_update
from qwen4_exp_profiles import QWEN4_35B, Qwen4ExpProfile
from training_audit import (
    audit_optimizer,
    audit_training_contract,
    clean_loading_info,
    complete_training_update,
    memory_snapshot,
    representative_packed_state,
    run_phase,
    summarize_b_updates,
    summarize_gradients,
    summarize_timeline,
    validate_first_gradients,
    validate_loss_output,
    validate_second_gradients,
)

# The checkpoint this entry point audits. `audit_qwen4_exp_training_step.py` is the mirror that
# runs the same wiring with `QWEN38_FLASH_NEXT`.
profile: Qwen4ExpProfile = QWEN4_35B

# The packed payload, the logical parameter count, and the tensor count are properties of the
# checkpoint file, so the gate reads them from its header instead of holding a snapshot of one
# quantization recipe. Only the module graph is architecture-derived, and that comes from the
# profile. `layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`
PLE_STATE_BUFFERS = 3
EXPECTED_GGUF_LINEARS = profile.gguf_linears
EXPECTED_INDEXER_LINEARS = profile.indexer_linears
EXPECTED_GGUF_EMBEDDINGS = profile.gguf_embeddings
EXPECTED_EXPERT_MODULES = profile.expert_modules
EXPECTED_DECODER_LAYERS = profile.decoder_layers
EXPECTED_GATED_DELTA_NET_LAYERS = profile.gated_delta_net_layers

_GGUF_EXPERTS_TYPE = cast(type[Any], GgufExperts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("~/models/qwen4").expanduser()
    )
    parser.add_argument(
        "--gguf-file", default="Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    )
    parser.add_argument("--gguf-engram", default="Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data_tokenized_qwen3.5",
    )
    parser.add_argument(
        "--report-output", type=Path, default=Path("qwen4_35b_training_report.json")
    )
    parser.add_argument("--profile-output", type=Path)
    # The resident table is 20.27 GiB and cannot be part of an accepted run, so the disk mode is the
    # default and `--ple-resident` is the explicit override.
    ple = parser.add_mutually_exclusive_group()
    ple.add_argument(
        "--ple-on-disk",
        action="store_true",
        default=True,
        help="keep the PLE n-gram table in the GGUF file and gather its rows per forward",
    )
    ple.add_argument(
        "--ple-resident",
        dest="ple_on_disk",
        action="store_false",
        help="hold the whole PLE table in memory",
    )
    parser.add_argument("--batch-size", type=int, choices=(1,), default=1)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--moe-weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--fused-preparation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="install the head-major GatedDeltaNet layer and gate its inventory",
    )
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=19_260_817)
    return parser.parse_args()


def row_split_inventory(header: GgufHeader, config: Any) -> dict[str, Any]:
    """One-to-many conversions the mapping matches on this file, and the parameters they add.

    The inventory is not the file's tensor count: a fused source tensor is split into two model
    parameters, so the expected parameter count is the header's tensor count plus one per extra
    target. The loader's own mapping (after the persistent-weight rewrite the quantizer applies) is
    the authority, and the count is derived rather than held as a constant so a lost split still
    fails the gate instead of matching a snapshot.
    """
    mapping = _persistent_conversion_mapping(
        gguf_utils.get_gguf_conversion_mapping(header.architecture, config)
    )
    row_splits = 0
    packed_splits = 0
    split_sources = 0
    extra_by_type: dict[int, int] = {}
    for info in header.tensors:
        for entry in mapping:
            if not isinstance(entry, WeightConverter):
                continue
            sources = (
                entry.source_patterns
                if isinstance(entry.source_patterns, list)
                else [entry.source_patterns]
            )
            targets = (
                entry.target_patterns
                if isinstance(entry.target_patterns, list)
                else [entry.target_patterns]
            )
            if len(targets) < 2 or not any(
                re.search(source, info.name) for source in sources
            ):
                continue
            extra = len(targets) - len(sources)
            if extra <= 0:
                continue
            row_splits += extra
            split_sources += 1
            if info.ggml_type in GGML_BLOCK:
                packed_splits += extra
                extra_by_type[int(info.ggml_type)] = (
                    extra_by_type.get(int(info.ggml_type), 0) + extra
                )
    return {
        "row_splits": row_splits,
        "packed_splits": packed_splits,
        "split_sources": split_sources,
        "extra_by_type": extra_by_type,
    }


def dropped_mtp_header(header: GgufHeader, config: Any) -> GgufHeader:
    """The header without the MTP block the loader drops before building the decoder stack."""
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    mtp_layers = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
    if not mtp_layers:
        return header
    prefixes = tuple(f"blk.{layers + offset}." for offset in range(mtp_layers))
    return header.without_tensors(lambda info: info.name.startswith(prefixes))


def file_inventory(header: GgufHeader, config: Any) -> dict[str, Any]:
    """What the checkpoint file says the loaded model must contain."""
    packed = [info for info in header.tensors if info.ggml_type in GGML_BLOCK]
    quant_types: dict[str, int] = {}
    for info in packed:
        key = str(info.ggml_type)
        quant_types[key] = quant_types.get(key, 0) + 1
    splits = row_split_inventory(header, config)
    for quant_type, extra in splits["extra_by_type"].items():
        key = str(quant_type)
        quant_types[key] = quant_types.get(key, 0) + extra
    model_parameters = len(header.tensors) + splits["row_splits"]
    return {
        "file_tensors": len(header.tensors),
        "row_splits": splits["row_splits"],
        "split_sources": splits["split_sources"],
        "model_parameters": model_parameters,
        "state_tensors": model_parameters + PLE_STATE_BUFFERS,
        "logical_parameters": sum(math.prod(info.shape) for info in header.tensors),
        "packed_parameters": len(packed) + splits["packed_splits"],
        "packed_bytes": sum(info.nbytes for info in packed),
        "packed_quant_type_counts": quant_types,
    }


def audit_loaded_model(
    model: torch.nn.Module,
    loading_info: dict[str, Any],
    gguf_path: Path,
    extra_files: tuple[Path, ...] | list[Path] = (),
) -> dict[str, Any]:
    packed = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if isinstance(parameter, GgufQuantizedParameter)
    ]
    quant_types: dict[str, int] = {}
    for _, parameter in packed:
        key = str(int(parameter.quant_type))
        quant_types[key] = quant_types.get(key, 0) + 1
    observed = {
        "state_tensors": len(model.state_dict()),
        "model_parameters": len(list(model.parameters())),
        "logical_parameters": sum(
            parameter.logical_numel
            if isinstance(parameter, GgufQuantizedParameter)
            else parameter.numel()
            for parameter in model.parameters()
        ),
        "packed_parameters": len(packed),
        "packed_bytes": sum(parameter.numel() for _, parameter in packed),
        "gguf_linears": sum(
            isinstance(module, GgufLinear) for module in model.modules()
        ),
        "indexer_linears": sum(
            isinstance(module, GgufQwen4ExpIndexerLinear) for module in model.modules()
        ),
        "gguf_embeddings": sum(
            isinstance(module, GgufEmbedding) for module in model.modules()
        ),
        "expert_modules": sum(
            isinstance(module, _GGUF_EXPERTS_TYPE) for module in model.modules()
        ),
        "decoder_layers": sum(
            isinstance(module, Qwen4ExpTextDecoderLayer) for module in model.modules()
        ),
    }
    config = getattr(model, "config", None)
    header = dropped_mtp_header(
        read_gguf_header(str(gguf_path), [str(path) for path in extra_files]), config
    )
    inventory = file_inventory(header, config)
    expected = {
        **{
            key: value
            for key, value in inventory.items()
            if key not in {"file_tensors", "row_splits", "split_sources"}
        },
        "gguf_linears": EXPECTED_GGUF_LINEARS,
        "indexer_linears": EXPECTED_INDEXER_LINEARS,
        "gguf_embeddings": EXPECTED_GGUF_EMBEDDINGS,
        "expert_modules": EXPECTED_EXPERT_MODULES,
        "decoder_layers": EXPECTED_DECODER_LAYERS,
    }
    state = disk_state()
    if state is not None:
        # The PLE table is served from the file, so the model holds no packed parameter for it, but it is
        # still part of the checkpoint: count it where the header counts it, or the inventory would read as
        # one packed tensor and 28.80 GiB short instead of as intentionally elsewhere.
        observed["logical_parameters"] += state.geometry.rows * state.geometry.columns
        observed["packed_parameters"] += 1
        observed["packed_bytes"] += state.geometry.nbytes
        key = str(state.geometry.ggml_type)
        quant_types[key] = quant_types.get(key, 0) + 1
    observed["packed_quant_type_counts"] = quant_types
    errors = [
        f"{key}: expected {value}, found {observed[key]}"
        for key, value in expected.items()
        if observed[key] != value
    ]
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading_info.get(key):
            errors.append(f"{key}={loading_info[key]}")
    outside_cuda = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if tensor.device.type != "cuda"
    ]
    if outside_cuda:
        errors.append(f"model tensors outside cuda:0: {outside_cuda[:8]}")
    if errors:
        raise RuntimeError("Qwen4-35B-A3B load audit failed: " + "; ".join(errors))
    return observed | {
        "loading_info": clean_loading_info(loading_info),
        "file_inventory": inventory,
    }


def audit_mmb_equivalence(model: torch.nn.Module) -> dict[str, Any]:
    """Prove the prepacked MMB bases reproduce a dequantize-then-GEMM reference on real banks.

    One layer of each routed type triple is exercised: layers 0 (IQ2_XXS pair, IQ2_XS down), 24
    (IQ2_XS pair, IQ2_S down) and 32 (IQ2_S pair, IQ3_XXS down). For each projection the packed bank
    is unpacked to its canonical layout, eight experts are dequantized with the independent GGUF
    dequantizer, and the routed matmul and its input gradient are computed in FP32 as the oracle.
    The MMB forward and its input gradient must agree within the BF16 floor. A wrong permutation or
    a wrong tile would not. The run uses eight experts with 32 rows each (256 routed rows), which is
    inside every deployed range.
    """

    named_layers = {
        int(name.split("layers.")[1].split(".")[0]): module
        for name, module in model.named_modules()
        if isinstance(module, _GGUF_EXPERTS_TYPE) and "layers." in name
    }

    # A compact, readable oracle: unflatten one 8-expert slice per bank and multiply per expert.
    def dequant_experts(
        bank: torch.Tensor,
        quant_type: int,
        out_features: int,
        in_features: int,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        selected = bank.index_select(0, expert_indices).contiguous().reshape(-1)
        return dequantize(selected, quant_type, dtype=torch.float32).reshape(
            expert_indices.numel(), out_features, in_features
        )

    def rel_rmse(got: Any, want: Any) -> tuple[float, float]:
        if got is None or want is None:
            raise RuntimeError("MMB equivalence gate produced a missing tensor")
        left, right = got.float().flatten(), want.float().flatten()
        difference = left - right
        rmse = float(
            difference.square().mean().sqrt() / (right.square().mean().sqrt() + 1e-12)
        )
        cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
        return rmse, cosine

    generator = torch.Generator(device="cpu").manual_seed(19_260_820)
    hidden_shape = (256, 2048)
    intermediate = 512
    expert_count = 8
    rows_per_expert = 32
    device = next(model.parameters()).device
    expert_indices = torch.arange(expert_count, dtype=torch.int64, device=device)
    expert_offsets = (
        torch.arange(1, expert_count + 1, dtype=torch.int32, device=device)
        * rows_per_expert
    )
    report: dict[str, Any] = {"experts": expert_count, "rows": hidden_shape[0]}
    for layer_index in (0, 24, 32):
        experts = named_layers[layer_index]
        entry: dict[str, Any] = {}
        # Gate/up pair, forward and input gradient.
        gate_weight = experts.gate_proj
        up_weight = experts.up_proj
        quant_type = int(gate_weight.quant_type)
        gate_canonical = canonical_bank(gate_weight)
        up_canonical = canonical_bank(up_weight)
        gate_values = dequant_experts(
            gate_canonical, quant_type, intermediate, hidden_shape[1], expert_indices
        )
        up_values = dequant_experts(
            up_canonical, quant_type, intermediate, hidden_shape[1], expert_indices
        )
        forward_input = torch.randn(
            *hidden_shape, generator=generator, dtype=torch.float32
        ).to(device=device, dtype=torch.bfloat16)
        gate_grad = torch.randn(
            hidden_shape[0], intermediate, generator=generator, dtype=torch.float32
        ).to(device=device, dtype=torch.bfloat16)
        up_grad = torch.randn(
            hidden_shape[0], intermediate, generator=generator, dtype=torch.float32
        ).to(device=device, dtype=torch.bfloat16)
        mmb_input = forward_input.detach().requires_grad_(True)
        banks = gate_weight.as_subclass(torch.Tensor).reshape(
            int(gate_weight.logical_shape[0]), -1
        )
        up_banks = up_weight.as_subclass(torch.Tensor).reshape(
            int(up_weight.logical_shape[0]), -1
        )
        gate_out, up_out = grouped_mmb_prepacked_pair(
            mmb_input,
            banks,
            up_banks,
            expert_indices,
            expert_offsets,
            quant_type,
            intermediate,
        )
        torch.autograd.backward((gate_out, up_out), (gate_grad, up_grad))
        mmb_dx = mmb_input.grad
        # Oracle in FP32.
        reference_gate = torch.empty_like(gate_out, dtype=torch.float32)
        reference_up = torch.empty_like(up_out, dtype=torch.float32)
        reference_dx = torch.empty(hidden_shape, dtype=torch.float32, device=device)
        hidden_f32 = forward_input.float()
        for expert in range(expert_count):
            rows = slice(
                int(expert * rows_per_expert), int((expert + 1) * rows_per_expert)
            )
            reference_gate[rows] = hidden_f32[rows] @ gate_values[expert].T
            reference_up[rows] = hidden_f32[rows] @ up_values[expert].T
            reference_dx[rows] = (
                gate_grad[rows].float() @ gate_values[expert]
                + up_grad[rows].float() @ up_values[expert]
            )
        pair_entry: dict[str, Any] = {"quant_type": quant_type}
        for label, got, want in (
            ("gate_output", gate_out, reference_gate),
            ("up_output", up_out, reference_up),
            ("pair_input_gradient", mmb_dx, reference_dx),
        ):
            rmse, cosine = rel_rmse(got, want)
            if rmse > 3e-2 or cosine < 0.999:
                raise RuntimeError(
                    f"MMB pair disagrees with the dequantize-GEMM oracle on layer "
                    f"{layer_index} {label}: rmse {rmse}, cosine {cosine}"
                )
            pair_entry[label] = {"rmse": rmse, "cosine": cosine}
        entry["pair"] = pair_entry

        # Down projection, forward and input gradient.
        down_weight = experts.down_proj
        down_type = int(down_weight.quant_type)
        down_canonical = canonical_bank(down_weight)
        down_values = dequant_experts(
            down_canonical, down_type, hidden_shape[1], intermediate, expert_indices
        )
        down_input = torch.randn(
            hidden_shape[0], intermediate, generator=generator, dtype=torch.float32
        ).to(device=device, dtype=torch.bfloat16)
        down_grad = torch.randn(
            hidden_shape, generator=generator, dtype=torch.float32
        ).to(device=device, dtype=torch.bfloat16)
        mmb_down_input = down_input.detach().requires_grad_(True)
        down_bank = down_weight.as_subclass(torch.Tensor).reshape(
            int(down_weight.logical_shape[0]), -1
        )
        down_out = grouped_mmb_prepacked(
            mmb_down_input,
            down_bank,
            expert_indices,
            expert_offsets,
            down_type,
            hidden_shape[1],
        )
        down_out.backward(down_grad)
        down_dx = mmb_down_input.grad
        reference_down = torch.empty_like(down_out, dtype=torch.float32)
        reference_down_dx = torch.empty(
            hidden_shape[0], intermediate, dtype=torch.float32, device=device
        )
        down_input_f32 = down_input.float()
        for expert in range(expert_count):
            rows = slice(
                int(expert * rows_per_expert), int((expert + 1) * rows_per_expert)
            )
            reference_down[rows] = down_input_f32[rows] @ down_values[expert].T
            reference_down_dx[rows] = down_grad[rows].float() @ down_values[expert]
        single_entry: dict[str, Any] = {"quant_type": down_type}
        for label, got, want in (
            ("down_output", down_out, reference_down),
            ("down_input_gradient", down_dx, reference_down_dx),
        ):
            rmse, cosine = rel_rmse(got, want)
            if rmse > 3e-2 or cosine < 0.999:
                raise RuntimeError(
                    f"MMB grouped kernel disagrees with the dequantize-GEMM oracle on layer "
                    f"{layer_index} {label}: rmse {rmse}, cosine {cosine}"
                )
            single_entry[label] = {"rmse": rmse, "cosine": cosine}
        entry["down"] = single_entry
        report[f"layer_{layer_index}"] = entry
    return report


def load_fixed_batch(
    dataset_dir: Path,
    *,
    row_start: int,
    batch_size: int,
    sequence_length: int,
) -> tuple[Dataset, dict[str, torch.Tensor], dict[str, Any]]:
    if sequence_length <= 1 or sequence_length > 2048:
        raise ValueError(
            "The fixed Qwen dataset supports sequence lengths in [2,2048]."
        )
    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, Dataset):
        raise TypeError(f"expected a Dataset at {dataset_dir}, got DatasetDict")
    if row_start < 0 or row_start + batch_size > len(dataset):
        raise IndexError(
            f"requested rows [{row_start},{row_start + batch_size}) outside "
            f"dataset of {len(dataset)} rows"
        )
    selected = dataset.select(range(row_start, row_start + batch_size))
    rows = [selected[index] for index in range(batch_size)]
    input_ids = torch.tensor(
        [row["input_ids"][:sequence_length] for row in rows],
        dtype=torch.int64,
        device="cuda:0",
    )
    valid_lengths = torch.tensor(
        [min(int(row["num_tokens"]), sequence_length) for row in rows],
        device=input_ids.device,
    )
    positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
    attention_mask = (positions < valid_lengths.unsqueeze(1)).long()
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return (
        selected,
        {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
        {
            "dataset_rows": len(dataset),
            "selected_rows": list(range(row_start, row_start + batch_size)),
            "num_tokens": valid_lengths.cpu().tolist(),
            "input_shape": list(input_ids.shape),
        },
    )


def main() -> None:
    args = parse_args()
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "running",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "environment": {
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "device": torch.cuda.get_device_name(0),
            "pid": os.getpid(),
        },
        "timeline": {},
        "memory_before": memory_snapshot(),
    }

    def persist() -> None:
        report["performance_summary"] = summarize_timeline(report["timeline"])
        args.report_output.write_text(json.dumps(report, indent=2) + "\n")

    persist()
    torch.manual_seed(args.seed)
    report["static_configuration"] = {
        "profile": profile.name,
        "compiled_gguf_dequant": configure_compiled_gguf_dequantize(),
        "tiled_value_heads": configure_tiled_value_heads(),
        "ple_disk": configure_ple_disk_residency(
            # The split backbone stores the per-layer embedding as a separate engram file.
            checkpoint=args.model_dir / args.gguf_engram,
            enabled=args.ple_on_disk,
        ),
        "target_modules_pattern": QWEN4_EXP_TARGET_MODULES_PATTERN,
    }

    def load_model():
        return AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            gguf_file=args.gguf_file,
            gguf_extra_files=[args.gguf_engram],
            gguf_mmap_policy="pread",
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=None,
            device_map={"": "cuda:0"},
            output_loading_info=True,
        )

    model, loading_info = run_phase(report["timeline"], "load", load_model)
    model.config.use_cache = False
    model.config.output_router_logits = False
    model.config.router_aux_loss_coef = 0.0
    if args.ple_on_disk:
        # Before the inventory: the load audit counts what the model holds, and the disk-backed PLE table is
        # held by the file, so its install has to be visible by then.
        report["ple_disk"] = require_ple_disk_residency(
            model,
            expected_rows=profile.ple_table_rows,
            expected_dim=profile.ple_table_dim,
        )
    report["load_audit"] = audit_loaded_model(
        model,
        loading_info,
        args.model_dir / args.gguf_file,
        [args.model_dir / args.gguf_engram],
    )
    report["ple"] = audit_ple_table(model, profile=profile)
    # The routed expert banks are converted to the prepacked MMB layout once, right after the load
    # and before any adapter exists. One bank at a time, replaced in place, so the canonical buffer
    # is released before the next bank and the resident set does not grow.
    report["mmb_prepack"] = run_phase(
        report["timeline"],
        "mmb_prepack",
        lambda: configure_mmb_prepack(model, profile=profile),
    )
    require_complete_mmb_prepack(report["mmb_prepack"], profile=profile)
    report["mmb_banks"] = audit_mmb_prepacked_banks(model)
    require_complete_mmb_banks(report["mmb_banks"], profile=profile)
    report["mmb_unpack"] = run_phase(
        report["timeline"],
        "mmb_unpack_verification",
        lambda: verify_mmb_unpack_against_file(
            model,
            args.model_dir / args.gguf_file,
            [args.model_dir / args.gguf_engram],
        ),
    )
    report["qsa"] = audit_qsa_indexer(
        model, model.config, args.sequence_length, profile=profile
    )
    report["ranking"] = configure_fast_moe_ranking(model, profile=profile)
    report["frozen_mmq"] = configure_qwen4_exp_frozen_mmq(model, profile=profile)
    require_complete_qwen4_exp_frozen_mmq(report["frozen_mmq"], profile=profile)
    report["qsa_attention"] = configure_qwen4_exp_qsa_attention(
        model, sequence_length=args.sequence_length, profile=profile
    )
    require_complete_qwen4_exp_qsa_attention(
        report["qsa_attention"],
        profile=profile,
        sequence_length=args.sequence_length,
    )
    # The attention kernels are proven against the model's own SDPA chain before the indexer's short
    # circuit is installed, so the reference path still runs the model's own selection.
    report["qsa_attention_equivalence"] = run_phase(
        report["timeline"],
        "qsa_attention_equivalence",
        lambda: audit_qsa_attention_equivalence(
            model, model.config, args.sequence_length, profile=profile
        ),
    )
    report["mmb_equivalence"] = run_phase(
        report["timeline"],
        "mmb_equivalence",
        lambda: audit_mmb_equivalence(model),
    )
    report["qsa_indexer_skip"] = run_phase(
        report["timeline"],
        "qsa_indexer_skip",
        lambda: audit_qsa_indexer_skip(
            model, model.config, args.sequence_length, profile=profile
        ),
    )
    report["tiled_value_heads"] = dict(
        report["static_configuration"]["tiled_value_heads"]
    )
    report["tiled_value_heads"].update(
        require_tiled_value_heads(
            model, expected_gdn_layers=profile.gated_delta_net_layers
        )
    )
    # The tiled convention is proven through the loader: the four recurrent projections and
    # `out_proj` must hold the checkpoint's own tiled-order bytes, not a reordered copy.
    report["gdn_payloads"] = run_phase(
        report["timeline"],
        "gdn_payload_audit",
        lambda: audit_gdn_payloads(
            model,
            args.model_dir / args.gguf_file,
            [args.model_dir / args.gguf_engram],
            profile=profile,
        ),
    )
    report["fused_norms"] = configure_qwen4_exp_fused_norms(model, profile=profile)
    require_complete_qwen4_exp_fused_norms(report["fused_norms"], profile=profile)
    report["fused_norm_equivalence"] = run_phase(
        report["timeline"],
        "fused_norm_equivalence",
        lambda: audit_fused_norm_equivalence(
            model, args.sequence_length, profile=profile
        ),
    )
    report["hc_norm"] = configure_qwen4_exp_hc_norm(model, profile=profile)
    require_complete_qwen4_exp_hc_norm(report["hc_norm"], profile=profile)
    report["hc_injection"] = configure_qwen4_exp_hc_injection(model, profile=profile)
    require_complete_qwen4_exp_hc_injection(report["hc_injection"], profile=profile)
    report["memory_after_load"] = memory_snapshot()
    persist()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=QWEN4_EXP_TARGET_MODULES_PATTERN,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        init_lora_weights=True,
    )

    def inject_adapters():
        register_qwen4_exp_adapters(
            lora_config, model, expert_prior=profile.expert_prior, profile=profile
        )
        return get_peft_model(model, lora_config, autocast_adapter_dtype=False)

    model = run_phase(report["timeline"], "adapter_injection", inject_adapters)
    apply_qwen4_exp_liger_fused_linear_cross_entropy(model, profile=profile)
    if args.fused_preparation:
        report["fused_preparation"] = configure_fused_preparation(model)
        require_fused_preparation(
            report["fused_preparation"], expected_gdn_layers=count_gdn_layers(model)
        )
        persist()
    report["liger_loss"] = {
        "patched": True,
        "lm_head_quant_type": int(
            cast(GgufQuantizedParameter, model.lm_head.weight).quant_type
        ),
    }
    report["injection_audit"] = audit_adapter_injection(model, profile=profile)
    # The norm weights are frozen by the adapter injection, which is the state the kernel and its
    # predicate expect, so this gate runs after it rather than beside the other patches.
    report["hc_norm_equivalence"] = run_phase(
        report["timeline"],
        "hc_norm_equivalence",
        lambda: audit_hc_norm_equivalence(
            model, model.config, args.sequence_length, profile=profile
        ),
    )
    report["hc_injection_equivalence"] = run_phase(
        report["timeline"],
        "hc_injection_equivalence",
        lambda: audit_hc_injection_equivalence(
            model, args.sequence_length, profile=profile
        ),
    )
    initial_b = [
        torch.count_nonzero(parameter.detach())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".lora_B" in name
    ]
    initial_b_nonzero = torch.stack(initial_b).cpu()
    report["injection_audit"]["initial_b_tensors"] = len(initial_b)
    report["injection_audit"]["initial_b_nonzero_tensors"] = int(
        torch.count_nonzero(initial_b_nonzero)
    )
    if bool(torch.any(initial_b_nonzero).item()):
        raise RuntimeError("LoRA-B factors must be zero-initialized")

    persist()

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False,
            "context_fn": checkpoint_context_fn,
        }
    )
    model.enable_input_require_grads()
    model.train()
    report["checkpointing"] = audit_training_contract(
        model,
        decoder_type=Qwen4ExpTextDecoderLayer,
        expected_layers=profile.decoder_layers,
    ) | {"policy": "per_decoder_layer"}
    report["memory_after_adapters"] = memory_snapshot()

    selected_dataset, batch, data_report = load_fixed_batch(
        args.dataset_dir,
        row_start=args.row_start,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
    )
    report["data"] = data_report
    # The trainer runs this model under autocast (`bf16=True`), so the audit checks the trainer's own
    # activation dtype here rather than only the no-autocast path the measurements use. It runs in
    # the state the trainer has: adapters injected, model in train mode, checkpointing on.
    report["autocast_dtype"] = run_phase(
        report["timeline"],
        "autocast_dtype",
        lambda: audit_autocast_dtypes(model, batch),
    )
    optimizer = run_phase(
        report["timeline"],
        "optimizer_create",
        lambda: AdamW8bitSR(
            model.named_parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            routed_expert_decay=args.moe_weight_decay,
        ),
    )
    report["optimizer"] = audit_optimizer(optimizer, model)
    report["memory_after_optimizer_create"] = memory_snapshot()
    packed_before = representative_packed_state(model)
    report["packed_before"] = packed_before
    mmb_before = mmb_canonical_identity(model)
    report["mmb_before"] = mmb_before
    # Snapshot the PLE table here rather than at load time: adapter injection freezes the base
    # parameters, and freezing a parameter bumps its version counter.
    ple_before = audit_ple_table(model, profile=profile)["identity"]
    persist()

    # The equivalence gates dequantize a whole dense expert axis per module, which grows the
    # allocator's reserved pool and leaves the machine short of free memory. Release it here, before
    # the first measured step, so the step numbers describe the step and not the audit's own gates.
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    report["memory_before_first_step"] = memory_snapshot()

    require_complete = args.sequence_length == 2048
    optimizer.zero_grad(set_to_none=True)
    ranking_state, ranking_handles = attach_ranking_value_check(model, profile=profile)
    first_output = run_phase(
        report["timeline"], "first_forward", lambda: model(**batch, use_cache=False)
    )
    for handle in ranking_handles:
        handle.remove()
    report["ranking"].update(ranking_state)
    tiled_state = tiled_value_head_report()
    report["tiled_value_heads"]["tiled_rewrites"] = tiled_state["tiled_rewrites"]
    report["tiled_value_heads"]["layers_taking_the_tiled_broadcast"] = tiled_state[
        "layers"
    ]
    if tiled_state["layers"] != EXPECTED_GATED_DELTA_NET_LAYERS:
        raise RuntimeError(
            "the tiled value-head broadcast did not run in every GatedDeltaNet layer: "
            f"{tiled_state['layers']} of {EXPECTED_GATED_DELTA_NET_LAYERS}"
        )
    if ranking_state["layers"] != report["ranking"]["qwen4"]:
        raise RuntimeError(
            f"expected {report['ranking']['qwen4']} routed layers in the selection check, "
            f"saw {ranking_state['layers']}"
        )
    if ranking_state["threshold_violations"]:
        raise RuntimeError(
            "the streaming selection returned an expert below the kth score: "
            f"{ranking_state['threshold_violations']} violations"
        )
    relative_rmse = math.sqrt(
        ranking_state["weight_squared_error"]
        / (ranking_state["weight_squared_reference"] + 1e-12)
    )
    ranking_state["relative_rmse"] = relative_rmse
    report["ranking"]["relative_rmse"] = relative_rmse
    if relative_rmse > 3e-2:
        raise RuntimeError(
            "the streaming selection changed a selected routing weight: "
            f"relative RMSE {relative_rmse}"
        )
    persist()
    # The chunked packed Q5_K loss owns the head boundary, so no logits tensor reaches this gate.
    validate_loss_output(first_output, "first forward")
    first_loss = float(first_output.loss.detach())
    run_phase(report["timeline"], "first_backward", first_output.loss.backward)
    first_gradients = summarize_gradients(model, "first_backward")
    validate_first_gradients(first_gradients, require_complete=require_complete)
    report["first_backward"] = {
        "loss": first_loss,
        "gradients": first_gradients,
    }
    del first_output
    persist()

    clip_norm = run_phase(
        report["timeline"],
        "gradient_clip",
        lambda: torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            args.max_grad_norm,
        ),
    )
    if not bool(torch.isfinite(clip_norm).item()):
        raise RuntimeError("gradient clipping returned a nonfinite norm")
    report["clip_norm_before"] = float(clip_norm)
    run_phase(report["timeline"], "optimizer_step", optimizer.step)
    first_update = summarize_b_updates(model)
    expected_unchanged = {
        name for name in first_gradients["missing"] if ".lora_B" in name
    }
    if set(first_update["unchanged"]) != expected_unchanged:
        raise RuntimeError("LoRA-B update coverage differs from gradient coverage")
    if require_complete and first_update["changed_tensors"] != first_update["tensors"]:
        raise RuntimeError(
            f"some LoRA-B tensors did not update: {first_update['unchanged'][:8]}"
        )
    report["first_update"] = first_update
    persist()

    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    second_output = run_phase(
        report["timeline"], "second_forward", lambda: model(**batch, use_cache=False)
    )
    validate_loss_output(second_output, "second forward")
    second_loss = float(second_output.loss.detach())
    run_phase(report["timeline"], "second_backward", second_output.loss.backward)
    second_gradients = summarize_gradients(model, "second_backward")
    validate_second_gradients(second_gradients, require_complete=require_complete)
    report["second_backward"] = {
        "loss": second_loss,
        "gradients": second_gradients,
    }
    del second_output

    packed_after = representative_packed_state(model)
    report["packed_after"] = packed_after
    if packed_before != packed_after:
        raise RuntimeError("representative packed payload identity or checksum changed")
    mmb_after = mmb_canonical_identity(model)
    report["mmb_after"] = mmb_after
    if mmb_before != mmb_after:
        raise RuntimeError(
            "an unpacked routed expert bank's payload identity changed during the update"
        )
    ple_after = audit_ple_table(model, profile=profile)["identity"]
    report["ple_after"] = ple_after
    if ple_before != ple_after:
        raise RuntimeError("the PLE n-gram table identity changed during the update")
    report["memory_after_measured_steps"] = memory_snapshot()
    persist()

    def complete_update(label: str) -> dict[str, Any]:
        return complete_training_update(
            model,
            optimizer,
            batch,
            label=label,
            max_grad_norm=args.max_grad_norm,
        )

    for step in range(1, args.max_steps):
        report.setdefault("extra_steps", []).append(
            complete_update(f"extra_step_{step}")
        )
        persist()

    if args.profile_output is not None:
        report["profile"] = profile_warmed_training_update(
            model,
            complete_update,
            output_path=args.profile_output,
            metadata={
                "batch_size": args.batch_size,
                "sequence_length": args.sequence_length,
                "rank": args.rank,
                "checkpointing": report["checkpointing"],
                "experts_implementation": QWEN4_EXP_EXPERTS_IMPLEMENTATION,
            },
        )

    del selected_dataset
    if args.ple_on_disk:
        # The counters are per-forward, so they are read now rather than at install time.
        ple_state = disk_state()
        if ple_state is None:
            raise RuntimeError("the PLE disk state disappeared during the run")
        report["ple_disk"] = ple_state.report()
    report["status"] = "passed"
    report["memory_final"] = memory_snapshot()
    persist()
    print(f"QWEN4-35B GATE PASS: {args.report_output}", flush=True)


if __name__ == "__main__":
    main()
