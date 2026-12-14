# Qwen4-Exp LoRA training plan for gfx1151

## Result

One complete rank-4 LoRA update on `Qwen4ExpForCausalLM` from the persistent GGUF checkpoint is the unit this project validates: batch 1, sequence length 2048, the complete model on `cuda:0`, and per-decoder-layer non-reentrant gradient checkpointing.

## Audit and profile

```bash
python audit_qwen4_exp_training_step.py \
  --batch-size 1 --sequence-length 2048 --max-steps 1 --rank 4 --alpha 4 \
  --report-output ~/tmp/test_no_unsloth/qwen4_exp/audit/qwen4_exp_training_report.json \
  --profile-output ~/tmp/test_no_unsloth/qwen4_exp/audit/qwen4_exp_training_step_profile.json
```

`--profile-output` names the profile report. The Kineto trace is written beside it as `qwen4_exp_training_step_profile.trace.json`. All three canonical commands use `--max-steps 1`. The defaults load the split checkpoint: `--gguf-file` names the first backbone shard and `--gguf-engram` the separate PLE-only file. The profile's warm-up and traced updates are the measurement. A separate warm validation run is under `audit/validation/`. The accepted report, profile and trace are under `audit/accepted/`.

Artifacts:
- current gate report: `~/tmp/test_no_unsloth/qwen4_exp/audit/qwen4_exp_training_report.json`.
- current profile report and trace: `~/tmp/test_no_unsloth/qwen4_exp/audit/qwen4_exp_training_step_profile.json` and `.trace.json`.
- accepted report/profile/trace: `~/tmp/test_no_unsloth/qwen4_exp/audit/accepted/qwen4_final_report.json` and `qwen4_final_profile.json` / `.trace.json`.
- warm validation report: `~/tmp/test_no_unsloth/qwen4_exp/audit/validation/qwen4_training_report_warm_validation.json`.
- light-profile runs and backups: `~/tmp/test_no_unsloth/qwen4_exp/profiles/`.
- QSA launch screen: `~/tmp/test_no_unsloth/qwen4_exp/bench/qsa_bwd_current.json`.

The current audit passes on the active split checkpoint, `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` plus `Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file`: 61.85 GiB resident after load, 448 packed parameters, 64,927,247,360 packed bytes, and 699,678,720 trainable parameters in 792 BF16 adapter tensors across 348 wrapped modules. The current command runs torch `2.15.0+rocm10.3.0a20261101` / HIP `7.18.26434` / Triton `3.9.0`. The accepted baseline ran torch `2.14.0+rocm10.2.0a20261003` / HIP `7.17.26392`.

One complete update currently costs 9.62 s: 2.75 s forward, 6.75 s backward, 0.03 s gradient clipping and 0.11 s of the optimizer step. The accepted 10.2 baseline was 9.31 s, so the current re-audit is 3.3% slower. Two independent warm validation updates were 9.6176 and 9.6179 s. The load is I/O- and cache-sensitive at 24.98-25.88 s. The first update is compile-cache-sensitive at 10.14-10.34 s and is not used as a speed result.

Memory is 61.85 GiB resident after load, 63.15 GiB with the adapters, and a 67.34 GiB allocated / 68.39 GiB reserved peak in the machine's 124.0 GiB pool, with 5.26 GiB of process RSS after the measured steps and no process swap. The PLE-on-disk mode was not rerun in this 10.3 audit. Its accepted measurement took the step under 40 GiB.

The accepted 10.2 baseline's GatedDeltaNet kernel round is still the reference for that optimization: `gdn_bwd_dhu.py`, `gdn_bwd_dqkwg.py` and `gdn_wu_recompute.py` replaced three FLA kernels and took the update from 10.14 s to 9.31 s. Two of them survive the fla 0.6.1 retarget (`gdn_bwd_dqkwg` is removed with fla 0.6.1: FLA replaced `chunk_bwd_dqkwg` with `chunk_gated_delta_rule_bwd_wy_dqkg`, whose inputs (`A`, `beta`, `v_new`) are a different decomposition, so our launcher no longer applies. `gdn_bwd_dhu` and `gdn_wu_recompute` are retargeted to the new FLA call sites (`fla.ops.gated_delta_rule.chunk_bwd`)).

The current 10.3 re-audit keeps them installed but measures the GatedDeltaNet family at 2.08 s, with `chunk_bwd_kernel_dqkwg` at 370.7 ms against the accepted 299.7 ms. That is a launch/FLA-0.6 retune question, not a reason to remove the replacements.

No family dominates any more, but the current order has moved. Routed experts are still first at about 2.91 s, the GatedDeltaNet family is second at about 2.08 s, and hyper-connections are about 1.33 s. QSA attention is about 0.64 s, up from 0.52 s, and its dQ kernel is the largest single regression in the current profile.

Future optimization must preserve the production contract: packed GGUF payloads stay the only base-weight representation, adapters stay rank-4 BF16 with ordinary PEFT names, the complete model stays on `cuda:0`, checkpointing stays non-reentrant and verified on all 48 layers, and unsupported geometry fails closed rather than falling back silently.

## Current state

| Area | State |
| --- | --- |
| Packed GGUF load, payload audit and `Q2_0` support | Complete |
| Native dense packed MMQ for the ordinary projections | Complete |
| Routed experts on the shared grouped-MMQ base with AITER factors | Complete |
| Packed LM-head loss | Complete |
| Router selection on the shared streaming kernel | Complete |
| QSA attention and the indexer fast path | Complete. dQ launch retune pending |
| Fused norms (plain, gated, grouped) | Complete |
| Hyper-connection fused norm | Complete |
| GatedDeltaNet value-head convention and native `out_proj` | Complete |
| GatedDeltaNet kernel replacements (walk, `dqkwg`, W/U) | Complete and wired. `dqkwg` retune pending |
| GatedDeltaNet fused preparation | Written and tested, not wired |
| PLE table on disk (opt-in) | Complete and measured |
| llama.cpp adapter export for this surface | Complete |
| Current ROCm 10.3 / Triton 3.9 B1 re-audit | Complete. 9.62 s, 3.3% above accepted |
| Triton 3.9 launch retune (QSA dQ, GDN `dqkwg`) | Pending |
| Physical B4 and B16 full update | Pending |

The production stack is assembled and accepted at physical B1/S2048 on the 10.2 baseline. The current 10.3 / Triton 3.9 re-audit passes every gate but is 3.3% slower. The additional time is concentrated in QSA's dQ launch (about 0.11 s), the GatedDeltaNet `dqkwg` path (about 0.10 s), and smaller AITER/router/hyper-connection costs, partly offset by a lower PLE cost. The packed-MMQ base, grouped-MMQ base, ordinary projections and elementwise kernels are flat.

What is left is attribution-driven work inside `torch-ggml-ops` and in the model rather than new wiring: the routed experts' paired `Q2_0` forward body, the residual-stream arithmetic the decoder layer owns, the hyper-connection elementwise chain, and the fused preparation's 6.3 GiB of saved state, which is why it is written but disconnected. Memory is a solved question at the model's own size: the PLE table can move to the file, which takes the step under 40 GiB, and what remains resident is the 31.6 GiB of routed experts, which every step reads in full.

A physical B4 then B16 full update is the next milestone. The kernels and their isolated measurements already cover both.

## Production contract

### Model

The active checkpoint is split. The backbone is `~/models/qwen4/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` (37,623,740,192 bytes, `general.file_type = 41`, MOSTLY_Q2_0, quantized by ISTA DASLab) and the per-layer embedding table is `~/models/qwen4/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file` (28,800,138,432 bytes, IQ4_NL). Together they are 66,423,878,624 bytes = 61.86 GiB.

It is a non-uniform mixed-precision conversion of the same base model as the APEX-I-Nano and IQ4_NL files, and the three are directly comparable at `-c 8192 --chunks 1`: PPL 3.6730 against 3.6257 (APEX-I-Nano) and 3.4149 (IQ4_NL). `general.architecture = qwen4exp`, native model type `qwen4_exp_text`.

| Property | Value |
| --- | --- |
| tensors | 1224 across the two files (448 packed, 61.852 GiB total, 60.470 GiB packed) |
| backbone file | `...-00001-of-00002.gguf`, 1223 tensors, 37,623,740,192 bytes |
| engram file | `...engram-IQ4_NL.gguf_file`, 1 tensor, 28,800,138,432 bytes |
| decoder layers | 48 |
| linear attention (GatedDeltaNet) layers | 36 |
| QSA layers | 12 (indices 3, 7, 11, ..., 47, `attention.compress_ratios = 4`) |
| hidden size | 2560 |
| hyper-connections | `hc_count = 4`, `hc_lowrank = 320` (stream width 10240) |
| attention | 24 query heads, 2 KV heads, head dim 256 |
| GatedDeltaNet | 16 key heads, 48 value heads, head and value dim 128, conv kernel 4, sigmoid output gate |
| QSA indexer | 4 query heads, head dim 128, budget 2048, compress ratio 4, `block_topk = 512` |
| MoE | 512 experts, top-10, expert intermediate 640, shared expert 640 |
| PLE | one site, decoder layer index 1 (one-based 2), `ngram_size = 3`, 8 heads per n-gram, head dim 160, conv kernel 4 |
| PLE table | `per_layer_token_embd.weight`, logical `[320001536, 160]` = 51.2 B parameters, IQ4_NL, 26.82 GiB |
| routed experts | 144 tensors (gate, up, down), all `Q2_0`, 32,400 MiB |
| token embedding | `token_embd.weight` Q3_K, 260.5 MiB |
| LM head | `output.weight` Q5_K, 416.8 MiB, untied |
| hyper-connection weights | 194 projections in BF16 (1.18 GiB), the rest F32 |
| context metadata | 262144 (training uses 2048) |

Types present (GGML id: count, packed bytes): Q2_0 202 / 31.71 GiB, IQ4_NL 8 / 26.83 GiB (27.4 of the 26.8 GiB total is the PLE table), BF16 483 / 1.37 GiB, Q3_K 91 / 0.72 GiB, Q5_K 16 / 0.49 GiB, IQ4_XS 56 / 0.41 GiB, Q4_K 38 / 0.22 GiB, Q6_K 12 / 0.08 GiB, Q4_0 16 / 14 MiB, F32 292 / 9 MiB, Q5_0 7 / 7 MiB, Q8_0 2 / 3 MiB, F16 1 / 22 KiB.

`transformers.integrations.gguf.dequant` implements all of them - `Q2_0` (id 42) was added for this checkpoint - so the generic path can execute every tensor in this file.

`Q2_0` is `QK2_0 = 64` weights per block in 18 bytes: an fp16 scale, then sixteen bytes holding four consecutive 2-bit codes each, lowest bits first, and code `q` is the level `q - 1` (so -1, 0, 1, 2, times the scale). There is no codebook, which is why this recipe is both cheap to decode and easy to fuse, and why the expert path stopped paying the IQ1_S/IQ2_XXS codebook lookup that dominated the previous checkpoint.

The decoder was verified against the real files before anything was trained on it, and the checks are part of the contract:
- Structural: the reader derives every tensor's byte size from its block geometry, so a wrong geometry desynchronizes every offset after the first `Q2_0` tensor. With 64 weights per 18 bytes the two files' 1224 tensors lay out to exactly their lengths: the backbone's 1223 tensors end at 37,623,740,192 bytes and the engram's one tensor at 28,800,138,432 bytes, with 0 bytes left over in either after the last tensor at a 32-byte alignment, and the 202 `Q2_0` tensors account for 34,047,037,440 bytes.
- Cross-file: seven real `Q2_0` tensors (both routed expert shapes, one shared expert, three attention projections, one PLE projection) decode against the same tensors of the `Qwen3.8-Flash-Next-Q8_0.gguf` conversion, which the already-validated `Q8_0` path decodes. Cosine similarity is 0.856 to 0.936, the least-squares slope 0.83 to 1.00, the intercept at most 2e-5 of the scale, and the relative L2 error 0.35 to 0.55, which is what 2.25 bits per weight buys. The intercept is the sharp check: it is the level offset, so a wrong code mapping would move it far more than the quantization noise does.
- Reference: a numpy transcription of `dequantize_row_q2_0` from `ggml/src/ggml-quants.c`, written independently of the torch decoder, is bitwise equal to it on real tensor bytes, on 512 synthetic blocks that cover all four codes and all byte positions, and (under `equal_nan`) on fully random bytes, NaN scales included. `~/tmp/test_no_unsloth/qwen4_q2_0_verify.py` runs all of it.
- Upstream test: `tests/quantization/ggml/test_gguf_integration.py` passes, including the `Q2_0ReferenceTest` and the all-types comparison against `gguf-py`'s numpy decoders, which now names the types `gguf-py` has no numpy decoder for instead of failing on them.

### Target workload

- device `cuda:0`, architecture `gfx1151`, wave32, 64 KiB LDS limit.
- BF16 activations and rank-4 BF16 adapters.
- sequence length 2048, fixed.
- physical batches 1, 4 and 16.
- no CPU offload.
- per-decoder-layer non-reentrant checkpointing.
- checkpoint-specific packed tensor types and shapes.

| Physical batch | Tokens | Routed rows (top-10) | Delta-rule state `[B,48,128,128]` fp32 |
| ---: | ---: | ---: | ---: |
| 1 | 2,048 | 20,480 | 3 MiB |
| 4 | 8,192 | 81,920 | 12 MiB |
| 16 | 32,768 | 327,680 | 50 MiB |

Placement and loading are part of the contract, because this machine's unified memory is what limits the measurements:
- `gguf_mmap_policy="pread"`, never file-backed mmap. On this APU a mapped source is charged twice against the same budget (GPU plus page cache) and the load OOMs, see safetensors#728.
- The reader's pinned staging is bounded. `pread` is fast because the buffer it reads into is pinned, which turns the following transfer into a direct DMA, but PyTorch's host caching allocator retains a freed pinned block per size class, and on a unified-memory device those blocks are charged to the same pool as the model. A 28.8 GB read therefore left a 32 GiB pinned block resident for the rest of the process. `_GgufFileReader` now stages reads above one gibibyte in a pageable buffer (`PINNED_STAGING_LIMIT_BYTES`), so the load keeps the pinned path for every other tensor: the retained footprint falls from 34.1 GiB to 2.1 GiB and the load time is unchanged (`~/transformers/src/transformers/integrations/gguf/reader.py`).
- The PLE table stays on `cuda:0` by default. `_no_placement_params` only affects automatic device maps, and this project passes an explicit `device_map={"": "cuda:0"}`. `--ple-on-disk` (or `QWEN4_PLE_ON_DISK=1` in the trainer) leaves its payload in the GGUF file and gathers rows per forward instead, which is the mode to train in when memory rather than time is the constraint. General host offload remains a later option, not a current one.
- No allocator tuning. `expandable_segments` was tried and is not needed: the end-to-end test in `~/transformers` passes without it, and so does this audit, with the same load time and less retained memory.

The tokenizer is the Qwen3.5/3.6 tokenizer: identical `tokens` and `merges` SHA256 against the Qwen3.6 GGUF, ids `0..248043` and all 26 added tokens identical to the HF `Qwen/Qwen3.5-35B-A3B` tokenizer, and 150 raw corpus documents encode identically. `data_tokenized_qwen3.5` is reused unchanged (1,961,644 rows of `uint32[2048]` plus `num_tokens`).

Padding is id 248044, and the model rewrites padded positions to its EOS before the PLE lookup.

### Adapter surface

Rank 4, `lora_alpha = 4`, no dropout, no bias, no DoRA, no merging. `target_modules` is the single indexer-excluding pattern in `qwen4_exp_lora.py`.

| Family | Pattern | Base shape | Count | A / B per module | Parameters |
| --- | --- | --- | ---: | --- | ---: |
| GatedDeltaNet QKV | `linear_attn.in_proj_qkv` | `[10240, 2560]` | 36 | `[4,2560]` / `[10240,4]` | 1,843,200 |
| GatedDeltaNet gate | `linear_attn.in_proj_z` | `[6144, 2560]` | 36 | `[4,2560]` / `[6144,4]` | 1,253,376 |
| GatedDeltaNet output | `linear_attn.out_proj` | `[2560, 6144]` | 36 | `[4,6144]` / `[2560,4]` | 1,253,376 |
| QSA query | `self_attn.q_proj` | `[12288, 2560]` | 12 | `[4,2560]` / `[12288,4]` | 712,704 |
| QSA key | `self_attn.k_proj` | `[512, 2560]` | 12 | `[4,2560]` / `[512,4]` | 147,456 |
| QSA value | `self_attn.v_proj` | `[512, 2560]` | 12 | `[4,2560]` / `[512,4]` | 147,456 |
| QSA output | `self_attn.o_proj` | `[2560, 6144]` | 12 | `[4,6144]` / `[2560,4]` | 417,792 |
| Shared expert gate | `mlp.shared_expert.gate_proj` | `[640, 2560]` | 48 | `[4,2560]` / `[640,4]` | 614,400 |
| Shared expert up | `mlp.shared_expert.up_proj` | `[640, 2560]` | 48 | `[4,2560]` / `[640,4]` | 614,400 |
| Shared expert down | `mlp.shared_expert.down_proj` | `[2560, 640]` | 48 | `[4,640]` / `[2560,4]` | 614,400 |
| Ordinary total | | | 300 | | 7,618,560 |
| Routed gate/up | `mlp.experts.lora_A` / `lora_B` | `[512, 1280, 2560]` | 48 | `[512,4,2560]` / `[512,1280,4]` | 377,487,360 |
| Routed down | `mlp.experts.lora_A_down` / `lora_B_down` | `[512, 2560, 640]` | 48 | `[512,4,640]` / `[2560,4]` | 314,572,800 |
| Expert total | | | 48 | | 692,060,160 |
| Trainable total | | | 348 wrappers | | 699,678,720 |

The routed expert adapter is one wrapper per `GgufExperts` module, not per projection: the module owns `gate_proj`, `up_proj`, and `down_proj` as packed rank-3 parameters, so only the complete expert operation is a correct target. Gate and up share one family because the checkpoint stores them as one pair.

Factors are per-expert planes, so a single tensor covers all 512 experts and every tensor receives a gradient even when some experts are never selected.

Frozen and adapter-free: the PLE table and all embeddings, the QSA indexer (`index_qk_proj.q_proj`, `index_qk_proj.k_proj`, `q_layernorm`, `k_layernorm` - its selection is a `topk` with no gradient, so an adapter there would never update), `shared_expert_gate`, hyper-connection projections, all 184 norms, `dt_bias`, `A_log`, `linear_attn.conv1d`, `ple.conv1d`, `ple.key_proj`, `ple.value_proj`, and the tied/untied LM head.

The 48 routers are adapter-free in this script too, but their patch does not freeze them: `configure_fast_moe_ranking` replaces the forward only and leaves the gates' gradient flags as it found them, so a run that trains the gates directly keeps them trainable. What freezes them here is PEFT, which turns off every parameter outside its adapter prefixes.

Two of the frozen sites above still get native kernels, because they are executed on every token and are big enough to pay for it.

### Required semantics

- Packed GGUF payloads are the frozen source of truth. Production must not materialize a logical dequantized base matrix for a whole layer.
- Only adapters receive gradients. Every packed parameter, norm, router, embedding and the LM head stay frozen and gradient-free.
- `bitsandbytes` is used only by `adamw_8bit`, for adapter parameters only.
- Serialized adapters keep ordinary PEFT names and rank-4 shapes.
- LoRA-A always consumes the original unquantized BF16 activation.
- GatedDeltaNet keeps llama.cpp's tiled value-head order end to end (`gdn_tiled_value_heads.py`), so `out_proj` consumes the packed columns in their own order and no projection carries an input permutation.
- That tiled order stops at the checkpoint boundary: `gdn_stock_checkpoints.py` writes adapter factors and `optimizer.pt` in transformers' grouped order (permuting the three value-axis factors and the same parameters' optimizer state) and permutes them back on `resume_from_checkpoint`, so `convert_lora_to_gguf.py` sees the layout it assumes. Nothing runs per step.
- Fused norm patches stay instance-local, keep module classes, parameter names, shapes and dtypes unchanged, and fail closed unless the expected inventory is handled.
- Router-logit retention and the router auxiliary loss stay disabled. Top-10 dispatch stays active.
- Unsupported architecture, batch, sequence length, layout, dtype, mask, cache or grouped-GEMM shape falls closed to the model's own path or is rejected.
- The real project dataset is not scanned, aggregated, regenerated or rewritten without explicit approval.

## Latest measured results

The current canonical command uses `--max-steps 1` on torch `2.15.0+rocm10.3.0a20261101` / HIP `7.18.26434` / Triton `3.9.0`. The ROCm 10.2 accepted total and the optimization A/B numbers are retained only for comparison.

### Full-model B1 update

The current re-audit uses physical B1/S2048 with 48 non-reentrant decoder checkpoints. The accepted baseline used torch `2.14.0+rocm10.2.0a20261003` / HIP `7.17.26392` on the same geometry.

| Update | Forward | Backward | Gradient clip | Optimizer | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current warm untraced (10.3) | 2.746 s | 6.734 s | 29.6 ms | 107.2 ms | 9.618 s |
| Current Kineto traced (10.3) | 2.753 s | 6.752 s | 29.9 ms | 109.6 ms | 9.644 s |

Two independent warm validation updates were `9.6176` and `9.6179 s`. They confirm the profile warm-up. The current update is 3.3% slower than the accepted baseline. The time is not one kernel: QSA dQ adds about 0.11 s, GatedDeltaNet adds about 0.10 s, and AITER/router/hyper-connection costs add roughly 0.08 s, partly offset by a lower PLE cost. The packed-MMQ, grouped-MMQ, ordinary-projection and elementwise families are flat.

The current first update is cache-sensitive: `10.34 s` in the profile run and `10.14 s` in the warm-cache validation. The first forward is `3.18-3.38 s` against the warm `2.75 s`. The load is also I/O/cache-sensitive at `24.98-25.88 s`. Neither one-time cost is part of the 9.62 s update number.

The current measured losses are `3.490606` and `3.486475`. The current clipping norms are `0.27539`, `0.27903`, `0.27930` and `0.33203` for the first, second, warm and traced updates. The small loss movement from the accepted run is toolchain/router numerics, not a correctness failure.

The current Kineto trace is `~/tmp/test_no_unsloth/qwen4_exp/audit/qwen4_exp_training_step_profile.trace.json` (103 MB). The profile report is the `--profile-output` JSON. The trace is its sibling `.trace.json`.

### Whole-update attribution

The current 10.3 family totals were remeasured with `~/tmp/test_no_unsloth/qwen4_light_profile.py` under the same wiring plus the Kineto trace for the kernel deltas. The accepted column is retained only to size the regressions.

| Family | Accepted total | Current total | Change |
| --- | ---: | ---: | ---: |
| routed experts | 2.902 s | 2.907 s | flat |
| GatedDeltaNet | 1.986 s | 2.081 s | +4.8% |
| ordinary projections | 1.485 s | about 1.48 s | flat |
| hyper-connections | 1.340 s | about 1.32-1.34 s | flat within attribution noise |
| QSA attention | 0.521 s | 0.643 s | +23% |

The QSA change is the current profile's largest single regression. QSA backward is `511.1 ms` against the accepted `381.1 ms`. Forward is `66.2 ms` against `69.4 ms`, and recomputation is `66.1 ms` against `70.9 ms`. Kineto attributes `195.6 ms` to `_qsa_dq_kernel` alone, while `_qsa_dkdv_gluon_kernel` is only `244.9 ms` against `234.6 ms` (+4.4%). The isolated backward screen shows the cause is the launch config: the current dQ seed with `num_stages=2` costs `37.05 ms` per call, while the same config with `num_stages=1` costs `27.93 ms`. Across twelve QSA layers that is about `0.11 s`, which accounts for almost the whole QSA regression.

GatedDeltaNet is the second measured regression. `chunk_bwd_kernel_dqkwg` is `370.7 ms` against `299.7 ms` (+23.7%), `ChunkGatedDeltaRuleFunction` is `665.9` against `615.3 ms`, and `ChunkGatedDeltaRuleFunctionBackward` is `914.1` against `866.6 ms`. The current tree includes the FLA 0.6 launcher/grid change and still uses `NUM_STAGES=2`. This is a retune candidate rather than a removed optimization.

The rest of the current trace is stable. AITER `gmm_kernel` is `351.1 ms` against `314.8 ms` (+11.5%, +36 ms) and is outside the Triton retune. The grouped-MMQ pair launch is `834.6` against `832.9 ms`, the grouped-MMQ launch is `390.2` against `392.2 ms`, and `aten::mm` is `784.7` against `783.0 ms`. The routed-expert base is flat.

The current light-profile driver is `~/tmp/test_no_unsloth/qwen4_light_profile.py`. Its output is under `~/tmp/test_no_unsloth/qwen4_exp/profiles/`. Its nested self-times are noisy for ordinary, hyper-connection and PLE rows (some child spans overlap or go negative), so the family totals above and the Kineto kernel deltas are authoritative for those rows. `~/tmp/test_no_unsloth/decompose_qwen4_remainder.py`, `~/tmp/test_no_unsloth/walk_qwen4_span_tree.py` and `~/tmp/test_no_unsloth/isolate_qwen4_layer.py` are the probes that established the corrected event-window attribution.

### Memory

The ROCm-visible device capacity is 124.0 GiB.

| Boundary | Allocated | Reserved or free |
| --- | ---: | ---: |
| Packed model loaded | 61.85 GiB | 63.77 GiB reserved, 54.58 GiB free |
| Adapters injected | 63.15 GiB | 64.71 GiB reserved, 53.59 GiB free |
| Complete-update peak | 67.34 GiB | 68.39 GiB reserved |
| After the measured steps | 65.81 GiB | 68.39 GiB reserved, 49.71 GiB free |

The current peak is 5.50 GiB above the loaded model and 4.19 GiB above the adapter-injected state. Process RSS is `5.26 GiB` after the measured steps and `6.58 GiB` at the end of the process. Process swap stays at `0 B`, and `MemAvailable` is `46.04 GiB` after the measured steps.

The PLE-on-disk mode was not rerun in this 10.3 audit. It moves the 26.82 GiB payload into the engram file and takes the accepted layout to 39.15 GiB allocated with a 40.69 GiB peak. The prefetch overlaps the reads with the step. The resident table facts are unchanged: the three GatedDeltaNet replacements change no tensor the step keeps, so allocation is identical to the state before them, and the earlier transition stall (96.6 s and 70.3 s, with 2.2 GB of swap) was a 34.1 GiB pinned staging block left by the loader, not the model or kernels. Bounding the reader's staging removed it, and `device_free` after load rose from 24.7 GiB to 54.58 GiB in the current run.

### Audit gates and what they prove

The audit re-derives every quantity below on the active checkpoint and fails closed on any mismatch. The structural counts and tie counts are from the current run. The pass timings are warm-cache.

| Gate | Acceptance |
| --- | --- |
| load inventory: 1227 state tensors (1224 file tensors + 3 persistent PLE buffers), 448 packed parameters, 64,927,247,360 packed bytes and their type histogram, 737 `GgufLinear`, 12 indexers, 2 embeddings, 48 experts, 48 layers | exact, and derived from the checkpoint header |
| all tensors on `cuda:0`, no missing, unexpected or mismatched keys | exact |
| PLE: one site at layer 1, `[320001536, 160]` IQ4_NL, `requires_grad=False`, payload identity stable across the update | exact |
| PLE on disk (when asked for): 1 table patched, 0 skipped, the parameter holds no payload, the geometry comes from the header, and the payload identity is sampled from the file | exact, and equal to the resident run's `sha256` |
| QSA: 12 layers at indices 3..47, budget 2048, compress ratio 4, `block_topk == max_complete_blocks == 512` | selection is exhaustive at the audited length |
| router: 48 patched, 98,304 rows checked, 0 selections below the kth score, selected weights within `1.5e-5` relative RMSE (`1.47e-5` current) of the model's own `torch.topk` selection, every id difference a tied-expert exchange (79,859 ids across 34,190 rows current. 106,997 across 46,587 accepted) | exact threshold, bounded weight error |
| adapters: 300 ordinary + 48 expert wrappers, 792 BF16 tensors, 699,678,720 parameters, 300 native-MMQ ordinary wrappers, 0 generic ones, 0 packed trainable | exact |
| GatedDeltaNet value-head convention: 8 value reorders dropped at load, 36 layers taking the tiled broadcast, 0 modules with an input permutation | exact |
| GatedDeltaNet layer: `gdn_core.py` (head-major, native-tiled. Replaces FLA's whole chunk rule) + `gdn_fused_prep.py` wiring, `4.95x`-`6.38x` over FLA's tuned table | exact |
| FLA autotune table: 20 entries preloaded, the step used 10 of them across 9 kernels | non-zero coverage |
| frozen packed MMQ: 1 module (`model.layers.1.ple.key_proj`), no other frozen projection left on the generic forward | exact |
| LM head: packed loss installed, head is `Q5_K` (type 13) | exact |
| checkpointing: 48/48 layers, non-reentrant, `use_cache=False`, router logits and auxiliary loss off | exact |
| autocast activation dtype: one forward and backward under the trainer's `torch.autocast` in the trainer's own state (adapters injected, checkpointing on), 3,289 leaf modules, 1,939 forward activations and 966 cotangents, every one BF16 except the router gate | exact, no non-BF16 activation |
| first backward: 396 LoRA-A tensors exactly zero and every LoRA-B family nonzero | exact, no missing or nonfinite gradient |
| first update: 396/396 LoRA-B tensors changed | exact |
| second backward: no missing, nonfinite, or zero gradients | exact |
| packed payload identity (one parameter of every type) and PLE table identity across the update | unchanged |
| loss output: no logits tensor and no router auxiliary loss in the training output | exact |

The Qwen3.5-MoE and DeepSeek V4 audits run load, configuration patches, the adapter injection check, the training-contract check, and the measured updates. This audit adds eight architecture-owned passes. Three read module metadata or payload samples and cost nothing measurable (`ple_table`, `qsa_indexer`, `frozen_mmq_patch`). The five that run forwards are:

| Pass | Current warm-cache seconds | What it does |
| --- | ---: | --- |
| `qsa_indexer_skip` | 1.850 | installs the short circuit, requires the inventory and the exhaustiveness at the audited length, and runs the reference indexer twice to show that the mask it returns equals the causal-plus-padding mask, all-visible and right-padded |
| `qsa_attention_equivalence` | 1.226 | installs the QSA attention, requires the twelve-layer inventory, and compares the patched forward against the kept reference forward on real activations, all-visible and right-padded |
| `fused_norm_equivalence` | 0.477 | installs Liger on the plain norms, FLA on the gated ones and the project kernel on the grouped ones, requires the 48/3/97/36 inventory, and checks all three contracts against autograd on an fp64 transcription of the module's own forward, including the gated norm's activation gradient |
| `hc_norm_equivalence` | 0.417 | installs the fused grouped RMSNorm, requires the 97-connection inventory, and compares its forward and `dX` against the same fp64 truth alongside the patched module against its reference |
| `autocast_dtype` | 10.379 | runs one forward and backward under `torch.autocast` with the adapters injected and checkpointing on, and requires every floating activation and cotangent outside the router gate to be BF16 |

The pass timings are compile-cache-sensitive. The first cold max-steps-1 run measured `qsa_attention_equivalence` at `6.177 s`, `fused_norm_equivalence` at `3.644 s` and `autocast_dtype` at `30.702 s`. The warm validation measured the values in the table. The hyper-connection gate runs after adapter injection, because that is what freezes the norm weight its predicate requires. The profile pass adds the Kineto capture. It is not the only gate that takes seconds.

The `autocast_dtype` pass exists because the trainer's execution mode is not the one the measurements use: `train_qwen4_exp.py` trains with `bf16=True`, so accelerate runs the model under `torch.autocast`, while the audit's own forward and backward run in BF16 without it. Autocast's FP32 list covers the reductions, so an op like `sum` can promote an activation and take the residual stream with it, and a custom op has no autocast policy to put the dtype back: whatever dtype reaches `torch_ggml_ops` is what its kernel validates. That is exactly how the PLE turned every layer after it FP32 and failed the packed projections' BF16 contract, so the gate now watches the trainer's mode rather than a mode nothing runs in.

## Completed optimizations

### Packed GGUF residency and the ordinary projections

The checkpoint remains compressed after loading: 737 `GgufLinear` modules, 448 frozen `GgufQuantizedParameter` parameters, and no logical base matrix materialized anywhere in the step.

`qwen4_exp_lora.py` registers the ordinary attention and shared-expert projections on the exported dense MMQ entry point (`fast_lora.packed_mmq_linear`), which runs the base projection and leaves the fused LoRA-B plus residual `addmm` path unchanged.

That is all 300 ordinary wrappers, in both directions, and the audit gates the count in both directions so a checkpoint that moves one projection to another base shows up as a mismatch instead of a silent slowdown.

The 36 GatedDeltaNet output projections run the native base as well, which took a convention change: `gdn_tiled_value_heads.py` wraps `get_gguf_conversion_mapping` so the load skips the eight value-head reorders the mapping would apply, and expands the kernel's query and key inputs with `repeat` (tiled pairing) instead of the kernel's grouped pairing while a layer forward runs.

The two conventions compute the same function under a relabeling of the value heads, and every other operation on the value axis - the recurrent core, the gated norm, the depthwise conv, `A_log`, `dt_bias` and `in_proj_a`/`in_proj_b` - is per head, so nothing else moved.

The projection then consumes the packed columns in their own order and no input gather happens at all, and `torch-ggml-ops` added the exact `(n=2560, k=6144)` keys for Q3_K and IQ4_XS and `(n=2048, k=4096)` for the Qwen3.6 APEX-I-Mini checkpoint, 18 deployed keys over four HIP controls in both directions, including the IQ4_XS fragment-order forward at the training token count.

Measured on the 10.2 baseline: the warm update went from 10.50 s to 10.21 s with the convention and to 10.14 s with the keys. The current 10.3 re-audit is 9.62 s and does not change that attribution.

`in_proj_qkv` and `in_proj_z` carry only the tiled-to-grouped row reorder, which the loader applies to their packed rows as whole blocks, so their packed weights are in the model's ordinary layout and every type and matrix size they contain is an exact dense deployment key.

`configure_compiled_gguf_dequantize()` remains for `in_proj_a` and `in_proj_b`, two `[48, 2560]` frozen projections per layer that are below the granularity of a deployed key, and for the LM head's non-training evaluation path. `fast_lora.packed_mmq_weight` refuses any module that carries an `input_permutation`, which is now nothing in this model.

`ple.key_proj` is the one frozen packed projection that is neither adapter-wrapped nor part of the LM head, so `qwen4_exp_lora.py` installs the native forward on it through `ModulePatchSpec` and fails closed on the inventory, in the same shape as DeepSeek V4's batched projection. Its input is the n-gram embedding lookup, which is untrainable, so the native path needs the forward only.

### PLE table on disk, and the prefetch that pays for it

The PLE n-gram table is one embedding site at layer 1, 320,001,536 rows of 160 values in IQ4_NL, and it is 26.82 GiB of the checkpoint's 61.85 GiB for a forward that reads sixteen 90-byte rows per token. `ple_disk_residency.py` keeps that payload in the engram GGUF file and gathers only the rows a forward asks for, which `audit_qwen4_exp_training_step.py --ple-on-disk` and `train_qwen4_exp.py` under `QWEN4_PLE_ON_DISK=1` turn on:
- a hook on the GGUF quantizer's state dict replaces the tensor's entry with an empty placeholder, so `from_pretrained` never materializes it, and a second hook on the same class's `param_element_size` reports zero bytes for that parameter. Without the second hook `caching_allocator_warmup` pre-allocates the checkpoint's size and the pool keeps it for the run: measured, the pool sat at 61.99 GiB and the load's peak at 61.85 GiB before the hook, and 36.81 GiB and 36.67 GiB after it.
- the rows are gathered on the host into a pinned buffer and only those rows are uploaded: 90 bytes per row, about 2.2 MiB per forward, 2000x less than the table.
- the gathered payload is dequantized by the same `GgufQuantizedParameter.dequantize` kernel the resident path uses, so the values are identical to it by construction. The audit's file-sourced identity `sha256` equals the resident run's.
- the layer's recomputation under gradient checkpointing gathers nothing, because a payload is cached and matched by the row ids the layer itself computes, so a repeated lookup is free and a wrong prediction costs a read rather than a value.

The reader is the shape llama.cpp uses for its own lazy PLE tensors (`llama-lazy-reader.cpp`): sort the row ids, then let several threads issue one buffered `pread` per row through a shared descriptor with `POSIX_FADV_RANDOM` set. What a step pays is one 4 KiB page read per distinct row, and a 2048-token chunk asks for 32,768 rows, about 25,000 of them distinct and in distinct pages, because a page holds one useful row and only 1.5% of a step's pages repeat the previous step's (14% repeat any of the first 24). A shuffled loop therefore reads ~100 MB of pages per step for 2.2 MiB of payload, and a page cache does not help.

The alternatives were measured and rejected: `O_DIRECT` with 64 threads takes 4.20-4.33 s for those rows, cold and warm, because the file lives on btrfs with `compress=zstd:3` and its extents are `encoded`, so direct I/O cannot bypass the decompression and the per-request path serializes. One `pread` per row on one thread takes 4.2 s. mmap with `MADV_RANDOM` takes 4.3 s and with `MADV_NORMAL` 14.0 s. The buffered sorted multi-threaded reader takes 0.24-0.69 s.

llama.cpp agrees with the measurement: its lazy reader opens its files with `use_direct_io = false`, and its row reader carries an assert that a single-row read meets none of `O_DIRECT`'s alignment rules. Strata's `ple_reader.cpp` does use `O_DIRECT`, but with an 8-way row cache and asynchronous tickets, which is a design for inference, where one token reads a handful of rows and reuses them. Training reads 32,768 rows per step with 1.5% reuse, where a cache could only hold bytes nobody asks for again.

What pays for the reads in a training loop is `prefetch_ple_rows(model, input_ids, attention_mask=None)`. It holds the layer's n-gram arithmetic as numpy arrays (`NgramIdSource`), so the rows a batch will ask for can be resolved from host token ids, which a loop already has before the forward. A device tensor is refused, because copying one back would wait on work that is already queued. `input_ids` may be `[tokens]` or `[batch, tokens]`: each row is resolved with its own EOS prefix and segment history, so one sample's tokens never become another sample's n-gram, and the collator's `attention_mask` rewrites padded positions to the layer's EOS before the arithmetic, exactly as `Qwen4ExpTextModel` rewrites its `ple_input_ids` with the recurrent mask.

The trainer wiring is its data collator, wrapped so the whole physical batch (B1, B4 or B16) starts its read on the host while the previous step's kernels are still on the device. The forward's row vector is `torch.unique(..., sorted=True)` and the prefetch's is `np.unique`, so a reuse compares the same order on every backend. Three steps of a shuffled loop, measured with the light profile (`--disk-ple --row-stride 7 --prefetch`):

| forward | resident table | on disk, no prefetch | on disk, prefetched |
| ---: | ---: | ---: | ---: |
| step 1 | 4.97 s | 5.18 s | 4.67 s |
| step 2 | 3.04 s | 3.24 s | 2.99 s |
| step 3 | 2.69 s | 4.30 s | 2.66 s |
| the three backwards | 6.70 / 6.45 / 6.47 s | 6.72 / 6.48 / 6.48 s | 6.76 / 6.56 / 6.57 s |

The prefetch removes the whole penalty on the forwards and leaves the backward untouched, because the recomputation is served from the cache. The counters agree: 3 prefetches, 89,046 rows, 3 hits and 0 prediction misses, with 0.43 s of reading of which 0.096 s landed on a forward's critical path and the rest overlapped the backward. The step's losses match the resident run's for the two steps the comparison can use (`3.1939`, `3.4499`). The third differs in its third decimal, which is the step after the first optimizer update through AITER's atomic kernels, and the PLE values themselves are row-verified.

### Routed experts: grouped MMQ base with AITER factors

`qwen4_exp_moe_lora.py` owns `QWEN4_EXP_EXPERTS_IMPLEMENTATION` and the `qwen3.8-learned` prior. Everything else is the shared implementation in `fast_moe_lora.py`:
- `prepare_expert_routing` / `finalize_expert_routing` (project Triton route gather and combine) and one full-cover `group_sizes` vector for all 512 experts, so no routed distribution is captured and no host synchronization is added.
- the frozen gate, up and down projections through `_base_grouped_pair` and `_base_grouped_linear`, the exported `grouped_mmq_pair` and `grouped_mmq` entry points. Gate and up share one packed pair deployment. Down has its own. The routed row counts this step issues are exactly the three deployed ones, and `torch-ggml-ops` fails closed on any other count.
- AITER `gmm` for the rank-4 factor families and AITER `ptgmm` for their gradients, through `_AiterGroupedMM`. The factor `lora_A` rows are rebuilt in backward from the routing index instead of retained, no base-weight gradient is produced, and no logical base matrix is materialized.

The AITER entries come from the `qwen3.8-learned` keys in `moe_gmm_configs.py`, keyed by the fitted 512-expert top-10 route law of this checkpoint and measured with the tuner in `tune_coefficient_prior_gmm.py`.

`docs/aiter_gmm_ptgmm_coefficient_prior_tuning.md` owns that protocol and its evidence: all 54 exact keys carry measured entries, 33 of them a confirmed improvement over their seed (median 1.088x, up to 1.560x), 6 reverted because they measured ~2% slower on the independent replay, and 15 kept their seed because no candidate beat it.

The measured cost of the whole routed-expert path, base projections and factors together, is 0.93 s per forward, 1.11 s of its own backward and 0.87 s recomputed in the current light profile. The accepted run measured 0.90/1.10/0.90 s. The grouped-MMQ base itself is flat. The AITER `gmm` kernel is the part that rose about 36 ms.

The previous round's `_GenericGroupedProjection`, which dequantized the whole expert axis to BF16 and ran one dense grouped GEMM per projection, is gone with the generic checkpoint: it existed only because no grouped kernel covered `Q2_0`. The shared forward no longer takes pluggable base callables either, so `_base_grouped_pair` and `_base_grouped_linear` are the single integration point.

### Router selection on the shared streaming kernel

Qwen4-Exp's router is the same selection the other two architectures have: a BF16 gate projection rounded at the module boundary, then a top-k over the expert axis, then normalization over the selected values only.

`fast_moe_ranking.py` already owned that kernel for Qwen3.5-MoE and DeepSeek V4, so this project reused it instead of keeping a Qwen4-specific path, and the module's expert count and top-k size are now kernel parameters rather than 256-expert constants.

Qwen4-Exp is the widest geometry it serves: 2,560 hidden states, 512 experts, top-10, 98,304 rows per step over its 48 layers.

The old path materialized an FP32 softmax over all 512 experts and ranked it with a stable full argsort, which existed only to make the selection deterministic. Determinism is a real requirement, but only of our implementation: a checkpointed layer's replay has to save as many tensors as its forward did, or `torch.utils.checkpoint` rejects it with a tensor-count mismatch.

Reproducing `torch.topk`'s choice among tied experts is not a requirement, and no gate compares expert identities, so the streaming kernel resolves a tie to the lower expert index by construction and the audit compares selected weights with a tolerance plus the requirement that every selected expert scores at or above the kth threshold.

Measured on its own at the real shapes: the selection goes from 0.373 ms to 0.042 ms per call at 2,048 rows, 0.721 to 0.126 ms at 8,192 rows, and 3.77 to 0.509 ms at 32,768 rows, and the full router path (projection, selection, softmax over the ten, gather) from 0.66 to 0.47 ms per call at batch 1, 3.16 to 1.37 ms at batch 4, and 13.05 to 5.42 ms at batch 16, where the FP32 probability tensor and the argsort workspace also stop being materialized.

In the current attribution the MoE block remainder is 32.9/43.3/32.8 ms of forward, backward and recomputation, essentially unchanged from the accepted 32.4/43.0/32.8 ms. The optimization is still worth about 25 ms of the update.

### Packed LM-head loss

`qwen4_exp_liger_loss.py` owns the Qwen4-Exp entry points and constants: hidden size 2560, `Q5_K` head, 256-row chunks. The shared `packed_liger_loss` module owns the calculation, and training never materializes the `[rows, 248320]` logits, the head's logical BF16 matrix, or an FP32 cross-entropy upcast. The backward decodes the frozen head's input Jacobian directly through the split-contraction `Q5_K` records, whose partial buffers `torch-ggml-ops` allocates in Python so a compile graph can plan them. `scoped_packed_causal_lm_loss` keeps evaluation on the head's own forward, so a labels-free call still returns logits.

### QSA attention and the indexer

Both QSA families run project kernels now.

At S=2048 the budget covers the whole chunk, `block_topk == max_complete_blocks`, so every complete block is selected and the selection is exhaustive for every query. `qwen4_exp_attention.py` therefore replaces the whole indexed-attention forward with dense causal grouped-query attention on the project's kernels, and never calls the indexer. The audit proves the premise on real shapes including a padded one: the module's own selection, scattered the way the attention scatters it, is exactly the causal-minus-padding set. The separate indexer short circuit that used to exist is gone, see `plan_qwen4_exp_gdn_forward.md`'s `## What the single-path rewrite removed`.

That took the extra steps from 10.48/18.31 s to 3.47/9.83 s and 4.2 GiB off the peak.

`qwen4_exp_attention.py` then patches the twelve indexed layers onto `qwen4_exp_qsa_attention.py`, replacing the whole module forward rather than only the attention interface, which removes the indexer call and the `[B, 1, S, S]` mask combination with it. The patched forward reproduces the projections, q/k RMSNorm and partial RoPE, takes the per-sample key bound from the model's causal mask, calls `qwen4_exp_qsa_attention_autograd`, applies the sigmoid gate and hands the result to `o_proj`.

The accepted 10.2 wiring took the attention category from 178.7 ms of forward and 1210.0 ms of backward to 69.4 ms and 381.1 ms with 70.9 ms recomputed. `_qsa_dkdv_gluon_kernel` is the Gluon dK/dV owner that made that backward a further 12-15% cheaper than the Triton kernel. The current 10.3 run measures 66.2 ms forward, 511.1 ms backward and 66.1 ms recomputed. The dQ kernel is now 195.6 ms of the backward and its `num_stages=2` seed is the regression. `num_stages=1` measures 27.93 ms per call against 37.05 ms in the isolated screen.

The kernel contracts, the current designs, the rejected alternatives and the tuning evidence live in `plan_qwen4_exp_qsa_forward.md` and `plan_qwen4_exp_qsa_backward.md` (each starts with the current kernel design, then the optimization log).

What this plan owns is the wiring: the twelve-layer inventory with a kept reference forward, the equivalence gate (relative RMSE `1.06e-4` all-visible and `1.05e-4` right-padded against SDPA, cosine `1.0` in both), the guard that sends anything outside the training contract back to the model's own path, and the measured BHSD-only layout contract - handing the kernels the projections' own BSHD layout is bit-identical and consistently 6% slower end to end, so `_validate_inputs` fails closed on it.

### Fused norms and hyper-connections

`qwen4_exp_liger_hc.py` replaces the grouped RMSNorm of the 97 hyper-connection sites with one program per (row, group) pair, a 4096-wide masked tile over the 2560-wide group and two warps: the forward reads bf16, accumulates `sum(x^2)` in fp32 registers, and applies `rsqrt` and `(1 + weight)` in fp32 before storing bf16, so the stream is read once and written once against the reference's five kernels and an fp32 copy. The backward holds the whole group in registers, so the mean its Jacobian needs is a register reduction and `dX` is one pass. Measured at the real shapes the grouped norm went from 3.82 ms to 0.62 ms forward and from 12.16 ms to 1.99 ms forward plus backward at batch 1, and the whole hyper-connection module from 20.4 ms to 9.8 ms, a 52% gain that is 53.6% and 53.9% at batches 4 and 16.

`qwen4_exp_fused_norms.py` owns the grouped kernel, which moved out of the hyper-connection module, and serves the other 87 norms: 48 plain through Liger (`offset=1.0`, `casting_mode="gemma"`, `in_place=False`), 36 gated through FLA's `LayerNormGatedFunction` (`is_rms_norm=True`, with the activation the checkpoint's config declares, which is sigmoid here rather than silu), and the 3 PLE grouped norms through the project kernel. The 97 hyper-connection norms are counted as skipped, because that module's forward owns them, and the inventory gate requires exactly 48/3/97/36. A grouped site keeps the module's own forward and falls back to it for anything outside the kernel's shape, dtype, row count or frozen-weight contract, and the audit requires the predicate to be true on the loaded model, so a silent fall back cannot pass.

The gated norms took the GatedDeltaNet family from 3.30 s to 2.80 s, the Q/K head norms took the attention category from 0.55 s to 0.45 s, the PLE norms took that layer from 51.8/97.7/49.1 ms to 43.0/64.8/39.6 ms of forward, backward and recomputation, and the update from 11.1 s to 10.45 s at the light profile's instrument, which is 10.52 s at the audit's own extra steps. The current 10.3 update is 9.62 s.

Peak allocation went from 67.8 GiB to 67.5 GiB. The current re-audit peaks at 67.34 GiB.

The accuracy gate is fp64, and the truth comes from autograd on a transcription of the module's own expression rather than from a second transcription of the kernel's algebra. Both the kernel and the module sit on the bf16 store floor there: at weight scales 0, 0.1, 1.0 and 3.0 the kernel's `dX` is 1.66e-3 from fp64, the module's own `dX` is the same, and the two agree with each other to 1.5-1.8e-5.

On the loaded checkpoint the audit compares the patched module against its kept reference at a loose RMSE (3e-2) with a tight cosine, while the kernel itself is gated at 5e-3 against fp64.

That truth change is a finding worth keeping: the earlier gate repeated the kernel's backward algebra, and the grouped backward did leave the scale vector out of the mean, so `dX` was 2.6% off at weight scale 3.0 while every transcription-based check agreed with it, and the module-level comparison improved from 3.3e-3 to 8.7e-5 of relative RMSE once the term moved inside the mean.

### GatedDeltaNet: projections, value-head order, and kernels

The family's three projections are done: `in_proj_qkv` and `in_proj_z` carry only the row reorder, `out_proj` runs the native base under the tiled value-head convention, and all of it is the ordinary-MMQ work described above.

The FLA autotune table is no longer installed on this path, because `gdn_core.py` replaces FLA's whole chunk rule and there is no `Autotuner` call left to key. It stays in `fla_tuning.py` as the comparison baseline: `bench_gdn_layer.py` installs the Qwen4-Exp geometry's table before it times its `fla_layer` arm, so the ratio this plan reports is against tuned FLA rather than against FLA's default choice.

The kernels this project owns replace three FLA kernels at their call sites:
- `gdn_bwd_dhu.py` fixes FLA's state-gradient walk, whose decayed query operand was promoted to FP32 so its dot ran as VALU FMA rather than WMMA. The fix is one cast of the decayed operand back to BF16, with `BT 64`, `BK 64`, `BV 32`, 8 warps and 2 stages: -6.02 ms per layer per step.
- `gdn_bwd_dqkwg.py` drove FLA's `chunk_bwd_kernel_dqkwg` with `BK=128, BV=32` from a launcher of our own, which removed the fourfold redundancy of the collapsed 32-wide tiles: -2.53 ms per layer per step, and 22% of that kernel against 8% for the module-wide patch. Removed with fla 0.6.1: FLA replaced that kernel with `chunk_gated_delta_rule_bwd_wy_dqkg`, whose inputs `(A, beta, v_new)` are a different decomposition.
- `gdn_wu_recompute.py` replaces `recompute_w_u_fwd_kernel` with its own kernel at 0.551x of the reference cost: -2.94 ms per layer per step over its two calls, since the recomputation runs twice a step and this serves both.

Both surviving launchers are installed next to the tuning table in both trainers and both audits, retargeted to `fla.ops.gated_delta_rule.chunk_bwd`. They are drop-ins with a kernel-level reference test each (`test_gdn_bwd_dhu.py`, `test_gdn_wu_recompute.py`), so they need no inventory gate of their own, and the audit records the installed geometries.

Measured at the model level: the update went from 10.14 s to 9.31 s, -0.83 s or 8.2%, with the allocation unchanged at 65.97/68.99 GiB. The current 10.3 re-audit keeps the same kernels installed but measures 9.62 s. `chunk_bwd_kernel_dqkwg` is 370.7 ms against 299.7 ms accepted, so the FLA 0.6/Triton launch config needs revalidation. The per-kernel measurements, the roofline, the rejected alternatives and what remains are in `plan_qwen4_exp_gdn_forward.md` and `plan_qwen4_exp_gdn_backward.md`.

One more change is written, tested and deliberately disconnected: `gdn_fused_prep.py` fuses the whole preparation of the chunked core (the depthwise convolution, its SiLU, the split and reshape, the tiled head broadcast, FLA's L2 normalization and the gating) into one forward kernel and four backward ones.

Its kernels are worth 0.35 s of the update - the first warm update measured 8.96 s against 9.31 s - but it allocates 6.3 GiB more, and that run's next update crawled to 13.41 s where the run without it repeated 9.31 s. It remains disconnected in the current tree.

The 6.3 GiB is the op's saved state: `_GdnPrepFunction` keeps `mixed` and its five outputs for its backward, about 120 MB per layer, and gradient checkpointing means that state is produced during the recomputation and held until the backward consumes it, so all 48 layers' worth is live at the peak. The eager chain it replaces saves nothing comparable because its intermediates are recomputed rather than kept.

The fix is to let the backward recompute what it can from the four shifted loads and keep only what it cannot, which is the difference between 120 MB and a few megabytes per layer. `plan_qwen4_exp_gdn_forward.md` carries the two runs and the evidence.

### FLA autotune table

The kernel workers ship a table for this geometry, `fla_tuning.configure_qwen4_exp_fla()`, preloading 20 exact Triton cache keys across 11 FLA kernels. It is no longer installed on the training path, because `gdn_core.py` replaces FLA's whole chunk rule, but it is what the FLA arm of the comparison runs on. `docs/fla_autotune_table_tuning.md` is the protocol and the measurements.

Winners are log-space medians of the per-batch medians and only displace the config Triton had selected when they win by more than 2%, following `~/evotensile/docs/noisy_measurements.md`.

Measured gains over the configs Triton had chosen: `recompute_w_u_fwd_kernel` 1.677x, `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` 1.578x (the incumbent used `num_stages: 2`, the winner `1`), `chunk_gated_delta_rule_fwd_kkt_solve_kernel` 1.429x, `chunk_fwd_kernel_o` 1.211x (the incumbent pooled at `BK: 64, BV: 64` while `BK: 128, BV: 128, num_warps: 8` wins at every batch), and `chunk_local_cumsum_scalar_kernel` 1.222x at batch 1.

The remaining keys kept the incumbent because nothing beat it by 2%.

That is roughly 14 ms per linear-attention layer at batch 1, about 0.5 s of the update, and proportionally more at batches 4 and 16.

Both architectures share one mechanism: a table of `(kernel name, exact Triton cache key, config)` entries injected from `Autotuner.run`.

That replaced Qwen3.5's module-and-attribute addressing, which cannot reach these kernels because the hub `kernels` package loads its own copies of them lazily inside a loader closure, so no importable module exposes the `Autotuner` objects and they exist only after the layer is loaded.

`configure_qwen4_exp_fla()` is called by `train_qwen4_exp.py` next to the dequantizer configuration and by the audit in its static configuration block, and `require_complete_qwen4_exp_fla()` fails the audit when the step applied none of the entries.

A single run uses the keys of its own batch, so partial coverage is expected: with the three replacements installed, the accepted run applied 10 of the 20 entries across 9 kernels, and the table's `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64` and `chunk_bwd_kernel_dqkwg` entries are now inert because those kernels are ours. They stay as the A/B baseline the replacements were measured against.

Nothing else in the step autotunes. Liger carries `@triton.autotune` only in `ops/dyt.py`, `ops/fused_moe_kernels.py`, `ops/grpo_loss.py`, `ops/mlp.py` and `ops/experimental/mm_int8int2.py`, none of which runs here, so its chunked cross-entropy and RMSNorm use fixed launch parameters.

AITER's gmm and ptgmm and the MMQ bundle are HIP with the tables above, and `bitsandbytes` AdamW, SDPA and the CK flash path are not Triton.

The compiled GGUF dequantizer is Inductor's `max-autotune-no-cudagraphs`, which enables GEMM template autotuning while `max_autotune_pointwise` stays False and the dequantize graph is elementwise, so what it costs is compilation: about 14 specializations in the first forward, and artifacts in `/tmp/torchinductor_wd` that are lost on reboot.

### llama.cpp inference with the trained adapter

Every tensor this plan adapts has both an inference-side LoRA site in `~/llama.cpp` and an export path in `convert_lora_to_gguf.py`, so a trained adapter applies to the GGUF checkpoints as well as to this project's trainer.

| LoRA family (HF) | GGUF tensor | llama.cpp apply site | Adapter export |
| --- | --- | --- | --- |
| `linear_attn.in_proj_qkv` | `blk.N.attn_qkv.weight` | `build_lora_mm` in the GatedDeltaNet block | 1 pair |
| `linear_attn.in_proj_z` | `blk.N.attn_gate.weight` | `build_lora_mm` in the GatedDeltaNet block | 1 pair |
| `linear_attn.out_proj` | `blk.N.ssm_out.weight` | `build_lora_mm` at the mixer output | 1 pair |
| `self_attn.q_proj` | `blk.N.attn_q.weight` | `build_lora_mm` in `build_layer_attn` (holds q and the interleaved gate) | 1 pair |
| `self_attn.k_proj` | `blk.N.attn_k.weight` | `build_lora_mm` in `build_layer_attn` | 1 pair |
| `self_attn.v_proj` | `blk.N.attn_v.weight` | `build_lora_mm` in `build_layer_attn` | 1 pair |
| `self_attn.o_proj` | `blk.N.attn_output.weight` | `build_lora_mm` in `build_layer_attn` | 1 pair |
| `mlp.shared_expert.gate_proj` | `blk.N.ffn_gate_shexp.weight` | `build_ffn` gate branch | 1 pair |
| `mlp.shared_expert.up_proj` | `blk.N.ffn_up_shexp.weight` | `build_ffn` up branch | 1 pair |
| `mlp.shared_expert.down_proj` | `blk.N.ffn_down_shexp.weight` | `build_ffn` down branch | 1 pair |
| `mlp.experts` gate + up | `blk.N.ffn_gate_exps.weight` and `blk.N.ffn_up_exps.weight` | `build_lora_mm_id` in `build_moe_ffn`, one call per target | 1 trained pair, split into 2 |
| `mlp.experts` down | `blk.N.ffn_down_exps.weight` | `build_lora_mm_id` in `build_moe_ffn` | 1 pair |

`build_lora_mm` and `build_lora_mm_id` are the only places llama.cpp applies an adapter, so a family is inference-capable exactly when its build site uses one of them. Both take 3-D per-expert factors for the expert tensors, so the routed families keep their per-expert planes through export.

The MoE export needed a converter branch that did not exist: `convert_lora_to_gguf.py` already handled the same fused gate/up PEFT convention for Qwen3.5 and DeepSeek-V4, but not for `QWEN4EXP`, and the fallback path misrouted the fused pair to `ffn_down_exps` and rejected the `lora_A_down` names. This project added the `QWEN4EXP` arch to that mapping plus `_split_qwen4_exp_gate_up`, which follows the DeepSeek-V4 treatment because this checkpoint stores gate and up per expert instead of a fused `ffn_gate_up_exps`: the two targets share the A factor, so only B splits on its output dimension, gate rows first.

The assumption matches every local GGUF of this model (APEX-I-Nano, IQ4_NL, Q8_0, GSQ-RCO-Q2_0 all carry `ffn_gate_exps` + `ffn_up_exps`) and the base conversion, which splits `mlp.experts.gate_up_proj` the same way.

The export was verified against a local checkpoint by converting a synthetic rank-4 adapter with this plan's names and shapes, once per family and once over all 348 wrappers, and running `llama-perplexity` with it loaded: every converted pair satisfies the load-time rule in `llama_adapter_lora_init` (`base.ne[0] == a.ne[0]`, `base.ne[1] == b.ne[1]`, `a.ne[1] == b.ne[0]`, plus the expert axis for 3-D factors), and every family reaches the graph, which shows as a perplexity far from the no-adapter baseline.

The factors are random, so the absolute numbers carry no information. The probe driver is `~/tmp/test_no_unsloth/lora_probe.py` with `lora_probe_ppl.sh`, and it re-runs against whichever checkpoint is active.

Two caveats are part of the record: the verification runs use `-fa off` because of an unrelated, pre-existing assert in the sparse-QSA HIP path (commit `656cc6a41`), and the export assumes the base GGUF has separate gate/up expert tensors, so a base with the fused `ffn_gate_up_exps` would need the single fused pair instead, which the generic `is_gate_up` rename already produces.

### Supporting changes

- `qwen4_exp_lora.py`: the frozen packed-projection patch (`configure_qwen4_exp_frozen_mmq`, `require_complete_qwen4_exp_frozen_mmq`) and the native-MMQ inventory constant. `register_qwen4_exp_adapters` no longer takes a blanket generic flag.
- `fast_lora.py`: the base projection is one shared boundary, `packed_mmq_linear`, called by the LoRA wrapper and by the frozen patch, so the kernel call, the bias and the BF16 rule have one definition. `packed_mmq_weight` gained the `input_permutation` capability check, and `register_fast_lora` lost the `generic_packed` parameter it needed only while no MMQ kernels existed.
- `qwen4_exp_moe_lora.py`: rewritten on the shared grouped-MMQ base. The generic dequantize-then-GEMM backend, its two `Function` methods and the module-level projection helpers are gone.
- `fast_moe_lora.py`: `gguf_aiter_lora_forward` lost the pluggable `base_pair`/`base_linear` parameters, which existed only for that removed backend, and the module docstring now names Qwen4-Exp next to Qwen3.5-MoE and DeepSeek V4.
- `training_audit.py`: `validate_loss_output` and `complete_training_update` no longer take `expect_logits`, because the packed loss removed the only caller that materialized logits, and `memory_snapshot` now reports the machine's unified pool (`MemFree`, `MemAvailable`, `Cached`, `Shmem`, swap) next to the allocator's own numbers.
- `training_profiler.py`: `profile_warmed_training_update` gained `capture_memory`, because this checkpoint traces without the per-allocation memory events.
- `qwen4_exp_profiler.py`: categorizes a wrapper by its capability, so the profiler's categories follow what a module actually runs.
- `~/transformers/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py` and its `modular_qwen4_exp.py` source: the PLE gate's reduction carries its dtype (`sum(..., dtype=key_normed.dtype)`). Autocast runs `sum` in FP32, so the gate was computed in FP32 and promoted the PLE's output, and with it the residual stream of every layer after the PLE site, to FP32 on the trainer's `bf16=True` path. The change is bit-identical without autocast, so the measurements are unaffected, and it follows the model's own convention: the router does the same dance with `softmax(..., dtype=torch.float)` and then `.to(router_logits.dtype)`.
- `~/transformers/src/transformers/integrations/gguf/reader.py`: `_GgufFileReader` keeps its pinned staging below `PINNED_STAGING_LIMIT_BYTES` (1 GiB) and stages larger reads in a pageable buffer.

## Remaining work

Ordered by the current measured cost:
- Routed experts, 2.91 s of the update: the largest single block. The grouped-MMQ base is flat. The AITER factor path rose about 36 ms, and the pair forward for `Q2_0` still launches twice because no fused HIP body exists. The 0.87 s of recomputation is the same forward again. Measure any change at the complete-update boundary and keep the live footprint of a few tens of MiB.
- QSA dQ and GatedDeltaNet `dqkwg` launch retune: these are the two measured Triton 3.9 regressions. QSA dQ is `195.6 ms` in the trace and its `num_stages=2` seed costs `37.05 ms` per call against `27.93 ms` for `num_stages=1`, about `0.11 s` over twelve layers. `chunk_bwd_kernel_dqkwg` is `370.7 ms` against `299.7 ms` accepted. The current launcher still uses `NUM_STAGES=2` and the FLA 0.6 grid. Re-screen both at the complete-update boundary before changing any algorithm.
- GatedDeltaNet fused preparation, 0.35 s of step time for 6.3 GiB: reconnect it only with the backward recomputing instead of saving, then re-measure both the update and the allocation. The isolated kernel numbers are not in doubt. What fails is the memory trade.
- Residual-stream arithmetic, 0.26 s (88.2 ms of forward and 174.4 ms of backward) for the two injection pairs per layer: `hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)` and `hyper_input + injection.flatten(-2)` at every hyper-connection boundary. One fused kernel could take it to roughly 0.13 s by writing the new stream once instead of three passes and producing all three gradients in one backward pass. Measured in isolation at the real shape and dtype: 0.91 ms of forward and 2.59 ms of forward plus backward per pair against 87 ms and 248 ms for the step's 96 pairs.
- Hyper-connection elementwise chain, part of the family's 1.33 s: the two BF16 projections are 26.8 GFLOP per application and 2.6 TFLOP over a step, and a fused down/SiLU/up/sigmoid/mean/injection kernel could keep the 320-wide intermediate on chip and drop the ~0.3 s of elementwise traffic, but the GEMMs remain the floor of this family.
- Under 0.25 s each and not worth a round of their own: the PLE layer, the packed LM head, the MoE block remainder and the shared expert. The QSA wiring itself, the QSA indexer, the LM head's logits path, the attention and shared-expert projections, the GatedDeltaNet projections and the FLA autotune table are closed. QSA dQ is the launch-retune exception above.
- Memory: the resident step is `65.81 GiB` allocated with a `67.34 GiB` peak. The PLE-on-disk mode takes the accepted layout to `39.15 GiB` allocated and a `40.69 GiB` peak, but was not rerun on 10.3. What is left resident is the checkpoint itself, `35.10 GiB`, of which 31.6 GiB is the routed experts: a step reads all 512 experts in full, so they cannot go to the file the way the PLE table can, and a page cache holding them is the same RAM again. Adapters, gradients and the 8-bit optimizer state are 2.9 GiB together and already minimal, and the allocator knobs are excluded by the contract.
- PLE disk residency: the mode is off by default and the prefetch that pays for its reads is wired only in the trainer's collator, which now covers the whole physical batch at B1, B4 and B16. The shared B16 row count and the end-to-end step were not remeasured. A loop that accumulates several batches at once would want the prefetch ring widened (it holds four payloads), and a loop that can look further ahead than one batch would want the reads started earlier.
- Physical B4 and B16 full updates: the next milestone. The kernels, the AITER tables and the attention padding path already cover both, and the audit currently accepts batch 1 only.
- Do not reopen a standalone kernel without complete-boundary evidence, and do not accept isolated throughput that regresses complete-update time, memory, correctness, layout ownership or model semantics. The QSA dQ and `dqkwg` retunes are the only current exceptions because they are measured launch regressions, not new algorithms.

## Known limits

- Sequence length 2048 and physical batches 1, 4 and 16 are the whole supported range. Anything else - a different length, a different batch, a cache, a `generate()` call, a mask layout the collator does not produce - runs the model's own forward or is rejected, and the patches say so in their guards.
- The patches belong to the training wiring, not to the model, so any driver that measures this step has to apply `configure_qwen4_exp_qsa_attention`, `configure_fused_preparation`, `configure_qwen4_exp_fused_norms`, `configure_qwen4_exp_hc_norm` and `configure_fast_moe_ranking`, plus the dequantizer, value-head and GatedDeltaNet installs. The light profile did not at first and reported the indexer at 7.0 s while the audit's own steps had already dropped by 13 s.
- The QSA attention patch needs contiguous q, k and v, so it copies the three transposed views, 30 MB per layer. The partial-RoPE concat in the model's own path materializes query and key as fresh contiguous tensors anyway, so only `value_states` is really copied, and that copy is 0.026 ms per layer. It reads the key bound from the model's causal mask, whose last row it requires to be an ordinary causal row over the whole sequence, which is what the collator's `valid_tokens` mask produces.
- The `qwen3.8-learned` AITER entries exist for the three physical batches' routed row counts and the shapes listed in `docs/aiter_gmm_ptgmm_coefficient_prior_tuning.md`. Other routed row counts fail closed, and so does any dense projection whose type or matrix size leaves the deployment tables.
- `in_proj_a` and `in_proj_b` stay on the compiled dequantizer on purpose: two `[48, 2560]` packed weights per layer are below the granularity of a deployed key. Neither is adapter-wrapped, so this costs the step no trainable path.
- 1.18 GiB of hyper-connection weights are BF16 rather than quantized, so they are read at BF16 width in both directions. That is a bandwidth cost this recipe chose and keeps.
- Nothing in the norm family is unserved: 97 grouped norms belong to the hyper-connection forward, three to the project grouped kernel, 48 plain to Liger and 36 gated to FLA. Of the 100 grouped norms, the 97 hyper-connection ones keep that module's forward because it needs the normalized stream twice.
- Text only. The vision tower is a separate `mmproj` file and is not loaded.
- The machine's unified memory is the binding constraint for headroom, not for correctness: the GPU has 1 GiB of dedicated VRAM and the rest of its memory is the system RAM itself, so the resident model and everything else share one pool. With the reader's pinned staging bounded, the current resident update leaves 46.04 GiB of `MemAvailable` and touches no swap. The accepted PLE-on-disk layout leaves above 72.94 GiB, but that mode was not rerun on 10.3.
- The GatedDeltaNet fused preparation is implemented, tested and not wired, for the memory reason above.
- The PLE table on disk costs what the SSD charges for random 4 KiB pages. A shuffled training loop reads about 100 MB of pages per step for 2.2 MiB of payload, 0.2-1.6 s of forward time when the reads are not prefetched, and a page cache does not help because only 1.5% of a step's pages repeat the previous step's. `prefetch_ple_rows()` takes that off the critical path, and it needs the batch's token ids on the host, which is why the wiring is the data collator. One call covers the whole physical batch. A loop that cannot offer host ids should leave the mode off. The audit reuses one batch, so its own numbers for the mode are warm ones.

## Measurement protocol

- `gguf_mmap_policy="pread"` with the reader's bounded pinned staging is part of the measurement environment, not a tuning knob. No allocator configuration is set.
- Acceptance is the audit's gate set above on a real batch, not a single loss value.
- The warm update is the reference. The canonical `--max-steps 1` profile provides one warm-up and one traced update. A separate warm validation run is archived under `qwen4_exp/audit/validation/` and its two updates agreed to 0.3 ms. The first update is compile-cache-sensitive rather than a fixed 1.8 s: it measured 10.14-10.34 s here and is not used as a speed result. The 1.5 GiB of 8-bit optimizer state is still created on that first step.
- Use `~/tmp/test_no_unsloth/qwen4_light_profile.py` for the family attribution and the audit's Kineto trace for kernel deltas. The driver applies the same configuration calls as the audit and must be kept in step with them: a driver missing the GatedDeltaNet installs measures the FLA path, and one missing the attention wiring reports masked SDPA, 178.7 ms of forward and 1210.0 ms of backward, instead of the wired QSA path. Its output is `~/tmp/test_no_unsloth/qwen4_exp/profiles/qwen4_light_profile.json`.
- Attribution uses the same shared mechanism as the other two audits, `training_profiler.profile_warmed_training_update`, whose module ranges carry the same category vocabulary. The light-profile self time is a module's inclusive span minus its categorized children's spans, taken from the measured event windows rather than the order the hooks fired. The current light-profile step 3 measured 2.73 s forward and 6.72 s backward. Its nested ordinary/hyper/PLE self-times are noisy, so use the Kineto kernel trace for those deltas.
- The audit's measured forward and backward run in BF16 without autocast, so its `autocast_dtype` gate is what covers the trainer's `bf16=True` mode: it runs the same update under `torch.autocast` with the adapters injected and checkpointing on and requires one activation dtype. Keep that gate in step with the trainer, because a promotion it does not see is a promotion that fails a kernel's own validation at run time.
- Layout probes: `~/tmp/test_no_unsloth/profile_qsa_attention_wiring.py` breaks one wired attention layer's forward into its RMSNorms, RoPE, copies, kernels and gate, and `~/tmp/test_no_unsloth/bench_qsa_layouts.py` times the QSA kernels under BHSD and BSHD and requires them to agree elementwise. The second is what keeps the BHSD-only contract a measurement rather than a preference.
- Component benchmarks use the real packed payloads and the real routed row counts. `~/tmp/test_no_unsloth/qwen4_gmm_bench.py` is the driver for the decode and `gmm` numbers, and `~/tmp/test_no_unsloth/qwen4_quant_mix.py` prints the per-role quantization mix of a checkpoint.
- PLE disk residency is measured three ways. `~/tmp/test_no_unsloth/ple_row_probe.py` and `ple_gather_probe.py` time the read paths (one `pread` per row, sorted multi-threaded `pread`, mmap with and without advice, `O_DIRECT` at two block sizes) at the real row count and require every path to return identical bytes. `ple_pattern_probe.py` computes the real n-gram ids of dataset rows and reports distinct rows, distinct pages and cross-step reuse. `~/tmp/test_no_unsloth/qwen4_light_profile.py --disk-ple [--prefetch] [--row-stride N]` measures the step itself, where `--row-stride` is what makes it a shuffled loop rather than one repeated batch, and the counters in its report say whether the reads were prefetched or paid for on a forward's critical path.
- Reports and profiles live under `~/tmp/test_no_unsloth/qwen4_exp/{audit,profiles,bench,logs}/`. The preserved accepted run is under `audit/accepted/`. Throwaway scripts and probes remain in `~/tmp/test_no_unsloth/`, not in the repository.

## Code ownership

- Training: `train_qwen4_exp.py`.
- Audit: `audit_qwen4_exp_training_step.py`, `qwen4_exp_profiler.py`, `training_profiler.py`, `training_audit.py`.
- Adapters: `qwen4_exp_lora.py` (target pattern, registration, frozen packed-projection patch), `qwen4_exp_moe_lora.py` (expert backend registration and the route prior), `fast_lora.py` and `fast_moe_lora.py` (shared ordinary and expert backends).
- QSA: `qwen4_exp_attention.py` (attention wiring), `qwen4_exp_qsa_attention.py` (validation, reference, test path), `qwen4_exp_qsa_gluon.py` (Gluon forward, dK/dV+dS and dQ-from-dS owners), `qwen4_exp_qsa_prep.py` (fused preparation and gate+Delta kernels). The kernel plans are `plan_qwen4_exp_qsa_forward.md` and `plan_qwen4_exp_qsa_backward.md`.
- GatedDeltaNet: `gdn_core.py` (the head-major core and gated norm, which replaces `gdn_bwd_dhu.py` and `gdn_wu_recompute.py`), `gdn_fused_prep.py` (preparation and layer wiring), `gdn_tiled_value_heads.py` (loader and broadcast patches, plus the gate that requires them), `gdn_value_axis.py` (the two value-head permutations), `gdn_stock_checkpoints.py` (the stock-layout checkpoint boundary, with `convert_checkpoint_to_stock_layout.py` for older checkpoints) and `fla_tuning.py` (the FLA baseline tables). The kernel plans are `plan_qwen4_exp_gdn_forward.md` and `plan_qwen4_exp_gdn_backward.md`: the current kernel design first, then the optimization log and the remaining headroom.
- Hyper-connections: `qwen4_exp_liger_hc.py` (the module patch and its fused forward).
- Norms: `qwen4_exp_fused_norms.py` (the grouped kernel, Liger for the plain norms, and the inventory gate. The GDN layers' gated norm is `gdn_core.rms_norm_gated_head_major`, which the layer patch installs).
- PLE table: `ple_disk_residency.py` (the two GGUF quantizer hooks, the row reader, the n-gram id arithmetic and the prefetch), with `test_ple_disk_residency.py` covering the identity of the gathered bytes against the file, the patched forward against a resident payload, the id arithmetic against the real layer for one row and for a padded batch, the prefetch's cache and its whole-batch coverage, and its failure modes.
- LM head: `qwen4_exp_liger_loss.py` (Qwen4 constants and the forward patch), `packed_liger_loss.py` (shared calculation).
- Routing: `fast_moe_ranking.py` (the streaming selection for all three architectures), `fast_moe_routing.py`.
- Tests: `test_gdn_core.py`, `test_gdn_fused_prep.py`, `test_gdn_tiled_value_heads.py` and `test_gdn_stock_checkpoints.py` for the GatedDeltaNet work, `test_qwen4_exp_lora.py` for the frozen patch and the capability gate, `test_qwen4_exp_qsa_attention.py` for the attention kernels, `test_qwen4_exp_liger_hc.py` and `test_qwen4_exp_fused_norms.py` for the norm family, plus the shared `test_fast_lora.py`, `test_fast_moe_lora.py`, `test_fast_moe_ranking.py` (which carries the Qwen4-Exp router cases) and `test_module_patching.py`. `test_fast_lora.py` pins the native base for every recurrent projection, including `out_proj`, on real payloads.
- Inference export: `~/llama.cpp/convert_lora_to_gguf.py` (QWEN4EXP MoE split), with the probe driver `~/tmp/test_no_unsloth/lora_probe.py` and `lora_probe_ppl.sh`.
- GEMM configuration: `moe_gmm_configs.py`, `expert_distribution_prior.py`.
- Quantization support: `~/transformers/src/transformers/integrations/gguf/dequant.py` (`Q2_0`), with its test in `~/transformers/tests/quantization/ggml/test_gguf_integration.py` and its checkpoint-level verification in `~/tmp/test_no_unsloth/qwen4_q2_0_verify.py`.
- Kernels: `~/torch-ggml-ops` owns the deployment tables, the launch paths and the public entry points. `docs/kernel_bundle.md` there documents them.
- Checkpoint bindings live in `~/transformers/`. This project does not patch installed PEFT or Transformers classes.
