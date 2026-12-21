# Qwen4-35B-A3B LoRA training plan for gfx1151

## Result

One complete rank-4 LoRA update on `Qwen4ExpForCausalLM` from the split GGUF checkpoint `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` plus `Qwen4-35B-A3B-engram-Q8_0.gguf_file` is the unit this plan validates: batch 1, sequence length 2048, the complete model on `cuda:0`, per-decoder-layer non-reentrant gradient checkpointing, and the PLE table on disk.

This is a third checkpoint of the `qwen4exp` architecture, not a resumption of Qwen3.8-Flash-Next. It is 5.8x smaller in resident bytes (10.597 GiB against 61.85 GiB with the PLE on disk) and 2.3x cheaper in expert FLOPs per token, so it is the checkpoint that can be trained inside the 16 GiB goal this repository already demonstrated for Qwen3.6-35B-A3B. `train_qwen4_exp.py` and its audit stay dedicated to Qwen3.8-Flash-Next. `train_qwen4_35b.py` is a second entry point over the same wiring.

The checkpoint loads and takes a complete training step. `qwen4_exp_profiles.QWEN4_35B` carries this checkpoint's inventories and decisions. `audit_qwen4_35b_training_step.py` passes every gate and its first warm-cache pass is the accepted baseline (`audit/accepted/qwen4_35b_final_report.json`). `train_qwen4_35b.py` completes a three-step smoke run (loss 3.82 -> 3.33 -> 2.86). One complete update costs 3.33 s warm at B1/S2048: 1.09 s forward, 2.19 s backward, 15 ms gradient clipping and 30 ms optimizer.

The complete-update peak is 13.39 GiB allocated and 13.64 GiB reserved on the 124 GiB unified pool, and the resident set after load is 10.55 GiB, so the 16 GiB goal holds with about 2.6 GiB of headroom. The fused hyper-connection and residual-injection kernels (`### Fused hyper-connection forward and residual injection`) took 0.45 s out of the 3.78 s update (12.0 %). The pre-fusion accepted artifacts are kept as `audit/accepted/qwen4_35b_pre_hc_fusion_*`.

The routed experts run as prepacked MMB kernels, which beat canonical MMQ by `1.38-1.87x` and predecoded BF16 AITER GMM by `1.55-3.86x` at these shapes. All six `(operation, quant_type)` combinations this checkpoint needs - gate/up pair `IQ2_XXS` / `IQ2_XS` / `IQ2_S` at `2 x (R,512,2048)` and down `IQ2_S` / `IQ2_XS` / `IQ3_XXS` at `(R,2048,512)` - are deployed at `R = 16384 / 65536 / 262144` in both directions, 36 exact keys. IQ2_XS and IQ3_XXS have no MMQ decode at all, so MMB is the only path that runs the 32 layers those types cover. The banks are converted to the prepacked layout once, after the load, by `mmb_prepack.configure_mmb_prepack`. One bank at a time, replaced in place, so resident memory does not grow. Dense ordinary projections, the k=2048 LM head and the quantized hyper-connection projections run as MMQ.

The value axis is settled and gated. The fused sources this file uses (`attn_qkv_gate`, `ssm_beta_alpha`) carry their value-head reorder inside a `Split.post_ops`, which the tiled-value-head loader patch now strips along with the top-level reorders, behind a per-entry count gate (8 top-level, 4 nested). The audit's `gdn_payload_audit` phase reads the checkpoint's own bytes and requires the loaded `in_proj_qkv`/`in_proj_z`/`in_proj_a`/`in_proj_b`/`out_proj` payloads to equal the file slices byte for byte, with `out_proj.input_permutation = None` and all 30 GatedDeltaNet layers taking the tiled broadcast. `### Fused source tensors and the tiled value axis` records the shape of the fix.

## Audit and profile

The acceptance instrument is a new `audit_qwen4_35b_training_step.py`, a mirror of `audit_qwen4_exp_training_step.py`: same report schema, same phase names, same timeline summarisation, and the same arguments apart from the checkpoint defaults listed below, so the two reports are diffable and `training_audit.py`, `training_profiler.py`, `qwen4_exp_profiler.py` and `qwen4_light_profile.py` serve both without a change of shape. A mirror is the right unit here because an audit is the number the project accepts, and a shared audit whose expectations arrive through a flag is one silent drift away from accepting the wrong checkpoint.

```bash
python audit_qwen4_35b_training_step.py \
  --batch-size 1 --sequence-length 2048 --max-steps 1 --rank 4 --alpha 4 \
  --report-output ~/tmp/test_no_unsloth/qwen4_35b/audit/qwen4_35b_training_report.json \
  --profile-output ~/tmp/test_no_unsloth/qwen4_35b/audit/qwen4_35b_training_step_profile.json
```

Differences from the Qwen3.8 audit's CLI, all of them deliberate: `--gguf-file` and `--gguf-engram` default to this checkpoint's two files. `--ple-on-disk` defaults to on with `--ple-resident` as the override, because the resident table is 20.27 GiB and cannot be part of any accepted run. `--batch-size` stays restricted to 1 until the B4/B16 milestone, at which point it widens to `(1, 4, 16)`.

Artifacts, following the existing convention:
- report: `~/tmp/test_no_unsloth/qwen4_35b/audit/qwen4_35b_training_report.json`.
- profile and Kineto trace: `qwen4_35b_training_step_profile.json` and `.trace.json` beside it.
- accepted report/profile/trace: `~/tmp/test_no_unsloth/qwen4_35b/audit/accepted/qwen4_35b_final_report.json` and `qwen4_35b_final_profile.json` / `.trace.json`, copied from the first passing warm-cache run with the fused hyper-connections. The previous accepted set is kept beside it as `qwen4_35b_pre_hc_fusion_{report,profile,profile.trace}.json` for the A/B baseline.
- warm validation, light profiles, launch screens: `~/tmp/test_no_unsloth/qwen4_35b/{audit/validation,profiles,bench}/`.

### Measured: full-model B1 update

The canonical command runs `--max-steps 1`: the first update, then the Kineto warm-up and traced update inside `profile_warmed_training_update`. The warm untraced numbers come from `--max-steps 3` (two `complete_training_update` steps after the measured pair), saved as `audit/validation/qwen4_35b_training_report_warm_validation.json`.

| Update | Forward | Backward | Gradient clip | Optimizer | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm untraced (validation, step 1) | 1.098 s | 2.203 s | 14.8 ms | 29.7 ms | 3.346 s |
| Warm untraced (validation, step 2) | 1.109 s | 2.203 s | 14.8 ms | 29.9 ms | 3.357 s |
| Kineto warm-up (profile) | 1.092 s | 2.188 s | 14.9 ms | 29.8 ms | 3.325 s |
| Kineto traced | 1.108 s | 2.207 s | 14.1 ms | 38.3 ms | 3.366 s |
| First update (compile-cache warm-up) | 1.587 s | 2.180 s | 63.0 ms | 140.4 ms | 3.971 s |
| Second update | 1.217 s | 2.182 s | - | - | 3.399 s |

The first forward is compile-cache sensitive (`1.587 s`, `2.180 s` backward). The second forward is `1.217 s` and the warm forward `1.09 s`. The load is `1.99 s` from the page cache (the same pread loader and bounded pinned staging as Qwen3.8). The audit's own load-time work is `0.99 s` for the MMB prepack, `0.65 s` for the unpack-against-file check, `0.39 s` for the GDN payload audit and `0.28 s` for the MMB kernel equivalence. The losses are `3.40000` and `3.39945` (the pre-fusion run's `3.40219` / `3.40230` differ at the BF16 arithmetic-order level).

The first-step clip norm is `0.1104` and the validation steps read `0.1138` and `0.1182`. The warm validation and the profile's warm-up agree to 21 ms, and the pre-fusion baseline was `3.778 s` warm / `3.823 s` traced, so the fused update saves `0.45 s` warm and `0.46 s` traced (12.0 %). `hc_norm_equivalence` and `hc_injection_equivalence` include the one-off Triton JIT compile of the new kernels in this first run (`1.01 s` and `0.48 s`). Subsequent calls use the cached binaries.

### Whole-update attribution

Family totals are the light-profile self times of the warm third step of `qwen4_light_profile.py --profile qwen4_35b --steps 3 --disk-ple --prefetch --row-stride 7` (`profiles/light_profile_prefetch.json`: forward 1.213 s, backward 2.622 s). The partition sums to 3.65 s of that 3.84 s wall, the rest being host gaps around the synchronizing PLE lookup. `packed_ordinary_lora` owns every packed projection wrapper, including GDN's `in_proj_qkv`/`in_proj_z`/`out_proj` and QSA's `q/k/v/o`, so the GatedDeltaNet and QSA rows are their own kernels and plumbing only.

A controlled baseline/fused A/B was run with the same driver (`--profile qwen4_35b --disk-ple --prefetch --steps 3`, saved as `profiles/light_profile_baseline_ab.json` and `profiles/light_profile_fused_ab2.json`): warm step 2 moved from `1.190 s` forward + `2.516 s` backward to `1.088 s` + `2.190 s` (saving `0.428 s`, 11.6 %), with `hyper_connection` (the `GatedResidual` module, forward + recomputed forward + backward) `0.901 s -> 0.560 s` and `decoder_layer` (the residual injection arithmetic) `0.188 s -> 0.061 s`. The pre-fusion partition was:

| Family | Pre-fusion | Fused | Delta |
| --- | ---: | ---: | ---: |
| routed experts | 1.129 s | 1.138 s | +0.010 s |
| hyper-connections (`GatedResidual` module) | 0.901 s | 0.560 s | -0.341 s |
| ordinary projections | 0.757 s | 0.769 s | +0.012 s |
| residual-stream injection (`decoder_layer` delta) | 0.188 s | 0.061 s | -0.126 s |
| GatedDeltaNet core, fused prep and gated norm | 0.249 s | 0.249 s | 0 |
| shared expert | 0.112 s | 0.115 s | +0.003 s |
| QSA attention | 0.097 s | 0.098 s | +0.001 s |
| MoE block (routing, combine, split gate) | 0.066 s | 0.071 s | +0.005 s |
| PLE layer | 0.026 s | 0.026 s | 0 |

The other families moved by noise (+0.032 s in this run), so the wall saving (`0.428 s`) is slightly smaller than the `0.467 s` taken out of the hyper-connection and injection families. The old per-family table used a different driver invocation (`--row-stride 7`). Its hyper-connection total was `0.934 s` by the same arithmetic (`fwd 0.213 + recomputed 0.231 + bwd 0.489`).

The Kineto trace's top device kernels (`qwen4_35b_training_step_profile.json`, traced update):

| Kernel | Calls | Device self time |
| --- | ---: | ---: |
| `gmm_kernel` / `tgmm_persistent_kernel` (AITER routed LoRA factors) | 480 / 160 | 225.2 / 49.1 ms |
| `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` (HC `up` input gradient) | 80 | 164.6 ms |
| `mmq_fwd_q4_k_m2048_n8192_k2048` (GDN `in_proj_qkv` forward) | 60 | 137.7 ms |
| `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` | 48 | 124.8 ms |
| `dense_fwd_q6_k_k4096_j128_full_hoisted` (QSA `o_proj` / GDN `out_proj` forward) | 80 | 105.4 ms |
| `dense_bwd_q5_k_pipesplit_m256_s80_k2048` (LM head input gradient) | 8 | 86.7 ms |
| `dense_fwd_q5_k_k2048_j128_full_staged` (LM head forward) | 8 | 79.1 ms |
| `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` | 70 | 74.9 ms |
| `dense_fwd_q4_k_k2048_j128_full_staged` (GDN `in_proj_z` forward) | 60 | 73.3 ms |
| `mmq_bwd_q4_k_m2048_n8192_k2048` (GDN `in_proj_qkv` input gradient) | 30 | 69.9 ms |
| `grouped_mmb_forward_iq2_xs_n2048_k512_mt1` | 48 | 62.5 ms |
| `grouped_mmb_pair_backward_iq2_xxs_n512_k2048_mt1` | 24 | 61.4 ms |
| `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` (QSA q/k/v forward) | 60 | 58.7 ms |
| `dense_fwd_q8_0_k8192_j128_full_staged` (HC `down` forward) | 161 | 58.4 ms |
| `dense_fwd_q4_k_k256_j128_full_staged` (HC `up` forward) | 160 | 55.9 ms |
| `quantize_bf16_q8_1_f32_d4` | 542 | 57.1 ms |
| `_hc_post_up_forward_kernel` / `_hc_prepare_forward_kernel` | 161 / 161 | 61.3 / 38.9 ms |
| `_hc_norm_backward_accum_kernel` / `_hc_mix_backward_kernel` | 81 / 81 | 52.6 / 46.3 ms |
| `_hc_inject_forward_kernel` / `_hc_inject_backward_kernel` | 160 / 80 | 33.9 / 23.3 ms |
| `_hm_bwd_wy_dqkg_kernel` / `_hm_fwd_ho_qk_kernel` | 30 / 60 | 46.5 / 44.0 ms |
| `_qsa_dkdv_kernel` / `_qsa_forward_kernel` | 10 / 20 | 46.1 / 30.1 ms |
| grouped MMB single/pair, other types (6 kernels) | 16 each | 13.6-43.6 ms |

The routed base's twelve MMB kernels total 481 ms. The AITER factor GEMMs 274 ms. Routing gather/combine 80 ms. The elementwise family remains large outside the hyper-connections (`aten::mul` ~286 ms, vectorized `add` ~322 ms, `aten::add_` ~224 ms, `aten::add` ~158 ms, sigmoid ~56 ms and its backward ~36 ms in the pre-fusion trace). The fused hyper-connection and injection kernels replace the ~450 ms the HC chain used to spend there with 0.62 s of dedicated kernels (including the unchanged packed projections).

Two measurements stand out for the next round. `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` (the HC `up` Q4_K `(8192,256)` input gradient) is `164.6 ms` for the same FLOPs as the Q8_0 `down` counterpart's `24.3 ms`, because a 256-wide result against an 8192-deep contraction leaves only four result tiles per row block. The torch-ggml-ops record measured `14.78 TFLOPS` at `M=2048` against the step's effective `4.2 TFLOPS`, and split-K and wider tiles both lost in isolation. Its L2 behaviour is now protected by the `.cs` hints in `hc_mix_bwd`. The kernel itself stays in `~/torch-ggml-ops` for the next round. The 4-row `block_inject_weight` tail is gone from the generic `Cijk` path: the fused Function folds it into `hc_prepare` and `hc_norm_bwd_accum`.

### PLE on disk

With `--disk-ple --prefetch --row-stride 7` every step's rows are prefetched while the previous step's backward runs: 3 prefetches, 3 hits, 0 gathers on the forward path, 16 MB read over the three steps (the 28.8K distinct rows of a step are 3.9 MB, spread over 115 MB of 4 KiB pages). Without `--prefetch` step 2's forward is `2.041 s` against `1.385 s` prefetched. Step 3 is `1.320 s` once the touched pages are in the page cache. The trainer's collator calls `prefetch_ple_rows` for the batch before the forward. The smoke run shows 4 prefetches, 3 hits and 0 misses with `0.51 s` of reads over three steps. The reader's gather of 28,780 rows takes about `0.20 s` with warm pages and `1.6 s` cold.

### Fused hyper-connection forward and residual injection

The hyper-connection module now runs as two custom autograd Functions with a fixed Triton kernel schedule around the existing dense MMQ projections. `qwen4_exp_hc_fused.py` owns the kernels and Functions. `qwen4_exp_liger_hc.py` installs the module forward and a second, instance-local decoder-layer forward (`configure_qwen4_exp_hc_injection`) that routes both residual injections through the same fusion while preserving `GradientCheckpointingLayer`'s non-reentrant checkpointing contract. `gdn_core._SAVES_ENABLED` (the checkpoint context flag shared with the GDN and QSA kernels) marks the save-discarded first checkpoint pass so the recompute pass stores the sigmoid output `p` while the forward pass does not allocate or write it. The old grouped-norm-only path stays as the fallback for geometries the fused predicate does not serve. The module's own forward remains the final reference.

Schedule around the unchanged `mmq` projections (`qwen4_exp_lora`'s frozen-MMQ patch still owns the packed modules. The fused Function calls `torch_ggml_ops.ops._mmq_forward` / `mmq_grad_input_inplace` with the same packed weights and keys):
- Forward: `hc_prepare` (grouped RMSNorm, the `block_inject` 4-row dot against a cached dense BF16 weight, and the tiny `2*sigmoid(b/hc)` reduce), down MMQ, `hc_silu_div` (SiLU of `down / hc` in one kernel), up MMQ, `hc_post_up` (sigmoid * `n`, mean over the four streams. Stores `p` only when needed).
- Backward: `hc_mix_bwd` (mean/sigmoid/mul gradients from `d_mixed`, `n`, `p` into `d_u` and `d_n_mix`), up MMQ input gradient, `hc_silu_div` backward, down MMQ input gradient, `hc_norm_bwd_accum` (grouped RMSNorm backward with the `d_n_mix + d_n_down` accumulation, the rank-4 `block_inject` backward computed on the fly from `grad_iw`/`iw` and the cached weight, and the residual-stream gradient fused into one kernel). The injection Function is `hc_inject_forward` / `hc_inject_backward`. Its backward returns the residual gradient unchanged so the HC backward receives it in one place.

Kernel-level measurements at the Qwen4-35B geometry (`rows=2048`, four streams of 2048, low-rank 256), pinned 2500 MHz, from `~/tmp/test_no_unsloth/bench_final_hc_kernels.py` (eager reference sequences timed in the same process):

| Kernel | Fused ms/site | Eager ms/site | Replaces |
| --- | ---: | ---: | --- |
| `hc_prepare` (inject) | 0.184 | 0.568 | grouped norm + dense `block_inject` linear |
| `hc_post_up` (no `p` / stores `p`) | 0.296 / 0.464 | 0.932 | sigmoid + stream multiply + mean |
| `hc_mix_bwd` | 0.682 | 1.669 | mean-bwd divide + two muls + sigmoid backward |
| `hc_norm_bwd_accum` | 0.441 | 1.99 | three full-stream gradient adds + grouped norm backward + 4-row `block_inject` backward |
| `hc_inject_forward` | 0.187 | 0.752 | residual injection multiply + add |
| `hc_inject_backward` | 0.283 | 1.223 | injection mul backward (two muls + two sums) |
| `hc_silu_div` fwd / bwd | 0.015 / 0.018 | ~0.02 | div + silu / silu_backward + div_backward |

The cache hints were as load-bearing as the fusion itself. All dead or late-read stream tensors are loaded/stored with Triton `cache_modifier=".cs"` (streaming, evict-first) while the tensor consumed by the next kernel stays normal:
- In `hc_mix_bwd`, `n`/`p` loads and the `d_n_mix` store are `.cs`, leaving the freshly written `d_u` in L2 for the up-projection input-gradient kernel. On the isolated `mix_bwd + up_bwd` sequence the deployed kernel ran `3.32 ms` without hints, `2.73 ms` with only the `d_n_mix` store hinted, and `1.64 ms` with the `n`/`p` loads hinted too (the up kernel's profiled time fell from `2.61` to `1.53 ms`). In the step, the up Q4_K backward was `215.6 ms` in the first fused profile and settled at `163-166 ms` with the hints (pre-fusion `162.4 ms`).
- The same `.cs` discipline on the dead inputs of `hc_prepare` (stream `x`), `hc_post_up` (`u`, `n`, and the saved `p` store), `hc_norm_bwd_accum` (`d_n_mix`, `d_n_down`, `x`, `d_residual`), `hc_inject_forward` (`hidden`, `hyper`), and `hc_inject_backward` (`grad_out`, `hidden`) also moved the isolated kernels from `prepare 0.34 -> 0.18`, `post_up 0.337 -> 0.296` (and `0.508 -> 0.464` storing `p`), `norm_bwd_accum 0.745 -> 0.441`, `inject_fwd 0.351 -> 0.187`, `inject_bwd 0.331 -> 0.283`.

Serving and fallback: `hc_fused_serves` requires four streams, a supported hidden size (`2048` or `2560`), a supported row count (`2048/8192/32768`), BF16 contiguous stream, and frozen packed `GgufLinear` down/up projections with a logical low-rank multiple of 128 and `compute_dtype == BF16`. Other layouts fall back to the grouped-norm-only path and then to the module's reference forward. `Qwen4-35B-A3B` satisfies the full predicate on all 81 sites. `Qwen3.8-Flash-Next` has floating hyper-connection projections so its HC module keeps the grouped-norm-only fast path, while its decoder injection takes the masked 2560 fused kernels and its audit still passes. The new audit pass `hc_injection_equivalence` compares output and all three input gradients against the reference expression and fails closed if the decoder layers were not patched.

Accuracy: `audit_hc_norm_equivalence` now reports `fused_serves: true`, `mixed_input` rmse `0.000309` (cosine 1.0), `injection_weights` rmse `0.000158` (cosine 0.99999994) and `input_gradient` rmse `0.0040` (cosine 0.999992) against the kept reference forward, on a loss that now also includes the returned residual stream so the residual gradient path is exercised. `hc_injection_equivalence` reports output / hidden-gradient / injection-gradient rmse `0.0` and residual-gradient cosine `1.0`. The half-step losses move from `3.40219` / `3.40230` to `3.40000` / `3.39945`.

The gate thresholds stay `rmse <= 3e-2, cosine >= 0.9999` for the HC module and `rmse <= 1e-2, cosine >= 0.9999` for the injection. The autocast gate now checks 1,035 forward and 513 cotangent tensors instead of 1,517 / 755 because the fused Function does not call the 162 leaf projection modules or `hc_norm` through leaf hooks. The predicate enforces BF16 inputs/weights and the gate still reports zero non-BF16 activations.

### What the new audit shares, and how

Ten of the existing audit's passes are architecture-owned, not checkpoint-owned: they take `(model, config, sequence_length)`, compare a patched forward against the kept reference, and read their expectations from the wiring modules. Copying them into the new file would duplicate the places where a correctness fix has to be applied twice, so they live in `qwen4_exp_audit_passes.py`, which both audits import, together with `packed_identity` and the two payload gates (`audit_gdn_payloads` for the tiled value axis and the PLE-table pass). Each takes the `Qwen4ExpProfile` for whatever per-checkpoint counts it needs:

| Pass | What it proves | What has to become an argument |
| --- | --- | --- |
| `audit_ple_table` | one PLE site at layer 1, table shape and quant type, frozen, identity stable | rows, dim, quant type, site index, n-gram size, heads per n-gram |
| `audit_qsa_indexer` | the ten indexers exist with 4/1/128 heads, ratio 4, budget 2048, `block_topk` 512 | layer count |
| `audit_qsa_indexer_skip` | the short-circuit mask equals the causal-plus-padding mask, all-visible and right-padded | layer count |
| `audit_qsa_attention_equivalence` | patched QSA against the model's own forward on real activations | none (geometry from the module) |
| `audit_fused_norm_equivalence` | Liger, FLA and the project grouped kernel against an fp64 truth | the 40/3/81/30 inventory |
| `audit_hc_norm_equivalence` | the fused hyper-connection forward and gradients against the kept reference. Requires the fused predicate when projections are packed | the 81-site inventory, group width |
| `audit_hc_injection_equivalence` | the fused residual injection output and all three input gradients against the decoder layer's expression | decoder-layer inventory |
| `audit_autocast_dtypes` | every activation and cotangent is BF16 under the trainer's own `torch.autocast` | none |
| `attach_ranking_value_check` | router selection weights within tolerance of `torch.topk`, every id difference a tied-expert exchange | expert count, top-k, layer count |
| `audit_adapter_injection` | the wrapper and tensor inventory, and that nothing forbidden carries an adapter | the profile's counts |

That refactor was itself gated: the Qwen3.8 canonical audit command was run before and after the move and the two reports diffed. Every structural field is identical (losses, gradient hashes, norms and every gate value match. Data pointers are process-dependent). The only additions to the Qwen3.8 report are `static_configuration.profile`, `value_reorders_post_ops_dropped` (4 for the `qwen4exp` mapping, which carries the two fused split converters whether or not the loaded file uses them) and the new `gdn_payloads` block. The Qwen3.8 warm update stayed at `2.32/4.92/0.03/0.07 s`.

What the new audit does not share: its constants (below), its static-configuration block, the gate order in `main()`, the inventory expectations, and the accepted baselines. Those are exactly the numbers this checkpoint changes.

### The inventory is not the file's tensor count

This is the one structural difference in the load gate. The Qwen3.8 checkpoint has no fused sources, so its 1224 file tensors and its model parameters are the same set. Here they are not: four fused source tensors per layer are split into two parameters each, so

| Quantity | Value |
| --- | ---: |
| file tensors after the MTP block is dropped | 882 |
| row splits the loader performs | 140 |
| model parameters | 1022 |
| of which packed | 675 |
| of which floating | 347 |
| state tensors (parameters + 3 persistent PLE buffers) | 1025 |
| logical parameters in the file | 55,518,065,792 (35,037,607,040 without the PLE table) |
| packed bytes, resident mode | 32,980,037,632 (30.715 GiB) |
| packed bytes with the PLE table on disk | 11,219,550,208 (10.449 GiB) |
| floating bytes (routers, gates, indexer halves, PLE projections, norms, scalars) | 159,175,168 (151.8 MiB) |

The 140 are 30 `attn_qkv_gate` + 30 `ssm_beta_alpha` + 40 `hc_attn_down_inject` + 40 `hc_ffn_down_inject`. The two hyper-connection fusions are on all 40 layers, the other two only on the 30 recurrent ones. A gate that compares the parameter count to the file's tensor count would fail on a correct load, and one that compares it to a constant would stop catching a lost split, so `audit_qwen4_35b_training_step.row_split_inventory` derives both from the loader's own mapping (after the quantizer's persistent-weight rewrite): it matches each multi-target converter against the MTP-dropped header, adds `targets - sources` per matched source (and per quant type for the packed histogram), and requires the model's parameter count, state-tensor count, packed count and per-type histogram to equal the derived values.

Measured: 882 file tensors, 140 splits from 140 matched sources, 1022 model parameters, 1025 state tensors with the three PLE buffers, 675 packed parameters, 32,980,037,632 packed bytes (with the PLE table counted where the header counts it), and the parameter histogram `{Q8_0: 343, Q4_K: 140, Q6_K: 70, IQ2_XXS: 48, IQ2_XS: 40, IQ2_S: 24, IQ3_XXS: 8, Q5_K: 1, IQ4_NL: 1}` (the header's 233/110 plus 110/30 split targets).

### Audit gates and expected values

Every row is re-derived by the audit and fails closed on a mismatch. Values are from the loaded checkpoint (measured) unless marked pending.

| Gate | Expected on this checkpoint |
| --- | --- |
| load inventory | 882 file tensors after the MTP drop, 140 row splits from 140 matched split sources, 1022 model parameters, 1025 state tensors, 675 packed parameters, 32,980,037,632 packed bytes, parameter histogram `{Q8_0: 343, Q4_K: 140, Q6_K: 70, IQ2_XXS: 48, IQ2_XS: 40, IQ2_S: 24, IQ3_XXS: 8, Q5_K: 1, IQ4_NL: 1}`, 615 linear instances, 10 indexer linears, 2 embeddings, 40 expert modules, 40 decoder layers. The split count, parameter counts and histogram are derived from the loader mapping, not held as constants |
| all tensors on `cuda:0`, no missing, unexpected or mismatched keys | exact |
| PLE | one site at layer 1, `[160003584, 128]` Q8_0, `requires_grad=False`, payload identity stable across the update |
| PLE on disk | 1 table patched, 0 skipped, the placeholder holds no payload and carries the table's logical shape `[160003584, 128]`, geometry from the header (Q8_0, 136-byte rows), sampled `sha256` from the file. The measured step reads 3.9 MB of rows per B1 step |
| MMB prepacked routed banks | `configure_mmb_prepack` in 0.99 s: 120 banks (40 gate, 40 up, 40 down) hold prepacked bytes (`{IQ2_XXS: 48, IQ2_XS: 40, IQ2_S: 24, IQ3_XXS: 8}`), `bytes_per_expert` equal to the canonical payload size, 0 canonical banks retained, and the module flag set. `fast_moe_lora` reads MMB solely from that flag, so other models stay on grouped MMQ |
| MMB unpack against the file | one bank per routed quant type unpacked with `unpack_mmb_weight` equals the checkpoint tensor byte for byte: IQ2_XXS `blk.0.ffn_gate_exps`, IQ2_XS `blk.0.ffn_down_exps`, IQ2_S `blk.24.ffn_down_exps`, IQ3_XXS `blk.32.ffn_down_exps` |
| MMB kernel equivalence | for one layer of each type triple (0, 24, 32), eight experts x 32 rows through the prepacked pair/single kernels match a dequantize-then-FP32-GEMM oracle on forward and input gradient: rmse `0.00233-0.00236`, cosine `0.999997` |
| QSA | 10 layers at indices 3, 7, ..., 39, budget 2048, compress ratio 4, `block_topk == max_complete_blocks == 512`, selection exhaustive at 2048 |
| router | 40 patched, 81,920 rows checked (2048 tokens x 40 layers), 0 selections below the kth score, selected weights within `1.5e-5` relative RMSE of the model's own `torch.topk`, every id difference a tied-expert exchange |
| adapters | 250 ordinary + 40 expert wrappers, 660 BF16 tensors, 235,479,040 parameters, 250 native-MMQ ordinary wrappers, 0 generic ones, 0 packed trainable |
| GatedDeltaNet value-head convention | the value reorders dropped from the mapping (8 top-level plus the 4 fused `Split.post_ops`), 30 layers taking the tiled broadcast, 0 modules with an input permutation, and `gdn_payload_audit`: `in_proj_qkv` = `blk.0.attn_qkv_gate` rows `[0:8192]`, `in_proj_z` = `[8192:12288]`, `in_proj_b` = `blk.0.ssm_beta_alpha` `[0:32]`, `in_proj_a` = `[32:64]`, `out_proj` = `blk.0.ssm_out`, each byte-equal to the file, `input_permutation = None` |
| GatedDeltaNet kernel replacement | `gdn_core.py` replaces FLA's whole chunk rule (prep + WY solve + state recurrence + `dq/dk/dg/db` + gated norm) with a head-major, native-tiled implementation, `4.95x`-`6.38x` over FLA's tuned table across the six shapes. Its tables stay only as the comparison baseline. The training path installs no FLA autotune table. `docs/plan_qwen4_exp_gdn_forward.md` and `docs/plan_qwen4_exp_gdn_backward.md` carry the design, the optimization log and the remaining headroom |
| frozen packed MMQ | 162 modules: the 81 hyper-connection `up` Q4_K/Q8_0 projections and the 81 `down` Q8_0 projections. The BF16 `ple.key_proj`, the BF16 indexer and the 4-row `block_inject_weight` stay generic at module level. The fused hyper-connection Function calls the same packed weights for the 162 projections and folds the 4-row dot into its kernels |
| LM head | packed loss installed, head is Q5_K (ggml type 13) with `in_features == 2048` |
| checkpointing | 40/40 layers, non-reentrant, `use_cache=False`, router logits and auxiliary loss off |
| autocast activation dtype | one forward and one backward under the trainer's `torch.autocast`, every activation and cotangent BF16 except the router gate |
| first backward | 330 LoRA-A tensors exactly zero, every LoRA-B family nonzero |
| first update | 330/330 LoRA-B tensors changed |
| second backward | no missing, nonfinite or zero gradients |
| packed payload identity | one parameter of each of the nine packed types unchanged across the update, and one unpacked routed bank of each of the four routed types (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`) unchanged after `unpack_mmb_weight`, because the routed banks hold the prepacked permutation |
| loss output | no logits tensor and no router auxiliary loss in the training output |

The separate passes stay separate here for the same reason: they are the only gates that execute the patched model rather than reading metadata. Measured on the accepted run: `qsa_attention_equivalence` 1.44 s (rmse 0.00478, cosine 0.99999 on both the all-visible and right-padded cases), `fused_norm_equivalence` 0.30 s (rmse 0.00166 against fp64 on plain, gated and grouped sites), `hc_norm_equivalence` 1.01 s including the one-off Triton compile (mixed rmse 0.00031, iw 0.00016, input gradient 0.0040), `hc_injection_equivalence` 0.48 s (output and hidden/injection gradients exact, residual gradient cosine 1.0), `autocast_dtype` 4.11 s (2,743 leaf modules, 1,035 forward and 513 cotangent tensors checked, 0 non-BF16), `gdn_payload_audit` 0.39 s, `mmb_equivalence` 0.28 s.

## Current state

| Area | State |
| --- | --- |
| Checkpoint load (backbone + engram, MTP block dropped, fused tensors split, 1022 parameters) | Complete and measured. 2.0 s from the page cache |
| Tokenizer and dataset reuse | Complete: identical vocabulary, identical id map, dataset reusable |
| Geometry profile for a second `qwen4exp` checkpoint | Complete: `qwen4_exp_profiles.Qwen4ExpProfile` with `QWEN38_FLASH_NEXT` and `QWEN4_35B`. Every `configure_*`/`require_*` takes it, defaulting to Qwen3.8 |
| Tiled value heads with fused source tensors | Fixed: `Split.post_ops` reorders are stripped and counted separately (8 top-level, 4 post_ops), and `gdn_payload_audit` proves the loaded payloads equal the file slices |
| PLE table on disk | Complete: Q8_0 geometry from `GGML_BLOCK` (136-byte rows), placeholder keeps the logical shape, disk mode is the audit's and trainer's default, measured with and without prefetch |
| Routed experts: IQ2_XXS gate/up pair at 512x2048 | Deployed as MMB prepacked, forward and input gradient (`grouped_mmb_pair_iq2_xxs.md`) |
| Routed experts: IQ2_XS, IQ3_XXS | Deployed as MMB prepacked. Neither type has an MMQ decode, so MMB is the only path |
| Routed experts: IQ2_S gate/up pair and down | Deployed as MMB prepacked, and also as MMQ at the same three row counts (inherited from Qwen3.6-35B-A3B) |
| Dense MMQ for Q6_K at k=2048 and k=4096, Q8_0 at 512x2048/2048x512/8192x256/256x8192, Q4_K at 8192x256 | Deployed |
| Packed LM head at k=2048 | Deployed: Q5_K head bodies with contraction slices 4 / 40 / 80 |
| Hyper-connection projections (now quantized) | Deployed as MMQ and kept on the packed path: `(m,8192,256)` Q4_K and Q8_0 `up`, `(m,256,8192)` Q8_0 `down` |
| Fused hyper-connection and residual injection | Complete: `qwen4_exp_hc_fused.py` custom autograd Functions + Triton kernels (`hc_prepare`, `hc_post_up`, `hc_mix_bwd`, `hc_norm_bwd_accum`, `hc_inject_forward/backward`, `hc_silu_div`), cache-streaming hints, and the `configure_qwen4_exp_hc_injection` decoder-layer patch. Packed 35B serves all 81 sites, Qwen3.8 uses the grouped-norm fallback for the module and the fused 2560 injection. 35B update `3.78 -> 3.33 s` warm |
| MMB prepack in the loader | Complete: `mmb_prepack.py`, 120 banks in 0.99 s, transient peak 10.75 GiB against 10.55 GiB resident, audit unpacks and compares with the file |
| Training entry point | `train_qwen4_35b.py`. A 3-step smoke run completes (loss 3.82 -> 3.33 -> 2.87, 14.6 s train runtime) |
| Update at B1/S2048 | 3.33 s warm (1.09 fwd / 2.19 bwd / 15 ms clip / 30 ms opt). Peak 13.39 GiB allocated / 13.64 GiB reserved. Pre-fusion 3.78 s |
| Route prior | `qwen4-35b-learned` fitted, installed in both samplers and both AITER tables, and declared explicitly by the routed path. The prior is never inferred from a type or a shape |
| AITER gmm/ptgmm entries | 54 exact keys measured (36 GMM, 18 PTGMM): 44 confirmed promotions over the `qwen-learned` seeds, median `1.087x`, largest `1.407x` |
| FLA autotune table | Done as a baseline only: `_GDN_CONFIGS_32_VALUE_HEADS`, 16 entries, shared with Qwen3.6-35B-A3B (identical keys and 15/16 identical winners). The training path installs no FLA autotune table (`gdn_core.py` replaces the chunk rule) |
| QSA launch tables | Done for both `(24, 2)` and `(16, 2)`. Deterministic 5-GEMM backward and prep-kernel tuning deployed (`plan_qwen4_exp_qsa_forward.md`, `plan_qwen4_exp_qsa_backward.md`) |
| Audit | `audit_qwen4_35b_training_step.py` passes every gate, including `hc_norm_equivalence` (`fused_serves: true`) and `hc_injection_equivalence`. Shared passes in `qwen4_exp_audit_passes.py`. Accepted baseline copied to `audit/accepted/` (pre-fusion set kept beside it) |
| Physical B4/B16 full updates | Pending: `--batch-size` is restricted to 1 in the audit until this milestone |
| Warm start from the Qwen3.6-35B-A3B adapter | Verified tensor-for-tensor compatible. Optional experiment, not run |

## Checkpoint facts

Files, as measured from the headers:

| Property | Value |
| --- | --- |
| backbone | `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`, 11,876,524,128 bytes, `general.file_type = 19` |
| engram | `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, 21,760,487,616 bytes, one tensor |
| tensors | 911 backbone + 1 engram = 912, matching `split.tensors.count = 912` |
| `general.architecture` | `qwen4exp`, model type `qwen4_exp_text` |
| blocks | 41, of which block 40 is the MTP (`nextn.*`) block. The loader drops it, leaving 40 decoder layers |
| decoder layers | 40. 30 GatedDeltaNet (all but every fourth) and 10 QSA at indices 3, 7, 11, ..., 39 |
| hidden | 2048 |
| hyper-connections | `hc_count = 4`, `hc_lowrank = 256`, stream width 8192, 81 sites (2 per layer + the output mixer) |
| attention | 16 query heads, 2 KV heads, head dim 256, partial RoPE 64, sigmoid output gate, gate fused into `q_proj` |
| GatedDeltaNet | 16 key heads, 32 value heads, head and value dim 128, inner size 4096, conv kernel 4, time-step rank 32 |
| QSA indexer | 4 query heads, 1 KV head, head dim 128, budget 2048, compress ratio 4, `block_topk = 512` |
| MoE | 256 experts, top-8, expert intermediate 512, shared expert 512 |
| PLE | one site at decoder layer index 1, `ngram_size = 3`, 8 heads per n-gram, 16 hash heads, head dim 128, table `[160003584, 128]` Q8_0 = 20.27 GiB |
| LM head | `output.weight` Q5_K `[248320, 2048]`, untied |
| token embedding | `token_embd.weight` IQ4_NL `[248320, 2048]` |
| context metadata | 1048576 (training uses 2048) |

Quantization mix, per role:

| Role | Type | Bytes |
| --- | --- | --- |
| routed experts | IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS | 8.672 GiB |
| token embedding | IQ4_NL | 0.272 GiB |
| LM head | Q5_K | 0.326 GiB |
| GatedDeltaNet `in_proj_qkv` + `in_proj_z` (fused source) | Q4_K | 0.396 GiB |
| GatedDeltaNet `out_proj` + QSA `o_proj` | Q6_K | 0.192 GiB |
| QSA `q/k/v` | Q6_K | 0.208 GiB |
| shared expert | Q8_0 | 0.125 GiB |
| hyper-connections (down-inject Q8_0, up Q4_K) | Q8_0 / Q4_K | 0.263 GiB |
| PLE projections | BF16 | 0.039 GiB |
| indexer | BF16 | 0.024 GiB |
| GatedDeltaNet `in_proj_a`/`in_proj_b` (fused source) | Q8_0 | 0.004 GiB |
| norms, routers, per-head scalars, `conv1d` | F32 / F16 | 0.004 GiB |

Routed-expert types by layer, which is why the kernel work is not one family:

| Layers | gate/up | down |
| --- | --- | --- |
| 0-23 | IQ2_XXS | IQ2_XS |
| 24-31 | IQ2_XS | IQ2_S |
| 32-39 | IQ2_S | IQ3_XXS |

Types present that `torch-ggml-ops` has an MMQ decode for: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ2_S, IQ2_XXS. Types it decodes only through the prepacked MMB kernels: IQ2_XS (ggml id 17), IQ3_XXS (ggml id 18). `Q2_0`, the type the Qwen3.8 plan added for its own checkpoint, is entirely absent here, and so is every `Q2_0` deployment.

`transformers.integrations.gguf.dequant` already implements every type in this file, including IQ2_XS and IQ3_XXS, so it is the independent correctness oracle for the routed kernels and the fallback for any tensor that stays on the generic path.

## Target workload

- device `cuda:0`, architecture `gfx1151`, wave32, 64 KiB LDS limit.
- BF16 activations and rank-4 BF16 adapters.
- sequence length 2048, fixed.
- physical batches 1, 4 and 16.
- no CPU offload. The complete model stays on `cuda:0`.
- per-decoder-layer non-reentrant checkpointing, 40 layers.
- checkpoint-specific packed tensor types and shapes.
- PLE table on disk by default, because the resident table alone is 20.27 GiB.

| Physical batch | Tokens | Routed rows (top-8) | Delta-rule state `[B,32,128,128]` fp32 |
| ---: | ---: | ---: | ---: |
| 1 | 2,048 | 16,384 | 2 MiB |
| 4 | 8,192 | 65,536 | 8 MiB |
| 16 | 32,768 | 262,144 | 32 MiB |

The three routed row counts are exactly the ones the deployed IQ2_S families and the `qwen-learned` AITER entries were measured at, because Qwen3.6-35B-A3B has the same 256-expert top-8 geometry. That is a load-bearing coincidence: the shapes this law asks for are the Qwen shapes, so the campaign confirms or improves 36 known keys rather than discovering them.

## Adapter surface

Rank 4, `lora_alpha = 4`, no dropout, no bias, no DoRA, no merging, no rsLoRA. `target_modules` is the existing indexer-excluding pattern in `qwen4_exp_lora.py`, unchanged: it matches the same eleven leaf names on this checkpoint.

| Family | Pattern | Base shape | Count | A / B per module | Parameters |
| --- | --- | --- | ---: | --- | ---: |
| GatedDeltaNet QKV | `linear_attn.in_proj_qkv` | `[8192, 2048]` | 30 | `[4,2048]` / `[8192,4]` | 1,228,800 |
| GatedDeltaNet gate | `linear_attn.in_proj_z` | `[4096, 2048]` | 30 | `[4,2048]` / `[4096,4]` | 737,280 |
| GatedDeltaNet output | `linear_attn.out_proj` | `[2048, 4096]` | 30 | `[4,4096]` / `[2048,4]` | 737,280 |
| QSA query | `self_attn.q_proj` | `[8192, 2048]` | 10 | `[4,2048]` / `[8192,4]` | 409,600 |
| QSA key | `self_attn.k_proj` | `[512, 2048]` | 10 | `[4,2048]` / `[512,4]` | 102,400 |
| QSA value | `self_attn.v_proj` | `[512, 2048]` | 10 | `[4,2048]` / `[512,4]` | 102,400 |
| QSA output | `self_attn.o_proj` | `[2048, 4096]` | 10 | `[4,4096]` / `[2048,4]` | 245,760 |
| Shared expert gate | `mlp.shared_expert.gate_proj` | `[512, 2048]` | 40 | `[4,2048]` / `[512,4]` | 409,600 |
| Shared expert up | `mlp.shared_expert.up_proj` | `[512, 2048]` | 40 | `[4,2048]` / `[512,4]` | 409,600 |
| Shared expert down | `mlp.shared_expert.down_proj` | `[2048, 512]` | 40 | `[4,512]` / `[2048,4]` | 409,600 |
| Ordinary total | | | 250 | | 4,792,320 |
| Routed gate/up | `mlp.experts.lora_A` / `lora_B` | `[256, 512, 2048]` | 40 | `[256,4,2048]` / `[256,1024,4]` | 125,829,120 |
| Routed down | `mlp.experts.lora_A_down` / `lora_B_down` | `[256, 2048, 512]` | 40 | `[256,4,512]` / `[256,2048,4]` | 104,857,600 |
| Expert total | | | 40 | | 230,686,720 |
| Trainable total | | | 290 wrappers | | 235,479,040 |

The routed expert adapter is one wrapper per `GgufExperts` module, not per projection, and gate and up share one fused family (`lora_B` carries 2 x 512 rows, gate first), which is the convention the checkpoint's own `gate_up_proj` and `convert_lora_to_gguf.py` use for this architecture. Factors are per-expert planes, so every one of the 256 experts receives a gradient even when it is never selected.

Frozen and adapter-free, unchanged from the Qwen3.8 plan: the PLE table and all embeddings, the QSA indexer (`index_qk_proj.q_proj`, `index_qk_proj.k_proj`, `q_layernorm`, `k_layernorm`), `shared_expert_gate`, the 81 hyper-connection projections and their norms, all 154 norms and per-head scalars, `dt_bias`, `A_log`, `linear_attn.conv1d`, `ple.conv1d`, `ple.key_proj`, `ple.value_proj`, the 40 routers, and the untied LM head.

One change of consequence: `ple.key_proj` is BF16 in this file, not packed, so the frozen packed-projection patch's `ple.key_proj` pattern does not match it. The patch instead matches the packed hyper-connection projections (81 `up` + 81 `down`, 162 modules), while `block_inject_weight` (4 rows, Q8_0) and the floating `ple.key_proj` stay generic. `Qwen3.8-Flash-Next` has the opposite split (one packed `ple.key_proj`, BF16 hyper-connections) and still gates on 1 module.

## Required semantics

Everything the Qwen3.8 plan requires, plus what this checkpoint adds:
- Packed GGUF payloads are the frozen source of truth. No logical dequantized base matrix is materialized for a whole layer.
- Only adapters receive gradients. Every packed parameter, norm, router, embedding and the LM head stay frozen and gradient-free.
- `bitsandbytes` is used only by `adamw_8bit`, for adapter parameters only.
- Serialized adapters keep ordinary PEFT names and rank-4 shapes. The checkpoint's value-axis factors are written in transformers' grouped order and permuted back on resume, exactly as `gdn_stock_checkpoints` does today.
- LoRA-A always consumes the original unquantized BF16 activation.
- GatedDeltaNet keeps llama.cpp's tiled value-head order end to end, including through the fused source tensors: a split whose `post_ops` carry a value-head reorder is as much part of the convention as a converter that carries it at the top level.
- Fused norm patches stay instance-local, keep module classes, parameter names, shapes and dtypes unchanged, and fail closed unless the expected inventory is handled.
- Router-logit retention and the router auxiliary loss stay disabled. Top-8 dispatch stays active.
- Unsupported architecture, batch, sequence length, layout, dtype, mask, cache or grouped-GEMM shape falls closed to the model's own path or is rejected.
- The PLE table stays in its file. The resident mode remains available as an explicit override for measurement, not as a default.
- The real project dataset is not scanned, aggregated, regenerated or rewritten without explicit approval.

## Trainer split

`train_qwen4_exp.py` stays the Qwen3.8-Flash-Next entry point and keeps its checkpoint paths, output directory and PLE default. `train_qwen4_35b.py` is a mirror that differs only in configuration. Both call the same wiring.

| Setting | `train_qwen4_exp.py` | `train_qwen4_35b.py` |
| --- | --- | --- |
| `gguf_file` | `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` | `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` |
| `gguf_engram` | `Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file` | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` |
| `output_dir` | `out_qwen38` | `out_qwen4_35b` |
| PLE on disk | off by default, `QWEN4_PLE_ON_DISK=1` to enable | on by default, `QWEN4_PLE_ON_DISK=0` to disable |
| expert prior | `qwen3.8-learned` | `qwen4-35b-learned`, passed to `register_qwen4_exp_adapters` (required argument) |
| frozen packed MMQ patch | installed, expects 1 module (`ple.key_proj`) | installed, expects 162 modules (the hyper-connection projections) |
| dataset | `data_tokenized_qwen3.5` | same directory, unchanged |
| seed, batch, sequence, rank, alpha, learning rates, weight decays, checkpointing | unchanged | unchanged |

The new trainer's configuration block, for the record:

```python
model_dir = Path.home() / "models/qwen4"
gguf_file = "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
gguf_engram = "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
dataset_dir = script_dir / "data_tokenized_qwen3.5"
output_dir = script_dir / "out_qwen4_35b"
random_seed = 19260817
```

### One profile, two checkpoints

`qwen4_exp_profiles.py` holds one frozen dataclass. The code that executes kernels and patches reads geometry from the modules and the model config (hidden size, head counts, layer types, expert count and top-k, intermediate sizes, PLE head dim). The profile carries the inventories the gates expect, the geometry they compare against, and the per-checkpoint decisions:

| Field | `QWEN38_FLASH_NEXT` | `QWEN4_35B` |
| --- | --- | --- |
| decoder layers | 48 | 40 |
| QSA / GatedDeltaNet layers | 12 / 36 | 10 / 30 |
| query heads / KV heads / group | 24 / 2 / 12 | 16 / 2 / 8 |
| hidden / stream / norm group | 2560 / 10240 / 2560 | 2048 / 8192 / 2048 |
| hyper-connection sites | 97 | 81 |
| plain / gated / HC / PLE-grouped norms | 48 / 36 / 97 / 3 | 40 / 30 / 81 / 3 |
| ordinary / expert wrappers | 300 / 48 | 250 / 40 |
| adapter tensors / trainable parameters | 792 / 699,678,720 | 660 / 235,479,040 |
| native-MMQ ordinary wrappers | 300 | 250 |
| frozen packed MMQ projections | 1 (the packed `ple.key_proj`) | 162 (the 81 `up` + 81 `down` hyper-connection projections) |
| value reorders (top-level / `Split.post_ops`) | 8 / 4 | 8 / 4 |
| PLE table quant type, rows x dim | IQ4_NL (20), 320001536 x 160 (90 B rows) | Q8_0 (8), 160003584 x 128 (136 B rows) |
| LM head quant type | Q5_K (13) | Q5_K (13) |
| router experts / top-k | 512 / 10 | 256 / 8 |
| expert prior | `qwen3.8-learned` | `qwen4-35b-learned` |
| routed banks prepacked for MMB | no (grouped MMQ) | yes (120 banks) |

Every `configure_*` and `require_*` function takes `profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT`. That default is what keeps `train_qwen4_exp.py` and its audit on the numbers it was accepted with: the Qwen3.8 path calls the same code with the same numbers, and the second checkpoint calls it with a different profile rather than a copy of the module. Implemented: `qwen4_exp_lora`, `qwen4_exp_moe_lora`, `qwen4_exp_fused_norms`, `qwen4_exp_liger_hc`, `qwen4_exp_attention`, `qwen4_exp_liger_loss`, `fast_moe_ranking` and `mmb_prepack`. The profile declaration also carries the geometry expectations (`hidden_size`, `query_heads`, `kv_heads`, `hc_count`, `hc_lowrank`) so a gate can compare the model's own geometry against the checkpoint it was calibrated for. The code that executes kernels still reads shapes from the modules.

What does not become a profile field: launch configurations. Kernel launch tables stay in their own modules and are selected by the geometry they were measured at, so a checkpoint with a geometry that was never screened falls back to a conservative launch and the audit reports it, rather than silently reusing a table tuned for something else.

## Loader and PLE changes

### Fused source tensors and the tiled value axis

The tiled value axis itself is shared with Qwen3.6-35B-A3B. Its machinery, gates and measured counters are in `plan_qwen3.5.md` and `plan_qwen4_exp.md`. What is specific to this file is that its value-axis sources are fused: `attn_qkv_gate` (`in_proj_qkv` and `in_proj_z` as one tensor), `ssm_beta_alpha` (`in_proj_a` and `in_proj_b`), and the `hc_*_down_inject` splits come out of `~/transformers/src/transformers/integrations/gguf/gguf_conversion_mapping.py` with their reorder inside a `Split.post_ops` rather than at the top level, which `gdn_tiled_value_heads._strip_value_reorders` did not walk.

The fix strips `post_ops` entries of the same two classes and replaces the old "8 dropped" gate with a per-entry expectation that distinguishes top-level reorders from nested ones, so a future mapping change fails closed instead of silently reordering. Measured: 8 top-level and 4 `post_ops` reorders dropped for `qwen4exp` (the same 8/0 for `qwen35moe`). Both forms are checked separately in `gdn_tiled_value_heads._strip_value_reorders` and in the audit's `tiled_value_heads` block.

`qwen4_exp_audit_passes.audit_gdn_payloads` then reads the checkpoint's own bytes and requires `in_proj_qkv` to equal `blk.0.attn_qkv_gate` rows `[0:8192]`, `in_proj_z` rows `[8192:12288]`, `in_proj_b` = `blk.0.ssm_beta_alpha` `[0:32]`, `in_proj_a` `[32:64]` and `out_proj` = `blk.0.ssm_out`, each byte for byte, with `out_proj.input_permutation = None` and all 30 layers taking the tiled broadcast. The same pass handles the unfused Qwen3.8 file (separate `attn_qkv`/`attn_gate`/`ssm_beta`/`ssm_alpha` tensors, the last two floating).

### PLE table on disk with Q8_0 rows

`ple_disk_residency.PleTableGeometry` reads `(block_values, block_bytes)` from `transformers.integrations.gguf.dequant.GGML_BLOCK` for the type the header stores and checks that the tensor's byte count is `rows * row_bytes`. This table is Q8_0: 136-byte rows of 128 values. Everything downstream keys off `geometry.row_bytes`, so the IQ4_NL file is unchanged, and the same path serves both.

One loader detail: the current transformers loader compares a placeholder's `logical_shape` against the model parameter, so `placeholder_for` returns a `PleTablePlaceholder` (a `uint8` zero-row parameter that exposes `logical_shape` and keeps it across `.to()`) instead of a bare parameter. `isinstance(weight, GgufQuantizedParameter)` stays false so the inventory counts the table from the geometry, and its counts are unchanged. Measured: 32,768 lookups per B1 step, 28,780 distinct rows, 3.9 MB of payload read over about 115 MB of 4 KiB pages.

The gather takes ~0.2 s with warm pages and 1.6 s cold, and one gather serves the step plus its recompute from the cache. Prefetching (the light profile's background thread, or the trainer's collator for the batch before the forward) is what keeps that off the critical path. See "### PLE on disk" above for the measured numbers.

## Kernel work

### Routed experts

Every routed key is implemented, deployed and measured. The six `(operation, quant_type)` combinations run as prepacked MMB bodies, forward and input gradient, at the three routed row totals. 36 exact keys cover the 40 layers.

| Operation | Quant | n | k | Layers | Body |
| --- | --- | ---: | ---: | ---: | --- |
| gate/up pair, forward and input gradient | IQ2_XXS | 512 | 2048 | 24 | `grouped_mmb_pair_{forward,backward}_iq2_xxs_n512_k2048[_mt1]` |
| gate/up pair, forward and input gradient | IQ2_XS | 512 | 2048 | 8 | `grouped_mmb_pair_{forward,backward}_iq2_xs_n512_k2048[_mt1]` |
| gate/up pair, forward and input gradient | IQ2_S | 512 | 2048 | 8 | `grouped_mmb_pair_{forward,backward}_iq2_s_n512_k2048[_mt1]` |
| down, forward and input gradient | IQ2_XS | 2048 | 512 | 24 | `grouped_mmb_{forward,backward}_iq2_xs_n2048_k512[_mt1]` |
| down, forward and input gradient | IQ2_S | 2048 | 512 | 8 | `grouped_mmb_{forward,backward}_iq2_s_n2048_k512[_mt1]` |
| down, forward and input gradient | IQ3_XXS | 2048 | 512 | 8 | `grouped_mmb_{forward,backward}_iq3_xxs_n2048_k512[_mt1]` |

The `_mt1` bodies serve the small route totals (`R <= 65536` for the pair, `R <= 32768` for the down direction) and the wider tiles serve everything above, chosen by row total, so all three batches land on a deployed body. Measured at the pinned clock: `1.38-1.87x` over canonical HIP MMQ and `1.55-3.86x` over predecoded BF16 AITER GMM, at every batch and direction. Per-shape TFLOPS, register and LDS resources, and the rejected tile screens are in `~/torch-ggml-ops/docs/experiment_hip/grouped_mmb_*.md`.

IQ2_XS and IQ3_XXS have no MMQ decode in `torch-ggml-ops`, so these records are not an optimization of an existing path: they are what makes 32 of the 40 layers runnable at all. IQ2_S and IQ2_XXS keep MMQ bodies at the same keys, which is useful as a cross-check and as a fallback, but the training path runs MMB.

#### Prepacking at load

Implemented in `mmb_prepack.py`. MMB bodies read a prepacked bank of shape `[256, bytes_per_expert]`, not the canonical GGUF block layout. The conversion is `torch_ggml_ops.prepack_mmb_weight`, a pure byte permutation over the 16-row tile structure, so the prepacked bank is exactly the canonical payload's size and prepacking never increases steady-state memory. Measured: 120 banks in 0.99 s, with the transient peak at 10.75 GiB against the 10.55 GiB resident set (one bank's canonical plus prepacked copy. The largest is the IQ3_XXS down bank at 98 MiB).

The trainer and audit call `configure_mmb_prepack(model, profile=profile)` once after the load and before adapter injection. `fast_moe_lora` selects MMB from the module flag the pass sets and stays on grouped MMQ for every other model, and `qwen4_exp_moe_lora` rejects a `routed_experts_mmb` profile whose expert modules are not yet prepacked.

The prepacked bytes are not a GGUF payload, so the parameter becomes a `MmbPrepackedParameter`: still a `GgufQuantizedParameter` with the canonical physical and logical shapes (every inventory, state-dict view and shape check is unchanged) whose `dequantize()` raises and points at `unpack_mmb_weight`.

`canonical_bank` / `mmb_canonical_identity` unpack for the audit's identity gates, `verify_mmb_unpack_against_file` compares one unpacked bank per routed type with the checkpoint's own bytes, and `audit_mmb_equivalence` runs the prepacked pair/single kernels on eight experts per layer (0, 24, 32) against a dequantize-then-FP32-GEMM oracle: forward and input gradient agree at rmse `0.00233-0.00236`, cosine `0.999997`. `sd-scripts`' feather-ops prepack uses a `load_state_dict` post hook that rewrites one weight at a time. This is the same shape of pass, run after `from_pretrained`.

### Ordinary projections

Every dense key the step asks for is deployed, in both directions, at `m = 2048 / 8192 / 32768` except the head, which runs on 64/128/256-row chunks.

| Role | Quant | n | k | Body |
| --- | --- | ---: | ---: | --- |
| QSA `q_proj`, output gate fused in rows `4096:8192` | Q6_K | 8192 | 2048 | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged`, `dense_bwd_q6_k_pipea_nt64_ki64_mw2_{pad8_prefetch,sw16}` |
| QSA `k_proj`, `v_proj` | Q6_K | 512 | 2048 | same pair of bodies |
| QSA `o_proj`, GatedDeltaNet `out_proj` | Q6_K | 2048 | 4096 | `dense_fwd_q6_k_k4096_j128_full_hoisted`, `dense_bwd_q6_k_pipea_nt64_ki64_mw2_{pad8_prefetch,sw16_prefetch}` |
| shared expert `gate_proj`, `up_proj` | Q8_0 | 512 | 2048 | `dense_fwd_q8_0_k2048_j128_full_staged`, `dense_bwd_q8_0_pipea_nt64_ki{32,64}_mw2_pad8` |
| shared expert `down_proj` | Q8_0 | 2048 | 512 | `dense_fwd_q8_0_k512_j128_full_staged`, `dense_bwd_q8_0_pipea_nt{128,64}_ki{32,64}_mw2_pad8` |
| hyper-connection `up`, 80 per-layer tensors | Q4_K | 8192 | 256 | `dense_fwd_q4_k_k256_j128_full_staged`, `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| hyper-connection `up`, output mixer | Q8_0 | 8192 | 256 | `dense_fwd_q8_0_k256_j128_full_staged`, `dense_bwd_q8_0_pipea_nt{64,128}_ki{64,32}_mw{2,1}_pad8` |
| hyper-connection `down`, 81 tensors | Q8_0 | 256 | 8192 | `dense_fwd_q8_0_k8192_j128_full_staged`, `dense_bwd_q8_0_pipea_nt64_ki64_mw{2,4}_pad8` |
| LM head | Q5_K | 248320 | 2048 | see below |

`in_proj_qkv` (Q4_K `8192x2048`) and `in_proj_z` (Q4_K `4096x2048`) were already deployed for Qwen3.6-35B-A3B and are shared: Qwen3.6 reaches the second as its own `attn_gate` tensor, this checkpoint as the `8192:12288` slice of the fused `attn_qkv_gate`, and both ask the same exact key at the same three token counts. `in_proj_a`/`in_proj_b` stay on the compiled dequantizer by design: `[32, 2048]` is below the granularity of a deployed key and they carry no adapter.

The quantized hyper-connection projections run the native packed forward: `qwen4_exp_lora.configure_qwen4_exp_frozen_mmq` matches every packed `GgufLinear` named `*.input_mix_weight_down` / `*.input_mix_weight_up` (162 modules: 81 + 81) and installs `packed_mmq_linear`, the same patch that serves the packed `ple.key_proj` on Qwen3.8 and now accepts either projection being floating.

The 4-row `block_inject_weight` stays a generic `GgufLinear` at the module level (the loader's split of `hc_*_down_inject` leaves it that way), but on the Qwen4-35B fused path its forward and backward contributions are folded into `hc_prepare` and `hc_norm_bwd_accum` against a cached dense BF16 copy, so the old ~98 ms of `Cijk` GEMMs and dequant elementwise no longer runs in the step. The grouped-norm-only fallback and Qwen3.8's floating path still run it as generic. Measured rows, resources and the screens behind each body are in the per-type records under `~/torch-ggml-ops/docs/experiment_hip/`.

### Packed LM head at k=2048

`qwen4_exp_liger_loss` validates the head against a hidden size that must come from the head's own `in_features` (2048 here). The head is `Q5_K (248320,2048)` and is deployed: `dense_fwd_q5_k_k2048_j64_full` for the 64-row chunk and `dense_fwd_q5_k_k2048_j128_full_staged` at 128 and 256 rows, with the input gradient split into 4, 40 and 80 contraction slices (`dense_bwd_q5_k_pipesplit_m{64,128,256}_s{4,40,80}_k2048`). Qwen3.6's head is the same geometry with Q6_K, so this is the Q5_K counterpart of an existing mechanism rather than a new one.

### AITER factors

The routed family needs a prior before any launch can be selected, so this was settled first, with data and with the project's recorded fitting procedure. The full record is `~/tmp/test_no_unsloth/qwen4_35b/prior/qwen4_35b_prior_report.md`. The summary is:
- The previous laws were fitted with `fit_model_level_route_prior_v2.py` plus a per-model instantiation. That procedure was recovered from the session transcripts (`mine_sessions.py`, and the recovered scripts under `qwen4_35b/prior/session_mine/`), because it was never committed. Its conventions are: curve TV in probability space, `shift` fitted on the B16 aggregate only, the head multiplier from the per-profile head ratio at B16 clipped to [1,2], per-size equal regression weights (`1/count(group_size)`), and residuals as a clipped Student-t fitted to a 20,000-draw weighted bootstrap with the clip at the 0.5/99.5 quantiles.
- The capture repeats the Qwen3.8 protocol exactly (`dataset.shuffle(19260817)`, samples 0..15, the collator's mask), giving 640 B1 profiles plus 160 B4 and 40 B16 aggregates over the 40 layers. The model was cross-checked against llama.cpp on the same text first (PPL 19.66 there against 22.9/19.5/29.0 per-row here), because this checkpoint's routing is the most concentrated of the four families: 87 % of tokens select the busiest expert, 163 active experts, 22 effective experts at B1.
- The conventions were then crossed and scored rather than inherited: 16 cells over (shift fit set) x (head-multiplier method) x (regression weights) x (residual law), each scored by the kernel-unit error of its bank and by the prior-predictive KS. The recorded v2 conventions win (0.0144 kernel error against 0.0187-0.1139 for the alternatives. The sole better cell differs only in the residual clip by 0.0005, inside the noise floor). The same crossing measures why the predecessor v1 family (full 256-rank support, no head multiplier) was superseded: 0.1290, nine times worse, because it predicts 256 active experts against 163/201/222 observed. And the Qwen3.8 alpha-residual calibration does not transfer: on this checkpoint the factor 1.0 is best on both metrics, so none is applied.
- The other laws were reviewed too, not only Qwen3.8's: `qwen-learned` and `deepseek-learned` come from the same recovered v2 `main()` (qwen pooled two states, base and checkpoint-7400), so today's fit is consistent with them by construction. Two things in the historical record are deliberately not copied: the v2 artifact's `deepseek_hash` component is a captured ranked-profile bootstrap (the deployed hash law is the separate parametric formula, which is the correct artifact), and the v2 artifact's model declaration blends hash 3/43 with learned 40/43, which the current policy forbids in one timed family. This checkpoint has no hash router, so neither applies.
- The refit with those conventions gives `qwen4-35b-learned`: `shift 15.4902`, `head 1.0607`, support `0.5732/0.5661`, skew `1.0193/-0.0228/-0.2144`, residuals near-Gaussian, no dispersion calibration (the scan rejected it on measured KS and width). Multiply work matches the captures to 0.6 %, the tail to 4 %, the head to 2-4 %. Median rank-curve TV 0.068/0.069/0.072 against Qwen3.8's 0.060 and Qwen's 0.065. Held-out KS 0.114-0.158, the best of the four laws.
- Installed. The law is in `~/torch-ggml-ops/bench/workload_prior.py` and `~/test_no_unsloth/expert_distribution_prior.py` (bitwise identical, verified over five laws, three token counts and three seeds), the 54 measured AITER entries are in `moe_gmm_configs.py` under `qwen4-35b-learned`, and the routed path declares it at registration. The prior is no longer inferred from a quantization type: `tools/aiter_gmm_compat.py` is deleted and every interface takes `expert_prior` explicitly, because `qwen` and `qwen4-35b` are 256-expert top-8 families with the same hidden size, the same expert intermediate and the same `IQ2_S` experts. The exact key list this checkpoint asks for was recorded from the routed path itself (`probe_aiter_keys.py`: eight GMM shapes and four PTGMM shapes per row count, `(4,1024,T)` being the fused gate/up factor of the 512-intermediate model), and it is the campaign's target list.
- The fitted law is adopted, and it is the law the kernel work uses. On the deployed IQ2_S grouped families at this checkpoint's exact expert shapes its bank measures within 2.3 % of the captured bank everywhere, while `qwen-learned` is within 3.5 % at B4 and 2.3 % at B16 but 7 % low at B1, because its routing is less concentrated. `qwen3.8-learned` is structurally inapplicable (`experts = 512`, `top_k = 10`).
- Adopting it costs a new AITER inventory: the table is keyed by prior, so 54 exact keys (36 GMM, 18 PTGMM) needed measuring. They are measured and installed. The `qwen-learned` winners were the seeds, and the geometry and row counts are identical, so this was a scheduled campaign rather than a risk. The `qwen-learned` entries remain a fallback only for a paired candidate-versus-parent comparison, which is insensitive to a shared bank bias.

The captured data is fit evidence, not a benchmark input. The policy splits the two: the fitting job may read captures, while benchmark and tuning tooling consume only the law and the exact problem metadata. No candidate is ranked, selected or confirmed on a captured bank. A tail-sensitive candidate is confirmed with more draws from the law's own bank. The audit records the law identity and the bank seed so a report is reproducible without the captures, and a law that turns out to be wrong is refitted and requalified rather than propped up with a capture.

The gate is that the step asks for keys that exist: `moe_gmm_configs.gmm_config` and `ptgmm_config` are exact-prior lookup tables and raise `ValueError` on a missing `(prior, rows, K, N, transposed)` / `(prior, rows, K, N)` key, so a shape without a measured entry fails at the first forward rather than falling back to a seed default. The installed tables cover all three routed row totals (16,384 / 65,536 / 262,144).

### FLA autotune table

Same GatedDeltaNet geometry as Qwen3.6-35B-A3B (16 key heads, 32 value heads, head dim 128, conv 4, chunk 64). The table for that geometry stays as the comparison baseline. It is not installed on the training path because `gdn_core.py` replaces the whole chunk rule (as for Qwen3.8), so the audit has no FLA-table gate. The tuning record is `docs/fla_autotune_table_tuning.md` and the GatedDeltaNet design is in `docs/plan_qwen4_exp_gdn_forward.md` / `_backward.md`. At this geometry the family measures 0.250 s in the light profile (`_hm_*` kernels 207 ms, prep 44 ms, gated norm 27 ms).

## What changed at these shapes

The families are the ones the Qwen3.8 plan already profiles. What changed at this geometry, and the measured result:
- Hyper-connections at stream 8192 with a 2048-wide group. The group is a power of two, so the fused grouped norm runs the unmasked 2048-wide tile (`MASKED=False`. 2560 keeps the 4096 masked tile). The two projections are packed Q8_0 `down` / Q4_K `up`, called inside the fused `qwen4_exp_hc_fused` Function. The `block_inject_weight` 4-row projection is no longer a generic Cijk tail: its weight is cached once as dense BF16 (64 KiB) and its forward dot and backward rank-4 contribution are folded into `hc_prepare` and `hc_norm_bwd_accum`. Fusing the elementwise chain and injection removes most of the 33.5 MB stream round-trips. With `.cs` cache hints on the dead inputs/outputs the HC module plus injection falls from `1.089 s` to `0.622 s` per step (light profile A/B), and the update from `3.78 s` to `3.33 s` warm. What remains in the family is dominated by the two dense MMQ projections, in particular the `up` Q4_K input-gradient kernel (`163-166 ms`).
- Routed experts with four quant types in one step. All six routed keys run the prepacked MMB bodies. `grouped_mmb_*` totals 481 ms and the AITER factor GEMMs 274 ms. The family is 82 % of the resident bytes and 31.5 % of the update.
- PLE rows at 136 bytes. Same lookup count, more bytes per row. The gather is 0.2 s warm and is hidden by prefetch in a shuffled loop. The dequantization of the gathered rows is 0.08 s over the measured steps.

## Memory

The audit's snapshots, from the accepted report (`memory_before_first_step` is after `gc.collect()` and `empty_cache()`. The allocator is PyTorch's, device is the 124 GiB unified pool):

| Boundary | Allocated | Reserved | Peak allocated | Process RSS |
| --- | ---: | ---: | ---: | ---: |
| After load (PLE on disk) | 10.555 GiB | 12.125 GiB | 11.805 GiB | 4.041 GiB |
| After adapter injection | 10.994 GiB | 12.379 GiB | 11.580 GiB | 4.227 GiB |
| Before first step (after optimizer creation) | 10.999 GiB | 11.039 GiB | 10.999 GiB | 4.622 GiB |
| After the measured steps | 11.886 GiB | 13.645 GiB | 13.394 GiB | 4.707 GiB |
| Final | 11.886 GiB | 13.645 GiB | 13.394 GiB | 5.806 GiB |

The complete-update peak is `13.39 GiB` allocated and `13.64 GiB` reserved (the reserved peak is `13.645 GiB` at the end of the run), against a 124 GiB pool with ~101 GiB available at the end and no process swap. The adapters add 0.439 GiB, matching the rank-4 estimate. The 16 GiB target therefore holds with about 2.6 GiB of headroom. The resident PLE mode (20.27 GiB table) is not available at all, which is why the disk mode is the default and the `caching_allocator_warmup` hooks are load-bearing. The pre-first-step snapshot shows the allocator's peak had reached 12.95 GiB during `autocast_dtype`. The measured update peaks at 13.39 GiB, 28 MB lower than the pre-fusion run because fewer 33.5 MB temporaries are alive at once. The audit's `memory_snapshot` also records the machine's `MemAvailable`, which stays above 100 GiB.

At B4 and B16 the activations scale with the physical batch while the base does not. The delta-rule state grows to 8 and 32 MiB. The Qwen3.8 plan's B4/B16 work is the reference for what has to be re-measured, and this checkpoint is where it is affordable.

## Optional: warm start from the Qwen3.6-35B-A3B adapter

This is verified, measured and entirely optional. The rank-4 adapter at `out_qwen36_35b/checkpoint-17600` matches this checkpoint's surface exactly:

```
qwen3.6 adapter tensors: 660         qwen4 expected adapter tensors: 660
missing: 0    extra: 0    shape mismatches: 0
attention layers: [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]   identical
```

The two checkpoints agree on every quantity that decides an adapter shape (40 blocks, hidden 2048, 16/2 x 256 attention, 16 key heads and 32 value heads at 128, 256 experts top-8, expert and shared intermediate 512, interval 4), the fused gate/up expert pair convention, and the value-axis permutation, which `gdn_value_axis.ValueAxisGeometry.from_config` derives from the same `(16, 2, 128)` geometry.

If it is used, it is a state-dict copy, not a resume: build the Qwen4 surface from `QWEN4_EXP_TARGET_MODULES_PATTERN`, inject with `get_peft_model`, then `set_peft_model_state_dict(model, sd)`. `resume_from_checkpoint` is wrong twice over - the saved `adapter_config.json` carries `target_modules` as a list, which the Qwen4 registration rejects and which would also wrap `index_qk_proj.q_proj`/`k_proj`, and the optimizer state belongs to a previous run against a different base.

Two cautions are part of the record. The base models differ architecturally around every adapted projection: hyper-connection streams instead of a plain pre-norm residual, an extra PLE signal at layer 1, QSA instead of full attention in the ten attention layers, and a different quantization recipe. The transferred factors therefore change the initial function in a way nothing controls, and the value is an A/B measurement (same seed and data, zero-init against transferred), not an assumption.

The more certain use is as a fixture: it is 660 real, nonzero tensors over all 290 wrappers, available before any kernel work lands, so the first-backward and first-update gates become meaningful instead of tautological, the `gdn_stock_checkpoints` round-trip gets exercised at (16, 2, 128), and one forward with and without it localizes any silently unmatched family.

For inference it will not bind: the exported GGUF adapter names `blk.N.attn_qkv`, `attn_gate`, `ssm_beta` and `ssm_alpha`, and this base stores those fused as `attn_qkv_gate` and `ssm_beta_alpha`. The fused-pair export work is required for any adapter trained on this checkpoint anyway, see below.

## Inference export

The fused base changes the export contract. `convert_lora_to_gguf.py` maps `linear_attn.in_proj_qkv` to `blk.N.attn_qkv.weight` and `linear_attn.in_proj_z` to `blk.N.attn_gate.weight`, and neither tensor exists in a fused file. llama.cpp resolves adapters by weight tensor, so those pairs must be exported as one fused pair on `blk.N.attn_qkv_gate.weight` (shared A, B rows `[qkv | gate]`) and `blk.N.ssm_beta_alpha.weight` (B rows `[beta | alpha]`).

llama.cpp's own graph already takes the fused path (`build_qkvz` uses `wqkv_z` when `attn_qkv_gate` is present, and the loader splits the HC and beta/alpha tensors into views), so no llama.cpp change is expected, only an exporter branch and a probe case. The expert families are unaffected: this file stores `ffn_gate_exps` and `ffn_up_exps` separately, so the existing `_split_qwen4_exp_gate_up` treatment applies unchanged.

## Remaining work, in order

- Physical B4 and B16 full updates at this geometry: the kernels accept both batches (all three routed row totals have MMB bodies and dense keys), so this is a load/memory and audit milestone rather than a kernel one. `--batch-size` is restricted to 1 in the audit until then.
- In `~/torch-ggml-ops`: the HC `up` Q4_K input-gradient kernel (`dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch`) is now the largest remaining hyper-connection kernel at ~165 ms for 80 calls (2.05 ms/call in the step against 0.59 ms in its isolated record). Its four 64-column result tiles re-read the 33.5 MB gradient through L2. the `.cs` hints in `hc_mix_bwd` protect that reuse, and a persistent/tile-loop body that reads the activation once per row block, or stream-chunked deployment of the 2048-column slices, is the next lever. That is dense-MMQ work and stays in `~/torch-ggml-ops`.
- Warm start A/B from the Qwen3.6-35B-A3B adapter (zero-init against transferred at the same seed).
- The inference export branch in `convert_lora_to_gguf.py` for the fused `attn_qkv_gate` / `ssm_beta_alpha` pairs.

Do not reopen a standalone kernel without complete-boundary evidence, and do not accept isolated throughput that regresses complete-update time, memory, correctness, layout ownership or model semantics.

## Known limits

- Sequence length 2048 and physical batches 1, 4 and 16 are the whole supported range, as for Qwen3.8.
- The MTP block (`nextn.*`, 0.45 GiB) is dropped at load and is not trained. Its presence is expected and validated, not ignored: `num_nextn_predict_layers = 1` is read from the header and the block is removed before the inventory check.
- The PLE table is 20.27 GiB of Q8_0 and cannot be resident inside 16 GiB. The disk mode is the only supported default. A loop that cannot offer host token ids must leave it off and accept the read cost on the forward.
- IQ2_XS and IQ3_XXS are required by this checkpoint and have no MMQ decode. They run only through the prepacked MMB path, so the routed experts depend on the loader prepack (`mmb_prepack.py`).
- The routed experts cannot move to the file the way the PLE table can: a step reads all 256 experts in full.
- The hyper-connection projections are frozen and quantized, and they stay on the packed path: the MMQ records for `(8192,256)` Q4_K/Q8_0 and `(256,8192)` Q8_0 exist. The fused Function bypasses the leaf `GgufLinear` module calls for those projections and for the 4-row `block_inject_weight` (cached as dense BF16 and fused into `hc_prepare`/`hc_norm_bwd_accum`). Geometries outside the fused predicate (for example Qwen3.8's floating hyper-connections) fall back to the grouped-norm-only module path.
- `in_proj_a`/`in_proj_b` stay on the compiled dequantizer by design.
- The trainer's PLE prefetch runs in the data collator, which the trainer calls just before the step's forward, so the gather overlaps only whatever is still queued (the previous optimizer step). In the smoke run it served all three steps from cache with `0.51 s` of reads total. The light profile's background prefetch shows the floor (`--prefetch` hides the gather under the backward).
- Text only. The vision tower is a separate `mmproj` file and is not loaded.
- The machine's unified memory is the binding constraint for headroom, not for correctness. Nothing in this checkpoint's step needs the pinned-staging workaround the Qwen3.8 load required, but the reader's bounded staging stays part of the measurement environment.
- The Qwen3.6 adapter's warm start is shape-compatible and semantically unproven. It must not be described as a continuation of that run.

## Measurement protocol

- `gguf_mmap_policy="pread"` with bounded pinned staging, no allocator configuration. Same environment as the other two plans.
- Acceptance is the audit's gate set on a real batch, not a single loss value.
- The warm update is the reference. The canonical `--max-steps 1` run gives one warm-up and one traced update. The first update is compile-cache-sensitive and is not a speed result.
- Family attribution uses `~/tmp/test_no_unsloth/qwen4_light_profile.py --profile qwen4_35b`, which now mirrors the trainer's wiring and accepts `--profile {qwen38,qwen4_35b}`, and the audit's Kineto trace for kernel deltas. A driver missing one of the installs measures a different model, so the driver's call list stays in step with the audit's. Its self-time tree is the hook stack each span opened under (an earlier event-window tree read touching siblings as nested and produced negative category times).
- Kernel work is measured at the complete-update boundary as well as in isolation. The isolated screens are `qwen4_gmm_bench.py` for the grouped families, the QSA bench pair, `tune_gdn_fla_v2.py` for the FLA table (screen, round-robin, paired promotion, cross-batch minimax), `~/tmp/test_no_unsloth/bench_final_hc_kernels.py` and `bench_hc_mix_variants.py` for the fused hyper-connection and injection kernels, and `tune_coefficient_prior_gmm.py` only if the AITER prior is refit.
- The AITER tables are exact-prior only: `gmm_config`/`ptgmm_config` raise on an unmeasured key, so the coverage gate is the fail-closed lookup itself (see "### AITER factors").
- The PLE disk mode is measured three ways, as before: the reader paths (`ple_row_probe.py`, `ple_gather_probe.py`), the real lookup pattern (`ple_pattern_probe.py`), and the step itself with and without `--prefetch`. The 35B numbers are in "### PLE on disk" above, from `profiles/light_profile_prefetch.json` and `light_profile_noprefetch.json`.
- The adapter-transfer experiment, if run, is judged by the same complete-update gates plus a controlled A/B against zero-init at the same seed.
- Reports and profiles live under `~/tmp/test_no_unsloth/qwen4_35b/{audit,profiles,bench,logs}/`. Throwaway scripts stay in `~/tmp/test_no_unsloth/`, not in the repository. The route-prior work that precedes the kernel phase lives in `~/tmp/test_no_unsloth/qwen4_35b/prior/` with its own report, capture, fit artifact, convention ablation and kernel-sensitivity table. `capture_qwen4_35b_routes.py`, `fit_qwen4_35b_route_prior.py`, `bench_prior_grouped.py` and `check_model_sanity.py` are the throwaway jobs behind them.
- Kernel optimization and benchmarking consume the fitted law only. The captured routes are fit and validation evidence. They are never a route bank for a timed comparison, a candidate ranking, a benchmark weight, or a tail-sensitivity confirmation. Every timed run materializes its bank from `qwen4-35b-learned` at the exact problem key, records the law identity and the bank seed, and is reproducible without the captures. A tail-sensitive candidate is confirmed with more draws from that law's bank, not with a capture. If the law is found wanting, it is refitted and requalified.
- The two audits share a report schema, phase names and timeline summarisation on purpose: a Qwen3.8 report and a Qwen4-35B-A3B report should diff structurally, with only values moving. Any new gate is added to both, and a gate that only one audit needs is a gate that has not been justified yet.
- The first accepted run is the memory baseline as well as the speed baseline: `memory_snapshot` reports the machine's unified pool next to the allocator's numbers, and the measured peak is 13.39 GiB allocated / 13.64 GiB reserved, so the 16 GiB claim is checked against a measured peak rather than against an estimate.

## Code ownership

- Training: `train_qwen4_35b.py` (new), `train_qwen4_exp.py` (same wiring with the Qwen3.8 profile), `bf16_adapter_trainer.py`, `adamw_8bit_sr.py`.
- Profiles: `qwen4_exp_profiles.py`, imported by both trainers, both audits, the light profile, and every `configure_*`/`require_*` gate, with `test_qwen4_exp_profiles.py`.
- Audit: `audit_qwen4_35b_training_step.py` (mirroring `audit_qwen4_exp_training_step.py`), `qwen4_exp_audit_passes.py` (the ten architecture-owned passes plus `packed_identity`, `audit_gdn_payloads` and the file-tensor reader), `qwen4_exp_profiler.py`, `training_profiler.py`, `training_audit.py`.
- Routed-expert prepack: `mmb_prepack.py` (`MmbPrepackedParameter`, `configure_mmb_prepack`, `require_complete_mmb_prepack`, `audit_mmb_prepacked_banks`, `require_complete_mmb_banks`, `canonical_bank`, `mmb_canonical_identity`, `verify_mmb_unpack_against_file`), `test_mmb_prepack.py`.
- Adapters: `qwen4_exp_lora.py` (pattern unchanged, frozen-MMQ suffix set profile-driven: 1 on Qwen3.8, 162 on 35B), `qwen4_exp_moe_lora.py` (prior selection and the prepacked-bank gate), `fast_lora.py`, `fast_moe_lora.py` (routed base picks MMB from the module flag, grouped MMQ otherwise. `audit_mmb_equivalence` lives in the 35B audit).
- QSA: `qwen4_exp_attention.py`, `qwen4_exp_qsa_attention.py` (head count generalised, launch table selected by geometry), `qwen4_exp_qsa_gluon.py`, `qwen4_exp_qsa_prep.py`. Plans: `plan_qwen4_exp_qsa_forward.md`, `plan_qwen4_exp_qsa_backward.md`.
- GatedDeltaNet: `gdn_core.py` (the head-major core and gated norm), `gdn_fused_prep.py` (preparation and layer wiring), `gdn_tiled_value_heads.py` (the fused-source fix), `gdn_value_axis.py`, `gdn_stock_checkpoints.py`, `fla_tuning.py` (the baseline tables). Plans: `plan_qwen4_exp_gdn_forward.md` and `plan_qwen4_exp_gdn_backward.md`.
- Hyper-connections and norms: `qwen4_exp_hc_fused.py` (Triton kernels, `hc_fused_serves`, `hc_injection_serves`, `_Qwen4HCFunction`, `_Qwen4InjectionFunction`), `qwen4_exp_liger_hc.py` (module forward dispatch, `configure_qwen4_exp_hc_injection`, `require_complete_qwen4_exp_hc_injection`), `qwen4_exp_fused_norms.py`, `test_qwen4_exp_hc_fused.py`, `gdn_core._SAVES_ENABLED` (the checkpoint save flag).
- PLE table: `ple_disk_residency.py` (block geometry from `GGML_BLOCK`), with `test_ple_disk_residency.py`.
- LM head: `qwen4_exp_liger_loss.py`, `packed_liger_loss.py`.
- Routing: `fast_moe_ranking.py` (Qwen4-Exp router geometry from the module, checked against the supported kernel geometries).
- GEMM configuration: `moe_gmm_configs.py` and `~/torch-ggml-ops/tools/aiter_gmm_heuristics.py` (exact-prior tables), `expert_distribution_prior.py` and `~/torch-ggml-ops/bench/workload_prior.py` (the five laws, one family-to-law map), `~/torch-ggml-ops/bench/benchmark.py` (`--expert-prior` required for routed operations). The old inference layer `tools/aiter_gmm_compat.py` is deleted.
- Prior declaration on the training side: `qwen4_exp_lora.register_qwen4_exp_adapters(..., expert_prior=...)` and `qwen4_exp_moe_lora.register_qwen4_exp_moe_lora(..., expert_prior=...)`, both required. The Qwen3.8 trainer and audit pass `qwen3.8-learned`, and `train_qwen4_35b.py` passes `qwen4-35b-learned`.
- Kernels: `~/torch-ggml-ops` - `csrc/mmq_quant_layout.cuh`, `csrc/mmq_core.cuh`, the vendored grid headers, `tools/mmq_hip_deployment.py`, `tools/mmq_hip_grouped_pair_*.py`, `tools/mmq_hip_grouped_*.py`, `tools/configs/hip_deployment.json`, `tools/mmq_deployment_bundle.py`, `tests/test_mmq_hip_deployment.py`. `docs/kernel_bundle.md` there documents the contract.
- Checkpoint bindings: `~/transformers/src/transformers/integrations/gguf/` (`gguf_conversion_mapping.py`, `gguf_config_mapping.py`, `reader.py`, `dequant.py`, `moe.py`, `modules.py`) and `~/transformers/src/transformers/models/qwen4_exp/`. This project does not patch installed PEFT or Transformers classes.
- Inference export: `~/llama.cpp/convert_lora_to_gguf.py` (fused `attn_qkv_gate` and `ssm_beta_alpha` pairs), with the probe driver `~/tmp/test_no_unsloth/lora_probe.py` and `lora_probe_ppl.sh`.
