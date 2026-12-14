# Qwen4-35B-A3B LoRA training plan for gfx1151

## Result

One complete rank-4 LoRA update on `Qwen4ExpForCausalLM` from the split GGUF checkpoint `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` plus `Qwen4-35B-A3B-engram-Q8_0.gguf_file` is the unit this plan validates: batch 1, sequence length 2048, the complete model on `cuda:0`, per-decoder-layer non-reentrant gradient checkpointing, and the PLE table on disk.

This is a third checkpoint of the `qwen4exp` architecture, not a resumption of Qwen3.8-Flash-Next. It is 5.8x smaller in resident bytes (10.597 GiB against 61.85 GiB with the PLE on disk) and 2.3x cheaper in expert FLOPs per token, so it is the checkpoint that can be trained inside the 16 GiB goal this repository already demonstrated for Qwen3.6-35B-A3B. `train_qwen4_exp.py` and its audit stay dedicated to Qwen3.8-Flash-Next. `train_qwen4_35b.py` is a second entry point over the same wiring.

The checkpoint loads today. It cannot take a training step yet, for one reason: every inventory gate in the wiring is calibrated for Qwen3.8-Flash-Next (48 layers, 12 QSA layers, 24 query heads, 2560 hidden, 512 experts top-10, a 10240-wide hyper-connection stream, an IQ4_NL PLE table, a Q5_K LM head at k=2560).

The kernels are not the blocker: routed experts are deployed as prepacked MMB kernels, which beat canonical MMQ by `1.38-1.87x` and predecoded BF16 AITER GMM by `1.55-3.86x` at these shapes, covering all six `(operation, quant_type)` combinations this checkpoint needs - gate/up pair `IQ2_XXS` / `IQ2_XS` / `IQ2_S` at `2 x (R,512,2048)` and down `IQ2_S` / `IQ2_XS` / `IQ3_XXS` at `(R,2048,512)` - at `R = 16384 / 65536 / 262144` in both directions, 36 exact keys. IQ2_XS and IQ3_XXS have no MMQ decode at all, so MMB is the only path that runs the 32 layers those types cover. Dense ordinary projections, the k=2048 LM head and the quantized hyper-connection projections are deployed as MMQ.

The value axis is settled. The fused sources this file uses (`attn_qkv_gate`, `ssm_beta_alpha`) carried their value-head reorder inside a `Split.post_ops`, which the tiled-value-head loader patch did not strip, so the projections arrived in grouped order while the recurrent core, `conv1d`, `A_log`, `dt_bias` and `ssm_out` stayed tiled and the GatedDeltaNet would have computed the wrong head pairing without raising. The patch now strips `post_ops` of both classes behind a per-entry count gate, and the loaded payloads match the file slices. `### Fused source tensors and the tiled value axis` records the shape of the fix.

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
- accepted report/profile/trace: `~/tmp/test_no_unsloth/qwen4_35b/audit/accepted/qwen4_35b_final_report.json` and its two siblings. There is no accepted number yet. The first passing warm-cache run establishes it and is copied there.
- warm validation, light profiles, launch screens: `~/tmp/test_no_unsloth/qwen4_35b/{audit/validation,profiles,bench}/`.

### What the new audit shares, and how

Nine of the existing audit's passes are architecture-owned, not checkpoint-owned: they take `(model, config, sequence_length)`, compare a patched forward against the kept reference, and read their expectations from the wiring modules. Copying them into the new file would duplicate the places where a correctness fix has to be applied twice, so they move into a new `qwen4_exp_audit_passes.py` that both audits import:

| Pass | What it proves | What has to become an argument |
| --- | --- | --- |
| `audit_ple_table` | one PLE site at layer 1, table shape and quant type, frozen, identity stable | rows, dim, quant type, site index, n-gram size, heads per n-gram |
| `audit_qsa_indexer` | the ten indexers exist with 4/1/128 heads, ratio 4, budget 2048, `block_topk` 512 | layer count |
| `audit_qsa_indexer_skip` | the short-circuit mask equals the causal-plus-padding mask, all-visible and right-padded | layer count |
| `audit_qsa_attention_equivalence` | patched QSA against the model's own forward on real activations | none (geometry from the module) |
| `audit_fused_norm_equivalence` | Liger, FLA and the project grouped kernel against an fp64 truth | the 40/3/81/30 inventory |
| `audit_hc_norm_equivalence` | the fused grouped norm forward and `dX` against the same truth | the 81-site inventory, group width |
| `audit_autocast_dtypes` | every activation and cotangent is BF16 under the trainer's own `torch.autocast` | none |
| `attach_ranking_value_check` | router selection weights within tolerance of `torch.topk`, every id difference a tied-expert exchange | expert count, top-k, layer count |
| `audit_adapter_injection` | the wrapper and tensor inventory, and that nothing forbidden carries an adapter | the profile's counts |

That refactor is itself gated: the Qwen3.8 canonical audit command is re-run after the move and its report diffed against `audit/accepted/qwen4_final_report.json`, and any difference beyond process identity, timings and the payload samples is a failure of the refactor. If that diff cannot be made clean, the new audit falls back to copying the passes and the duplication is accepted deliberately rather than by accident.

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

The 140 are 30 `attn_qkv_gate` + 30 `ssm_beta_alpha` + 40 `hc_attn_down_inject` + 40 `hc_ffn_down_inject`. The two hyper-connection fusions are on all 40 layers, the other two only on the 30 recurrent ones. A gate that compares the parameter count to the file's tensor count would fail on a correct load, and one that compares it to a constant would stop catching a lost split, so the gate has to derive both and require their difference to be exactly the number of packed multi-target sources the mapping matched.

### Audit gates and expected values

Every row is re-derived by the audit and fails closed on a mismatch. Values are from the loaded checkpoint (measured) unless marked pending.

| Gate | Expected on this checkpoint |
| --- | --- |
| load inventory | 882 file tensors, 1022 parameters, 1025 state tensors, 675 packed parameters, 32,980,037,632 packed bytes, packed type histogram `{Q8_0: 233, Q4_K: 110, Q6_K: 70, IQ2_XXS: 48, IQ2_XS: 40, IQ2_S: 24, IQ3_XXS: 8, Q5_K: 1, IQ4_NL: 1}`, 615 linear instances, 10 indexer linears, 2 embeddings, 40 expert modules, 40 decoder layers |
| all tensors on `cuda:0`, no missing, unexpected or mismatched keys | exact |
| PLE | one site at layer 1, `[160003584, 128]` Q8_0, `requires_grad=False`, payload identity stable across the update |
| PLE on disk | 1 table patched, 0 skipped, the parameter holds no payload, geometry from the header, sampled `sha256` equal to the resident run's |
| QSA | 10 layers at indices 3, 7, ..., 39, budget 2048, compress ratio 4, `block_topk == max_complete_blocks == 512`, selection exhaustive at 2048 |
| router | 40 patched, 81,920 rows checked (2048 tokens x 40 layers), 0 selections below the kth score, selected weights within `1.5e-5` relative RMSE of the model's own `torch.topk`, every id difference a tied-expert exchange |
| adapters | 250 ordinary + 40 expert wrappers, 660 BF16 tensors, 235,479,040 parameters, 250 native-MMQ ordinary wrappers, 0 generic ones, 0 packed trainable |
| GatedDeltaNet value-head convention | the value reorders dropped from the mapping (8 top-level plus the fused `Split.post_ops`, exact count fixed by the loader fix), 30 layers taking the tiled broadcast, 0 modules with an input permutation |
| GatedDeltaNet kernel replacement | `gdn_core.py` replaces FLA's whole chunk rule (prep + WY solve + state recurrence + `dq/dk/dg/db` + gated norm) with a head-major, native-tiled implementation, `4.95x`-`6.38x` over FLA's tuned table across the six shapes. `gdn_bwd_dhu` and `gdn_wu_recompute` are deleted as superseded. `docs/plan_qwen4_exp_gdn_forward.md` and `docs/plan_qwen4_exp_gdn_backward.md` carry the design, the optimization log and the remaining headroom |
| FLA autotune table | the new 32-value-head table preloaded, and the step applied a non-zero number of its entries |
| frozen packed MMQ | 0 modules, and the gate has to accept an empty inventory |
| LM head | packed loss installed, head is Q5_K (ggml type 13) with `in_features == 2048` |
| checkpointing | 40/40 layers, non-reentrant, `use_cache=False`, router logits and auxiliary loss off |
| autocast activation dtype | one forward and one backward under the trainer's `torch.autocast`, every activation and cotangent BF16 except the router gate |
| first backward | 330 LoRA-A tensors exactly zero, every LoRA-B family nonzero |
| first update | 330/330 LoRA-B tensors changed |
| second backward | no missing, nonfinite or zero gradients |
| packed payload identity | one parameter of each of the nine packed types unchanged across the update. The 120 routed expert banks compared after `unpack_mmb_weight`, because they hold the prepacked permutation |
| MMB prepacked routed banks | 120 expert banks (40 gate, 40 up, 40 down) hold prepacked bytes, `bytes_per_expert` equal to the canonical payload size of their type, 0 canonical banks retained |
| loss output | no logits tensor and no router auxiliary loss in the training output |

The five forwards the Qwen3.8 audit runs as separate passes stay separate here for the same reason: they are the only gates that execute the patched model rather than reading metadata, and their timings are the first evidence about this geometry. Their expected timings are unknown until the first run and are recorded then, not assumed from the larger model.

## Current state

| Area | State |
| --- | --- |
| Checkpoint load (backbone + engram, MTP block dropped, fused tensors split, 1022 parameters) | Complete and measured |
| Tokenizer and dataset reuse | Complete: identical vocabulary, identical id map, dataset reusable |
| Geometry profile for a second `qwen4exp` checkpoint | Missing. Every constant is Qwen3.8-specific |
| Tiled value heads with fused source tensors | Broken silently. `Split.post_ops` reorders are not stripped |
| PLE table on disk | Blocked: the reader requires IQ4_NL, this table is Q8_0 |
| Routed experts: IQ2_XXS gate/up pair at 512x2048 | Deployed as MMB prepacked, forward and input gradient (`grouped_mmb_pair_iq2_xxs.md`) |
| Routed experts: IQ2_XS, IQ3_XXS | Deployed as MMB prepacked. Neither type has an MMQ decode, so MMB is the only path |
| Routed experts: IQ2_S gate/up pair and down | Deployed as MMB prepacked, and also as MMQ at the same three row counts (inherited from Qwen3.6-35B-A3B) |
| Dense MMQ for Q6_K at k=2048 and k=4096, Q8_0 at 512x2048/2048x512/8192x256/256x8192, Q4_K at 8192x256 | Deployed |
| Packed LM head at k=2048 | Deployed: Q5_K head bodies with contraction slices 4 / 40 / 80 |
| Hyper-connection projections (now quantized) | Deployed as MMQ and kept on the packed path: `(m,8192,256)` Q4_K and Q8_0 `up`, `(m,256,8192)` Q8_0 `down` |
| MMB prepack in the loader | Missing: the routed banks still load in the canonical block layout |
| Route prior | `qwen4-35b-learned` fitted, installed in both samplers and both AITER tables, and declared explicitly by the routed path. The prior is never inferred from a type or a shape |
| AITER gmm/ptgmm entries | 54 exact keys measured (36 GMM, 18 PTGMM): 44 confirmed promotions over the `qwen-learned` seeds, median `1.087x`, largest `1.407x` |
| FLA autotune table | Done: `_GDN_CONFIGS_32_VALUE_HEADS`, 16 entries, shared with Qwen3.6-35B-A3B (identical keys and 15/16 identical winners). The old 48-value-head table was rebuilt too: its entries no longer matched fla 0.6.1. Gate: 0 missing keys at B1/B4/B16 for all three families |
| QSA launch tables | Keyed at 24 query heads. Re-screen at 16 |
| Audit | New `audit_qwen4_35b_training_step.py` specified above. Architecture-owned passes shared, not copied |
| Warm start from the Qwen3.6-35B-A3B adapter | Verified tensor-for-tensor compatible. Optional experiment |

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

Types present that `torch-ggml-ops` already decodes: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ2_S, IQ2_XXS. Types that it does not: IQ2_XS (ggml id 17), IQ3_XXS (ggml id 18). `Q2_0`, the type the Qwen3.8 plan added for its own checkpoint, is entirely absent here, and so is every `Q2_0` deployment.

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

One change of consequence: `ple.key_proj` is BF16 in this file, not packed. The frozen packed-projection patch therefore has nothing to install (`EXPECTED_FROZEN_MMQ` becomes 0) and its module-level gate has to accept an empty inventory instead of failing on it.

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
| frozen packed MMQ patch | installed, expects 1 module | skipped. The profile records 0 |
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

Everything else in `main()` is the same sequence of calls in the same order, with the profile passed where a module needs to know which checkpoint it serves: `configure_compiled_gguf_dequantize`, `configure_stock_checkpoint_layout`, `configure_tiled_value_heads`, `configure_fused_preparation(model)` (the head-major GatedDeltaNet layer), `configure_ple_disk_residency(checkpoint=..., enabled=...)`, `from_pretrained`, `require_ple_disk_residency`, `configure_fast_moe_ranking`, `configure_qwen4_exp_fused_norms`, `configure_qwen4_exp_hc_norm`, `configure_qwen4_exp_qsa_attention`, the `LoraConfig`, `register_qwen4_exp_adapters(lora_config, model, expert_prior="qwen4-35b-learned")`, `get_peft_model`, `apply_qwen4_exp_liger_fused_linear_cross_entropy`, then `BF16AdapterTrainer`.

### One profile, two checkpoints

A new `qwen4_exp_profiles.py` holds one frozen dataclass. Geometry that can be read off the model or its config is read there and never duplicated: hidden size, hyper-connection count and low rank, query/KV heads and head dim, layer count, QSA layer indices, expert count, top-k, expert and shared-expert intermediate sizes, PLE head dim and site. The profile carries only what cannot be derived - the expected inventories and the per-checkpoint decisions:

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
| frozen packed MMQ projections | 1 | 0 |
| PLE table quant type | IQ4_NL, 90 B rows | Q8_0, 136 B rows |
| state tensors / packed parameters | 1227 / 448 | 1025 / 675 |
| expert prior | `qwen3.8-learned` | `qwen4-35b-learned` |

Every `configure_*` and `require_*` function gains `profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT`. That default is what keeps `train_qwen4_exp.py` and its accepted audit reports byte-identical: the Qwen3.8 path calls the same code with the same numbers, and the new checkpoint calls it with a different profile rather than a copy of the module.

What does not become a profile field: launch configurations. Kernel launch tables stay in their own modules and are selected by the geometry they were measured at, so a checkpoint with a geometry that was never screened falls back to a conservative launch and the audit reports it, rather than silently reusing a table tuned for something else.

## Loader and PLE changes

### Fused source tensors and the tiled value axis

The tiled value axis itself is shared with Qwen3.6-35B-A3B. Its machinery, gates and measured counters are in `plan_qwen3.5.md` and `plan_qwen4_exp.md`. What is specific to this file is that its value-axis sources are fused: `attn_qkv_gate` (`in_proj_qkv` and `in_proj_z` as one tensor), `ssm_beta_alpha` (`in_proj_a` and `in_proj_b`), and the `hc_*_down_inject` splits come out of `~/transformers/src/transformers/integrations/gguf/gguf_conversion_mapping.py` with their reorder inside a `Split.post_ops` rather than at the top level, which `gdn_tiled_value_heads._strip_value_reorders` did not walk.

The fix strips `post_ops` entries of the same two classes and replaces the old "8 dropped" gate with a per-entry expectation that distinguishes top-level reorders from nested ones, so a future mapping change fails closed instead of silently reordering. The audit's payload check confirms that `in_proj_qkv`, `in_proj_z`, `in_proj_a` and `in_proj_b` match their file slices, that `out_proj` keeps `input_permutation = None`, and that all 30 GatedDeltaNet layers take the tiled broadcast.

### PLE table on disk with Q8_0 rows

`ple_disk_residency.PleTableGeometry` hardcodes ggml type 20 (IQ4_NL, 32 values in 18 bytes). The reader, the hooks, the n-gram arithmetic and the prefetch are all index-generic. Only the block geometry is not. It must take `(block_values, block_bytes)` from `transformers.integrations.gguf.dequant.GGML_BLOCK` for the type the file stores, which makes this table 136-byte rows of 128 values and leaves the IQ4_NL file unchanged. Everything downstream keys off `geometry.row_bytes`.

Consequences to keep in the plan's numbers: 32,768 lookups per step at B1, ~136 bytes of payload per row, ~130 MB of 4 KiB pages read per step, ~1.5x the bytes of the IQ4_NL table. The prefetch remains the only thing that keeps that off the forward's critical path.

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

MMB bodies read a prepacked bank of shape `[256, bytes_per_expert]`, not the canonical GGUF block layout. The conversion is `torch_ggml_ops.prepack_mmb_weight`, a pure byte permutation over the 16-row tile structure, so the prepacked bank is exactly the canonical payload's size and prepacking never increases steady-state memory. The loader has to:
- prepack each expert bank once, at load, and assign the result over the module's weight (`weight.data = prepacked`) so the canonical buffer is released before the next tensor is read.
- do it per tensor, which caps the transient at one bank's canonical plus prepacked copy. The largest here is the IQ3_XXS down bank at 98 MiB against the 10.45 GiB resident set.
- never prepack a non-expert weight, and never inside a step: a per-step permutation would cost more than the kernel saves.

`unpack_mmb_weight` restores the canonical layout, which is what the payload-identity gate and any state-dict export need, because a prepacked bank is not a GGUF layout. `sd-scripts` performs the same shape of conversion for feather-ops' prepacked int8 kernels with a `load_state_dict` post hook that rewrites one weight at a time, and that is the pattern to copy: a post-load pass that prepacks and drops.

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

The quantized hyper-connection projections stay on the packed path rather than the generic dequantize-then-multiply fallback, which is why the 8192x256 and 256x8192 keys exist in two types each. The 4-row `block_inject_weight` tail stays generic, which is what the loader's split of `hc_*_down_inject` leaves it as. Measured rows, resources and the screens behind each body are in the per-type records under `~/torch-ggml-ops/docs/experiment_hip/`.

### Packed LM head at k=2048

`qwen4_exp_liger_loss` validates the head against a hidden size that must come from the head's own `in_features` (2048 here). The head is `Q5_K (248320,2048)` and is deployed: `dense_fwd_q5_k_k2048_j64_full` for the 64-row chunk and `dense_fwd_q5_k_k2048_j128_full_staged` at 128 and 256 rows, with the input gradient split into 4, 40 and 80 contraction slices (`dense_bwd_q5_k_pipesplit_m{64,128,256}_s{4,40,80}_k2048`). Qwen3.6's head is the same geometry with Q6_K, so this is the Q5_K counterpart of an existing mechanism rather than a new one.

### AITER factors

The routed family needs a prior before any launch can be selected, so this was settled first, with data and with the project's recorded fitting procedure. The full record is `~/tmp/test_no_unsloth/qwen4_35b/prior/qwen4_35b_prior_report.md`. The summary is:
- The previous laws were fitted with `fit_model_level_route_prior_v2.py` plus a per-model instantiation. That procedure was recovered from the session transcripts (`mine_sessions.py`, and the recovered scripts under `qwen4_35b/prior/session_mine/`), because it was never committed. Its conventions are: curve TV in probability space, `shift` fitted on the B16 aggregate only, the head multiplier from the per-profile head ratio at B16 clipped to [1,2], per-size equal regression weights (`1/count(group_size)`), and residuals as a clipped Student-t fitted to a 20,000-draw weighted bootstrap with the clip at the 0.5/99.5 quantiles.
- The capture repeats the Qwen3.8 protocol exactly (`dataset.shuffle(19260817)`, samples 0..15, the collator's mask), giving 640 B1 profiles plus 160 B4 and 40 B16 aggregates over the 40 layers. The model was cross-checked against llama.cpp on the same text first (PPL 19.66 there against 22.9/19.5/29.0 per-row here), because this checkpoint's routing is the most concentrated of the four families: 87 % of tokens select the busiest expert, 163 active experts, 22 effective experts at B1.
- The conventions were then crossed and scored rather than inherited: 16 cells over (shift fit set) x (head-multiplier method) x (regression weights) x (residual law), each scored by the kernel-unit error of its bank and by the prior-predictive KS. The recorded v2 conventions win (0.0144 kernel error against 0.0187-0.1139 for the alternatives. The sole better cell differs only in the residual clip by 0.0005, inside the noise floor). The same crossing measures why the predecessor v1 family (full 256-rank support, no head multiplier) was superseded: 0.1290, nine times worse, because it predicts 256 active experts against 163/201/222 observed. And the Qwen3.8 alpha-residual calibration does not transfer: on this checkpoint the factor 1.0 is best on both metrics, so none is applied.
- The other laws were reviewed too, not only Qwen3.8's: `qwen-learned` and `deepseek-learned` come from the same recovered v2 `main()` (qwen pooled two states, base and checkpoint-7400), so today's fit is consistent with them by construction. Two things in the historical record are deliberately not copied: the v2 artifact's `deepseek_hash` component is a captured ranked-profile bootstrap (the deployed hash law is the separate parametric formula, which is the correct artifact), and the v2 artifact's model declaration blends hash 3/43 with learned 40/43, which the current policy forbids in one timed family. This checkpoint has no hash router, so neither applies.
- The refit with those conventions gives `qwen4-35b-learned`: `shift 15.4902`, `head 1.0607`, support `0.5732/0.5661`, skew `1.0193/-0.0228/-0.2144`, residuals near-Gaussian, no dispersion calibration (the scan rejected it on measured KS and width). Multiply work matches the captures to 0.6 %, the tail to 4 %, the head to 2-4 %. Median rank-curve TV 0.068/0.069/0.072 against Qwen3.8's 0.060 and Qwen's 0.065. Held-out KS 0.114-0.158, the best of the four laws.
- Installed. The law is in `~/torch-ggml-ops/bench/workload_prior.py` and `~/test_no_unsloth/expert_distribution_prior.py` (bitwise identical, verified over five laws, three token counts and three seeds), the AITER tables have no entry under it yet, and the routed path declares it at registration. The prior is no longer inferred from a quantization type: `tools/aiter_gmm_compat.py` is deleted and every interface takes `expert_prior` explicitly, because `qwen` and `qwen4-35b` are 256-expert top-8 families with the same hidden size, the same expert intermediate and the same `IQ2_S` experts. The exact key list this checkpoint asks for was recorded from the routed path itself (`probe_aiter_keys.py`: eight GMM shapes and four PTGMM shapes per row count, `(4,1024,T)` being the fused gate/up factor of the 512-intermediate model), and it is the campaign's target list.
- The fitted law is adopted, and it is the law the kernel work uses. On the deployed IQ2_S grouped families at this checkpoint's exact expert shapes its bank measures within 2.3 % of the captured bank everywhere, while `qwen-learned` is within 3.5 % at B4 and 2.3 % at B16 but 7 % low at B1, because its routing is less concentrated. `qwen3.8-learned` is structurally inapplicable (`experts = 512`, `top_k = 10`).
- Adopting it costs a new AITER inventory: the table is keyed by prior, so 54 exact keys (36 GMM, 18 PTGMM) needed measuring. They are measured and installed. The `qwen-learned` winners are the seeds, and the geometry and row counts are identical, so this is a scheduled campaign rather than a risk. `qwen-learned` stays the fallback for the first kernel round if that campaign has not run yet, since a paired candidate-versus-parent comparison is insensitive to a shared bank bias.

The captured data is fit evidence, not a benchmark input. The policy splits the two: the fitting job may read captures, while benchmark and tuning tooling consume only the law and the exact problem metadata. No candidate is ranked, selected or confirmed on a captured bank. A tail-sensitive candidate is confirmed with more draws from the law's own bank. The audit records the law identity and the bank seed so a report is reproducible without the captures, and a law that turns out to be wrong is refitted and requalified rather than propped up with a capture.

The gate is that the step asks for keys that exist: the audit must record every `(prior, rows, K, N, transposed)` and `(prior, rows, K, N)` the step requested and fail if any entry came from a default rather than the table.

### FLA autotune table

This checkpoint has 16 key heads, 32 value heads, head dim 128, conv 4 and chunk 64 - the same GatedDeltaNet geometry as Qwen3.6-35B-A3B. The FLA autotune table keyed on that geometry (`_GDN_CONFIGS_32_VALUE_HEADS`, installed by `configure_qwen4_35b_fla()`) is no longer installed on the training path, because `gdn_core.py` replaces the whole chunk rule and no `Autotuner` call from this layer is left to key. It stays as the comparison baseline for this geometry.

The pass also found that the pre-existing 48-value-head table (Qwen3.8-Flash-Next) was dead: fla 0.6.1 changed the autotune keys of most GDN kernels, so 10 of the 12 keys a step asks for had no entry and only the cumsum entries still applied. Both tables were rebuilt against the installed release, and `~/tmp/test_no_unsloth/check_fla_table.py` is the gate that reports asked-versus-answered keys per family and batch (currently 0 missing). The protocol, the per-batch trade-off of the single-entry choice and the full result are in `docs/fla_autotune_table_tuning.md`.

## What is new at these shapes and worth measuring

The families are the ones the Qwen3.8 plan already profiles. What changes is that three of them are at shapes no round has measured.
- QSA attention at 16 query heads. The kernels are head-count parametric but the launch tables were screened at 24 heads and a group of 12. A group of 8 changes how many query heads share a K/V tile, and the 4096-wide output changes the `o_proj` input copy. Re-screen forward and backward at B1/B4/B16 with `~/tmp/test_no_unsloth/bench_qsa_forward.py` and `bench_qsa_backward.py`, then through `profile_qsa_attention_wiring.py`. The dQ `num_stages` regression the Qwen3.8 plan carries is re-decided here rather than inherited.
- Hyper-connections at stream 8192 with a 2048-wide group. The group is now a power of two, so the fused norm kernel can drop the 4096-wide masked tile for an unmasked 2048 one. That is cheaper than the kernel it replaces rather than a straight port. The two projections are now packed (Q8_0 down, Q4_K up) instead of BF16, which changes the path, not just the size: the family's 26.8 GFLOP per application at 2560 hidden becomes 17.2 GFLOP at 2048, but it currently runs on the generic dequantize path.
- Routed experts with three quant types in one step. The pair forward still launches twice because no fused HIP body exists for the new types, the recomputation replays the whole forward, and the AITER factors are 20 % cheaper because the routed rows are 20 % fewer. This family is 82 % of the resident bytes and will remain the largest single block.
- PLE rows at 136 bytes. Same lookup count, more bytes per row. The prefetch is still what pays for it.

## Memory

Measured from the checkpoint, and derived for the adapters:

| Boundary | Allocated |
| --- | ---: |
| Packed model, PLE on disk (MTP block excluded) | 10.597 GiB |
| of which packed parameters (675) | 10.449 GiB |
| of which floating tensors (routers, gates, indexer halves, PLE projections, norms, scalars) | 0.152 GiB |
| Rank-4 adapters, BF16 | 0.439 GiB |
| Adapter gradients, BF16 | 0.439 GiB |
| AdamW8bitSR state (two 1-byte states plus absmax) | ~0.45 GiB |
| Packed-loss logits chunk `[256, 248320]` fp32 | 0.25 GiB |
| Transient activations and workspaces | ~0.5 GiB |
| Estimated complete-update peak | ~12.7 GiB |

The calibration is the Qwen3.6-35B-A3B run, which loaded 13.281 GiB and peaked at 15.078 GiB with the same adapter state and geometry of transients. This checkpoint's base is 2.7 GiB smaller, so the 16 GiB claim has roughly 2.5-3 GiB of headroom, and the resident PLE mode is not available at all (20.27 GiB of table), which is why the disk mode is the default here and the `caching_allocator_warmup` hooks are load-bearing.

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

- Profile and constants. `qwen4_exp_profiles.py`, the `profile=` parameter on every `configure_*`/`require_*`, the QSA/indexer/norm/HC/loss/router constants, and the `EXPECTED_FROZEN_MMQ = 0` acceptance. This is what makes `train_qwen4_35b.py` importable and patchable, and it gives the audit a loadable model.
- PLE on disk for Q8_0. One geometry generalisation plus its tests, and then the step's I/O is measured rather than assumed.
- The loader prepack. The kernels are done for both the routed and the dense paths. What is left is a post-load pass that prepacks the routed expert banks and releases the canonical buffers, the gate that unpacks and compares them, and one measurement of the step before and after to confirm that resident memory and the update time do not move. See "Prepacking at load".
- Tuning at the new shapes. The QSA launches at 16 heads (the kernels are head-count parametric, but the tables were screened at 24 heads over a group of 12), and the AITER key-coverage gate that records every key the step asks and whether the table answered it. The `qwen4-35b-learned` AITER campaign and the 32-value-head FLA table are done, and so is the dispatch fix (inference layer deleted, prior a required argument). Nothing here changes an algorithm.
- Audit. `audit_qwen4_35b_training_step.py` as a mirror of the Qwen3.8 audit with this checkpoint's constants and gate table, plus the `qwen4_exp_audit_passes.py` extraction both audits import. The extraction lands first, because it touches the accepted Qwen3.8 instrument, and its acceptance is a clean diff of that audit's report against `audit/accepted/qwen4_final_report.json`. Then the new audit runs, and its first warm-cache pass becomes the accepted baseline.
- Then the Qwen3.8 plan's own open items at this geometry: physical B4 and B16 full updates, the hyper-connection elementwise chain, and the residual-stream injection arithmetic.

Do not reopen a standalone kernel without complete-boundary evidence, and do not accept isolated throughput that regresses complete-update time, memory, correctness, layout ownership or model semantics.

## Known limits

- Sequence length 2048 and physical batches 1, 4 and 16 are the whole supported range, as for Qwen3.8.
- The MTP block (`nextn.*`, 0.45 GiB) is dropped at load and is not trained. Its presence is expected and validated, not ignored: `num_nextn_predict_layers = 1` is read from the header and the block is removed before the inventory check.
- The PLE table is 20.27 GiB of Q8_0 and cannot be resident inside 16 GiB. The disk mode is the only supported default. A loop that cannot offer host token ids must leave it off and accept the read cost on the forward.
- IQ2_XS and IQ3_XXS are required by this checkpoint and have no MMQ decode. They run only through the prepacked MMB path, which is why the routed experts depend on the loader prepack rather than on a kernel that still has to be written.
- The routed experts cannot move to the file the way the PLE table can: a step reads all 256 experts in full.
- The hyper-connection projections are frozen and quantized, and they stay on the packed path: the MMQ records for `(8192,256)` Q4_K/Q8_0 and `(256,8192)` Q8_0 exist, and the 4-row inject tail is the only part on the generic path.
- `in_proj_a`/`in_proj_b` stay on the compiled dequantizer by design.
- Text only. The vision tower is a separate `mmproj` file and is not loaded.
- The machine's unified memory is the binding constraint for headroom, not for correctness. Nothing in this checkpoint's step needs the pinned-staging workaround the Qwen3.8 load required, but the reader's bounded staging stays part of the measurement environment.
- The Qwen3.6 adapter's warm start is shape-compatible and semantically unproven. It must not be described as a continuation of that run.

## Measurement protocol

- `gguf_mmap_policy="pread"` with bounded pinned staging, no allocator configuration. Same environment as the other two plans.
- Acceptance is the audit's gate set on a real batch, not a single loss value.
- The warm update is the reference. The canonical `--max-steps 1` run gives one warm-up and one traced update. The first update is compile-cache-sensitive and is not a speed result.
- Family attribution uses `~/tmp/test_no_unsloth/qwen4_light_profile.py`, which must gain the same profile parameter as the trainer, and the audit's Kineto trace for kernel deltas. A driver missing one of the installs measures a different model, so the driver's call list stays in step with the audit's.
- Kernel work is measured at the complete-update boundary as well as in isolation. The isolated screens are `qwen4_gmm_bench.py` for the grouped families, the QSA bench pair, `tune_gdn_fla_v2.py` for the FLA table (screen, round-robin, paired promotion, cross-batch minimax), and `tune_coefficient_prior_gmm.py` only if the AITER prior is refit.
- The AITER key-coverage gate records every key the step asked for and its source, so an entry that fell back to a seed default is visible in the report.
- The PLE disk mode is measured three ways, as before: the reader paths (`ple_row_probe.py`, `ple_gather_probe.py`), the real lookup pattern (`ple_pattern_probe.py`), and the step itself with and without `--prefetch`.
- The adapter-transfer experiment, if run, is judged by the same complete-update gates plus a controlled A/B against zero-init at the same seed.
- Reports and profiles live under `~/tmp/test_no_unsloth/qwen4_35b/{audit,profiles,bench,logs}/`. Throwaway scripts stay in `~/tmp/test_no_unsloth/`, not in the repository. The route-prior work that precedes the kernel phase lives in `~/tmp/test_no_unsloth/qwen4_35b/prior/` with its own report, capture, fit artifact, convention ablation and kernel-sensitivity table. `capture_qwen4_35b_routes.py`, `fit_qwen4_35b_route_prior.py`, `bench_prior_grouped.py` and `check_model_sanity.py` are the throwaway jobs behind them.
- Kernel optimization and benchmarking consume the fitted law only. The captured routes are fit and validation evidence. They are never a route bank for a timed comparison, a candidate ranking, a benchmark weight, or a tail-sensitivity confirmation. Every timed run materializes its bank from `qwen4-35b-learned` at the exact problem key, records the law identity and the bank seed, and is reproducible without the captures. A tail-sensitive candidate is confirmed with more draws from that law's bank, not with a capture. If the law is found wanting, it is refitted and requalified.
- The two audits share a report schema, phase names and timeline summarisation on purpose: a Qwen3.8 report and a Qwen4-35B-A3B report should diff structurally, with only values moving. Any new gate is added to both, and a gate that only one audit needs is a gate that has not been justified yet.
- The first accepted run is the memory baseline as well as the speed baseline: `memory_snapshot` reports the machine's unified pool next to the allocator's numbers, and the peak here is expected around 12.7 GiB, so the 16 GiB claim is checked against a measured peak rather than against the estimate in this document.

## Code ownership

- Training: `train_qwen4_35b.py` (new), `train_qwen4_exp.py` (unchanged behaviour), `bf16_adapter_trainer.py`, `adamw_8bit_sr.py`.
- Profiles: `qwen4_exp_profiles.py` (new), imported by both trainers, both audits, the light profile, and every `require_*` gate.
- Audit: `audit_qwen4_35b_training_step.py` (new, mirroring `audit_qwen4_exp_training_step.py`), `qwen4_exp_audit_passes.py` (new, the nine architecture-owned passes both audits import), `qwen4_exp_profiler.py`, `training_profiler.py`, `training_audit.py`.
- Adapters: `qwen4_exp_lora.py` (pattern unchanged, gates profile-driven), `qwen4_exp_moe_lora.py` (prior selection), `fast_lora.py`, `fast_moe_lora.py` (shared, unchanged).
- QSA: `qwen4_exp_attention.py`, `qwen4_exp_qsa_attention.py` (head count generalised, launch table selected by geometry), `qwen4_exp_qsa_gluon.py`. Plans: `plan_qwen4_exp_qsa_forward.md`, `plan_qwen4_exp_qsa_backward.md`, `plan_qwen4_exp_qsa_kv_owner_rewrite.md`.
- GatedDeltaNet: `gdn_core.py` (the head-major core and gated norm), `gdn_fused_prep.py` (preparation and layer wiring), `gdn_tiled_value_heads.py` (the fused-source fix), `gdn_value_axis.py`, `gdn_stock_checkpoints.py`, `fla_tuning.py` (the baseline tables). Plans: `plan_qwen4_exp_gdn_forward.md` and `plan_qwen4_exp_gdn_backward.md`.
- Hyper-connections and norms: `qwen4_exp_liger_hc.py`, `qwen4_exp_fused_norms.py`.
- PLE table: `ple_disk_residency.py` (block geometry from `GGML_BLOCK`), with `test_ple_disk_residency.py`.
- LM head: `qwen4_exp_liger_loss.py`, `packed_liger_loss.py`.
- Routing: `fast_moe_ranking.py` (Qwen4-Exp router geometry from the module, checked against the supported kernel geometries).
- GEMM configuration: `moe_gmm_configs.py` and `~/torch-ggml-ops/tools/aiter_gmm_heuristics.py` (exact-prior tables), `expert_distribution_prior.py` and `~/torch-ggml-ops/bench/workload_prior.py` (the five laws, one family-to-law map), `~/torch-ggml-ops/bench/benchmark.py` (`--expert-prior` required for routed operations). The old inference layer `tools/aiter_gmm_compat.py` is deleted.
- Prior declaration on the training side: `qwen4_exp_lora.register_qwen4_exp_adapters(..., expert_prior=...)` and `qwen4_exp_moe_lora.register_qwen4_exp_moe_lora(..., expert_prior=...)`, both required. The Qwen3.8 trainer and audit pass `qwen3.8-learned`, and `train_qwen4_35b.py` passes `qwen4-35b-learned`.
- Kernels: `~/torch-ggml-ops` - `csrc/mmq_quant_layout.cuh`, `csrc/mmq_core.cuh`, the vendored grid headers, `tools/mmq_hip_deployment.py`, `tools/mmq_hip_grouped_pair_*.py`, `tools/mmq_hip_grouped_*.py`, `tools/configs/hip_deployment.json`, `tools/mmq_deployment_bundle.py`, `tests/test_mmq_hip_deployment.py`. `docs/kernel_bundle.md` there documents the contract.
- Checkpoint bindings: `~/transformers/src/transformers/integrations/gguf/` (`gguf_conversion_mapping.py`, `gguf_config_mapping.py`, `reader.py`, `dequant.py`, `moe.py`, `modules.py`) and `~/transformers/src/transformers/models/qwen4_exp/`. This project does not patch installed PEFT or Transformers classes.
- Inference export: `~/llama.cpp/convert_lora_to_gguf.py` (fused `attn_qkv_gate` and `ssm_beta_alpha` pairs), with the probe driver `~/tmp/test_no_unsloth/lora_probe.py` and `lora_probe_ppl.sh`.
