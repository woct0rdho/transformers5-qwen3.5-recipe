# AITER GMM and PTGMM coefficient-prior tuning

This document defines the reproducible tuning protocol for the AITER `gmm` and `ptgmm` configurations in this repository. The production authority remains `moe_gmm_configs.py`. AITER source and operator contracts are not modified by the tuner.

The tuner searches exact supported shape keys with bounded coordinate descent. It is a benchmark tool, not a production route dispatcher and not a claim about model quality or training-wide route frequency.

## One prior law per run

Every tuner invocation selects exactly one value of `--expert-prior`:

| Prior | Family | Top-k | Law |
|---|---|---:|---|
| `qwen-learned` | Qwen | 8 | fitted learned support and rank curve |
| `deepseek-learned` | DeepSeek | 6 | fitted learned support and rank curve |
| `deepseek-hash` | DeepSeek | 6 | fitted persistent-head plus Dirichlet body |
| `qwen3.8-learned` | Qwen3.8 (Qwen4-Exp) | 10 | fitted learned support and rank curve, 512 experts |
| `qwen4-35b-learned` | Qwen4-35B-A3B (Qwen4-Exp) | 8 | fitted learned support and rank curve, 256 experts |

The fitted Qwen3.8 law (final result. The fit and its validation are documented in `torch-ggml-ops/docs/expert_distribution_prior.md`) is:

```text
x = log(T / 2048)
y_A = a0 + a_log_tokens*x + epsilon_A
A = round(513*sigmoid(y_A) - 0.5), clipped to [10, 512]
log(alpha) = b0 + b_log_tokens*x + b_active_residual*epsilon_A + epsilon_alpha
q_r = min(1, C*(r + shift)^(-alpha)), 1 <= r <= A, sum(q_r) = 10
```

| Coefficient | Value |
| --- | ---: |
| `shift` | `20.7163112483` |
| `h` | `1.1946652586` |
| `a0` | `0.7076361999` |
| `a_log_tokens` | `0.9702739281` |
| `b0` | `0.7505135414` |
| `b_log_tokens` | `-0.0229817472` |
| `b_active_residual` | `-0.2302367069` |

| Residual | `nu` | `loc` | `scale` | Clip |
| --- | ---: | ---: | ---: | ---: |
| `epsilon_A` | `7.4647474580` | `0.0130546014` | `0.4915605168` | `[-1.4935692978,1.9212931553]` |
| `epsilon_alpha` (dispersion calibrated, `x0.6`) | `8469463127.5627` | `0.0002737558` | `0.0870558989` | `[-0.2081819082,0.2166008918]` |

`expert_distribution_prior.py` implements all five laws, and `torch-ggml-ops/bench/workload_prior.py` is numerically identical to it (same rows and metadata for every law and seed). The expert count is a property of the law rather than a module constant: `LearnedLaw.experts` is 256 for the Qwen, Qwen4-35B-A3B and DeepSeek laws and 512 for `qwen3.8-learned`, `expert_prior_experts()` exposes it, and the support transform is `A = round((E + 1)*sigmoid(y_A) - 0.5)` clipped to `[top_k, E]`. The 256-expert rendering is unchanged for the two migrated families. `PRIOR_FAMILIES` and `LEARNED_PRIOR_FOR_FAMILY` are the one law-to-family map and its inverse, and no interface derives the prior from a quantization type or a matrix shape.

`moe_gmm_configs.py` carries measured entries for all 54 exact keys (36 GMM, 18 PTGMM) of every learned law: `qwen-learned`, `qwen3.8-learned`, `qwen4-35b-learned` and `deepseek-learned`, at physical B1/B4/B16, plus the separate `deepseek-hash` rows. The campaigns that produced them are described under "Qwen3.8 (Qwen4-Exp) campaign result", "Qwen4-35B-A3B prior and campaign status" and "Triton 3.9 re-check of the existing families".

The coefficient definitions of `qwen-learned`, `deepseek-learned` and `deepseek-hash` are implemented in `expert_distribution_prior.py` and numerically match `torch-ggml-ops/bench/workload_prior.py`. A DeepSeek learned draw and a DeepSeek hash draw are separate campaigns. They are never averaged, pooled, or combined with a `40/43` versus `3/43` production weighting. The campaign runner defaults to one Qwen learned campaign and two separate DeepSeek campaigns.

The only workload input to a fitted law is the physical token count `T = physical_batch * 2048`. The sampler uses the fitted residual laws, exact constrained largest-remainder rounding, and a deterministic expert-identity permutation. It preserves exactly `top_k * T` routed rows and keeps every hash expert active. Seeds are recorded in each report.

DeepSeek V4 uses both route laws in one model. `model.layers[0]`, `model.layers[1]`, and `model.layers[2]` are `hash_moe` layers with `DeepseekV4HashRouter`, so their routed expert modules use `deepseek-hash`. `model.layers[3]` through `model.layers[42]` are ordinary `moe` layers with `DeepseekV4TopKRouter`, so their routed expert modules use `deepseek-learned`. The two prior values select configurations for the same B1/B4/B16 row counts and expert matrix geometries. They must not be pooled or assigned by a model-wide compromise. The dense `shared_experts` MLP and the router's own linear are outside this GMM/PTGMM route-prior table.

The current GGUF training path uses packed MMQ for frozen base expert projections and input gradients, while AITER GMM/PTGMM handles the rank-4 LoRA factors. Base-shaped entries are retained for future non-packed base-kernel tuning and are not evidence that the current packed path invokes those entries.

The routed row counts are:

| Family | B1 | B4 | B16 |
|---|---:|---:|---:|
| DeepSeek top-6 | 12,288 | 49,152 | 196,608 |
| Qwen top-8 | 16,384 | 65,536 | 262,144 |
| Qwen4-35B-A3B top-8 | 16,384 | 65,536 | 262,144 |
| Qwen3.8 top-10 | 20,480 | 81,920 | 327,680 |

No captured histogram, checkpoint, layer identity, training step, or route corpus is consumed by the coefficient prior.

## Route bank

`route_bank_for_routed_rows()` creates the complete route bank before any timed AITER call. The default bank has 128 vectors. The first route seed is `8,314,159 + physical_batch * 104,729`, with the DeepSeek hash offset applied by the canonical prior module. An explicit `--route-seed` is also supported.

A `RouteVector` records:
- the selected prior, seed, token count, top-k, row total, and row digest.
- compact active `expert_indices`.
- cumulative `expert_offsets` over the compact active experts.
- `group_sizes`, a full `experts`-entry tuple indexed by physical expert ID (256 for the Qwen and DeepSeek laws, 512 for `qwen3.8-learned`).

AITER receives the full `group_sizes` tensor because its GMM/PTGMM calls own one RHS plane per physical expert. The compact indices and offsets are retained as route provenance and make the active-order interpretation explicit. They are not silently substituted for the AITER group-size contract.

A route vector is one complete workload: every expert group size is selected as a unit. The route bank is generated once for a target and reused for every configuration comparison in that target. Numeric input tensors are also created once per target with a deterministic CUDA generator and are reused by both configurations. Route generation, tensor allocation, validation, and kernel compilation are outside measured CUDA events.

## Timing protocol

The defaults are:

| Setting | Default |
|---|---:|
| initial samples (`--repeats`) | 16 |
| maximum samples (`--max-samples`) | 128 |
| expansion (`--sample-step`) | 16 |
| confidence | 90% |
| estimate epsilon | 2% |
| stable rounds | 2 |
| noise floor | 0.5% |
| warmup launches per route | 2 |
| timed launches per sample | 1 |

The sample unit is a route vector, not a profile aggregate. For route index `i`, exactly one baseline timing sample and one candidate timing sample are recorded. The second launch is first on odd indices and the baseline is first on even indices. This alternating order is part of the report and reduces systematic position effects.

`--launches-per-sample N` runs `N` launches for each implementation inside the same timed event pair and stores the average milliseconds as the one sample for that route vector. The route, inputs, and output contract remain fixed across those launches. It does not create `N` independent route samples and does not permit mixing route vectors.

For every implementation, raw route samples are retained. Summaries are computed in log-time space with a robust scale estimate using standard deviation, MAD, IQR, and the configured noise floor. Adaptive expansion stops only after the configured number of consecutive rounds satisfies both:
- the paired log-speedup confidence interval is within epsilon.
- the cumulative log-speedup estimate changed by no more than epsilon from the previous round.

The primary paired speedup is:

`exp(median(log(baseline_ms)) - median(log(candidate_ms)))`

The report contains raw samples, per-round confidence bounds, stop reason, route order, sample count, policy values, and the full deterministic route bank. A candidate is accepted only when the final paired result exceeds `1 + --min-gain` and the existing correctness check passes.

## Search and correctness

Each exact target starts from its current production configuration. The tuner changes only the supported fields `BLOCK_SIZE_M`, `BLOCK_SIZE_K`, `BLOCK_SIZE_N`, `GROUP_SIZE`, `GRID_DIM`, `num_warps`, and `num_stages`. It uses bounded coordinate descent: one field at a time, one shortlist per field, never a Cartesian product across fields. Invalid shared-memory products and launch errors reject only that candidate.

### Geometry-pruned shortlist

The candidate values of a field are filtered by the kernel geometry before any timing. An M tile that is more than twice the median routed group size spends most of its rows on padding, a K or N tile wider than its own dimension has no work to do, and a PTGMM output tile wider than its output dimension is pure waste. `num_warps` is deliberately not filtered, because the two migrated families' measured tables contain one-warp winners for rank-small outputs and for one B1 base shape. The filter is recorded in every report under `search_space`, together with the median group size it used, and the current value is always kept in the shortlist, so pruning can never silently rewrite a configuration.

`valid_config()` also rejects a GMM candidate whose pipeline stages cannot fit one program's shared memory. A stage holds the lhs tile `BLOCK_SIZE_M * BLOCK_SIZE_K` and the rhs tile `BLOCK_SIZE_K * BLOCK_SIZE_N`, both BF16. `num_stages` 1 does not double-buffer, so it needs the larger of the two and not their sum, while `num_stages > 1` needs `(num_stages - 1) * (lhs_tile + rhs_tile)`. The limit is the device's `max_shared_mem`, 65536 bytes on this gfx1151. Triton 3.9 raises `OutOfResources` at launch instead of failing quietly inside the kernel, so without the gate one oversized candidate aborted an entire key. A launch error that still gets through is recorded as `status: launch_error` for that candidate only, which is what this protocol always claimed.

The gate is calibrated on GMM only, and the deployed configuration is never pruned by it. That is not a detail: the same estimate rejects a deployed PTGMM configuration (`BLOCK_SIZE_N` 512, three stages, 135 KiB by the formula) that launches and benchmarks fine on this device, because PTGMM does not buffer its wide output tile the way a GMM K-loop does. An earlier version of this pass applied the estimate to both operators, which pruned every candidate at one DeepSeek key (including the reference, which is never acceptable) and hid a region of the PTGMM search space.

Two lessons are recorded here: a pruning gate that is an estimate must never apply to the baseline, and it must be calibrated per operator rather than per tile geometry. The Qwen4 PTGMM keys were re-swept after the fix and one key gained `1.3915x` from the previously excluded region, see "Campaign result" below.

### Staged probe screen

`--probe-slowdown F` adds the staged probe of the EvoTensile screening design. A candidate is first measured against the fastest configuration already known for that target under a short paired policy (default `--probe-samples 2`, `--probe-max-samples 4`, `--probe-sample-step 2`, `--probe-epsilon-pct 5`), and it is screened out only when the lower confidence bound of its log-time gap exceeds `F`. The campaign used `1.25` for the B1/B4 screens and `1.15` for the B16 screens. Probe timing has its own policy identity, is never pooled with screen or final timing, and is reported per candidate. A screened candidate consumes no screen budget. A survivor is then measured under the screen policy exactly as before. Probe screening is a timing-allocation decision, not validity evidence, and a screened candidate can be retried in a later run.

### Winner refinement and independent confirmation

A sweep winner is re-measured once with a single-field `num_warps` refinement on a fixed 16-sample paired budget, because the shortlist and the seed's own value decide which candidates the sweep compared, and `num_warps` is the field most sensitive to that choice. The refined configuration is then confirmed against the seed it replaces by an independent paired replay on the full 128-vector route bank with `--repeats 32` and adaptive expansion to 128 samples, under the same bitwise correctness check. A confirmation that fails the bitwise gate or a `1.02` speedup reverts the key to its seed. Confirmation evidence is separate from screening evidence: a sweep winner that fails it is not a production configuration.

### Promotion is an interval, not a percentage

The Qwen4-35B-A3B campaign and the triton 3.9 re-check promote on statistics instead of a fixed gain gate. A sweep winner is promoted only when all three hold:
- the sweep's paired interval on the key's own route bank excludes a tie (`ci_low > 1`),
- a second, independent route bank (route seed `1,000,003`, 64 samples) also excludes a tie (`ci_low > 1`), and
- the bitwise correctness gate passes.

A tie keeps the deployed configuration, which is both the previously confirmed one and the simpler one to describe. `--min-gain` remains available and is set to `0` for these passes: the decision is the interval and the second bank, not a threshold. A winner that the second bank cannot confirm is reported as `reverted` and is not a production configuration. The two-bank rule is what separates a real configuration change from a bank-specific artifact.

The interval direction matters and used to be inverted. `adaptive_pair_timings()` orders its pair as `(reference, candidate)`, so its round bounds are candidate/reference, while `benchmark_pair()`'s `speedup` is reference/candidate. `benchmark_pair()` now inverts the bound pair, so in every report and in every campaign record a bound above `1` means "the candidate is faster". Historical per-key reports keep their original field values. Their `speedup`, `accepted` and confirmation fields were always reference/candidate and are unaffected.

Correctness compares the baseline and selected configuration on a deterministic sparse boundary route with group sizes `[2, 0, 3]`. This check is separate from performance route-bank sampling and does not change the selected prior law.

## Commands

A single target can be run as follows. The expert prior determines the route family:

```bash
python tune_coefficient_prior_gmm.py \
  --expert-prior deepseek-learned \
  --batch 4 --op ptgmm --k 4096 --n 4 \
  --output results/deepseek-learned-ptgmm.json
```

The campaign runner passes the same protocol arguments to each target. Its output names include the prior, so learned and hash results cannot overwrite or be mistaken for one another:

```bash
python run_coefficient_prior_campaign.py \
  --output-dir results/gmm_campaign --expert-prior deepseek-learned
```

Confirmation replays the source report's one prior law, route seed, complete route bank, warmup, launch multiplicity, and adaptive policy. It refuses to time if regenerated route metadata does not exactly match the source report:

```bash
python confirm_coefficient_prior_gmm.py \
  --input-dir results/gmm_campaign \
  --output results/gmm_campaign/confirmation.json
```

The Qwen3.8 campaign adds two flags to the single-target form: `--probe-slowdown F` (staged probe screen) and `--seed-config` (an inline JSON object or a file with the seven fields). `--fields` restricts a run to one knob, which is how the `num_warps` refinement is run (`--fields num_warps`). `--seed-config` is authoritative: when it is given, the table is not consulted for the starting point, so a family whose prior has no measured entry yet can still be swept (that is how the Qwen4-35B-A3B campaign seeded from the `qwen-learned` entries without adding placeholder rows to the table).

## Qwen3.8 (Qwen4-Exp) campaign result

Qwen3.8-Flash-Next (`qwen4exp`) is the third routed family: 512 experts, top-10, one model state, 48 MoE layers, and its own fitted law. The target inventory is 36 GMM keys and 18 PTGMM keys over physical B1/B4/B16.

Method per key, in order:
- seed = the Qwen3.5 entry of the same shape class under the shape bijection `2048 <-> 2560`, `1024 <-> 1280`, `512 <-> 640` (the placeholder that this change replaces).
- probe-screened bounded coordinate sweep with the geometry-pruned shortlist under the fitted 512-expert route law (`--rounds 1`).
- single-field `num_warps` refinement of the winner.
- independent confirmation of the final configuration against that seed, on the full 128-vector route bank at `--repeats 32` (adaptive to 128 samples), with the bitwise correctness gate.

All 54 keys were measured. 33 keys gained a confirmed improvement (median `1.088x`, largest `1.560x`), 6 sweep winners measured about `2%` slower than their seed under the independent replay and were reverted, and 15 keys kept their seed because no candidate beat the sweep's `1%` acceptance margin. The six reverts are the expected outcome of screening at 16 samples: their confirmed gap was stable in the wrong direction at a confidence half-width below `1.6%`, so the seed is the better choice.

| Batch | Kind | Keys | Confirmed improvements | Median confirmed gain |
| --- | --- | ---: | ---: | ---: |
| B1 | base | 6 | 5 | `1.094x` |
| B1 | LoRA factors | 12 | 8 | `1.045x` |
| B4 | base | 6 | 3 | `1.112x` |
| B4 | LoRA factors | 12 | 7 | `1.050x` |
| B16 | base | 6 | 2 | `1.187x` |
| B16 | LoRA factors | 12 | 8 | `1.070x` |

Largest confirmed gains: gate-up LoRA-A forward at B1 `1.560x`, its PTGMM counterpart at B1 `1.282x`, the gate-up LoRA-A forward at B16 `1.222x`, the gate-up LoRA-B forward at B1 `1.199x`, and the two B16 base PTGMM shapes `1.195x` and `1.179x`.

Two shape-level observations are worth keeping:
- The base shapes converge on `BLOCK_SIZE_M` 64-128 with `num_warps` 8, while the rank-4 factors keep the small tiles the migrated tables use (`BLOCK_SIZE_N` 16 for an output of 4, `BLOCK_SIZE_M` 16-32). A key that kept its seed kept it against at least twenty fully measured or probed candidates.
- `num_warps = 1` won nowhere at 512 experts across the 54 keys, including the K=4 shapes where the migrated tables use it at 256 experts.

Artifacts, all under `~/tmp/test_no_unsloth/`: `aiter_qwen38_campaign_v2/` (one probe-screened sweep report per key, with per-candidate timing, probe evidence, and the recorded `search_space`), `aiter_qwen38_refine/` and `aiter_qwen38_refine_b4/` (`num_warps` refinements), `aiter_qwen38_confirm/` (independent confirmations plus `confirmation_state.json`), `aiter_qwen38_final_configs.json` and `aiter_qwen38_final_report.json` (the assembled per-key result with its provenance: confirmed, confirmed-reverted, or placeholder-retained), `aiter_qwen38_table_seeds.json` (the placeholder snapshot), and the drivers `sweep_qwen38_aiter.py`, `assemble_qwen38_aiter.py`, `confirm_qwen38_aiter.py`, `write_qwen38_table.py`, and `check_qwen38_table_launches.py`. The last one is the fail-closed launch gate for the production table: it builds every key from the fitted law, launches the table configuration, and requires bitwise equality with the placeholder seed on the sparse boundary route (`54` keys, `0` failures).

## Qwen4-35B-A3B prior and campaign status

Qwen4-35B-A3B (`qwen4exp`, 40 decoder layers, 256 experts, top-8, expert intermediate 512, hidden 2048) is the fourth routed family and has its own fitted law, `qwen4-35b-learned`. The full study is `torch-ggml-ops/docs/expert_distribution_prior.md`. This section is the brief result and the campaign status.

The law, fitted with the same pooled `v2` procedure as the three existing learned laws (one formula over `T = physical_batch * sequence_length`. B1/B4/B16 are evaluation points, never separate fits):

| Coefficient | Value |
| --- | ---: |
| `shift` | `15.4902420915` |
| `h` | `1.0606941847` |
| `a0` | `0.5731764226` |
| `a_log_tokens` | `0.5661429970` |
| `b0` | `1.0193360081` |
| `b_log_tokens` | `-0.0227997873` |
| `b_active_residual` | `-0.2143646031` |

| Residual | `nu` | `loc` | `scale` | Clip |
| --- | ---: | ---: | ---: | ---: |
| `epsilon_A` | `1069202902347.8667` | `-0.0027498560` | `0.5927727071` | `[-1.0075925049,1.6798367861]` |
| `epsilon_alpha` | `10.8962183391` | `0.0039092932` | `0.1077338437` | `[-0.3351380452,0.2866458983]` |

No dispersion calibration is applied: the Qwen3.8-style shrink was scanned and 1.0 is best on both the prior-predictive KS and the kernel-unit error. The bank matches the captures on the multiply work to `0.6 %` (`tiles(64)` ratio `1.000 / 0.994 / 0.996` at B1/B4/B16), the tail to `4 %`, and on the deployed IQ2_S grouped kernels it measures within `2.3 %` of the captured bank where `qwen-learned` is `7 %` low at B1. Held-out KS is `0.114`-`0.158`, the best of the four learned laws. The conventions (B16-only `shift`, head ratio at B16, per-size equal regression weights, bootstrap residuals with quantile clips, TV in probability space) were crossed into 16 cells and scored before adoption. The recorded v2 conventions won.

`qwen4-35b-learned` shares Qwen3.6-35B-A3B's geometry exactly (256 experts, top-8, expert intermediate 512, hidden 2048, rank 4), so the shapes its routed path asks for are the Qwen shapes. All 54 keys are now measured under this law and present in both `moe_gmm_configs.py` and `torch-ggml-ops/tools/aiter_gmm_heuristics.py`. The result is in "Campaign result" below.

The keys the checkpoint's routed path actually asks for, recorded by driving `fast_moe_lora._lora_grouped_linear` through a forward and a backward with the AITER calls replaced by recorders (`~/tmp/test_no_unsloth/probe_aiter_keys.py`):

| Kind | Shapes (`m` = routed rows) | Count |
| --- | --- | ---: |
| GMM | `(2048,4,T)`, `(4,1024,T)`, `(1024,4,F)`, `(4,2048,F)`, `(512,4,T)`, `(4,2048,T)`, `(2048,4,F)`, `(4,512,F)` | 8 x 3 = 24 |
| PTGMM | `(4,1024)`, `(2048,4)`, `(4,2048)`, `(512,4)` | 4 x 3 = 12 |

The fused gate/up factor's output width is `2 * 512 = 1024`, which is why `(4,1024,T)` appears for this 512-intermediate model and `(4,512,T)` does not appear at all.

### Campaign result

The campaign is the standard one: `--expert-prior qwen4-35b-learned`, seed = the `qwen-learned` entry of the same shape, probe-screened bounded coordinate sweep (`--rounds 1 --probe-slowdown 1.25`), `num_warps` refinement of a changed winner, then independent confirmation on route seed `1,000,003` with the bitwise correctness gate. Promotion follows the interval rule above, not a percentage gate. All 54 keys were measured.

```text
python campaign_qwen4_aiter.py --out-dir aiter_qwen4 --key-timeout 900
```

| Batch | Kind | Keys | Promoted | Median confirmed gain | Largest confirmed gain |
| --- | --- | ---: | ---: | ---: | ---: |
| B1 | base | 6 | 5 | `1.0691x` | `1.3915x` |
| B1 | LoRA factors | 12 | 8 | `1.1024x` | `1.3006x` |
| B4 | base | 6 | 6 | `1.0805x` | `1.3179x` |
| B4 | LoRA factors | 12 | 8 | `1.0850x` | `1.2507x` |
| B16 | base | 6 | 6 | `1.0722x` | `1.3662x` |
| B16 | LoRA factors | 12 | 11 | `1.1082x` | `1.4073x` |
| all | all | 54 | 44 | `1.0872x` | `1.4073x` |

44 of 54 keys differ from the Qwen seed. The largest confirmed gains are the gate-up LoRA-A GMM output `(4,2048,F)` at B16 (`1.4073x`), the down-PTgMM base shape at B1 (`1.3915x`) and at B16 (`1.3662x`), the down GMM base shape at B4 (`1.3179x`) and the gate-up LoRA-A GMM output at B1 (`1.3006x`). The promoted configurations change `num_stages` on 26 keys, `GROUP_SIZE` on 25, `BLOCK_SIZE_M` on 23, `GRID_DIM` on 20 and `num_warps` on 19: no field is a rounding detail, and the promoted winners are not a small perturbation of the Qwen seeds.

Sixteen of the 44 promotions came from a second, cross-row step rather than the per-key sweep. The same shape's config at another row count was a better config for the key in question, which the bounded coordinate descent from the seed did not reach: for example the B1 down GMM key takes the B4 shape config for `1.2556x`, and the B16 down PTGMM key takes the B4 config for `1.3662x`. Every one of those was confirmed on the independent bank before it was adopted, and two candidates that failed that second bank were dropped. The lesson is recorded because it applies to every family: an exact-key sweep from a single seed is a local search, and the same shape's neighbouring-row config is a second, independent starting point that is worth measuring.

Seven more came from the PTGMM re-sweep after the shared-memory gate was corrected (see "Geometry-pruned shortlist"): the first pass had pruned every PTGMM candidate in the wide-output region the estimate wrongly rejected, and the corrected pass found `1.3915x` at the B1 down base shape, `1.2481x` at the B16 gate-up base shape, `1.2409x` at the B1 gate-up LoRA-A output and four smaller but confirmed gains. Every one of the 18 PTGMM keys was re-swept.

One key could not be re-swept inside the per-key budget in either pass (`ptgmm` `(2048,512)` at B16, the most expensive call in the inventory: it has no cheap candidate to screen against and the sweep exceeds 900 s). It was measured against the shape's three sibling-row configs instead. The deployed B16 configuration stayed the best, so the key keeps it and is recorded as `seed_kept`.

Artifacts under `~/tmp/test_no_unsloth/aiter_qwen4/`: `results.jsonl` (one record per key with the seed, the sweep winner, the refinement, the independent confirmation and the correctness result), `sweep/` and `refine/` (per-key tuner reports), `qwen4_table.json` (the assembled table with its evidence), `collapse.json`, `collapse_equivalence.json` and `collapse_verify.json` (the simplification experiment below). Driver: `campaign_qwen4_aiter.py`, plus `retry_qwen4_key_siblings.py` and `promote_cross_row.py`.

### Can one config per shape replace the rows?

The table is written per exact key, three row counts per shape, and the previous sections justify that as "an exact target". Whether the three rows per shape are needed is a separate question, and it is worth answering with measurements rather than with the shape of the old table:
- `collapse_aiter_table.py` measured every row's winner on every row's own bank (same prior, same route seed, 64 paired samples) for all 18 shapes. That gives, per shape, the regret of using one config for all three row counts.
- `verify_collapse.py` then re-measured each shape's minimax config against each row's winner with 128 paired samples and applied an equivalence test at a stated indifference margin: the shape keeps one config only when every row's interval excludes a loss larger than that margin.

At a `1%` margin, 6 of 18 shapes pass. At `2%`, 11 pass. The failures are not marginal:

| Shape | Worst row loss of the single config |
| --- | ---: |
| `ptgmm (512,2048)` | `27%` at B16 |
| `gmm (512,4,T)` | `8%` at B4 and B16 |
| `gmm (4,2048,T)` | `7%` at B1 |
| `gmm (4,512,F)` | `2.8%` at B16 |
| `ptgmm (512,4)` | `3.4%` at B16 |

So the rows stay. A single config per shape would buy a shorter table and cost up to `27%` on the most expensive call the routed path makes, and between `2%` and `8%` on five more shapes. That is not "without losing much speed". The mixed alternative - collapse the 6 shapes that pass at `1%` and keep rows for the rest - was rejected too: it adds a second key form to save 12 lines, and the equivalence evidence for the 6 is at the edge of the measurement power (intervals of roughly `±1%` at 128 samples on a shape whose rows differ by less than that).

The experiment did produce a second finding that is worth keeping: the per-row winner is not always the best config on its own row. In 18 cases a sibling row's config was significantly faster than the key's own sweep winner, up to `1.37x`. 16 of those reproduced on the independent bank, and those are the cross-row promotions listed above. So the rows are not redundant, but the per-key search should always include the shape's neighbouring-row configs as candidate seeds.

The `qwen-learned`, `qwen3.8-learned` and migrated entries are unchanged by this campaign. The next section is the separate triton 3.9 re-check of those families.

## Triton 3.9 re-check of the existing families

The rows above were measured with triton 3.8. The interpreter now runs triton-windows 3.9 on Linux, so the three earlier families were re-checked against their own banks rather than assumed unchanged. The tuner changes that this pass needed are described under "Geometry-pruned shortlist" and "Promotion is an interval, not a percentage": the shared-memory gate, `launch_error` pruning, the interval direction, and the two-bank promotion rule.

Method: for every exact key, the deployed configuration is compared on the key's own fitted route bank against the same shape's configurations at the other two row counts (64 paired samples per comparison, the protocol's own route seed). A comparison that excludes a tie on that bank is then confirmed on the independent bank at 128 samples with the bitwise correctness gate. Keys with no significant sibling are left exactly as they were. No key is rewritten on a single bank's evidence.

| Family | Keys re-checked | Promoted | Reverted | Median confirmed gain | Largest confirmed gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen-learned` | 54 | 17 | 2 | `1.1945x` | `1.4823x` |
| `qwen3.8-learned` | 54 | 21 | 0 | `1.0871x` | `2.7200x` |
| `deepseek-learned` | 45 | 17 | 1 | `1.1592x` | `1.6367x` |

Largest confirmed gains: `qwen3.8` gate-up LoRA-A `(4,1280,T)` at B1 `2.7200x`, `deepseek` gate-up base `(2048,4096,T)` at B1 `1.6367x`, `deepseek` down LoRA-B `(2048,4,T)` at B16 `1.6290x`, `deepseek` gate-up LoRA-A `(4,4096,F)` at B4 `1.5380x`, `qwen3.8` down base `(640,2560,F)` at B1 `1.4910x`, and `qwen` down LoRA-B `(2048,4,T)` at B16 `1.4823x`. Three candidates were reverted by the independent bank (`qwen` `0.9896x` and `1.0050x`, `deepseek` one small canonical gain): they were not reproducible on the second bank and were dropped.

`deepseek-learned` has 45 keys, not 54: its inventory is ten GMM shapes (four base, six LoRA factors) and five PTGMM shapes, because the 4096-wide model has three LoRA targets per direction instead of four.

Two conclusions matter more than the table:
- The triton 3.9 change is not the main story. Almost every promotion is again a *cross-row* win: the same shape's config at another row count was better than the deployed config, by up to `2.72x`. The deployed rows had been tuned independently per key from a placeholder seed, and the bounded coordinate search from that seed left large gaps. This is the same finding as the Qwen4 cross-row step, now on the older families.
- The promotion rule is what makes the re-check safe. Without the independent bank, two of the `qwen` candidates (and two more in the Qwen4 campaign) would have been adopted on canonical-bank evidence alone and were not reproducible. Two-bank confirmation is cheap: the confirmation is 128 paired samples per candidate, a few seconds on the cheap shapes.

The rows that were not promoted are byte-identical to their previous values, so the historical measurements that the earlier sections quote remain the ones in force for those keys. The promoted keys carry their new evidence in `~/tmp/test_no_unsloth/aiter_sweep/promoted/`.

### The prior is now a required argument

The compatibility layer that guessed a family from a quantization type (`tools/aiter_gmm_compat.py`) is deleted: `qwen` and `qwen4-35b` are 256-expert top-8 families with the same hidden size, the same expert intermediate and even the same `IQ2_S` experts, so a type-and-shape guess cannot be right in general. Every interface now takes the prior explicitly:
- tuner: `--expert-prior qwen4-35b-learned` (always was explicit).
- benchmark: `--expert-prior` selects the law and is checked against `--model-family`. Without one a routed run stops at the prior lookup.
- AITER reference helpers and the prepared case: `expert_prior` replaces the `quant_type` argument that existed only to infer a law.
- training: `register_qwen4_exp_adapters(..., expert_prior=...)` is required, with `qwen3.8-learned` for Qwen3.8-Flash-Next and `qwen4-35b-learned` for this checkpoint.

## Evidence boundary

The fitted laws are workload priors. Deterministic route banks make paired configuration comparisons reproducible, but they do not exhaust the residual distributions or establish production frequency. The bounded coordinate search does not prove global optimality, and the Qwen4 campaign measured that directly: 23 of its 44 promotions came from a config that a neighbouring row count had found (16 in the cross-row step and 7 in the PTGMM re-sweep), not from the search from the seed. The bounded search and the cross-row candidate set are both partial, and the reports say which one produced each row.

Promotion claims are claims about the two banks that were measured, under the recorded route seeds and the fitted law. They are not claims about every draw of the law. The equivalence claims in the simplification study are stated with their margin for the same reason: a `1%` margin at 128 samples is at the edge of this device's measurement power, and that is why that study concludes "keep the rows" instead of adopting the smaller table on marginal evidence.
