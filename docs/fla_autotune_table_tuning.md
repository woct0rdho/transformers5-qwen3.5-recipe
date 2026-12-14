# FLA GatedDeltaNet autotune tables

Baseline only. The GatedDeltaNet training path no longer runs FLA - `gdn_core.py` replaces its whole chunk rule - so `configure_qwen4_exp_fla` and `configure_qwen35_fla` are no longer called by either trainer or either audit, and `require_complete_qwen4_exp_fla` has no caller.

The tables stay, and this document stays with them, because they are the other side of every speedup claim in this repository: a ratio against FLA is only meaningful against FLA at its best.  `~/tmp/test_no_unsloth/bench_gdn_layer.py` installs the table for the geometry it is about to time before it builds its `fla_layer` arm. The coverage gate below is the check that a table still answers every key its geometry asks for, which is what makes the baseline reproducible.

`fla_tuning.py` carries pretuned winners for the FLA Triton kernels of the GatedDeltaNet training path. This document is the protocol, the result and the gate for those tables: the 32-value-head geometry of Qwen4-35B-A3B, the rebuild of the two tables that were already installed, the entries that had to be found outside FLA's own candidate lists, the head-count question the tiled arrangement raised, and the gate that keeps all of it honest.

Scope. This document is about configurations of FLA's kernels: which candidate a kernel call gets, how the entry is keyed, and what the gate checks. The kernels this repository writes itself - the fused preparation, the `dhu` replacement, the `W`/`U` recomputation, the tiled value-head patch - are measured and planned in `plan_qwen4_exp_gdn_forward.md` and `plan_qwen4_exp_gdn_backward.md`, and the profile that shows where a layer's time actually goes is in the backward plan under "The module boundary at the deployed configuration". A change of FLA config is a row here. A change of our own kernel is a section there.

## What a table is

A table is a set of `(kernel name, exact Triton cache key, config)` entries. `_install_fla_table()` wraps `Autotuner.run` once and, before Triton benchmarks anything, seeds `Autotuner.cache` for an exact key. A key that has no row keeps FLA's normal autotuning, so a geometry the table does not know still runs correctly, just untuned. The one inference the mechanism makes is the head-count alias described below: two arrangements of the same kernel that differ only in whether query and key were broadcast share a row, which is a statement about the geometry, not about the model.

The Triton cache key is the kernel's own `keys=[...]` projection plus every tensor dtype, which means a table is a property of the kernel geometry, not of a model. Two models with the same GatedDeltaNet geometry produce the same keys and the same measured winners:

| Table | Geometry | Models |
| --- | --- | --- |
| `_GDN_CONFIGS_32_VALUE_HEADS` | 16 key heads, 32 value heads, head dims 128, conv 4, chunk 64 | Qwen3.6-35B-A3B, Qwen4-35B-A3B |
| `_GDN_CONFIGS_48_VALUE_HEADS` | 16 key heads, 48 value heads, head dims 128, conv 4, chunk 64 | Qwen3.8-Flash-Next |

`configure_qwen35_fla()` and `configure_qwen4_35b_fla()` install the first table, `configure_qwen4_exp_fla()` the second. The 32-value-head pair was measured independently on both checkpoints and agrees: identical key sets, and 15 of 16 chosen configs identical (the one difference is a `chunk_local_cumsum_scalar_kernel` entry at `num_warps` 1 versus 4, on a kernel whose total is 10-120 µs).

For every kernel whose key omits the batch - all of them except `chunk_local_cumsum_scalar_kernel`, whose key starts with the batch - one entry serves physical B1/B4/B16, so the batch is a choice dimension the table cannot express. Each entry is therefore chosen to minimize the total measured time over the three batches, and its per-batch cost is recorded below.

## The installed tables were stale

The two tables in the tree were measured against an older fla release. With the installed `fla 0.6.1` and `triton 3.9`, comparing the installed keys with the keys the current kernels ask for shows that almost none of them can match:

| Kernel | Installed key | Key the current kernel asks for |
| --- | --- | --- |
| `l2norm_fwd_kernel` | `(128, 2, dtypes...)` | `(128, dtypes...)` - the leading rows element is gone |
| `chunk_bwd_kernel_dv_local` | `(48, 48, 128, 128, 64, ...)` | `(16, 48, 128, 128, 64, ...)` - first element is now the key-head count |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | `(48, 48, 128, 128, 64, False, ...)` | `(16, 48, 128, 128, 64, True, False, False, ...)` - two more flags |
| `chunk_gated_delta_rule_fwd_kernel_wy` | - | new kernel, no entry |
| `chunk_gated_delta_rule_bwd_kernel_wy_dqkg` | - | new kernel, no entry |
| `chunk_gated_delta_rule_fwd_kernel_inter_solve` | - | new kernel, no entry |
| `chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk` | - | new kernel, no entry |

The old table also carried four kernels that no longer exist (`prepare_wy_repr_bwd_kernel`, `recompute_w_u_fwd_kernel`, `chunk_bwd_kernel_dqkwg`, `chunk_gated_delta_rule_fwd_kkt_solve_kernel`), which fla has since split into the four `wy`/`dqkg`/`inter_solve`/`intra_sub_chunk` kernels.

The consequence is not a missed optimisation, it is dead data: at the Qwen3.8 geometry 10 of the 12 keys the step asks for had no entry at all, and only the two `chunk_local_cumsum_scalar_kernel` entries still matched. `require_complete_qwen4_exp_fla()` did not catch it because it only fails when no entry is applied, and the cumsum entries were.

So the pass that was planned as a re-check became a rebuild of both tables against the installed release, plus the new table for the 32-value-head geometry. The gate described below exists because of this failure mode: the tables belong to the fla release, and a release that renames a kernel or changes its key silently disables them.

## Protocol

`~/tmp/test_no_unsloth/tune_gdn_fla_v2.py` runs one real GDN layer per `(model, batch)` for a forward and a backward, records every `Autotuner` call with the grid and arguments it was invoked with, and then benchmarks the kernel's own candidate configs on exactly those arguments:
- Screen every candidate with `--screen-samples 4` calls of `do_bench(rep=15 ms)` to rank them. The full list is short (3 to 36 configs per kernel), so nothing is pruned by guesswork.
- Round-robin the five best plus the incumbent table entry for `--rounds 9` rounds at `rep=40 ms`, one measurement per arm per round with the order rotated, so drift and thermal state hit every arm equally.
- Decide on the per-round paired log gaps: a candidate is promoted only when the 90% interval of its paired speedup over the incumbent excludes a tie (`ci_low > 1`). A tie keeps the incumbent.
- Confirm a promotion on a fresh independent round-robin of the two arms (`--confirm-rounds 15`). It is adopted only when that second measurement also excludes a tie.

For a geometry with no installed table, the same measurements select the winner and the table is written from them.

One table entry per Triton key, three batches: after the per-batch results are in, `combine_fla_batches.py` picks the config minimizing the total measured time over B1/B4/B16, `verify_fla_choice.py` re-measures that choice against each batch's own winner with fresh paired samples, and `finalize_fla_choice.py` records the per-batch regret of the single entry. Both tables ended up with one config that costs something at B1 (see below). The alternative, a per-batch entry, does not exist in this mechanism because the key does not contain the batch.

### Seeding from neighbours

The candidate set also includes the winners of the same kernel at other batches and other models (`--seed-from`, `--seed-table`), which is the technique the AITER campaign used for its cross-row wins. Its value here is narrower and worth stating precisely: FLA's candidates are the kernel's own `autotune` list, identical for every geometry, so a neighbour's config is always inside the list. Seeding can only reorder the search, never extend it - unlike AITER, where a config measured on one shape is not a candidate for another and the cross-shape seeds genuinely widened the set.

It still pays where the list is long: at the 48-value-head geometry 5 of 12 keys were won by a config seeded from the 32-value-head campaign, including `chunk_gated_delta_rule_bwd_kernel_wy_dqkg`, whose list has 36 entries and whose screen alone takes 4 minutes at B16. Seeding that kernel from a neighbour's winner turns a 36-candidate screen into a handful of confirmations.

## Result: the 32-value-head table

Sixteen entries cover the eleven kernels of the geometry (ten batch-independent entries plus two cumsum entries for each of B1/B4/B16). The worst per-batch cost of the single-entry choice:

| Kernel | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| `chunk_bwd_kernel_dv_local` | 1.0000 | 1.0000 | 1.0000 |
| `chunk_fwd_kernel_o` | 1.0000 | 1.0000 | 1.0025 |
| `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64` | 1.0000 | 1.0000 | 1.0000 |
| `chunk_gated_delta_rule_bwd_kernel_wy_dqkg` | 1.0000 | 1.0000 | 1.0000 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 1.1137 | 1.0000 | 1.0000 |
| `chunk_gated_delta_rule_fwd_kernel_inter_solve` | 1.0000 | 1.0000 | 1.0000 |
| `chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk` | 1.0120 | 1.0000 | 1.0000 |
| `chunk_gated_delta_rule_fwd_kernel_wy` | 1.0169 | 1.0000 | 1.0000 |
| `chunk_local_cumsum_scalar_kernel` (6 entries) | 1.0000 | 1.0000 | 1.0000 |
| `l2norm_bwd_kernel` | 1.0000 | 1.0000 | 1.0000 |
| `l2norm_fwd_kernel` | 1.0015 | 1.0000 | 1.0000 |

`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` is the one real trade-off: `num_stages` 1 wins at B1 (874 µs against 974 µs) and `num_stages` 2 wins at B4 and B16 (2897 µs against 3010 µs, 11255 µs against 11776 µs). Minimizing total time picks `num_stages` 2: it costs 11.4% of that kernel at B1, where the kernel is 0.9 ms, and saves 4.2% at B4 and B16, where it is 3.0 ms and 11.3 ms. Both measurements are paired with intervals that exclude a tie. The whole conflict is 0.5 ms per layer per step at B16 against 0.1 ms at B1.

## Result: the 48-value-head table

Sixteen entries, the same eleven kernels.

| Kernel | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 1.0646 | 1.0046 | 1.0000 |
| `l2norm_bwd_kernel` | 1.0042 | 1.0000 | 1.0000 |
| `l2norm_fwd_kernel` | 1.0018 | 1.0000 | 1.0000 |
| everything else | 1.0000 | 1.0000 | 1.0000 |

## The measurement basis is a pinned clock

Every timing in this document that says pinned was taken with the shader clock held at 2500 MHz, the throughput point `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` records for this APU, and the clock was returned to dynamic DPM afterwards:

```bash
CLOCK=~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh
heavy-run -- $CLOCK run --target 2500 -- <command>
```

`run` pins, runs the command and restores dynamic mode on exit through its traps. The reason is in that document: dynamic DPM moves a wall-clock comparison by several percent between the boost window and the sustained cap, and the pin removes it. Rows predating this section were measured at dynamic clock and are labelled only by their batch. The pinned re-measurements agree with them in ranking, which is what the tables rest on. The tables themselves are not being retuned at the pin: they are rough tunings by design, and the campaign that produced them answered a question about geometry, which a clock does not change.

## The table was keyed on a head count that never occurs in deployment

The tiled value-head patch (`gdn_tiled_value_heads.py`) expands query and key to the value heads before the chunked cells run, because the file stores llama.cpp's tiled pairing and the kernel wrapper has to present the grouped convention it expects. Triton's cache key for every kernel in this family starts with `(H, HV)`, so in a served call that first entry is the value-head count, while the campaign recorded its rows in a harness that had no such patch, at the key-head count. `check_fla_table.py --tiled` shows what that did at B16 (32 value heads):

```
asked 12, answered 5, missing 7, cached-config mismatches 0, unused entries 11
```

Seven of twelve rows never fired. The kernels fell back on FLA's own autotuner, which is not bad but is not what was measured either: for `chunk_fwd_kernel_o` it picks `BK 128 / BV 128 / 8 warps / 3 stages`, and forcing the recorded row's `BK 32 / BV 128` through the same kernel in the same arrangement is 2.01x faster (29.3 ms against 59.2 ms per layer at B16, paired, pinned).

`fla_tuning.py` now indexes every row a second time by `(kernel, key after the head count)` and resolves a call through that index when the exact key misses, taking the row whose recorded head count divides the call's value-head count - which is the grouped-value-attention relationship and nothing else. A tile that wins for one head count transfers to the same geometry broadcast, because the dot shapes are the same and the broadcast only changes which value heads share a query tile. The resolver is measured, not assumed: with it the gate answers all twelve rows at B1, B4 and B16 (`0 missing`) and the layer step at B16 moves in situ by

| kernel | before | after |
| --- | ---: | ---: |
| `chunk_fwd_kernel_o` | 62.7 ms | 32.3 ms |
| `chunk_bwd_kernel_dv_local` | 16.8 ms | 15.0 ms |
| `wy_dqkg` | 150.5 ms | 157.2 ms |

`wy_dqkg` is the one that transfers badly (4% worse than FLA's own pick in the broadcast geometry), which is the honest limit of the trick: for a kernel whose register pressure decides the tile, the broadcast does change the optimum, and the row should be re-measured rather than inherited. Net across the three, the GDN kernels are 25.6 ms per layer cheaper at B16, about 4% of the layer step.

The gate reads `0 missing` for all three families in the deployed arrangement - Qwen3.6-35B-A3B and Qwen4-35B-A3B at 32 value heads, and Qwen3.8-Flash-Next at 48, which is the geometry the audit runs. That last one at B1 costs 68.8 ms per layer step with `wy_dqkg` at 15.2 ms, the repository's `dhu` at 3.7 ms and `chunk_fwd_kernel_o` at 3.3 ms. Its packed projections are 21 ms, so the same 30% share holds at 48 value heads. A retune on the broadcast geometry is the follow-up that closes the remaining gap, and the harness already supports it (`tune_gdn_fla_v2.py` builds the layer. The gate and this table are how it would be verified).

## The `dqkg` kernel: FLA's tile list is collapsed here, and widening it does not pay

The Qwen3.8/DeepSeek round shipped `gdn_bwd_dqkwg.py` for this kernel's predecessor: fla sized the key and value blocks from `CONST_TILING`, which collapsed to 32 on gfx1151 because every larger candidate failed a shared-memory gate, and a launcher of our own with `BK=128` removed a fourfold redundancy for `0.781x` on that kernel. fla 0.6.1 replaced that kernel with `chunk_gated_delta_rule_bwd_wy_dqkg`, so the question is whether the same move is needed again.

The collapse is still there. fla builds the candidate tiles from `check_shared_mem()`:

```python
BK_LIST = (
    [32, 64, 128]
    if check_shared_mem("ampere")
    else ([32, 64] if check_shared_mem() else [16, 32])
)
BV_LIST = [64, 128] if check_shared_mem("ampere") else [16, 32]
```

`check_shared_mem()` is `False` on this device (65536 bytes per block against fla's ampere-class threshold), so the autotuner is only ever offered `BK` in `{16, 32}` and `BV` in `{16, 32}`. The measured winner, `BK=32 BV=32 w8`, is the best of that collapsed list, not of the kernel's tile space.

Widening the tile loses, so no successor to `gdn_bwd_dqkwg.py` is needed. Forcing the excluded tiles through the same kernel on the recorded call - the method the old launcher used - at B4 over 36 combinations of `BK` in `{32,64,128}`, `BV` in `{16,32,64}`, warps in `{4,8}` and stages in `{2,3}`:

| tiling | B4 | versus deployed |
| --- | ---: | ---: |
| `BK32 BV32 w8 s2` (deployed) | 31.7 ms | 1.000 |
| `BK32 BV16 w8 s3` | 36.5 ms | 0.868 |
| `BK128 BV16 w8 s2` (best wider) | 38.7 ms | 0.819 |
| `BK64 BV32 w8 s2` | 43.8 ms | 0.724 |
| `BK128 BV32 w8 s2` | 38.8 ms | 0.817 |

At B1 with stages `{1,2,3,4}` the best wider tile is `BK128 BV32 w8 s1` at `0.976x`. The old argument does not carry over: the new kernel consumes `A`, `beta` and `v_new` and produces `dq, dk, dv, db, dg`, its chunk is 64 rather than the predecessor's wider block, so `BK=32` splits a chunk into two programs rather than four, and the wider tile costs more in registers and occupancy than the shared reads it saves.

What the same method did find is a stage the list never offers. fla only admits `num_stages=1` for `BK=64 w4 BV=128`, an ampere-class rule, so `s1` is never a candidate at the collapsed tile. Forcing it:

| geometry | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| 32 value heads, `BK32 BV32 w8 s1` vs `s2` | `1.0368x` `[1.0339, 1.0398]` | `1.0330x` `[1.0187, 1.0474]` | `1.0151x` `[1.0108, 1.0195]` |
| 48 value heads, `BK32 BV32 w8 s1` vs `s2` | `1.0055x` `[0.9975, 1.0136]` | `1.0195x` `[0.9977, 1.0417]` | `1.0834x` `[1.0712, 1.0957]` |

Both tables now carry `BK=32 BV=32 w8 num_stages=1` for this kernel: on the 32-value-head geometry it wins at every batch, and on the 48-value-head one it is neutral at B1/B4 and worth 8.3% at B16, which the total-time criterion takes.

The correctness caveat of the old launcher does not apply: the tile is unchanged in width, so this is a pipeline-depth change rather than an accumulation-order change. The gate re-ran afterwards with the same result (12 keys asked, 12 answered, 0 cached-config mismatches per family and batch).

The first pass left `BK=32 BV=32 w8 s1` as the best of fla's own list. This pass forced the rest of the space through the same kernel at B16 (32 value heads), one kernel call per arm, paired round-robin against the deployed entry:

| forced config | versus deployed |
| --- | ---: |
| `BK32 BV128 w8 s2` | `0.865x` |
| `BK32 BV128 w8 s1` | `0.856x` |
| `BK32 BV128 w16 s1` | `0.739x` |
| `BK16 BV128 w4 s2` | `0.700x` |
| `BK32 BV32 w8 s1` (deployed) | `1.000` |

Together with the first pass (`BV=16` and `BV=64` worse, `BK=64`/`BK=128` worse, stages 2/3 worse) the config space is closed: every one of the 36 combinations fla offers plus the 40-odd it does not is slower than the deployed entry. `dqkg` is the largest kernel in the family and no table entry will move it further, so what is left there is kernel structure rather than configuration - `plan_qwen4_exp_gdn_backward.md` carries the ablation of the kernel and the measured refutation of the one re-decomposition that looked promising.

## The forward output kernel: FLA's list has three configs, and none of them is the best one

`chunk_fwd_kernel_o` is offered three configs on this device (its `BKV_LIST` collapses with `check_shared_mem()`), and the rebuild adopted the best of them (`BK=128 BV=128 w8 s3` at 32 v-heads, `BK=64 BV=64 w4 s3` at 48). Forcing the tiles the list omits, on the recorded call:

| geometry | best forced tile | versus the entry the rebuild adopted |
| --- | --- | ---: |
| 32 v-heads | `BK32 BV128 w4 s2` | `1.369x` B1, `1.386x` B4, `1.369x` B16 |
| 48 v-heads | `BK32 BV128 w4 s2` | `1.462x` B1, `1.415x` B16 |

`BK=16` - the entry the earlier F0 round had hand-tuned, which the rebuild did not consider because it is outside fla's list - is not better on the current kernel (`0.976x` of the new entry at B16), so the new entry is not a repeat of the old one. Both tables now carry `BK=32 BV=128 w4 s2`.

The output check: forcing that tile against the adopted one on the same inputs gives a max relative difference of `4.4e-07` at 32 v-heads and bitwise equality at 48 v-heads, which is the accumulation-order change a tile change is allowed to make.

That this needed a separate probe is the process lesson of the round: rebuilding a table only from fla's candidate list silently drops a hand-found entry that is outside it. A rebuild should measure the previous entry against the new candidate before replacing it, and the forced-tile probe belongs to the round, not to a later investigation.

## FLA kernels that are at their limit

- `dqkg`'s tile: wider `BK` loses at every batch (best wider tile `0.976x` at B1, `0.819x` at B4), and the stage it was missing is now in the table.
- `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`: `BV=64` is `0.9635x` of `BV=32` at B16, so the collapsed `{16, 32}` list is already the right shape for this device.
- The `l2norm`, cumsum and `dv_local` kernels are tens of microseconds to 3 ms and already tuned.

## What FLA has queued upstream

The open PR stack from the FLA maintainer targets this family directly, so the next round should wait for or port these rather than duplicate them:

| PR | change | what it touches here |
| --- | --- | --- |
| #2031 | autotune `BK`/`BV` in `chunk_fwd_wy` | our W/U replacement (1.8x today). fla's own kernel gets the tiling choice it lacks |
| #2032 | fuse the single-CTA intra-chunk solve and the WY forward | `inter_solve` + `wy` launches |
| #2033 | fuse Q/K L2-norm forward and the `wy_dqkg` backward epilogue | `l2norm_*` launches and the largest kernel's epilogue |
| #2034 | fuse the inter-chunk state recurrence and the output projection forward | `fwd_kernel_h` + `chunk_fwd_kernel_o`, the two forward kernels the module profile ranks third and second among the forward cells |
| #2035 | fuse local `dv` into the reverse state scan backward | fla's `dhu`, the kernel we already replace |

When that lands, three things follow: the kernel names and keys change (the gate will report the missing ones and the tables need re-tuning), our `dhu` and `wy` replacements need re-measuring against the new FLA kernels, and #2034 may subsume the `fwd_o` entry by folding it into the state pass.

## Coverage gate

`~/tmp/test_no_unsloth/check_fla_table.py` installs a table, runs one GDN layer for a family at a batch, and compares the keys the step asked for with the table. Run it with `--tiled`, because that is the arrangement the step actually runs in: the patch expands query and key to the value heads before the cells see them, and a gate without it asks a question nobody asks at run time.
- asked / answered: every key the layer asked for must be served by a row, exactly or through the head-count alias,
- cached-config mismatch: the config the `Autotuner` ends up with must be the row's, which catches a hook that installs but loses to a cached autotune result,
- unused entries: rows no asked call resolves to (expected: the cumsum rows of the two other batches).

Current state, with `fla 0.6.1`, `triton 3.9` and the tiled patch installed:

```text
qwen35    B1:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 12, unused entries 4
qwen35    B4:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 2, unused entries 4
qwen35    B16: asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 2, unused entries 4
qwen4_exp B1:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 10, unused entries 4
qwen4_exp B4:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 2, unused entries 4
qwen4_exp B16: asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 2, unused entries 4
qwen4_35b B1:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 0, unused entries 4
qwen4_35b B4:  asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 0, unused entries 4
qwen4_35b B16: asked 12, answered 12, missing 0, cached-config mismatches 0, first-time applications 0, unused entries 4
```

`test_fla_tuning.py` pins the cheap half of this: the tables are well formed, the two 32-value-head families install the same table, `require_complete_qwen4_exp_fla` still distinguishes "not installed" from "installed and unused", and every kernel the tables name is still defined by the installed fla. The name check catches a kernel rename. Only the runtime gate catches a changed key.

## Reproducing

```bash
# tune or re-tune one model geometry at one batch (append --seed-from for neighbour seeding)
heavy-run -- python ~/tmp/test_no_unsloth/tune_gdn_fla_v2.py \
    --family qwen4_35b --batch 1 --output ~/tmp/test_no_unsloth/fla_qwen4_35b_b1.json

# one entry per key across the three batches, then the fresh paired verification
python ~/tmp/test_no_unsloth/combine_fla_batches.py --results b1.json b4.json b16.json --out combined.json
heavy-run -- python ~/tmp/test_no_unsloth/verify_fla_choice.py --family qwen4_35b --combined combined.json --results b1.json b4.json b16.json --batches 1,4,16 --output verify.json
python ~/tmp/test_no_unsloth/finalize_fla_choice.py --verify verify.json --combined combined.json --out final.json
python ~/tmp/test_no_unsloth/emit_fla_table.py --final final.json --results b1.json b4.json b16.json --out table.json --table _GDN_CONFIGS_32_VALUE_HEADS

# the gate, in the arrangement the step runs in
CLOCK=~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh
heavy-run -- $CLOCK run --target 2500 -- python ~/tmp/test_no_unsloth/check_fla_table.py \
    --families qwen35,qwen4_exp,qwen4_35b --batches 1,4,16 --tiled --output coverage.json
```

The families are `qwen35` (`Qwen3_5MoeGatedDeltaNet` at `~/models/qwen3.6/Qwen3.6-35B-A3B-APEX-I-Mini.gguf`), `qwen4_exp` (`Qwen4ExpTextGatedDeltaNet` at `~/models/qwen4/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` with its engram shard) and `qwen4_35b` (`Qwen4ExpTextGatedDeltaNet` at `~/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` with its engram shard). The layer is built from the checkpoint's GGUF metadata, so no weights are loaded.

## Artifacts

Under `~/tmp/test_no_unsloth/`: `fla_qwen4_35b_b{1,4,16}.json` (per-key screen and finalist measurements with every candidate's config), `fla_qwen4_35b_combined.json`, `fla_qwen4_35b_verify{,2}.json`, `fla_qwen4_35b_final.json`, `fla_qwen4_35b_table.{json,py.txt}`, the same set for `qwen4_exp` (`fla_recheck_qwen4_exp_b*.json`, `fla_qwen4_exp_*.json`) and for `qwen35` (`fla_recheck_qwen35_b*.json`, `fla_qwen35_*.json`), `fla_table_coverage{,2}.json` and `gate_deployed_all.json` (the gate in the tiled arrangement), `wy_dqkg_*.json` and `forced_fwd_o*_b*.json` (the forced-tile probes), and the scripts `tune_gdn_fla_v2.py`, `combine_fla_batches.py`, `verify_fla_choice.py`, `finalize_fla_choice.py`, `emit_fla_table.py`, `check_fla_table.py`, `probe_gdn_fla_keys.py`, `probe_wy_dqkg_tiles.py`, `probe_forced_tiles.py`.

## Evidence boundary

Every regret in this document is a paired measurement of one kernel call on this device (`AMD Radeon 8060S`, gfx1151, ROCm 10.3, torch 2.15, triton 3.9.0, fla 0.6.1), on the arguments a real GDN layer produces at S=2048. It is not a whole-layer or whole-step measurement: a kernel that changed by 1% here can matter or not matter depending on its share of the step, which is why the per-batch table is reported in kernel time and not in percent alone. The tables are exact-key data for this fla release. A new fla release, a new head count, or a new dtype needs its own measurement and the gate above is what says so.
