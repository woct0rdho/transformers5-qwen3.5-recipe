# Qwen4-Exp GatedDeltaNet Forward Plan

The forward half of the recurrent layer's kernel work. The design is `gdn_core.py` plus `gdn_fused_prep.py`. The backward half is `plan_qwen4_exp_gdn_backward.md`. This document shows the current kernel design first, then the optimization log that got there, then what is left.

## Production contract

The forward of `Qwen4ExpTextGatedDeltaNet` is the target: 36 of the 48 layers, sequence length 2048, hidden size 2560, 16 key heads, 48 value heads, head dimension 128 for both, conv width 4, BF16 activations with an FP32 recurrent state. `Qwen3_5MoeGatedDeltaNet` (Qwen3.6-35B-A3B) runs the same kernels with 32 value heads and a `silu` gate.

Only the shapes this repository trains have to work, so every dimension is a constexpr: `NT = 32` chunks of 64, `H/HV = 1/2` and `1/3`, no variable lengths, no tail chunk. A geometry the kernels cannot serve raises at install time in `gdn_fused_prep._validate_site`, and a call they cannot take raises at call time.

Four constraints are not negotiable:
- Every forward runs twice per step. All decoder layers are checkpointed with `torch.utils.checkpoint(use_reentrant=False)`, so the layer's forward executes once for the output and once inside the backward as the recompute. Forward work is worth double wall time, and the pass whose graph is thrown away must not write the state it computes (see `### The checkpoint contract`).
- The value-head convention stays llama.cpp's tiled order (`gdn_tiled_value_heads.py`, `require_tiled_value_heads`). It removes `out_proj`'s input gather and lets the projection run the native MMQ base.
- The `g` scale is the chunk-local log2 cumsum. `gdn_fused_prep` returns `g` already cumsummed and divided by `ln 2`, and the backward returns the exact Jacobian (`dg * ln 2`) so the reverse cumsum inverts it. Both conventions are pinned against FLA.
- The path stays deterministic. Anything that makes a kernel's output depend on scheduling is out. Reordering accumulation inside a tolerance is fine.

## The kernel pipeline

`fused_prep(mixed, conv_weight, a, b, a_log, dt_bias)` produces the head-major operands, then `gdn_core_head_major(q, k, v, g, beta)` produces `o`, and `rms_norm_gated_head_major(o, z, weight)` produces the token-major `y` that `out_proj` consumes.

Head-major `[B, H/HV, T, D]` is the whole win. Token-major `[B, T, HV, 128]` has row stride `HV * 128 * 2 B` = 8,192 B at `HV=32` and 12,288 B at `HV=48`, both exact multiples of 4,096, which aliases the L2 sets and DRAM banks and measures 90 GB/s against 211 GB/s in head-major. Every tensor in the pipeline is head-major except the two that a token-major projection consumes.

Six kernels, in launch order, each one program per (chunk, head) unless noted:
- `_prep_conv_fwd_kernel` - 4-tap register shift-window causal conv, SiLU, split into `q, k, v`, then the one-warp-per-row L2 norm, written head-major. Grid `(2H + HV, T/128, B)`, one warp per program.
- `_prep_gate_fwd_kernel` - `g` and `beta` in one coalesced 2D pass, with the chunk-local log2 cumsum fused in. Grid `(T/64, B)`.
- `_hm_compute_qk_kk_kernel` - `QK = q k^T` and `KK = k k^T`, once per key head, into FP32 `[B, H, NT, 64, 64]`. This is the kernel that removes the value-head redundancy: without it the `V/BV = 4` value tiles and the `G = 3` value heads each recompute both products, 12x the WMMA.
- `_hm_solve_from_kk_kernel` - inverts `I + strict_tril(KK * beta * exp2(g_i - g_j))` for one (chunk, value head) directly from `KK`, in IEEE FP32: four 16x16 diagonal blocks by substitution, then the 64x64 Schur merge. Output `A` is BF16 `[B, HV, NT, 64, 64]`.
- `_hm_fwd_wy_kernel` - `w = A (k beta 2^g)` and `u = A (v beta)` for one (chunk, value head), the whole K block as one tile.
- `_hm_fwd_ho_qk_kernel` - `fwd_h` and `fwd_o` in one pass over the `NT` chunks, for one (value tile, value head), holding the state as two `[64, BV]` FP32 halves. Per chunk: `v_new = u - w h` (the two `w` halves against the two state halves), then `o = scale (2^g q h + strict_tril(QK 2^(g_i - g_j)) v_new)`, then the state update `h = 2^(g_n) h + (2^(g_n - g) k)^T v_new`. `SAVE_STATE` decides whether `h` and `v_new` are written.

Then the norm: `_hm_rms_norm_gated_fwd_kernel` runs one program per (token, group of value heads), because `z` and `y` are token-major. It writes `y` and the FP32 `rstd [B, T, HV]`.

### The per-kernel budget

Per launch at `HV=48 B=16`, isolated, pinned at 2500 MHz, from `bench_kernel_budget.py`. `GB` is the unique DRAM traffic the launch requires and `roof ms` is that traffic at 208 GB/s, the measured LPDDR5 peak under load.

| stage | kernel | GB | roof ms | measured ms |
| --- | --- | ---: | ---: | ---: |
| prep | `_prep_conv_fwd_kernel` | 1.34 | 6.5 | 6.61 |
| prep | `_prep_gate_fwd_kernel` | 0.01 | 0.05 | 0.13 |
| core | `_hm_compute_qk_kk_kernel` | 0.54 | 2.6 | 2.75 |
| core | `_hm_solve_from_kk_kernel` | 0.34 | 1.6 | 3.40 |
| core | `_hm_fwd_wy_kernel` | 1.54 | 7.4 | 9.00 |
| core | `_hm_fwd_ho_qk_kernel` | 1.35 / 2.56 | 6.5 / 12.3 | 12.06 save=0, 18.56 save=1 |
| norm | `_hm_rms_norm_gated_fwd_kernel` | 1.21 | 5.8 | 5.83 |

Everything except `solve_from_kk` (2.0x its roofline) is within 1.3x of its roofline. The norm and the preparation are on it. `_prep_gate_fwd_kernel`'s 0.13 ms is launch-bound rather than bandwidth-bound, which is why it is the one row far from its own roofline and irrelevant to the total. The two forward passes plus the backward add up to 173.0 ms per layer per step at this shape (39.9 + 46.4 + 86.3), against FLA's 1102.6.

### The ISA

`audit_gdn_isa.py`, reading the compiled `.amdgcn` of the deployed configurations:

| kernel | VGPR | spills | scratch | `v_wmma` | `ds_load_u16` | `ds_load_b128` | `buffer_gl0_inv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `_prep_conv_fwd_kernel` | 58 | 0 | 0 | 0 | 0 | 0 | 0 |
| `_prep_gate_fwd_kernel` | 111 | 0 | 0 | 0 | 0 | 0 | 0 |
| `_hm_compute_qk_kk_kernel` | 104 | 0 | 0 | 32 | 0 | 80 | 0 |
| `_hm_solve_from_kk_kernel` | 256 | 326 | 211 B | 0 | 0 | 176 | 0 |
| `_hm_fwd_wy_kernel` | 192 | 0 | 0 | 16 | 0 | 32 | 0 |
| `_hm_fwd_ho_qk_kernel` | 210 | 0 | 0 | 28 | 0 | 88 | 0 |
| `_hm_rms_norm_gated_fwd_kernel` | 68 | 0 | 0 | 0 | 0 | 0 | 0 |

`buffer_gl0_inv` is zero everywhere, which is the Triton barrier fix in the log below. The `solve` spills are structural: four 16x16 FP32 inverses plus a 64x64 merge tile are 4,096 scalars, and one warp holds 128 per lane. It still beats the two- and four-warp forms (3.40 against 3.52 and 4.10 ms) because those spread each substitution over several warps and pay an LDS round trip per step.

### The checkpoint contract

`gdn_core_head_major` decides what to write from two flags: `_SAVES_ENABLED` and `torch.is_grad_enabled()`. `torch.is_grad_enabled()` alone cannot make the decision, because with `use_reentrant=False` the discarded outer pass and the recompute run with grad enabled in both.

`gdn_core.checkpoint_context_fn` is the `context_fn` the trainers and audits pass to `gradient_checkpointing_kwargs`. It marks the outer pass, which then allocates `h` and `v_new` but lets the kernels skip writing them: 1.21 GB of writes at `HV=48 B=16`, measured at 6.5 ms a step (`p1` 46.38 to 39.88 ms). The buffers are still allocated because `torch.utils.checkpoint` compares the metadata of the tensors each pass saves and rejects a block whose save list differs. The recompute reads nothing from the discarded pass's copies.

## Optimization log

### The head-major round

The layout was the bottleneck, not the arithmetic. Converting the whole pipeline to head-major, sharing `QK`/`KK` per key head, fusing `fwd_h`/`fwd_o`, keeping the chunk-local cumsum inside the gate kernel, and letting the preparation write head-major directly took the layer from FLA's 1102.6 ms to 173.0 at `HV=48 B=16`. The three structural decisions:
- `QK` and `KK` are computed once per key head, which removes 12x redundant WMMA and costs one 2.75 ms kernel. They are 134 MB each in FP32 at `B=16` and read from L2 by all twelve consumers.
- `fwd_h` and `fwd_o` are one pass. Splitting them wrote `h` (0.81 GB) and `v_new` (0.40 GB) and read them back, so fusing removes a 1.21 GB round trip. On the save=1 path that is 2.56 GB against 3.77.
- The preparation writes head-major at no cost, because `D = 128` is the contiguous axis within a row and the row index becomes the token.

### Tile and launch sweeps

- `fwd_wy` at `BD=128` with 16 warps: 9.00 ms, 16 WMMA, no `ds_load_u16`, 192 VGPR, no spills. `BD=32` at 8 warps was the earlier winner at 11.54. The whole-K tile builds the `(k * scale)` and `(v * beta)` operands once instead of four times, and that is what removed the 256 `ds_load_u16` the earlier round had blamed for the 1.56x gap.
- The gated norm at one token per program over 16 value heads: 5.83 against 7.91 ms. `z`, `y`, `dy` and `dz` are token-major, so tiling a chunk of tokens at a fixed head left four of the six streams strided by `HV * D` and ran at 113 GB/s. A token across a head group is one contiguous run of `2 * BG * D` bytes. `BG` is the widest power of two that divides the head count (16 at `HV=48`, 32 at `HV=32`).
- `fwd_ho` over `BV` in `{16, 32, 64}` and 4/8/16 warps at one and two stages: the shipped `BV=32`/8 warps is 18.59 and the best alternative is 18.34, a wash. `num_stages=2` is 17.18 against 10.77 at 8 warps on the save=0 path, because multi-buffering only adds LDS pressure to a bandwidth-bound recurrence.

### Rejected

Recorded so they are not re-attempted:
- `BD=64` in `fwd_wy` at 8 warps: 16.60 ms against 11.54 at `BD=32`, because of 78 spilled VGPRs. At 16 warps the winner is the whole-K tile above.
- Folding the chunk's row scale into `A`'s columns instead of into `k` and `v`, so both dot operands are plain loads. It removes the elementwise products and costs accuracy: `A` is already BF16, so rounding `A * scale` drops the scale's low bits in every element where rounding `k * scale` drops them once per column, and `o`'s `rrmse` against FLA moves from inside the `3e-3` gate to `3.53e-3`.
- `BV=64` or `BV=128` in `fwd_ho`: 13.13 and 45.54 ms against 10.77 at `BV=32` on the save=0 path.
- Pointer-transposed `A` loads (`A_base + o_t[None, :] * BT + o_t[:, None]`) to trigger `InThreadTranspose`: 2.5 ms slower than `tl.trans(tl.load(...))`.
- Widening `ReduceDataDuplication` and `LowerLoops` so every RDNA WMMA operand gets K-contiguous LDS staging: it removed the `u16` almost entirely (321 to 1 in `wy_dqkg`) and the kernel went 36.6 to 39.2 ms. The shipped rule is the narrower one that only fires when the register layout already writes scalars along the fast axis.
- The token-major preparation and FLA's chunk rule, with their fallbacks. `fused_prep` takes no `expand_qk`, `cumsum_g` or `head_major`. It always writes head-major and always folds the cumsum.

## What the single path removed

The layer now has exactly one implementation, so everything that existed only to support a second one is gone. The parts that matter for a future kernel change:
- `fused_prep` takes no `expand_qk`, `cumsum_g` or `head_major`, and the four preparation kernels lost the `EXPAND_QK`, `HEAD_MAJOR`, `CUMSUM_G` and `G` constexprs with the branches behind them.
- `gdn_core_head_major` takes `g` already cumsummed and always returns the log2-cumsum Jacobian, so `g_is_cumsum_log2`, `SCALE_DG_BY_LN2` and `_hm_cumsum_g_kernel` are gone.
- `KEEP_INTERMEDIATES` only ever reached FLA's `disable_recompute`. `configure_fused_preparation` lost the parameter, and the decision is the checkpoint marker plus `torch.is_grad_enabled()`.
- The gated-norm patches are gone from `qwen4_exp_fused_norms` and `qwen3_5_fused_norms`: those sites call `gdn_core.rms_norm_gated_head_major` directly.
- A geometry the kernels cannot serve raises from `_validate_site` at install time instead of being skipped and counted, and a call they cannot take (a decode cache, a packed batch) raises at call time.
- `configure_*_fla` is no longer called by any trainer or audit, because no FLA GatedDeltaNet kernel runs. `fla_tuning.py` and `test_fla_tuning.py` stay: the tables are the baseline every ratio here is measured against, and `bench_gdn_layer.py` installs the matching table before it times its `fla_layer` arm.

## Correctness gates

`test_gdn_core.py`:
- `test_gdn_core_head_major_matches_fla`: the core against FLA autograd, both gate conventions, `H=16` with `HV` in `{4, 32, 48}`, `T` in `{100, 256}` so the row masks are exercised. `cosine > 0.99999` and `rrmse <= 3e-3`, and `rrmse < 6e-3` on all five gradients.
- `test_rms_norm_gated_head_major_matches_fla`: `silu` and `sigmoid`, frozen and trainable weight, `T` in `{100, 256}`, against `LayerNormGatedFunction`'s `LayerNormGatedFunction.apply`, including the weight gradient.
- `test_checkpointed_real_gdn_layer_matches_eager_and_is_deterministic`: a real `Qwen4ExpTextGatedDeltaNet` at `HV=48` and a real `Qwen3_5MoeGatedDeltaNet` at `HV=32`, under `checkpoint(..., context_fn=checkpoint_context_fn)`: output and every parameter and input gradient against eager, then bit-for-bit determinism across repeated runs.
- `test_checkpoint_marks_only_the_discarded_pass`: the marker suppresses saves in the discarded pass, allows them in the recompute, and leaves eager training alone.
- `test_head_major_core_and_prep_no_memory_leak`: four checkpointed steps with zero per-step growth.

`test_gdn_fused_prep.py` pins the preparation against the model's own chain: the `causal_conv1d` hub kernel with `silu`, the tiled `repeat` broadcast, FLA's `l2norm`, and the fused cumsum, plus the install-time rejection for unsupported geometries and the call-time rejection for what the kernels do not serve.

Model level: `audit_qwen3_5_training_step.py` and `audit_qwen4_exp_training_step.py` must reach `GATE PASS` with the losses in their bands. Current: Qwen3.6-35B-A3B 3.2444, Qwen3.8-Flash-Next 3.4922 for the first measured update.

## Measurement protocol

Timings are taken with the shader clock pinned at 2500 MHz through `~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 2500 -- <command>`, which restores dynamic DPM on exit. `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` is why. Promotion is statistical, per `~/evotensile/docs/noisy_measurements.md`: log-time medians, robust scale `max(sd, 1.4826 * MAD, IQR / 1.349)`, `SE = 1.253314 * sigma / sqrt(n)`, pairwise gap CI at `z = 2.576`.

Harnesses, all in `~/tmp/test_no_unsloth/`:
- `bench_kernel_budget.py`: the per-kernel table. Its `% peak` column sums re-reads, so it can read above 100%. The measured milliseconds are what decisions use.
- `audit_gdn_isa.py`: the `.amdgcn` table. It reads `TRITON_CACHE_DIR` when set, so a fresh cache gives the deployed configurations only rather than every sweep candidate.
- `sweep_norm.py`, `sweep_kernel.py`, `sweep_recurrence.py`: the tile and warp sweeps quoted above.
- `check_checkpoint_contract.py`: what `torch.is_grad_enabled()` reports in each checkpoint pass, and what the marker does to it.

## What remains

Ranked by gain per unit of effort at `HV=48 B=16`, per step of 173.0 ms. Every Triton tile, warp and stage knob on this side has been swept. What is left is structural:
- `solve_from_kk`'s 2.0x roofline gap, 3.40 ms a launch and two launches a step: 1.5 to 3.6 ms. Either split each (chunk, value head) into four programs over the diagonal blocks with a merge kernel, or write it in Gluon with `warps_per_cta = [4, 1, 1]` over a `[4, 16, 16]` tensor so one warp owns one diagonal block. The measured spill count (326 VGPR, 211 B) is the evidence that one warp cannot hold the 64x64 state. The grid split has never been tried. Only warps and stages have.
- `KK` in BF16: 1.6 ms, halving a 0.34 GB read per launch. Only the pair `QK` and `KK` in BF16 was ever tested, and it failed the `o` gate at 3.27e-3. `KK` alone is untested.
- `fwd_ho` chunk pipelining: 1 to 2 ms, low confidence. 18.56 against a 13.6 roofline with no spills and no `u16`, so the gap is the serial 32-chunk dependency chain: a Gluon `gl.amd.warp_pipeline_stage` split could overlap the next chunk's loads with the current chunk's dots.
- `fwd_wy`'s residual 1.6 ms a launch: up to 1.5 ms, low confidence. At 192 VGPR, no spills, no `u16` and 1.22x roofline, what is left is LDS feed for `A` and the two dots.
- Our own kernel configurations are global constants. The `B=1` shapes have the weakest ratios (4.95x and 5.07x against 6.37x and 6.38x at `B=16`), so a per-geometry tile sweep may be worth 0 to 3 ms there.

The remaining backward items, including the Gluon `wy_dqkg` rewrite and the `dv_dhu` fusion that would take `dh` off DRAM, are in `plan_qwen4_exp_gdn_backward.md`. The projection and LoRA fusions are deferred: `in_proj_qkv` and `in_proj_z` are already one packed Q4_K `[2048, 12288]` tensor (`attn_qkv_gate`), so they are two MMQ calls over adjacent slices of one weight, and any fused LoRA matmul has to leave its saved weights in the layout `peft` expects.
