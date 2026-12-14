# Qwen4-Exp GatedDeltaNet Backward Plan

The backward half of the recurrent layer's kernel work. The forward half, including the layout argument and the checkpoint contract, is in `plan_qwen4_exp_gdn_forward.md`. This document shows the current kernel design first, then the optimization log, then what is left.

## Production contract

The target is the backward of `Qwen4ExpTextGatedDeltaNet` (36 of the 48 layers, sequence 2048, hidden 2560, 16 key heads, 48 value heads, head dimension 128, conv width 4, BF16 activations with an FP32 recurrent state) and of `Qwen3_5MoeGatedDeltaNet` at 32 value heads with a `silu` gate. As on the forward side, only the shapes this repository trains have to work and every dimension is a constexpr.

Three constraints shape it:
- The backward begins with the recompute of the layer's forward. Everything in the forward plan therefore runs inside the backward phase too, and the state the forward saved (`h`, `v_new`, `w`, `A`, `QK`) is what the backward consumes instead of re-deriving it.
- Determinism is required. The audit's step-to-step comparisons and the checkpoint replay depend on it, which rules out atomics and any split reduction without a fixed ownership order. `dq` and `dk` are collapsed over the value heads by a separate kernel with a fixed order for that reason.
- The value-head convention stays llama.cpp's tiled order (`gdn_tiled_value_heads.py`), gated by `require_tiled_value_heads`.

Acceptance is the audit's gates (losses, clip norms, gradient gates, warm step time), not bitwise equality: reordering accumulation inside a tolerance is expected.

## The kernel pipeline

Per (chunk, head) unless noted, in launch order after the recomputed forward:
- `_hm_bwd_dv_dhu_qk_kernel` - one reverse pass over the `NT` chunks per (value tile, value head), producing both `dv` and `dh`. Per chunk, for the state gradient: `dv = 2^(g_n - g) k^T dhu + (strict_tril(QK^T 2^(g_j - g_i)) scale) do`, which is the state path plus the intra-chunk correction, and then `dhu = 2^(g_n) dhu + (2^g scale q)^T do + w^T dv`. It consumes the saved `QK`, which is what makes the fusion pay: without it `dv_local` and `bwd_dhu` each recompute `k q^T` per value tile, 12x redundant.
- `_hm_bwd_wy_dqkg_kernel` - the whole chunk in one program, in two loops. The outer loop over the value tiles accumulates `dA = dvb v_new^T` and `ds = do v_new^T` and writes `dv2 = beta dvb`. The inner loop over the K blocks accumulates `dq`, `dk` and `dkgb` and emits `dg` and `dbeta`. `beta` is folded into `dA^T` rather than into `k`, so `k` is used unchanged by all three dots.
- `_hm_reduce_dqdk_kernel` - collapses `dq`/`dk` from `[B, HV, T, K]` to `[B, H, T, K]` over the `G` tiled value heads in a fixed order. It is a pure traffic kernel at 100% of the roofline. Writing the compact tensors inside `wy_dqkg` through an atomic-free epilogue was measured at 48.9 ms against 38.06 plus 5.16 and rejected.
- `_prep_conv_bwd_kernel` - the transposed conv with its three-row halo, the SiLU backward, the L2-norm backward and the FP32 `dw` partials, all in one pass over `mixed`.
- `_prep_gate_bwd_kernel` - the gate and `beta` gradients, recomputing `g` in registers and reversing the log2 cumsum with `scale = 1 / ln 2`.
- `_prep_reduce_kernel` - the deterministic partial reductions for `d_conv_w`, `d_a_log` and `d_dt_bias`.

The norm's backward is `_hm_rms_norm_gated_bwd_kernel` (one program per (token, group of value heads), reading token-major `dy` and `z` and head-major `o`, writing head-major `do` and token-major `dz`), plus `_hm_rms_norm_gated_dw_kernel`, which runs only when the norm weight is trainable and accumulates `[BG, D]` partials per token block so the reduction stays deterministic.

`dg` is the exact `dL/d(g_log2_cs)`, i.e. `ln 2` times `dL/d(g_raw_cs)`, which is the Jacobian `_prep_gate_bwd_kernel` inverts. FLA's backward returns the raw-scale form and drops both factors, which is why its own reverse cumsum runs with `scale=None`.

### The per-kernel budget

Per launch at `HV=48 B=16`, isolated, pinned at 2500 MHz, from `bench_kernel_budget.py`. `GB` is the unique DRAM traffic and `roof ms` is that traffic at 208 GB/s, the measured LPDDR5 peak under load.

| stage | kernel | GB | roof ms | measured ms |
| --- | --- | ---: | ---: | ---: |
| core | `_hm_bwd_dv_dhu_qk_kernel` | 2.42 | 11.6 | 16.16 |
| core | `_hm_bwd_wy_dqkg_kernel` | 4.90 | 23.6 | 38.06 |
| core | `_hm_reduce_dqdk_kernel` | 1.07 | 5.2 | 5.16 |
| prep | `_prep_conv_bwd_kernel` | 2.01 | 9.7 | 10.15 |
| prep | `_prep_gate_bwd_kernel` | 0.03 | 0.1 | 0.13 |
| prep | `_prep_reduce_kernel` | 0.04 | 0.2 | 0.32 |
| norm | `_hm_rms_norm_gated_bwd_kernel` | 2.02 | 9.7 | 9.90 |

`reduce_dqdk` and the preparation are at their rooflines. `wy_dqkg` is 1.61x its own and is the largest gap in the layer, 14.5 ms. `dv_dhu` is 1.39x, 4.6 ms.

### The ISA

`audit_gdn_isa.py`, reading the compiled `.amdgcn` of the deployed configurations:

| kernel | VGPR | spills | scratch | `v_wmma` | `ds_load_u16` | `ds_load_b128` | `buffer_gl0_inv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `_hm_bwd_dv_dhu_qk_kernel` | 216 | 0 | 0 | 28 | 192 | 72 | 0 |
| `_hm_bwd_wy_dqkg_kernel` | 255 | 16 | 8 B | 38 | 321 | 68 | 0 |
| `_hm_reduce_dqdk_kernel` | 89 | 0 | 0 | 0 | 0 | 0 | 0 |
| `_prep_conv_bwd_kernel` | 91 | 0 | 0 | 0 | 0 | 0 | 0 |
| `_prep_gate_bwd_kernel` | 174 | 0 | 0 | 0 | 64 | 0 | 0 |
| `_hm_rms_norm_gated_bwd_kernel` | 79 | 0 | 0 | 0 | 0 | 0 | 0 |

`wy_dqkg` is at the 256-VGPR ceiling with 16 spills. That, not its bytes, is why it is 1.61x its roofline. The `u16` in it are deliberate: taking them to zero measured the kernel from 36.6 to 39.2 ms (see `## Rejected`).

### The checkpoint contract

What the backward consumes is written by the recompute pass, not by the discarded outer pass: `gdn_core.checkpoint_context_fn` marks the outer pass and `gdn_core_head_major` then lets the kernels skip writing `h` and `v_new`, worth 6.5 ms a step at `HV=48 B=16`. The buffers are still allocated in both passes because `torch.utils.checkpoint` requires the two passes to save the same tensor metadata. The forward plan's `### The checkpoint contract` has the mechanism.

## Optimization log

### The head-major round

FLA's backward no longer runs at all: `chunk_gated_delta_rule_bwd`, its `_dhu` and `_wy_dqkg` halves and the gate cumsum backward are replaced by the kernels above, and the launchers that swapped single kernels inside FLA's autograd function (`gdn_bwd_dhu.py`, `gdn_wu_recompute.py`) are deleted with their tests. What the round changed, in the order the measurements decided it:
- `dv_local` is fused into `bwd_dhu` through the saved `QK`, not by brute force. The naive fusion without `QK` measured 30.65 ms against 23.5 for two separate kernels. With `QK` the fused form is 16.16 for both.
- `beta` is folded into `dA^T` rather than into `k`. The `dA^T (k beta)` form needs a `beta`-scaled `k` as a dot operand, which costs a BF16 conversion plus an unswizzled LDS transpose per K block. `(dA beta)^T k` is computed once on the 64x64 tile before the loop.
- The `dq`/`dk` collapse is its own kernel, for the reason in the pipeline above.
- `dv` is no longer used as scratch. The kernel used to overwrite its `dv` input with `dvb` to carry the tile into the second loop and also write `dv2 = beta dvb`. The second loop now recovers `dvb = dv2 / beta`, which removes a 0.40 GB store, one buffer, and the mutation of a caller's tensor. 39.22 to 38.06 ms.
- The norm's backward moved to one program per (token, head group) and `dw` became its own kernel: 14.27 to 9.90 ms, on its roofline.

### Layer-level result

Per layer per step at the deployed contract, both forward passes plus the backward, pinned at 2500 MHz. FLA runs its tuned table (`fla_tuning.configure_qwen4_exp_fla` / `configure_qwen35_fla`), so the baseline is FLA at its best.

| shape | FLA 0.6.1 | ours | ratio (99% gap CI) |
| --- | ---: | ---: | --- |
| `HV=32 B=1` | 43.28 ms | 8.53 ms | `5.07x` `[4.96, 5.20]` |
| `HV=48 B=1` | 58.82 ms | 11.89 ms | `4.95x` `[4.83, 5.07]` |
| `HV=32 B=4` | 188.48 ms | 31.64 ms | `5.96x` `[5.89, 6.02]` |
| `HV=48 B=4` | 268.55 ms | 44.92 ms | `5.98x` `[5.88, 6.07]` |
| `HV=32 B=16` | 780.73 ms | 122.45 ms | `6.38x` `[6.33, 6.42]` |
| `HV=48 B=16` | 1102.57 ms | 173.04 ms | `6.37x` `[6.34, 6.40]` |

The backward is the larger half and the larger ratio: at `HV=48 B=16` the discarded outer pass is 39.9 ms, the recompute 46.4 and the backward 86.3, against FLA's 1102.6 total. FLA's backward re-derives the whole forward inside `chunk_bwd` and then runs `dv_local`, `dhu`, `wy_dqkg` and a separate gate cumsum backward. Ours saves the layer's intermediates and runs three kernels.

### Sweeps that found nothing

- `wy_dqkg` over `BK` and `BV` in `{16, 32, 64}` and 4/8/16 warps, eighteen configurations: `bk=32 bv=32 w8` at 38.06 is the best. `bv=16` only won while the `dv` scratch store was still there.
- `bwd_dv_dhu` over `BV` in `{16, 32, 64}` and 4/8/16 warps at one and two stages: the shipped `BV=32`/8 warps at 16.16 is the best. `BV=16` is 16.57, `BV=64` at 16 warps is 20.22.

Both kernels' Triton knobs are exhausted. What is left in them is layout and register pressure.

### Rejected

Recorded so they are not re-attempted:
- `dvb` resident in registers. Keeping `dvb [64, 128]` FP32 live to avoid the round trip needs 859 spilled VGPRs, 2.7 KB of scratch, and runs 76.30 ms against 39.22. It does fit in 16 KB of LDS, which is the Gluon item below.
- A GVA-collapsed `dq`/`dk` epilogue inside `wy_dqkg`: 48.9 ms against 38.06 plus 5.16, because `QK`, `KK`, `dA` and `ds` are all live at that point and spill.
- Splitting `wy_dqkg` into an intra kernel and a state kernel: the intra half alone was 10.4 ms and the state half re-reads `do`, `dvb` and `v_new` once per K block, so the pair is slower than the single program.
- Widening `ReduceDataDuplication` and `LowerLoops` for K-contiguous staging of every RDNA WMMA operand: `u16` goes 321 to 1 and the kernel 36.6 to 39.2 ms.
- Fusing the recompute forward into `_prep_conv_bwd`: they are in different phases. The conv forward produces `q`, `k` and `v`, the core forward consumes them, and only then does the conv backward run, so a single kernel cannot span both and the one read of `mixed` a fusion would save is not available.

## Correctness gates

`test_gdn_core.py` gates all six gradients (`o`, `dq`, `dk`, `dv`, `dg`, `dbeta`) against FLA autograd at `rrmse < 6e-3`, for both gate conventions, `H=16` with `HV` in `{4, 32, 48}`, and `T` in `{100, 256}` so the row masks are exercised rather than bypassed. `test_checkpointed_real_gdn_layer_matches_eager_and_is_deterministic` then re-checks every parameter and input gradient of a real `Qwen4ExpTextGatedDeltaNet` and a real `Qwen3_5MoeGatedDeltaNet` at `rrmse < 1.2e-2` under the deployed checkpoint contract, and asserts bit-for-bit determinism across repeated runs.

Model level: `audit_qwen3_5_training_step.py` and `audit_qwen4_exp_training_step.py` must reach `GATE PASS` with `second_backward` reporting no missing, non-finite or zero gradients. Current: Qwen3.6-35B-A3B 3.2444 for the first measured update, Qwen3.8-Flash-Next 3.4922.

## Measurement protocol

Same protocol as the forward plan: shader clock pinned at 2500 MHz through `~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 2500 -- <command>`, statistical promotion per `~/evotensile/docs/noisy_measurements.md` with the pairwise gap CI at `z = 2.576`, and the same harnesses in `~/tmp/test_no_unsloth/` (`bench_gdn_layer.py` for the layer, `bench_kernel_budget.py` for the per-kernel table, `audit_gdn_isa.py` for the ISA, `sweep_recurrence.py` for the two sweep tables above).

## What remains

Ranked by gain per unit of effort at `HV=48 B=16`, per step of 173.0 ms:
- A Gluon `wy_dqkg` with `dvb` resident in LDS: 6 to 8 ms. 38.06 ms against a 23.6 roofline, 255 VGPR and 16 spills, and the kernel is one tile away from the tile widths that lose. `dvb [64, BV]` is 16 KB in LDS: store it once in the first loop and read it in the second, and the `dv2` store becomes the only DRAM traffic. The same kernel can write `A^T`, `dA^T` and `ds^T` into LDS layouts whose `order` makes the reads `ds_load_b128`, which is what would let `BK` and `BV` grow to 64 and halve the remaining redundant reads. This is the only place in the layer where the answer is a language rather than a configuration.
- Fusing `bwd_dv_dhu` and `bwd_wy_dqkg` so `dh` never reaches DRAM: 8 to 16 ms. `dh` is 0.805 GB written and 0.805 GB read, `wy_dqkg` is its only consumer, and `dv_dhu` already walks every chunk in reverse in one program, so the fusion is a loop-body merge. Fused unique traffic would be 5.71 GB against 7.32 for the pair, a 27.5 ms roofline against 54.2 measured. Register pressure is the risk, and the LDS-carried state of the item above is what makes it plausible. It subsumes that item.
- Transposed staging in `bwd_dv_dhu`: 1 to 2 ms. 16.16 against 11.6, no spills. The kernel reads `q^T` and `w^T` with `o_k[:, None] + o_t[None, :] * K` addressing, which is 128 B segments against the 256 B a contiguous row gives. A Gluon version can load them untransposed into LDS and dot against a shared layout whose order is chosen for the read.
- A `rocprof` attribution of the ~7 ms a step that is neither kernel nor launch. The isolated per-kernel table sums to 39.8 (discarded pass) + 46.3 (recompute) + 79.8 (backward) = 165.9 ms, against 173.0 measured, so the unexplained share is 4% and plausibly launch and allocation overhead. Earlier rounds put this gap at 26 to 35 ms on stale per-kernel numbers, which is why a persistent workspace was once the first item on the list. At 7 ms it is not worth building anything on until a `rocprof` run says what it is.
- `KK` in BF16 and `solve_from_kk` parallelism are shared with the forward side and listed there: 1.6 ms and 1.5 to 3.6 ms.

The deferred projection and LoRA work is on the forward side's note: `in_proj_qkv` and `in_proj_z` are one packed Q4_K `[2048, 12288]` tensor, `torch_ggml_ops` already has a `_grouped_mmq_pair_*` family a dense 12288-row fusion could reuse, and any fused LoRA matmul has to leave its saved weights in the layout `peft` expects.

HIP kernels are written only if a Gluon kernel above lands correct in layout and pipeline but still sits above its roofline for a reason that is specifically instruction selection. Nothing in the layer is in that state, and the two instructions the earlier HIP plan was built on do not exist here: `global_load_lds_dwordx4` is gated to `HasGFX950Insts`, Triton's `amdgpu.buffer_load_to_local` requires CDNA3 or CDNA4, and the RDNA3.5 ISA carries only the byte, half and dword forms of `global_load_lds`, so a 16-byte direct-to-LDS copy would be four instructions against `buffer_load_dwordx4` plus `ds_write_b128`'s two. `ds_load_tr16_b128` is GFX1250 and CDNA4 only.
