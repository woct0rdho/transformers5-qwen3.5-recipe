# Qwen4-Exp QSA Forward Kernels (gfx1151)

Status: deployed and gated. The forward path is the Gluon attention owner in `qwen4_exp_qsa_gluon.py` plus the fused RMSNorm + partial RoPE preparation kernel in `qwen4_exp_qsa_prep.py`. The retired Triton forward is kept only as history in the optimization log. This document owns the forward kernel contract, current design, and optimization log for `gfx1151` (RDNA3.5, 40 CUs, wave32, 64 KiB LDS/WG, 2 MiB L2, 32 MiB L3 MALL, ~210 GB/s LPDDR5 under load, 47.4 TFLOPS measured BF16 WMMA peak at 2500 MHz).

## Contract and indexer skip

| Property | Value |
| --- | --- |
| Models / geometry | `Qwen3.8-Flash-Next` (`HQ=24, HKV=2, G=12`, 12 layers) and `Qwen4-35B-A3B` (`HQ=16, HKV=2, G=8`, 10 layers) |
| Shapes | `S=2048` fixed, `D=256`, `rotary_dim=64`, `B in {1, 4, 16}`, BF16 inputs/outputs, FP32 softmax/LSE/accumulators |
| Semantics | Dense causal GQA, per-sample right-padding `key_end[B]`, RMSNorm `(1 + weight)`, partial RoPE(64), output `out * sigmoid(gate)` |
| Determinism | Strictly deterministic: no atomics, one owner per output element, bit-identical repeats and checkpoint replays |
| Fallback | None: unsupported shape/dtype/geometry raises. Right padding is native through `key_end` |

Indexer skip. At `S=2048` the indexer budget covers the whole chunk (`block_topk == max_complete_blocks == 512`), so the selected set is exhaustive for every query. The patched `Qwen4ExpTextAttention.forward` in `qwen4_exp_attention.py` replaces the whole module forward and calls the dense preparation/attention path directly. The indexer is never launched and no `[B, 1, S, S]` selection mask is materialised. The per-sample `key_end` bound comes from the model's compression mask cumulative counts (its last entry per sample. Dense masks are accepted for tests). The audit phase `qsa_indexer_skip` proves the premise on real shapes (fully visible and right-padded): the reference indexer's scattered selection is exactly the causal-minus-padding set. The earlier indexer short-circuit patch and sentinel are deleted. Only the audit premise remains.

## Current kernel design

The forward is two kernels:

### Preparation forward (`_qsa_prep_forward_kernel`, `qwen4_exp_qsa_prep.py`)

- Reads `q_proj_out [B, S, HQ, 512]` (query half `[:256]` only, no `chunk` copy) or `k_proj_out [B, S, HKV, 256]`, applies `(1 + weight)` RMSNorm in FP32 and partial RoPE over the first 64 dims, and writes contiguous BHSD `Q`/`K` plus the FP32 inverse RMS `invr [B, H, S]`. `v_proj_out` is never copied: the attention forward takes a `[B, HKV, S, 256]` transposed view (`v_proj_out.transpose(1, 2)`).
- Row layout: four uniform 64-wide blocks (`0:64`, `64:128`, `128:192`, `192:256`), so every load, reduction and store gets the same Triton layout. No cross-shape LDS conversions and zero barriers. The rotated pair `(d, d+32)` in the first block is formed with a partner load at `pair = d < 32 ? d+32 : d-32`. Both halves use `cos[d]`/`sin[d]` with a sign that flips at `d=32` (`r = y[d]*cos[d] + sign*y[pair]*sin[d]`, sign `-1` for `d<32`, `+1` for `d>=32`), which is exact for arbitrary `cos`/`sin` ([B or 1, S, 64]).
- Launch table: `BLOCK_M=8`, `num_warps=1`. Grid `(heads, sequence // BLOCK_M, batch)` - head axis fastest. The BSHD projection token stride is `24 KiB`, a multiple of 4 KiB. Putting the head axis fastest spreads concurrent programs across per-head offsets and removes most L2/DRAM set aliasing (see optimization log).
- `head_dim != 256` or `rotary != 64` is rejected. The QSA contract fixes both.

### Attention forward (`_qsa_forward_kernel` / `qsa_forward_gluon`, `qwen4_exp_qsa_gluon.py`)

- One program owns a query tile of `BM_TOK=16` positions across `HEAD_GROUP=4` query heads (64 logical rows), looping over causal key tiles `BLOCK_N=16` up to `min(start_m + BM_TOK, key_end)`. Both geometries share the kernel. `GROUP_SIZE = heads // kv_heads` is a constexpr and `head_group=4` divides both `G=12` and `G=8`.
- Warp layout: `4 M warps x 2 D warps = 8 warps` (16 rows x 128 dims per warp). The 256-wide head is split across 2 D-warps. `Q` and the FP32 `O` accumulator fit in 217 VGPRs with 0 spills, 24 KiB LDS, `waves_per_eu=0`. See the optimization log for why 4x2 beat 4x4 and the blocked 2x4 family.
- Score/softmax: base-2 online softmax (`exp2(s * scale * log2e - m_run)`), FP32 running max and denominator per logical row, FP32 `O` accumulator rescaled by `alpha`, `s = Q @ K^T` orientation with K/V loaded once into an `NW_D`-split 3D layout and reused across the 4 query heads. Interior tiles are mask-free. Diagonal/padded tiles apply the causal and `key_end` masks. Padded query rows still attend to the valid key prefix (their incoming gradient is zero, so the backward can skip them), and the forward writes every row and every LSE entry.
- Epilogue: one pass can write up to three outputs:
  - `pre_output`: BHSD `[B, HQ, S, 256]` pre-gate attention output (the backward's `O`).
  - `output`: BSHD `[B, S, HQ*256]` in the `o_proj` input layout, with `1 / (1 + exp(-gate))` fused before the BF16 store. `gate` is either a BSHD tensor or the `q_proj_out[..., 256:]` view.
  - `softmax_lse`: FP32 natural-log LSE `[B, HQ, S]`.
  In the checkpoint's discarded pass (`_SAVES_ENABLED=False`) only `output` is written. The recompute pass and eager training write `pre_output` and LSE as well.
- Deterministic: one program owns every output tile. No atomics and no workspace.

### Current resources and timings

Pinned clock (~2500 MHz), medians. Deployed config `QSA_FORWARD_CONFIG = {bm_tok:16, head_group:4, block_n:16, nw_m:4, nw_d:2, num_warps:8, waves_per_eu:0, reverse:True, rtz:False}`:

| shape | forward (RTNE, deployed) | effective rate | resource (B=1, HQ=24) |
| --- | ---: | ---: | --- |
| HQ=24 B=1 | 2.45 ms | 21.1 TF | `vgpr=217 priv=0 lds=24 KiB wmma=32 ds_load_b128=64 ds_load_u16=0` |
| HQ=24 B=4 | 9.42 ms | 21.9 TF | |
| HQ=24 B=16 | 37.31 ms | 22.1 TF | |
| HQ=16 B=1 | 1.70 ms | 20.2 TF | same kernel/layouts, `GROUP_SIZE=8` |
| HQ=16 B=4 | 6.40 ms | 21.5 TF | |
| HQ=16 B=16 | 25.23 ms | 21.8 TF | |

The preparation forward Q launch measures `0.394 / 1.557 / 6.169 ms` (HQ=24 B=1/4/16. The K launch runs the same kernel with 2 heads) and the fused layer forward (prep + attention) is `2.91 / 11.36 / 44.72 ms` at HQ=24 and `2.04 / 7.79 / 30.55 ms` at HQ=16.

## Validation

- Forward against the blockwise FP32 oracle: relative RMSE <= 0.0025, cosine >= 0.99999, LSE match. Padded `key_end` `7, 137, 1234, 2000`. Bit-identical repeats.
- Full layer/audit: `qsa_attention_equivalence` RMSE 0.0048, cosine 0.99999. Audit GATE PASS. 286 tests pass, pre-commit 4/4.
- All rows are stored, including padded query rows. Padded rows reproduce the valid-prefix softmax output.

## Optimization log

### Retired Triton forward (historical record)

The first project forward was a classic-Triton causal GQA kernel with fused gate/LSE, screened against SDPA, eager attention, ROCm `flash_attn`, and AITER's Triton `mha`. Winning launch table per batch: `head_group=4, BLOCK_M=16, BLOCK_N=16, num_warps=4, num_stages=1` (64 logical rows). Results at 2500 MHz:

| batch | SDPA (then) | eager | flash_attn | kernel no gate | kernel gate fused | speedup vs SDPA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32.07 ms | 30.14 ms | 3.38 ms | 3.58 ms | 3.91 ms | 8.2x |
| 4 | 126.96 ms | 118.87 ms | 12.63 ms | 10.65 ms | 12.24 ms | 10.4x |
| 16 | 508.73 ms | 475.50 ms | 50.33 ms | 41.96 ms | 50.48 ms | 10.1x |

Sweep findings kept for future kernels: `BLOCK_N=16` beat 8/32/64 (32/64 were 1.9x/3x slower at B=1). `num_stages=1` beat 2-4 by 1.7-4.7x. 2 and 8 warps were 3-5x slower than 4. `BLOCK_N=128` cannot fit (K+V would need 128 KiB of 64 KiB LDS). `waves_per_eu` was neutral. Two padding bugs were caught here: masked loads are required at `key_end`, and the mask-free loop upper bound must be rounded to whole tiles. Accuracy vs the FP32 oracle was RMSE 0.0019-0.0020, cosine 0.999998. The kernel was retired when the Gluon D-split owner replaced it.

Also found and fixed at this stage: `_key_end_from_mask` accepted only a dense `[B,1,Q,K]` mask while the model passes the `[B, S+1]` cumulative-count compression mask, so the patch was initially not running at all. The fix reads the per-sample bound from the counts' last entry. The old indexer short-circuit patch assumed the module forward returns a mask (it returns top-k indices), so it was deleted. The audit's `qsa_indexer_skip` premise check replaced it. The audit equivalence phase now builds the compression mask the same way the model does.

### Triton/Gluon codegen primitives (Stage 1)

Landed for the Gluon rewrite: `buffer_load`/`buffer_store` exported from `gl.amd.rdna3`/`rdna4` (direct `buffer_load_b128`/`buffer_store_*` on gfx1151). `gl.amd.hint.sched_barrier(allow=...)` accepts AMDGPU scheduling classes (`alu`, `valu`, `salu`, `mfma`/`wmma`, `vmem*`, `ds*`, `trans`). verified `AMDWMMALayout(v1, transposed=True)` -> `DotOperandLayout(0, ..., 16)` lowers in registers via `v_permlanex16_b32` + `v_perm_b32` (0 LDS, 0 barriers). 3D batched WMMA and swizzled/padded shared layouts reduce LDS conflicts. The paired fp32->bf16 `v_perm_b32` lowering for RTNE was left on the shelf: RTZ alone failed the gradient accuracy gates, so all deployed QSA kernels use RTNE (`rtz=False`). Earlier prototype numbers recorded with `rtz=True` (forward `2.20 / 8.56 / 33.98 ms` at HQ=24) are ~10% faster than the deployed RTNE numbers reported above. Paired RTNE lowering remains a deferred idea below.

### Gluon D-split forward (Stage 5)

Screened two D-split families plus a 2D no-D-split family:

| Variant | Outcome |
| --- | --- |
| `4 M x 2 D = 8` warps (16 rows x 128 dims/warp, `BN=16`) | Winner: 24 KiB LDS, 217 VGPR, 0 spills, `wpe=0`. 23.4-24.5 TF with `rtz=True`, 21.1-22.1 TF deployed RTNE. 2.20/8.56/33.98 ms prototype |
| `2 M x 4 D = 8` warps (32 rows x 64 dims/warp, `BN=32`) and `4 M x 4 D = 16` warps (32 rows x 64 dims/warp) | 4x4 measured 16.5 TF: the D-split reduction and extra barrier cost more than the occupancy bought. The 2x4 family (32 rows/warp) is blocked by a Gluon/LLVM non-surjective `SliceLayout` lowering for `alpha` |
| 2D no-D-split (4 warps) | ~19 TF, matched the shipped Triton forward. Rejected in favour of D-split |
| `8 M x 2 D = 16` warps (16 rows x 128 dims/warp, `BN=32/64`) | Not selected. 4x2 gave the best LDS/register balance |
| `BLOCK_N=128` | Does not fit 64 KiB LDS with K/V resident. `BN=16` stays |

Other screens: exact-skip vs lazy rescale, causal tile pairing, `P -> bf16` rounding, coalesced O store via LDS, and checkpoint Pass-1 gate fusion (`APPLY_GATE=True`, `SAVE_LSE=False`) were evaluated. The chosen configuration is the 4x2 8-warp owner above.

### Preparation forward optimization (Stage 3 follow-up)

- Root cause: the prep kernels moved BSHD tensors with token strides of multiples of 4 KiB (`q_proj`/`q_grad` 24 KiB, `dY` 12 KiB), causing severe L2/DRAM set/channel aliasing. Padding the row stride by 128-256 B in a controlled test sped the old prep forward `0.717 -> 0.283 ms` (2.5x) at B=1. External layouts cannot change, so the kernels make the head grid axis fastest. That alone gave `0.705 -> 0.487 ms` (1.45x) at B=1.
- Rewrite: replaced the old 32/32/128/64-dim block kernel (11 cross-shape `convert_layout`s and 43 static `s_barrier`s with LDS reductions) with four uniform 64-wide blocks. All loads, reductions and stores share one layout. Partner load at `d <-> d^32` forms RoPE, with `cos/sin[d]` and a sign flip at `d=32`. Launch table `BLOCK_M=8, num_warps=1`, grid `(heads, sequence//BLOCK_M, batch)`. Result: 0 barriers, 6 lightweight `convert_layout`s (five 64-wide weight broadcasts plus the `invr` store. No cross-block LDS reductions), 125 VGPR, 0 spills, 256 B shared.
- Measured preparation forward (Q, HQ=24, paired old -> new): B=1 `0.698 -> 0.394 ms` (1.77x), B=4 `2.714 -> 1.557 ms` (1.74x), B=16 `10.551 -> 6.169 ms` (1.71x). The fp32 sum tree changes by at most one bf16 ulp in the output. All accuracy/audit gates pass (audit loss 3.4879/3.4883 vs previous 3.4930/3.4933. `qsa_attention_equivalence` unchanged at RMSE 0.0048). The prep backward counterpart is in `plan_qwen4_exp_qsa_backward.md`.

### Remaining forward ideas (deferred)

| Idea | Expected gain | Notes |
| --- | ---: | --- |
| Paired RNE fp32->bf16 lowering in `~/triton` `ConvertFpCastOpToLLVM.cpp` | ~3-5% of fused chain (~4-8% of forward) | Current gfx1151 RTNE path converts one element at a time (software rounding sequence). RTZ packed path is ~11% faster on forward. Needs exact rounding/NaN semantics and lit tests. |
| Unblock forward 2x4 family (`SliceLayout` non-surjective LLVM failure for `alpha`) | ~5-15% of forward | Fix Gluon/LLVM slice-layout lowering or restructure the rescale. 4x2 remains chosen. |
| Fuse prep forward into attention forward | ~3-5% of fused chain | Removes prep-fwd kernel (~0.39 ms B=1, ~6.2 ms B=16 for Q) and BHSD Q/K materialisation. Higher complexity (norm/rope inside the forward tile layout). |
