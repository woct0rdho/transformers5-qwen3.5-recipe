# Qwen4-Exp QSA Backward Kernels (gfx1151)

Status: deployed and gated. The backward is the deterministic 5-GEMM path: `dK/dV`+`dS` and `dQ`-from-`dS` Gluon owners in `qwen4_exp_qsa_gluon.py`, plus the fused gate+Delta and prepared RoPE/RMSNorm-backward Triton kernels in `qwen4_exp_qsa_prep.py`. The old 7-GEMM `dQ` kernel and the Triton `dK/dV` owners are deleted. Their measurements are kept in the optimization log. This document owns the backward kernel contract, current design, and optimization log for `gfx1151` (RDNA3.5, 40 CUs, wave32, 64 KiB LDS/WG, 2 MiB L2, 32 MiB L3 MALL, ~210 GB/s LPDDR5 under load, 47.4 TFLOPS measured BF16 WMMA peak at 2500 MHz).

## Contract

| Property | Value |
| --- | --- |
| Models / geometry | `Qwen3.8-Flash-Next` (`HQ=24, HKV=2, G=12`, 12 layers) and `Qwen4-35B-A3B` (`HQ=16, HKV=2, G=8`, 10 layers) |
| Shapes | `S=2048` fixed, `D=256`, `rotary_dim=64`, `B in {1, 4, 16}`, BF16 gradients, FP32 Delta/accumulators |
| Forward state | pre-gate BHSD `O [B, HQ, S, 256]`, gated BSHD `y`, FP32 LSE `[B, HQ, S]`, per-sample `key_end[B]` int32 |
| Backward inputs / outputs | BSHD `dY`. Inputs `Q/K/V` BHSD (prepared from projections), frozen `(1 + weight)` norms and `cos/sin [B or 1, S, 64]`. Outputs `dQ`, `dK`, `dV` in the projection-gradient layouts (`q_grad`/`k_grad` BSHD `[B,S,H,512/256]`, `v_grad` BSHD `[B,S,HKV,256]`) and gate half of `q_grad` |
| Determinism | Strictly deterministic: zero atomics, fixed tile accumulation order, bit-identical repeats and checkpoint replays. The 5-GEMM path is bit-identical to the previous 7-GEMM path (before the prep-kernel reduction-tree change, which shifts prep outputs by at most one bf16 ulp). |
| Indexer | Never called. The forward's indexer skip is documented in `plan_qwen4_exp_qsa_forward.md` |
| Fallback | None. Unsupported shapes raise |

## Current kernel design

Five unique backward GEMMs are executed once each: `S = Q K^T` and `dP = dO V^T` are computed only in the `dK/dV` owner. `dV`, `dK` and `dQ` each take one GEMM. The backward runs in four launches: gate+Delta -> dK/dV (+dS workspace) -> dQ from dS -> prepared gradient epilogue. No atomics, no split-K reduction kernel, no recomputation of `S`/`dP` in the `dQ` owner.

### Gate + Delta kernel (`_qsa_gate_delta_kernel`, `qwen4_exp_qsa_prep.py`)

- Reads pre-gate `O` (BHSD), `dY` (BSHD), and the gate half of `q_proj_out`. Computes `s = sigmoid(gate)`, `dO = dY * s` (BHSD), `dGate = dY * O * s * (1 - s)` written in place into the gate half of the `q_proj` gradient buffer (BSHD), and `Delta = rowsum(dO * O)` (FP32 `[B, HQ, S]`). Padded query rows write exact zeros.
- Single `[BLOCK_M=16, 256]` tile per program, `num_warps=4`. Grid `(heads, sequence // 16, batch)` (head axis fastest). Masked loads return zero on padded rows, so the `do`/`dgate`/`delta` values are exact zeros there without extra selects. Stores still cover every row. One LDS reduction, no cross-shape layout conversions. Resources: 93 VGPR, 0 spills, 64 B LDS, 1 LDS-reduction barrier.
- This replaces the separate Delta kernel. The explicit attention test path in `qwen4_exp_qsa_attention.py` computes Delta with a torch rowsum, so no Triton Delta kernel remains.

### dK/dV + dS owner (`_qsa_dkdv_kernel` / `qsa_dkdv_gluon`, `qwen4_exp_qsa_gluon.py`)

- Grid `(key_tile, kv_head, batch)`. One program owns a 64-key tile and loops over the group's query heads (`GROUP_SIZE=12/8`) and causal query tiles (split interior/diagonal/padded loops). Orientation is `S = K @ Q^T` and `dP = V @ dO^T` (`[BN=64, BM=16]`), so `P` and `dS` convert to the WMMA A operand purely in registers (`v_permlanex16_b32` + `v_perm_b32`, no LDS/barrier).
- Warps: `4 BN x 4 D = 16` warps (`64` dims/warp), K/V loaded once into resident 3D batched `A3` layout registers. `dK`/`dV` FP32 accumulators in `MMAG` split 4x4 (32+32 VGPRs persistent). `Q`/`dO` are loaded once per query tile into a single 2D `[BM, D]` LDS buffer per operand (`order=[0,1]`, `max_phase=1`), used directly as the `BG` operand and viewed through `reshape([BM, NW_D, D_PER_WARP]).permute([1,2,0])` for the `B3` score/dP operand. `s_red`/`dp_red` are `[NW_D*BN, BM]` FP32 swizzled `vec=1, max_phase=16, order=[1,0]`.
- dS workspace: the bf16 `dS = P * (dP - Delta) * scale` tile that `dK = dS^T Q` consumes is also stored to a 2 KiB swizzled LDS staging buffer (`SwizzledSharedLayout(vec=1, per_phase=1, max_phase=8, order=[0,1])`) and, after the existing end-of-iteration barrier (zero added barriers), loaded in distributed `BLK_WS` layout and written transposed as `[16 Q, 64 KV]` row-major to a triangular workspace. The workspace has `2112` causal `(q_tile, kv_tile)` blocks per `(batch, head)` (`sum_{q=0}^{127}(floor(q/4)+1)`), 1024 bf16 each: 4.33 MB/head/batch = 104 MB at B=1 HQ=24, 1.66 GB at B=16 HQ=24, 1.11 GB at B=16 HQ=16. Padded/partial blocks are only written when touched. Fully padded query tiles are never read by the `dQ` owner.
- Launch table `QSA_DKDV_CONFIG`: `block_n=64, block_m=16, nw_n=4, nw_d=4, num_warps=16, waves_per_eu=8, reverse=True, rtz=False`. Resources (B=1 HQ=24): 192 VGPR, 50 KiB LDS, 128 B private, 31 spill slots, 9 static barriers. `wmma=48`.
- Timing (pinned clock, deployed RTNE): `7.70 / 28.78 / 109.55 ms` at HQ=24 B=1/4/16. `5.16 / 19.29 / 73.15 ms` at HQ=16 B=1/4/16.

### dQ-from-dS owner (`_qsa_dq_from_ds_kernel` / `qsa_dq_gluon`, `qwen4_exp_qsa_gluon.py`)

- One program owns a 4-query-head x 16-token tile (`M_TOTAL=64`) and computes `dQ = dS^T K` as one GEMM. Grid `(heads/4, sequence/16, batch)`.
- `4 M x 4 D = 16` warps (`64` dims/warp). Reads the four head blocks `[16 Q, 64 KV]` from the workspace into an 8 KiB LDS A tile, streams the matching K tile in four 16-key chunks into a 32 KiB LDS K tile (each 16 x 256 bf16), and runs four k-steps with `AG`/`BG` operand loads. Swizzled layouts: `SMEM_K = vec 4, max_phase 16, order [0,1]`. `SMEM_A = vec 8, max_phase 8, order [1,0]`. The key-tile accumulation order is fixed (`0..q_tile//4`), so results are deterministic.
- Launch table `QSA_DQ_CONFIG`: `bm_tok=16, head_group=4, block_k=64, nw_m=4, nw_d=4, num_warps=16, waves_per_eu=0, reverse=True, rtz=False, k_vec=4, k_phase=16, a_vec=8, a_phase=8`. Resources: 122 VGPR, 0 spills, 40 KiB LDS, 2 static barriers, `wmma=16`. 3 WGs/WGP at `wpe=0`.
- Fully padded query tiles (`start_m >= key_end`) skip the workspace read. The store zeroes padded rows explicitly (`tok_ok` mask), so padded `dQ` rows are exact zeros.
- Timing: `1.05 / 3.93 / 15.51 ms` at HQ=24 B=1/4/16. `0.73 / 2.65 / 10.37 ms` at HQ=16 B=1/4/16 (26.6 TF at B=16 HQ=24).

### Prep backward kernel (`_qsa_prep_backward_kernel`, `qwen4_exp_qsa_prep.py`)

- Reads the raw projection view (`q_proj_out` first half or `k_proj_out`), BHSD `dQ`/`dK` from the attention owners, `invr`, weights, `cos/sin`. Recomputes `x_norm = x_raw * invr` directly rather than inverting RoPE and dividing by `(1 + weight)` (the checkpoint contains `1 + weight == 0` dims, bf16 `-1.0`, where that inverse is undefined and produced NaNs). RoPE gradient uses the general transpose `dy1 = c1*dx1 + s2*dx2`, `dy2 = c2*dx2 - s1*dx1`, implemented with a partner load `dx[pair]` and `sin[pair]`. RMSNorm backward accumulates `dot = sum(g * x_norm)` in FP32 and writes `dx_out = invr * (g - x_norm * dot/256)` directly into the first half of the BSHD `q_grad`/`k_grad` buffer.
- Four uniform 64-wide blocks, `BLOCK_M=16, num_warps=1`, head-fastest grid `(heads or kv_heads, sequence//16, batch)`. No barriers, no LDS layout conversions. The K launch also transposes `dV` (BHSD) into `v_grad` (BSHD) via `TRANSPOSE_V=True`. The Q launch has `TRANSPOSE_V=False`.
- Timing for the Q launch (HQ=24, paired old -> new): `1.128 -> 0.674 ms` B=1, `4.322 -> 2.584 ms` B=4, `17.535 -> 10.178 ms` B=16. (`gate+Delta`: `1.345 -> 0.861`, `5.331 -> 3.404`, `21.268 -> 13.660 ms`.)

### Ordering, workspace, and current results

`backward`: gate+Delta (`dO`, `dGate`, `Delta`) -> dK/dV+dS (writes `dK`, `dV`, `dS`) -> dQ from dS (writes `dQ`) -> prep backward (RoPE/norm backward into `q_grad`/`k_grad`/`v_grad`, including `dV` transpose). The full layer backward is deterministic with zero atomics. Checkpoint replay reproduces byte-identical outputs.

| shape | old 7-GEMM backward | new 5-GEMM backward | speedup | dK/dV+dS | dQ-from-dS |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQ=24 B=1 | 11.69 ms | 8.75 ms | 1.336x | 7.70 ms | 1.05 ms |
| HQ=24 B=4 | 44.48 ms | 32.71 ms | 1.360x | 28.78 ms | 3.93 ms |
| HQ=24 B=16 | 172.54 ms | 125.05 ms | 1.380x | 109.55 ms | 15.51 ms |
| HQ=16 B=1 | 7.91 ms | 5.89 ms | 1.343x | 5.16 ms | 0.73 ms |
| HQ=16 B=4 | 29.82 ms | 21.94 ms | 1.359x | 19.29 ms | 2.65 ms |
| HQ=16 B=16 | 115.23 ms | 83.52 ms | 1.380x | 73.15 ms | 10.37 ms |

Paired same-process medians at the pinned clock (2487-2500 MHz. Old path measured with the same `rtz=False` rounding). The full fused layer chain (prep + attention + gate/Delta) is `13.00 / 50.51 / 193.82 ms` at HQ=24 B=1/4/16 and `8.84 / 33.89 / 130.44 ms` at HQ=16. Detailed validation: bit-identical `dK/dV/dQ` to the old 7-GEMM path for both geometries and `key_end` `2048/7/137/1234/2000` (including mixed B=4) with a NaN-poisoned workspace proving only written blocks are read. Deterministic repeats. Audit GATE PASS, missing 0, nonfinite 0, `qsa_attention_equivalence` RMSE 0.0048 / cosine 0.99999. 286 tests pass, pre-commit 4/4.

## Optimization log

### Baseline audit (2500 MHz)

Measured per layer (`diag_qsa_current.py`, HQ=24/HKV=2 unless noted): AITER Triton FA fwd `3.85/15.76/61.65 ms`, bwd `83.03/370.72/1454.66 ms`. Shipped QSA fwd (no gate) `2.85/10.82/42.32 ms`. Shipped delta `0.55/3.40/17.99 ms`. Shipped dq `16.03/63.83/110.89 ms`. Shipped `dkdv_gluon` `21.08/84.03/335.94 ms`. Shipped reduce `0.13/0.71/2.74 ms`. Shipped QSA bwd sum `37.79/151.97/467.56 ms`. HQ=16 AITER: fwd `2.47/10.38/40.50 ms`, bwd `55.92/252.47/983.40 ms`. Shipped ISA bottlenecks (HQ=24 B=1): fwd 256 VGPR/292 B private/32 KiB LDS. Delta 256 VGPR/616 B private/512 B LDS. dq 256 VGPR/1800 B private/32 KiB LDS at B1/4. dkdv_gluon 256 VGPR/1348 B private/50 KiB LDS/320 `ds_load_u16_d16`/1.6 KB+ spills.

### Retired 7-GEMM Triton backward (historical record)

The first Triton backward was three kernels (`_qsa_delta_kernel`, `_qsa_dq_kernel`, `_qsa_dkdv_kernel`) + split-query reduction for the KV owner: Delta rowsum. dQ owner per (query tile, head group, batch) recomputing `S`, `P`, `dP`, `dS` then `dQ += dS K`. dK/dV owner per (key tile, KV head, batch) looping query heads/tiles, computing `S`, `P`, `dP`, `dS`, `dV += P^T dO`, `dK += dS^T Q`. Each output element had one owner. Measured results vs SDPA/eager/ROCm `flash_attn`/AITER Triton (`bench_qsa_backward.py`, HQ=24):

| batch | SDPA | eager | flash_attn | AITER Triton | kernel fwd+bwd | kernel bwd |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 238.09 | 245.39 | 82.71 | 78.70 | 34.14 | 30.99 |
| 4 | 799.73 | 835.49 | 567.43 | 327.47 | 133.93 | 122.58 |
| 16 | 3203.47 | 3359.90 | 2201.36 | 1212.40 | 529.80 | 484.30 |

Winning launch table then: dQ `4x16`, `BN=16`, 4 warps, 1 stage. dK/dV `BN=16 x BM=32`, 2 warps, 1 stage, split 4 (query-range split + deterministic FP32 partial reduction, worth 9% at B=1). Rejected: splitting dK/dV into two launches (35.3 vs 32.0 ms), diagonal branch (31.58 vs 30.83 ms), inner unroll x2 (40.50 vs 30.93 ms), larger `BLOCK_N/M`, more warps/stages (1.2-3x slower), split head dimension across programs (needs extra score reduction), `maxnreg` (unsupported keyword).

Two real bugs fixed: `dS` scale used `scale*log2e` instead of plain softmax scale (gradients 44% too large), and the eager test's visibility mask was broadcast wrongly. A later padding-store bug: owners wrote only keys below `key_end` from `torch.empty_like`, so padded rows carried recycled values into the next kernel and caused gradient-norm spikes (measured 1e3-1e6 vs 0.39). Fixed by zeroing skipped rows in the reduction/store path (allocator-primed test `test_qsa_backward_padding_rows_are_zero`). All these Triton kernels were later deleted.

### dK/dV owner: Triton diagnosis -> Gluon rewrite

Mode decomposition of the Triton dK/dV owner at B=1 (`BLOCK_N=16, BLOCK_M=32, warps=2, split=4`. Full 22.99 ms): free-loads (Q/dO hit L1) 7.67 ms (66.6% streaming share). Loads-only 2.97 ms (floor). No-elementwise 25.01 ms (slower). No-dots 37.50 ms (slower). Transposed accumulators 30.41 ms (slower). Compiled ISA per loop body (shipped bn16/bm32/w2): 2946 instructions, 64 wmma, 8 exp2, 200 `ds_load_b128`, 467 scratch/spill accesses, 128 `v_perm_b32`, 256 VGPR/511 spill slots. All larger configs also hit the 256-VGPR ceiling and spilled 400-2531 slots.

Streaming model: bytes = `S^2 * H * 512 / BLOCK_N`, independent of `BLOCK_M`. At B=1, `BN=16` reads 3.17 GB of Q+dO (15.3 ms at 207 GB/s practical DRAM rate. 16 -> 32 -> 64 -> 128 cuts traffic to 3.17/1.59/0.79/0.40 GB). Live VGPR budget at `BN=32, BM=32, 4 warps` is ~320 VGPR/lane vs 256 available (dK 64 + dV 64 + K/V 64 + Q/dO 64 + p/dP/dS 24 + misc 40), and Triton's layout conversions add a second copy of tiles. Triton attempts: larger `BLOCK_N/M` best 26.04 ms vs 22.99 ms shipped (others 37-340 ms). `num_stages=2` no effect (56.66 vs 56.93 ms). Reloading K/V no effect. Transposed accumulators 30.41 ms. Split dK/dV 35.3 vs 32.0 ms. 8-bit dO rejected on accuracy. All larger-tile Triton configs stayed 1.2-3x slower.

The Gluon rewrite gave explicit layouts and LDS staging. Early `BN=16, BM=32` Gluon version: 19.77 ms vs Triton 23.33 ms at B=1 (+15.3%), 79.61 vs 91.33 ms at B=4 (+12.8%), 308.15 vs 362.09 ms at B=16 (+14.9%), bit-identical output. Gluon API findings kept for future kernels: layouts must be passed as `gl.constexpr` objects (Python lists are unhashable). `lse`/`delta` must be loaded in a slice of the score layout. A operands need explicit `DotOperandLayout(0, parent, 16)`. Legal warp bases depend on `num_warps`. Shared-memory `.permute([1,0])` transposes correctly. `gl.amd.rdna3.wmma` with explicit `AMDWMMALayout` is exact against torch matmul (RMSE 0).

Two bugs in the first Gluon port: missing `start_n` in key/value offsets (all programs raced on key tile 0. Caught by the `p=dS=1` suffix-sum test, worth keeping for rewrites), and removing the second iteration barrier made the kernel 60% slower (30.8 vs 19.4 ms), because on this target the barrier fixes the LDS read schedule. Larger `BLOCK_N=32` in this early design overflowed 64 KiB LDS (36.8 ms best with convert path vs 19.8 ms). `BLOCK_N=64` did not fit. HIP fallback notes (RDNA3 wmma builtins, LDS staging, 15 waves/SIMD target) stayed on the shelf because Gluon proved complete.

### D-split Gluon dK/dV development (Stage 2)

RDNA3 `v_wmma_f32_16x16x16_bf16` replicates both A/B operands across lanes 0..15 and 16..31, so a `[16,256]` operand or FP32 accumulator costs 128 VGPRs/lane without D splitting. Splitting `D=256` across warps unlocks the wide-tile design: `4 BN x 4 D` = 16 warps, 64 dims/warp, `BN=64, BM=16`, K/V persistent in registers, dK/dV accumulators 96 VGPRs persistent, `SPLIT=1` (no workspace/atomics/reduction kernel). Earlier BN=16 Gluon design was 19.77 ms. D-split variants (HQ=24):

| Variant | B=1 | B=4 | B=16 | Key ISA / counter |
| --- | ---: | ---: | ---: | --- |
| Shipped Gluon dkdv (`BN=16`, split 4) | 21.08 ms (4.89 TF) | 84.03 ms | 335.94 ms | 256 VGPR, 1348 B spills, 320 `ds_load_u16_d16`, 50 KB LDS |
| V1 D-split 4x4 `BN=64` (unswizzled LDS, 4x Q/dO B3 loads) | 22.82 ms (4.52 TF) | 89.40 ms | 339.37 ms | 190 VGPR, 0 spills, 83.3% LDS bank conflicts |
| V3 1x Q/dO load, unswizzled LDS (`max_phase=1`) | 22.28 ms (4.63 TF) | 87.23 ms | 330.97 ms | 186 VGPR, 0 spills, 83.3% conflicts |
| V4 swizzled `q_row`/`s_red` (`s2d v2 p8, qcol p2`) | 7.42 ms (13.89 TF) | 28.41 ms | 107.02 ms | 192 VGPR, 42.9% conflicts |
| V4 + `s_red` `vec=1, max_phase=16` | 6.30 ms (16.37 TF) | 23.76 ms | 90.77 ms | 28.2% conflicts, 192 VGPR, 148 B spills |
| V4 final (`s2d v1 p16, qcol p1, wpe=8, split=1`) | 6.29 ms (16.39 TF) | 23.76 ms | 90.32 ms | 3.35-3.72x faster than shipped. 28.2% conflicts, L2 13.7% |
| V4 final, HQ=16, HKV=2 | 4.25 ms (16.17 TF) | 15.85 ms | 60.48 ms | same kernel/layouts, `GROUP_SIZE=8` |

Key findings: `SPLIT=4` unnecessary even at B=1 (split=1 6.30 vs 7.56 ms. Removes the 536 MB FP32 workspace and reduce kernel). BHSD O/dO 5-6% faster than BSHD (90.88 vs 95.87 ms at B=16, 6.30 vs 6.56 ms at B=1). `LDSBankConflict` is the dominant lever (fixing unswizzled `q_row`/`s_red` cut 331 -> 107 ms. `s_red` vec1/phase16 cut another 10%. Unswizzled `q_col` phase1 cut another 5%). Reverse-q vs forward-q identical within noise now (L3 absorbs the 2.1 MB working set. Kept as flag). Note: V4 prototype timings above used `rtz=True`. Deployed kernels keep `rtz=False` (RNE) because RTZ failed gradient accuracy gates, costing ~14% on dK/dV. All 5-GEMM paired comparisons below are against the deployed RTNE 7-GEMM kernels.

### Gate+Delta, prep backward, and zeroed norm weights

- `1 + weight == 0` dims exist in the real checkpoint (bf16 `-1.0`, e.g. layer 6 `q_norm` and layer 8 `k_norm`). Recovering `x_norm = RoPE^{-1}(Q) / (1 + weight)` is undefined there and caused NaNs in `dK`/`dQ` (578 non-finite parameters in audit). Fix: prep backward reads raw `q_proj_out`/`k_proj_out` and computes `x_norm = x_raw * invr`. The general RoPE transpose handles unstructured cos/sin. No division by `1 + weight` remains. Prep backward rejects trainable norm weights in grad mode.
- Gate backward + Delta + gate-half of `q_grad` were fused into one kernel (removing the separate Delta kernel and the `cat`/transpose copies).
- Prep-kernel aliasing fix: the prep kernels (gate+Delta and prep backward, plus prep forward in the forward doc) moved BSHD tensors whose token strides are multiples of 4 KiB (`dY` 12 KiB, `q_proj`/`q_grad` 24 KiB), causing severe L2/DRAM set/channel aliasing. Padding row strides 128-256 B in a controlled test sped gate+Delta `1.351 -> 0.631 ms` (2.1x) and prep forward 2.5x at B=1. Since layouts cannot change, all prep kernels use a head-fastest grid `(heads, token_blocks, batch)`: gate+Delta `1.345 -> 0.861 ms` (1.56x), prep bwd `1.128 -> 0.674 ms` (1.67x) at B=1. Gate+Delta was retuned to `BLOCK_M=16, warps=4` and dropped redundant `tl.where` selects. Prep backward was rewritten as four uniform 64-wide blocks (`BLOCK_M=16, warps=1`), removing 11 static barriers and cross-shape `convert_layout`s (4 lightweight weight-broadcast `convert_layout`s remain, 0 barriers, 256 VGPR, 84 B private). Paired timings (HQ=24):

| kernel | B=1 old -> new | B=4 old -> new | B=16 old -> new |
| --- | ---: | ---: | ---: |
| gate + Delta | 1.345 -> 0.861 ms (1.56x) | 5.331 -> 3.404 ms (1.57x) | 21.268 -> 13.660 ms (1.56x) |
| prep bwd (Q) | 1.128 -> 0.674 ms (1.67x) | 4.322 -> 2.584 ms (1.67x) | 17.535 -> 10.178 ms (1.72x) |

- Summation-tree change from the 64-wide blocks shifts prep outputs by at most one bf16 ulp (audit losses 3.4879 / 3.4883 vs 3.4930 / 3.4933 before. `qsa_attention_equivalence` RMSE 0.0048 unchanged. All gradient gates pass).

### Deterministic 5-GEMM backward (Stage 6)

- Decomposition: old backward recomputed `S` and `dP` in both owners (7 GEMMs). Since the `dK/dV` owner already forms the exact bf16 `dS` tile consumed by `dK = dS^T Q`, it writes that tile (no extra rounding) to the triangular workspace and the new `dQ` owner computes `dQ = dS^T K` as one GEMM: 5 GEMMs total, no atomics, no reduction kernel.
- dK/dV changes: replaced separate `q_row_3d`/`do_row_3d` and `q_col_2d`/`do_col_2d` with one 2D LDS buffer per Q/dO operand viewed as `B3` via `reshape(...).permute(...)`, saving 16 KiB LDS and 2 stores per tile pair to make room for the 2 KiB `dS` staging buffer. The staging store/load uses the existing end-of-iteration barrier, so zero barriers were added. Current resources: 192 VGPR, 50 KiB LDS, 128 B private, 31 spill slots.
- dQ owner: one 4-head x 16-token GEMM (`M=64`). First implementation with unswizzled LDS was bank-conflicted (5.39 ms at B=1. Profiler showed 61% `SQ_WAIT_INST_LDS` and 62% `SQ_WAIT_INST_VMEM` wave cycles). Swizzling to `k_vec=8,k_phase=8,a_vec=8,a_phase=8` cut it to 1.51 ms. `k_vec=4,k_phase=16,a_vec=8,a_phase=8` plus `waves_per_eu=0` (122 VGPR, 0 spills, 40 KiB LDS, 3 WGs/WGP) reached 1.05 ms B=1 / 15.51 ms B=16 (26.6 TF). A `waves_per_eu=8` cap (2 WGs/WGP) was ~40% slower.
- Paired A/B (deployed RTNE, pinned 2487-2500 MHz): the table in "Ordering, workspace, and current results" above gives 1.336-1.380x speedup across B=1/4/16 and both geometries. Workspace sizes: 104 MB at B=1 HQ=24. 1.66 GB at B=16 HQ=24. 1.11 GB at B=16 HQ=16.
- Correctness: bit-identical `dK/dV/dQ` vs old 7-GEMM path for both geometries, full and padded `key_end` `7/137/1234/2000` and mixed B=4, with a NaN-poisoned workspace confirming only written blocks are read. Deterministic repeats. Audit GATE PASS.
- Measurement notes: the pin ramps to 2500 MHz over a few seconds. Warmup loops must synchronize every launch (an unsynchronized loop only enqueues launches and makes the following sync look like a hang). Final numbers use synced warmup and interleaved A/B rounds with `pp_dpm_sclk` checked at 2487-2500 MHz.

### Remaining ideas (deferred)

| Idea | Expected gain | Notes |
| --- | ---: | --- |
| Paired RNE fp32->bf16 lowering in `~/triton` `ConvertFpCastOpToLLVM.cpp` | ~3-5% of fused chain (~5-8% of dK/dV) | Current gfx1151 RTNE path converts one element at a time. RTZ packed path is ~12-15% faster on dK/dV. Needs exact rounding/NaN semantics and lit tests. |
| Double-buffer / pipeline the `dQ`-from-`dS` owner | 10-20% of dQ (~1-2% of fused chain) | 1.05 ms B=1 / 15.51 ms B=16. 2 barriers per 64-key tile and synchronous A/K loads. ~135 GB/s DRAM traffic at B=16. |
| Fuse prep backward into dQ/dK/dV epilogues | ~4-6% of fused chain | Removes prep-bwd kernel (~0.67 ms B=1, ~10.2 ms B=16 for Q) and BHSD dQ/dK write+read. High complexity (RMSNorm reduction, RoPE pair exchange in MMAG D-split, BSHD writes, dV transpose). |
| Deduplicate `dS` staging stores in `dK/dV` owner | ~1-2% of fused chain | Staging writes replicated `dS` 4x into 2 KiB LDS (~0.45-0.52 ms B=1, ~4.2 ms B=16). Needs replicated-layout store/warp-id support. |
| Coalesced `dQ` output store via LDS | <0.5% of dQ | Current epilogue stores via MMAG scalar b16 stores once per program. Tiny. |
| Batch-chunked `dS` workspace | memory only (no speed gain) | 1.66 GB at B=16 HQ=24 (1.11 GB HQ=16). Chunking to ~400 MB costs extra launches. |
