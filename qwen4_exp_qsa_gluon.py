"""Gluon owners for the dense QSA forward and deterministic 5-GEMM backward on gfx1151.

Every owner is a D-split batched-WMMA kernel. The 256-wide head dimension is split across `NW_D`
warps, which keeps the FP32 accumulators and resident operands inside the register file with zero
or small spills. `M` or the KV tile is split across the other warps, and each GEMM is a
batched `gl.amd.rdna3.wmma`. `P` and `dS` therefore reach the accumulation dots as A operands through
`permlanex16` + `v_perm_b32` (the wmma-v1 shortcut) instead of a shared-memory round trip. Shared tiles
are swizzled so wide LDS reads stay conflict free. The only LDS reduction is the D-split sum of the
score tile.

The backward executes the five unique GEMMs once: the dK/dV owner computes `S`, `dP`, `dV` and `dK`
and writes the bf16 `dS` tile it already formed for `dK` into a triangular per-call workspace, and
the dQ owner then computes `dQ = dS @ K` from that workspace as a single GEMM. Both owners are
deterministic: every output element is written by exactly one program, with no atomics and a fixed
accumulation order. The three owners cover the contract `S = 2048`, `head_dim = 256`,
`query/key head ratios in {8, 12}`, `batch in {1, 4, 16}`.
"""

from typing import Any

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_SUPPORTED_SEQUENCE_LENGTH = 2048
_SUPPORTED_HEAD_DIM = 256
_SUPPORTED_GROUP_SIZES = frozenset({8, 12})
_SUPPORTED_BATCHES = frozenset({1, 4, 16})

# Exact-shape launch tables.
# `forward`: 4 M warps x 2 D warps (16 rows x 128 dims per warp, 24 KiB LDS, 217 VGPR, 0 spills).
# `dkdv`: 4 KV warps x 4 D warps over a 64-key tile. One 2D Q/dO LDS buffer per operand viewed as
#   B3 by reshape+permute, the bf16 dS tile staged through a 2 KiB swizzled LDS buffer using the
#   existing end-of-iteration barrier (50 KiB LDS, 192 VGPR).
# `dq`: 4 M warps x 4 D warps over 4 query heads x 16 query tokens (one GEMM on stored dS, swizzled
#   K/A LDS, 24-27 TF at the pinned clock).
QSA_FORWARD_CONFIG: dict[str, Any] = {
    "bm_tok": 16,
    "head_group": 4,
    "block_n": 16,
    "nw_m": 4,
    "nw_d": 2,
    "num_warps": 8,
    "waves_per_eu": 0,
    "reverse": True,
    "rtz": False,
}
QSA_DQ_CONFIG: dict[str, Any] = {
    "bm_tok": 16,
    "head_group": 4,
    "block_k": 64,
    "nw_m": 4,
    "nw_d": 4,
    "num_warps": 16,
    "waves_per_eu": 0,
    "reverse": True,
    "rtz": False,
    "k_vec": 4,
    "k_phase": 16,
    "a_vec": 8,
    "a_phase": 8,
}
QSA_DKDV_CONFIG: dict[str, Any] = {
    "block_n": 64,
    "block_m": 16,
    "nw_n": 4,
    "nw_d": 4,
    "num_warps": 16,
    "waves_per_eu": 8,
    "reverse": True,
    "rtz": False,
}


def _check_geometry(query: torch.Tensor, key: torch.Tensor) -> None:
    if query.dim() != 4 or query.shape[-1] != _SUPPORTED_HEAD_DIM:
        raise ValueError("query must be rank-4 BHSD with head_dim 256")
    if query.shape[2] != _SUPPORTED_SEQUENCE_LENGTH:
        raise ValueError(f"sequence length must be {_SUPPORTED_SEQUENCE_LENGTH}")
    if (
        key.shape[2] != _SUPPORTED_SEQUENCE_LENGTH
        or key.shape[-1] != _SUPPORTED_HEAD_DIM
    ):
        raise ValueError("key must match the query sequence length and head dimension")
    group_size = query.shape[1] // key.shape[1]
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"query/key head ratio must be one of {sorted(_SUPPORTED_GROUP_SIZES)}, got {group_size}"
        )
    if query.shape[0] not in _SUPPORTED_BATCHES:
        raise ValueError(
            f"batch {query.shape[0]} is not one of {sorted(_SUPPORTED_BATCHES)}"
        )


def _stride_4d(t: torch.Tensor) -> tuple[int, int, int]:
    return t.stride(0), t.stride(1), t.stride(2)


def qsa_forward_gluon(
    query,
    key,
    value,
    gate,
    key_end,
    output,
    softmax_lse,
    *,
    pre_output=None,
    write_lse=True,
    config=None,
):
    """Causal GQA forward writing up to three outputs in one pass.

    `pre_output`: BHSD `[B, HQ, S, 256]` pre-gate attention output (the backward's `O`), written
      when given.
    `output`: BSHD `[B, S, HQ*256]` in the `o_proj` input layout, gated by `out * sigmoid(gate)`
      when `gate` is given.
    `softmax_lse`: `[B, HQ, S]` FP32 natural-log LSE, written when `write_lse` is true.

    `gate` is either the BSHD `[B, S, HQ*256]` gate or a `[B, S, HQ, 512]` fused projection view
    whose second half is the gate. Pass `output=None` and `write_lse=False` when only `pre_output`
    is needed (the checkpoint recompute pass), or `pre_output=None, write_lse=False` when only the
    gated output is needed (the discarded checkpoint pass).
    """
    _check_geometry(query, key)
    cfg = dict(QSA_FORWARD_CONFIG)
    if config:
        cfg.update(config)
    batch, heads, sequence, head_dim = query.shape
    layouts = _forward_layouts(
        cfg["block_n"],
        cfg["bm_tok"],
        cfg["head_group"],
        head_dim,
        cfg["nw_m"],
        cfg["nw_d"],
    )
    write_pre = pre_output is not None
    write_out = output is not None
    apply_gate = gate is not None and write_out
    if pre_output is None:
        pre_output = query
        s_pb = s_ph = s_pm = 0
    else:
        if tuple(pre_output.shape) != (batch, heads, sequence, head_dim):
            raise ValueError("pre_output must be BHSD [B, HQ, S, 256]")
        s_pb, s_ph, s_pm = _stride_4d(pre_output)
    if output is None:
        out_tensor = query
        s_ob = s_oh = s_om = 0
    else:
        if tuple(output.shape) != (batch, sequence, heads * head_dim):
            raise ValueError("output must be BSHD [B, S, HQ*256]")
        out_tensor = output
        s_ob, s_oh, s_om = output.stride(0), head_dim, output.stride(1)
    if gate is None:
        gate_tensor = query
        s_gb = s_gh = s_gm = 0
    else:
        if gate.dim() == 4:
            if (
                tuple(gate.shape) != (batch, sequence, heads, head_dim)
                or gate.stride(-1) != 1
            ):
                raise ValueError("a 4-D gate must be [B, S, HQ, 256]")
            s_gb, s_gh, s_gm = gate.stride(0), gate.stride(2), gate.stride(1)
        else:
            s_gb, s_gh, s_gm = gate.stride(0), head_dim, gate.stride(1)
        gate_tensor = gate
    lse_tensor = softmax_lse if softmax_lse is not None else query
    if softmax_lse is None:
        s_lb = s_lh = 0
    else:
        s_lb, s_lh = softmax_lse.stride(0), softmax_lse.stride(1)
    _qsa_forward_kernel[(heads // cfg["head_group"], sequence // cfg["bm_tok"], batch)](
        query,
        key,
        value,
        gate_tensor,
        key_end,
        pre_output,
        out_tensor,
        lse_tensor,
        *_stride_4d(query),
        *_stride_4d(key),
        *_stride_4d(value),
        s_gb,
        s_gh,
        s_gm,
        s_pb,
        s_ph,
        s_pm,
        s_ob,
        s_oh,
        s_om,
        s_lb,
        s_lh,
        SM_SCALE=1.0 / (head_dim**0.5),
        BM_TOK=cfg["bm_tok"],
        HEAD_GROUP=cfg["head_group"],
        BLOCK_N=cfg["block_n"],
        HEAD_DIM=head_dim,
        GROUP_SIZE=heads // key.shape[1],
        SEQUENCE_LENGTH=sequence,
        NW_D=cfg["nw_d"],
        REVERSE_Q=cfg["reverse"],
        APPLY_GATE=apply_gate,
        WRITE_PRE=write_pre,
        WRITE_OUT=write_out,
        SAVE_LSE=bool(softmax_lse is not None and write_lse),
        USE_RTZ=cfg["rtz"],
        **layouts,
        num_warps=cfg["num_warps"],
        num_stages=1,
        waves_per_eu=cfg["waves_per_eu"],
    )


def _do_strides(doutput: torch.Tensor, d: int) -> tuple[int, int, int]:
    """Return (batch, head, token) strides for a BSHD `[B, S, HQ*D]` or BHSD `[B, HQ, S, D]` gradient."""
    if doutput.dim() == 4:
        return doutput.stride(0), doutput.stride(1), doutput.stride(2)
    return doutput.stride(0), d, doutput.stride(1)


def _ds_block_count(sequence: int, bm_tok: int, block_k: int) -> int:
    ratio = block_k // bm_tok
    n_q = sequence // bm_tok
    return sum(q // ratio + 1 for q in range(n_q))


def qsa_ds_block_count(sequence: int) -> int:
    """Number of causal 16-query x 64-key dS blocks stored per (batch, head)."""
    return _ds_block_count(sequence, 16, 64)


def qsa_ds_workspace(
    batch: int, heads: int, sequence: int, device: torch.device
) -> torch.Tensor:
    """Allocate the triangular bf16 dS workspace consumed by the dK/dV and dQ owners."""
    return torch.empty(
        (batch, heads, qsa_ds_block_count(sequence), 64 * 16),
        device=device,
        dtype=torch.bfloat16,
    )


def _check_ds_workspace(
    ds_workspace: torch.Tensor,
    batch: int,
    heads: int,
    sequence: int,
    bm_tok: int,
    block_k: int,
) -> None:
    if ds_workspace.dim() != 4:
        raise ValueError("dS workspace must be rank-4")
    if ds_workspace.dtype != torch.bfloat16:
        raise ValueError("dS workspace must be bfloat16")
    if not ds_workspace.is_contiguous():
        raise ValueError("dS workspace must be contiguous")
    expected = (
        batch,
        heads,
        _ds_block_count(sequence, bm_tok, block_k),
        block_k * bm_tok,
    )
    if tuple(ds_workspace.shape) != expected:
        raise ValueError(
            f"dS workspace must be {expected}, got {tuple(ds_workspace.shape)}"
        )


def qsa_dkdv_gluon(
    query,
    key,
    value,
    doutput,
    delta,
    softmax_lse,
    key_end,
    dkey,
    dvalue,
    ds_workspace,
    *,
    config=None,
):
    """dK and dV for every 64-key tile, also writing the bf16 dS tile to `ds_workspace`.

    `doutput` may be BSHD or BHSD. `dkey`/`dvalue` are BHSD and are stored by the owning programs
    only. The `dS` tile formed for `dK` is staged through a small swizzled LDS buffer and written to
    the triangular workspace so the dQ owner can reuse it without recomputing `S` or `dP`.
    """
    _check_geometry(query, key)
    cfg = dict(QSA_DKDV_CONFIG)
    if config:
        cfg.update(config)
    batch, heads, sequence, head_dim = query.shape
    if value.shape != key.shape:
        raise ValueError("value must share the key shape")
    _check_ds_workspace(
        ds_workspace, batch, heads, sequence, cfg["block_m"], cfg["block_n"]
    )
    layouts = _dkdv_layouts(cfg["block_m"], head_dim, cfg["nw_n"], cfg["nw_d"])
    s_dob, s_doh, s_dom = _do_strides(doutput, head_dim)
    _qsa_dkdv_kernel[(sequence // cfg["block_n"], key.shape[1], batch)](
        query,
        key,
        value,
        doutput,
        delta,
        softmax_lse,
        key_end,
        dkey,
        dvalue,
        ds_workspace,
        *_stride_4d(query),
        *_stride_4d(key),
        *_stride_4d(value),
        s_dob,
        s_doh,
        s_dom,
        delta.stride(0),
        delta.stride(1),
        softmax_lse.stride(0),
        softmax_lse.stride(1),
        SM_SCALE=1.0 / (head_dim**0.5),
        BLOCK_M=cfg["block_m"],
        BLOCK_N=cfg["block_n"],
        HEAD_DIM=head_dim,
        GROUP_SIZE=heads // key.shape[1],
        SEQUENCE_LENGTH=sequence,
        NW_D=cfg["nw_d"],
        REVERSE_Q=cfg["reverse"],
        USE_RTZ=cfg["rtz"],
        HQ_TOTAL=heads,
        N_DS_BLOCKS=ds_workspace.shape[2],
        SMEM_DS=gl.constexpr(
            gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=8, order=[0, 1])
        ),
        BLK_WS=gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[2, 1],
                threads_per_warp=[8, 4],
                warps_per_cta=[4, 4],
                order=[0, 1],
            )
        ),
        **layouts,
        num_warps=cfg["num_warps"],
        num_stages=1,
        waves_per_eu=cfg["waves_per_eu"],
    )


def qsa_dq_gluon(ds_workspace, key, key_end, dquery, *, config=None):
    """dQ for every query tile from the stored bf16 dS blocks: `dQ = dS @ K`.

    The 4-query-head x 16-token tile is one GEMM on the stored `dS` tiles. The accumulation order
    over 64-key tiles is fixed, so the result is bit-identical across calls.
    """
    cfg = dict(QSA_DQ_CONFIG)
    if config:
        cfg.update(config)
    if key.dim() != 4 or key.shape[-1] != _SUPPORTED_HEAD_DIM:
        raise ValueError("key must be rank-4 BHSD with head_dim 256")
    if key.shape[2] != _SUPPORTED_SEQUENCE_LENGTH:
        raise ValueError(f"sequence length must be {_SUPPORTED_SEQUENCE_LENGTH}")
    if key.dtype != torch.bfloat16 or not key.is_contiguous():
        raise ValueError("key must be contiguous bfloat16")
    batch, kv_heads, sequence, head_dim = key.shape
    if ds_workspace.dim() != 4:
        raise ValueError("dS workspace must be rank-4")
    if ds_workspace.shape[0] != batch:
        raise ValueError("dS workspace batch does not match key")
    heads = ds_workspace.shape[1]
    if heads % cfg["head_group"] != 0:
        raise ValueError("query heads must be divisible by the head group")
    group_size = heads // kv_heads
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"query/key head ratio must be one of {sorted(_SUPPORTED_GROUP_SIZES)}, got {group_size}"
        )
    if batch not in _SUPPORTED_BATCHES:
        raise ValueError(f"batch {batch} is not one of {sorted(_SUPPORTED_BATCHES)}")
    _check_ds_workspace(
        ds_workspace, batch, heads, sequence, cfg["bm_tok"], cfg["block_k"]
    )
    if key_end.dtype != torch.int32 or tuple(key_end.shape) != (batch,):
        raise ValueError("key_end must be int32 [B]")
    if tuple(dquery.shape) != (batch, heads, sequence, head_dim):
        raise ValueError("dquery must match the query shape [B, HQ, S, 256]")
    if dquery.dtype != torch.bfloat16 or not dquery.is_contiguous():
        raise ValueError("dquery must be contiguous bfloat16")
    layouts = _dq_layouts(cfg["head_group"], head_dim, cfg["nw_m"], cfg["nw_d"])
    smem_k = gl.SwizzledSharedLayout(
        vec=cfg["k_vec"], per_phase=1, max_phase=cfg["k_phase"], order=[0, 1]
    )
    smem_a = gl.SwizzledSharedLayout(
        vec=cfg["a_vec"], per_phase=1, max_phase=cfg["a_phase"], order=[1, 0]
    )
    _qsa_dq_from_ds_kernel[
        (heads // cfg["head_group"], sequence // cfg["bm_tok"], batch)
    ](
        ds_workspace,
        key,
        key_end,
        dquery,
        *_stride_4d(key),
        BM_TOK=cfg["bm_tok"],
        HEAD_GROUP=cfg["head_group"],
        BLOCK_K=cfg["block_k"],
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        SEQUENCE_LENGTH=sequence,
        HQ_TOTAL=heads,
        N_DS_BLOCKS=ds_workspace.shape[2],
        REVERSE_Q=cfg["reverse"],
        USE_RTZ=cfg["rtz"],
        **layouts,
        SMEM_K=gl.constexpr(smem_k),
        SMEM_A=gl.constexpr(smem_a),
        num_warps=cfg["num_warps"],
        num_stages=1,
        waves_per_eu=cfg["waves_per_eu"],
    )


def _forward_layouts(
    bn: int, bm_tok: int, head_group: int, d: int, nw_m: int, nw_d: int
):
    nmb = nw_m.bit_length() - 1
    ndb = nw_d.bit_length() - 1
    m_total = bm_tok * head_group
    assert m_total % nw_m == 0
    rows_per_warp = m_total // nw_m
    assert rows_per_warp in (16, 32)
    m_tpw = rows_per_warp // 16  # M-tiles per warp (1 or 2)
    dpw = d // nw_d
    d_tpw = dpw // 16  # N-tiles per warp (4, 8, ...)
    tw = nw_m * nw_d

    # 3D score partial: [NW_D, M_TOTAL, BN]
    warp_bases_3d = [[0, 1 << i, 0] for i in range(nmb)] + [
        [1 << j, 0, 0] for j in range(ndb)
    ]
    mma_3d = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_3d,
        instr_shape=[16, 16, 16],
        rank=3,
    )
    a3 = gl.DotOperandLayout(0, mma_3d, 16)  # [NW_D, M_TOTAL, D_PER_WARP]
    b3 = gl.DotOperandLayout(1, mma_3d, 16)  # [NW_D, D_PER_WARP, BN]

    # 2D reduced score: [M_TOTAL, BN], replicated across nw_d warps
    warp_bases_s2d = [[1 << i, 0] for i in range(nmb)] + [[0, 0] for _ in range(ndb)]
    # For rows_per_warp = 32, reg_bases needs M-tile [16, 0]!
    reg_bases_s2d = [[16, 0]] if m_tpw == 2 else []
    mma_s2d = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_s2d,
        reg_bases=reg_bases_s2d,
        instr_shape=[16, 16, 16],
    )

    # 2D output accumulator: [M_TOTAL, D], each warp owns [rows_per_warp, dpw]
    reg_bases_g = ([[16, 0]] if m_tpw == 2 else []) + [
        [0, 1 << r] for r in range(d_tpw.bit_length() - 1)
    ]
    warp_bases_g = [[1 << i, 0] for i in range(nmb)] + [
        [0, d_tpw << j] for j in range(ndb)
    ]
    mma_g = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_g,
        reg_bases=reg_bases_g,
        instr_shape=[16, 16, 16],
    )
    ag = gl.DotOperandLayout(0, mma_g, 16)  # [M_TOTAL, BN]
    bg = gl.DotOperandLayout(1, mma_g, 16)  # [BN, HEAD_DIM]

    # Cooperative K/V tile layout for [BN, D] = [16 or 32, 256]: 16 bf16 per lane,
    # with warps split along D (and along BN for tw=8, BN=32).
    if tw == 16:
        blk_kv = gl.BlockedLayout([2, 4], [8, 4], [1, 16], [1, 0])  # BN=16
    elif tw == 8:
        if bn == 16:
            blk_kv = gl.BlockedLayout([2, 8], [8, 4], [1, 8], [1, 0])
        else:
            blk_kv = gl.BlockedLayout([4, 8], [4, 8], [2, 4], [1, 0])
    else:
        raise ValueError(f"unsupported tw={tw}")

    # LDS layouts:
    # k_row_3d: [NW_D, D_PER_WARP, BN] with colDim=1 (D_PER_WARP), rowDim=2 (BN), max_phase=8
    smem_krow_3d = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=8, order=[1, 2, 0]
    )
    # v_col_2d: [BN, HEAD_DIM] with colDim=0 (BN=16 or 32), rowDim=1 (D), unswizzled max_phase=1
    smem_vcol_2d = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=1, order=[0, 1]
    )
    # s_red_2d: [NW_D * M_TOTAL, BN] fp32 with vec=1, max_phase=16 (conflict-free)
    smem_s2d = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=16, order=[1, 0])

    return {
        "MMA3": gl.constexpr(mma_3d),
        "A3": gl.constexpr(a3),
        "B3": gl.constexpr(b3),
        "MMAS2D": gl.constexpr(mma_s2d),
        "MMAG": gl.constexpr(mma_g),
        "AG": gl.constexpr(ag),
        "BG": gl.constexpr(bg),
        "BLK_KV": gl.constexpr(blk_kv),
        "SMEM_KROW_3D": gl.constexpr(smem_krow_3d),
        "SMEM_VCOL_2D": gl.constexpr(smem_vcol_2d),
        "SMEM_S2D": gl.constexpr(smem_s2d),
    }


@gluon.jit
def _qsa_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    gate_ptr,
    key_end_ptr,
    out_pre_ptr,
    out_ptr,
    lse_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_km,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_gb,
    stride_gh,
    stride_gm,
    stride_pb,
    stride_ph,
    stride_pm,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    SM_SCALE: gl.constexpr,
    BM_TOK: gl.constexpr,
    HEAD_GROUP: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    SEQUENCE_LENGTH: gl.constexpr,
    NW_D: gl.constexpr,
    REVERSE_Q: gl.constexpr,
    APPLY_GATE: gl.constexpr,
    WRITE_PRE: gl.constexpr,
    WRITE_OUT: gl.constexpr,
    SAVE_LSE: gl.constexpr,
    USE_RTZ: gl.constexpr,
    MMA3: gl.constexpr,
    A3: gl.constexpr,
    B3: gl.constexpr,
    MMAS2D: gl.constexpr,
    MMAG: gl.constexpr,
    AG: gl.constexpr,
    BG: gl.constexpr,
    BLK_KV: gl.constexpr,
    SMEM_KROW_3D: gl.constexpr,
    SMEM_VCOL_2D: gl.constexpr,
    SMEM_S2D: gl.constexpr,
):
    log2e: gl.constexpr = 1.4426950408889634
    ln2: gl.constexpr = 0.6931471805599453
    scale2: gl.constexpr = SM_SCALE * log2e
    D_PER_WARP: gl.constexpr = HEAD_DIM // NW_D
    M_TOTAL: gl.constexpr = BM_TOK * HEAD_GROUP

    # Grid: dim0 = head_group (fast for L2 reuse), dim1 = q_tile, dim2 = batch
    head_group_id = gl.program_id(0)
    q_tile_raw = gl.program_id(1)
    batch = gl.program_id(2)
    n_q_tiles: gl.constexpr = SEQUENCE_LENGTH // BM_TOK
    q_tile = (n_q_tiles - 1 - q_tile_raw) if REVERSE_Q else q_tile_raw
    start_m = q_tile * BM_TOK

    key_end = gl.load(key_end_ptr + batch)
    kv_head = (head_group_id * HEAD_GROUP) // GROUP_SIZE
    head_lo = head_group_id * HEAD_GROUP

    # A3 index vectors [NW_D, M_TOTAL, D_PER_WARP]
    qd_a = gl.arange(0, NW_D, layout=gl.SliceLayout(1, gl.SliceLayout(2, A3)))
    qm_a = gl.arange(0, M_TOTAL, layout=gl.SliceLayout(0, gl.SliceLayout(2, A3)))
    qk_a = gl.arange(0, D_PER_WARP, layout=gl.SliceLayout(0, gl.SliceLayout(1, A3)))

    head_of_m = head_lo + (qm_a // BM_TOK)
    tok_of_m = start_m + (qm_a % BM_TOK)

    q_off = (
        batch * stride_qb
        + head_of_m[None, :, None] * stride_qh
        + tok_of_m[None, :, None] * stride_qm
        + qd_a[:, None, None] * D_PER_WARP
        + qk_a[None, None, :]
    )
    q_reg = gl.amd.rdna3.buffer_load(q_ptr, q_off)

    # Score M-slice index vectors [M_TOTAL]
    m_s_lay: gl.constexpr = gl.SliceLayout(1, MMAS2D)
    m_g_lay: gl.constexpr = gl.SliceLayout(1, MMAG)
    qm_s = gl.arange(0, M_TOTAL, layout=m_s_lay)
    head_of_ms = head_lo + (qm_s // BM_TOK)
    tok_of_ms = start_m + (qm_s % BM_TOK)

    # Online softmax state [M_TOTAL]
    m_run = gl.full([M_TOTAL], float("-inf"), gl.float32, layout=m_s_lay)
    l_run = gl.zeros([M_TOTAL], gl.float32, layout=m_s_lay)

    # Output accumulator [M_TOTAL, HEAD_DIM]
    o_acc = gl.zeros([M_TOTAL, HEAD_DIM], gl.float32, layout=MMAG)

    # Cooperative K/V load vectors [BN, HEAD_DIM]
    rn_kv = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, BLK_KV))
    rd_kv = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, BLK_KV))

    # Score-column index vector [BN]
    offs_n_s = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMAS2D))

    # LDS allocations: k_row 3D (BN*D*2), v_col 2D (BN*D*2), s_red 2D (NW_D*M_TOTAL*BN*4)
    k_row_3d = gl.allocate_shared_memory(
        gl.bfloat16, [NW_D, D_PER_WARP, BLOCK_N], SMEM_KROW_3D
    )
    v_col_2d = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_N, HEAD_DIM], SMEM_VCOL_2D)
    s_red_2d = gl.allocate_shared_memory(
        gl.float32, [NW_D * M_TOTAL, BLOCK_N], SMEM_S2D
    )

    k_base = batch * stride_kb + kv_head * stride_kh
    v_base = batch * stride_vb + kv_head * stride_vh

    tok_max = start_m + BM_TOK
    n_max = min(key_end, tok_max)
    n_tiles = (n_max + BLOCK_N - 1) // BLOCK_N
    n_int_min = min(key_end, start_m)
    n_int = n_int_min // BLOCK_N
    n_int = min(n_int, n_tiles)

    # Strict interior key tiles (mask-free)
    for t in range(n_int):
        start_n = t * BLOCK_N
        offs_n = start_n + rn_kv
        k_blk = gl.amd.rdna3.buffer_load(
            k_ptr, k_base + offs_n[:, None] * stride_km + rd_kv[None, :]
        )
        v_blk = gl.amd.rdna3.buffer_load(
            v_ptr, v_base + offs_n[:, None] * stride_vm + rd_kv[None, :]
        )

        k_row_3d.store(
            gl.permute(gl.reshape(k_blk, [BLOCK_N, NW_D, D_PER_WARP]), [1, 2, 0])
        )
        v_col_2d.store(v_blk)
        gl.barrier()

        s_part = gl.amd.rdna3.wmma(
            q_reg,
            k_row_3d.load(layout=B3),
            gl.zeros([NW_D, M_TOTAL, BLOCK_N], gl.float32, layout=MMA3),
        )
        s_red_2d.store(gl.reshape(s_part, [NW_D * M_TOTAL, BLOCK_N]))
        gl.barrier()

        s = s_red_2d.slice(0, M_TOTAL, dim=0).load(layout=MMAS2D)
        for dw in gl.static_range(1, NW_D):
            s = s + s_red_2d.slice(dw * M_TOTAL, M_TOTAL, dim=0).load(layout=MMAS2D)

        tile_max = gl.max(s, axis=1) * scale2
        m_new = gl.maximum(m_run, tile_max)
        alpha = gl.exp2(m_run - m_new)
        p = gl.exp2(s * scale2 - m_new[:, None])
        l_run = l_run * alpha + gl.sum(p, axis=1)
        m_run = m_new
        o_acc = o_acc * gl.convert_layout(alpha, m_g_lay)[:, None]

        if USE_RTZ:
            p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
        else:
            p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtne")
        pa = gl.convert_layout(p_bf, AG)
        o_acc = gl.amd.rdna3.wmma(pa, v_col_2d.load(layout=BG), o_acc)
        gl.barrier()

    # Diagonal / boundary / padded key tiles (masked)
    offs_m_s = gl.arange(0, M_TOTAL, layout=gl.SliceLayout(1, MMAS2D))
    tok_of_ms2 = start_m + (offs_m_s % BM_TOK)
    neg_inf_val = float("-inf")
    for t in range(n_int, n_tiles):
        start_n = t * BLOCK_N
        offs_n = start_n + rn_kv
        kv_ok = offs_n < key_end
        k_blk = gl.amd.rdna3.buffer_load(
            k_ptr,
            k_base + offs_n[:, None] * stride_km + rd_kv[None, :],
            mask=kv_ok[:, None],
            other=0.0,
        )
        v_blk = gl.amd.rdna3.buffer_load(
            v_ptr,
            v_base + offs_n[:, None] * stride_vm + rd_kv[None, :],
            mask=kv_ok[:, None],
            other=0.0,
        )

        k_row_3d.store(
            gl.permute(gl.reshape(k_blk, [BLOCK_N, NW_D, D_PER_WARP]), [1, 2, 0])
        )
        v_col_2d.store(v_blk)
        gl.barrier()

        s_part = gl.amd.rdna3.wmma(
            q_reg,
            k_row_3d.load(layout=B3),
            gl.zeros([NW_D, M_TOTAL, BLOCK_N], gl.float32, layout=MMA3),
        )
        s_red_2d.store(gl.reshape(s_part, [NW_D * M_TOTAL, BLOCK_N]))
        gl.barrier()

        s = s_red_2d.slice(0, M_TOTAL, dim=0).load(layout=MMAS2D)
        for dw in gl.static_range(1, NW_D):
            s = s + s_red_2d.slice(dw * M_TOTAL, M_TOTAL, dim=0).load(layout=MMAS2D)

        n_abs = start_n + offs_n_s
        # Padded query rows still attend to the valid prefix: their incoming gradient is zero, which
        # the backward uses, so the forward must produce their normalized output like any other row.
        vis = (tok_of_ms2[:, None] >= n_abs[None, :]) & (n_abs[None, :] < key_end)
        s = gl.where(vis, s * scale2, neg_inf_val)

        tile_max = gl.max(s, axis=1)
        m_new = gl.maximum(m_run, tile_max)
        alpha = gl.exp2(m_run - m_new)
        p = gl.exp2(s - m_new[:, None])
        l_run = l_run * alpha + gl.sum(p, axis=1)
        m_run = m_new
        o_acc = o_acc * gl.convert_layout(alpha, m_g_lay)[:, None]

        if USE_RTZ:
            p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
        else:
            p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtne")
        pa = gl.convert_layout(p_bf, AG)
        o_acc = gl.amd.rdna3.wmma(pa, v_col_2d.load(layout=BG), o_acc)
        gl.barrier()

    # Normalize and epilogue
    inv_l = 1.0 / l_run
    o_out = o_acc * gl.convert_layout(inv_l, m_g_lay)[:, None]

    # Output index vectors in MMAG layout [M_TOTAL, HEAD_DIM]
    rm_out = gl.arange(0, M_TOTAL, layout=gl.SliceLayout(1, MMAG))
    rd_out = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, MMAG))
    head_out = head_lo + (rm_out // BM_TOK)
    tok_out = start_m + (rm_out % BM_TOK)

    if WRITE_PRE:
        pre_off = (
            batch * stride_pb
            + head_out[:, None] * stride_ph
            + tok_out[:, None] * stride_pm
            + rd_out[None, :]
        )
        gl.amd.rdna3.buffer_store(o_out.to(gl.bfloat16), out_pre_ptr, pre_off)

    if WRITE_OUT:
        o_store = o_out
        if APPLY_GATE:
            gate_off = (
                batch * stride_gb
                + tok_out[:, None] * stride_gm
                + head_out[:, None] * stride_gh
                + rd_out[None, :]
            )
            gate = gl.amd.rdna3.buffer_load(gate_ptr, gate_off).to(gl.float32)
            o_store = o_out * (1.0 / (1.0 + gl.exp(-gate)))
        out_off = (
            batch * stride_ob
            + tok_out[:, None] * stride_om
            + head_out[:, None] * stride_oh
            + rd_out[None, :]
        )
        # Every row is stored: a padded query row has a real output over the valid key prefix.
        gl.amd.rdna3.buffer_store(o_store.to(gl.bfloat16), out_ptr, out_off)

    if SAVE_LSE:
        lse_val = (m_run + gl.log2(l_run)) * ln2
        lse_off = batch * stride_lb + head_of_ms * stride_lh + tok_of_ms
        gl.amd.rdna3.buffer_store(lse_val, lse_ptr, lse_off)


def _dq_layouts(head_group: int, d: int, nw_m: int, nw_d: int):
    nmb = nw_m.bit_length() - 1
    ndb = nw_d.bit_length() - 1
    dpw = d // nw_d
    d_tpw = dpw // 16
    tw = nw_m * nw_d
    m_total = nw_m * 16
    assert m_total == head_group * 16
    assert tw == 16

    reg_bases_g = [[0, 1 << r] for r in range(d_tpw.bit_length() - 1)]
    warp_bases_g = [[1 << i, 0] for i in range(nmb)] + [
        [0, d_tpw << j] for j in range(ndb)
    ]
    mma_g = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_g,
        reg_bases=reg_bases_g,
        instr_shape=[16, 16, 16],
    )
    ag = gl.DotOperandLayout(0, mma_g, 16)
    bg = gl.DotOperandLayout(1, mma_g, 16)
    blk_kv = gl.BlockedLayout(
        size_per_thread=[2, 4],
        threads_per_warp=[8, 4],
        warps_per_cta=[1, tw],
        order=[1, 0],
    )
    blk_wsa = gl.BlockedLayout(
        size_per_thread=[1, 2],
        threads_per_warp=[8, 4],
        warps_per_cta=[2, 8],
        order=[1, 0],
    )
    return {
        "MMAG": gl.constexpr(mma_g),
        "AG": gl.constexpr(ag),
        "BG": gl.constexpr(bg),
        "BLK_KV": gl.constexpr(blk_kv),
        "BLK_WSA": gl.constexpr(blk_wsa),
    }


@gluon.jit
def _qsa_dq_from_ds_kernel(
    ds_ptr,
    k_ptr,
    key_end_ptr,
    dq_ptr,
    stride_kb,
    stride_kh,
    stride_km,
    BM_TOK: gl.constexpr,
    HEAD_GROUP: gl.constexpr,
    BLOCK_K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    SEQUENCE_LENGTH: gl.constexpr,
    HQ_TOTAL: gl.constexpr,
    N_DS_BLOCKS: gl.constexpr,
    REVERSE_Q: gl.constexpr,
    USE_RTZ: gl.constexpr,
    MMAG: gl.constexpr,
    AG: gl.constexpr,
    BG: gl.constexpr,
    BLK_KV: gl.constexpr,
    BLK_WSA: gl.constexpr,
    SMEM_K: gl.constexpr,
    SMEM_A: gl.constexpr,
):
    """dQ = dS^T K for one 4-head x 16-token query tile from the bf16 dS workspace.

    Each program loads the 4 head blocks of its 64-key dS tile into swizzled LDS, streams the
    matching K tile in four 16-key chunks, and accumulates one GEMM into `dQ` in fixed key order.
    Fully padded query tiles skip the workspace read and store zeros.
    """
    M_TOTAL: gl.constexpr = BM_TOK * HEAD_GROUP
    RATIO: gl.constexpr = BLOCK_K // BM_TOK
    WMMA_K: gl.constexpr = 16
    NK_CHUNKS: gl.constexpr = BLOCK_K // WMMA_K

    head_group_id = gl.program_id(0)
    q_tile_raw = gl.program_id(1)
    batch = gl.program_id(2)
    n_q_tiles: gl.constexpr = SEQUENCE_LENGTH // BM_TOK
    q_tile = (n_q_tiles - 1 - q_tile_raw) if REVERSE_Q else q_tile_raw
    start_m = q_tile * BM_TOK

    key_end = gl.load(key_end_ptr + batch)
    kv_head = (head_group_id * HEAD_GROUP) // GROUP_SIZE
    head_lo = head_group_id * HEAD_GROUP

    k_lds = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_K, HEAD_DIM], SMEM_K)
    a_lds = gl.allocate_shared_memory(gl.bfloat16, [M_TOTAL, BLOCK_K], SMEM_A)
    dq = gl.zeros([M_TOTAL, HEAD_DIM], gl.float32, layout=MMAG)

    # Workspace block load index vectors [BM_TOK, BLOCK_K]
    wsa_r = gl.arange(0, BM_TOK, layout=gl.SliceLayout(1, BLK_WSA))[:, None]
    wsa_c = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, BLK_WSA))[None, :]
    # K chunk load index vectors [16, HEAD_DIM]
    rn_kv = gl.arange(0, WMMA_K, layout=gl.SliceLayout(1, BLK_KV))
    rd_kv = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, BLK_KV))

    k_base = batch * stride_kb + kv_head * stride_kh
    ws_a = q_tile // RATIO
    ws_r = q_tile - ws_a * RATIO
    tri_base = (ws_a + 1) * (2 * ws_a + ws_r)
    n_tiles = q_tile // RATIO + 1

    if start_m < key_end:
        for k in range(n_tiles):
            ws_blk = tri_base + k
            for h in gl.static_range(HEAD_GROUP):
                ws_base = ((batch * HQ_TOTAL + head_lo + h) * N_DS_BLOCKS + ws_blk) * (
                    BLOCK_K * BM_TOK
                )
                a_blk = gl.amd.rdna3.buffer_load(
                    ds_ptr, ws_base + wsa_r * BLOCK_K + wsa_c
                )
                a_lds.slice(h * BM_TOK, BM_TOK, dim=0).store(a_blk)

            start_n = k * BLOCK_K
            for chunk in gl.static_range(NK_CHUNKS):
                offs_n = start_n + chunk * WMMA_K + rn_kv
                n_ok = offs_n < key_end
                k_blk = gl.amd.rdna3.buffer_load(
                    k_ptr,
                    k_base + offs_n[:, None] * stride_km + rd_kv[None, :],
                    mask=n_ok[:, None],
                    other=0.0,
                )
                k_lds.slice(chunk * WMMA_K, WMMA_K, dim=0).store(k_blk)
            gl.barrier()

            for ks in gl.static_range(NK_CHUNKS):
                a_op = a_lds.slice(ks * WMMA_K, WMMA_K, dim=1).load(layout=AG)
                k_op = k_lds.slice(ks * WMMA_K, WMMA_K, dim=0).load(layout=BG)
                dq = gl.amd.rdna3.wmma(a_op, k_op, dq)
            gl.barrier()

    # Store dQ in BHSD (zero padded rows explicitly)
    rm_out = gl.arange(0, M_TOTAL, layout=gl.SliceLayout(1, MMAG))
    rd_out = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, MMAG))
    head_out = head_lo + (rm_out // BM_TOK)
    tok_out = start_m + (rm_out % BM_TOK)
    tok_ok = tok_out < key_end
    dq_out = gl.where(tok_ok[:, None], dq, 0.0)
    if USE_RTZ:
        dq_bf = dq_out.to(gl.bfloat16, fp_downcast_rounding="rtz")
    else:
        dq_bf = dq_out.to(gl.bfloat16, fp_downcast_rounding="rtne")
    # dq is BHSD [B, HQ, S, D]
    dq_off = (
        batch * (HQ_TOTAL * SEQUENCE_LENGTH * HEAD_DIM)
        + head_out[:, None] * (SEQUENCE_LENGTH * HEAD_DIM)
        + tok_out[:, None] * HEAD_DIM
        + rd_out[None, :]
    )
    gl.amd.rdna3.buffer_store(dq_bf, dq_ptr, dq_off)


def _dkdv_layouts(bm: int, d: int, nw_n: int, nw_d: int):
    nb = nw_n.bit_length() - 1
    db = nw_d.bit_length() - 1
    dpw = d // nw_d
    d_tpw = dpw // 16
    tw = nw_n * nw_d
    assert bm == 16

    warp_bases_3d = [[0, 1 << i, 0] for i in range(nb)] + [
        [1 << j, 0, 0] for j in range(db)
    ]
    mma_3d = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_3d,
        instr_shape=[16, 16, 16],
        rank=3,
    )
    a3 = gl.DotOperandLayout(0, mma_3d, 16)
    b3 = gl.DotOperandLayout(1, mma_3d, 16)

    warp_bases_s2d = [[1 << i, 0] for i in range(nb)] + [[0, 0] for _ in range(db)]
    mma_s2d = gl.amd.AMDWMMALayout(
        version=1, transposed=True, warp_bases=warp_bases_s2d, instr_shape=[16, 16, 16]
    )

    reg_bases_g = [[0, 1 << r] for r in range(d_tpw.bit_length() - 1)]
    warp_bases_g = [[1 << i, 0] for i in range(nb)] + [
        [0, d_tpw << j] for j in range(db)
    ]
    mma_g = gl.amd.AMDWMMALayout(
        version=1,
        transposed=True,
        warp_bases=warp_bases_g,
        reg_bases=reg_bases_g,
        instr_shape=[16, 16, 16],
    )
    ag = gl.DotOperandLayout(0, mma_g, 16)
    bg = gl.DotOperandLayout(1, mma_g, 16)

    blk_q = gl.BlockedLayout(
        size_per_thread=[2, 4],
        threads_per_warp=[8, 4],
        warps_per_cta=[1, tw],
        order=[1, 0],
    )

    # q_col: 2D [BM, D] with dim0 (BM=16) contiguous, unswizzled. B3 loads use a
    # reshape([BM, NW_D, D_PER_WARP]).permute([1, 2, 0]) view of the same buffer.
    smem_qcol_2d = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=1, order=[0, 1]
    )
    # s_red / dp_red: 2D [NW_D*BN, BM] fp32, vec=1 max_phase=16 is conflict-free across D-warps.
    smem_s2d = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=16, order=[1, 0])

    return {
        "MMA3": gl.constexpr(mma_3d),
        "A3": gl.constexpr(a3),
        "B3": gl.constexpr(b3),
        "MMAS2D": gl.constexpr(mma_s2d),
        "MMAG": gl.constexpr(mma_g),
        "AG": gl.constexpr(ag),
        "BG": gl.constexpr(bg),
        "BLK_Q": gl.constexpr(blk_q),
        "SMEM_QCOL_2D": gl.constexpr(smem_qcol_2d),
        "SMEM_S2D": gl.constexpr(smem_s2d),
    }


@gluon.jit
def _qsa_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    delta_ptr,
    lse_ptr,
    key_end_ptr,
    dk_ptr,
    dv_ptr,
    ds_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_km,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_db,
    stride_dh,
    stride_lb,
    stride_lh,
    SM_SCALE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    SEQUENCE_LENGTH: gl.constexpr,
    NW_D: gl.constexpr,
    REVERSE_Q: gl.constexpr,
    USE_RTZ: gl.constexpr,
    MMA3: gl.constexpr,
    A3: gl.constexpr,
    B3: gl.constexpr,
    MMAS2D: gl.constexpr,
    MMAG: gl.constexpr,
    AG: gl.constexpr,
    BG: gl.constexpr,
    BLK_Q: gl.constexpr,
    SMEM_QCOL_2D: gl.constexpr,
    SMEM_S2D: gl.constexpr,
    BLK_WS: gl.constexpr,
    HQ_TOTAL: gl.constexpr,
    N_DS_BLOCKS: gl.constexpr,
    SMEM_DS: gl.constexpr,
):
    """dK and dV for one 64-key tile. Also writes the bf16 dS tile to the triangular workspace.

    Q/dO are stored once into a 2D LDS buffer that serves both the B3 score/dP input (through a
    reshape+permute view) and the BG dK/dV input. `dS` is staged through a small swizzled LDS buffer
    and written to the workspace after the existing end-of-iteration barrier, so the store adds no
    barrier of its own.
    """
    log2e: gl.constexpr = 1.4426950408889634
    scale2: gl.constexpr = SM_SCALE * log2e
    D_PER_WARP: gl.constexpr = HEAD_DIM // NW_D

    key_tile = gl.program_id(0)
    kv_head = gl.program_id(1)
    batch = gl.program_id(2)

    start_n = key_tile * BLOCK_N
    key_end = gl.load(key_end_ptr + batch)

    kd = gl.arange(0, NW_D, layout=gl.SliceLayout(1, gl.SliceLayout(2, A3)))
    kn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, gl.SliceLayout(2, A3)))
    kk = gl.arange(0, D_PER_WARP, layout=gl.SliceLayout(0, gl.SliceLayout(1, A3)))
    offs_n_k = start_n + kn
    k_in_range = offs_n_k < key_end
    k_base = batch * stride_kb + kv_head * stride_kh
    v_base = batch * stride_vb + kv_head * stride_vh
    k_reg = gl.amd.rdna3.buffer_load(
        k_ptr,
        k_base
        + offs_n_k[None, :, None] * stride_km
        + kd[:, None, None] * D_PER_WARP
        + kk[None, None, :],
        mask=k_in_range[None, :, None],
        other=0.0,
    )
    v_reg = gl.amd.rdna3.buffer_load(
        v_ptr,
        v_base
        + offs_n_k[None, :, None] * stride_vm
        + kd[:, None, None] * D_PER_WARP
        + kk[None, None, :],
        mask=k_in_range[None, :, None],
        other=0.0,
    )

    rm_blk = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, BLK_Q))
    rd_blk = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, BLK_Q))
    offs_n_s = start_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, MMAS2D))
    n_in_range_s = offs_n_s < key_end
    offs_m_s_rel = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, MMAS2D))

    # LDS: q_row(8KB) + do_row(8KB) + q_col(8KB) + do_col(8KB) + s_red(16KB) + dp_red(16KB) = 64KB
    q_col_2d = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, HEAD_DIM], SMEM_QCOL_2D)
    do_col_2d = gl.allocate_shared_memory(
        gl.bfloat16, [BLOCK_M, HEAD_DIM], SMEM_QCOL_2D
    )
    q_b3 = q_col_2d.reshape([BLOCK_M, NW_D, D_PER_WARP]).permute([1, 2, 0])
    do_b3 = do_col_2d.reshape([BLOCK_M, NW_D, D_PER_WARP]).permute([1, 2, 0])
    s_red_2d = gl.allocate_shared_memory(
        gl.float32, [NW_D * BLOCK_N, BLOCK_M], SMEM_S2D
    )
    dp_red_2d = gl.allocate_shared_memory(
        gl.float32, [NW_D * BLOCK_N, BLOCK_M], SMEM_S2D
    )
    ds_lds = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_N, BLOCK_M], SMEM_DS)

    dk = gl.zeros([BLOCK_N, HEAD_DIM], gl.float32, layout=MMAG)
    dv = gl.zeros([BLOCK_N, HEAD_DIM], gl.float32, layout=MMAG)

    kv_ws = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, BLK_WS))[:, None]
    q_ws = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, BLK_WS))[None, :]
    RATIO: gl.constexpr = BLOCK_N // BLOCK_M

    first_tile = start_n // BLOCK_M
    last_tile = (key_end + BLOCK_M - 1) // BLOCK_M
    interior_lo = (start_n + BLOCK_N + BLOCK_M - 1) // BLOCK_M
    interior_hi = key_end // BLOCK_M
    interior_lo = max(interior_lo, first_tile)
    interior_hi = min(interior_hi, last_tile)
    interior_hi = max(interior_hi, interior_lo)

    head_lo = kv_head * GROUP_SIZE

    for h_off in range(GROUP_SIZE):
        head = head_lo + h_off
        q_hbase = batch * stride_qb + head * stride_qh
        do_hbase = batch * stride_dob + head * stride_doh
        d_hbase = batch * stride_db + head * stride_dh
        l_hbase = batch * stride_lb + head * stride_lh

        # Strict interior tiles (mask-free)
        n_int = interior_hi - interior_lo
        for idx in range(n_int):
            q_tile = (interior_hi - 1 - idx) if REVERSE_Q else (interior_lo + idx)
            q_start = q_tile * BLOCK_M

            q_blk = gl.amd.rdna3.buffer_load(
                q_ptr,
                q_hbase + (q_start + rm_blk)[:, None] * stride_qm + rd_blk[None, :],
            )
            do_blk = gl.amd.rdna3.buffer_load(
                do_ptr,
                do_hbase + (q_start + rm_blk)[:, None] * stride_dom + rd_blk[None, :],
            )

            # Store q_row/do_row (3D swizzled) and q_col/do_col (2D swizzled)
            q_col_2d.store(q_blk)
            do_col_2d.store(do_blk)
            gl.barrier()

            lse = (
                gl.amd.rdna3.buffer_load(lse_ptr, l_hbase + q_start + offs_m_s_rel)
                * log2e
            )
            delta = gl.amd.rdna3.buffer_load(
                delta_ptr, d_hbase + q_start + offs_m_s_rel
            )

            qt_reg = q_b3.load(layout=B3)
            dot_reg = do_b3.load(layout=B3)
            s_part = gl.amd.rdna3.wmma(
                k_reg,
                qt_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )
            dp_part = gl.amd.rdna3.wmma(
                v_reg,
                dot_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )

            s_red_2d.store(gl.reshape(s_part, [NW_D * BLOCK_N, BLOCK_M]))
            dp_red_2d.store(gl.reshape(dp_part, [NW_D * BLOCK_N, BLOCK_M]))
            gl.barrier()

            s = s_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            dp = dp_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            for dw in gl.static_range(1, NW_D):
                s = s + s_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(layout=MMAS2D)
                dp = dp + dp_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(
                    layout=MMAS2D
                )

            p = gl.exp2(s * scale2 - lse[None, :])
            ds = p * (dp - delta[None, :]) * SM_SCALE
            if USE_RTZ:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtz")
            else:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtne")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtne")
            ds_lds.store(ds_bf)
            pa = gl.convert_layout(p_bf, AG)
            dsa = gl.convert_layout(ds_bf, AG)

            do_b = do_col_2d.load(layout=BG)
            dv = gl.amd.rdna3.wmma(pa, do_b, dv)
            q_b = q_col_2d.load(layout=BG)
            dk = gl.amd.rdna3.wmma(dsa, q_b, dk)
            gl.barrier()
            ws_a = q_tile // RATIO
            ws_r = q_tile - ws_a * RATIO
            ws_blk = (ws_a + 1) * (2 * ws_a + ws_r) + key_tile
            ws_base = ((batch * HQ_TOTAL + head) * N_DS_BLOCKS + ws_blk) * (
                BLOCK_N * BLOCK_M
            )
            ds_out = ds_lds.load(layout=BLK_WS)
            gl.amd.rdna3.buffer_store(ds_out, ds_ptr, ws_base + q_ws * BLOCK_N + kv_ws)

        # Diagonal / boundary tiles
        for q_tile in range(first_tile, interior_lo):
            q_start = q_tile * BLOCK_M
            m_blk = q_start + rm_blk
            m_s = q_start + offs_m_s_rel
            m_blk_ok = m_blk < key_end
            m_s_ok = m_s < key_end

            q_blk = gl.amd.rdna3.buffer_load(
                q_ptr,
                q_hbase + m_blk[:, None] * stride_qm + rd_blk[None, :],
                mask=m_blk_ok[:, None],
                other=0.0,
            )
            do_blk = gl.amd.rdna3.buffer_load(
                do_ptr,
                do_hbase + m_blk[:, None] * stride_dom + rd_blk[None, :],
                mask=m_blk_ok[:, None],
                other=0.0,
            )
            q_col_2d.store(q_blk)
            do_col_2d.store(do_blk)
            gl.barrier()

            lse = gl.amd.rdna3.buffer_load(lse_ptr, l_hbase + m_s) * log2e
            delta = gl.amd.rdna3.buffer_load(delta_ptr, d_hbase + m_s)
            qt_reg = q_b3.load(layout=B3)
            dot_reg = do_b3.load(layout=B3)
            s_part = gl.amd.rdna3.wmma(
                k_reg,
                qt_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )
            dp_part = gl.amd.rdna3.wmma(
                v_reg,
                dot_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )
            s_red_2d.store(gl.reshape(s_part, [NW_D * BLOCK_N, BLOCK_M]))
            dp_red_2d.store(gl.reshape(dp_part, [NW_D * BLOCK_N, BLOCK_M]))
            gl.barrier()

            s = s_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            dp = dp_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            for dw in gl.static_range(1, NW_D):
                s = s + s_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(layout=MMAS2D)
                dp = dp + dp_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(
                    layout=MMAS2D
                )

            p = gl.exp2(s * scale2 - lse[None, :])
            vis = (
                (m_s[None, :] >= offs_n_s[:, None])
                & n_in_range_s[:, None]
                & m_s_ok[None, :]
            )
            p = gl.where(vis, p, 0.0)
            ds = p * (dp - delta[None, :]) * SM_SCALE
            if USE_RTZ:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtz")
            else:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtne")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtne")
            ds_lds.store(ds_bf)
            pa = gl.convert_layout(p_bf, AG)
            dsa = gl.convert_layout(ds_bf, AG)
            do_b = do_col_2d.load(layout=BG)
            dv = gl.amd.rdna3.wmma(pa, do_b, dv)
            q_b = q_col_2d.load(layout=BG)
            dk = gl.amd.rdna3.wmma(dsa, q_b, dk)
            gl.barrier()
            ws_a = q_tile // RATIO
            ws_r = q_tile - ws_a * RATIO
            ws_blk = (ws_a + 1) * (2 * ws_a + ws_r) + key_tile
            ws_base = ((batch * HQ_TOTAL + head) * N_DS_BLOCKS + ws_blk) * (
                BLOCK_N * BLOCK_M
            )
            ds_out = ds_lds.load(layout=BLK_WS)
            gl.amd.rdna3.buffer_store(ds_out, ds_ptr, ws_base + q_ws * BLOCK_N + kv_ws)

        # Padded tail tile
        for q_tile in range(interior_hi, last_tile):
            q_start = q_tile * BLOCK_M
            m_blk = q_start + rm_blk
            m_s = q_start + offs_m_s_rel
            m_blk_ok = m_blk < key_end
            m_s_ok = m_s < key_end

            q_blk = gl.amd.rdna3.buffer_load(
                q_ptr,
                q_hbase + m_blk[:, None] * stride_qm + rd_blk[None, :],
                mask=m_blk_ok[:, None],
                other=0.0,
            )
            do_blk = gl.amd.rdna3.buffer_load(
                do_ptr,
                do_hbase + m_blk[:, None] * stride_dom + rd_blk[None, :],
                mask=m_blk_ok[:, None],
                other=0.0,
            )
            q_col_2d.store(q_blk)
            do_col_2d.store(do_blk)
            gl.barrier()

            lse = gl.amd.rdna3.buffer_load(lse_ptr, l_hbase + m_s) * log2e
            delta = gl.amd.rdna3.buffer_load(delta_ptr, d_hbase + m_s)
            qt_reg = q_b3.load(layout=B3)
            dot_reg = do_b3.load(layout=B3)
            s_part = gl.amd.rdna3.wmma(
                k_reg,
                qt_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )
            dp_part = gl.amd.rdna3.wmma(
                v_reg,
                dot_reg,
                gl.zeros([NW_D, BLOCK_N, BLOCK_M], gl.float32, layout=MMA3),
            )
            s_red_2d.store(gl.reshape(s_part, [NW_D * BLOCK_N, BLOCK_M]))
            dp_red_2d.store(gl.reshape(dp_part, [NW_D * BLOCK_N, BLOCK_M]))
            gl.barrier()

            s = s_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            dp = dp_red_2d.slice(0, BLOCK_N, dim=0).load(layout=MMAS2D)
            for dw in gl.static_range(1, NW_D):
                s = s + s_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(layout=MMAS2D)
                dp = dp + dp_red_2d.slice(dw * BLOCK_N, BLOCK_N, dim=0).load(
                    layout=MMAS2D
                )

            p = gl.exp2(s * scale2 - lse[None, :])
            vis = (
                (m_s[None, :] >= offs_n_s[:, None])
                & n_in_range_s[:, None]
                & m_s_ok[None, :]
            )
            p = gl.where(vis, p, 0.0)
            ds = p * (dp - delta[None, :]) * SM_SCALE
            if USE_RTZ:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtz")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtz")
            else:
                p_bf = p.to(gl.bfloat16, fp_downcast_rounding="rtne")
                ds_bf = ds.to(gl.bfloat16, fp_downcast_rounding="rtne")
            ds_lds.store(ds_bf)
            pa = gl.convert_layout(p_bf, AG)
            dsa = gl.convert_layout(ds_bf, AG)
            do_b = do_col_2d.load(layout=BG)
            dv = gl.amd.rdna3.wmma(pa, do_b, dv)
            q_b = q_col_2d.load(layout=BG)
            dk = gl.amd.rdna3.wmma(dsa, q_b, dk)
            gl.barrier()
            ws_a = q_tile // RATIO
            ws_r = q_tile - ws_a * RATIO
            ws_blk = (ws_a + 1) * (2 * ws_a + ws_r) + key_tile
            ws_base = ((batch * HQ_TOTAL + head) * N_DS_BLOCKS + ws_blk) * (
                BLOCK_N * BLOCK_M
            )
            ds_out = ds_lds.load(layout=BLK_WS)
            gl.amd.rdna3.buffer_store(ds_out, ds_ptr, ws_base + q_ws * BLOCK_N + kv_ws)

    rn_out = start_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, MMAG))
    rd_out = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, MMAG))
    n_valid_out = (rn_out < key_end)[:, None]
    dk_out = gl.where(n_valid_out, dk, 0.0)
    dv_out = gl.where(n_valid_out, dv, 0.0)
    out_off = k_base + rn_out[:, None] * stride_km + rd_out[None, :]
    gl.amd.rdna3.buffer_store(dk_out.to(gl.bfloat16), dk_ptr, out_off)
    gl.amd.rdna3.buffer_store(dv_out.to(gl.bfloat16), dv_ptr, out_off)
