"""Head-major GatedDeltaNet core and gated RMSNorm.

Everything here is `[B, H/HV, T, D]`: the head-major layout is what keeps the globals contiguous, and
it is why `gdn_fused_prep` writes head-major too. Value heads map to key heads as `i_hv % H`, and
every kernel is deterministic.

The kernel list, the per-kernel budget, the ISA and the optimization log are in
`docs/plan_qwen4_exp_gdn_forward.md` and `docs/plan_qwen4_exp_gdn_backward.md`.
"""

import contextlib
import contextvars
import math
from collections.abc import Generator
from contextlib import AbstractContextManager
from typing import Any

import torch
import triton
import triton.language as tl

CHUNK_SIZE = 64
# The gated norm tiles one token over a group of value heads, so the power-of-two group that divides
# the head count is the widest contiguous run the token-major side can read. 16 heads is 4 KB.
NORM_MAX_HEADS_PER_GROUP = 32
NORM_WARPS = 8
# Token block of the deterministic `dw` partials (one slot per block, so the reduction order is fixed).
NORM_DW_BLOCK = 128
LN2 = math.log(2.0)
_LN2_CONST = tl.constexpr(LN2)


@triton.jit
def _hm_compute_qk_kk_kernel(
    q_ptr,
    k_ptr,
    qk_ptr,
    kk_ptr,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Compute QK = q_h @ k_h^T and KK = k_h @ k_h^T [B, H, NT, BT, BT] once per key head."""
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    t0 = i_t * BT
    o_t = tl.arange(0, BT)
    tok_h = i_bh.to(tl.int64) * T + t0
    q_base = q_ptr + tok_h * K
    k_base = k_ptr + tok_h * K

    m_t = (t0 + o_t) < T if MASK_T else tl.full([BT], True, dtype=tl.int1)

    acc_qk = tl.zeros([BT, BT], dtype=tl.float32)
    acc_kk = tl.zeros([BT, BT], dtype=tl.float32)
    for k_off in range(0, K, BK):
        o_k = k_off + tl.arange(0, BK)
        if MASK_T:
            b_q = tl.load(
                q_base + o_t[:, None] * K + o_k[None, :], mask=m_t[:, None], other=0.0
            )
            b_k = tl.load(
                k_base + o_t[:, None] * K + o_k[None, :], mask=m_t[:, None], other=0.0
            )
        else:
            b_q = tl.load(q_base + o_t[:, None] * K + o_k[None, :])
            b_k = tl.load(k_base + o_t[:, None] * K + o_k[None, :])
        b_kT = tl.trans(b_k)
        acc_qk = tl.dot(b_q, b_kT, acc_qk)
        acc_kk = tl.dot(b_k, b_kT, acc_kk)

    off = (i_bh.to(tl.int64) * NT + i_t) * (BT * BT)
    tl.store(qk_ptr + off + o_t[:, None] * BT + o_t[None, :], acc_qk)
    tl.store(kk_ptr + off + o_t[:, None] * BT + o_t[None, :], acc_kk)


@triton.jit
def _hm_solve_from_kk_kernel(
    kk_ptr,
    g_ptr,
    beta_ptr,
    A_ptr,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BT: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Invert (I + strict_tril(KK * beta * exp2(g_i - g_j))) for one (chunk, hv) in IEEE FP32."""
    i_t = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv % H
    i_bh = i_b * H + i_h
    t0 = i_t * BT

    o_16 = tl.arange(0, 16)
    m_tri = o_16[:, None] > o_16[None, :]
    m_diag = o_16[:, None] == o_16[None, :]

    tok_hv = i_bhv.to(tl.int64) * T + t0
    kk_base = kk_ptr + (i_bh.to(tl.int64) * NT + i_t) * (BT * BT)

    if MASK_T:
        m1 = (t0 + 0 + o_16) < T
        m2 = (t0 + 16 + o_16) < T
        m3 = (t0 + 32 + o_16) < T
        m4 = (t0 + 48 + o_16) < T
        g1 = tl.load(g_ptr + tok_hv + 0 + o_16, mask=m1, other=0.0)
        g2 = tl.load(g_ptr + tok_hv + 16 + o_16, mask=m2, other=0.0)
        g3 = tl.load(g_ptr + tok_hv + 32 + o_16, mask=m3, other=0.0)
        g4 = tl.load(g_ptr + tok_hv + 48 + o_16, mask=m4, other=0.0)
        b1 = tl.load(beta_ptr + tok_hv + 0 + o_16, mask=m1, other=0.0).to(tl.float32)
        b2 = tl.load(beta_ptr + tok_hv + 16 + o_16, mask=m2, other=0.0).to(tl.float32)
        b3 = tl.load(beta_ptr + tok_hv + 32 + o_16, mask=m3, other=0.0).to(tl.float32)
        b4 = tl.load(beta_ptr + tok_hv + 48 + o_16, mask=m4, other=0.0).to(tl.float32)
    else:
        g1 = tl.load(g_ptr + tok_hv + 0 + o_16)
        g2 = tl.load(g_ptr + tok_hv + 16 + o_16)
        g3 = tl.load(g_ptr + tok_hv + 32 + o_16)
        g4 = tl.load(g_ptr + tok_hv + 48 + o_16)
        b1 = tl.load(beta_ptr + tok_hv + 0 + o_16).to(tl.float32)
        b2 = tl.load(beta_ptr + tok_hv + 16 + o_16).to(tl.float32)
        b3 = tl.load(beta_ptr + tok_hv + 32 + o_16).to(tl.float32)
        b4 = tl.load(beta_ptr + tok_hv + 48 + o_16).to(tl.float32)

    A11 = tl.load(kk_base + (0 + o_16)[:, None] * BT + (0 + o_16)[None, :]).to(
        tl.float32
    )
    A11 = tl.where(
        m_tri,
        A11 * b1[:, None] * tl.exp2(tl.where(m_tri, g1[:, None] - g1[None, :], 0.0)),
        0.0,
    )
    Ai_11 = -A11
    for i in range(2, 16):
        mr = o_16 == i
        ba = -tl.sum(tl.where(mr[:, None], A11, 0.0), axis=0)
        ba = ba + tl.sum(ba[:, None] * Ai_11, axis=0)
        Ai_11 = tl.where(mr[:, None], ba[None, :], Ai_11)
    Ai_11 = Ai_11 + tl.where(m_diag, 1.0, 0.0)

    A22 = tl.load(kk_base + (16 + o_16)[:, None] * BT + (16 + o_16)[None, :]).to(
        tl.float32
    )
    A22 = tl.where(
        m_tri,
        A22 * b2[:, None] * tl.exp2(tl.where(m_tri, g2[:, None] - g2[None, :], 0.0)),
        0.0,
    )
    Ai_22 = -A22
    for i in range(2, 16):
        mr = o_16 == i
        ba = -tl.sum(tl.where(mr[:, None], A22, 0.0), axis=0)
        ba = ba + tl.sum(ba[:, None] * Ai_22, axis=0)
        Ai_22 = tl.where(mr[:, None], ba[None, :], Ai_22)
    Ai_22 = Ai_22 + tl.where(m_diag, 1.0, 0.0)

    A33 = tl.load(kk_base + (32 + o_16)[:, None] * BT + (32 + o_16)[None, :]).to(
        tl.float32
    )
    A33 = tl.where(
        m_tri,
        A33 * b3[:, None] * tl.exp2(tl.where(m_tri, g3[:, None] - g3[None, :], 0.0)),
        0.0,
    )
    Ai_33 = -A33
    for i in range(2, 16):
        mr = o_16 == i
        ba = -tl.sum(tl.where(mr[:, None], A33, 0.0), axis=0)
        ba = ba + tl.sum(ba[:, None] * Ai_33, axis=0)
        Ai_33 = tl.where(mr[:, None], ba[None, :], Ai_33)
    Ai_33 = Ai_33 + tl.where(m_diag, 1.0, 0.0)

    A44 = tl.load(kk_base + (48 + o_16)[:, None] * BT + (48 + o_16)[None, :]).to(
        tl.float32
    )
    A44 = tl.where(
        m_tri,
        A44 * b4[:, None] * tl.exp2(tl.where(m_tri, g4[:, None] - g4[None, :], 0.0)),
        0.0,
    )
    Ai_44 = -A44
    for i in range(2, 16):
        mr = o_16 == i
        ba = -tl.sum(tl.where(mr[:, None], A44, 0.0), axis=0)
        ba = ba + tl.sum(ba[:, None] * Ai_44, axis=0)
        Ai_44 = tl.where(mr[:, None], ba[None, :], Ai_44)
    Ai_44 = Ai_44 + tl.where(m_diag, 1.0, 0.0)

    A_21 = (
        tl.load(kk_base + (16 + o_16)[:, None] * BT + (0 + o_16)[None, :]).to(
            tl.float32
        )
        * b2[:, None]
        * tl.exp2(g2[:, None] - g1[None, :])
    )
    A_31 = (
        tl.load(kk_base + (32 + o_16)[:, None] * BT + (0 + o_16)[None, :]).to(
            tl.float32
        )
        * b3[:, None]
        * tl.exp2(g3[:, None] - g1[None, :])
    )
    A_32 = (
        tl.load(kk_base + (32 + o_16)[:, None] * BT + (16 + o_16)[None, :]).to(
            tl.float32
        )
        * b3[:, None]
        * tl.exp2(g3[:, None] - g2[None, :])
    )
    A_41 = (
        tl.load(kk_base + (48 + o_16)[:, None] * BT + (0 + o_16)[None, :]).to(
            tl.float32
        )
        * b4[:, None]
        * tl.exp2(g4[:, None] - g1[None, :])
    )
    A_42 = (
        tl.load(kk_base + (48 + o_16)[:, None] * BT + (16 + o_16)[None, :]).to(
            tl.float32
        )
        * b4[:, None]
        * tl.exp2(g4[:, None] - g2[None, :])
    )
    A_43 = (
        tl.load(kk_base + (48 + o_16)[:, None] * BT + (32 + o_16)[None, :]).to(
            tl.float32
        )
        * b4[:, None]
        * tl.exp2(g4[:, None] - g3[None, :])
    )

    Ai_21 = -tl.dot(
        tl.dot(Ai_22, A_21, input_precision="ieee"), Ai_11, input_precision="ieee"
    )
    Ai_32 = -tl.dot(
        tl.dot(Ai_33, A_32, input_precision="ieee"), Ai_22, input_precision="ieee"
    )
    Ai_43 = -tl.dot(
        tl.dot(Ai_44, A_43, input_precision="ieee"), Ai_33, input_precision="ieee"
    )
    Ai_31 = -tl.dot(
        Ai_33,
        tl.dot(A_31, Ai_11, input_precision="ieee")
        + tl.dot(A_32, Ai_21, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai_42 = -tl.dot(
        Ai_44,
        tl.dot(A_42, Ai_22, input_precision="ieee")
        + tl.dot(A_43, Ai_32, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai_41 = -tl.dot(
        Ai_44,
        tl.dot(A_41, Ai_11, input_precision="ieee")
        + tl.dot(A_42, Ai_21, input_precision="ieee")
        + tl.dot(A_43, Ai_31, input_precision="ieee"),
        input_precision="ieee",
    )

    mat_base = A_ptr + (i_bhv.to(tl.int64) * NT + i_t) * (BT * BT)
    z16 = tl.zeros([16, 16], dtype=tl.bfloat16)
    tl.store(
        mat_base + (0 + o_16)[:, None] * BT + (0 + o_16)[None, :], Ai_11.to(tl.bfloat16)
    )
    tl.store(mat_base + (0 + o_16)[:, None] * BT + (16 + o_16)[None, :], z16)
    tl.store(mat_base + (0 + o_16)[:, None] * BT + (32 + o_16)[None, :], z16)
    tl.store(mat_base + (0 + o_16)[:, None] * BT + (48 + o_16)[None, :], z16)
    tl.store(
        mat_base + (16 + o_16)[:, None] * BT + (0 + o_16)[None, :],
        Ai_21.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (16 + o_16)[:, None] * BT + (16 + o_16)[None, :],
        Ai_22.to(tl.bfloat16),
    )
    tl.store(mat_base + (16 + o_16)[:, None] * BT + (32 + o_16)[None, :], z16)
    tl.store(mat_base + (16 + o_16)[:, None] * BT + (48 + o_16)[None, :], z16)
    tl.store(
        mat_base + (32 + o_16)[:, None] * BT + (0 + o_16)[None, :],
        Ai_31.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (32 + o_16)[:, None] * BT + (16 + o_16)[None, :],
        Ai_32.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (32 + o_16)[:, None] * BT + (32 + o_16)[None, :],
        Ai_33.to(tl.bfloat16),
    )
    tl.store(mat_base + (32 + o_16)[:, None] * BT + (48 + o_16)[None, :], z16)
    tl.store(
        mat_base + (48 + o_16)[:, None] * BT + (0 + o_16)[None, :],
        Ai_41.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (48 + o_16)[:, None] * BT + (16 + o_16)[None, :],
        Ai_42.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (48 + o_16)[:, None] * BT + (32 + o_16)[None, :],
        Ai_43.to(tl.bfloat16),
    )
    tl.store(
        mat_base + (48 + o_16)[:, None] * BT + (48 + o_16)[None, :],
        Ai_44.to(tl.bfloat16),
    )


@triton.jit
def _hm_fwd_wy_kernel(
    k_ptr,
    v_ptr,
    beta_ptr,
    g_ptr,
    A_ptr,
    w_ptr,
    u_ptr,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Compute w = A @ (k * beta * exp2(g)) and u = A @ (v * beta) for one (chunk, hv)."""
    i_t = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv % H
    i_bh = i_b * H + i_h
    t0 = i_t * BT
    o_t = tl.arange(0, BT)

    tok_h = i_bh.to(tl.int64) * T + t0
    tok_hv = i_bhv.to(tl.int64) * T + t0
    m_t = (t0 + o_t) < T if MASK_T else tl.full([BT], True, dtype=tl.int1)

    b_A = tl.load(
        A_ptr
        + (i_bhv.to(tl.int64) * NT + i_t) * (BT * BT)
        + o_t[:, None] * BT
        + o_t[None, :]
    )
    if MASK_T:
        b_beta = tl.load(beta_ptr + tok_hv + o_t, mask=m_t, other=0.0).to(tl.float32)
        b_g = tl.load(g_ptr + tok_hv + o_t, mask=m_t, other=0.0)
    else:
        b_beta = tl.load(beta_ptr + tok_hv + o_t).to(tl.float32)
        b_g = tl.load(g_ptr + tok_hv + o_t)
    b_scale_k = b_beta * tl.exp2(b_g)

    k_base = k_ptr + tok_h * K
    w_base = w_ptr + tok_hv * K
    v_base = v_ptr + tok_hv * V
    u_base = u_ptr + tok_hv * V

    for d_off in range(0, K, BD):
        o_d = d_off + tl.arange(0, BD)
        if MASK_T:
            b_k = tl.load(
                k_base + o_t[:, None] * K + o_d[None, :], mask=m_t[:, None], other=0.0
            ).to(tl.float32)
            b_v = tl.load(
                v_base + o_t[:, None] * V + o_d[None, :], mask=m_t[:, None], other=0.0
            ).to(tl.float32)
        else:
            b_k = tl.load(k_base + o_t[:, None] * K + o_d[None, :]).to(tl.float32)
            b_v = tl.load(v_base + o_t[:, None] * V + o_d[None, :]).to(tl.float32)
        b_w = tl.dot(b_A, (b_k.to(tl.float32) * b_scale_k[:, None]).to(tl.bfloat16))
        b_u = tl.dot(b_A, (b_v.to(tl.float32) * b_beta[:, None]).to(tl.bfloat16))
        if MASK_T:
            tl.store(
                w_base + o_t[:, None] * K + o_d[None, :],
                b_w.to(tl.bfloat16),
                mask=m_t[:, None],
            )
            tl.store(
                u_base + o_t[:, None] * V + o_d[None, :],
                b_u.to(tl.bfloat16),
                mask=m_t[:, None],
            )
        else:
            tl.store(w_base + o_t[:, None] * K + o_d[None, :], b_w.to(tl.bfloat16))
            tl.store(u_base + o_t[:, None] * V + o_d[None, :], b_u.to(tl.bfloat16))


@triton.jit
def _hm_fwd_ho_qk_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    u_ptr,
    g_ptr,
    qk_ptr,
    o_ptr,
    h_ptr,
    v_new_ptr,
    scale,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    SAVE_STATE: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Fused `fwd_h` + `fwd_o` using the precomputed `QK [B, H, NT, BT, BT]`.

    `SAVE_STATE` decides whether `h` and `v_new` are written, which is the difference between the
    discarded pass of a checkpointed layer and its recompute.
    """
    i_v = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv % H
    i_bh = i_b * H + i_h

    o_t = tl.arange(0, BT)
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_A = o_t[:, None] >= o_t[None, :]

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    b_h2 = tl.zeros([64, BV], dtype=tl.float32)

    q_head = q_ptr + i_bh.to(tl.int64) * T * K
    k_head = k_ptr + i_bh.to(tl.int64) * T * K
    qk_head = qk_ptr + i_bh.to(tl.int64) * NT * BT * BT
    w_head = w_ptr + i_bhv.to(tl.int64) * T * K
    u_head = u_ptr + i_bhv.to(tl.int64) * T * V
    o_head = o_ptr + i_bhv.to(tl.int64) * T * V
    g_head = g_ptr + i_bhv.to(tl.int64) * T
    if SAVE_STATE:
        vn_head = v_new_ptr + i_bhv.to(tl.int64) * T * V
        h_head = h_ptr + i_bhv.to(tl.int64) * NT * K * V

    for i_t in range(NT):
        t0 = i_t * BT
        m_t = (t0 + o_t) < T if MASK_T else tl.full([BT], True, dtype=tl.int1)

        b_h1_bf = b_h1.to(tl.bfloat16)
        b_h2_bf = b_h2.to(tl.bfloat16)
        if SAVE_STATE:
            h_cur = h_head + i_t * (K * V)
            tl.store(h_cur + o_k1[:, None] * V + o_v[None, :], b_h1_bf)
            tl.store(h_cur + o_k2[:, None] * V + o_v[None, :], b_h2_bf)

        if MASK_T:
            w1 = tl.load(
                w_head + (t0 + o_t)[:, None] * K + o_k1[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            w2 = tl.load(
                w_head + (t0 + o_t)[:, None] * K + o_k2[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            b_u = tl.load(
                u_head + (t0 + o_t)[:, None] * V + o_v[None, :],
                mask=m_t[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            w1 = tl.load(w_head + (t0 + o_t)[:, None] * K + o_k1[None, :])
            w2 = tl.load(w_head + (t0 + o_t)[:, None] * K + o_k2[None, :])
            b_u = tl.load(u_head + (t0 + o_t)[:, None] * V + o_v[None, :]).to(
                tl.float32
            )

        b_v = tl.dot(w1, b_h1_bf)
        b_v = tl.dot(w2, b_h2_bf, b_v)
        b_v_new = (b_u - b_v).to(tl.bfloat16)
        if SAVE_STATE:
            if MASK_T:
                tl.store(
                    vn_head + (t0 + o_t)[:, None] * V + o_v[None, :],
                    b_v_new,
                    mask=m_t[:, None],
                )
            else:
                tl.store(vn_head + (t0 + o_t)[:, None] * V + o_v[None, :], b_v_new)

        if MASK_T:
            q1 = tl.load(
                q_head + (t0 + o_t)[:, None] * K + o_k1[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            q2 = tl.load(
                q_head + (t0 + o_t)[:, None] * K + o_k2[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            b_g = tl.load(g_head + t0 + o_t, mask=m_t, other=0.0)
            last_idx = tl.minimum(t0 + BT, T) - 1
            b_gn = tl.load(g_head + last_idx)
        else:
            q1 = tl.load(q_head + (t0 + o_t)[:, None] * K + o_k1[None, :])
            q2 = tl.load(q_head + (t0 + o_t)[:, None] * K + o_k2[None, :])
            b_g = tl.load(g_head + t0 + o_t)
            b_gn = tl.load(g_head + t0 + (BT - 1))

        b_o = tl.dot(q1, b_h1_bf)
        b_o = tl.dot(q2, b_h2_bf, b_o)
        b_o = b_o * tl.exp2(b_g)[:, None]

        b_QK = tl.load(qk_head + i_t * (BT * BT) + o_t[:, None] * BT + o_t[None, :]).to(
            tl.float32
        )
        b_A = tl.where(
            m_A,
            b_QK * tl.exp2(tl.where(m_A, b_g[:, None] - b_g[None, :], 0.0)) * scale,
            0.0,
        ).to(tl.bfloat16)
        b_o = b_o * scale + tl.dot(b_A, b_v_new)
        if MASK_T:
            tl.store(
                o_head + (t0 + o_t)[:, None] * V + o_v[None, :],
                b_o.to(tl.bfloat16),
                mask=m_t[:, None],
            )
        else:
            tl.store(
                o_head + (t0 + o_t)[:, None] * V + o_v[None, :], b_o.to(tl.bfloat16)
            )

        b_g_decay = tl.exp2(b_gn)
        b_h1 *= b_g_decay
        b_h2 *= b_g_decay
        if MASK_T:
            b_v_scaled = tl.where(
                m_t[:, None], b_v_new.to(tl.float32) * tl.exp2(b_gn - b_g)[:, None], 0.0
            ).to(tl.bfloat16)
            k1T = tl.load(
                k_head + o_k1[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
            k2T = tl.load(
                k_head + o_k2[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
        else:
            b_v_scaled = (b_v_new.to(tl.float32) * tl.exp2(b_gn - b_g)[:, None]).to(
                tl.bfloat16
            )
            k1T = tl.load(k_head + o_k1[:, None] + (t0 + o_t)[None, :] * K)
            k2T = tl.load(k_head + o_k2[:, None] + (t0 + o_t)[None, :] * K)
        b_h1 = tl.dot(k1T, b_v_scaled, b_h1)
        b_h2 = tl.dot(k2T, b_v_scaled, b_h2)


@triton.jit
def _hm_bwd_dv_dhu_qk_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    g_ptr,
    qk_ptr,
    do_ptr,
    dh_ptr,
    dv_out_ptr,
    scale,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Fused dv_local + bwd_dhu using saved QK [B, H, NT, BT, BT]."""
    i_v = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv % H
    i_bh = i_b * H + i_h

    o_t = tl.arange(0, BT)
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_A = o_t[:, None] <= o_t[None, :]

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    b_dh2 = tl.zeros([64, BV], dtype=tl.float32)

    q_head = q_ptr + i_bh.to(tl.int64) * T * K
    k_head = k_ptr + i_bh.to(tl.int64) * T * K
    qk_head = qk_ptr + i_bh.to(tl.int64) * NT * BT * BT
    w_head = w_ptr + i_bhv.to(tl.int64) * T * K
    do_head = do_ptr + i_bhv.to(tl.int64) * T * V
    dvo_head = dv_out_ptr + i_bhv.to(tl.int64) * T * V
    g_head = g_ptr + i_bhv.to(tl.int64) * T
    dh_head = dh_ptr + i_bhv.to(tl.int64) * NT * K * V

    for rev in range(NT):
        i_t = NT - 1 - rev
        t0 = i_t * BT
        m_t = (t0 + o_t) < T if MASK_T else tl.full([BT], True, dtype=tl.int1)

        dh_cur = dh_head + i_t * (K * V)
        b_dh1_bf = b_dh1.to(tl.bfloat16)
        b_dh2_bf = b_dh2.to(tl.bfloat16)
        tl.store(dh_cur + o_k1[:, None] * V + o_v[None, :], b_dh1_bf)
        tl.store(dh_cur + o_k2[:, None] * V + o_v[None, :], b_dh2_bf)

        if MASK_T:
            b_g = tl.load(g_head + t0 + o_t, mask=m_t, other=0.0)
            last_idx = tl.minimum(t0 + BT, T) - 1
            b_gn = tl.load(g_head + last_idx)
            k1 = tl.load(
                k_head + (t0 + o_t)[:, None] * K + o_k1[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            k2 = tl.load(
                k_head + (t0 + o_t)[:, None] * K + o_k2[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
            b_do = tl.load(
                do_head + (t0 + o_t)[:, None] * V + o_v[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
        else:
            b_g = tl.load(g_head + t0 + o_t)
            b_gn = tl.load(g_head + t0 + (BT - 1))
            k1 = tl.load(k_head + (t0 + o_t)[:, None] * K + o_k1[None, :])
            k2 = tl.load(k_head + (t0 + o_t)[:, None] * K + o_k2[None, :])
            b_do = tl.load(do_head + (t0 + o_t)[:, None] * V + o_v[None, :])

        b_g_exp = tl.exp2(b_g)
        b_gn_g = tl.exp2(b_gn - b_g)

        b_dv = tl.dot(k1, b_dh1_bf)
        b_dv = tl.dot(k2, b_dh2_bf, b_dv)
        b_dv = b_dv * b_gn_g[:, None]

        b_KQ = tl.trans(
            tl.load(qk_head + i_t * (BT * BT) + o_t[:, None] * BT + o_t[None, :])
        ).to(tl.float32)
        b_A = tl.where(
            m_A,
            b_KQ * tl.exp2(tl.where(m_A, b_g[None, :] - b_g[:, None], 0.0)) * scale,
            0.0,
        ).to(tl.bfloat16)
        b_dv = tl.dot(b_A, b_do, b_dv)
        if MASK_T:
            b_dv = tl.where(m_t[:, None], b_dv, 0.0)
        b_dv_bf = b_dv.to(tl.bfloat16)
        if MASK_T:
            tl.store(
                dvo_head + (t0 + o_t)[:, None] * V + o_v[None, :],
                b_dv_bf,
                mask=m_t[:, None],
            )
        else:
            tl.store(dvo_head + (t0 + o_t)[:, None] * V + o_v[None, :], b_dv_bf)

        b_g_decay = tl.exp2(b_gn)
        b_dh1 *= b_g_decay
        b_dh2 *= b_g_decay

        if MASK_T:
            b_do_s = tl.where(
                m_t[:, None], b_do.to(tl.float32) * (b_g_exp * scale)[:, None], 0.0
            ).to(tl.bfloat16)
            q1T = tl.load(
                q_head + o_k1[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
            q2T = tl.load(
                q_head + o_k2[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
            w1T = tl.load(
                w_head + o_k1[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
            w2T = tl.load(
                w_head + o_k2[:, None] + (t0 + o_t)[None, :] * K,
                mask=m_t[None, :],
                other=0.0,
            )
        else:
            b_do_s = (b_do.to(tl.float32) * (b_g_exp * scale)[:, None]).to(tl.bfloat16)
            q1T = tl.load(q_head + o_k1[:, None] + (t0 + o_t)[None, :] * K)
            q2T = tl.load(q_head + o_k2[:, None] + (t0 + o_t)[None, :] * K)
            w1T = tl.load(w_head + o_k1[:, None] + (t0 + o_t)[None, :] * K)
            w2T = tl.load(w_head + o_k2[:, None] + (t0 + o_t)[None, :] * K)

        b_dh1 = tl.dot(q1T, b_do_s, b_dh1) - tl.dot(w1T, b_dv_bf)
        b_dh2 = tl.dot(q2T, b_do_s, b_dh2) - tl.dot(w2T, b_dv_bf)


@triton.jit
def _hm_bwd_wy_dqkg_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    v_new_ptr,
    g_ptr,
    beta_ptr,
    A_ptr,
    h_ptr,
    do_ptr,
    dh_ptr,
    dv_ptr,
    dq_ptr,
    dk_ptr,
    dv2_ptr,
    dg_ptr,
    db_ptr,
    scale,
    T,
    NT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Fused WY + `dq, dk, dg, db` backward for one (chunk, hv), writing `dv2 = beta * dvb`.

    `dg` is the exact `dL/d(g_log2_cs)`, i.e. `ln(2) * dL/d(g_raw_cs)`, the Jacobian that the reverse
    cumsum in `gdn_fused_prep` inverts.
    """
    i_t = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv % H
    i_bh = i_b * H + i_h
    t0 = i_t * BT

    o_t = tl.arange(0, BT)
    m_t = (t0 + o_t) < T if MASK_T else tl.full([BT], True, dtype=tl.int1)
    m_s = o_t[:, None] >= o_t[None, :]
    m_dA = o_t[:, None] > o_t[None, :]
    last_local = (tl.minimum(t0 + BT, T) - 1 - t0) if MASK_T else (BT - 1)
    m_last = o_t == last_local

    tok_h = i_bh.to(tl.int64) * T + t0
    tok_hv = i_bhv.to(tl.int64) * T + t0
    mat_off = (i_bhv.to(tl.int64) * NT + i_t) * (BT * BT)
    h_off = (i_bhv.to(tl.int64) * NT + i_t) * (K * V)

    q_base = q_ptr + tok_h * K
    k_base = k_ptr + tok_h * K
    dq_base = dq_ptr + tok_hv * K
    dk_base = dk_ptr + tok_hv * K
    v_base = v_ptr + tok_hv * V
    vn_base = v_new_ptr + tok_hv * V
    do_base = do_ptr + tok_hv * V
    dv_base = dv_ptr + tok_hv * V
    dv2_base = dv2_ptr + tok_hv * V
    h_base = h_ptr + h_off
    dh_base = dh_ptr + h_off
    A_base = A_ptr + mat_off

    if MASK_T:
        b_beta = tl.load(beta_ptr + tok_hv + o_t, mask=m_t, other=0.0).to(tl.float32)
    else:
        b_beta = tl.load(beta_ptr + tok_hv + o_t).to(tl.float32)
    b_AT = tl.trans(tl.load(A_base + o_t[:, None] * BT + o_t[None, :]))
    b_inv_beta = 1.0 / tl.where(b_beta > 0.0, b_beta, 1.0)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)

    for v_off in range(0, V, BV):
        o_v = v_off + tl.arange(0, BV)
        if MASK_T:
            b_dv = tl.load(
                dv_base + o_t[:, None] * V + o_v[None, :], mask=m_t[:, None], other=0.0
            )
            b_v = tl.load(
                v_base + o_t[:, None] * V + o_v[None, :], mask=m_t[:, None], other=0.0
            ).to(tl.float32)
            b_vn = tl.load(
                vn_base + o_t[:, None] * V + o_v[None, :], mask=m_t[:, None], other=0.0
            )
            b_do = tl.load(
                do_base + o_t[:, None] * V + o_v[None, :], mask=m_t[:, None], other=0.0
            )
        else:
            b_dv = tl.load(dv_base + o_t[:, None] * V + o_v[None, :])
            b_v = tl.load(v_base + o_t[:, None] * V + o_v[None, :]).to(tl.float32)
            b_vn = tl.load(vn_base + o_t[:, None] * V + o_v[None, :])
            b_do = tl.load(do_base + o_t[:, None] * V + o_v[None, :])

        b_dvb = tl.dot(b_AT, b_dv)
        if MASK_T:
            b_dvb = tl.where(m_t[:, None], b_dvb, 0.0)
            tl.store(
                dv2_base + o_t[:, None] * V + o_v[None, :],
                (b_dvb * b_beta[:, None]).to(tl.bfloat16),
                mask=m_t[:, None],
            )
        else:
            tl.store(
                dv2_base + o_t[:, None] * V + o_v[None, :],
                (b_dvb * b_beta[:, None]).to(tl.bfloat16),
            )
        b_db += tl.sum(b_dvb * b_v, axis=1)

        b_vnT = tl.trans(b_vn)
        b_dA = tl.dot(b_dvb.to(tl.bfloat16), b_vnT, b_dA)
        b_ds = tl.dot(b_do, b_vnT, b_ds)

    if MASK_T:
        b_g = tl.load(g_ptr + tok_hv + o_t, mask=m_t, other=0.0)
        b_gn = tl.load(g_ptr + tok_hv + last_local)
    else:
        b_g = tl.load(g_ptr + tok_hv + o_t)
        b_gn = tl.load(g_ptr + tok_hv + (BT - 1))
    b_g_exp = tl.exp2(b_g)
    b_gn_g_exp = tl.exp2(b_gn - b_g)

    g_diff = b_g[:, None] - b_g[None, :]
    g_exp = tl.exp2(tl.where(m_s, g_diff, 0.0))
    b_ds_bf16 = tl.where(m_s, b_ds * g_exp * scale, 0.0).to(tl.bfloat16)
    b_dA_f32 = tl.where(m_dA, -b_dA * g_exp, 0.0)
    b_dA_bf16 = b_dA_f32.to(tl.bfloat16)
    b_dsT_bf16 = tl.trans(b_ds_bf16)
    b_dAbT_bf16 = tl.trans((b_dA_f32 * b_beta[:, None]).to(tl.bfloat16))

    b_dg = tl.zeros([BT], dtype=tl.float32)
    b_dg_last_h = 0.0
    b_dg_last_k = 0.0

    for k_off in range(0, K, BK):
        o_k = k_off + tl.arange(0, BK)
        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dkgb = tl.zeros([BT, BK], dtype=tl.float32)

        for v_off in range(0, V, BV):
            o_v = v_off + tl.arange(0, BV)
            if MASK_T:
                b_do = tl.load(
                    do_base + o_t[:, None] * V + o_v[None, :],
                    mask=m_t[:, None],
                    other=0.0,
                )
                # `dv2 = beta * dvb` is the only form that has to reach DRAM, so the second loop
                # recovers `dvb` from it instead of keeping a second copy of the tile.
                b_dvb = (
                    tl.load(
                        dv2_base + o_t[:, None] * V + o_v[None, :],
                        mask=m_t[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    * b_inv_beta[:, None]
                ).to(tl.bfloat16)
                b_vn = tl.load(
                    vn_base + o_t[:, None] * V + o_v[None, :],
                    mask=m_t[:, None],
                    other=0.0,
                )
            else:
                b_do = tl.load(do_base + o_t[:, None] * V + o_v[None, :])
                b_dvb = (
                    tl.load(dv2_base + o_t[:, None] * V + o_v[None, :]).to(tl.float32)
                    * b_inv_beta[:, None]
                ).to(tl.bfloat16)
                b_vn = tl.load(vn_base + o_t[:, None] * V + o_v[None, :])
            b_h = tl.load(h_base + o_k[:, None] * V + o_v[None, :])
            b_dh = tl.load(dh_base + o_k[:, None] * V + o_v[None, :])
            b_hT = tl.trans(b_h)
            b_dhT = tl.trans(b_dh)
            b_dq = tl.dot(b_do, b_hT, b_dq)
            b_dkgb = tl.dot(b_dvb, b_hT, b_dkgb)
            b_dk = tl.dot(b_vn, b_dhT, b_dk)
            b_dg_last_h += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))

        if MASK_T:
            b_q = tl.load(
                q_base + o_t[:, None] * K + o_k[None, :], mask=m_t[:, None], other=0.0
            )
            b_k = tl.load(
                k_base + o_t[:, None] * K + o_k[None, :], mask=m_t[:, None], other=0.0
            )
        else:
            b_q = tl.load(q_base + o_t[:, None] * K + o_k[None, :])
            b_k = tl.load(k_base + o_t[:, None] * K + o_k[None, :])
        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_dq = b_dq * (b_g_exp * scale)[:, None]
        b_dk = b_dk * b_gn_g_exp[:, None]
        b_dg_last_k += tl.sum(b_dk * b_kf)

        b_dq = tl.dot(b_ds_bf16, b_k, b_dq)
        b_dg += tl.sum(b_dq * b_qf, axis=1)
        if MASK_T:
            tl.store(
                dq_base + o_t[:, None] * K + o_k[None, :],
                b_dq.to(tl.bfloat16),
                mask=m_t[:, None],
            )
        else:
            tl.store(dq_base + o_t[:, None] * K + o_k[None, :], b_dq.to(tl.bfloat16))

        b_dk = tl.dot(b_dsT_bf16, b_q, b_dk)
        b_dkb = tl.dot(b_dA_bf16, b_k)
        b_dk = tl.dot(b_dAbT_bf16, b_k, b_dk)

        b_dkb = b_dkb - b_dkgb * b_g_exp[:, None]
        b_dbk = tl.sum(b_dkb * b_kf, axis=1)
        b_db += b_dbk
        b_dg += b_dbk * b_beta - tl.sum(b_dk * b_kf, axis=1)
        b_dk += b_dkb * b_beta[:, None]
        if MASK_T:
            tl.store(
                dk_base + o_t[:, None] * K + o_k[None, :],
                b_dk.to(tl.bfloat16),
                mask=m_t[:, None],
            )
        else:
            tl.store(dk_base + o_t[:, None] * K + o_k[None, :], b_dk.to(tl.bfloat16))

    b_dg += tl.where(m_last, b_dg_last_h * tl.exp2(b_gn) + b_dg_last_k, 0.0)
    b_dg = b_dg * _LN2_CONST
    if MASK_T:
        tl.store(db_ptr + tok_hv + o_t, b_db.to(db_ptr.dtype.element_ty), mask=m_t)
        tl.store(dg_ptr + tok_hv + o_t, b_dg, mask=m_t)
    else:
        tl.store(db_ptr + tok_hv + o_t, b_db.to(db_ptr.dtype.element_ty))
        tl.store(dg_ptr + tok_hv + o_t, b_dg)


@triton.jit
def _hm_reduce_dqdk_kernel(
    dq_hv_ptr,
    dk_hv_ptr,
    dq_h_ptr,
    dk_h_ptr,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    BT_R: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Deterministically sum dq/dk across G tiled value heads (`i_hv = g * H + i_h`)."""
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh % H
    t0 = i_t * BT_R
    o_t = t0 + tl.arange(0, BT_R)
    o_k = tl.arange(0, K)
    m_t = o_t < T if MASK_T else tl.full([BT_R], True, dtype=tl.int1)

    acc_q = tl.zeros([BT_R, K], dtype=tl.float32)
    acc_k = tl.zeros([BT_R, K], dtype=tl.float32)
    for g_idx in tl.static_range(G):
        i_bhv = i_b * HV + g_idx * H + i_h
        off = (i_bhv.to(tl.int64) * T + o_t[:, None]) * K + o_k[None, :]
        if MASK_T:
            acc_q += tl.load(dq_hv_ptr + off, mask=m_t[:, None], other=0.0).to(
                tl.float32
            )
            acc_k += tl.load(dk_hv_ptr + off, mask=m_t[:, None], other=0.0).to(
                tl.float32
            )
        else:
            acc_q += tl.load(dq_hv_ptr + off).to(tl.float32)
            acc_k += tl.load(dk_hv_ptr + off).to(tl.float32)

    out_off = (i_bh.to(tl.int64) * T + o_t[:, None]) * K + o_k[None, :]
    if MASK_T:
        tl.store(dq_h_ptr + out_off, acc_q.to(tl.bfloat16), mask=m_t[:, None])
        tl.store(dk_h_ptr + out_off, acc_k.to(tl.bfloat16), mask=m_t[:, None])
    else:
        tl.store(dq_h_ptr + out_off, acc_q.to(tl.bfloat16))
        tl.store(dk_h_ptr + out_off, acc_k.to(tl.bfloat16))


@triton.jit
def _hm_rms_norm_gated_fwd_kernel(
    o_hm_ptr,
    z_tm_ptr,
    w_ptr,
    y_tm_ptr,
    rstd_ptr,
    T,
    eps,
    HV: tl.constexpr,
    D: tl.constexpr,
    BG: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
):
    """One program per (token, group of `BG` value heads): the gate side (`z` and `y`) is token-major, so
    this is the widest contiguous run it can read.
    """
    i_t = tl.program_id(0)
    i_bhg = tl.program_id(1)
    n_hg: tl.constexpr = HV // BG
    i_b = i_bhg // n_hg
    i_hg = i_bhg % n_hg
    o_hv = i_hg * BG + tl.arange(0, BG)
    o_d = tl.arange(0, D)

    w = tl.load(w_ptr + o_d).to(tl.float32)
    ox = tl.load(
        o_hm_ptr
        + i_b.to(tl.int64) * HV * T * D
        + o_hv[:, None] * (T * D)
        + i_t.to(tl.int64) * D
        + o_d[None, :]
    ).to(tl.float32)
    tm_off = i_b.to(tl.int64) * T * HV * D + i_t.to(tl.int64) * (HV * D)
    zv = tl.load(z_tm_ptr + tm_off + o_hv[:, None] * D + o_d[None, :]).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(ox * ox, axis=1) * (1.0 / D) + eps)
    sig = tl.sigmoid(zv)
    gate = sig if USE_SIGMOID else (zv * sig)
    yv = ox * rstd[:, None] * w * gate
    tl.store(rstd_ptr + i_b.to(tl.int64) * T * HV + i_t.to(tl.int64) * HV + o_hv, rstd)
    tl.store(
        y_tm_ptr + tm_off + o_hv[:, None] * D + o_d[None, :],
        yv.to(y_tm_ptr.dtype.element_ty),
    )


@triton.jit
def _hm_rms_norm_gated_bwd_kernel(
    dy_tm_ptr,
    o_hm_ptr,
    z_tm_ptr,
    w_ptr,
    rstd_ptr,
    do_hm_ptr,
    dz_tm_ptr,
    T,
    HV: tl.constexpr,
    D: tl.constexpr,
    BG: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
):
    """One program per (token, value-head group), the mirror of the forward."""
    i_t = tl.program_id(0)
    i_bhg = tl.program_id(1)
    n_hg: tl.constexpr = HV // BG
    i_b = i_bhg // n_hg
    i_hg = i_bhg % n_hg
    o_hv = i_hg * BG + tl.arange(0, BG)
    o_d = tl.arange(0, D)

    w = tl.load(w_ptr + o_d).to(tl.float32)
    ox = tl.load(
        o_hm_ptr
        + i_b.to(tl.int64) * HV * T * D
        + o_hv[:, None] * (T * D)
        + i_t.to(tl.int64) * D
        + o_d[None, :]
    ).to(tl.float32)
    rstd = tl.load(rstd_ptr + i_b.to(tl.int64) * T * HV + i_t.to(tl.int64) * HV + o_hv)
    tm_off = i_b.to(tl.int64) * T * HV * D + i_t.to(tl.int64) * (HV * D)
    tm_row = tm_off + o_hv[:, None] * D + o_d[None, :]
    zv = tl.load(z_tm_ptr + tm_row).to(tl.float32)
    dy = tl.load(dy_tm_ptr + tm_row).to(tl.float32)

    xhat = ox * rstd[:, None]
    sig = tl.sigmoid(zv)
    if USE_SIGMOID:
        gate = sig
        dgate = sig * (1.0 - sig)
    else:
        gate = zv * sig
        dgate = sig * (1.0 + zv * (1.0 - sig))
    dz = dy * xhat * w * dgate
    dxhat = dy * gate * w
    c1 = tl.sum(dxhat * xhat, axis=1) * (1.0 / D)
    do_val = (dxhat - xhat * c1[:, None]) * rstd[:, None]
    tl.store(
        do_hm_ptr
        + i_b.to(tl.int64) * HV * T * D
        + o_hv[:, None] * (T * D)
        + i_t.to(tl.int64) * D
        + o_d[None, :],
        do_val.to(do_hm_ptr.dtype.element_ty),
    )
    tl.store(dz_tm_ptr + tm_row, dz.to(dz_tm_ptr.dtype.element_ty))


@triton.jit
def _hm_rms_norm_gated_dw_kernel(
    dy_tm_ptr,
    o_hm_ptr,
    z_tm_ptr,
    rstd_ptr,
    dw_part_ptr,
    T,
    n_ch,
    HV: tl.constexpr,
    D: tl.constexpr,
    BG: tl.constexpr,
    BCH: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
):
    """`dL/d(weight)` only, when the norm weight is trainable: one `[BG, D]` partial per token block,
    so the partials are disjoint and `torch` sums them in a fixed order.
    """
    i_c = tl.program_id(0)
    i_bhg = tl.program_id(1)
    n_hg: tl.constexpr = HV // BG
    i_b = i_bhg // n_hg
    i_hg = i_bhg % n_hg
    o_hv = i_hg * BG + tl.arange(0, BG)
    o_d = tl.arange(0, D)

    dw_acc = tl.zeros([BG, D], dtype=tl.float32)
    for s in range(BCH):
        t = i_c * BCH + s
        if t < T:
            ox = tl.load(
                o_hm_ptr
                + i_b.to(tl.int64) * HV * T * D
                + o_hv[:, None] * (T * D)
                + t.to(tl.int64) * D
                + o_d[None, :]
            ).to(tl.float32)
            rstd = tl.load(
                rstd_ptr + i_b.to(tl.int64) * T * HV + t.to(tl.int64) * HV + o_hv
            )
            tm_row = (
                i_b.to(tl.int64) * T * HV * D
                + t.to(tl.int64) * (HV * D)
                + o_hv[:, None] * D
                + o_d[None, :]
            )
            zv = tl.load(z_tm_ptr + tm_row).to(tl.float32)
            dy = tl.load(dy_tm_ptr + tm_row).to(tl.float32)
            sig = tl.sigmoid(zv)
            gate = sig if USE_SIGMOID else (zv * sig)
            dw_acc += dy * (ox * rstd[:, None]) * gate

    slot = (i_b.to(tl.int64) * n_hg + i_hg) * n_ch + i_c
    tl.store(
        dw_part_ptr + slot * (BG * D) + tl.arange(0, BG)[:, None] * D + o_d[None, :],
        dw_acc,
    )


class _GdnCoreHeadMajorFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        save_state: bool,
        alloc_state: bool,
    ) -> torch.Tensor:
        # Shapes: q, k: [B, H, T, K]. v: [B, HV, T, V]. g, beta: [B, HV, T]
        B, H, T, K = q.shape
        _, HV, _, V = v.shape
        if K != 128 or V != 128:
            raise ValueError(f"gdn_core requires K=V=128, got K={K}, V={V}")
        if HV % H != 0:
            raise ValueError(f"HV ({HV}) must be a multiple of H ({H})")

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()

        NT = triton.cdiv(T, CHUNK_SIZE)
        mask_t = bool(T % CHUNK_SIZE)
        device = q.device

        g_cs = g

        qk = torch.empty(
            (B, H, NT, CHUNK_SIZE, CHUNK_SIZE), dtype=torch.float32, device=device
        )
        kk = torch.empty(
            (B, H, NT, CHUNK_SIZE, CHUNK_SIZE), dtype=torch.float32, device=device
        )
        _hm_compute_qk_kk_kernel[(NT, B * H)](
            q,
            k,
            qk,
            kk,
            T,
            NT=NT,
            H=H,
            K=K,
            BT=CHUNK_SIZE,
            BK=64,
            MASK_T=mask_t,
            num_warps=8,
            num_stages=2,
        )

        A = torch.empty(
            (B, HV, NT, CHUNK_SIZE, CHUNK_SIZE), dtype=torch.bfloat16, device=device
        )
        _hm_solve_from_kk_kernel[(NT, B * HV)](
            kk,
            g_cs,
            beta,
            A,
            T,
            NT=NT,
            H=H,
            HV=HV,
            BT=CHUNK_SIZE,
            MASK_T=mask_t,
            num_warps=1,
            num_stages=1,
        )
        del kk

        w = torch.empty((B, HV, T, K), dtype=torch.bfloat16, device=device)
        u = torch.empty((B, HV, T, V), dtype=torch.bfloat16, device=device)
        _hm_fwd_wy_kernel[(NT, B * HV)](
            k,
            v,
            beta,
            g_cs,
            A,
            w,
            u,
            T,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=CHUNK_SIZE,
            BD=128,
            MASK_T=mask_t,
            num_warps=16,
            num_stages=1,
        )

        o = torch.empty((B, HV, T, V), dtype=torch.bfloat16, device=device)
        # `alloc_state` is true for both passes of a checkpointed training block, including the one
        # whose tensors get thrown away: `torch.utils.checkpoint` compares the metadata of the tensors
        # each pass saves and rejects a block whose saves differ, so the shapes have to agree even when
        # the values are never read. `save_state` is what decides whether the kernel writes them.
        if alloc_state:
            h = torch.empty((B, HV, NT, K, V), dtype=torch.bfloat16, device=device)
            v_new = torch.empty((B, HV, T, V), dtype=torch.bfloat16, device=device)
        else:
            # Inference: the pointers are never accessed when SAVE_STATE=False.
            h = o
            v_new = o
        bv_ho = 32

        _hm_fwd_ho_qk_kernel[(V // bv_ho, B * HV)](
            q,
            k,
            w,
            u,
            g_cs,
            qk,
            o,
            h,
            v_new,
            scale,
            T,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=CHUNK_SIZE,
            BV=bv_ho,
            SAVE_STATE=save_state,
            MASK_T=mask_t,
            num_warps=8,
            num_stages=1,
        )

        if alloc_state:
            ctx.save_for_backward(q, k, v, g_cs, beta, A, qk, h, w, v_new)
            ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):  # ty: ignore[incompatible-method-override]
        q, k, v, g_cs, beta, A, qk, h, w, v_new = ctx.saved_tensors
        scale = ctx.scale

        do = do.contiguous()
        B, H, T, K = q.shape
        _, HV, _, V = v.shape
        NT = triton.cdiv(T, CHUNK_SIZE)
        mask_t = bool(T % CHUNK_SIZE)
        device = q.device

        dh = torch.empty((B, HV, NT, K, V), dtype=torch.bfloat16, device=device)
        dv = torch.empty((B, HV, T, V), dtype=torch.bfloat16, device=device)
        _hm_bwd_dv_dhu_qk_kernel[(V // 32, B * HV)](
            q,
            k,
            w,
            g_cs,
            qk,
            do,
            dh,
            dv,
            scale,
            T,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=CHUNK_SIZE,
            BV=32,
            MASK_T=mask_t,
            num_warps=8,
            num_stages=1,
        )

        dq_hv = torch.empty((B, HV, T, K), dtype=torch.bfloat16, device=device)
        dk_hv = torch.empty((B, HV, T, K), dtype=torch.bfloat16, device=device)
        dv2 = torch.empty((B, HV, T, V), dtype=torch.bfloat16, device=device)
        dg = torch.empty((B, HV, T), dtype=torch.float32, device=device)
        db = torch.empty((B, HV, T), dtype=beta.dtype, device=device)

        _hm_bwd_wy_dqkg_kernel[(NT, B * HV)](
            q,
            k,
            v,
            v_new,
            g_cs,
            beta,
            A,
            h,
            do,
            dh,
            dv,
            dq_hv,
            dk_hv,
            dv2,
            dg,
            db,
            scale,
            T,
            NT=NT,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=CHUNK_SIZE,
            BV=32,
            BK=32,
            MASK_T=mask_t,
            num_warps=8,
            num_stages=1,
        )

        if HV == H:
            dq, dk = dq_hv, dk_hv
        else:
            dq = torch.empty((B, H, T, K), dtype=torch.bfloat16, device=device)
            dk = torch.empty((B, H, T, K), dtype=torch.bfloat16, device=device)
            bt_r = 16
            _hm_reduce_dqdk_kernel[(triton.cdiv(T, bt_r), B * H)](
                dq_hv,
                dk_hv,
                dq,
                dk,
                T,
                H=H,
                HV=HV,
                G=HV // H,
                K=K,
                BT_R=bt_r,
                MASK_T=bool(T % bt_r),
                num_warps=4,
                num_stages=1,
            )

        return dq, dk, dv2, dg, db, None, None, None


_SAVES_ENABLED = contextvars.ContextVar("gdn_core_saves_enabled", default=True)


@contextlib.contextmanager
def _suppress_saves() -> Generator[None]:
    token = _SAVES_ENABLED.set(False)
    try:
        yield
    finally:
        _SAVES_ENABLED.reset(token)


def checkpoint_context_fn() -> tuple[AbstractContextManager, AbstractContextManager]:
    """`context_fn` for `torch.utils.checkpoint` with `use_reentrant=False`.

    Both passes run with grad enabled, so `torch.is_grad_enabled()` cannot tell the pass whose graph is
    discarded from the recompute. Marking the first one lets `gdn_core_head_major` leave `h` and
    `v_new` unwritten there. Eager training saves as it always did.
    """
    return _suppress_saves(), contextlib.nullcontext()


def gdn_core_head_major(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Head-major native-tiled GatedDeltaNet chunk rule.

    Args:
        q, k: `[B, H, T, 128]` bf16, native key heads. Value head `i_hv` reads key head `i_hv % H`.
        v: `[B, HV, T, 128]` bf16.
        g: `[B, HV, T]` fp32, already chunk-local cumsummed and scaled by `1 / ln(2)`, which is what
           `gdn_fused_prep.fused_prep` returns. The backward returns `dg` in the same scale.
        beta: `[B, HV, T]` bf16 or fp32.
        scale: Defaults to `K ** -0.5`.

    Returns:
        o: `[B, HV, T, 128]` bf16 in the head-major layout.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    # A gradient will flow through this call, so some pass of it needs the state buffers.
    builds_graph = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, g, beta)
    )
    save_state = builds_graph and _SAVES_ENABLED.get()
    return _GdnCoreHeadMajorFunction.apply(
        q, k, v, g, beta, float(scale), bool(save_state), bool(builds_graph)
    )


def _head_group(value_heads: int) -> int:
    """Widest power-of-two head group that divides `value_heads`, capped at `NORM_MAX_HEADS_PER_GROUP`."""
    group = 1
    while (
        group * 2 <= min(value_heads, NORM_MAX_HEADS_PER_GROUP)
        and value_heads % (group * 2) == 0
    ):
        group *= 2
    return group


class _HeadMajorRmsNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o_hm: torch.Tensor,
        z_tm: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_sigmoid: bool,
    ) -> torch.Tensor:
        # o_hm: [B, HV, T, D], z_tm: [B, T, HV, D], weight: [D]
        B, HV, T, D = o_hm.shape
        o_hm = o_hm.contiguous()
        z_tm = z_tm.contiguous()
        weight = weight.contiguous()
        y_tm = torch.empty((B, T, HV, D), dtype=o_hm.dtype, device=o_hm.device)
        rstd = torch.empty((B, T, HV), dtype=torch.float32, device=o_hm.device)
        bg = _head_group(HV)
        _hm_rms_norm_gated_fwd_kernel[(T, B * (HV // bg))](
            o_hm,
            z_tm,
            weight,
            y_tm,
            rstd,
            T,
            eps,
            HV=HV,
            D=D,
            BG=bg,
            USE_SIGMOID=use_sigmoid,
            num_warps=NORM_WARPS,
            num_stages=1,
        )
        ctx.save_for_backward(o_hm, z_tm, weight, rstd)
        ctx.use_sigmoid = use_sigmoid
        return y_tm

    @staticmethod
    def backward(ctx, dy_tm: torch.Tensor):  # ty: ignore[incompatible-method-override]
        o_hm, z_tm, weight, rstd = ctx.saved_tensors
        B, HV, T, D = o_hm.shape
        dy_tm = dy_tm.contiguous()
        do_hm = torch.empty_like(o_hm)
        dz_tm = torch.empty_like(z_tm)
        bg = _head_group(HV)
        n_hg = HV // bg

        _hm_rms_norm_gated_bwd_kernel[(T, B * n_hg)](
            dy_tm,
            o_hm,
            z_tm,
            weight,
            rstd,
            do_hm,
            dz_tm,
            T,
            HV=HV,
            D=D,
            BG=bg,
            USE_SIGMOID=ctx.use_sigmoid,
            num_warps=NORM_WARPS,
            num_stages=1,
        )

        dw = None
        if ctx.needs_input_grad[2]:
            n_ch = triton.cdiv(T, NORM_DW_BLOCK)
            dw_part = torch.empty(
                (B * n_hg * n_ch, bg, D), dtype=torch.float32, device=o_hm.device
            )
            _hm_rms_norm_gated_dw_kernel[(n_ch, B * n_hg)](
                dy_tm,
                o_hm,
                z_tm,
                rstd,
                dw_part,
                T,
                n_ch,
                HV=HV,
                D=D,
                BG=bg,
                BCH=NORM_DW_BLOCK,
                USE_SIGMOID=ctx.use_sigmoid,
                num_warps=NORM_WARPS,
                num_stages=1,
            )
            dw = (
                dw_part.view(B, n_hg, n_ch, bg, D)
                .sum(dim=(0, 2))
                .reshape(HV, D)
                .to(weight.dtype)
            )
        return do_hm, dz_tm, dw, None, None


def rms_norm_gated_head_major(
    o_hm: torch.Tensor,
    z_tm: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    activation: str = "silu",
) -> torch.Tensor:
    """Fused RMSNormGated converting head-major `o [B, HV, T, D]` + token-major `z [B, T, HV, D]`
    directly to token-major `y [B, T, HV, D]` (and reversing cleanly in backward)."""
    act = str(activation).lower()
    if act in ("silu", "swish"):
        use_sigmoid = False
    elif act == "sigmoid":
        use_sigmoid = True
    else:
        raise ValueError(f"Unsupported gated RMSNorm activation: {activation!r}")
    return _HeadMajorRmsNormGatedFunction.apply(
        o_hm, z_tm, weight, float(eps), use_sigmoid
    )


def report() -> dict[str, Any]:
    return {"chunk_size": CHUNK_SIZE, "layout": "head_major_native_tiled"}
