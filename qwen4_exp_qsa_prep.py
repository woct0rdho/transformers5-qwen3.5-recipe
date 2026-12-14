"""Fused QSA layer preparation, gate/Delta fusion, and the differentiable chain.

The module forward around the attention kernels has four pieces that each walked the whole
`[B, S, HQ * 256]` tensors: `q_norm`/`k_norm` (`(1 + weight)` RMSNorm), partial RoPE over the first
64 dims, the sigmoid gate multiply, and the backward counterparts. This module folds them together:

`qsa_prep_attention_autograd` takes the three projection outputs (`q_proj`, `k_proj`, `v_proj`)
and does the whole QSA layer between them and `o_proj`:
- RMSNorm + partial RoPE in registers, writing contiguous BHSD `Q` and `K` plus the FP32 inverse
  RMS (`q_invr`, `k_invr`, tiny). `V` is consumed through a transposed view of `v_proj` with no
  copy.
- The Gluon forward kernel writes both the pre-gate BHSD attention output (`O`, the backward's
  state) and the gated BSHD output (`y`, the `o_proj` input) in one epilogue. In the discarded
  checkpoint pass only `y` is written.
- Backward: one fused `gate + Delta` kernel reads `O`, `dY` and the gate half of `q_proj`, and
  writes `dO` (BHSD), `dGate` straight into the second half of the `q_proj` gradient buffer
  (BSHD, no `cat` copy), and `Delta` (so the separate Delta kernel is gone).
- The deterministic 5-GEMM Gluon backward: the `dK/dV` owner writes `dK`/`dV` and the bf16 `dS`
  tile to a triangular workspace, then the `dQ` owner computes `dQ = dS @ K` from it as one GEMM.
  One prep-backward kernel per Q and K applies the RoPE transpose and RMSNorm backward with the
  frozen `(1 + weight)` scale and writes the gradient directly into the first half of the
  `q_proj`/`k_proj` gradient buffers (BSHD). The K launch also transposes `dV` into the
  `v_proj` gradient layout.

The norm weights are frozen by contract (the adapters never train norms). A call with a weight that
requires grad raises rather than returning a missing gradient.
"""

import torch
import triton
import triton.language as tl

from gdn_core import _SAVES_ENABLED
from qwen4_exp_qsa_gluon import (
    qsa_dkdv_gluon,
    qsa_dq_gluon,
    qsa_ds_workspace,
    qsa_forward_gluon,
)

# Launch tables. The head dimension is the fastest grid axis for all three kernels: the BSHD
# projection/gradient strides are multiples of 4 KiB (12 KiB dY, 24 KiB q_proj/q_grad), so a
# token-fastest grid aliases L2/DRAM sets. Putting the head axis fastest spreads concurrent
# programs across the per-head offsets (1.5-1.7x measured on the prep kernels).
_PREP_FORWARD_BLOCK_M = 8
_PREP_FORWARD_WARPS = 1
_PREP_BACKWARD_BLOCK_M = 16
_PREP_BACKWARD_WARPS = 1
_GATE_DELTA_BLOCK_M = 16
_GATE_DELTA_WARPS = 4


@triton.jit
def _qsa_prep_forward_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    invr_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ib,
    stride_ih,
    stride_cb,
    stride_cs,
    eps,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """`(1 + weight)` RMSNorm plus partial RoPE for one head of one token block.

    The 256-wide row is four uniform 64-wide blocks so Triton assigns one layout to every load,
    reduction and store (no cross-block LDS conversions). The rotated pair (0..31 <-> 32..63) is
    formed inside the first block with a partner load at `d <-> d^32`. Partial RoPE uses the same
    `cos`/`sin[d]` for both halves and a sign that flips at d=32. The grid keeps the head dimension
    fastest so concurrent programs spread across the BSHD projection's per-head offsets instead of
    aliasing on its multiple-of-4 KiB token stride.
    """
    head = tl.program_id(0)
    block = tl.program_id(1)
    batch = tl.program_id(2)
    offs_m = block * BLOCK_M + tl.arange(0, BLOCK_M)
    d = tl.arange(0, 64)
    pair = tl.where(d < 32, d + 32, d - 32)
    base_x = x_ptr + batch * stride_xb + head * stride_xh + offs_m[:, None] * stride_xs
    base_o = (
        out_ptr + batch * stride_ob + head * stride_oh + offs_m[:, None] * stride_os
    )
    base_c = cos_ptr + batch * stride_cb + offs_m[:, None] * stride_cs
    base_s = sin_ptr + batch * stride_cb + offs_m[:, None] * stride_cs
    x0 = tl.load(base_x + d[None, :]).to(tl.float32)
    x1 = tl.load(base_x + (64 + d)[None, :]).to(tl.float32)
    x2 = tl.load(base_x + (128 + d)[None, :]).to(tl.float32)
    x3 = tl.load(base_x + (192 + d)[None, :]).to(tl.float32)
    sq = (
        tl.sum(x0 * x0, axis=1)
        + tl.sum(x1 * x1, axis=1)
        + tl.sum(x2 * x2, axis=1)
        + tl.sum(x3 * x3, axis=1)
    )
    invr = tl.rsqrt(sq / HEAD_DIM + eps)
    tl.store(invr_ptr + batch * stride_ib + head * stride_ih + offs_m, invr)
    invr_c = invr[:, None]
    x0p = tl.load(base_x + pair[None, :]).to(tl.float32)
    w0 = tl.load(weight_ptr + d).to(tl.float32)
    wp = tl.load(weight_ptr + pair).to(tl.float32)
    w1 = tl.load(weight_ptr + 64 + d).to(tl.float32)
    w2 = tl.load(weight_ptr + 128 + d).to(tl.float32)
    w3 = tl.load(weight_ptr + 192 + d).to(tl.float32)
    y0 = x0 * invr_c * (1.0 + w0[None, :])
    y0p = x0p * invr_c * (1.0 + wp[None, :])
    c = tl.load(base_c + d[None, :]).to(tl.float32)
    s = tl.load(base_s + d[None, :]).to(tl.float32)
    sign = tl.where(d < 32, -1.0, 1.0)[None, :]
    r0 = y0 * c + sign * y0p * s
    tl.store(base_o + d[None, :], r0.to(out_ptr.dtype.element_ty))
    tl.store(
        base_o + (64 + d)[None, :],
        (x1 * invr_c * (1.0 + w1[None, :])).to(out_ptr.dtype.element_ty),
    )
    tl.store(
        base_o + (128 + d)[None, :],
        (x2 * invr_c * (1.0 + w2[None, :])).to(out_ptr.dtype.element_ty),
    )
    tl.store(
        base_o + (192 + d)[None, :],
        (x3 * invr_c * (1.0 + w3[None, :])).to(out_ptr.dtype.element_ty),
    )


@triton.jit
def _qsa_prep_backward_kernel(
    xraw_ptr,
    dx_ptr,
    invr_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    dout_ptr,
    dv_ptr,
    dv_out_ptr,
    stride_xrb,
    stride_xrs,
    stride_xrh,
    stride_dxb,
    stride_dxh,
    stride_dxm,
    stride_ib,
    stride_ih,
    stride_cb,
    stride_cs,
    stride_ob,
    stride_oh,
    stride_om,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_vob,
    stride_voh,
    stride_vom,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TRANSPOSE_V: tl.constexpr,
):
    """RoPE-transpose + RMSNorm backward, reading the raw projection output for the norm state.

    `x_raw` is the projection view `[B, S, H, D]` (`q_proj`'s first half or `k_proj`), `dx` is the
    post-RoPE BHSD gradient from the attention owners. The norm state is `x_norm = x_raw * invr`, so
    it is recomputed directly instead of inverting RoPE and dividing by `(1 + weight)` - the
    checkpoint contains `1 + weight == 0` dims (bf16 `-1.0`), where that inverse does not exist.
    The RoPE gradient uses the transpose of the pair map:
    `dy1 = c1*dx1 + s2*dx2`, `dy2 = c2*dx2 - s1*dx1`, evaluated with a partner load at
    `d <-> d^32` and `sin[partner]`. The 64-wide block layout and head-fastest grid match the
    forward and avoid the BSHD token-stride set aliasing. With `TRANSPOSE_V`, `dv` (BHSD) is copied
    into `dv_out` (`[B, S, HKV, D]`).
    """
    head = tl.program_id(0)
    block = tl.program_id(1)
    batch = tl.program_id(2)
    offs_m = block * BLOCK_M + tl.arange(0, BLOCK_M)
    d = tl.arange(0, 64)
    pair = tl.where(d < 32, d + 32, d - 32)
    base_xr = (
        xraw_ptr + batch * stride_xrb + head * stride_xrh + offs_m[:, None] * stride_xrs
    )
    base_dx = (
        dx_ptr + batch * stride_dxb + head * stride_dxh + offs_m[:, None] * stride_dxm
    )
    base_o = (
        dout_ptr + batch * stride_ob + head * stride_oh + offs_m[:, None] * stride_om
    )
    base_c = cos_ptr + batch * stride_cb + offs_m[:, None] * stride_cs
    base_s = sin_ptr + batch * stride_cb + offs_m[:, None] * stride_cs
    invr = tl.load(invr_ptr + batch * stride_ib + head * stride_ih + offs_m)
    invr_c = invr[:, None]
    xr0 = tl.load(base_xr + d[None, :]).to(tl.float32)
    xr1 = tl.load(base_xr + (64 + d)[None, :]).to(tl.float32)
    xr2 = tl.load(base_xr + (128 + d)[None, :]).to(tl.float32)
    xr3 = tl.load(base_xr + (192 + d)[None, :]).to(tl.float32)
    gx0 = tl.load(base_dx + d[None, :]).to(tl.float32)
    gx1 = tl.load(base_dx + (64 + d)[None, :]).to(tl.float32)
    gx2 = tl.load(base_dx + (128 + d)[None, :]).to(tl.float32)
    gx3 = tl.load(base_dx + (192 + d)[None, :]).to(tl.float32)
    gx0p = tl.load(base_dx + pair[None, :]).to(tl.float32)
    c = tl.load(base_c + d[None, :]).to(tl.float32)
    sp = tl.load(base_s + pair[None, :]).to(tl.float32)
    sign = tl.where(d < 32, 1.0, -1.0)[None, :]
    dy0 = gx0 * c + sign * gx0p * sp
    w0 = tl.load(weight_ptr + d).to(tl.float32)
    w1 = tl.load(weight_ptr + 64 + d).to(tl.float32)
    w2 = tl.load(weight_ptr + 128 + d).to(tl.float32)
    w3 = tl.load(weight_ptr + 192 + d).to(tl.float32)
    g0 = dy0 * (1.0 + w0[None, :])
    g1 = gx1 * (1.0 + w1[None, :])
    g2 = gx2 * (1.0 + w2[None, :])
    g3 = gx3 * (1.0 + w3[None, :])
    xn0 = xr0 * invr_c
    xn1 = xr1 * invr_c
    xn2 = xr2 * invr_c
    xn3 = xr3 * invr_c
    dot = (
        tl.sum(g0 * xn0, axis=1)
        + tl.sum(g1 * xn1, axis=1)
        + tl.sum(g2 * xn2, axis=1)
        + tl.sum(g3 * xn3, axis=1)
    )
    coef = (dot / HEAD_DIM)[:, None]
    tl.store(
        base_o + d[None, :], (invr_c * (g0 - xn0 * coef)).to(dout_ptr.dtype.element_ty)
    )
    tl.store(
        base_o + (64 + d)[None, :],
        (invr_c * (g1 - xn1 * coef)).to(dout_ptr.dtype.element_ty),
    )
    tl.store(
        base_o + (128 + d)[None, :],
        (invr_c * (g2 - xn2 * coef)).to(dout_ptr.dtype.element_ty),
    )
    tl.store(
        base_o + (192 + d)[None, :],
        (invr_c * (g3 - xn3 * coef)).to(dout_ptr.dtype.element_ty),
    )
    if TRANSPOSE_V:
        base_v = (
            dv_ptr + batch * stride_vb + head * stride_vh + offs_m[:, None] * stride_vm
        )
        base_vo = (
            dv_out_ptr
            + batch * stride_vob
            + offs_m[:, None] * stride_vom
            + head * stride_voh
        )
        v0 = tl.load(base_v + d[None, :])
        v1 = tl.load(base_v + (64 + d)[None, :])
        v2 = tl.load(base_v + (128 + d)[None, :])
        v3 = tl.load(base_v + (192 + d)[None, :])
        tl.store(base_vo + d[None, :], v0)
        tl.store(base_vo + (64 + d)[None, :], v1)
        tl.store(base_vo + (128 + d)[None, :], v2)
        tl.store(base_vo + (192 + d)[None, :], v3)


@triton.jit
def _qsa_gate_delta_kernel(
    o_ptr,
    dy_ptr,
    gate_ptr,
    key_end_ptr,
    do_ptr,
    dgate_ptr,
    delta_ptr,
    stride_ob,
    stride_oh,
    stride_om,
    stride_dyb,
    stride_dym,
    stride_gb,
    stride_gh,
    stride_gm,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_gbw,
    stride_ghw,
    stride_gmw,
    stride_db,
    stride_dh,
    GATE_OFFSET: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused gate backward, `Delta`, and the gate half of the `q_proj` gradient.

    Reads the pre-gate output `O` (BHSD), the incoming `o_proj` gradient `dY` (BSHD) and the gate
    half of `q_proj`. Writes `dO = dY * sigmoid(gate)` (BHSD), `dGate` into the second half of the
    `q_proj` gradient buffer (BSHD) and `Delta = rowsum(dO * O)` in FP32. Padded query rows
    (`row >= key_end`) are written as exact zeros.
    """
    head = tl.program_id(0)
    block = tl.program_id(1)
    batch = tl.program_id(2)
    offs_m = block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    key_end = tl.load(key_end_ptr + batch)
    valid = offs_m < key_end

    o = tl.load(
        o_ptr
        + batch * stride_ob
        + head * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    dy = tl.load(
        dy_ptr
        + batch * stride_dyb
        + offs_m[:, None] * stride_dym
        + head * HEAD_DIM
        + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    gate = tl.load(
        gate_ptr
        + batch * stride_gb
        + offs_m[:, None] * stride_gm
        + head * stride_gh
        + GATE_OFFSET
        + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-gate))
    # Masked loads return exact zeros for padded rows, so `do`, `dgate` and `delta` are already
    # zero there without extra selects. Stores still write every row as exact zeros.
    do = dy * s
    dgate = dy * o * s * (1.0 - s)
    delta = tl.sum(do * o, axis=1)

    tl.store(
        do_ptr
        + batch * stride_dob
        + head * stride_doh
        + offs_m[:, None] * stride_dom
        + offs_d[None, :],
        do.to(do_ptr.dtype.element_ty),
    )
    tl.store(
        dgate_ptr
        + batch * stride_gbw
        + offs_m[:, None] * stride_gmw
        + head * stride_ghw
        + GATE_OFFSET
        + offs_d[None, :],
        dgate.to(dgate_ptr.dtype.element_ty),
    )
    tl.store(delta_ptr + batch * stride_db + head * stride_dh + offs_m, delta)


def _cos_strides(cos: torch.Tensor, batch: int) -> tuple[int, int]:
    if cos.dim() != 3 or cos.shape[-1] != 64:
        raise ValueError(f"cos/sin must be [B, S, 64], got {tuple(cos.shape)}")
    if cos.shape[0] not in (1, batch):
        raise ValueError(f"cos/sin batch {cos.shape[0]} does not match {batch}")
    stride_b = 0 if cos.shape[0] == 1 else cos.stride(0)
    return stride_b, cos.stride(1)


def _prep_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    invr: torch.Tensor,
    eps: float,
    heads: int,
    head_dim: int,
    rotary: int,
) -> None:
    batch, sequence = x.shape[0], x.shape[1]
    if head_dim != 256 or rotary != 64:
        raise ValueError("the fused QSA preparation serves head_dim 256 and rotary 64")
    if x.shape[-1] < head_dim:
        raise ValueError("projection output is narrower than the head dimension")
    cos_b, cos_s = _cos_strides(cos, batch)
    _qsa_prep_forward_kernel[(heads, sequence // _PREP_FORWARD_BLOCK_M, batch)](
        x,
        weight,
        cos,
        sin,
        out,
        invr,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        invr.stride(0),
        invr.stride(1),
        cos_b,
        cos_s,
        eps,
        HEAD_DIM=head_dim,
        BLOCK_M=_PREP_FORWARD_BLOCK_M,
        num_warps=_PREP_FORWARD_WARPS,
    )


class _QsaPrepAttentionFunction(torch.autograd.Function):
    """Differentiable QSA layer: prep -> attention (pre-gate + gated outputs) -> gate/Delta bwd."""

    @staticmethod
    def forward(
        ctx,
        q_proj_out,
        k_proj_out,
        v_proj_out,
        q_weight,
        k_weight,
        cos,
        sin,
        key_end,
        eps,
    ):
        batch, sequence, heads, gate_width = q_proj_out.shape
        head_dim = gate_width // 2
        kv_heads = k_proj_out.shape[2]
        if gate_width != 2 * head_dim or k_proj_out.shape[3] != head_dim:
            raise ValueError(
                "projection outputs do not share the expected head geometry"
            )
        if v_proj_out.shape[1:] != k_proj_out.shape[1:]:
            raise ValueError("k_proj and v_proj must share a shape")

        device = q_proj_out.device
        dtype = q_proj_out.dtype
        query = torch.empty(
            (batch, heads, sequence, head_dim), device=device, dtype=dtype
        )
        key = torch.empty(
            (batch, kv_heads, sequence, head_dim), device=device, dtype=dtype
        )
        q_invr = torch.empty(
            (batch, heads, sequence), device=device, dtype=torch.float32
        )
        k_invr = torch.empty(
            (batch, kv_heads, sequence), device=device, dtype=torch.float32
        )
        _prep_forward(
            q_proj_out,
            q_weight,
            cos,
            sin,
            query,
            q_invr,
            float(eps),
            heads,
            head_dim,
            64,
        )
        _prep_forward(
            k_proj_out,
            k_weight,
            cos,
            sin,
            key,
            k_invr,
            float(eps),
            kv_heads,
            head_dim,
            64,
        )
        # V needs no norm or rotation: its BSHD projection output viewed as BHSD is the contract.
        value = v_proj_out.transpose(1, 2)
        pre_output = torch.empty_like(query)
        gated = torch.empty(
            (batch, sequence, heads * head_dim), device=device, dtype=dtype
        )
        softmax_lse = torch.empty(
            (batch, heads, sequence), device=device, dtype=torch.float32
        )
        # The checkpoint's first pass discards saved tensors, so only `gated` (the real output) is
        # written there. The recompute pass and eager training write both.
        write_pre = _SAVES_ENABLED.get()
        gate_view = q_proj_out[..., head_dim:]
        qsa_forward_gluon(
            query,
            key,
            value,
            gate_view,
            key_end,
            gated,
            softmax_lse,
            pre_output=pre_output if write_pre else None,
            write_lse=write_pre,
        )
        ctx.save_for_backward(
            q_proj_out,
            k_proj_out,
            v_proj_out,
            query,
            key,
            value,
            pre_output,
            softmax_lse,
            q_invr,
            k_invr,
            q_weight,
            k_weight,
            cos,
            sin,
            key_end,
        )
        return gated

    @staticmethod
    def backward(ctx, doutput):  # ty: ignore[incompatible-method-override]
        (
            q_proj_out,
            k_proj_out,
            v_proj_out,
            query,
            key,
            value,
            pre_output,
            softmax_lse,
            q_invr,
            k_invr,
            q_weight,
            k_weight,
            cos,
            sin,
            key_end,
        ) = ctx.saved_tensors
        batch, sequence, heads, gate_width = q_proj_out.shape
        head_dim = gate_width // 2
        kv_heads = k_proj_out.shape[2]
        device = query.device
        if doutput.dim() != 3 or doutput.shape != (batch, sequence, heads * head_dim):
            raise ValueError(
                "the attention output gradient must be BSHD [B, S, HQ*256]"
            )
        if doutput.stride(-1) != 1:
            raise ValueError(
                "the attention output gradient must have a contiguous last dim"
            )
        q_grad = torch.empty_like(q_proj_out)
        k_grad = torch.empty_like(k_proj_out)
        v_grad = torch.empty_like(v_proj_out)
        d_attn = torch.empty_like(query)
        delta = torch.empty(
            (batch, heads, sequence), device=device, dtype=torch.float32
        )
        _qsa_gate_delta_kernel[(heads, sequence // _GATE_DELTA_BLOCK_M, batch)](
            pre_output,
            doutput,
            q_proj_out,
            key_end,
            d_attn,
            q_grad,
            delta,
            pre_output.stride(0),
            pre_output.stride(1),
            pre_output.stride(2),
            doutput.stride(0),
            doutput.stride(1),
            q_proj_out.stride(0),
            q_proj_out.stride(2),
            q_proj_out.stride(1),
            d_attn.stride(0),
            d_attn.stride(1),
            d_attn.stride(2),
            q_grad.stride(0),
            q_grad.stride(2),
            q_grad.stride(1),
            delta.stride(0),
            delta.stride(1),
            GATE_OFFSET=head_dim,
            HEAD_DIM=head_dim,
            BLOCK_M=_GATE_DELTA_BLOCK_M,
            num_warps=_GATE_DELTA_WARPS,
        )
        if head_dim != 256:
            raise ValueError(
                "the fused QSA preparation serves head_dim 256 and rotary 64"
            )
        d_query = torch.empty_like(query)
        d_key = torch.empty_like(key)
        d_value = torch.empty_like(key)
        ds_workspace = qsa_ds_workspace(batch, heads, sequence, device)
        qsa_dkdv_gluon(
            query,
            key,
            value,
            d_attn,
            delta,
            softmax_lse,
            key_end,
            d_key,
            d_value,
            ds_workspace,
        )
        qsa_dq_gluon(
            ds_workspace,
            key,
            key_end,
            d_query,
        )
        cos_b, cos_s = _cos_strides(cos, batch)
        _qsa_prep_backward_kernel[(heads, sequence // _PREP_BACKWARD_BLOCK_M, batch)](
            q_proj_out,
            d_query,
            q_invr,
            q_weight,
            cos,
            sin,
            q_grad,
            d_value,
            v_grad,
            q_proj_out.stride(0),
            q_proj_out.stride(1),
            q_proj_out.stride(2),
            d_query.stride(0),
            d_query.stride(1),
            d_query.stride(2),
            q_invr.stride(0),
            q_invr.stride(1),
            cos_b,
            cos_s,
            q_grad.stride(0),
            q_grad.stride(2),
            q_grad.stride(1),
            d_value.stride(0),
            d_value.stride(1),
            d_value.stride(2),
            v_grad.stride(0),
            v_grad.stride(2),
            v_grad.stride(1),
            HEAD_DIM=head_dim,
            BLOCK_M=_PREP_BACKWARD_BLOCK_M,
            TRANSPOSE_V=False,
            num_warps=_PREP_BACKWARD_WARPS,
        )
        _qsa_prep_backward_kernel[
            (kv_heads, sequence // _PREP_BACKWARD_BLOCK_M, batch)
        ](
            k_proj_out,
            d_key,
            k_invr,
            k_weight,
            cos,
            sin,
            k_grad,
            d_value,
            v_grad,
            k_proj_out.stride(0),
            k_proj_out.stride(1),
            k_proj_out.stride(2),
            d_key.stride(0),
            d_key.stride(1),
            d_key.stride(2),
            k_invr.stride(0),
            k_invr.stride(1),
            cos_b,
            cos_s,
            k_grad.stride(0),
            k_grad.stride(2),
            k_grad.stride(1),
            d_value.stride(0),
            d_value.stride(1),
            d_value.stride(2),
            v_grad.stride(0),
            v_grad.stride(2),
            v_grad.stride(1),
            HEAD_DIM=head_dim,
            BLOCK_M=_PREP_BACKWARD_BLOCK_M,
            TRANSPOSE_V=True,
            num_warps=_PREP_BACKWARD_WARPS,
        )
        return q_grad, k_grad, v_grad, None, None, None, None, None, None


def qsa_prep_attention_autograd(
    q_proj_out: torch.Tensor,
    k_proj_out: torch.Tensor,
    v_proj_out: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    key_end: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Differentiable QSA attention from the `q_proj`/`k_proj`/`v_proj` outputs.

    `q_proj_out` is `[B, S, HQ, 512]` (query first, gate second), `k_proj_out` and `v_proj_out` are
    `[B, S, HKV, 256]`, `q_weight`/`k_weight` are the frozen RMSNorm weights (`(1 + weight)`
    contract), `cos`/`sin` are `[B or 1, S, 64]`, and `key_end` is `[B]` int32. Returns the gated
    attention output in the `o_proj` input layout `[B, S, HQ*256]`.
    """
    if (
        q_proj_out.stride(-1) != 1
        or k_proj_out.stride(-1) != 1
        or v_proj_out.stride(-1) != 1
    ):
        raise ValueError("projection outputs must have a contiguous last dimension")
    if q_proj_out.dim() != 4 or q_proj_out.shape[-1] != 512:
        raise ValueError("q_proj_out must be [B, S, HQ, 512]")
    if k_proj_out.dim() != 4 or v_proj_out.dim() != 4:
        raise ValueError("k_proj_out and v_proj_out must be [B, S, HKV, 256]")
    if (
        q_proj_out.dtype != torch.bfloat16
        or k_proj_out.dtype != torch.bfloat16
        or v_proj_out.dtype != torch.bfloat16
    ):
        raise ValueError("the QSA preparation serves bfloat16 projections only")
    if key_end.dtype != torch.int32 or tuple(key_end.shape) != (q_proj_out.shape[0],):
        raise ValueError("key_end must be int32 [B]")
    # The norm weights are frozen by adapter injection (the training contract). Inference under
    # `torch.no_grad()` does not need their gradients, so the check only applies in grad mode.
    if torch.is_grad_enabled() and (q_weight.requires_grad or k_weight.requires_grad):
        raise RuntimeError(
            "the fused QSA preparation assumes frozen norm weights. "
            "A norm weight that requires grad has no gradient path"
        )
    return _QsaPrepAttentionFunction.apply(
        q_proj_out, k_proj_out, v_proj_out, q_weight, k_weight, cos, sin, key_end, eps
    )
