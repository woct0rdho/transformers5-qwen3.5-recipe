"""The GatedDeltaNet layer: head-major preparation, core and gated norm.

One fused pass per direction replaces the projection-to-core chain: conv + SiLU + L2 norm + gate, all
written in the head-major layout the core reads, and the same three in reverse for the backward. The
patched layer forward is `fused_prep` -> `gdn_core_head_major` -> `rms_norm_gated_head_major`.

There is no second implementation: a geometry the kernels do not serve is rejected when the patch is
installed, and a call they cannot take (a decode cache, variable lengths) raises rather than silently
running something else. The kernels' design, budget and optimization log are in
`docs/plan_qwen4_exp_gdn_forward.md` and `docs/plan_qwen4_exp_gdn_backward.md`.
"""

import sys
from collections.abc import Mapping
from typing import Any, cast

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedDeltaNet
from triton.language.extra import libdevice

from gdn_core import (
    gdn_core_head_major,
    rms_norm_gated_head_major,
)
from gdn_core import report as gdn_core_report
from gdn_tiled_value_heads import record_tiled_broadcast
from module_patching import (
    ModulePatchSpec,
    patch_module_forwards,
    require_complete_inventory,
)

# Token rows per conv program (3-row backward halo is 3/128 = 2.3% extra work).
BLOCK_T = 128
# Chunk size for gate/cumsum blocks.
GATE_CHUNK = 64
# Channels per program in the partial reduction.
BLOCK_REDUCE = 64
# Convolution taps, the head dimension the kernels compile for, and the L2-norm epsilon.
TAPS = 4
KERNEL_HEAD_DIM = 128
L2_EPS = 1e-6
RCP_LN2 = 1.4426950408889634
_RCP_LN2_CONST = tl.constexpr(RCP_LN2)


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _softplus(x):
    return tl.where(x > 20.0, x, libdevice.log1p(tl.exp(x)))


@triton.jit
def _prep_conv_fwd_kernel(
    mixed_ptr,
    weight_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    T,
    C,
    D: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    EPS: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Single-warp shift-register causal conv + SiLU + L2 norm for one head and token block."""
    gid = tl.program_id(0)
    pid_t = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)

    if gid < H:
        kind = 0
        head = gid
        channel = head * D
    elif gid < 2 * H:
        kind = 1
        head = gid - H
        channel = (H + head) * D
    else:
        kind = 2
        head = gid - 2 * H
        channel = (2 * H + head) * D

    cols = tl.arange(0, D)
    t0 = pid_t * BT
    mixed = mixed_ptr + batch * T * C + channel
    w_base = weight_ptr + (channel + cols) * K

    w0 = tl.load(w_base + 0).to(tl.float32)
    w1 = tl.load(w_base + 1).to(tl.float32)
    w2 = tl.load(w_base + 2).to(tl.float32)
    w3 = tl.load(w_base + 3).to(tl.float32)

    if kind == 0:
        out_base = q_ptr + batch * T * H * D
    elif kind == 1:
        out_base = k_ptr + batch * T * H * D
    else:
        out_base = v_ptr + batch * T * HV * D

    # Preload 3 left-context rows into shift-register window.
    r0 = t0 - 3
    m0 = (r0 >= 0) & (r0 < T) if MASK_T else (r0 >= 0)
    x0 = tl.load(mixed + r0.to(tl.int64) * C + cols, mask=m0, other=0.0).to(tl.float32)
    r1 = t0 - 2
    m1 = (r1 >= 0) & (r1 < T) if MASK_T else (r1 >= 0)
    x1 = tl.load(mixed + r1.to(tl.int64) * C + cols, mask=m1, other=0.0).to(tl.float32)
    r2 = t0 - 1
    m2 = (r2 >= 0) & (r2 < T) if MASK_T else (r2 >= 0)
    x2 = tl.load(mixed + r2.to(tl.int64) * C + cols, mask=m2, other=0.0).to(tl.float32)

    for s in range(BT):
        t = t0 + s
        valid = (t < T) if MASK_T else True
        x3 = tl.load(mixed + t.to(tl.int64) * C + cols, mask=valid, other=0.0).to(
            tl.float32
        )
        z = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        x = _silu(z)
        if kind == 2:
            tl.store(
                out_base + head.to(tl.int64) * T * D + t.to(tl.int64) * D + cols,
                x.to(v_ptr.dtype.element_ty),
                mask=valid,
            )
        else:
            # Match reference BF16 rounding before L2 norm.
            xb = x.to(tl.bfloat16).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xb * xb, axis=0) + EPS)
            y = (xb * rstd).to(tl.bfloat16)
            tl.store(
                out_base + head.to(tl.int64) * T * D + t.to(tl.int64) * D + cols,
                y,
                mask=valid,
            )
        x0 = x1
        x1 = x2
        x2 = x3


@triton.jit
def _prep_gate_fwd_kernel(
    a_ptr,
    b_ptr,
    alog_ptr,
    dtb_ptr,
    g_ptr,
    beta_ptr,
    T,
    HV: tl.constexpr,
    HVP: tl.constexpr,
    CHUNK: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Coalesced gate and beta forward over one chunk, fused with the chunk-local log2 cumsum."""
    pid_c = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)

    heads = tl.arange(0, HVP)
    mask_h = heads < HV
    t0 = pid_c * CHUNK
    base = batch * T * HV

    neg_exp_alog = -tl.exp(
        tl.load(alog_ptr + heads, mask=mask_h, other=0.0).to(tl.float32)
    )
    dtb = tl.load(dtb_ptr + heads, mask=mask_h, other=0.0).to(tl.float32)

    # A 2D tile: coalesced loads along the value-head axis, a vectorized cumsum along the chunk, and
    # coalesced stores along the token axis of the head-major output.
    o_s = tl.arange(0, CHUNK)
    t = t0 + o_s
    mask_t = (t < T) if MASK_T else tl.full([CHUNK], True, dtype=tl.int1)
    in_off = base + t[:, None].to(tl.int64) * HV + heads[None, :]
    av = tl.load(a_ptr + in_off, mask=mask_t[:, None] & mask_h[None, :], other=0.0)
    bv = tl.load(b_ptr + in_off, mask=mask_t[:, None] & mask_h[None, :], other=0.0)
    gv = neg_exp_alog[None, :] * _softplus(av.to(tl.float32) + dtb[None, :])
    gv = tl.cumsum(gv * _RCP_LN2_CONST, axis=0)
    beta_v = tl.sigmoid(bv.to(tl.float32)).to(beta_ptr.dtype.element_ty)

    out_off = base + heads[:, None].to(tl.int64) * T + t[None, :]
    out_mask = mask_h[:, None] & mask_t[None, :]
    tl.store(g_ptr + out_off, tl.trans(gv), mask=out_mask)
    tl.store(beta_ptr + out_off, tl.trans(beta_v), mask=out_mask)


@triton.jit
def _prep_conv_bwd_kernel(
    mixed_ptr,
    weight_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dmixed_ptr,
    dw_partial_ptr,
    T,
    C,
    NT,
    D: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    EPS: tl.constexpr,
):
    """Single-pass 3-row-halo backward writing `d_mixed` directly and accumulating `dw` partials."""
    gid = tl.program_id(0)
    pid_t = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)

    if gid < H:
        kind = 0
        head = gid
        channel = head * D
    elif gid < 2 * H:
        kind = 1
        head = gid - H
        channel = (H + head) * D
    else:
        kind = 2
        head = gid - 2 * H
        channel = (2 * H + head) * D

    cols = tl.arange(0, D)
    t0 = pid_t * BT
    mixed = mixed_ptr + batch * T * C + channel
    dmixed = dmixed_ptr + batch * T * C + channel
    w_base = weight_ptr + (channel + cols) * K

    w0 = tl.load(w_base + 0).to(tl.float32)
    w1 = tl.load(w_base + 1).to(tl.float32)
    w2 = tl.load(w_base + 2).to(tl.float32)
    w3 = tl.load(w_base + 3).to(tl.float32)

    if kind == 0:
        dsrc = dq_ptr + batch * T * H * D
    elif kind == 1:
        dsrc = dk_ptr + batch * T * H * D
    else:
        dsrc = dv_ptr + batch * T * HV * D

    # Preload 3 left-context rows of `mixed`.
    r0 = t0 - 3
    x0 = tl.load(
        mixed + r0.to(tl.int64) * C + cols, mask=(r0 >= 0) & (r0 < T), other=0.0
    ).to(tl.float32)
    r1 = t0 - 2
    x1 = tl.load(
        mixed + r1.to(tl.int64) * C + cols, mask=(r1 >= 0) & (r1 < T), other=0.0
    ).to(tl.float32)
    r2 = t0 - 1
    x2 = tl.load(
        mixed + r2.to(tl.int64) * C + cols, mask=(r2 >= 0) & (r2 < T), other=0.0
    ).to(tl.float32)

    dw0 = tl.zeros([D], dtype=tl.float32)
    dw1 = tl.zeros([D], dtype=tl.float32)
    dw2 = tl.zeros([D], dtype=tl.float32)
    dw3 = tl.zeros([D], dtype=tl.float32)

    # 3-row transposed-conv accumulator shift pipeline for d_mixed[t - 3], d_mixed[t - 2], d_mixed[t - 1].
    dm0 = tl.zeros([D], dtype=tl.float32)
    dm1 = tl.zeros([D], dtype=tl.float32)
    dm2 = tl.zeros([D], dtype=tl.float32)

    for s in range(BT + 3):
        t = t0 + s
        valid_t = t < T
        x3 = tl.load(mixed + t.to(tl.int64) * C + cols, mask=valid_t, other=0.0).to(
            tl.float32
        )
        z = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        sig = tl.sigmoid(z)

        if kind == 2:
            dx = tl.load(
                dsrc + head.to(tl.int64) * T * D + t.to(tl.int64) * D + cols,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)
        else:
            dy = tl.load(
                dsrc + head.to(tl.int64) * T * D + t.to(tl.int64) * D + cols,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)
            xb = (z * sig).to(tl.bfloat16).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xb * xb, axis=0) + EPS)
            yy = (xb * rstd).to(tl.bfloat16).to(tl.float32)
            dx = dy * rstd - tl.sum(dy * yy, axis=0) * yy * rstd

        dz = tl.where(valid_t, dx * sig * (1.0 + z * (1.0 - sig)), 0.0)

        if s < BT:
            dw0 += dz * x0
            dw1 += dz * x1
            dw2 += dz * x2
            dw3 += dz * x3

        dm_emit = dm0 + dz * w0
        out_t = t - 3
        if s >= 3:
            tl.store(
                dmixed + out_t.to(tl.int64) * C + cols,
                dm_emit.to(dmixed_ptr.dtype.element_ty),
                mask=out_t < T,
            )
        dm0 = dm1 + dz * w1
        dm1 = dm2 + dz * w2
        dm2 = dz * w3

        x0 = x1
        x1 = x2
        x2 = x3

    block = pid_t + batch.to(tl.int32) * NT
    obase = block.to(tl.int64) * C * K + (channel + cols) * K
    tl.store(dw_partial_ptr + obase + 0, dw0)
    tl.store(dw_partial_ptr + obase + 1, dw1)
    tl.store(dw_partial_ptr + obase + 2, dw2)
    tl.store(dw_partial_ptr + obase + 3, dw3)


@triton.jit
def _prep_gate_bwd_kernel(
    a_ptr,
    dtb_ptr,
    alog_ptr,
    beta_ptr,
    dg_ptr,
    dbeta_ptr,
    da_ptr,
    db_ptr,
    dalog_partial_ptr,
    ddtb_partial_ptr,
    T,
    HV: tl.constexpr,
    HVP: tl.constexpr,
    CHUNK: tl.constexpr,
    MASK_T: tl.constexpr,
):
    """Coalesced gate and beta backward, recomputing `g` in registers and reversing the log2 cumsum."""
    pid_c = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)

    heads = tl.arange(0, HVP)
    mask_h = heads < HV
    t0 = pid_c * CHUNK
    base = batch * T * HV

    neg_exp_alog = -tl.exp(
        tl.load(alog_ptr + heads, mask=mask_h, other=0.0).to(tl.float32)
    )
    dtb = tl.load(dtb_ptr + heads, mask=mask_h, other=0.0).to(tl.float32)

    # The gradients arrive in the head-major layout `g` and `beta` were written in, and the forward's
    # cumsum is reversed in the same 2D tile.
    o_s = tl.arange(0, CHUNK)
    t = t0 + o_s
    mask_t = (t < T) if MASK_T else tl.full([CHUNK], True, dtype=tl.int1)
    mask_tm = mask_t[:, None] & mask_h[None, :]
    mask_hm = mask_h[:, None] & mask_t[None, :]
    tm_off = base + t[:, None].to(tl.int64) * HV + heads[None, :]
    hm_off = base + heads[:, None].to(tl.int64) * T + t[None, :]

    av = tl.load(a_ptr + tm_off, mask=mask_tm, other=0.0).to(tl.float32)
    bv = tl.trans(tl.load(beta_ptr + hm_off, mask=mask_hm, other=0.0)).to(tl.float32)
    dgv = (
        tl.cumsum(
            tl.trans(tl.load(dg_ptr + hm_off, mask=mask_hm, other=0.0)).to(tl.float32),
            axis=0,
            reverse=True,
        )
        * _RCP_LN2_CONST
    )
    dbv = tl.trans(tl.load(dbeta_ptr + hm_off, mask=mask_hm, other=0.0)).to(tl.float32)

    pre = av + dtb[None, :]
    gv = neg_exp_alog[None, :] * _softplus(pre)
    da = dgv * neg_exp_alog[None, :] * tl.sigmoid(pre)

    tl.store(da_ptr + tm_off, da.to(da_ptr.dtype.element_ty), mask=mask_tm)
    tl.store(
        db_ptr + tm_off,
        (dbv * bv * (1.0 - bv)).to(db_ptr.dtype.element_ty),
        mask=mask_tm,
    )

    dalog_acc = tl.sum(tl.where(mask_tm, dgv * gv, 0.0), axis=0)
    ddtb_acc = tl.sum(tl.where(mask_tm, da, 0.0), axis=0)

    slot = batch.to(tl.int32) * tl.num_programs(0) + pid_c
    tl.store(dalog_partial_ptr + slot * HV + heads, dalog_acc, mask=mask_h)
    tl.store(ddtb_partial_ptr + slot * HV + heads, ddtb_acc, mask=mask_h)


@triton.jit
def _prep_reduce_kernel(
    dw_partial_ptr,
    dalog_partial_ptr,
    ddtb_partial_ptr,
    dw_ptr,
    dalog_ptr,
    ddtb_ptr,
    num_conv_blocks,
    num_gate_blocks,
    C,
    HV,
    K: tl.constexpr,
    BC: tl.constexpr,
    NB_CONV: tl.constexpr,
    NB_GATE: tl.constexpr,
    HVP: tl.constexpr,
):
    """Sum per-block partials of conv weights and gate parameters deterministically."""
    pid = tl.program_id(0)
    if pid == 0:
        g_blocks = tl.arange(0, NB_GATE)
        mask_gb = g_blocks < num_gate_blocks
        heads = tl.arange(0, HVP)
        mask_head = heads < HV
        dalog = tl.sum(
            tl.load(
                dalog_partial_ptr + g_blocks[:, None] * HV + heads[None, :],
                mask=mask_gb[:, None] & mask_head[None, :],
                other=0.0,
            ),
            axis=0,
        )
        tl.store(dalog_ptr + heads, dalog, mask=mask_head)
        ddtb = tl.sum(
            tl.load(
                ddtb_partial_ptr + g_blocks[:, None] * HV + heads[None, :],
                mask=mask_gb[:, None] & mask_head[None, :],
                other=0.0,
            ),
            axis=0,
        )
        tl.store(ddtb_ptr + heads, ddtb, mask=mask_head)
        return

    c_blocks = tl.arange(0, NB_CONV)
    mask_cb = c_blocks < num_conv_blocks
    cols = (pid - 1) * BC + tl.arange(0, BC)
    mask_col = cols < C
    for j in tl.static_range(K):
        partial = tl.load(
            dw_partial_ptr
            + c_blocks[:, None].to(tl.int64) * C * K
            + (cols * K + j)[None, :],
            mask=mask_cb[:, None] & mask_col[None, :],
            other=0.0,
        )
        tl.store(dw_ptr + cols * K + j, tl.sum(partial, axis=0), mask=mask_col)


def _power_of_two(value: int) -> int:
    return max(1, 1 << (value - 1).bit_length()) if value > 0 else 1


def fused_prep(
    mixed: torch.Tensor,
    conv_weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    key_heads: int,
    value_heads: int,
    head_dim: int,
    eps: float = L2_EPS,
    block_t: int = BLOCK_T,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused preparation. Returns `(q, k, v, g, beta)` in the head-major layout.

    `q, k` are `[B, H, S, D]`, `v` is `[B, HV, S, D]`, and `g, beta` are `[B, HV, S]`, which is
    exactly what `gdn_core_head_major` reads. `g` comes out already chunk-local cumsummed and scaled
    by `1 / ln(2)` over 64-token chunks, which is the convention the core's backward inverts.
    """
    return _GdnPrepFunction.apply(
        mixed,
        conv_weight,
        a,
        b,
        a_log,
        dt_bias,
        key_heads,
        value_heads,
        head_dim,
        float(eps),
        int(block_t),
    )


class _GdnPrepFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mixed: torch.Tensor,
        conv_weight: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        key_heads: int,
        value_heads: int,
        head_dim: int,
        eps: float,
        block_t: int,
    ):
        batch, sequence, channels = mixed.shape
        expected = key_heads * 2 * head_dim + value_heads * head_dim
        if channels != expected:
            raise ValueError(f"mixed has {channels} channels, expected {expected}")
        if not mixed.is_contiguous():
            raise ValueError("mixed must be contiguous")
        if conv_weight.shape != (channels, TAPS):
            raise ValueError(
                f"conv_weight must be [{channels}, {TAPS}], got {tuple(conv_weight.shape)}"
            )
        for name, tensor, size in (
            ("a", a, value_heads),
            ("b", b, value_heads),
            ("A_log", a_log, value_heads),
            ("dt_bias", dt_bias, value_heads),
        ):
            if tensor.numel() != batch * sequence * size and tensor.numel() != size:
                raise ValueError(
                    f"{name} has {tensor.numel()} entries, expected {size} or {batch * sequence * size}"
                )
        if value_heads % key_heads:
            raise ValueError(
                f"value heads ({value_heads}) must be a multiple of key heads ({key_heads})"
            )
        if block_t <= 0 or (block_t & (block_t - 1)):
            raise ValueError(f"token block {block_t} must be a positive power of two")

        device = mixed.device
        conv_weight = conv_weight.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        q = torch.empty(
            (batch, key_heads, sequence, head_dim), dtype=mixed.dtype, device=device
        )
        k = torch.empty(
            (batch, key_heads, sequence, head_dim), dtype=mixed.dtype, device=device
        )
        v = torch.empty(
            (batch, value_heads, sequence, head_dim),
            dtype=mixed.dtype,
            device=device,
        )
        g = torch.empty(
            (batch, value_heads, sequence), dtype=torch.float32, device=device
        )
        beta = torch.empty(
            (batch, value_heads, sequence), dtype=mixed.dtype, device=device
        )

        groups = 2 * key_heads + value_heads
        num_blocks = triton.cdiv(sequence, block_t)
        _prep_conv_fwd_kernel[(groups, num_blocks, batch)](
            mixed,
            conv_weight,
            q,
            k,
            v,
            sequence,
            channels,
            D=head_dim,
            H=key_heads,
            HV=value_heads,
            K=TAPS,
            BT=block_t,
            EPS=eps,
            MASK_T=bool(sequence % block_t),
            num_warps=1,
            num_stages=1,
        )

        num_chunks = triton.cdiv(sequence, GATE_CHUNK)
        hvp = _power_of_two(value_heads)
        _prep_gate_fwd_kernel[(num_chunks, batch)](
            a_c,
            b_c,
            a_log,
            dt_bias,
            g,
            beta,
            sequence,
            HV=value_heads,
            HVP=hvp,
            CHUNK=GATE_CHUNK,
            MASK_T=bool(sequence % GATE_CHUNK),
            num_warps=4,
            num_stages=1,
        )

        # Save only inputs and `beta` (never stash output tensors as plain `ctx` attributes,
        # which would create a `ctx -> output -> grad_fn(ctx)` reference cycle leaking VRAM).
        ctx.save_for_backward(mixed, conv_weight, a_c, a_log, dt_bias, beta)
        ctx.dims = (key_heads, value_heads, head_dim, eps, block_t)
        ctx.b_dtype = b.dtype
        return q, k, v, g, beta

    @staticmethod
    def backward(  # ty: ignore[incompatible-method-override]
        ctx,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        dg: torch.Tensor,
        dbeta: torch.Tensor,
    ):
        mixed, conv_weight, a, a_log, dt_bias, beta = ctx.saved_tensors
        key_heads, value_heads, head_dim, eps, block_t = ctx.dims
        batch, sequence, channels = mixed.shape

        dq, dk, dv, dg, dbeta = (
            tensor if tensor.is_contiguous() else tensor.contiguous()
            for tensor in (dq, dk, dv, dg, dbeta)
        )
        device = mixed.device
        groups = 2 * key_heads + value_heads
        num_conv_blocks = triton.cdiv(sequence, block_t)
        num_gate_chunks = triton.cdiv(sequence, GATE_CHUNK)

        d_mixed = torch.empty(mixed.shape, dtype=mixed.dtype, device=device)
        d_conv_weight = torch.empty_like(conv_weight)
        total_conv_blocks = num_conv_blocks * batch
        dw_partial = torch.empty(
            (total_conv_blocks, channels, TAPS), dtype=torch.float32, device=device
        )

        da = torch.empty_like(a)
        db = torch.empty(
            (batch, sequence, value_heads), dtype=ctx.b_dtype, device=device
        )
        d_a_log = torch.empty(value_heads, dtype=torch.float32, device=device)
        d_dt_bias = torch.empty(value_heads, dtype=torch.float32, device=device)
        total_gate_blocks = num_gate_chunks * batch
        dalog_partial = torch.empty(
            (total_gate_blocks, value_heads), dtype=torch.float32, device=device
        )
        ddtb_partial = torch.empty(
            (total_gate_blocks, value_heads), dtype=torch.float32, device=device
        )

        _prep_conv_bwd_kernel[(groups, num_conv_blocks, batch)](
            mixed,
            conv_weight,
            dq,
            dk,
            dv,
            d_mixed,
            dw_partial,
            sequence,
            channels,
            num_conv_blocks,
            D=head_dim,
            H=key_heads,
            HV=value_heads,
            K=TAPS,
            BT=block_t,
            EPS=eps,
            num_warps=1,
            num_stages=1,
        )

        hvp = _power_of_two(value_heads)
        _prep_gate_bwd_kernel[(num_gate_chunks, batch)](
            a,
            dt_bias,
            a_log,
            beta,
            dg,
            dbeta,
            da,
            db,
            dalog_partial,
            ddtb_partial,
            sequence,
            HV=value_heads,
            HVP=hvp,
            CHUNK=GATE_CHUNK,
            MASK_T=bool(sequence % GATE_CHUNK),
            num_warps=4,
            num_stages=1,
        )

        _prep_reduce_kernel[(1 + triton.cdiv(channels, BLOCK_REDUCE),)](
            dw_partial,
            dalog_partial,
            ddtb_partial,
            d_conv_weight,
            d_a_log,
            d_dt_bias,
            total_conv_blocks,
            total_gate_blocks,
            channels,
            value_heads,
            K=TAPS,
            BC=BLOCK_REDUCE,
            NB_CONV=_power_of_two(total_conv_blocks),
            NB_GATE=_power_of_two(total_gate_blocks),
            HVP=hvp,
            num_warps=4,
            num_stages=1,
        )

        return (
            d_mixed,
            d_conv_weight.to(conv_weight.dtype),
            da,
            db,
            d_a_log.to(a_log.dtype),
            d_dt_bias.to(dt_bias.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def report() -> dict[str, Any]:
    """Sizes the kernels are compiled for, for a gate or a log line to record."""
    return {
        "block_t": BLOCK_T,
        "gate_chunk": GATE_CHUNK,
        "block_reduce": BLOCK_REDUCE,
        "taps": TAPS,
    }


MARKER = "_patched_fused_prep"
SUBJECT = "GatedDeltaNet fused preparation"
HANDLED_KEY = "gdn_layers"
MASK_HELPER_NAME = "apply_mask_to_padding_states"

# The value-head broadcast these kernels replace was `q.repeat(1, 1, G, 1)`, so the key head of
# value head `i_hv` is `i_hv % H` and the core indexes it directly.
_GDN_LAYER_TYPES: tuple[type[torch.nn.Module], ...] = (
    Qwen4ExpTextGatedDeltaNet,
    Qwen3_5MoeGatedDeltaNet,
)
_GatedDeltaNetLayer = Qwen4ExpTextGatedDeltaNet | Qwen3_5MoeGatedDeltaNet
# Argument keys the model uses for a packed batch. The kernels serve a dense batch only.
_VARIABLE_LENGTH_KEYS = ("cu_seqlens", "cu_seq_lens_q", "seq_idx")


def _validate_site(name: str, module: torch.nn.Module) -> None:
    """Reject a GatedDeltaNet layer the kernels do not serve, instead of patching it anyway."""
    layer = cast(_GatedDeltaNetLayer, module)
    head_dim = int(layer.head_k_dim)
    if head_dim != int(layer.head_v_dim):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has key head dim {head_dim} and value head dim "
            f"{int(layer.head_v_dim)}. The kernels need them equal"
        )
    if head_dim != KERNEL_HEAD_DIM:
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has head dim {head_dim}. The kernels serve "
            f"{KERNEL_HEAD_DIM}"
        )
    if int(layer.num_v_heads) % int(layer.num_k_heads):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has {int(layer.num_v_heads)} value heads for "
            f"{int(layer.num_k_heads)} key heads. The kernels need a multiple"
        )
    if int(layer.conv_kernel_size) != TAPS:
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has conv width {int(layer.conv_kernel_size)}. The "
            f"kernels serve {TAPS}"
        )
    conv = getattr(layer, "conv1d", None)
    if conv is None or conv.bias is not None:
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has no bias-free conv1d for the kernels to fold in"
        )
    if str(getattr(layer, "activation", "")) not in ("silu", "swish"):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has activation {getattr(layer, 'activation', None)!r}. "
            "The fused convolution applies SiLU"
        )
    channels = 2 * int(layer.num_k_heads) * head_dim + int(layer.num_v_heads) * head_dim
    if channels != int(conv.weight.shape[0]):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has conv weight {tuple(conv.weight.shape)}, expected "
            f"[{channels}, {TAPS}]"
        )
    norm = getattr(layer, "norm", None)
    if norm is None or not hasattr(norm, "weight"):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has no gated norm weight for the fused norm to use"
        )
    if str(getattr(norm, "activation", "")).lower() not in ("silu", "swish", "sigmoid"):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has gated norm activation "
            f"{getattr(norm, 'activation', None)!r}. The fused norm serves silu, swish and sigmoid"
        )
    if not hasattr(norm, "variance_epsilon"):
        raise RuntimeError(
            f"GatedDeltaNet layer {name!r} has no gated norm epsilon for the fused norm to use"
        )


def fused_preparation_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    cache: Cache | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """The GatedDeltaNet layer: fused preparation, head-major core, fused gated norm."""
    layer = cast(_GatedDeltaNetLayer, self)

    if cache is not None:
        raise RuntimeError(
            "the fused GatedDeltaNet layer serves training only. A decode cache needs the "
            "recurrent path"
        )
    for key in _VARIABLE_LENGTH_KEYS:
        if kwargs.get(key) is not None:
            raise RuntimeError(
                f"the fused GatedDeltaNet layer serves a dense batch. {key} was passed"
            )

    batch_size, seq_len, _ = hidden_states.shape
    head_dim = int(layer.head_v_dim)
    if attention_mask is not None:
        mask_helper = getattr(sys.modules[type(self).__module__], MASK_HELPER_NAME)
        hidden_states = mask_helper(hidden_states, attention_mask)

    mixed = layer.in_proj_qkv(hidden_states)
    z = layer.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, head_dim)
    b = layer.in_proj_b(hidden_states)
    a = layer.in_proj_a(hidden_states)

    query, key, value, g, beta = fused_prep(
        mixed,
        layer.conv1d.weight.squeeze(1),
        a,
        b,
        layer.A_log,
        layer.dt_bias,
        key_heads=int(layer.num_k_heads),
        value_heads=int(layer.num_v_heads),
        head_dim=head_dim,
    )
    # No `q`/`k` tensor is broadcast: the core indexes key head `i_hv % H`, which is the arithmetic
    # the tiled broadcast performed. The record states that this layer serves the file's tiled
    # value-head order, which is what the `out_proj` weights are stored in.
    record_tiled_broadcast(self)
    core_attn_out = gdn_core_head_major(query, key, value, g, beta)
    core_attn_out = rms_norm_gated_head_major(
        core_attn_out,
        z,
        layer.norm.weight,
        eps=float(layer.norm.variance_epsilon),
        activation=str(layer.norm.activation),
    )
    return layer.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


def _spec(layer_type: type[torch.nn.Module]) -> ModulePatchSpec[Any]:
    return ModulePatchSpec(
        module_type=layer_type,
        forward=fused_preparation_forward,
        handled_key=HANDLED_KEY,
        validate=_validate_site,
        marker=MARKER,
        freeze_weight=False,
    )


def count_gdn_layers(model: torch.nn.Module) -> int:
    """How many GatedDeltaNet layers the model holds, which is the inventory the gate expects."""
    return sum(1 for module in model.modules() if isinstance(module, _GDN_LAYER_TYPES))


def configure_fused_preparation(model: torch.nn.Module) -> dict[str, Any]:
    """Install the head-major GatedDeltaNet layer on every GatedDeltaNet layer of the model.

    A layer whose geometry the kernels do not serve raises here rather than keeping the model's own
    forward, so there is exactly one implementation in the run.
    """
    specs = tuple(_spec(layer_type) for layer_type in _GDN_LAYER_TYPES)
    report = patch_module_forwards(model, specs)
    # The core's own sizes, so a trainer or an audit records what the layer compiled for without
    # reaching into the module.
    report["core"] = gdn_core_report()
    return report


def require_fused_preparation(
    report: Mapping[str, Any],
    *,
    expected_gdn_layers: int,
) -> None:
    require_complete_inventory(
        report,
        {HANDLED_KEY: expected_gdn_layers},
        subject=SUBJECT,
    )
