"""Fused forward and backward kernels for the Qwen4-Exp hyper-connection.

The module's reference forward is a chain of small eager ops around the two frozen packed
projections (`input_mix_weight_down`, `input_mix_weight_up`): grouped RMSNorm, activation
quantize, SiLU/scale, sigmoid, stream multiply, mean over the four streams, and the 4-row
`block_inject_weight` projection. At Qwen4-35B-A3B shapes (`rows=2048`, four streams of 2048) every
intermediate stream tensor is 33.5 MB and the elementwise chain runs at ~200-240 GB/s, so the cost
is the number of times the stream is read and written. The eager autograd graph also materializes
two full-size copy/add kernels per gradient accumulation.

This module replaces the whole `GatedResidual` computation with one custom autograd Function and a
fixed schedule of Triton kernels around the existing dense MMQ projections:
- forward: `hc_prepare` (grouped RMSNorm + block_inject dot, with the small `2*sigmoid(b/hc)`
  reduce), down MMQ, `silu(out / hc)`, up MMQ, `hc_post_up` (sigmoid * n -> mean over streams,
  storing the sigmoid output `p` only when a backward needs it).
- backward: `hc_mix_bwd` (mean/sigmoid/mul gradients from `d_mixed`, `n`, `p` producing `d_u` and
  `d_n_mix`), up MMQ input gradient, SiLU/div backward, down MMQ input gradient,
  `hc_norm_bwd_accum` (grouped RMSNorm backward with the `d_n` accumulation, the rank-4
  block_inject backward and the residual-stream gradient fused into one kernel).

Arithmetic order differs from the eager chain only in rounding points (the fused kernels keep the
same BF16 rounding boundaries where a tensor was materialized in the reference). The audit's
equivalence gate compares both forward and gradients against the module's kept reference forward.

The predicate `hc_fused_serves` requires the Qwen4-Exp geometry this kernel family was written for
(four streams, packed frozen GgufLinear projections, BF16 contiguous stream). Every other
hyper-connection architecture or weight layout falls back to the module's own forward.
"""

from typing import Any

import torch
import triton
import triton.language as tl
from torch_ggml_ops.ops import _mmq_forward, mmq_grad_input_inplace
from transformers.integrations.gguf.gguf_quantized_parameter import (
    GgufQuantizedParameter,
)
from transformers.integrations.gguf.modules import GgufLinear

from gdn_core import _SAVES_ENABLED
from qwen4_exp_fused_norms import grouped_rms_norm_serves

_SUPPORTED_HIDDEN = frozenset({2048, 2560})
_SUPPORTED_ROWS = frozenset({2048, 8192, 32768})
_HC_COUNT = 4
_HC_STREAMS = 4
_INJECT_CACHE_ATTRIBUTE = "_qwen4_hc_inject_dense_cache"


@triton.jit
def _hc_prepare_forward_kernel(
    x_ptr,
    weight_ptr,
    n_ptr,
    invr_ptr,
    partial_ptr,
    w_inject_ptr,
    eps,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_INJECT: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    column = group * HIDDEN + offs
    offset = row * (HC * HIDDEN) + column
    if MASKED:
        x = tl.load(x_ptr + offset, mask=mask, other=0.0, cache_modifier=".cs").to(
            tl.float32
        )
        w = tl.load(weight_ptr + column, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(x_ptr + offset, cache_modifier=".cs").to(tl.float32)
        w = tl.load(weight_ptr + column).to(tl.float32)
    invr = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
    tl.store(invr_ptr + row * HC + group, invr)
    n = x * invr * (1.0 + w)
    n_bf = n.to(n_ptr.dtype.element_ty)
    if MASKED:
        tl.store(n_ptr + offset, n_bf, mask=mask)
    else:
        tl.store(n_ptr + offset, n_bf)
    if HAS_INJECT:
        n_f = n_bf.to(tl.float32)
        for r in tl.static_range(HC):
            if MASKED:
                wj = tl.load(
                    w_inject_ptr + r * (HC * HIDDEN) + column,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                wj = tl.load(w_inject_ptr + r * (HC * HIDDEN) + column).to(tl.float32)
            s = tl.sum(n_f * wj, axis=0)
            tl.store(partial_ptr + (row * HC + group) * HC + r, s)


@triton.jit
def _hc_inject_reduce_kernel(
    partial_ptr,
    iw_ptr,
    HC: tl.constexpr,
):
    row = tl.program_id(0)
    for r in tl.static_range(HC):
        acc = tl.load(partial_ptr + (row * HC + 0) * HC + r)
        for g in tl.static_range(1, HC):
            acc += tl.load(partial_ptr + (row * HC + g) * HC + r)
        # The reference stores each step as BF16: GEMM output, / hc, sigmoid, * 2.
        b = acc.to(tl.bfloat16).to(tl.float32)
        d = (b / HC).to(tl.bfloat16).to(tl.float32)
        s = (1.0 / (1.0 + tl.exp(-d))).to(tl.bfloat16).to(tl.float32)
        iw = (2.0 * s).to(tl.bfloat16)
        tl.store(iw_ptr + row * HC + r, iw)


@triton.jit
def _hc_post_up_forward_kernel(
    u_ptr,
    n_ptr,
    mixed_ptr,
    p_ptr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    STORE_P: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in tl.static_range(HC):
        idx = row * (HC * HIDDEN) + c * HIDDEN + offs
        if MASKED:
            u = tl.load(u_ptr + idx, mask=mask, other=0.0, cache_modifier=".cs").to(
                tl.float32
            )
            n = tl.load(n_ptr + idx, mask=mask, other=0.0, cache_modifier=".cs").to(
                tl.float32
            )
        else:
            u = tl.load(u_ptr + idx, cache_modifier=".cs").to(tl.float32)
            n = tl.load(n_ptr + idx, cache_modifier=".cs").to(tl.float32)
        p = 1.0 / (1.0 + tl.exp(-u))
        p_bf = p.to(tl.bfloat16)
        if STORE_P:
            if MASKED:
                tl.store(p_ptr + idx, p_bf, mask=mask, cache_modifier=".cs")
            else:
                tl.store(p_ptr + idx, p_bf, cache_modifier=".cs")
        p_f = p_bf.to(tl.float32)
        prod = (p_f * n).to(tl.bfloat16).to(tl.float32)
        if MASKED:
            acc += tl.where(mask, prod, 0.0)
        else:
            acc += prod
    mixed = (acc / HC).to(mixed_ptr.dtype.element_ty)
    if MASKED:
        tl.store(mixed_ptr + row * HIDDEN + offs, mixed, mask=mask)
    else:
        tl.store(mixed_ptr + row * HIDDEN + offs, mixed)


@triton.jit
def _hc_mix_backward_kernel(
    d_mixed_ptr,
    n_ptr,
    p_ptr,
    du_ptr,
    dn_ptr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    if MASKED:
        d = tl.load(d_mixed_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        d = tl.load(d_mixed_ptr + row * HIDDEN + offs).to(tl.float32)
    # Mean backward materializes the broadcast gradient in BF16.
    g = (d / HC).to(tl.bfloat16).to(tl.float32)
    for c in tl.static_range(HC):
        idx = row * (HC * HIDDEN) + c * HIDDEN + offs
        if MASKED:
            n = tl.load(n_ptr + idx, mask=mask, other=0.0, cache_modifier=".cs").to(
                tl.float32
            )
            p = tl.load(p_ptr + idx, mask=mask, other=0.0, cache_modifier=".cs").to(
                tl.float32
            )
            # dn is not read again until after the up/down MMQ backwards, and n/p are dead
            # after this kernel: stream them past L2 so the freshly written du stays hot for
            # the up projection's input-gradient kernel.
            tl.store(
                dn_ptr + idx,
                (g * p).to(tl.bfloat16),
                mask=mask,
                cache_modifier=".cs",
            )
            dp = (g * n).to(tl.bfloat16).to(tl.float32)
            tl.store(
                du_ptr + idx,
                (dp * p * (1.0 - p)).to(tl.bfloat16),
                mask=mask,
            )
        else:
            n = tl.load(n_ptr + idx, cache_modifier=".cs").to(tl.float32)
            p = tl.load(p_ptr + idx, cache_modifier=".cs").to(tl.float32)
            tl.store(dn_ptr + idx, (g * p).to(tl.bfloat16), cache_modifier=".cs")
            dp = (g * n).to(tl.bfloat16).to(tl.float32)
            tl.store(du_ptr + idx, (dp * p * (1.0 - p)).to(tl.bfloat16))


@triton.jit
def _hc_norm_backward_accum_kernel(
    dn_mix_ptr,
    dn_down_ptr,
    x_ptr,
    weight_ptr,
    invr_ptr,
    iw_ptr,
    grad_iw_ptr,
    w_inject_ptr,
    d_res_ptr,
    dx_ptr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    column = group * HIDDEN + offs
    offset = row * (HC * HIDDEN) + column
    invr = tl.load(invr_ptr + row * HC + group)
    if MASKED:
        x = tl.load(x_ptr + offset, mask=mask, other=0.0, cache_modifier=".cs").to(
            tl.float32
        )
        dn = tl.load(
            dn_mix_ptr + offset, mask=mask, other=0.0, cache_modifier=".cs"
        ).to(tl.float32)
        dn += tl.load(
            dn_down_ptr + offset, mask=mask, other=0.0, cache_modifier=".cs"
        ).to(tl.float32)
        w = tl.load(weight_ptr + column, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(x_ptr + offset, cache_modifier=".cs").to(tl.float32)
        dn = tl.load(dn_mix_ptr + offset, cache_modifier=".cs").to(tl.float32)
        dn += tl.load(dn_down_ptr + offset, cache_modifier=".cs").to(tl.float32)
        w = tl.load(weight_ptr + column).to(tl.float32)
    if HAS_COMBINE:
        for r in tl.static_range(HC):
            iw = tl.load(iw_ptr + row * HC + r).to(tl.float32)
            giw = tl.load(grad_iw_ptr + row * HC + r).to(tl.float32)
            # iw = 2 * sigmoid(b / hc): BF16 rounding at each eager op boundary.
            grad_s = (2.0 * giw).to(tl.bfloat16).to(tl.float32)
            s = iw * 0.5
            grad_d1 = (grad_s * s * (1.0 - s)).to(tl.bfloat16).to(tl.float32)
            d_b = grad_d1 / HC
            if MASKED:
                wj = tl.load(
                    w_inject_ptr + r * (HC * HIDDEN) + column,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                wj = tl.load(w_inject_ptr + r * (HC * HIDDEN) + column).to(tl.float32)
            dn += d_b * wj
    x_norm = x * invr
    scaled = (1.0 + w) * dn
    coefficient = tl.sum(scaled * x_norm, axis=0) / HIDDEN
    dx = invr * (scaled - x_norm * coefficient)
    if HAS_RESIDUAL:
        if MASKED:
            dx += tl.load(
                d_res_ptr + offset, mask=mask, other=0.0, cache_modifier=".cs"
            ).to(tl.float32)
        else:
            dx += tl.load(d_res_ptr + offset, cache_modifier=".cs").to(tl.float32)
    if MASKED:
        tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty))


@triton.jit
def _hc_inject_forward_kernel(
    hidden_ptr,
    iw_ptr,
    hyper_ptr,
    out_ptr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    if MASKED:
        hidden = tl.load(
            hidden_ptr + row * HIDDEN + offs,
            mask=mask,
            other=0.0,
            cache_modifier=".cs",
        ).to(tl.float32)
    else:
        hidden = tl.load(hidden_ptr + row * HIDDEN + offs, cache_modifier=".cs").to(
            tl.float32
        )
    for c in tl.static_range(HC):
        iw = tl.load(iw_ptr + row * HC + c).to(tl.float32)
        idx = row * (HC * HIDDEN) + c * HIDDEN + offs
        if MASKED:
            hyper = tl.load(
                hyper_ptr + idx, mask=mask, other=0.0, cache_modifier=".cs"
            ).to(tl.float32)
            prod = (hidden * iw).to(tl.bfloat16).to(tl.float32)
            tl.store(
                out_ptr + idx,
                (hyper + prod).to(out_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            hyper = tl.load(hyper_ptr + idx, cache_modifier=".cs").to(tl.float32)
            prod = (hidden * iw).to(tl.bfloat16).to(tl.float32)
            tl.store(out_ptr + idx, (hyper + prod).to(out_ptr.dtype.element_ty))


@triton.jit
def _hc_inject_backward_kernel(
    grad_out_ptr,
    hidden_ptr,
    iw_ptr,
    grad_hidden_ptr,
    grad_iw_ptr,
    HIDDEN: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    iw0 = tl.load(iw_ptr + row * HC + 0).to(tl.float32)
    iw1 = tl.load(iw_ptr + row * HC + 1).to(tl.float32)
    iw2 = tl.load(iw_ptr + row * HC + 2).to(tl.float32)
    iw3 = tl.load(iw_ptr + row * HC + 3).to(tl.float32)
    a0 = iw0 * 0.0
    a1 = iw1 * 0.0
    a2 = iw2 * 0.0
    a3 = iw3 * 0.0
    for block in tl.static_range(HIDDEN // BLOCK_H):
        offs = block * BLOCK_H + tl.arange(0, BLOCK_H)
        h = tl.load(hidden_ptr + row * HIDDEN + offs, cache_modifier=".cs").to(
            tl.float32
        )
        i0 = row * (HC * HIDDEN) + 0 * HIDDEN + offs
        i1 = row * (HC * HIDDEN) + 1 * HIDDEN + offs
        i2 = row * (HC * HIDDEN) + 2 * HIDDEN + offs
        i3 = row * (HC * HIDDEN) + 3 * HIDDEN + offs
        g0 = tl.load(grad_out_ptr + i0, cache_modifier=".cs").to(tl.float32)
        g1 = tl.load(grad_out_ptr + i1, cache_modifier=".cs").to(tl.float32)
        g2 = tl.load(grad_out_ptr + i2, cache_modifier=".cs").to(tl.float32)
        g3 = tl.load(grad_out_ptr + i3, cache_modifier=".cs").to(tl.float32)
        acc = (
            (g0 * iw0).to(tl.bfloat16).to(tl.float32)
            + (g1 * iw1).to(tl.bfloat16).to(tl.float32)
            + (g2 * iw2).to(tl.bfloat16).to(tl.float32)
            + (g3 * iw3).to(tl.bfloat16).to(tl.float32)
        )
        tl.store(
            grad_hidden_ptr + row * HIDDEN + offs,
            acc.to(grad_hidden_ptr.dtype.element_ty),
        )
        a0 += tl.sum((g0 * h).to(tl.bfloat16).to(tl.float32), axis=0)
        a1 += tl.sum((g1 * h).to(tl.bfloat16).to(tl.float32), axis=0)
        a2 += tl.sum((g2 * h).to(tl.bfloat16).to(tl.float32), axis=0)
        a3 += tl.sum((g3 * h).to(tl.bfloat16).to(tl.float32), axis=0)
    tl.store(grad_iw_ptr + row * HC + 0, a0.to(tl.bfloat16))
    tl.store(grad_iw_ptr + row * HC + 1, a1.to(tl.bfloat16))
    tl.store(grad_iw_ptr + row * HC + 2, a2.to(tl.bfloat16))
    tl.store(grad_iw_ptr + row * HC + 3, a3.to(tl.bfloat16))


@triton.jit
def _hc_silu_div_forward_kernel(
    x_ptr,
    out_ptr,
    numel,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = (x / HC).to(tl.bfloat16).to(tl.float32)
    out = (t / (1.0 + tl.exp(-t))).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _hc_silu_div_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    numel,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = (x / HC).to(tl.bfloat16).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-t))
    d_t = (g * s * (1.0 + t * (1.0 - s))).to(tl.bfloat16).to(tl.float32)
    out = (d_t / HC).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=mask)


def _prepare_forward(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    inject_dense: torch.Tensor | None,
    eps: float,
    hc: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    flat = hc * hidden
    x2 = x.reshape(-1, flat)
    rows = x2.shape[0]
    n = torch.empty_like(x2)
    invr = torch.empty((rows, hc), dtype=torch.float32, device=x2.device)
    block = triton.next_power_of_2(hidden)
    has_inject = inject_dense is not None
    partial = (
        torch.empty((rows, hc, hc), dtype=torch.float32, device=x2.device)
        if has_inject
        else n
    )
    _hc_prepare_forward_kernel[(rows, hc)](
        x2,
        norm_weight,
        n,
        invr,
        partial,
        inject_dense if has_inject else x2,
        float(eps),
        HIDDEN=hidden,
        HC=hc,
        BLOCK=block,
        MASKED=block != hidden,
        HAS_INJECT=has_inject,
        num_warps=2,
        num_stages=1,
    )
    if not has_inject:
        return n, invr, None
    iw = torch.empty((rows, hc), dtype=torch.bfloat16, device=x2.device)
    _hc_inject_reduce_kernel[(rows,)](partial, iw, HC=hc, num_warps=1)
    return n, invr, iw


def _post_up_forward(
    u: torch.Tensor,
    n: torch.Tensor,
    hc: int,
    hidden: int,
    *,
    store_p: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    flat = hc * hidden
    u2 = u.reshape(-1, flat)
    n2 = n.reshape(-1, flat)
    rows = u2.shape[0]
    mixed = torch.empty((rows, hidden), dtype=u2.dtype, device=u2.device)
    p = torch.empty_like(u2) if store_p else u2
    block = triton.next_power_of_2(hidden)
    _hc_post_up_forward_kernel[(rows,)](
        u2,
        n2,
        mixed,
        p,
        HIDDEN=hidden,
        HC=hc,
        BLOCK=block,
        MASKED=block != hidden,
        STORE_P=store_p,
        num_warps=8,
    )
    return mixed, (p if store_p else None)


def _mix_backward(
    d_mixed: torch.Tensor,
    n: torch.Tensor,
    p: torch.Tensor,
    hc: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = hc * hidden
    rows = n.shape[0]
    d2 = d_mixed.reshape(rows, hidden)
    n2 = n.reshape(rows, flat)
    p2 = p.reshape(rows, flat)
    du = torch.empty_like(n2)
    dn = torch.empty_like(n2)
    block = triton.next_power_of_2(hidden)
    _hc_mix_backward_kernel[(rows,)](
        d2,
        n2,
        p2,
        du,
        dn,
        HIDDEN=hidden,
        HC=hc,
        BLOCK=block,
        MASKED=block != hidden,
        num_warps=8,
    )
    return du, dn


def _norm_backward_accum(
    dn_mix: torch.Tensor,
    dn_down: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    invr: torch.Tensor,
    iw: torch.Tensor | None,
    grad_iw: torch.Tensor | None,
    inject_dense: torch.Tensor | None,
    d_res: torch.Tensor | None,
    hc: int,
    hidden: int,
) -> torch.Tensor:
    rows = x.shape[0]
    block = triton.next_power_of_2(hidden)
    has_combine = inject_dense is not None and iw is not None
    has_residual = d_res is not None
    dx = torch.empty_like(x)
    _hc_norm_backward_accum_kernel[(rows, hc)](
        dn_mix,
        dn_down,
        x,
        norm_weight,
        invr,
        iw if has_combine else x,
        grad_iw if has_combine and grad_iw is not None else x,
        inject_dense if has_combine else x,
        d_res if has_residual else x,
        dx,
        HIDDEN=hidden,
        HC=hc,
        BLOCK=block,
        MASKED=block != hidden,
        HAS_COMBINE=has_combine,
        HAS_RESIDUAL=has_residual,
        num_warps=8,
        num_stages=1,
    )
    return dx


def _silu_div_forward(x: torch.Tensor, hc: int, numel: int) -> torch.Tensor:
    out = torch.empty_like(x)
    block = 1024
    grid = (triton.cdiv(numel, block),)
    _hc_silu_div_forward_kernel[grid](
        x.reshape(-1), out.reshape(-1), numel, HC=hc, BLOCK=block, num_warps=4
    )
    return out


def _silu_div_backward(
    grad: torch.Tensor, x: torch.Tensor, hc: int, numel: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    block = 1024
    grid = (triton.cdiv(numel, block),)
    _hc_silu_div_backward_kernel[grid](
        grad.reshape(-1),
        x.reshape(-1),
        out.reshape(-1),
        numel,
        HC=hc,
        BLOCK=block,
        num_warps=4,
    )
    return out


def _inject_forward(
    hidden: torch.Tensor,
    iw: torch.Tensor,
    hyper: torch.Tensor,
    hc: int,
    hidden_size: int,
) -> torch.Tensor:
    rows = hyper.shape[0]
    out = torch.empty_like(hyper)
    block = triton.next_power_of_2(hidden_size)
    _hc_inject_forward_kernel[(rows,)](
        hidden,
        iw,
        hyper,
        out,
        HIDDEN=hidden_size,
        HC=hc,
        BLOCK=block,
        MASKED=block != hidden_size,
        num_warps=8,
    )
    return out


def _inject_backward(
    grad_out: torch.Tensor,
    hidden: torch.Tensor,
    iw: torch.Tensor,
    hc: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = grad_out.shape[0]
    grad_hidden = torch.empty_like(hidden)
    grad_iw = torch.empty_like(iw)
    block_h = 256 if hidden_size % 256 == 0 else 128
    _hc_inject_backward_kernel[(rows,)](
        grad_out,
        hidden,
        iw,
        grad_hidden,
        grad_iw,
        HIDDEN=hidden_size,
        HC=hc,
        BLOCK_H=block_h,
        num_warps=8,
    )
    return grad_hidden, grad_iw


def _projection_serves(
    projection: Any,
    out_features: int,
    in_features: int,
    device: torch.device,
) -> bool:
    if not isinstance(projection, GgufLinear):
        return False
    if projection.bias is not None:
        return False
    if projection.input_permutation is not None:
        return False
    if getattr(projection, "output_permutation", None) is not None:
        return False
    if projection.compute_dtype != torch.bfloat16:
        return False
    weight = projection.weight
    if not isinstance(weight, GgufQuantizedParameter):
        return False
    if weight.requires_grad or weight.device != device:
        return False
    if tuple(weight.logical_shape) != (out_features, in_features):
        return False
    if int(projection.out_features) != out_features:
        return False
    return int(projection.in_features) == in_features


def hc_norm_serves(module: Any, hyper_input: torch.Tensor) -> bool:
    """Whether the grouped-norm contract is satisfied for this module and input.

    Kept here so the fused hyper-connection and the norm-only fallback share one predicate.
    The audit requires it to be true on the loaded model.
    """

    norm = module.hc_norm
    if module.hc_count <= 1:
        return False
    if norm.group_size != module.hidden_size:
        return False
    if norm.weight.numel() != module.hc_count * module.hidden_size:
        return False
    return grouped_rms_norm_serves(hyper_input, norm.weight, norm.group_size)


def hc_fused_serves(module: Any, hyper_input: torch.Tensor) -> bool:
    """Whether the fused hyper-connection Function serves this module and input."""

    if not hc_norm_serves(module, hyper_input):
        return False
    if not hyper_input.is_cuda:
        return False
    norm_weight = module.hc_norm.weight
    if norm_weight.device != hyper_input.device:
        return False
    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    if hc != _HC_COUNT or hidden not in _SUPPORTED_HIDDEN:
        return False
    flat = hc * hidden
    down = getattr(module, "input_mix_weight_down", None)
    up = getattr(module, "input_mix_weight_up", None)
    if down is None or up is None:
        return False
    down_weight = getattr(down, "weight", None)
    up_weight = getattr(up, "weight", None)
    if not isinstance(down_weight, GgufQuantizedParameter):
        return False
    if not isinstance(up_weight, GgufQuantizedParameter):
        return False
    if len(down_weight.logical_shape) != 2 or len(up_weight.logical_shape) != 2:
        return False
    lowrank = int(down_weight.logical_shape[0])
    if lowrank <= 0 or lowrank % 128:
        return False
    if tuple(down_weight.logical_shape) != (lowrank, flat):
        return False
    if tuple(up_weight.logical_shape) != (flat, lowrank):
        return False
    if not _projection_serves(down, lowrank, flat, hyper_input.device):
        return False
    if not _projection_serves(up, flat, lowrank, hyper_input.device):
        return False
    inject = getattr(module, "block_inject_weight", None)
    if inject is None:
        return True
    return _projection_serves(inject, hc, flat, hyper_input.device)


def _inject_dense(module: Any) -> torch.Tensor | None:
    """Return the block_inject weight as dense BF16, cached off the state_dict."""

    inject = getattr(module, "block_inject_weight", None)
    if inject is None:
        return None
    weight = inject.weight
    cached = getattr(module, _INJECT_CACHE_ATTRIBUTE, None)
    if cached is not None:
        cached_weight, dense = cached
        if cached_weight is weight and dense.device == weight.device:
            return dense
    dense = weight.dequantize(dtype=torch.bfloat16, device=weight.device).contiguous()
    setattr(module, _INJECT_CACHE_ATTRIBUTE, (weight, dense))
    return dense


def hc_injection_serves(
    module: Any,
    hidden_states: torch.Tensor,
    injection_weights: torch.Tensor,
    hyper_input: torch.Tensor,
) -> bool:
    """Whether the fused residual injection serves this decoder layer and tensors."""

    if not isinstance(hidden_states, torch.Tensor):
        return False
    if hidden_states.ndim < 1:
        return False
    if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
        return False
    if not hidden_states.is_contiguous():
        return False
    if injection_weights.shape[:-1] != hidden_states.shape[:-1]:
        return False
    if hyper_input.shape[:-1] != hidden_states.shape[:-1]:
        return False
    hidden_size = int(hidden_states.shape[-1])
    hc = int(injection_weights.shape[-1])
    flat = int(hyper_input.shape[-1])
    if hc != _HC_STREAMS or hidden_size not in _SUPPORTED_HIDDEN:
        return False
    if flat != hc * hidden_size:
        return False
    if (
        injection_weights.dtype != torch.bfloat16
        or hyper_input.dtype != torch.bfloat16
        or not injection_weights.is_contiguous()
        or not hyper_input.is_contiguous()
        or injection_weights.device != hidden_states.device
        or hyper_input.device != hidden_states.device
    ):
        return False
    rows = hidden_states.numel() // hidden_size
    return rows in _SUPPORTED_ROWS


class _Qwen4HCFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hyper_input: torch.Tensor,
        norm_weight: torch.Tensor,
        inject_dense: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_quant_type: int,
        up_quant_type: int,
        eps: float,
        hc: int,
        hidden: int,
        lowrank: int,
        has_combine: bool,
        store_p: bool,
    ) -> Any:
        flat = hc * hidden
        ctx.input_shape = hyper_input.shape
        x2 = hyper_input.reshape(-1, flat)
        rows = x2.shape[0]
        inject = inject_dense if has_combine else None
        n, invr, iw = _prepare_forward(x2, norm_weight, inject, eps, hc, hidden)
        down_out = _mmq_forward(n, down_weight, down_quant_type, lowrank)
        z = _silu_div_forward(down_out, hc, rows * lowrank)
        up_out = _mmq_forward(z, up_weight, up_quant_type, flat)
        mixed, p = _post_up_forward(up_out, n, hc, hidden, store_p=store_p)
        ctx.hidden = hidden
        ctx.hc = hc
        ctx.lowrank = lowrank
        ctx.down_quant_type = down_quant_type
        ctx.up_quant_type = up_quant_type
        ctx.has_combine = has_combine
        ctx.store_p = store_p
        ctx.norm_weight = norm_weight
        ctx.inject_dense = inject
        ctx.down_weight = down_weight
        ctx.up_weight = up_weight
        ctx.save_for_backward(
            x2,
            n,
            p if p is not None else n,
            down_out,
            invr,
            iw if iw is not None else n,
        )
        leading = tuple(hyper_input.shape[:-1])
        mixed_out = mixed.reshape(*leading, hidden)
        if has_combine:
            assert iw is not None
            iw_out = iw.reshape(*leading, hc)
            return mixed_out, hyper_input, iw_out
        return (mixed_out,)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> tuple[Any, ...]:
        x2, n, p, down_out, invr, iw = ctx.saved_tensors
        hidden = ctx.hidden
        hc = ctx.hc
        lowrank = ctx.lowrank
        flat = hc * hidden
        rows = n.shape[0]
        has_combine = ctx.has_combine
        grad_mixed = grads[0] if len(grads) > 0 else None
        grad_hyper = grads[1] if has_combine and len(grads) > 1 else None
        grad_iw = grads[2] if has_combine and len(grads) > 2 else None

        if grad_mixed is None:
            grad_mixed = torch.zeros((rows, hidden), dtype=x2.dtype, device=x2.device)
        d_mixed = grad_mixed.reshape(rows, hidden)
        if not d_mixed.is_contiguous():
            d_mixed = d_mixed.contiguous()
        du, dn_mix = _mix_backward(d_mixed, n, p, hc, hidden)

        dz = torch.empty((rows, lowrank), dtype=x2.dtype, device=x2.device)
        with torch.no_grad():
            mmq_grad_input_inplace(du, ctx.up_weight, ctx.up_quant_type, lowrank, dz)

        with torch.no_grad():
            d_down = _silu_div_backward(dz, down_out, hc, rows * lowrank)
            dn_down = torch.empty_like(n)
            mmq_grad_input_inplace(
                d_down, ctx.down_weight, ctx.down_quant_type, flat, dn_down
            )

        inject = ctx.inject_dense if has_combine else None
        iw_tensor = iw if has_combine else None
        if has_combine and grad_iw is not None:
            giw = grad_iw.reshape(rows, hc)
            if not giw.is_contiguous():
                giw = giw.contiguous()
        elif has_combine:
            giw = torch.zeros((rows, hc), dtype=x2.dtype, device=x2.device)
        else:
            giw = None
        if grad_hyper is not None:
            d_res = grad_hyper.reshape(rows, flat)
            if not d_res.is_contiguous():
                d_res = d_res.contiguous()
        else:
            d_res = None
        dx = _norm_backward_accum(
            dn_mix,
            dn_down,
            x2,
            ctx.norm_weight,
            invr,
            iw_tensor,
            giw,
            inject,
            d_res,
            hc,
            hidden,
        )
        dx = dx.reshape(ctx.input_shape)
        return (dx,) + (None,) * 12


class _Qwen4InjectionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        injection_weights: torch.Tensor,
        hyper_input: torch.Tensor,
        hc: int,
        hidden_size: int,
    ) -> torch.Tensor:
        flat = hc * hidden_size
        rows = hidden.numel() // hidden_size
        hidden2 = hidden.reshape(rows, hidden_size)
        iw2 = injection_weights.reshape(rows, hc)
        hyper2 = hyper_input.reshape(rows, flat)
        ctx.hidden_shape = hidden.shape
        ctx.iw_shape = injection_weights.shape
        ctx.hidden_size = hidden_size
        ctx.hc = hc
        ctx.save_for_backward(hidden2, iw2)
        out = _inject_forward(hidden2, iw2, hyper2, hc, hidden_size)
        return out.reshape(hyper_input.shape)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # ty: ignore[incompatible-method-override]
        hidden2, iw2 = ctx.saved_tensors
        hidden_size = ctx.hidden_size
        hc = ctx.hc
        rows = hidden2.shape[0]
        flat = hc * hidden_size
        grad2 = grad_out.reshape(rows, flat)
        if not grad2.is_contiguous():
            grad2 = grad2.contiguous()
        grad_hidden, grad_iw = _inject_backward(grad2, hidden2, iw2, hc, hidden_size)
        return (
            grad_hidden.reshape(ctx.hidden_shape),
            grad_iw.reshape(ctx.iw_shape),
            grad_out,
            None,
            None,
        )


def fused_hyper_connection_forward(module: Any, hyper_input: torch.Tensor) -> Any:
    """Run the fused HC forward for a served module."""

    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    down = module.input_mix_weight_down
    up = module.input_mix_weight_up
    lowrank = int(down.weight.logical_shape[0])
    inject_dense = _inject_dense(module)
    has_combine = module.block_inject_weight is not None
    store_p = bool(
        torch.is_grad_enabled() and hyper_input.requires_grad and _SAVES_ENABLED.get()
    )
    dummy = module.hc_norm.weight
    result = _Qwen4HCFunction.apply(
        hyper_input,
        module.hc_norm.weight,
        inject_dense if inject_dense is not None else dummy,
        down.weight.as_subclass(torch.Tensor),
        up.weight.as_subclass(torch.Tensor),
        int(down.weight.quant_type),
        int(up.weight.quant_type),
        float(module.hc_norm.eps),
        hc,
        hidden,
        lowrank,
        has_combine,
        store_p,
    )
    if has_combine:
        return result
    return result[0] if isinstance(result, tuple) else result


def fused_injection(
    hidden_states: torch.Tensor,
    injection_weights: torch.Tensor,
    hyper_input: torch.Tensor,
) -> torch.Tensor:
    """Run the fused residual-stream injection."""

    hc = int(injection_weights.shape[-1])
    hidden_size = int(hidden_states.shape[-1])
    return _Qwen4InjectionFunction.apply(
        hidden_states, injection_weights, hyper_input, hc, hidden_size
    )
