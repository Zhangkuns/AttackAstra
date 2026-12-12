"""SM120 student projections: native MXFP8 GEMMs, E8M0 scales in cuBLASLt layout."""
import torch
import triton
import triton.language as tl

from student_sr import sr_cast


@triton.jit
def _swizzle(row, group, K: tl.constexpr):
    # Each 128x4 scale tile is stored as [32,4,4].
    return (row // 128 * (K // 128) + group // 4) * 512 + row % 32 * 16 + row // 32 % 4 * 4 + group % 4


@triton.jit
def _encode(x, offsets, Seed):
    # Smallest power of two covering the group. Clamp inverse to finite FP32.
    peak = tl.max(tl.abs(x), 1)
    bits = (peak / 448.).to(tl.int32, bitcast=True)
    exponent = tl.where(peak == 0., 127, tl.maximum(1, (bits + 0x7fffff) >> 23))
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    scaled = tl.clamp(x * inv[:, None], -448., 448.)
    if Seed is None:
        q = scaled.to(tl.float8e4nv)
    else:
        q = sr_cast(scaled, offsets, tl.load(Seed).to(tl.uint32))
    return q, exponent


@triton.jit
def _norm_pack(X, W, B, Mean, Inv, Q, S, EPS: tl.constexpr, K: tl.constexpr, D: tl.constexpr):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, D)
    idx = rows[:, None] * K + cols[None, :]
    x = tl.load(X + idx, cols[None, :] < K, 0.).to(tl.float32)
    mu = tl.sum(x, 1) / K
    z = tl.where(cols[None, :] < K, x - mu[:, None], 0.)
    inv = tl.rsqrt(tl.sum(z * z, 1) / K + EPS)
    tl.store(Mean + rows, mu)
    tl.store(Inv + rows, inv)
    y = z * inv[:, None] * tl.load(W + cols, cols < K, 0.)[None, :] + tl.load(B + cols, cols < K, 0.)[None, :]
    tile = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (4 * D // 32, 32))
    q, e = _encode(tile, None, None)
    tl.store(Q + idx, tl.reshape(q, (4, D)), cols[None, :] < K)
    groups = tl.arange(0, D // 32)
    tl.store(S + _swizzle(rows[:, None], groups[None, :], K), tl.reshape(e, (4, D // 32)), groups[None, :] < K // 32)


@triton.jit
def _pack(X, Q, S, QT, ST, Sums, Seed, TransSeed, M: tl.constexpr, K: tl.constexpr,
          GELU: tl.constexpr, TRANSPOSE_ONLY: tl.constexpr, NATIVE: tl.constexpr = False,
          DIRECT: tl.constexpr = False):
    i, j = tl.program_id(0), tl.program_id(1)
    rows, cols = i * 32 + tl.arange(0, 32), j * 32 + tl.arange(0, 32)
    idx = rows[:, None] * K + cols[None, :]
    trans = cols[:, None] * M + rows[None, :]
    scale_idx = _swizzle(rows, j, K)
    if TRANSPOSE_ONLY:
        q = tl.load(Q + idx)
        e = tl.load(S + scale_idx).to(tl.int32)
    else:
        x = tl.load(X + idx).to(tl.float32)
        if GELU:
            x = (0.5 * x * (1. + tl.erf(x * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)
        if Sums is not None:
            tl.store(Sums + i * K + cols, tl.sum(x, 0))
        q, e = _encode(x, idx, Seed)
        tl.store(Q + idx, q)
        tl.store(S + scale_idx, e)
    if QT is not None:
        # Requantize the values actually used in forward, not the original X.
        if Sums is None and not DIRECT:
            value = q.to(tl.float32) * (e << 23).to(tl.float32, bitcast=True)[:, None]
        else:
            # dY has no forward counterpart. Cast both orientations from the original.
            value = x
        qt, et = _encode(tl.trans(value), trans, TransSeed)
        if NATIVE:
            tl.store(QT + idx, tl.trans(qt))
        else:
            tl.store(QT + trans, qt)
        tl.store(ST + _swizzle(cols, i, M), et)


def _seed(x, enabled):
    # A graph-aware CUDA generator advances on replay and is checkpointed with Adam.
    return torch.randint(2**31 - 1, (), device=x.device, dtype=torch.int32) if enabled else None


def _pair(x, *, norm=None, gelu=False, gradient=False, sr=False, transpose=True, warps=4,
          native=False, direct=False):
    m, k = x.shape
    if not x.is_cuda or not x.is_contiguous() or not m or not k or m % 128 or k % 128:
        raise ValueError('MXFP8 requires nonempty contiguous CUDA matrices aligned to 128')
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    qt = q.new_empty((m, k) if native else (k, m)) if transpose else None
    s = x.new_empty(m * k // 32, dtype=torch.uint8)
    st = torch.empty_like(s) if transpose else None
    sums = x.new_empty((m // 32, k), dtype=torch.float32) if gradient else None
    stats = ()
    if norm is not None:
        w, b, eps = norm
        if k not in (512, 768, 1024, 1280) or x.dtype != torch.float32 or direct:
            raise ValueError('expected supported FP32 student residual without direct packing')
        stats = (x.new_empty(m, 1), x.new_empty(m, 1))
        _norm_pack[(m // 4,)](x, w, b, *stats, q, s, eps, k, triton.next_power_of_2(k))
    if norm is None or transpose:
        _pack[(m // 32, k // 32)](x, q, s, qt, st, sums, _seed(x, sr and gradient), _seed(x, sr),
                                   m, k, gelu, norm is not None, native, direct, num_warps=warps)
    other = (qt, st.view(torch.float8_e8m0fnu)) if transpose else None
    return (q, s.view(torch.float8_e8m0fnu)), other, stats, (
        sums.sum(0) if gradient else None)


def _mm(a, b, dtype, bias=None):
    return torch._scaled_mm(a[0], b[0].T, scale_a=a[1], scale_b=b[1], out_dtype=dtype,
                            bias=bias, use_fast_accum=False)


class _MXLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, nw, nb, eps, gelu, sr, warps, backend):
        flat = x.reshape(-1, w.size(1)).contiguous()
        norm = None if nw is None else (nw, nb, eps)
        ctx.native = backend in ('mx-lt', 'mx-lt-direct')
        ctx.mm = _mm
        if backend:
            from student_lt import mm
            ctx.mm = mm
        opts = dict(sr=sr, warps=warps, native=ctx.native, direct=backend == 'mx-lt-direct')
        a, at, stats, _ = _pair(flat, norm=norm, gelu=gelu, **opts)
        weight, wt, _, _ = _pair(w, **opts)
        ctx.warps = warps
        ctx.save_for_backward(*at, *wt, flat if gelu or norm else None, nw, nb, *stats)
        ctx.gelu, ctx.sr, ctx.dtype = gelu, sr, x.dtype
        return ctx.mm(a, weight, torch.bfloat16, b.bfloat16()).view(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, grad):
        a, sa, w, sw, x, nw, nb, *stats = ctx.saved_tensors
        g, gt, _, db = _pair(grad.reshape(-1, grad.size(-1)).contiguous(), gradient=True,
                              sr=ctx.sr, warps=ctx.warps, native=ctx.native)
        dx = ctx.mm(g, (w, sw), ctx.dtype, **({'layout': 'NN'} if ctx.native else {}))
        dw = ctx.mm(gt, (a, sa), torch.float32, **({'layout': 'NT'} if ctx.native else {}))
        dnw = dnb = None
        if nw is not None:
            dx, dnw, dnb = torch.ops.aten.native_layer_norm_backward(
                dx, x, [x.size(1)], *stats, nw, nb, [True, True, True])
        elif ctx.gelu:
            dx = torch.ops.aten.gelu_backward(dx, x)
        return dx.view(*grad.shape[:-1], dx.size(1)), dw, db, dnw, dnb, None, None, None, None, None


def mx_linear(x, linear, *, norm=None, gelu=False, sr=False, warps=4, backend=None):
    if (norm is not None and gelu) or x.size(-1) != linear.in_features:
        raise ValueError('incompatible MXFP8 projection')
    params = (None, None, None) if norm is None else (norm.weight, norm.bias, norm.eps)
    with torch.cuda.device(x.device):
        return _MXLinear.apply(x, linear.weight, linear.bias, *params, gelu, sr, warps, backend)


@triton.jit
def _row_pack(X, Q, S, Saved, K: tl.constexpr):
    # No transposed output is needed for BF16 dW. Traverse consecutive groups
    # instead of striding across 32 rows as required by the two-way pack.
    group = tl.program_id(0) * 64 + tl.arange(0, 64)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + idx).to(tl.float32)
    if Saved is not None:
        x = (0.5 * x * (1. + tl.erf(x * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)
        tl.store(Saved + idx, x)
    q, e = _encode(x, None, None)
    tl.store(Q + idx, q)
    tl.store(S + _swizzle(group // (K // 32), group % (K // 32), K), e)


def _rows(x, gelu):
    m, k = x.shape
    if not x.is_cuda or not x.is_contiguous() or not m or not k or m % 128 or k % 128:
        raise ValueError('expected aligned contiguous CUDA matrix')
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = x.new_empty(m * k // 32, dtype=torch.uint8)
    saved = torch.empty_like(x) if gelu else None
    _row_pack[(m * k // 2048,)](x, q, s, saved, k)
    return (q, s.view(torch.float8_e8m0fnu)), saved if gelu else x


class _MixedLinear(torch.autograd.Function):
    """MX forward; use original BF16 operands for dW and optionally dX."""

    @staticmethod
    def forward(ctx, x, w, b, mx_dx, rows, gelu, native):
        flat = x.reshape(-1, w.size(1)).contiguous()
        if rows:
            a, saved = _rows(flat, gelu)
        else:
            a, saved = _pair(flat, transpose=False)[0], flat
        weight, wt, _, _ = _pair(w, transpose=mx_dx, native=native)
        ctx.mm = _mm
        if native:
            from student_lt import mm
            ctx.mm = mm
        ctx.native = native
        ctx.save_for_backward(saved, flat if gelu else None, *(wt if mx_dx else (w.bfloat16(),)))
        ctx.mx_dx = mx_dx
        return ctx.mm(a, weight, torch.bfloat16, b.bfloat16()).view(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, grad):
        flat, pre, *w = ctx.saved_tensors
        dy = grad.reshape(-1, grad.size(-1)).contiguous().bfloat16()
        if ctx.mx_dx:
            g, _, _, db = _pair(dy, gradient=True, transpose=False)
            dx = ctx.mm(g, w, torch.bfloat16, **({'layout': 'NN'} if ctx.native else {}))
        else:
            db = dy.sum(0, dtype=torch.float32)
            dx = dy @ w[0]
        if pre is not None:
            dx = torch.ops.aten.gelu_backward(dx, pre)
        return dx.view(*grad.shape[:-1], flat.size(1)), dy.T @ flat, db, None, None, None, None


def mixed_linear(x, linear, *, mx_dx, rows=False, gelu=False, native=False):
    if gelu and not rows:
        raise ValueError('mixed GELU requires row packing')
    with torch.cuda.device(x.device):
        return _MixedLinear.apply(x.bfloat16(), linear.weight, linear.bias, mx_dx, rows, gelu, native)


class _PackedFFN(torch.autograd.Function):
    """Lt GELU_BIAS + D_OUT_SCALE, recomputing pre-GELU for its derivative."""

    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2):
        from student_lt import mm
        flat = x.reshape(-1, w1.size(1)).contiguous()
        a, at, _, _ = _pair(flat, native=True)
        u, ut, _, _ = _pair(w1, native=True)
        v, vt, _, _ = _pair(w2, native=True)
        bias = b1.bfloat16()
        hidden = mm(a, u, torch.float8_e4m3fn, bias, gelu=True)
        ctx.save_for_backward(*a, *at, *u, *ut, *vt, bias, *hidden)
        ctx.dtype = x.dtype
        return mm(hidden, v, torch.bfloat16, b2.bfloat16()).view(*x.shape[:-1], w2.size(0))

    @staticmethod
    def backward(ctx, grad):
        from student_lt import mm
        a, sa, at, sat, u, su, ut, sut, vt, svt, bias, h, sh = ctx.saved_tensors
        m, k = h.shape
        # Regroup the actual forward values for dW2 without materializing BF16 H.
        ht, sht = torch.empty_like(h), torch.empty_like(sh)
        _pack[(m//32, k//32)](None, h, sh.view(torch.uint8), ht, sht.view(torch.uint8),
                              None, None, None, m, k, False, True, True)
        g, gt, _, db2 = _pair(grad.reshape(m, -1).contiguous(), gradient=True, native=True)
        dw2 = mm(gt, (ht, sht), torch.float32, layout='NT')
        dh = mm(g, (vt, svt), torch.bfloat16, layout='NN')
        pre = mm((a, sa), (u, su), torch.bfloat16, bias)
        dz = torch.ops.aten.gelu_backward(dh, pre, approximate='tanh')
        z, zt, _, db1 = _pair(dz, gradient=True, native=True)
        dx = mm(z, (ut, sut), ctx.dtype, layout='NN')
        dw1 = mm(zt, (at, sat), torch.float32, layout='NT')
        return dx.view(*grad.shape[:-1], dx.size(1)), dw1, db1, dw2, db2


def packed_ffn(x, first, second):
    with torch.cuda.device(x.device):
        return _PackedFFN.apply(x, first.weight, first.bias, second.weight, second.bias)
