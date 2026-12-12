"""Opt-in CUDA kernels for the flat, zero-dropout BF16 student only."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_norm_fwd(X, Delta, W, B, R, Y, Mean, Inv, EPS: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, triton.next_power_of_2(D))
    ix = row * D + col
    r = tl.load(X + ix, col < D, 0.) + tl.load(Delta + ix, col < D, 0.).to(tl.float32)
    mean = tl.sum(r, 0) / D
    z = tl.where(col < D, r - mean, 0.)
    inv = tl.rsqrt(tl.sum(z * z, 0) / D + EPS)
    tl.store(R + ix, r, col < D)
    tl.store(Mean + row, mean)
    tl.store(Inv + row, inv)
    tl.store(Y + ix, z * inv * tl.load(W + col, col < D, 0.) + tl.load(B + col, col < D, 0.), col < D)


@triton.jit
def _fused_norm_bwd(R, W, Mean, Inv, DR, DY, DX, DDelta, Partial, D: tl.constexpr, M: tl.constexpr):
    # Reduce parameter gradients within each tile before the final column reduction.
    pid = tl.program_id(0)
    row = pid * M + tl.arange(0, M)
    col = tl.arange(0, triton.next_power_of_2(D))
    valid = col[None, :] < D
    ix = row[:, None] * D + col[None, :]
    inv = tl.load(Inv + row)
    z = (tl.load(R + ix, valid, 0.) - tl.load(Mean + row)[:, None]) * inv[:, None]
    dy = tl.load(DY + ix, valid, 0.).to(tl.float32)
    dz = dy * tl.load(W + col, col < D, 0.)[None, :]
    dx = (dz - tl.sum(dz, 1)[:, None] / D - z * (tl.sum(dz * z, 1)[:, None] / D)) * inv[:, None]
    dx += tl.load(DR + ix, valid, 0.)
    tl.store(DX + ix, dx, valid)
    tl.store(DDelta + ix, dx, valid)
    tl.store(Partial + pid * 2 * D + col, tl.sum(dy * z, 0), col < D)
    tl.store(Partial + pid * 2 * D + D + col, tl.sum(dy, 0), col < D)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, w, bias, eps):
        d = x.size(-1)
        rows = x.numel() // d
        if (not x.is_cuda or x.dtype != torch.float32 or delta.dtype != torch.bfloat16
                or x.shape != delta.shape or d not in (64, 512, 768, 1024, 1280) or rows % 8
                or w.shape != (d,) or bias.shape != (d,)
                or not all(t.is_contiguous() and t.device == x.device for t in (x, delta, w, bias))):
            raise ValueError('unsupported student residual layout')
        r, y = torch.empty_like(x), torch.empty_like(delta)
        mean, inv = x.new_empty(rows), x.new_empty(rows)
        _fused_norm_fwd[(rows,)](x, delta, w, bias, r, y, mean, inv, eps, d, num_warps=2)
        ctx.save_for_backward(r, w, mean, inv)
        return r, y

    @staticmethod
    def backward(ctx, dr, dy):
        r, w, mean, inv = ctx.saved_tensors
        groups = mean.numel() // 8
        dx, dd = torch.empty_like(r), torch.empty_like(r, dtype=torch.bfloat16)
        partial = r.new_empty(groups, 2, w.numel())
        _fused_norm_bwd[(groups,)](r, w, mean, inv, dr.contiguous(), dy.contiguous(),
                                    dx, dd, partial, w.numel(), 8, num_warps=8)
        dw, db = partial.sum(0).unbind()
        return dx, dd, dw, db, None


def residual_norm(x, delta, norm):
    return _ResidualNorm.apply(x, delta, norm.weight, norm.bias, norm.eps)


@triton.jit
def _gelu_dbias(X, DY, DX, Partial, D: tl.constexpr, N: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.program_id(1) * N + tl.arange(0, N)
    ix = row[:, None] * D + col[None, :]
    x = tl.load(X + ix).to(tl.float32)
    dy = tl.load(DY + ix).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    dx = (dy * (cdf + x * 0.3989422804014327 * tl.exp(-0.5 * x * x))).to(tl.bfloat16)
    tl.store(DX + ix, dx)
    tl.store(Partial + tl.program_id(0) * D + col, tl.sum(dx.to(tl.float32), 0))


class _LinearGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        d = w.size(0)
        if (x.numel() // x.size(-1)) % 32 or d % 128 or not x.is_cuda:
            raise ValueError('unsupported student GELU layout')
        pre = torch.nn.functional.linear(x, w, b)
        ctx.save_for_backward(x, w, pre)
        return torch.nn.functional.gelu(pre)

    @staticmethod
    def backward(ctx, grad):
        x, w, pre = ctx.saved_tensors
        d = w.size(0)
        m = pre.numel() // d
        dz = pre.new_empty(m, d)
        partial = pre.new_empty(m // 32, d, dtype=torch.float32)
        _gelu_dbias[(m // 32, d // 128)](pre, grad.contiguous(), dz, partial, d, 128, 32)
        return (torch.mm(dz, w).view_as(x), torch.mm(dz.T, x.reshape(m, -1)),
                partial.sum(0).to(pre.dtype))


def linear_gelu(x, linear):
    return _LinearGelu.apply(x.bfloat16(), linear.weight.bfloat16(), linear.bias.bfloat16())


def student_encoder(layers, x, mask, shared_bias, *, fused_norm, fused_gelu, fp8=False):
    if fp8 in ('mx', 'mx-sr', 'mx-ffn', 'mx-w1', 'mx-w2', 'mx-sr-w1'):
        from student_mx import mx_linear
        sr = fp8.startswith('mx-sr')
        warps = {'mx-w1': 1, 'mx-sr-w1': 1, 'mx-w2': 2}.get(fp8, 4)
        for layer in layers:
            def project(y, linear):
                return mx_linear(y, linear, norm=layer.ln1 if linear is layer.qkv else None, sr=sr, warps=warps)

            ffn_only = fp8 == 'mx-ffn'
            x = x + layer.attn_delta(x, None, mask, shared_bias=shared_bias, normalized=not ffn_only,
                                     linear_fn=None if ffn_only else project)
            hidden = mx_linear(x, layer.ffn[0], norm=layer.ln2, sr=sr, warps=warps)
            x = x + mx_linear(hidden, layer.ffn[3], gelu=True, sr=sr, warps=warps)
        return x
    linear = None
    if fp8 in ('mx-fwd', 'mx-dx', 'mx-dx-rows', 'mx-dx-gelu', 'mx-lt-dx-gelu'):
        from functools import partial
        from student_mx import mixed_linear
        linear = partial(mixed_linear, mx_dx=fp8 != 'mx-fwd', native=fp8 == 'mx-lt-dx-gelu',
                         rows=fp8 in ('mx-dx-rows', 'mx-dx-gelu', 'mx-lt-dx-gelu'))
    elif fp8 == 'mx-residual':
        from student_mx import mx_linear
        linear = mx_linear
    elif fp8 in ('mx-lt-tn', 'mx-lt', 'mx-lt-direct', 'mx-lt-packed'):
        from functools import partial
        from student_mx import mx_linear
        linear = partial(mx_linear, backend='mx-lt' if fp8 == 'mx-lt-packed' else fp8)
    elif fp8 is True:
        from student_fp8 import fp8_linear
        linear = fp8_linear
    elif fp8:
        raise ValueError('unknown student precision')
    # Carry the previous FFN delta across the layer boundary to fuse the next LN1.
    delta = None
    for layer in layers:
        if delta is None:
            y = layer.ln1(x)
        else:
            x, y = residual_norm(x, delta, layer.ln1)
        attn = layer.attn_delta(y, None, mask, shared_bias=shared_bias, normalized=True, linear_fn=linear)
        if fused_norm:
            x, y = residual_norm(x, attn, layer.ln2)
        else:
            x = x + attn
            y = layer.ln2(x)
        if fp8 == 'mx-lt-packed':
            from student_mx import packed_ffn
            delta = packed_ffn(y, layer.ffn[0], layer.ffn[3])
        elif fp8 in ('mx-dx-gelu', 'mx-lt-dx-gelu'):
            delta = linear(linear(y, layer.ffn[0]), layer.ffn[3], gelu=True)
        elif fp8:
            hidden = layer.ffn[1](linear(y, layer.ffn[0]))
            delta = linear(hidden, layer.ffn[3])
        elif fused_gelu:
            delta = layer.ffn[3](linear_gelu(y, layer.ffn[0]))
        else:
            delta = layer.ffn(y)
        if not fused_norm:
            x = x + delta
            delta = None
    return x if delta is None else x + delta
