"""Experimental tensorwise FP8 training linear for the SM120 student encoder."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_tiles(X, Peaks, BiasSums, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    i, j = tl.program_id(0), tl.program_id(1)
    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    x = tl.load(X + rows[:, None] * N + cols[None, :]).to(tl.float32)
    tl.store(Peaks + i * (N // BN) + j, tl.max(tl.abs(x), axis=None))
    if BiasSums is not None:
        # Reduce the original upstream gradient, not its FP8 approximation.
        tl.store(BiasSums + i * N + cols, tl.sum(x, axis=0))


@triton.jit
def _cast_transpose(X, Peak, Scale, Q, QT, M: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr):
    i, j = tl.program_id(0), tl.program_id(1)
    peak = tl.load(Peak)
    # _scaled_mm consumes the dequantization multiplier. Keep zero tensors exact.
    scale = tl.where(peak == 0.0, 1.0, tl.maximum(peak / 448.0, 1.0e-37))
    tl.store(Scale, scale, mask=(i == 0) & (j == 0))
    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    idx = rows[:, None] * N + cols[None, :]
    x = tl.load(X + idx).to(tl.float32)
    q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q + idx, q)
    tl.store(QT + cols[None, :] * M + rows[:, None], q)


def _quantize(x, *, dbias=False):
    """Return contiguous E4M3 matrices in both orientations and one device scale."""
    m, n = x.shape
    bm, bn = (64 if m % 64 == 0 else 16), (64 if n % 64 == 0 else 16)
    grid = (m // bm, n // bn)
    peaks = x.new_empty(grid, dtype=torch.float32)
    sums = x.new_empty((grid[0], n), dtype=torch.float32) if dbias else None
    _reduce_tiles[grid](x, peaks, sums, n, bm, bn)
    scale = x.new_empty((), dtype=torch.float32)
    q = x.new_empty((m, n), dtype=torch.float8_e4m3fn)
    qt = x.new_empty((n, m), dtype=torch.float8_e4m3fn)
    # Larger byte-transpose tiles corrupt QT on SM120 with Triton 3.6.
    _cast_transpose[(m // 16, n // 16)](x, peaks.amax(), scale, q, qt, m, n, 16, 16, num_warps=4)
    return q, qt, scale, sums.sum(0) if dbias else None


def _mm(a, b, sa, sb, dtype, bias=None):
    # Both stored operands are row-major; the right operand must be column-major.
    return torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, bias=bias,
                            out_dtype=dtype, use_fast_accum=False)


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        n, k = weight.shape
        with torch.cuda.device(x.device):
            qx, xt, sx, _ = _quantize(x.reshape(-1, k).contiguous())
            qw, wt, sw, _ = _quantize(weight)
            y = _mm(qx, qw, sx, sw, torch.bfloat16, bias.bfloat16())
        ctx.save_for_backward(xt, wt, sx, sw)
        ctx.x_dtype = x.dtype
        return y.view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, grad):
        xt, wt, sx, sw = ctx.saved_tensors
        with torch.cuda.device(grad.device):
            dy = grad.reshape(-1, wt.size(1)).contiguous()
            qg, gt, sg, db = _quantize(dy, dbias=True)
            dx = _mm(qg, wt, sg, sw, ctx.x_dtype)
            dw = _mm(gt, xt, sg, sx, torch.float32)
        return dx.view(*grad.shape[:-1], xt.size(0)), dw, db


def fp8_linear(x: torch.Tensor, linear: torch.nn.Linear) -> torch.Tensor:
    """BF16 output with FP32 master parameters. Warm up both passes before capture."""
    w, b = linear.weight, linear.bias
    if (not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32) or b is None
            or any(p.device != x.device or p.dtype != torch.float32 or not p.is_contiguous()
                   for p in (w, b))):
        raise ValueError('expected CUDA BF16/FP32 input and contiguous FP32 weight and bias')
    # The flattened token count is the reduction dimension of dW.
    n, k = w.shape
    if (x.ndim < 2 or x.size(-1) != k or not x.numel() or not n
            or n % 16 or k % 16 or (x.numel() // k) % 16):
        raise ValueError('expected matching nonempty FP8 linear dimensions M, N, K divisible by 16')
    return _FP8Linear.apply(x, w, b)
