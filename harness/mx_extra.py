"""Single-mode SM120 microbenchmarks: forward MX packing or standalone SR cast."""
import math
from statistics import median

import torch
import triton
import triton.language as tl

from student_mx import _encode, _swizzle
from student_sr import _software_sr_cast


_M, _K = 32768, 2048
_WARMUP, _SAMPLES = 20, 51


@triton.jit
def _block_pack(X, Q, S, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = row * K + tl.arange(0, K)
    x = tl.load(X + idx).to(tl.float32)
    q, e = _encode(tl.reshape(x, (K // BLOCK, BLOCK)), None, None)
    tl.store(Q + idx, tl.reshape(q, (K,)))
    if BLOCK == 128:
        # Keep the cuBLASLt MX layout: four adjacent 32-value groups share e.
        e = tl.reshape(tl.broadcast_to(e[:, None], (K // 128, 4)), (K // 32,))
    tl.store(S + _swizzle(row, tl.arange(0, K // 32), K), e)


@triton.jit
def _sr8(x, row, seed, K: tl.constexpr):
    # Each of the 128 threads gets one distinct Philox counter per row.
    counters = row * (K // 16) + tl.arange(0, K // 16)
    a, b, c, d = tl.randint4x(seed, counters)
    words = tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (K // 4,))
    even = tl.join(words, words >> 16)
    odd = tl.join(words >> 8, words >> 24)
    noise = (tl.reshape(tl.join(even, odd), (K,)) & 255).to(tl.int32)

    # Positive E4M3 code in units of 1/256. Normal BF16 has exactly four
    # discarded fraction bits. Below 2^-6, spacing is fixed at 2^-9, so
    # round the probability to the nearest 1/256 (error at most 1/512).
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    mag = bits & 0x7fff
    normal = (mag - ((127 - 7) << 7)) * 16
    small = (tl.abs(x.to(tl.float32)) * 131072. + 0.5).to(tl.int32)
    fixed = tl.where(mag < (121 << 7), small, normal)
    code = ((fixed + noise) >> 8) | ((bits >> 8) & 128)
    return code.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _cast(X, Q, Seed, K: tl.constexpr, BYTE_RNG: tl.constexpr):
    row = tl.program_id(0)
    idx = row * K + tl.arange(0, K)
    x = tl.load(X + idx)
    seed = tl.load(Seed).to(tl.uint32)
    if BYTE_RNG:
        q = _sr8(x, row, seed, K)
    else:
        first = row * K + tl.arange(0, K // 4) * 4
        tile = tl.reshape(x.to(tl.float32), (K // 32, 32))
        q = tl.reshape(_software_sr_cast(tile, tl.reshape(first, (K // 32, 8)), seed), (K,))
    tl.store(Q + idx, q)


def _median_ms(launch):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * _SAMPLES)]
    for event in events:
        event.record()
    pairs = list(zip(events[::2], events[1::2], strict=True))
    for _ in range(_WARMUP):
        launch()
    for start, end in pairs:
        start.record()
        launch()
        end.record()
    events[-1].synchronize()
    ms = median(start.elapsed_time(end) for start, end in pairs)
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f'invalid CUDA event median: {ms}')
    return ms


def _validate(x, q, scales=None, block=None):
    # Independent PyTorch reference in chunks to bound temporary GPU memory.
    m, k = x.shape
    if scales is not None:
        logical = scales.view(m // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(m, k // 32)
    errors = []
    for i in range(0, m, 1024):
        sl = slice(i, i + 1024)
        src, out = x[sl].float(), q[sl].float()
        if scales is not None:
            peak = src.view(-1, k // block, block).abs().amax(-1)
            e = torch.where(peak == 0, 0., (peak / 448.).log2().ceil())
            expected = (e + 127).byte().repeat_interleave(block // 32, dim=1)
            bad_scale = (logical[sl] != expected).sum()
            scale = torch.exp2(e).repeat_interleave(block, dim=1)
            ref = (src / scale).clamp(-448, 448).to(q.dtype)
            bad = (q[sl].view(torch.uint8) != ref.view(torch.uint8)).sum()
            out = out * torch.exp2(logical[sl].float() - 127).repeat_interleave(32, dim=1)
        else:
            # Exactly representable inputs must stay exact, including signed zero.
            step = torch.exp2(src.abs().log2().floor().clamp_min(-6) - 3)
            units = src.abs() / step
            valid = (out.abs() == units.floor() * step) | (out.abs() == units.ceil() * step)
            bad = (~valid | (src.signbit() != out.signbit())).sum()
            bad_scale = torch.zeros_like(bad)
        errors.append(torch.stack((bad, bad_scale, (out - src).square().sum(), src.square().sum())))
    bad, bad_scale, err2, norm2 = torch.stack(errors).double().sum(0).tolist()
    rel = math.sqrt(err2 / norm2)
    return dict(invalid_values=int(bad), invalid_scales=int(bad_scale),
                relative_l2=rel if math.isfinite(rel) else None)


def _check_sr(x, q, seed, launch):
    # Probe all 16 byte positions at each probability, including subnormals,
    # a carry across a binade and the final interval before saturation.
    lo = torch.tensor([0., 7 / 512, 1., 1.875, 416., 1., 1., 1.], device=x.device)
    hi = torch.tensor([1 / 512, 8 / 512, 1.125, 2., 448., 1.125, 1.125, 1.125], device=x.device)
    p = torch.tensor([1 / 256, 0.75, 0.25, 0.5, 0.75, 0.5, 0.0625, 0.9375], device=x.device)
    sign = torch.tensor([1., -1., 1., -1., 1., -1., 1., -1.], device=x.device)
    # 65,536 observations per probability and byte lane at K=2048.
    rows = 4096
    x[:rows].view(-1, 8, 16).copy_((sign * (lo + p * (hi - lo)))[:, None])
    launch()
    sample = q[:rows].float().view(-1, 8, 16) * sign[:, None]
    up = (sample == hi[:, None]).float()
    valid = ((sample == lo[:, None]) | (sample == hi[:, None])).all().item()
    prob_error = (up.mean(0) - p[:, None]).abs().max().item()
    # At p=1/2, a reused random byte would give identical decisions.
    decisions = 2 * up[:, 5] - 1
    corr = decisions.T @ decisions / len(decisions)
    max_corr = corr.fill_diagonal_(0).abs().max().item()
    seed.add_(1)
    launch()
    changed = not torch.equal(sample, q[:rows].float().view(-1, 8, 16) * sign[:, None])
    return dict(probe_neighbors=valid, max_probability_error=prob_error,
                max_lane_correlation=max_corr, seed_changed_output=changed)


@torch.no_grad()
def run(mode):
    """Time just the requested mode; comparisons belong to the harness."""
    if mode not in ('block32', 'block128', 'sr', 'sr8'):
        raise ValueError(f'unknown MX mode: {mode}')
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError('requires SM120')
    generator = torch.Generator(device='cuda').manual_seed(142)
    x = torch.randn((_M, _K), device='cuda', dtype=torch.bfloat16, generator=generator)
    x[0].zero_()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    if mode in ('block32', 'block128'):
        block = 32 if mode == 'block32' else 128
        # Force distinctly different 32-wide peaks within one 128-wide group.
        x[1, :128].view(4, 32).copy_(x.new_tensor([0.5, 2., 16., 448.])[:, None])
        scales = x.new_empty(x.numel() // 32, dtype=torch.uint8)

        def launch():
            _block_pack[(_M,)](x, q, scales, _K, block, num_warps=4)

        launch()
        metrics = _validate(x, q, scales, block)
        scope = 'BF16 to forward E4M3 + swizzled E8M0, no transpose'
    else:
        x.mul_(64.).clamp_(-448., 448.)
        seed = torch.tensor(42, device=x.device, dtype=torch.int32)

        def launch():
            _cast[(_M,)](x, q, seed, _K, mode == 'sr8', num_warps=4)

        launch()
        metrics = _validate(x, q)
        scope = 'Pre-scaled BF16 to E4M3, standalone software SR, fixed device seed'

    ms = _median_ms(launch)
    checked = (metrics['invalid_values'] == metrics['invalid_scales'] == 0
               and metrics['relative_l2'] is not None and metrics['relative_l2'] < 0.06)
    if mode in ('sr', 'sr8'):
        metrics.update(_check_sr(x, q, seed, launch))
        checked = (checked and metrics['probe_neighbors'] and metrics['seed_changed_output']
                   and metrics['max_probability_error'] < 0.012 and metrics['max_lane_correlation'] < 0.03)
    return dict(mode=mode, shape=[_M, _K], scope=scope, median_ms=ms, checked=int(checked),
                warmup=_WARMUP, samples=_SAMPLES, **metrics)
