"""Isolated MXFP8 stage costs for the student FFN. Called by the registered harness."""
from statistics import median

import torch
import triton
import triton.language as tl

from student_mx import _mm, _pack, _pair, _swizzle


_WARMUP = 10
_SAMPLES = 31


@triton.jit
def _scale_only(X, S, K: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    group = tl.program_id(1)
    cols = group * 32 + tl.arange(0, 32)
    x = tl.load(X + rows[:, None] * K + cols[None, :]).to(tl.float32)
    # Match student_mx._encode, including the unit scale for zero groups.
    peak = tl.max(tl.abs(x), 1)
    bits = (peak / 448.).to(tl.int32, bitcast=True)
    exponent = tl.where(peak == 0., 127, tl.maximum(1, (bits + 0x7fffff) >> 23))
    tl.store(S + _swizzle(rows, group, K), exponent)


@triton.jit
def _quantize(X, S, Q, K: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    group = tl.program_id(1)
    cols = group * 32 + tl.arange(0, 32)
    idx = rows[:, None] * K + cols[None, :]
    exponent = tl.load(S + _swizzle(rows, group, K)).to(tl.int32)
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    x = tl.load(X + idx).to(tl.float32)
    tl.store(Q + idx, tl.clamp(x * inv[:, None], -448., 448.).to(tl.float8e4nv))


@triton.jit
def _byte_transpose(Q, QT, M: tl.constexpr, K: tl.constexpr):
    # Same 16x16 byte tile as student_fp8's SM120 workaround. No scales here.
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    q = tl.load(Q + rows[:, None] * K + cols[None, :])
    tl.store(QT + cols[None, :] * M + rows[:, None], q)


def _measure(fn, read_bytes, write_bytes):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * _SAMPLES)]
    for event in events:
        event.record()  # Initialize lazy event handles before sampling.
    for _ in range(_WARMUP):
        fn()
    pairs = list(zip(events[::2], events[1::2], strict=True))
    for start, end in pairs:
        start.record()
        fn()
        end.record()
    events[-1].synchronize()
    ms = median(start.elapsed_time(end) for start, end in pairs)
    if not ms > 0:
        raise RuntimeError(f'invalid CUDA event median: {ms} ms')
    return dict(median_ms=ms, read_bytes=read_bytes, write_bytes=write_bytes,
                effective_GB_s=(read_bytes + write_bytes) / (ms * 1e6))


def _check(name, actual, expected):
    if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError(f'MX stage byte mismatch: {name} {tuple(actual.shape)}')


def _bench(m, k, n, generator):
    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16, generator=generator)
    x[0].zero_()
    w = torch.randn((n, k), device='cuda', dtype=torch.bfloat16, generator=generator)
    forward, transposed, _, _ = _pair(x)
    weight = _pair(w)[0]
    q, s = torch.empty_like(forward[0]), torch.empty_like(forward[1], dtype=torch.uint8)
    qt, st = torch.empty_like(transposed[0]), torch.empty_like(s)
    raw_t = torch.empty_like(qt, dtype=torch.uint8)
    raw = q.view(torch.uint8)
    grid = (m // 32, k // 32)

    def scales():
        _scale_only[grid](x, s, k)

    def quantize():
        _quantize[grid](x, s, q, k)

    def transpose():
        _byte_transpose[(m // 16, k // 16)](raw, raw_t, m, k, num_warps=4)

    seed = torch.tensor(42, device='cuda', dtype=torch.int32)

    def requant(warps=4, sr=None):
        _pack[grid](x, q, s, qt, st, None, None, sr, m, k, False, True, num_warps=warps)

    def full_pair():
        _pack[grid](x, q, s, qt, st, None, None, None, m, k, False, False)

    packed = (q, s.view(torch.float8_e8m0fnu))

    def mm():
        return _mm(packed, weight, torch.bfloat16)

    # Check materialized bytes outside timings. Raw Q.T is not a valid MX pair.
    scales()
    _check('scale_only', s, forward[1])
    quantize()
    _check('quantize', q, forward[0])
    transpose()
    _check('byte_transpose', raw_t, forward[0].view(torch.uint8).T)
    requant()
    _check('requant Q', qt, transposed[0])
    _check('requant S', st, transposed[1])
    for buf in (raw, s, qt.view(torch.uint8), st):
        buf.bitwise_not_()  # A skipped full-pair store must not pass on stale data.
    full_pair()
    for name, actual, expected in zip(('Q', 'S', 'QT', 'ST'), (q, s, qt, st),
                                      forward + transposed, strict=True):
        _check('full_pair ' + name, actual, expected)
    y = mm()
    _check('mm_prepacked', y, _mm(forward, weight, torch.bfloat16))
    if not torch.isfinite(y).all().item():
        raise FloatingPointError('nonfinite prepacked MXFP8 output')

    pair_bytes = q.nbytes + s.nbytes
    stages = dict(
        scale_only=_measure(scales, x.nbytes, s.nbytes),
        quantize_existing_scales=_measure(quantize, x.nbytes + s.nbytes, q.nbytes),
        byte_transpose=_measure(transpose, q.nbytes, raw_t.nbytes),
        transpose_requant=_measure(requant, pair_bytes, pair_bytes),
        full_pair=_measure(full_pair, x.nbytes, 2 * pair_bytes),
        mm_prepacked=_measure(mm, pair_bytes + sum(t.nbytes for t in weight), y.nbytes),
        mm_bf16=_measure(lambda: x @ w.T, x.nbytes + w.nbytes, y.nbytes),
    )
    for suffix, rng in (('', None), ('_sr', seed)):
        requant(4, rng)
        ref = qt.clone(), st.clone()
        for warps in (1, 2, 4):
            qt.view(torch.uint8).bitwise_not_()
            st.bitwise_not_()
            requant(warps, rng)
            _check('warp QT', qt, ref[0])
            _check('warp ST', st, ref[1])
            key = 'transpose_requant' + suffix + (f'_w{warps}' if warps != 4 else '')
            if key not in stages:
                stages[key] = _measure(lambda: requant(warps, rng), pair_bytes, pair_bytes)
    return dict(input_shape=[m, k], weight_shape=[n, k], byte_checks_passed=True, stages=stages)


@torch.no_grad()
def run():
    """Return JSON-ready diagnostics on the caller's current CUDA device and stream."""
    generator = torch.Generator(device='cuda').manual_seed(142)
    return dict(
        scope=('Nonadditive isolated timings: full_pair fuses work, transpose_requant includes '
               'transpose, and byte_transpose only moves Q bytes. Do not sum stage medians. '
               'BF16 inputs and output, nearest unless _sr (fixed seed), default 4 warps. '
               'No norm, GELU, bias or gradients. '
               'Packing uses preallocated buffers; _mm consumes two prepacked operands.'),
        bandwidth='Decimal GB/s, logical input + output bytes once each, not measured DRAM traffic.',
        timing='CUDA events, one eager call per sample, reused buffers, no cache flush',
        warmup=_WARMUP, samples=_SAMPLES,
        cases=[_bench(32768, k, n, generator) for k, n in ((512, 2048), (2048, 512))],
    )
