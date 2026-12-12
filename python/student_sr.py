"""Blackwell stochastic E4M3 conversion for pre-scaled, clamped FP32 tiles."""

import triton
import triton.language as tl
from triton.language import core


@core.builtin
def _has_native_sr(_semantic=None):
    # Use the compilation target, not the active driver (also works offline).
    return core.constexpr(_semantic.builder.options.arch in ('sm100', 'sm103', 'sm107'))


@triton.jit
def _quartets(tile):
    # Split explicitly: inline_asm_elementwise(pack=4) does not guarantee which
    # elements share a register, and the RNG counter must not depend on layout.
    m: tl.constexpr = tile.shape[0]
    n: tl.constexpr = tile.shape[1]
    even, odd = tl.split(tl.reshape(tile, (m, n // 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _native_sr_cast(x, first, seed):
    a, b, c, d = _quartets(x)
    bits = tl.randint(seed, first)
    # PTX places the first operand in the most significant byte.
    packed = tl.inline_asm_elementwise(
        asm='cvt.rs.satfinite.e4m3x4.f32 $0, {$4, $3, $2, $1}, $5;',
        constraints='=r,f,f,f,f,r', args=[a, b, c, d, bits],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    even = tl.join(packed.to(tl.uint8), (packed >> 16).to(tl.uint8))
    odd = tl.join((packed >> 8).to(tl.uint8), (packed >> 24).to(tl.uint8))
    return tl.reshape(tl.join(even, odd), x.shape).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _software_sr_cast(x, first, seed):
    # One Philox counter per consecutive group of four global offsets.
    a, b, c, d = tl.rand4x(seed, first)
    u = tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), x.shape)

    # E4M3 spacing is 2**(e - 9), where e counts binades above 2**-6.
    # Subnormals share the smallest normal spacing. Scale by its reciprocal.
    mag = tl.abs(x)
    e = tl.maximum((mag.to(tl.int32, bitcast=True) >> 23) - (127 - 6), 0)
    inv_ulp = ((127 + 9 - e) << 23).to(tl.float32, bitcast=True)
    units = mag * inv_ulp
    lo = units.to(tl.int32)
    up = (u < units - lo.to(tl.float32)).to(tl.int32)

    # The hidden leading bit in lo supplies one exponent step. A carry into
    # the next binade works directly in this encoding, including at 0x07.
    code = (e << 3) + lo + up
    sign = (x.to(tl.int32, bitcast=True) >> 24) & 0x80
    return (sign | code).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def sr_cast(x, offsets, seed):
    """Round finite FP32 [-448, 448] using row-major offsets and a device seed."""
    tl.static_assert(x.dtype == tl.float32)
    tl.static_assert(seed.dtype == tl.uint32)
    tl.static_assert(x.shape == offsets.shape)
    first, _, _, _ = _quartets(offsets)
    if _has_native_sr():
        return _native_sr_cast(x, first, seed)
    else:
        return _software_sr_cast(x, first, seed)
