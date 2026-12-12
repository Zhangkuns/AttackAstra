"""Opt-in cuBLASLt 13 MXFP8 single GEMM, separate from torch's CUDA 12 ABI."""
import ctypes as c
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import threading

import torch


P, I, U = c.c_void_p, c.c_int, c.c_uint64
_thread = threading.local()
_counts = Counter()
_lock = threading.Lock()


@lru_cache(None)
def library():
    default = Path(__file__).resolve().parents[1] / '.local/mxlt-13.6.0.2/nvidia/cu13/lib/libcublasLt.so.13'
    path = Path(os.environ.get('ASTRA_CUBLASLT13', default)).resolve(strict=True)
    lib = c.CDLL(str(path), mode=c.RTLD_LOCAL)
    lib.cublasLtGetVersion.restype = c.c_size_t
    if not 130600 <= lib.cublasLtGetVersion() < 140000:
        raise RuntimeError('expected cuBLASLt 13.6.0.2 or newer 13.x')
    return lib


def call(name, *args):
    status = getattr(library(), 'cublasLt' + name)(*args)
    if status:
        raise RuntimeError(f'cuBLASLt {name} status {status}')


def create(kind, *args):
    desc = P()
    call(kind + 'Create', c.byref(desc), *args)
    return desc


def attr(desc, key, value):
    call('MatmulDescSetAttribute', desc, key, c.byref(value), c.c_size_t(c.sizeof(value)))


class Plan:
    def __init__(self, layout, m, n, k, dtype, epilogue):
        # Column-major cuBLAS writes [n,m], the transpose of the row-major result.
        ta, tb = (int(ch == 'T') for ch in layout)
        self.desc = create('MatmulDesc', 68, 0)  # COMPUTE_32F, CUDA_R_32F
        attr(self.desc, 3, I(ta))
        attr(self.desc, 4, I(tb))
        for key in (31, 32):  # A/B_SCALE_MODE = VEC32_UE8M0
            attr(self.desc, key, I(2))
        if epilogue:
            attr(self.desc, 7, I(epilogue))
        def matrix(rows, cols, code=28):  # CUDA_R_8F_E4M3
            return create('MatrixLayout', code, U(rows), U(cols), U(rows))
        self.a = matrix(k, n) if ta else matrix(n, k)
        self.b = matrix(m, k) if tb else matrix(k, m)
        self.d = matrix(n, m, 0 if dtype == torch.float32 else 14)
        if dtype == torch.float8_e4m3fn:
            self.packed = matrix(n, m)
            attr(self.desc, 26, I(14))  # BF16 bias and C; E4M3 D with output scales
            attr(self.desc, 37, I(2))

    def __del__(self):
        for field in ('a', 'b', 'd', 'packed'):
            if hasattr(self, field):
                call('MatrixLayoutDestroy', getattr(self, field))
        if hasattr(self, 'desc'):
            call('MatmulDescDestroy', self.desc)


def state(device):
    if not hasattr(_thread, 'devices'):
        _thread.devices = {}
    if device not in _thread.devices:
        _thread.devices[device] = (create(''), {})
    return _thread.devices[device]


def packed_calls():
    with _lock:
        return _counts[torch.cuda.current_device(), 'packed']


def counts():
    # Autograd may issue backward GEMMs on another host thread. CUDA graph
    # replays do not re-enter this binding, so count API calls, not replays.
    device = torch.cuda.current_device()
    with _lock:
        return {layout: _counts[device, layout] for layout in ('TN', 'NN', 'NT')}


def mm(a, b, dtype, bias=None, *, layout='TN', gelu=False):
    x, sx = a
    w, sw = b
    packed = dtype == torch.float8_e4m3fn and layout == 'TN' and gelu and bias is not None
    if layout not in ('TN', 'NN', 'NT') or (not packed and dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError('unsupported MX layout or output dtype')
    m, k = x.shape if layout[1] == 'N' else x.T.shape
    n, kw = w.shape if layout[0] == 'T' else w.T.shape
    if (k != kw or min(m, n, k) <= 0 or any(d % 128 for d in (m, n, k))
            or x.dtype != torch.float8_e4m3fn or w.dtype != x.dtype
            or sx.dtype != torch.float8_e8m0fnu or sw.dtype != sx.dtype
            or sx.numel() != m*k//32 or sw.numel() != n*k//32
            or (bias is not None and (bias.shape != (n,) or bias.dtype != (torch.bfloat16 if packed else dtype)))
            or not x.is_cuda or any(t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
                                   for t in (x, sx, w, sw, bias) if t is not None)):
        raise ValueError('invalid MX operand, scale or bias')
    with torch.cuda.device(x.device):
        handle, plans = state(x.device.index)
        epilogue = (4 if bias is not None else 0) | (32 if gelu else 0)
        key = (layout, m, n, k, dtype, epilogue)
        if key not in plans:
            plans[key] = Plan(*key)
        p = plans[key]
        attr(p.desc, 17, P(sw.data_ptr()))
        attr(p.desc, 18, P(sx.data_ptr()))
        if bias is not None:
            attr(p.desc, 8, P(bias.data_ptr()))
        out = x.new_empty((m, n), dtype=dtype)
        if packed:
            scales = sx.new_empty(m*n//32)
            attr(p.desc, 36, P(scales.data_ptr()))
        workspace = x.new_empty(32*1024**2, dtype=torch.uint8)
        dest = P(out.data_ptr())
        call('Matmul', handle, p.desc, c.byref(c.c_float(1)), P(w.data_ptr()), p.a,
             P(x.data_ptr()), p.b, c.byref(c.c_float(0)), None if packed else dest, p.d,
             dest, p.packed if packed else p.d,
             None, P(workspace.data_ptr()), U(workspace.nbytes), P(torch.cuda.current_stream().cuda_stream))
        with _lock:
            _counts[x.device.index, layout] += 1
            if packed:
                _counts[x.device.index, 'packed'] += 1
        if packed:
            return out, scales
        return out
