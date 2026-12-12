"""Single-variable SM120 probes. Layout conversions are outside GEMM timing."""
import ctypes as c
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import student_lt as lt
from student_mx import _mm, _rows
from mx_extra import _median_ms, run


def decode(pair):
    q, s = pair
    m, n = q.shape
    scales = s.float().view(m // 128, n // 128, 32, 4, 4).permute(0, 3, 2, 1, 4)
    return q.float() * scales.reshape(m, n // 32).repeat_interleave(32, 1)


def packed_output(a, b, bias):
    # Probe D_OUT_SCALE_MODE=VEC32_UE8M0 directly, with a separate BF16 C.
    # Keep this descriptor out of the training cache even if Lt rejects it.
    m, k = a[0].shape
    n = b[0].size(0)
    handle, _ = lt.state(a[0].device.index)
    p = lt.Plan('TN', m, n, k, torch.bfloat16, 36)
    d = lt.create('MatrixLayout', 28, lt.U(n), lt.U(m), lt.U(n))
    q = a[0].new_empty(m, n)
    scales = a[1].new_empty(m * n // 32)
    workspace = bias.new_empty(32 * 1024**2, dtype=torch.uint8)
    try:
        lt.attr(p.desc, 37, lt.I(2))
        lt.attr(p.desc, 26, lt.I(14))
        for key, tensor in ((17, b[1]), (18, a[1]), (8, bias), (36, scales)):
            lt.attr(p.desc, key, lt.P(tensor.data_ptr()))
        lt.call('Matmul', handle, p.desc, c.byref(c.c_float(1)), lt.P(b[0].data_ptr()), p.a,
                lt.P(a[0].data_ptr()), p.b, c.byref(c.c_float(0)), None, p.d,
                lt.P(q.data_ptr()), d, None, lt.P(workspace.data_ptr()), lt.U(workspace.nbytes),
                lt.P(torch.cuda.current_stream().cuda_stream))
    finally:
        lt.call('MatrixLayoutDestroy', d)
    return q, scales


def gemm(mode):
    m, k, n = 32768, 512, 2048
    gen = torch.Generator(device='cuda').manual_seed(142)
    def rand(*shape):
        return torch.randn(shape, device='cuda', dtype=torch.bfloat16, generator=gen)
    x = _rows(rand(m, k), False)[0]
    w = _rows(rand(n, k) / k**0.5, False)[0]
    bias = rand(n)
    if mode in ('TN', 'NN', 'NT'):
        def flip(pair):
            return pair[0].T.contiguous(), pair[1]
        a = flip(x) if mode == 'NT' else x
        b = flip(w) if mode != 'TN' else w
        def launch():
            return lt.mm(a, b, torch.bfloat16, layout=mode)
        reference = _mm(x, w, torch.bfloat16).float()
        limit = 0.005
    elif mode in ('separate', 'gelu', 'packed'):
        def launch():
            if mode == 'packed':
                return packed_output(x, w, bias)
            y = lt.mm(x, w, torch.bfloat16, bias, gelu=mode == 'gelu')
            if mode == 'separate':
                y = F.gelu(y, approximate='tanh')
            return _rows(y, False)[0]
        reference = F.gelu(_mm(x, w, torch.bfloat16, bias)).float()
        limit = 0.05
    else:
        raise ValueError(mode)
    result = dict(mode=mode, mnk=[m, n, k], relative_l2_limit=limit)
    try:
        launch()
    except RuntimeError as exc:
        if not str(exc).startswith('cuBLASLt Matmul status '):
            raise
        return dict(result, checked=0, error=str(exc))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = launch()
    ms = _median_ms(graph.replay)
    actual = decode(out) if isinstance(out, tuple) else out.float()
    err = ((actual - reference).norm() / reference.norm()).item()
    return dict(result, checked=int(err <= limit), relative_l2=err, median_ms=ms,
                samples=51, warmup=20, lt_api_calls=lt.counts(), raw_packed_call=mode == 'packed')


@torch.no_grad()
def evaluate_micro(out, spec):
    cfg = spec['config']
    mode = cfg['micro']
    start = json.loads((out / 'start.json').read_text())
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(mode) if mode in ('block32', 'block128', 'sr', 'sr8') else gemm(mode)
    with (out / 'metrics.jsonl').open('x') as f:
        print(json.dumps(data, allow_nan=False), file=f)
    if 'control' in spec and data['checked']:
        ref = json.loads((out.parent / spec['control'] / 'eval.json').read_text())
        if (not ref['checked'] or ref['commit'] != start['commit'] or ref['sha256'] != start['sha256']
                or ref['config'] != dict(cfg, micro=spec['control_mode'])):
            raise RuntimeError('unmatched micro control')
        data.update(control=spec['control'], speed_ratio=ref['median_ms'] / data['median_ms'])
    with (out / 'eval.json').open('x') as f:
        print(json.dumps(dict(start, **data), indent=2, allow_nan=False), file=f)
    print(data)
