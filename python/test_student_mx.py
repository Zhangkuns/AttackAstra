import os
import unittest

import torch


def decode(pair):
    q, s = pair
    m, n = q.shape
    scales = s.float().view(m // 128, n // 128, 32, 4, 4).permute(0, 3, 2, 1, 4)
    return q.float() * scales.reshape(m, n // 32).repeat_interleave(32, 1)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0), 'SM120')
class MXTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.cuda.set_rng_state, torch.cuda.get_rng_state())
        torch.manual_seed(142)

    def test_scales_transpose_and_bias(self):
        from student_mx import _pair, _mm
        x = torch.randn(256, 512, device='cuda') * torch.exp2(torch.randint(-7, 7, (256, 16), device='cuda').float()).repeat_interleave(32, 1)
        x[:32] = 0
        for sr in (False, True):
            q, t, _, db = _pair(x, gradient=True, sr=sr)
            torch.testing.assert_close(db, x.sum(0), atol=0.001, rtol=1e-5)
            for a, b in ((decode(q), x), (decode(t), x.T)):
                self.assertLess(((a - b).norm() / b.norm()).item(), 0.05)
            got = _mm(q, q, torch.float32)
            ref = decode(q) @ decode(q).T
            self.assertLess(((got - ref).norm() / ref.norm()).item(), 1e-4)

    def test_fusions(self):
        from student_mx import mx_linear
        for sr in (False, True):
            for mode, k, n in [('norm', 512, 1536), ('gelu', 2048, 512), ('proj', 512, 512)]:
                with self.subTest(mode=mode, sr=sr):
                    layer = torch.nn.Linear(k, n, device='cuda')
                    norm = torch.nn.LayerNorm(k, device='cuda') if mode == 'norm' else None
                    x = torch.randn(2, 128, k, device='cuda', requires_grad=True,
                                    dtype=torch.float32 if norm else torch.bfloat16)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        y = mx_linear(x, layer, norm=norm, gelu=mode == 'gelu', sr=sr)
                        ref = layer(norm(x) if norm else torch.nn.functional.gelu(x) if mode == 'gelu' else x)
                    dy = torch.randn_like(y)
                    params = [x, *layer.parameters(), *(norm.parameters() if norm else [])]
                    grads = torch.autograd.grad(y, params, dy)
                    refs = torch.autograd.grad(ref, params, dy)
                    for a, b in zip((y, *grads), (ref, *refs), strict=True):
                        self.assertLess(((a.float() - b.float()).norm() / b.float().norm()).item(), 0.10)

    def test_pack_launches_and_skipping_transpose(self):
        from student_mx import _pair
        x = torch.randn(1024, 2048, device='cuda', dtype=torch.bfloat16)
        for grad in (False, True):
            a, t, _, db = _pair(x, gradient=grad)
            for w in (1, 2):
                b, u, _, bias = _pair(x, gradient=grad, warps=w)
                for ref, got in zip(a + t, b + u):
                    self.assertTrue(torch.equal(ref.view(torch.uint8), got.view(torch.uint8)))
                if grad:
                    torch.testing.assert_close(bias, db)
            b, u, _, _ = _pair(x, gradient=grad, transpose=False)
            self.assertIsNone(u)
            self.assertTrue(torch.equal(decode(a), decode(b)))

    def test_row_pack_and_gelu_backward(self):
        from student_mx import _rows, _pair, mixed_linear
        for k in (512, 2048):
            x = torch.randn(256, k, device='cuda', dtype=torch.bfloat16, requires_grad=True)
            layer = torch.nn.Linear(k, 512, device='cuda')
            for gelu in (False, True):
                a, saved = _rows(x, gelu)
                ref = torch.nn.functional.gelu(x) if gelu else x
                torch.testing.assert_close(saved, ref, atol=1e-4, rtol=0.01)
                for got, expected in zip(a, _pair(saved, transpose=False)[0], strict=True):
                    self.assertTrue(torch.equal(got.view(torch.uint8), expected.view(torch.uint8)))
                y = mixed_linear(x, layer, mx_dx=True, rows=True, gelu=gelu)
                z = mixed_linear(ref, layer, mx_dx=True)
                dy = torch.randn_like(y)
                params = (x, layer.weight, layer.bias)
                actual = torch.autograd.grad(y, params, dy)
                expected = torch.autograd.grad(z, params, dy)
                for got, target in zip((y, *actual), (z, *expected), strict=True):
                    relative = (got.float() - target.float()).norm() / target.float().norm()
                    self.assertLess(relative.item(), 0.005 if gelu else 1e-7)

    @unittest.skipUnless(os.getenv('ASTRA_CUBLASLT13'), 'requires isolated cuBLASLt 13')
    def test_lt_layouts(self):
        import student_lt
        from student_mx import mx_linear, _pair
        layer = torch.nn.Linear(512, 1536, device='cuda')
        x = torch.randn(256, 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(256, 1536, device='cuda', dtype=torch.bfloat16)
        def run(mode):
            y = mx_linear(x, layer, backend=mode)
            return y, *torch.autograd.grad(y, (x, layer.weight, layer.bias), dy)
        ref = run(None)
        for mode in ('mx-lt-tn', 'mx-lt', 'mx-lt-direct'):
            before = student_lt.counts()
            for a, b in zip(run(mode), ref, strict=True):
                err = (a.float() - b.float()).norm() / b.float().norm()
                self.assertLess(err.item(), 0.06 if mode == 'mx-lt-direct' else 0.002)
            after = student_lt.counts()
            self.assertEqual([after[k] - before[k] for k in ('TN', 'NN', 'NT')],
                             [3, 0, 0] if mode == 'mx-lt-tn' else [1, 1, 1])
        col = _pair(x, native=True, direct=True)[1]
        expected = _pair(x.T.contiguous(), transpose=False)[0]
        for a, b in zip((col[0].T, col[1]), expected, strict=True):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    @unittest.skipUnless(os.getenv('ASTRA_CUBLASLT13'), 'requires isolated cuBLASLt 13')
    def test_packed_and_mixed_gradients(self):
        import student_lt
        from student_mx import packed_ffn, mixed_linear, mx_linear
        a = torch.nn.Linear(1024, 4096, device='cuda')
        b = torch.nn.Linear(4096, 1024, device='cuda')
        x = torch.randn(2, 256, 1024, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        def evaluate(y):
            return y, *torch.autograd.grad(y, [x, *a.parameters(), *b.parameters()], dy)
        def mixed(native):
            y = mixed_linear(x, a, mx_dx=True, rows=True, native=native)
            return evaluate(mixed_linear(y, b, mx_dx=True, rows=True, gelu=True, native=native))
        def check(actual, ref, limit):
            for u, v in zip(actual, ref, strict=True):
                self.assertLess(((u.float() - v.float()).norm() / v.float().norm()).item(), limit)
        pre = mx_linear(x, a, backend='mx-lt')
        ref = evaluate(mx_linear(torch.nn.functional.gelu(pre, approximate='tanh'), b, backend='mx-lt'))
        before = student_lt.packed_calls()
        check(evaluate(packed_ffn(x, a, b)), ref, 0.04)
        self.assertEqual(student_lt.packed_calls(), before + 1)
        check(mixed(True), mixed(False), 0.01)

    def test_padded_widths(self):
        from student_kernels import residual_norm
        from student_mx import _pair
        for d in (768, 1280):
            norm = torch.nn.LayerNorm(d, device='cuda')
            x = torch.randn(256, d, device='cuda', requires_grad=True)
            delta = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
            r, y = residual_norm(x, delta, norm)
            ref = norm(x + delta).bfloat16()
            dy = torch.randn_like(y)
            params = (x, delta, norm.weight, norm.bias)
            for a, b in zip(torch.autograd.grad(y, params, dy), torch.autograd.grad(ref, params, dy)):
                self.assertLess(((a.float() - b.float()).norm() / b.float().norm()).item(), 0.002)
            packed = _pair(r, norm=(norm.weight, norm.bias, norm.eps))[0]
            self.assertLess(((decode(packed) - ref).norm() / ref.norm()).item(), 0.05)

    def test_partial_backward(self):
        from student_mx import mixed_linear
        layer = torch.nn.Linear(512, 2048, device='cuda')
        x = torch.randn(4, 128, 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(4, 128, 2048, device='cuda', dtype=torch.bfloat16)
        for use_dx in (False, True):
            y = mixed_linear(x, layer, mx_dx=use_dx)
            dx, dw, db = torch.autograd.grad(y, (x, layer.weight, layer.bias), dy)
            torch.testing.assert_close(dw, (dy.flatten(0, 1).T @ x.flatten(0, 1)).float())
            torch.testing.assert_close(db, dy.float().sum((0, 1)))
            ref = dy @ layer.weight.bfloat16()
            self.assertLess(((dx - ref).float().norm() / ref.float().norm()).item(), 0.06 if use_dx else 1e-6)
