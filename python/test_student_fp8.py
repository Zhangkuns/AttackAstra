"""Numerics and CUDA graph replay for the isolated SM120 student linear."""

import unittest

import torch


def _run(x, layer, dy):
    from student_fp8 import fp8_linear

    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = fp8_linear(x, layer)
    return y.detach(), *torch.autograd.grad(y, (x, layer.weight, layer.bias), dy)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
                     'requires Blackwell SM120')
class StudentFP8Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.cuda.set_rng_state, torch.cuda.get_rng_state())
        torch.manual_seed(142)

    @torch.no_grad()
    def check_numerics(self, result, x, layer, dy):
        inputs = x.flatten(0, -2).float()
        grad = dy.flatten(0, -2).float()
        ref = (torch.nn.functional.linear(inputs, layer.weight, layer.bias).view_as(dy),
               (grad @ layer.weight).view_as(x), grad.T @ inputs, grad.sum(0))
        dtypes = (torch.bfloat16, x.dtype, torch.float32, torch.float32)
        for name, actual, expected, dtype in zip(('y', 'dx', 'dw', 'db'), result, ref, dtypes, strict=True):
            with self.subTest(tensor=name):
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.isfinite(actual).all().item())
                if name == 'db':
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                else:
                    error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)
                    self.assertLess(error.item(), 0.06)

    def test_encoder_projections(self):
        for k, n in ((512, 1536), (512, 512), (512, 2048), (2048, 512)):
            layer = torch.nn.Linear(k, n, device='cuda')
            for dtype in (torch.bfloat16, torch.float32):
                with self.subTest(k=k, n=n, dtype=dtype):
                    x = torch.randn(2, 64, k, dtype=dtype, device='cuda', requires_grad=True)
                    dy = torch.randn(2, 64, n, dtype=torch.bfloat16, device='cuda')
                    self.check_numerics(_run(x, layer, dy), x, layer, dy)

    def test_single_cast_transpose_with_outliers(self):
        from student_fp8 import _quantize

        for shape in ((64, 512), (48, 80), (512, 512), (1536, 512), (32768, 2048)):
            x = torch.randn(shape, device='cuda', dtype=torch.bfloat16) * 1e-5
            x[0, 0] = 1.
            x[-1, -1] = -1.
            q, qt, scale, db = _quantize(x, dbias=True)
            self.assertTrue(torch.equal(q.view(torch.uint8).T, qt.view(torch.uint8)))
            self.assertTrue(torch.isfinite(q.float()).all())
            torch.testing.assert_close(q.float()[0, 0] * scale, x.float()[0, 0])
            torch.testing.assert_close(db, x.float().sum(0))

    def test_zero_tensors(self):
        layer = torch.nn.Linear(512, 512, device='cuda')
        x = torch.zeros(64, 512, device='cuda', requires_grad=True)
        dy = torch.randn_like(x, dtype=torch.bfloat16)
        result = _run(x, layer, dy)
        self.check_numerics(result, x, layer, dy)
        torch.testing.assert_close(result[0], layer.bias.bfloat16().expand_as(x), rtol=0, atol=0)
        with torch.no_grad():
            x.normal_()
            layer.weight.zero_()
        self.check_numerics(_run(x, layer, dy), x, layer, dy)
        dy.zero_()
        self.check_numerics(_run(x, layer, dy), x, layer, dy)

    def test_graph_recomputes_scales(self):
        layer = torch.nn.Linear(512, 1536, device='cuda')
        x = torch.randn(1, 64, 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, 64, 1536, device='cuda', dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _run(x, layer, dy)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = _run(x, layer, dy)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        self.check_numerics(captured, x, layer, dy)
        first = captured[0].clone()
        with torch.no_grad():
            x.normal_(std=64.)
            dy.normal_(std=1e-5)
            layer.weight.mul_(8.)
            layer.bias.add_(0.5)
        graph.replay()
        self.assertFalse(torch.equal(first, captured[0]))
        self.check_numerics(captured, x, layer, dy)
        for replayed, eager in zip(captured, _run(x, layer, dy), strict=True):
            torch.testing.assert_close(replayed, eager, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
