"""Offline target dispatch checks and on-device stochastic rounding tests."""

import unittest

import torch
import triton
import triton.language as tl

from student_sr import sr_cast


@triton.jit
def _cast(X, Y, Seed):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    offsets = rows[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = sr_cast(tl.load(X + offsets), offsets, tl.load(Seed))
    tl.static_assert(y.dtype == tl.float8e4nv)
    tl.store(Y + offsets, y)


class OfflineCompileTests(unittest.TestCase):
    def compile_ptx(self, arch):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        source = ASTSource(_cast, signature={'X': '*fp32', 'Y': '*fp8e4nv', 'Seed': '*u32'})
        kernel = triton.compile(source, target=GPUTarget('cuda', arch, 32))
        self.assertTrue(kernel.asm['cubin'])
        return kernel.asm['ptx']

    def test_sm120_software_cubin(self):
        self.assertNotIn('cvt.rs.', self.compile_ptx(120))

    def test_sm100_native_cubin(self):
        self.assertIn('cvt.rs.satfinite.e4m3x4.f32', self.compile_ptx(100))

    def test_sm103_native_cubin(self):
        self.assertIn('cvt.rs.satfinite.e4m3x4.f32', self.compile_ptx(103))


class StochasticCastTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (10, 0), (10, 3), (10, 7), (12, 0),
        ):
            self.skipTest('requires a supported Blackwell GPU')
        self.seed = torch.tensor(1234, device='cuda', dtype=torch.uint32)

    def cast(self, x):
        y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        _cast[(x.numel() // 1024,)](x, y, self.seed)
        return y

    def test_exact_values_and_byte_order(self):
        # All finite E4M3 bit patterns, including signed zeros and subnormals.
        bits = torch.arange(256, device='cuda').remainder(128).clamp_max(126)
        bits[128:] += 128
        x = bits.to(torch.uint8).view(torch.float8_e4m3fn).float().repeat(4)
        self.assertTrue(torch.equal(self.cast(x).view(torch.uint8), bits.byte().repeat(4)))

    def test_rounding_probabilities(self):
        # Include rounding to zero, subnormal -> normal, exponent carry and max.
        lo = torch.tensor([0., 7 / 512, 1., 1.875, 416.], device='cuda')
        hi = torch.tensor([1 / 512, 8 / 512, 1.125, 2., 448.], device='cuda')
        p = torch.tensor([0.25, 0.5, 0.75, 0.5], device='cuda')[:, None]
        sign = torch.tensor([1., -1., 1., -1.], device='cuda')[:, None]
        x = (sign * (lo + p * (hi - lo))).flatten().repeat(65536)
        y = self.cast(x).float().view(-1, 4, 5) * sign
        self.assertTrue(((y == lo) | (y == hi)).all().item())
        rates = (y == hi).float().mean(0)
        torch.testing.assert_close(rates, p.expand_as(rates), atol=0.01, rtol=0)
        self.assertFalse(torch.equal(y[:256], y[256:512]))

    def test_distinct_random_lanes(self):
        x = torch.full((65536, 4), 1.0625, device='cuda')
        decisions = (self.cast(x).float() > 1.).to(torch.int64)
        codes = (decisions << torch.arange(4, device='cuda')).sum(1)
        self.assertEqual(torch.unique(codes).numel(), 16)

    def test_graph_seed_replay(self):
        x = torch.full((32, 32), 1.0625, device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = self.cast(x).view(torch.uint8)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.cast(x).view(torch.uint8)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        self.assertTrue(torch.equal(out, eager))
        self.seed.fill_(5678)
        graph.replay()
        self.assertFalse(torch.equal(out, eager))
        self.assertTrue(torch.equal(out, self.cast(x).view(torch.uint8)))
        self.seed.fill_(1234)
        graph.replay()
        self.assertTrue(torch.equal(out, eager))


if __name__ == '__main__':
    unittest.main()
