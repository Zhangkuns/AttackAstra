import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.cuda.set_rng_state, torch.cuda.get_rng_state())
        torch.manual_seed(142)

    def test_residual_norm(self):
        from student_kernels import residual_norm
        norm = torch.nn.LayerNorm(512, device='cuda')
        with torch.no_grad():
            norm.weight.normal_()
            norm.bias.normal_()
        x = torch.randn(7, 64, 512, device='cuda', requires_grad=True)
        delta = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
        args = (x, delta, norm.weight, norm.bias)
        r, y = residual_norm(x, delta, norm)
        residual = x + delta
        expected = (residual, norm(residual).bfloat16())
        torch.testing.assert_close(r, expected[0], atol=0, rtol=0)
        torch.testing.assert_close(y, expected[1], atol=2e-5, rtol=.008)
        grads = torch.randn_like(r), torch.randn_like(y)
        actual = torch.autograd.grad((r, y), args, grads)
        ref = torch.autograd.grad(expected, args, grads)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, atol=5e-5, rtol=.008 if a.dtype == torch.bfloat16 else 2e-5)

    def test_gelu(self):
        from student_kernels import linear_gelu
        layer = torch.nn.Linear(512, 2048, device='cuda')
        x = torch.randn(3, 64, 512, device='cuda', requires_grad=True)
        args = (x, layer.weight, layer.bias)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = linear_gelu(x, layer)
            ref = torch.nn.functional.gelu(layer(x))
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        grad = torch.randn_like(y)
        for a, b in zip(torch.autograd.grad(y, args, grad), torch.autograd.grad(ref, args, grad), strict=True):
            self.assertLess(((a - b).norm() / b.norm()).item(), .002)

    def test_encoder_and_gradients(self):
        from entity_v2 import _EncoderLayer
        from student_kernels import student_encoder
        layers = torch.nn.ModuleList([_EncoderLayer(512, 16, 2048, 0.) for _ in range(3)]).cuda().eval()
        x = torch.randn(8, 64, 512, device='cuda', requires_grad=True)
        mask = torch.rand(8, 64, device='cuda') > .25
        bias = torch.randn(16, 64, 64, device='cuda', requires_grad=True)
        args = (x, bias, *layers.parameters())
        grad = torch.randn_like(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref = x
            for layer in layers:
                ref = layer(ref, None, mask, shared_bias=bias)
        expected = torch.autograd.grad(ref, args, grad)
        for norm, gelu in ((True, False), (False, True), (True, True)):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = student_encoder(layers, x, mask, bias, fused_norm=norm, fused_gelu=gelu)
            self.assertLess(((out - ref).norm() / ref.norm()).item(), .002)
            grads = torch.autograd.grad(out, args, grad)
            # Include small parameters (not just aggregate matrix error).
            for i, (a, b) in enumerate(zip(grads, expected, strict=True)):
                self.assertLess(((a-b).norm() / b.norm().clamp_min(.1)).item(), .05, (norm, gelu, i))
