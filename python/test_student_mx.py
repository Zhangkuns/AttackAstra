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
