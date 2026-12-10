"""Compatibility, gradient flow, and CUDA graph tests for the Inkling loop."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from astrals import Batch
from entity_v2 import DENSE_PREVIEW_DIM, EntityV2Config, LoopMessageBank
from fast_entity_v2 import FastEvalRunner, FastPPORunner
import train_legend_ppo as ppo
from train_offline import checkpoint_model, load_checkpoint, make_policy, save_checkpoint


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = Path(os.environ.get("ASTRA_LOOP_TEST_CHECKPOINT_DIR", ROOT / ".local/offline-training/p7-p2-ablation"))
TINY = dict(d_model=64, layers=6, heads=4, ffn_width=128)
LOOP = dict(loop_steps=3, loop_core_start=1, loop_core_end=5, loop_gate_rank=32,
            use_attn_res=True, attn_res_block_layers=2)
OPT_ARGS = SimpleNamespace(lr=3e-4, text_prior_lr_scale=0.2, text_prior_weight_decay=0.0)


def _sample_batch(count=8):
    """Include battle and draft rows with several legal actions each."""
    with Batch(np.arange(1000, 1000 + count, dtype=np.uint64), workers=2,
               scenario="legend-full-random") as env:
        _, legal = env.observe()
        actions = np.full(count, -1, dtype=np.int32)
        for row in range(count // 2):
            actions[row] = np.flatnonzero(legal[row])[0]
        obs, legal, _ = env.step(actions)
        return tuple(torch.from_numpy(x.copy()) for x in (obs, legal, env.battle_previews()))


class LoopAttnResTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_default_encoder_and_optimizer_are_exact(self):
        baseline = make_policy("entity_v2", TINY)
        torch.manual_seed(12)
        explicit = make_policy("entity_v2", dict(TINY, loop_steps=1, use_attn_res=False))
        self.assertEqual(list(baseline.state_dict()), list(explicit.state_dict()))
        self.assertFalse(explicit.backbone.loop_parameters())
        explicit.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual([n for n, _ in baseline.named_parameters()], [n for n, _ in explicit.named_parameters()])
        obs, legal, _ = _sample_batch()
        with torch.no_grad():
            for canonical in (False, True):
                x = baseline.backbone.forward_compact(obs, legal, canonical_board=canonical)
                y = explicit.backbone.forward_compact(obs, legal, canonical_board=canonical)
                for expected, actual in zip(x, y):
                    self.assertTrue(torch.equal(expected, actual))

                backbone = explicit.backbone
                parsed = backbone._parse_obs(obs.long(), None, None)
                tokens, mask = backbone._encode_tokens(parsed)
                expected_tokens = tokens
                if canonical:
                    shared_bias = backbone._canonical_bias_64(dtype=torch.float32)
                    for layer in backbone.encoder:
                        expected_tokens = layer(expected_tokens, None, mask, shared_bias=shared_bias)
                else:
                    bias = backbone._relative_bias(parsed, dtype=tokens.dtype).masked_fill(
                        ~mask[:, None, None, :], float("-inf")
                    )
                    for layer in backbone.encoder:
                        expected_tokens = layer(expected_tokens, bias)
                actual = backbone._encode(tokens, mask, parsed, canonical_board=canonical)
                self.assertTrue(torch.equal(backbone.ln_f(expected_tokens), actual))
        old_opt = ppo.build_ppo_optimizer(ppo.PPOPolicy(baseline), OPT_ARGS, use_fast=False)
        new_opt = ppo.build_ppo_optimizer(ppo.PPOPolicy(explicit), OPT_ARGS, use_fast=False)
        self.assertEqual(old_opt.state_dict(), new_opt.state_dict())

    def test_bank_math_and_partial_blocks(self):
        states = [torch.randn(2, 5, 16).bfloat16(), (3 * torch.randn(2, 5, 16)).bfloat16()]
        queries = torch.randn(4, 16, requires_grad=True)
        blocks = torch.stack(states, dim=-2).float()
        keys = blocks * torch.rsqrt(blocks.square().mean(-1, keepdim=True) + 1e-6)
        weights = torch.einsum("blkd,qd->blkq", keys, queries * 16 ** -0.5).softmax(dim=-2)
        for normalize in (False, True):
            bank = LoopMessageBank(states, normalize_values=normalize)
            values = keys if normalize else blocks
            reference = torch.einsum("blkq,blkd->blqd", weights, values)
            torch.testing.assert_close(bank.read(queries), reference)

        backbone = make_policy("entity_v2", dict(TINY, **LOOP) | dict(attn_res_block_layers=3)).backbone
        with patch.object(LoopMessageBank, "read", autospec=True, side_effect=LoopMessageBank.read) as read:
            backbone._run_encoder(torch.randn(2, 7, TINY["d_model"]), None, None)
        self.assertEqual(read.call_count, LOOP["loop_steps"] - 1)
        for invocation in read.call_args_list:
            self.assertEqual(invocation.args[0].blocks.shape[-2], 2)

    def test_config_validation(self):
        for settings in ({"loop_steps": 0}, {"loop_steps": 1.5}, {"use_attn_res": 1},
                         {"attn_res_block_layers": 0}, {"loop_steps": 3, "layers": 3},
                         {"loop_steps": 3, "loop_core_start": 5}, {"loop_gate_rank": 0},
                         {"attn_res_normalize_values": "false"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                EntityV2Config(**(TINY | settings))

    def _assert_nonzero_grad(self, param, name):
        self.assertIsNotNone(param.grad, name)
        self.assertTrue(torch.isfinite(param.grad).all().item(), name)
        self.assertGreater(param.grad.norm().item(), 0.0, name)

    def _check_warm_start(self, source, critic_kwargs=None):
        upgraded = ppo._upgrade_policy_to_loop(source, **LOOP)
        backbone = upgraded.backbone
        self.assertEqual(len(backbone.encoder), 6)
        controllers = (*backbone.loop_attn_controllers, *backbone.loop_mlp_controllers)
        self.assertEqual(len(controllers), 8)
        for ctrl in controllers:
            self.assertTrue(ctrl.down_weight.count_nonzero())
            self.assertFalse(ctrl.gain_weight.count_nonzero())
            self.assertFalse(ctrl.forget_weight.count_nonzero())
        flat = ppo.PPOPolicy(source, dual_critic=True, **(critic_kwargs or {})).cuda().eval()
        model = ppo.PPOPolicy(upgraded, dual_critic=True, **(critic_kwargs or {})).cuda().eval()
        if critic_kwargs is None:
            model.battle_critic.load_state_dict(flat.battle_critic.state_dict())
            model.outside_critic.load_state_dict(flat.outside_critic.state_dict())
        obs, legal, preview = (x.cuda() for x in _sample_batch())
        with torch.no_grad():
            flat_logits, flat_values = flat(obs, legal, preview_dense=preview)
            loop_logits, loop_values = model(obs, legal, preview_dense=preview)
        diff = (flat_logits[legal] - loop_logits[legal]).abs().max().item()
        self.assertLess(diff, 1e-6)
        self.assertTrue(torch.equal(flat_logits.argmax(-1), loop_logits.argmax(-1)))
        self.assertTrue(torch.equal(flat_values, loop_values))
        print(f"\nWarm start max_abs_diff={diff:.3g}, top-1 agreement 100%", flush=True)

        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            logits, values = model(obs, legal, preview_dense=preview)
            policy_loss = torch.nn.functional.cross_entropy(logits, flat_logits.argmax(-1))
            targets = torch.linspace(-1.0, 1.0, len(obs), device=values.device)
            (policy_loss + (values - targets).square().mean()).backward()
            for index, ctrl in enumerate(controllers):
                for name in ("gain_weight", "forget_weight") if step == 0 else ("down_weight",):
                    self._assert_nonzero_grad(getattr(ctrl, name), f"controller {index}.{name}")
            if step == 1:
                for queries in (backbone.cross_pass_attn_queries, backbone.cross_pass_mlp_queries):
                    self._assert_nonzero_grad(queries, "cross-pass queries")
                    self.assertTrue((queries.grad.norm(dim=-1) > 0).all())
                for index, layer in enumerate(backbone.encoder):
                    self._assert_nonzero_grad(layer.qkv.weight, f"encoder.{index}.qkv.weight")
            opt.step()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_synthetic_zero_shock_and_gradients(self):
        self._check_warm_start(make_policy("entity_v2", TINY))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_historical_checkpoint_zero_shock_and_gradients(self):
        path = HISTORICAL / "p2-struct-anneal-100m/best.pt"
        if not path.is_file():
            self.skipTest(f"historical checkpoint fixture absent at {path}")
        payload = load_checkpoint(path)
        source = checkpoint_model(payload)
        self.assertEqual(list(source.state_dict()), list(payload["model"]["state_dict"]))
        self.assertFalse(source.backbone.loop_parameters())
        spec = source.spec()
        spec["kwargs"].update(loop_steps=1, use_attn_res=False)
        explicit = ppo.adapter_from_spec(spec).eval()
        explicit.load_state_dict(source.state_dict(), strict=True)
        self.assertEqual(list(dict(source.named_parameters())), list(dict(explicit.named_parameters())))
        with torch.no_grad():
            obs, legal, preview = (x.cuda() for x in _sample_batch())
            flat_out = source.cuda().eval()(obs, legal, preview_dense=preview)
            explicit_out = explicit.cuda()(obs, legal, preview_dense=preview)
            self.assertTrue(torch.equal(flat_out.logits, explicit_out.logits))
            source.cpu()
        self._check_warm_start(source, dict(battle_critic_state=payload["ppo_battle_critic"],
                                           outside_critic_state=payload["ppo_outside_critic"]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_forward_parity_and_optimizer_replay(self):
        for precision in ("fp32", "bf16"):
            with self.subTest(precision=precision), patch.dict(os.environ, ASTRA_FAST_PRECISION=precision):
                self._check_cuda_paths(precision)

    def _check_cuda_paths(self, precision):
        source = make_policy("entity_v2", dict(TINY, preview_dim=DENSE_PREVIEW_DIM))
        model = ppo.PPOPolicy(ppo._upgrade_policy_to_loop(source, **LOOP), dual_critic=True).cuda().eval()
        backbone = model.policy.backbone
        with torch.no_grad():
            # Exercise the cross-pass path with a learned, nonzero signal.
            for controller in (*backbone.loop_attn_controllers, *backbone.loop_mlp_controllers):
                controller.gain_weight.normal_(std=0.02)
                controller.forget_weight.normal_(std=0.02)
        obs_cpu, legal_cpu, preview_cpu = _sample_batch(4)
        inputs_np = tuple(x.numpy() for x in (obs_cpu, legal_cpu, preview_cpu))
        obs, legal, preview = (x.cuda() for x in (obs_cpu, legal_cpu, preview_cpu))
        atol = 1e-4 if precision == "fp32" else 0.02
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
                dense = backbone(obs, legal, preview_dense=preview)
                compact = [backbone.forward_compact(obs, legal, sparse=sparse, canonical_board=True,
                                                    preview_dense=preview) for sparse in (True, False)]
                packed = backbone.forward_packed(obs, legal, cap_b=1024, cap_c=256, packed_bits=False,
                                                 canonical_board=True, preview_dense=preview)
            for out in (*compact, packed):
                for actual, key in zip(out, ("scores", "campaign_logit", "future_clear", "battle_logit")):
                    torch.testing.assert_close(actual, dense[key], atol=atol, rtol=0)
                torch.testing.assert_close(out[4], packed[4], atol=atol, rtol=0)
            expected_values = model.critic_value(obs, packed[4].float())
            expected_actions = dense["scores"].argmax(-1).cpu().numpy()
            expected_log_probs = packed[0].float().log_softmax(-1)

        evaluator = FastEvalRunner(model, max_batch=len(obs), device="cuda:0")
        for _ in range(2):
            np.testing.assert_array_equal(evaluator.greedy_actions(*inputs_np), expected_actions)
        self.assertIsInstance(evaluator._graphs[len(obs)]["graph"], torch.cuda.CUDAGraph)

        args = SimpleNamespace(**vars(OPT_ARGS), loop_lr_scale=5.0, device="cuda:0")
        opt = ppo.build_ppo_optimizer(model, args, use_fast=True)
        lr_tensors = [group["lr"] for group in opt.param_groups]
        self.assertEqual([group["lr_scale"] for group in opt.param_groups], [1.0, 5.0])
        self.assertEqual({id(p) for p in opt.param_groups[-1]["params"]},
                         {id(p) for p in backbone.loop_parameters()})
        runner = FastPPORunner(model, opt, len(obs), len(obs), args.device,
                               lr_tensor=lr_tensors[0], base_lr=args.lr, warmup_updates=2)
        for _ in range(2):
            actions, log_probs, values, _, _, _ = runner.sample_all(
                *inputs_np[:2], np.ones(len(obs), dtype=bool), preview_np=inputs_np[2])
            self.assertTrue(legal_cpu[torch.arange(len(obs)), actions].all())
            np.testing.assert_allclose(values, expected_values.cpu().numpy(), atol=atol, rtol=0)
            np.testing.assert_allclose(log_probs, expected_log_probs[torch.arange(len(obs)), actions].cpu().numpy(),
                                       atol=atol, rtol=0)
        self.assertIsInstance(runner._rollout_graph["graph"], torch.cuda.CUDAGraph)
        runner.ensure_slabs(len(obs))
        runner._slab_obs[:len(obs)].copy_(obs)
        runner._slab_legal[:len(obs)].copy_(legal)
        runner._slab_prev[:len(obs)].copy_(preview)
        runner._slab_act[:len(obs)].copy_(torch.from_numpy(actions))
        runner._slab_lp[:len(obs)].copy_(torch.from_numpy(log_probs))
        runner._slab_adv[:len(obs)].copy_(torch.linspace(-1.0, 1.0, len(obs)))
        runner._slab_ret[:len(obs)].fill_(0.3)
        rng = np.random.default_rng(41)
        before = {name: p.detach().clone() for name, p in backbone.named_parameters() if "cross_pass" in name}
        for step in range(2):
            metrics, _, updates = runner.run_ppo_update(len(obs), rng, epochs=1, kl_limit=ppo.KL_LIMIT)
            self.assertEqual(updates, 1)
            self.assertTrue(np.isfinite(metrics).all())
            for group, tensor in zip(opt.param_groups, lr_tensors):
                self.assertIs(group["lr"], tensor)
                expected = ppo.scheduled_lr(step, args.lr, 2) * group["lr_scale"]
                self.assertAlmostEqual(tensor.item(), expected, delta=1e-10)
        for name, param in backbone.named_parameters():
            if name in before:
                self.assertFalse(torch.equal(before[name], param), name)
        self.assertEqual(len(runner._update_graph_cache), 1)

    def test_cpu_cli_upgrade_and_reload(self):
        policy = make_policy("entity_v2", TINY)
        model = ppo.PPOPolicy(policy, dual_critic=True)
        with torch.no_grad():
            model.battle_critic.bias.fill_(0.7)
            model.outside_critic.bias.fill_(-0.7)
        optimizer = ppo.build_ppo_optimizer(model, OPT_ARGS, use_fast=False)
        with tempfile.TemporaryDirectory() as tmp:
            init, out = Path(tmp) / "flat.pt", Path(tmp) / "loop.pt"
            base = dict(format=ppo.CHECKPOINT_FORMAT, abi=ppo.ABI, contract=ppo.CONTRACT,
                        feature_schema=ppo.feature_schema(), model={"module": "entity_v2"})
            save_checkpoint(init, ppo._snapshot_ppo_payload(base, model, optimizer, {}, 0, {}, []))
            proc = subprocess.run([
                sys.executable, str(ROOT / "python/train_legend_ppo.py"),
                "--init", str(init), "--upgrade-init-to-loop", "--loop-steps", "3", "--use-attn-res",
                "--loop-lr-scale", "5.0", "--reset-optimizer", "--save-last", "--out", str(out), "--iterations", "1",
                "--device", "cpu", "--threads", "2", "--workers", "2", "--batch-size", "4",
                "--minibatch", "16", "--eval-episodes", "2", "--eval-every", "1",
                "--segment-steps", "8", "--max-decisions", "16", "--max-battle-actions", "8",
                "--eval-max-battle-actions", "8",
            ], cwd=ROOT, capture_output=True, text=True, timeout=120,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue(out.is_file())
            payload = load_checkpoint(ppo.last_checkpoint_path(out))
            config = checkpoint_model(payload).backbone.config
            for key, value in LOOP.items():
                self.assertEqual(payload["training"][key], value)
                self.assertEqual(getattr(config, key), value)
            self.assertFalse(payload["training"]["optimizer_restored"])
            self.assertEqual(payload["training"]["active_warmup_updates"], 100)
            self.assertEqual(payload["training"]["loop_lr_scale"], 5.0)
            self.assertTrue(payload["ppo_dual_critic"])
            self.assertAlmostEqual(payload["ppo_battle_critic"]["bias"].item(), 0.7, delta=0.01)
            self.assertAlmostEqual(payload["ppo_outside_critic"]["bias"].item(), -0.7, delta=0.01)
            metrics = payload["metrics"]["update"]
            self.assertGreater(metrics["optimizer_steps"], 0)
            self.assertTrue(all(n["max"] > 0 for n in metrics["loop_controller_norms"].values()))


if __name__ == "__main__":
    unittest.main()
