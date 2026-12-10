"""CPU math, runtime path, and checkpoint tests for within-pass block attention."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from astrals import Batch
from entity_v2 import EntityV2, EntityV2Config, EntityV2Policy, _block_attn_res_source, _read_block_attn_res
import train_legend_ppo as ppo
from train_offline import checkpoint_model, load_checkpoint, make_policy, save_checkpoint


SMALL = dict(d_model=16, layers=5, heads=4, ffn_width=32)
QUERIES = ("attn_res_attn_queries", "attn_res_mlp_queries", "attn_res_output_query")


def _reference_read(sources, query, normalize_values):
    raw = torch.stack(sources, dim=-2).float()
    keys = raw / (raw.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    logits = torch.einsum("...kd,d->...k", keys, query.float()) / raw.shape[-1] ** 0.5
    return torch.einsum("...k,...kd->...d", logits.softmax(-1), keys if normalize_values else raw)


class ProbeLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention_update = torch.randn(1, 1, width)
        self.mlp_update = torch.randn(1, 1, width)

    def attn_delta(self, x, bias, key_mask, *, shared_bias):
        self.attention_call = (x, bias, key_mask, shared_bias)
        return self.attention_update.expand_as(x)

    def mlp_delta(self, x):
        self.mlp_call = x
        return self.mlp_update.expand_as(x)


def _sample_batch():
    with Batch(np.array([1000, 1001], dtype=np.uint64), workers=2,
               scenario="legend-full-random") as env:
        _, legal = env.observe()
        actions = np.array([np.flatnonzero(legal[0])[0], -1], dtype=np.int32)
        obs, legal, _ = env.step(actions)
        return tuple(torch.from_numpy(x.copy()) for x in (obs, legal, env.battle_previews()))


class BlockAttentionResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)

    def test_depth_read_fp32_and_output_cast(self):
        xs = [torch.randn(2, 4, 16).bfloat16() * scale for scale in (1, 7, 0.25)]
        xs[0][0, 0].zero_()
        for normalize in (False, True):
            sources = [_block_attn_res_source(x, normalize_values=normalize) for x in xs]
            for query in (torch.zeros(16), torch.randn(16)):
                reference = _reference_read(xs, query, normalize)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    actual = _read_block_attn_res(sources, query, torch.float32)
                    rounded = _read_block_attn_res(sources, query, torch.bfloat16)
                torch.testing.assert_close(actual, reference)
                self.assertEqual(rounded.dtype, torch.bfloat16)
                torch.testing.assert_close(rounded, actual.bfloat16(), atol=0, rtol=0)

    def test_boundaries_and_final_read(self):
        for layers, block_layers in ((1, 2), (5, 2), (5, 1), (5, 4)):
            with self.subTest(layers=layers, block_layers=block_layers):
                model = EntityV2(EntityV2Config(**(SMALL | dict(layers=layers)),
                                 use_attn_res=True, attn_res_block_layers=block_layers))
                model.encoder = nn.ModuleList(ProbeLayer(16) for _ in range(layers))
                x = torch.randn(1, 3, 16)
                bias, key_mask, shared_bias = torch.randn(1), torch.ones(1, 3, dtype=torch.bool), torch.randn(1)
                with torch.no_grad():
                    for name in QUERIES:
                        getattr(model, name).normal_()
                result = model._run_encoder(x, bias, key_mask, shared_bias=shared_bias)
                completed = [x]
                partial = None
                for i, layer in enumerate(model.encoder):
                    expected_attn = x if i == 0 else _reference_read(
                        [*completed, partial], model.attn_res_attn_queries[i - 1], True
                    )
                    actual_attn, *args = layer.attention_call
                    torch.testing.assert_close(actual_attn, expected_attn)
                    for actual, expected in zip(args, (bias, key_mask, shared_bias)):
                        self.assertIs(actual, expected)
                    if i % block_layers == 0:
                        if partial is not None:
                            completed.append(partial)
                        partial = layer.attention_update.expand_as(x)
                    else:
                        partial = partial + layer.attention_update
                    expected_mlp = _reference_read([*completed, partial], model.attn_res_mlp_queries[i], True)
                    torch.testing.assert_close(layer.mlp_call, expected_mlp)
                    partial = partial + layer.mlp_update
                expected = _reference_read([*completed, partial], model.attn_res_output_query, True)
                torch.testing.assert_close(result, expected)

    def test_zero_init_and_gradient_flow(self):
        model = EntityV2(EntityV2Config(**SMALL, use_attn_res=True))
        params = [getattr(model, name) for name in QUERIES]
        self.assertEqual([tuple(p.shape) for p in params], [(4, 16), (5, 16), (16,)])
        for p in params:
            self.assertEqual(p.dtype, torch.float32)
            self.assertEqual(torch.count_nonzero(p).item(), 0)
        self.assertEqual(model.loop_parameters(), [])
        x = torch.randn(2, 4, 16, requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y = model.ln_f(model._run_encoder(x, None, None))
        (y * torch.randn_like(y)).sum().backward()
        for p in [x, *params, *(layer.qkv.weight for layer in model.encoder),
                  *(layer.ffn[0].weight for layer in model.encoder)]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue((p.grad.norm(dim=-1) > 0).all())

    def test_legacy_flat_and_loop_dispatch(self):
        x = torch.randn(2, 4, 16)
        mask = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.bool)
        bias = torch.randn(4, 4, 4)
        flat = EntityV2(EntityV2Config(**SMALL))
        loop_settings = dict(use_attn_res=True, loop_steps=2, loop_core_start=1, loop_core_end=4)
        loop = EntityV2(EntityV2Config(**SMALL, **loop_settings))
        loop.upgrade_checkpoint_to_loop(flat.state_dict())
        for model in (flat, loop):
            for name in QUERIES:
                self.assertNotIn(name, model.state_dict())
            clone = EntityV2(EntityV2Config(**vars(model.config)))
            clone.load_state_dict(model.state_dict(), strict=True)
            actual = clone._run_encoder(x, None, mask, shared_bias=bias)
            expected = model._run_encoder(x, None, mask, shared_bias=bias)
            self.assertTrue(torch.equal(actual, expected))
            clone.config.loop_steps = 1
            x_expected = x
            for layer in model.encoder:
                x_expected = layer(x_expected, None, mask, shared_bias=bias)
            self.assertTrue(torch.equal(clone._run_encoder(x, None, mask, shared_bias=bias), x_expected))

    def test_ppo_checkpoint_round_trip(self):
        variant = dict(SMALL, loop_steps=1, use_attn_res=True, attn_res_block_layers=2,
                       use_entity_priors=True, preview_dim=10)
        model = ppo.PPOPolicy(make_policy("entity_v2", variant), dual_critic=True).eval()
        with torch.no_grad():
            for name in QUERIES:
                getattr(model.policy.backbone, name).uniform_(-0.5, 0.5)
            model.battle_critic.weight.normal_()
            model.outside_critic.weight.normal_()
        args = SimpleNamespace(lr=3e-4, text_prior_lr_scale=0.2, text_prior_weight_decay=0.0)
        optimizer = ppo.build_ppo_optimizer(model, args, use_fast=False)
        optimized_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
        self.assertTrue(all(id(getattr(model.policy.backbone, n)) in optimized_ids for n in QUERIES))
        base = dict(format=ppo.CHECKPOINT_FORMAT, abi=ppo.ABI, contract=ppo.CONTRACT,
                    feature_schema=ppo.feature_schema(), model={"module": "entity_v2"})
        with tempfile.TemporaryDirectory() as tmp:
            path = save_checkpoint(Path(tmp) / "model.pt", ppo._snapshot_ppo_payload(
                base, model, optimizer, {}, 0, {}, []
            ))
            payload = load_checkpoint(path)
        restored = ppo.PPOPolicy(checkpoint_model(payload), dual_critic=payload["ppo_dual_critic"],
                                 battle_critic_state=payload["ppo_battle_critic"],
                                 outside_critic_state=payload["ppo_outside_critic"]).eval()
        self.assertEqual(restored.policy.spec(), model.policy.spec())
        inputs = _sample_batch()
        with torch.no_grad():
            for actual, expected in zip(restored(*inputs), model(*inputs)):
                self.assertTrue(torch.equal(actual, expected))
        del payload["model"]["state_dict"][f"backbone.{QUERIES[-1]}"]
        with self.assertRaisesRegex(RuntimeError, QUERIES[-1]):
            checkpoint_model(payload)
        with self.assertRaisesRegex(ValueError, "requires a flat EntityV2 checkpoint"):
            ppo._upgrade_policy_to_loop(model.policy, loop_steps=2, use_attn_res=True, attn_res_block_layers=2)

    def test_cli_fresh_flags_reach_model_factory(self):
        class StopBeforeTraining(Exception):
            pass

        argv = ["train_legend_ppo.py", "--out", "unused.pt", "--init-fresh", "--loop-steps", "1",
                "--use-attn-res", "--attn-res-block-layers", "3", "--use-preview", "--use-entity-priors",
                "--threads", str(torch.get_num_threads())]
        with patch.object(sys, "argv", argv), patch.object(ppo, "make_policy", side_effect=StopBeforeTraining) as make:
            with self.assertRaises(StopBeforeTraining):
                ppo.main()
        name, kwargs = make.call_args.args
        self.assertEqual(name, "entity_v2")
        self.assertEqual(kwargs["loop_steps"], 1)
        self.assertEqual(kwargs["attn_res_block_layers"], 3)
        self.assertEqual(kwargs["preview_dim"], 10)
        self.assertTrue(kwargs["use_attn_res"])
        self.assertTrue(kwargs["use_entity_priors"])

    def test_packed_compact_and_dense_forward_parity(self):
        model = EntityV2Policy(EntityV2Config(**SMALL, use_attn_res=True, preview_dim=10)).eval()
        obs, legal, preview = _sample_batch()
        b_rows, b_actions = (legal & model._is_battle_action).nonzero(as_tuple=True)
        c_rows, c_actions = (legal & model._is_camp_action).nonzero(as_tuple=True)
        counters = torch.tensor([len(b_rows), len(c_rows)], dtype=torch.int32)
        choices = legal.any(dim=-1)
        packed_indices = (b_rows, b_actions, c_rows, c_actions, counters, choices)
        # CPU stand-in for the Triton packer. The encoder and scoring paths are real.
        with patch("entity_v2_triton.pack_legal_592", return_value=packed_indices), torch.no_grad():
            dense = model(obs, legal, preview_dense=preview)
            compact = model.forward_compact(obs, legal, canonical_board=True, preview_dense=preview)
            packed = model.forward_packed(obs, legal, cap_b=len(b_rows), cap_c=len(c_rows), preview_dense=preview)
        for a, b, key in zip(compact, packed, ("scores", "campaign_logit", "future_clear", "battle_logit")):
            torch.testing.assert_close(a, dense[key])
            torch.testing.assert_close(b, dense[key])
        torch.testing.assert_close(compact[4], packed[4])


if __name__ == "__main__":
    unittest.main()
