"""Tests for P2: Rust 1-step battle previews, static entity priors, 256d x 6L EntityV2, and PPO CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from astrals import (
    ACTION_COUNTS,
    Batch,
    LEGEND_CAST_SCROLL,
    LEGEND_CAST_SUMMON,
    LEGEND_PREVIEW_DIM,
)
from entity_priors import (
    JOB_ROWS,
    SCROLL_ROWS,
    SUMMON_ROWS,
    UPGRADE_ROWS,
    build_entity_priors,
    load_entity_priors,
    save_entity_priors,
)
from entity_v2 import (
    DENSE_PREVIEW_DIM,
    EntityV2,
    EntityV2Config,
    EntityV2Policy,
    load_checkpoint as load_entity_v2_checkpoint,
    save_checkpoint as save_entity_v2_checkpoint,
)
import eval_legend_model
from fast_entity_v2 import FastEvalRunner, FastPPORunner
import train_legend_ppo as ppo
from train_offline import checkpoint_model, load_checkpoint, make_policy


class RustBattlePreviewTests(unittest.TestCase):
    def test_previews_deterministic_and_zero_rng_mutation(self):
        seeds = np.array([101, 202, 303, 404], dtype=np.uint64)
        with Batch(seeds, workers=2, scenario="legend-full-random") as plain, \
             Batch(seeds, workers=2, scenario="legend-full-random") as with_prev:
            obs_p, leg_p = plain.observe()
            obs_w, leg_w = with_prev.observe()
            self.assertTrue(np.array_equal(obs_p, obs_w))

            # Draft phase: previews must be all zeros and read-only.
            prev_draft = with_prev.battle_previews()
            self.assertEqual(prev_draft.shape, (4, ACTION_COUNTS["legend-full"], LEGEND_PREVIEW_DIM))
            self.assertEqual(prev_draft.dtype, np.int16)
            self.assertFalse(prev_draft.flags.writeable)
            self.assertTrue(np.all(prev_draft == 0))

            # Step 15 deterministic decisions, calling battle_previews twice per step on with_prev.
            for step in range(15):
                live = np.flatnonzero(leg_p.any(axis=1))
                if len(live) == 0:
                    break
                p1 = with_prev.battle_previews().copy()
                p2 = with_prev.battle_previews().copy()
                self.assertTrue(np.array_equal(p1, p2), f"non-deterministic preview at step {step}")

                actions = np.full(4, -1, dtype=np.int32)
                for s in live:
                    legal_s = np.flatnonzero(leg_p[s])
                    actions[s] = int(legal_s[step % len(legal_s)])

                obs_p, leg_p, res_p = plain.step(actions)
                obs_w, leg_w, res_w = with_prev.step(actions)
                self.assertTrue(np.array_equal(obs_p, obs_w), f"obs diverged at step {step}")
                self.assertTrue(np.array_equal(leg_p, leg_w), f"legal diverged at step {step}")
                self.assertTrue(np.array_equal(res_p, res_w), f"result diverged at step {step}")

    def test_previews_exact_unspent_costs_damage_and_active_mask(self):
        seeds = np.arange(500, 516, dtype=np.uint64)
        with Batch(seeds, workers=4, scenario="legend-full-random") as env:
            obs, leg = env.observe()
            # Pick captain leader for all 16 slots -> enter Battle 1.
            acts = np.array([int(np.flatnonzero(leg[i])[0]) for i in range(16)], dtype=np.int32)
            obs, leg, _ = env.step(acts)
            self.assertTrue(np.all(obs[:, 0] == 0))  # BATTLE

            prev = env.battle_previews().copy()
            # Action 0 (end_turn) must report 3 unspent living heroes at start of turn 1.
            self.assertTrue(np.all(prev[:, 0, 9] == 3))
            self.assertTrue(np.all(prev[:, 0, :9] == 0))

            found_scroll = False
            found_summon = False
            found_damage = False
            for s in range(16):
                for a in np.flatnonzero(leg[s]):
                    row = prev[s, a]
                    if a == 0:
                        self.assertEqual(int(row[8]), 0)
                        self.assertEqual(int(row[9]), 3)
                    elif a < 94:
                        self.assertEqual(int(row[8]), 0)
                        self.assertEqual(int(row[9]), 0)
                        if row[0] > 0 or row[2] > 0:
                            found_damage = True
                    elif LEGEND_CAST_SCROLL <= a < LEGEND_CAST_SUMMON:
                        self.assertEqual(int(row[8]), 2)
                        self.assertEqual(int(row[9]), 0)
                        found_scroll = True
                    elif a >= LEGEND_CAST_SUMMON:
                        self.assertEqual(int(row[8]), 1)
                        self.assertEqual(int(row[9]), 0)
                        found_summon = True
                # Illegal actions must stay zeroed.
                illegal = ~leg[s]
                self.assertTrue(np.all(prev[s, illegal] == 0))

            self.assertTrue(found_scroll, "expected at least one legal scroll action")
            self.assertTrue(found_summon, "expected at least one legal summon action")
            self.assertTrue(found_damage, "expected at least one damaging basic action")

            # Active mask zeroes inactive slots while matching active slots identically.
            active_mask = np.arange(16) % 2 == 0
            prev_masked = env.battle_previews(active_mask=active_mask).copy()
            self.assertTrue(np.array_equal(prev_masked[active_mask], prev[active_mask]))
            self.assertTrue(np.all(prev_masked[~active_mask] == 0))


class EntityPriorsTests(unittest.TestCase):
    def test_tables_shapes_finiteness_and_astral_minion_separation(self):
        priors = build_entity_priors()
        self.assertEqual(priors.job_prior.shape[0], JOB_ROWS)
        self.assertEqual(priors.upgrade_prior.shape[0], UPGRADE_ROWS)
        self.assertEqual(priors.scroll_prior.shape[0], SCROLL_ROWS)
        self.assertEqual(priors.summon_prior.shape[0], SUMMON_ROWS)

        for name in ("job_prior", "upgrade_prior", "scroll_prior", "summon_prior"):
            arr = getattr(priors, name)
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all(), f"{name} contains non-finite values")
            self.assertTrue(np.all(arr[0] == 0.0), f"{name} row 0 must be zero padding")
            # 100% non-zero entity coverage for rows 1..N-1
            self.assertTrue(
                np.all(np.abs(arr[1:]).sum(axis=1) > 0.0),
                f"{name} has an uncovered entity row",
            )

        # Verify strict 3-way disjoint separation: 12 heroes, 27 astrals, 8 minions.
        cls = priors.job_prior[1:, :3]
        self.assertTrue(np.all(cls.sum(axis=1) == 1.0))
        self.assertEqual(int(cls[:, 0].sum()), 12)
        self.assertEqual(int(cls[:, 1].sum()), 27)
        self.assertEqual(int(cls[:, 2].sum()), 8)
        # Heroes are 1..12, Astrals are 13..39 (25 enemies + Skeleton + Slime), Minions are 40..47.
        self.assertTrue(np.all(priors.job_prior[1:13, 0] == 1.0))
        self.assertTrue(np.all(priors.job_prior[13:40, 1] == 1.0))
        self.assertTrue(np.all(priors.job_prior[40:48, 2] == 1.0))

    def test_optional_text_priors_and_save_load(self):
        base = build_entity_priors()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_path = tmp_dir / "priors.npz"
            save_entity_priors(cache_path, base)
            reloaded = load_entity_priors(cache_path)
            for name in ("job_prior", "upgrade_prior", "scroll_prior", "summon_prior"):
                self.assertTrue(np.array_equal(getattr(base, name), getattr(reloaded, name)))

            text_path = tmp_dir / "text.npz"
            rng = np.random.default_rng(7)
            np.savez(
                text_path,
                upgrade_text=rng.standard_normal((UPGRADE_ROWS, 8)).astype(np.float32),
                scroll_text=rng.standard_normal((SCROLL_ROWS, 4)).astype(np.float32),
            )
            merged = build_entity_priors(text_prior_path=text_path)
            self.assertEqual(merged.job_dim, base.job_dim)
            self.assertEqual(merged.upgrade_dim, base.upgrade_dim + 8)
            self.assertEqual(merged.scroll_dim, base.scroll_dim + 4)
            self.assertEqual(merged.summon_dim, base.summon_dim)
            self.assertTrue(np.all(merged.upgrade_prior[0] == 0.0))
            self.assertTrue(np.all(merged.scroll_prior[0] == 0.0))


class EntityV2P2ParityTests(unittest.TestCase):
    def _sample_real_batch(self, count: int = 8):
        with Batch(np.arange(1000, 1000 + count, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
            obs, leg = env.observe()
            acts = np.full(count, -1, dtype=np.int32)
            # Half enter battle, half remain in draft.
            for i in range(count // 2):
                acts[i] = int(np.flatnonzero(leg[i])[0])
            obs, leg, _ = env.step(acts)
            prev = env.battle_previews().copy()
            return obs.copy(), leg.copy(), prev

    def test_256d_6l_priors_preview_parity_cpu_and_gpu(self):
        obs_np, leg_np, prev_np = self._sample_real_batch(8)
        torch.manual_seed(123)
        cfg = EntityV2Config(
            d_model=256,
            layers=6,
            heads=8,
            ffn_width=1024,
            use_entity_priors=True,
            preview_dim=DENSE_PREVIEW_DIM,
        )
        model = EntityV2Policy(cfg).eval()
        # Verify zero-init prior projections match no-prior model at init before perturbing.
        for name in ("job_prior_proj", "upgrade_prior_proj", "scroll_prior_proj", "summon_prior_proj"):
            self.assertTrue(torch.all(getattr(model, name).weight == 0.0))

        # Perturb prior projections so all prior branches are actively tested for parity.
        with torch.no_grad():
            for name in ("job_prior_proj", "upgrade_prior_proj", "scroll_prior_proj", "summon_prior_proj"):
                getattr(model, name).weight.normal_(0.0, 0.05)

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev in devices:
            m_dev = model.to(dev).eval()
            obs_t = torch.as_tensor(obs_np, dtype=torch.int16, device=dev)
            leg_t = torch.as_tensor(leg_np, dtype=torch.bool, device=dev)
            prev_t = torch.as_tensor(prev_np, dtype=torch.int16, device=dev)

            with torch.no_grad():
                out_fwd = m_dev(obs_t, leg_t, preview_dense=prev_t)["scores"]
                out_cs = m_dev.forward_compact(
                    obs_t, leg_t, sparse=True, canonical_board=True, preview_dense=prev_t
                )[0]
                out_cd = m_dev.forward_compact(
                    obs_t, leg_t, sparse=False, canonical_board=True, preview_dense=prev_t
                )[0]
                self.assertLess(float((out_fwd[leg_t] - out_cs[leg_t]).abs().max()), 1e-4)
                self.assertLess(float((out_fwd[leg_t] - out_cd[leg_t]).abs().max()), 1e-4)

                if dev == "cuda":
                    out_pk = m_dev.forward_packed(
                        obs_t, leg_t, cap_b=2048, cap_c=512, canonical_board=True, preview_dense=prev_t
                    )[0]
                    self.assertLess(float((out_fwd[leg_t] - out_pk[leg_t]).abs().max()), 1e-4)

                    # FastEvalRunner with preview_dim=10 must match argmax on FP32.
                    old_prec = None
                    import os
                    old_prec = os.environ.get("ASTRA_FAST_PRECISION")
                    os.environ["ASTRA_FAST_PRECISION"] = "fp32"
                    try:
                        eval_runner = FastEvalRunner(m_dev, max_batch=8, device="cuda")
                        fast_acts = eval_runner.greedy_actions(obs_np, leg_np, prev_np)
                        ref_acts = out_fwd.argmax(dim=1).cpu().numpy()
                        self.assertTrue(np.array_equal(fast_acts, ref_acts))
                    finally:
                        if old_prec is None:
                            os.environ.pop("ASTRA_FAST_PRECISION", None)
                        else:
                            os.environ["ASTRA_FAST_PRECISION"] = old_prec

        # Save/load checkpoint round-trip preserves priors & preview_dim.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "p2_entity_v2.pt"
            save_entity_v2_checkpoint(model.cpu(), ckpt_path)
            loaded, _ = load_entity_v2_checkpoint(ckpt_path)
            self.assertEqual(loaded.config.d_model, 256)
            self.assertEqual(loaded.config.layers, 6)
            self.assertEqual(loaded.config.heads, 8)
            self.assertTrue(loaded.config.use_entity_priors)
            self.assertEqual(loaded.config.preview_dim, DENSE_PREVIEW_DIM)

    def test_default_config_backward_compat_has_no_prior_params(self):
        m = EntityV2()
        self.assertFalse(m.config.use_entity_priors)
        self.assertEqual(m.config.preview_dim, 0)
        self.assertFalse(hasattr(m, "job_prior_proj"))
        self.assertEqual(tuple(m.preview_scale.shape), (5,))


class PPOP2IntegrationTests(unittest.TestCase):
    def test_eval_and_collect_fast_with_preview_and_priors(self):
        torch.manual_seed(5)
        adapter = make_policy(
            "entity_v2",
            dict(
                d_model=64,
                layers=2,
                heads=4,
                ffn_width=128,
                use_entity_priors=True,
                preview_dim=10,
            ),
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        adapter.to(device).eval()

        # Verify eval_legend_model automatically passes battle_previews.
        summary, rows = eval_legend_model.evaluate_campaigns(
            adapter,
            [9001, 9002, 9003, 9004],
            batch_size=4,
            workers=2,
            device=device,
            max_decisions=24,
            max_battle_actions=12,
        )
        self.assertEqual(summary["episodes"], 4)
        self.assertEqual(len(rows), 4)

        # Verify CPU collect + update and GPU FastPPORunner collect_fast + update_fast.
        ppo_model = ppo.PPOPolicy(adapter, dual_critic=True).to(device)
        args = type("Args", (), dict(
            workers=2,
            device=device,
            max_decisions=16,
            max_battle_actions=8,
            segment_steps=8,
            clear_reward=0.1,
            battle_timeout_as_defeat=True,
            battle_timeout_penalty=-1.0,
            xp_reward_scale=0.0005,
            xp_reward_cap=100.0,
            minibatch=8,
            lr=1e-4,
        ))()
        seeds = [9101, 9102, 9103, 9104]
        segs, stats = ppo.collect(ppo_model, seeds, args)
        self.assertGreater(stats["steps"], 0)
        self.assertGreater(stats["preview_calls"], 0)
        self.assertTrue(all(len(s.previews) == len(s.actions) for s in segs))

        opt = torch.optim.Adam(ppo_model.parameters(), lr=1e-4, eps=1e-5)
        upd = ppo.update(ppo_model, opt, segs, args, np.random.default_rng(1))
        self.assertTrue(np.isfinite(upd["policy_loss"]))
        self.assertTrue(np.isfinite(upd["value_mse"]))

        if torch.cuda.is_available():
            lr_t = torch.tensor(1e-4, dtype=torch.float32, device="cuda")
            opt_fast = torch.optim.Adam(ppo_model.parameters(), lr=lr_t, eps=1e-5, fused=True, capturable=True)
            runner = FastPPORunner(ppo_model, opt_fast, 4, 8, "cuda", lr_tensor=lr_t, base_lr=1e-4)
            self.assertEqual(runner.preview_dim, 10)
            with Batch(np.asarray(seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
                segs_f, stats_f, buf_obs, buf_leg = ppo.collect_fast(runner, env, seeds, args)
            self.assertGreater(stats_f["steps"], 0)
            self.assertGreater(stats_f["preview_calls"], 0)
            self.assertIsNotNone(runner._rollout_buf_prev)
            upd_f = ppo.update_fast(runner, segs_f, buf_obs, buf_leg, args, np.random.default_rng(2))
            self.assertTrue(np.isfinite(upd_f["policy_loss"]))
            self.assertTrue(np.isfinite(upd_f["value_mse"]))
            self.assertIsNotNone(runner._slab_prev)

            # Exact parity between collect() and collect_fast() under identical deterministic actions
            # with both entity priors and 10-dim previews active.
            import os
            old_prec = os.environ.get("ASTRA_FAST_PRECISION")
            os.environ["ASTRA_FAST_PRECISION"] = "fp32"
            try:
                det_adapter = make_policy(
                    "entity_v2",
                    dict(
                        d_model=64,
                        layers=2,
                        heads=4,
                        ffn_width=128,
                        use_entity_priors=True,
                        preview_dim=10,
                    ),
                )
                with torch.no_grad():
                    for pname in ("job_prior_proj", "upgrade_prior_proj", "scroll_prior_proj", "summon_prior_proj"):
                        getattr(det_adapter.backbone, pname).weight.normal_(0.0, 0.05)
                det_ppo = ppo.PPOPolicy(det_adapter, dual_critic=True).to("cuda").eval()
                det_args = type("Args", (), dict(
                    workers=2,
                    device="cuda",
                    max_decisions=16,
                    max_battle_actions=8,
                    segment_steps=8,
                    clear_reward=0.1,
                    battle_timeout_as_defeat=True,
                    battle_timeout_penalty=-1.0,
                    xp_reward_scale=0.0005,
                    xp_reward_cap=100.0,
                    minibatch=8,
                    lr=1e-4,
                ))()

                # Force deterministic argmax sampling by wrapping Categorical.sample on both paths,
                # or using a sharp-logit wrapper? Even simpler: mock runner uses det_ppo forward_packed
                # with argmax, and collect() uses a deterministic wrapper with sharp logits at argmax.
                class SharpModel(torch.nn.Module):
                    def __init__(self, inner):
                        super().__init__()
                        self.inner = inner
                        self.policy = inner.policy
                        self.dual_critic = inner.dual_critic
                    def forward(self, obs, legal, preview_dense=None):
                        logits, vals = self.inner(obs, legal, preview_dense=preview_dense)
                        best = logits.argmax(dim=1)
                        sharp = torch.full_like(logits, -1e9).masked_fill(~legal, -torch.inf)
                        sharp.scatter_(1, best.unsqueeze(1), 0.0)
                        return sharp, vals

                sharp = SharpModel(det_ppo)
                segs_c, stats_c = ppo.collect(sharp, seeds, det_args)

                class DetFastRunner:
                    def __init__(self, inner):
                        self.inner = inner
                        self.device = torch.device("cuda")
                        self.preview_dim = 10
                        self._rollout_buf_obs = None
                        self._rollout_buf_legal = None
                        self._rollout_buf_prev = None
                        self._last_preview_gpu = None
                    def ensure_rollout_buf(self, needed: int):
                        if self._rollout_buf_obs is None or self._rollout_buf_obs.shape[0] < needed:
                            cap = max(needed, 128)
                            self._rollout_buf_obs = torch.empty((cap, 448), dtype=torch.int16, device=self.device)
                            self._rollout_buf_legal = torch.empty((cap, 592), dtype=torch.bool, device=self.device)
                            self._rollout_buf_prev = torch.empty((cap, 592, 10), dtype=torch.int16, device=self.device)
                        return self._rollout_buf_obs, self._rollout_buf_legal
                    def sample_all(self, obs_np, legal_np, active_np, active_slots=None, preview_np=None):
                        obs_t = torch.as_tensor(obs_np, dtype=torch.int16, device=self.device)
                        leg_t = torch.as_tensor(legal_np, dtype=torch.bool, device=self.device)
                        prev_t = torch.as_tensor(preview_np, dtype=torch.int16, device=self.device)
                        self._last_preview_gpu = prev_t
                        with torch.no_grad():
                            logits, _, _, _, hidden, _, _ = self.inner.policy.backbone.forward_packed(
                                obs_t, leg_t, cap_b=2048, cap_c=512, canonical_board=True, preview_dense=prev_t
                            )
                            vals = self.inner.critic_value(obs_t, hidden.float())
                            acts = logits.argmax(dim=1).to(torch.int32)
                        return (
                            acts.cpu().numpy(),
                            np.zeros(len(obs_np), dtype=np.float32),
                            vals.float().cpu().numpy(),
                            obs_t,
                            leg_t,
                            False,
                        )
                    def value_batch(self, obs_np, legal_np):
                        obs_t = torch.as_tensor(obs_np, dtype=torch.int16, device=self.device)
                        leg_t = torch.as_tensor(legal_np, dtype=torch.bool, device=self.device)
                        with torch.no_grad():
                            _, vals = self.inner(obs_t, leg_t)
                        return vals.float().cpu().numpy()

                det_runner = DetFastRunner(det_ppo)
                with Batch(np.asarray(seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
                    segs_cf, stats_cf, b_obs, b_leg = ppo.collect_fast(det_runner, env, seeds, det_args)

                self.assertEqual(stats_c["steps"], stats_cf["steps"])
                self.assertEqual(stats_c["clears"], stats_cf["clears"])
                self.assertEqual(stats_c["battle_timeouts"], stats_cf["battle_timeouts"])
                self.assertAlmostEqual(stats_c["xp_reward_sum"], stats_cf["xp_reward_sum"], places=6)
                self.assertEqual(len(segs_c), len(segs_cf))
                for sc, sf in zip(segs_c, segs_cf):
                    self.assertEqual(sc.actions, sf.actions.tolist())
                    self.assertEqual(sc.boundary, sf.boundary)
                    np.testing.assert_allclose(sc.rewards, sf.rewards, atol=1e-6)
                    np.testing.assert_allclose(sc.values, sf.values, atol=1e-4)
                    # Also verify stored GPU previews match CPU previews bit-for-bit!
                    stored_prev = det_runner._rollout_buf_prev[sf.row_ids].cpu().numpy()
                    np.testing.assert_array_equal(np.asarray(sc.previews), stored_prev)
            finally:
                if old_prec is None:
                    os.environ.pop("ASTRA_FAST_PRECISION", None)
                else:
                    os.environ["ASTRA_FAST_PRECISION"] = old_prec

    def test_cli_init_fresh_and_save_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fresh_p2.pt"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "train_legend_ppo.py"),
                "--init-fresh",
                "--d-model", "64",
                "--layers", "2",
                "--heads", "4",
                "--ffn-width", "128",
                "--use-entity-priors",
                "--use-preview",
                "--dual-critic",
                "--dynamic-seeds",
                "--save-last",
                "--out", str(out),
                "--iterations", "1",
                "--batch-size", "4",
                "--minibatch", "4",
                "--workers", "2",
                "--threads", "2",
                "--device", "cpu",
                "--eval-every", "1",
                "--eval-episodes", "4",
                "--max-decisions", "16",
                "--max-battle-actions", "8",
                "--eval-max-battle-actions", "8",
                "--battle-timeout-as-defeat",
                "--xp-reward-scale", "0.0005",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            lines = [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)  # iter 0 + iter 1
            self.assertTrue(out.is_file())
            last_path = ppo.last_checkpoint_path(out)
            self.assertTrue(last_path.is_file())

            # Reload saved last checkpoint via train_offline.load_checkpoint + checkpoint_model.
            payload = load_checkpoint(last_path)
            self.assertEqual(payload["objective"], "ppo")
            self.assertTrue(payload["training"]["init_fresh"])
            self.assertEqual(payload["training"]["preview_dim"], 10)
            self.assertTrue(payload["training"]["use_entity_priors"])
            self.assertIn("ppo_optimizer", payload)
            self.assertTrue(payload["ppo_dual_critic"])
            reloaded = checkpoint_model(payload)
            self.assertEqual(reloaded.backbone.config.d_model, 64)
            self.assertEqual(reloaded.backbone.config.preview_dim, 10)
            self.assertTrue(reloaded.backbone.config.use_entity_priors)

    def test_cli_init_fresh_with_qwen4_text_priors_and_resume(self):
        repo_root = Path(__file__).resolve().parents[1]
        qwen_rel = "data/entity-qwen4-priors.npz"
        qwen_abs = repo_root / qwen_rel
        if not qwen_abs.is_file():
            self.skipTest(f"{qwen_abs} not present")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fresh_qwen4.pt"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "train_legend_ppo.py"),
                "--init-fresh",
                "--d-model", "64",
                "--layers", "2",
                "--heads", "4",
                "--ffn-width", "128",
                "--use-entity-priors",
                "--text-prior-path", qwen_rel,
                "--use-preview",
                "--dual-critic",
                "--dynamic-seeds",
                "--save-last",
                "--out", str(out),
                "--iterations", "1",
                "--batch-size", "4",
                "--minibatch", "4",
                "--workers", "2",
                "--threads", "2",
                "--device", "cpu",
                "--eval-every", "1",
                "--eval-episodes", "4",
                "--max-decisions", "16",
                "--max-battle-actions", "8",
                "--eval-max-battle-actions", "8",
                "--battle-timeout-as-defeat",
                "--xp-reward-scale", "0.0005",
            ]
            res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)
            lines = [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertTrue(out.is_file())
            last_path = ppo.last_checkpoint_path(out)
            self.assertTrue(last_path.is_file())

            for ckpt_p in (out, last_path):
                payload = load_checkpoint(ckpt_p)
                self.assertEqual(payload["objective"], "ppo")
                self.assertTrue(payload["training"]["init_fresh"])
                self.assertTrue(payload["training"]["use_entity_priors"])
                self.assertEqual(payload["training"]["text_prior_path"], qwen_rel)
                self.assertEqual(payload["training"]["preview_dim"], 10)
                self.assertIn("ppo_optimizer", payload)
                self.assertTrue(payload["ppo_dual_critic"])
                self.assertIn("ppo_battle_critic", payload)
                self.assertIn("ppo_outside_critic", payload)

                reloaded = checkpoint_model(payload)
                bb = reloaded.backbone
                self.assertEqual(tuple(bb.job_prior_table.shape), (48, 47))
                self.assertEqual(tuple(bb.scroll_prior_table.shape), (85, 78))
                self.assertEqual(tuple(bb.summon_prior_table.shape), (79, 87))
                self.assertEqual(tuple(bb.upgrade_prior_table.shape), (229, 124))
                self.assertEqual(bb.job_prior_proj.in_features, 47)
                self.assertEqual(bb.scroll_prior_proj.in_features, 78)
                self.assertEqual(bb.summon_prior_proj.in_features, 87)
                self.assertEqual(bb.upgrade_prior_proj.in_features, 124)

            # Resume from <out>.last.pt and verify optimizer + dual critic + text_prior_path restore cleanly.
            out_resume = Path(tmp) / "resumed_qwen4.pt"
            cmd_resume = [
                sys.executable,
                str(Path(__file__).resolve().parent / "train_legend_ppo.py"),
                "--init", str(last_path),
                "--dual-critic",
                "--dynamic-seeds",
                "--save-last",
                "--out", str(out_resume),
                "--iterations", "1",
                "--batch-size", "4",
                "--minibatch", "4",
                "--workers", "2",
                "--threads", "2",
                "--device", "cpu",
                "--eval-every", "1",
                "--eval-episodes", "4",
                "--max-decisions", "16",
                "--max-battle-actions", "8",
                "--eval-max-battle-actions", "8",
            ]
            subprocess.run(cmd_resume, cwd=repo_root, capture_output=True, text=True, check=True)
            res_payload = load_checkpoint(ppo.last_checkpoint_path(out_resume))
            self.assertTrue(res_payload["training"]["optimizer_restored"])
            self.assertEqual(res_payload["training"]["text_prior_path"], qwen_rel)
            self.assertTrue(res_payload["ppo_dual_critic"])
            reloaded_res = checkpoint_model(res_payload)
            self.assertEqual(tuple(reloaded_res.backbone.upgrade_prior_table.shape), (229, 124))

    def test_qwen4_256d_6l_parity_and_gradient_flow(self):
        repo_root = Path(__file__).resolve().parents[1]
        qwen_abs = repo_root / "data/entity-qwen4-priors.npz"
        if not qwen_abs.is_file():
            self.skipTest(f"{qwen_abs} not present")
        priors = build_entity_priors(text_prior_path=qwen_abs)
        self.assertEqual(priors.job_prior.shape, (48, 47))
        self.assertEqual(priors.scroll_prior.shape, (85, 78))
        self.assertEqual(priors.summon_prior.shape, (79, 87))
        self.assertEqual(priors.upgrade_prior.shape, (229, 124))
        for name in ("job_prior", "scroll_prior", "summon_prior", "upgrade_prior"):
            arr = getattr(priors, name)
            self.assertTrue(np.all(arr[0] == 0.0), f"{name} row 0 must be strictly zeros")
            self.assertTrue(np.isfinite(arr).all(), f"{name} must be finite")
            self.assertTrue(np.all(np.abs(arr[1:]).sum(axis=1) > 0.0), f"{name} rows 1..N must be non-zero")

        # Sample a batch with battle + camp/draft states containing upgrades/scrolls/summons/jobs.
        with Batch(np.arange(2000, 2008, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
            obs, leg = env.observe()
            acts = np.full(8, -1, dtype=np.int32)
            for i in range(6):
                acts[i] = int(np.flatnonzero(leg[i])[0])
            obs, leg, _ = env.step(acts)
            obs_np = obs.copy()
            leg_np = leg.copy()
            prev_np = env.battle_previews().copy()
        # Ensure at least one upgrade code is present in slot 0..1 so upgrade_prior_proj receives gradient.
        obs_np[0, 392:394] = [obs_np[0, 372], 1]

        torch.manual_seed(77)
        cfg = EntityV2Config(
            d_model=256,
            layers=6,
            heads=8,
            ffn_width=1024,
            use_entity_priors=True,
            preview_dim=DENSE_PREVIEW_DIM,
            text_prior_path=str(qwen_abs),
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = EntityV2Policy(cfg).to(device).eval()
        with torch.no_grad():
            for pname in ("job_prior_proj", "scroll_prior_proj", "summon_prior_proj", "upgrade_prior_proj"):
                getattr(model, pname).weight.normal_(0.0, 0.05)

        obs_t = torch.as_tensor(obs_np, dtype=torch.int16, device=device)
        leg_t = torch.as_tensor(leg_np, dtype=torch.bool, device=device)
        prev_t = torch.as_tensor(prev_np, dtype=torch.int16, device=device)

        with torch.no_grad():
            out_fwd = model(obs_t, leg_t, preview_dense=prev_t)["scores"]
            out_cs = model.forward_compact(obs_t, leg_t, sparse=True, canonical_board=True, preview_dense=prev_t)[0]
            out_cd = model.forward_compact(obs_t, leg_t, sparse=False, canonical_board=True, preview_dense=prev_t)[0]
            self.assertLess(float((out_fwd[leg_t] - out_cs[leg_t]).abs().max()), 1e-4)
            self.assertLess(float((out_fwd[leg_t] - out_cd[leg_t]).abs().max()), 1e-4)
            if device == "cuda":
                out_pk = model.forward_packed(
                    obs_t, leg_t, cap_b=2048, cap_c=512, canonical_board=True, preview_dense=prev_t
                )[0]
                self.assertLess(float((out_fwd[leg_t] - out_pk[leg_t]).abs().max()), 1e-4)

        # Verify gradient flow into all 4 prior projections AND preview weights.
        model.zero_grad(set_to_none=True)
        if device == "cuda":
            scores = model.forward_packed(
                obs_t, leg_t, cap_b=2048, cap_c=512, canonical_board=True, preview_dense=prev_t
            )[0]
        else:
            scores = model.forward_compact(
                obs_t, leg_t, sparse=True, canonical_board=True, preview_dense=prev_t
            )[0]
        loss = scores[leg_t].pow(2).mean()
        loss.backward()
        for pname in ("job_prior_proj", "scroll_prior_proj", "summon_prior_proj", "upgrade_prior_proj"):
            g = getattr(model, pname).weight.grad
            self.assertIsNotNone(g, f"{pname} received None grad")
            self.assertGreater(float(g.abs().sum()), 0.0, f"{pname} received zero grad")
        bw_grad = model.battle_candidate[0].weight.grad
        self.assertIsNotNone(bw_grad)
        prev_grad = bw_grad[:, -DENSE_PREVIEW_DIM:]
        self.assertGreater(float(prev_grad.abs().sum()), 0.0, "preview weights received zero grad")

    def test_eval_modes_with_preview_and_slab_regrowth(self):
        torch.manual_seed(11)
        adapter = make_policy(
            "entity_v2",
            dict(
                d_model=64,
                layers=2,
                heads=4,
                ffn_width=128,
                use_entity_priors=True,
                preview_dim=10,
            ),
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        adapter.to(device).eval()

        # Verify all 3 model-involved eval modes with staggered slot finishes (6 seeds, batch_size=4).
        for mode in ("model", "teacher-outside", "teacher-battle"):
            summary, rows = eval_legend_model.evaluate_campaigns(
                adapter,
                [9201, 9202, 9203, 9204, 9205, 9206],
                mode=mode,
                batch_size=4,
                workers=2,
                device=device,
                max_decisions=20,
                max_battle_actions=8,
            )
            self.assertEqual(summary["episodes"], 6, f"mode={mode}")
            self.assertEqual(len(rows), 6, f"mode={mode}")

        # Verify FastPPORunner ensure_slabs regrowth mid-training preserves optimizer state bit-for-bit
        # and cleanly regrows _slab_prev + recaptures CUDA Graph.
        if torch.cuda.is_available():
            ppo_model = ppo.PPOPolicy(adapter, dual_critic=True).to("cuda")
            lr_t = torch.tensor(1e-4, dtype=torch.float32, device="cuda")
            opt_fast = torch.optim.Adam(ppo_model.parameters(), lr=lr_t, eps=1e-5, fused=True, capturable=True)
            runner = FastPPORunner(ppo_model, opt_fast, 4, 8, "cuda", lr_tensor=lr_t, base_lr=1e-4)
            args = type("Args", (), dict(
                workers=2,
                device="cuda",
                max_decisions=16,
                max_battle_actions=8,
                segment_steps=8,
                clear_reward=0.1,
                battle_timeout_as_defeat=True,
                battle_timeout_penalty=-1.0,
                xp_reward_scale=0.0005,
                xp_reward_cap=100.0,
                minibatch=8,
                lr=1e-4,
            ))()
            seeds = [9301, 9302, 9303, 9304]
            with Batch(np.asarray(seeds, dtype=np.uint64), workers=2, scenario="legend-full-random") as env:
                segs, _, buf_obs, buf_leg = ppo.collect_fast(runner, env, seeds, args)
            upd1 = ppo.update_fast(runner, segs, buf_obs, buf_leg, args, np.random.default_rng(1))
            self.assertTrue(np.isfinite(upd1["policy_loss"]))
            old_cap = runner._slab_cap
            self.assertEqual(runner._slab_prev.shape[0], old_cap)

            # Snapshot optimizer state and weights BEFORE forcing slab regrowth + recapture.
            opt_snap = {
                p: {sk: sv.detach().clone() for sk, sv in st.items() if torch.is_tensor(sv)}
                for p, st in opt_fast.state.items()
            }
            w_snap = {k: v.detach().clone() for k, v in ppo_model.state_dict().items()}

            # Force mid-training slab regrowth (> old_cap).
            runner.ensure_slabs(old_cap + 1)
            self.assertGreater(runner._slab_cap, old_cap)
            self.assertEqual(runner._slab_obs.shape[0], runner._slab_cap)
            self.assertEqual(runner._slab_prev.shape[0], runner._slab_cap)
            self.assertEqual(len(runner._update_graph_cache), 0)

            # Populate row 0 and trigger graph recapture; verify weights & optimizer state preserved bit-for-bit!
            runner._slab_obs[0].copy_(buf_obs[0])
            runner._slab_legal[0].copy_(buf_leg[0])
            runner._slab_prev[0].copy_(runner._rollout_buf_prev[0])
            runner._slab_act[0] = 0
            runner._slab_lp[0] = -1.0
            runner._slab_adv[0] = 0.0
            runner._slab_ret[0] = 0.0
            entry = runner._get_update_graph(4096, 512)
            self.assertIsNotNone(entry["graph"])
            for k, v in ppo_model.state_dict().items():
                self.assertTrue(torch.equal(v, w_snap[k]), f"weight {k} mutated by recapture")
            for p, st in opt_fast.state.items():
                for sk, sv in st.items():
                    if torch.is_tensor(sv):
                        self.assertTrue(torch.equal(sv, opt_snap[p][sk]), f"opt state {sk} mutated by recapture")

            # Run a real update on the regrown slab!
            upd2 = ppo.update_fast(runner, segs, buf_obs, buf_leg, args, np.random.default_rng(2))
            self.assertTrue(np.isfinite(upd2["policy_loss"]))
            self.assertTrue(np.isfinite(upd2["value_mse"]))


if __name__ == "__main__":
    unittest.main()
