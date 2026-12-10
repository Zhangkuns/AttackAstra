"""Build the critic companion graph the Coach search needs.  **Track C owns this.**

Why this file exists
--------------------
Track B's policy export (``p2-struct-anneal-100m-policy-fp32.onnx``) carries the
BC auxiliary heads only -- ``campaign_logit``/``future_clear``/``battle_logit``.
Those are **win classifiers over the shared trunk**, not per-action values, and
they cannot substitute for a critic.  Measured on a real mid-battle position,
using the ``campaign`` head as the search leaf value collapsed the four root
means into a **0.004** band (~0.4%) versus **0.040** (~4%) from the real PPO dual
critic: every root action looked equally good, so the Coach ranking was noise
dressed up as a search result.

This is the trap for the next person: the head that looks closest in name
("battle_logit") is a battle *outcome* classifier, and a single global value
cannot rank actions at all.  The engine therefore refuses to run Coach when no
critic is available (``coach_unavailable``) rather than silently substituting
one of those heads.

The critic is two 1x256 linear heads stored beside the policy in the checkpoint,
applied to ``forward_compact``'s ``hidden`` output:

    battle  = Linear(hidden; w_b, b_b)
    outside = Linear(hidden; w_o, b_o)

Note: ``PPOPolicy.critic_value`` applies them straight to ``hidden`` -- there is
no ``value_trunk`` on that path.  Verified numerically both ways: inserting
``value_trunk`` first gives a max absolute difference of 1.227 against the torch
reference, applying the heads directly gives exactly 0.0.

Graph interface
---------------
    obs             int64   [batch, 448]     # observation only, see below
    battle_critic   float32 [batch]          # raw regression value, NOT squashed
    outside_critic  float32 [batch]

The graph deliberately takes ``obs`` **only**.  ``trunk`` derives from the global
token, which depends on the observation alone; the legal mask and the preview
feed only the per-action scores this graph discards.  Declaring them would let
the tracer prune them silently, leaving the module signature disagreeing with
the artifact.  Note this differs from Track B's policy graph, which takes
``obs`` (int32), ``legal_bits`` (uint8 [B,74] MSB-first) and ``preview``
(int16 [B,592,10]).  Both have a dynamic batch axis; neither output declares an
inferred dimension (both are ``[batch]``), so only the policy graph's ``logits``
dim 1 needs a runtime shape assertion.

The encoder is the same network as the policy export, so running both sessions on
one observation yields a consistent (logits, critics) pair.

Usage::

    PYTHONPATH=python .venv/bin/python python/export_tutor_critic.py \\
        --checkpoint .local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt \\
        --out .local/mod-tutor/p2-struct-anneal-100m-critic-fp32.onnx

The script exits non-zero if parity against the torch critic exceeds 1e-3.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

OBS_SIZE = 448
ACTION_COUNT = 592
PREVIEW_DIM = 10


class CriticGraph(torch.nn.Module):
    """``forward_compact`` trunk -> the two PPO critic heads, nothing else.

    The exported graph takes **``obs`` only**.  ``forward_compact`` computes
    ``trunk`` from the global token, which depends on the observation alone; the
    legal mask and the preview only affect the per-action scores, which this
    graph discards.  Declaring them anyway would let the tracer prune them
    silently and leave a mismatch between the module signature and the artifact,
    so the signature here is exactly the exported interface.
    """

    def __init__(self, backbone, battle_weight, battle_bias, outside_weight, outside_bias):
        super().__init__()
        self.backbone = backbone
        self.battle_weight = torch.nn.Parameter(battle_weight)
        self.battle_bias = torch.nn.Parameter(battle_bias)
        self.outside_weight = torch.nn.Parameter(outside_weight)
        self.outside_bias = torch.nn.Parameter(outside_bias)

    def forward(self, obs):
        # Any legal mask will do: the scores are thrown away, the trunk is not
        # affected by it.  A dense all-legal mask keeps the scoring path
        # branch-free and lets the tracer fold it away entirely.
        width = obs.shape[0]
        legal = torch.ones(width, ACTION_COUNT, dtype=torch.bool, device=obs.device)
        preview = torch.zeros(width, ACTION_COUNT, PREVIEW_DIM, dtype=torch.int16,
                              device=obs.device)
        _logits, _campaign, _future, _battle, hidden = self.backbone.forward_compact(
            obs, legal, sparse=True, preview_dense=preview
        )
        # No value_trunk, no sigmoid: the search wants the raw regression value,
        # and squashing it here would destroy the range it ranks actions on.
        battle = torch.nn.functional.linear(hidden, self.battle_weight, self.battle_bias)
        outside = torch.nn.functional.linear(hidden, self.outside_weight, self.outside_bias)
        return battle.squeeze(-1), outside.squeeze(-1)


def load_critic_graph(checkpoint: Path) -> CriticGraph:
    from train_offline import checkpoint_model, load_checkpoint

    payload = load_checkpoint(checkpoint)
    if "ppo_battle_critic" not in payload or "ppo_outside_critic" not in payload:
        raise SystemExit(
            f"{checkpoint}: no ppo_battle_critic/ppo_outside_critic tensors. A BC-only "
            "checkpoint has no critic; Coach cannot rank actions with it."
        )
    adapter = checkpoint_model(payload)
    graph = CriticGraph(
        adapter.backbone,
        payload["ppo_battle_critic"]["weight"].float(),
        payload["ppo_battle_critic"]["bias"].float(),
        payload["ppo_outside_critic"]["weight"].float(),
        payload["ppo_outside_critic"]["bias"].float(),
    )
    return graph.eval()


def verify(graph: CriticGraph, checkpoint: Path, rows: int = 32) -> dict:
    """Compare against ``TorchPolicyBackend.critic_values`` on real archive rows."""
    import tutor_engine as engine

    reference = engine.TorchPolicyBackend(checkpoint, threads=2)
    shard = REPO / (".local/offline-training/p7-p2-ablation/archive/exit-search-data-v1"
                    "/shard-00000.npz")
    data = np.load(shard, allow_pickle=False)
    offsets = data["preview_row_offsets"]
    worst = 0.0
    compared = 0
    for index in range(min(rows, len(data["action"]))):
        legal = np.unpackbits(data["legal_packed"][index], bitorder="big").astype(bool)
        if not legal.any():
            continue
        preview = np.zeros((ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)
        start, end = int(offsets[index]), int(offsets[index + 1])
        preview[data["preview_actions"][start:end].astype(np.int64)] = data["preview_vals"][start:end]
        obs = data["obs"][index].astype(np.int64)
        expected = reference.critic_values(obs, legal, preview)
        with torch.inference_mode():
            battle, outside = graph(torch.as_tensor(obs.reshape(1, -1), dtype=torch.long))
        worst = max(worst, abs(float(battle[0]) - expected[0]),
                    abs(float(outside[0]) - expected[1]))
        compared += 1
    return {"rows": compared, "max_abs_diff": worst}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--verify-rows", type=int, default=32)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    graph = load_critic_graph(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    obs = torch.zeros(2, OBS_SIZE, dtype=torch.long)
    torch.onnx.export(
        graph, (obs,), str(args.out),
        input_names=["obs"],
        output_names=["battle_critic", "outside_critic"],
        opset_version=args.opset,
        dynamic_axes={"obs": {0: "batch"},
                      "battle_critic": {0: "batch"}, "outside_critic": {0: "batch"}},
        dynamo=False,
    )
    size = os.path.getsize(args.out)
    print(f"wrote {args.out} ({size / 1e6:.2f} MB)")

    # Parity: the exported graph must reproduce the torch critic exactly.
    # Anything above 1e-3 would mean a wrong head wiring, which the search would
    # happily turn into confident-looking q values.
    report = verify(graph, args.checkpoint, args.verify_rows)
    print(f"parity vs torch critic on {report['rows']} rows: "
          f"max |diff| = {report['max_abs_diff']:.3e}")
    if report["max_abs_diff"] > 1e-3:
        raise SystemExit(f"critic parity gate failed: {report['max_abs_diff']:.3e} > 1e-3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
