"""Tutor backend: Intuition (policy) and Coach (search) over the frozen JSON contract.

This module is the Python reference implementation of ``docs/mod-tutor/CONTRACT.md``
section 2.  Track D's GDExtension mirrors this behaviour over the *same* JSON;
every object this engine returns has been validated by :mod:`tutor_contract`, so
schema drift between the two implementations is a failing test here rather than
a silent overlay bug in Godot.

Modes
-----
``TutorEngine.tutor_policy`` (Intuition)
    One policy forward.  Returns the top-3 legal actions with renormalised
    policy mass, the two auxiliary value heads, the measured latency, and
    ``truncated`` (true when fewer than three legal actions exist, i.e. the
    top-3 list is short for structural reasons, not because of a bug).

``TutorEngine.tutor_coach`` / ``tutor_blunder`` (Coach)
    Requires a simulator snapshot (Track A).  When ``tutor_snapshot_ok()`` is
    false the engine does **not** crash and does **not** fabricate ``visits`` or
    ``q``: it returns a policy-only object carrying ``"coach_unavailable": true``
    (see :func:`tutor_contract.coach_unavailable_result`).

Search provenance
-----------------
The Coach search is a vendored transcription of the pieces we need from
``swarm-search-dev-010aac06/python/legend_tree_search.py`` (read there, never
modified): ``public_key``, ``log_policy``, ``Node.select``, ``Root`` (halving
budget, world seeding, ``choose``), ``Reward.boundary`` and the per-lane loop of
``Advisor.simulate``.  Vendoring instead of importing is deliberate -- that
module imports ``astrals``, ``eval_legend_model`` and ``fast_entity_v2`` (Triton
optional) at import time, which would pull another worktree's ``sys.path`` and a
CUDA-oriented dependency chain into a CPU-only tutor.  The transcriptions are
line-for-line ports of the algorithm; the only structural change is that one
root is searched per call instead of a live batch of campaigns.

One value convention is forced by the contract: ``q`` must lie in ``[-1, 1]``
while a raw search mean is a campaign return (measured up to ~2.8 in the
archived 128-sim data).  The engine reports ``tanh(mean)`` -- monotone, sign
preserving, stated verbatim in ``value_note`` -- and keeps the raw means in the
optional ``debug`` dict for logs and tests, never in the JSON.

CPU only.  ``onnxruntime`` and ``torch`` are both configured for CPU execution;
nothing here touches CUDA.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

import tutor_contract as contract

__all__ = [
    "ACTION_COUNT",
    "LEGAL_BYTES",
    "OBS_SIZE",
    "PREVIEW_DIM",
    "EngineError",
    "InputError",
    "IllegalMaskError",
    "IllegalAction",
    "BackendError",
    "SearchConfig",
    "TutorConfig",
    "unpack_legal",
    "pack_legal",
    "softmax_legal",
    "PolicyBackend",
    "OnnxPolicyBackend",
    "TorchPolicyBackend",
    "SearchRoot",
    "SearchEdge",
    "SearchNode",
    "Simulation",
    "CampaignReward",
    "Simulator",
    "SimulatorBranch",
    "TutorEngine",
    "describe_action",
    "tutor_snapshot_ok",
    "snapshot_diagnostics",
]

OBS_SIZE = 448
ACTION_COUNT = 592
PREVIEW_DIM = 10
LEGAL_BYTES = ACTION_COUNT // 8
TOP_K = 3

# Phase codes, ``src/legend/campaign.rs`` / ``python/eval_legend_model.py``.
BATTLE, CAMP, VICTORY, DEFEAT, DRAFT = range(5)

# Native step status codes, ``astrals.Status``.
STATUS_OK, STATUS_SKIPPED, STATUS_ILLEGAL, STATUS_OVER = 0, 1, 2, 3


class EngineError(RuntimeError):
    """Base class for tutor engine failures."""


class InputError(EngineError):
    """A supplied observation, preview or mask cannot be used."""


class IllegalMaskError(InputError):
    """The legal mask is malformed or makes the decision meaningless."""


class BackendError(EngineError):
    """The policy artifact is missing or does not implement the required interface."""


# ---------------------------------------------------------------------------
# input validation


def unpack_legal(legal_bits: Any) -> np.ndarray:
    """Decode the 74-byte big-endian mask into 592 booleans.

    ``python/astrals.py`` produces this with ``numpy.packbits`` (big-endian bit
    order), so action ``a`` lives in byte ``a // 8`` at bit ``a % 8`` counted
    from the most significant bit.
    """
    raw = contract.decode_legal_bits(legal_bits)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return np.ascontiguousarray(bits[:ACTION_COUNT].astype(bool))


def pack_legal(legal: Any) -> bytes:
    """Inverse of :func:`unpack_legal` (592 booleans -> 74 bytes)."""
    array = np.asarray(legal, dtype=bool)
    if array.shape != (ACTION_COUNT,):
        raise IllegalMaskError(f"legal mask must have {ACTION_COUNT} entries, got {array.shape}")
    return np.packbits(array, bitorder="big").tobytes()


def _as_obs(obs: Any) -> np.ndarray:
    array = np.asarray(obs)
    if array.shape != (OBS_SIZE,):
        raise InputError(f"obs must have {OBS_SIZE} fields, got {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise InputError(f"obs must be integral, got {array.dtype}")
    return np.ascontiguousarray(array.astype(np.int64, copy=False))


def _as_preview(preview: Any) -> np.ndarray:
    array = np.asarray(preview)
    if array.size == 0:
        return np.zeros((ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)
    if array.shape != (ACTION_COUNT, PREVIEW_DIM):
        raise InputError(
            f"preview must be [{ACTION_COUNT}, {PREVIEW_DIM}] (flattened [592,10]), got {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.integer):
        raise InputError(f"preview must be integral, got {array.dtype}")
    return np.ascontiguousarray(array.astype(np.int16, copy=False))


def softmax_legal(logits: np.ndarray, legal: np.ndarray, top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Softmax over legal actions only, then take the top ``top_k``.

    Mass is renormalised after masking, so the reported three probabilities sum
    to one only when exactly three actions are legal (contract 2.1).
    """
    scores = np.asarray(logits, dtype=np.float64)
    if scores.shape != (ACTION_COUNT,):
        raise BackendError(f"policy returned {scores.shape} logits, expected ({ACTION_COUNT},)")
    if not legal.any():
        raise IllegalMaskError("no legal action to score")
    if not np.isfinite(scores[legal]).all():
        raise BackendError("policy produced a non-finite score for a legal action")
    masked = np.where(legal, scores, -np.inf)
    shifted = np.exp(masked - float(masked[legal].max()))
    total = float(shifted.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise BackendError("policy produced zero legal mass")
    probabilities = shifted / total
    order = np.flatnonzero(legal)
    ranked = order[np.argsort(-probabilities[order], kind="stable")][:top_k]
    return [(int(action), float(probabilities[action])) for action in ranked]


# ---------------------------------------------------------------------------
# policy backends


class PolicyBackend:
    """Interface every inference backend implements.

    ``forward`` returns ``(logits[592] float64, value_campaign, value_battle)``
    with both values already squashed into ``[0, 1]``.  Latency is measured by
    the engine, never the backend, so backend overhead stays visible.
    """

    name = "abstract"

    def forward(self, obs: np.ndarray, legal: np.ndarray,
                preview: np.ndarray) -> tuple[np.ndarray, float, float]:
        raise NotImplementedError

    def forward_many(self, obs: np.ndarray, legal: np.ndarray,
                     preview: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched ``(logits[B,592], campaign[B], battle[B])``.

        The default loops :meth:`forward`; backends that can batch override it.
        The search calls this once per round rather than once per lane, so an
        unbatched implementation pays a full session call per leaf and Coach
        becomes latency-bound (measured: 13.9 ms/lane -> 1.8 s at 128 sims).
        """
        rows = len(obs)
        logits = np.zeros((rows, ACTION_COUNT), dtype=np.float64)
        campaign = np.zeros(rows, dtype=np.float64)
        battle = np.zeros(rows, dtype=np.float64)
        for index in range(rows):
            logits[index], campaign[index], battle[index] = self.forward(
                obs[index], legal[index], preview[index]
            )
        return logits, campaign, battle

    def critic_many(self, obs: np.ndarray, legal: np.ndarray,
                    preview: np.ndarray) -> np.ndarray:
        """Batched ``[B, 2]`` critic values (``battle`` column 0, ``outside`` 1)."""
        values_fn = getattr(self, "critic_values", None)
        if values_fn is None:
            raise BackendError(
                f"backend {getattr(self, 'name', '?')!r} provides no critic values; "
                "Coach needs battle_critic and outside_critic to rank root actions"
            )
        values = np.zeros((len(obs), 2), dtype=np.float64)
        for index in range(len(obs)):
            values[index] = values_fn(obs[index], legal[index], preview[index])
        return values

    def close(self) -> None:  # pragma: no cover - trivial
        pass


_ONNX_LOGIT_NAMES = ("logits", "scores", "policy_logits", "action_logits")
#: Track B exports ``campaign_logit``/``battle_logit`` (raw logits) and
#: ``future_clear`` (already sigmoid-ed).  Only the first two map to contract 2.1.
_ONNX_CAMPAIGN_NAMES = ("value_campaign", "campaign_logit", "campaign", "campaign_prob")
_ONNX_BATTLE_NAMES = ("value_battle", "battle_logit", "battle", "battle_prob")
_ONNX_PREVIEW_NAMES = ("preview", "preview_dense")
#: Packed legal mask input (74 bytes, MSB-first) as exported by Track B, and the
#: bool [B, 592] spelling other graphs use.
_ONNX_PACKED_LEGAL_NAMES = ("legal_bits", "legal_packed", "legal")


class OnnxPolicyBackend(PolicyBackend):
    """ONNX Runtime backend over the fp32 graph exported by Track B.

    The artifact at ``.local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx``
    declares::

        obs         tensor(int32) [batch, 448]
        legal_bits  tensor(uint8) [batch, 74]     # packed, MSB-first
        preview     tensor(int16) [batch, 592, 10]
        logits            tensor(float) [batch, <inferred>]  # illegal == -inf
        campaign_logit    tensor(float) [batch]
        future_clear      tensor(float) [batch]              # already a probability
        battle_logit      tensor(float) [batch]

    Two details matter and are handled here rather than by the caller:

    * the mask goes in **packed** (74 bytes MSB-first, contract section 2), not as
      592 booleans -- the pack happens at this boundary;
    * ``logits`` dim 1 is an *inferred symbol*, not the literal 592, so the
      runtime shape is asserted after every call instead of trusting the
      declared one.

    ``campaign_logit``/``battle_logit`` are raw logits and are sigmoid-ed into
    the ``[0, 1]`` values contract 2.1 requires.  ``future_clear`` is exported
    already sigmoid-ed, so it is used only as a diagnostic: applying the sigmoid
    twice would silently squash it.
    """

    name = "onnx"

    def __init__(self, model_path: str | Path, *, threads: int = 4,
                 provider: str = "CPUExecutionProvider", critic_path: str | Path | None = None):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise BackendError("onnxruntime is not installed; cannot run the exported policy") from exc
        self._ort = ort
        self._provider = provider
        self._threads = max(1, int(threads))

        def session(path: Path):
            options = ort.SessionOptions()
            options.intra_op_num_threads = self._threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            try:
                built = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
            except Exception as exc:  # pragma: no cover - depends on the artifact
                raise BackendError(f"could not open ONNX graph {path}: {exc}") from exc
            if built.get_providers()[0] != provider:
                raise BackendError(
                    f"ONNX session fell back to {built.get_providers()[0]}; the tutor is CPU-only"
                )
            return built

        path = Path(model_path)
        if not path.is_file():
            raise BackendError(f"ONNX policy not found: {path}")
        self.session = session(path)
        self.inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = {item.name: item for item in self.session.get_outputs()}

        # Optional critic companion graph (see ``python/export_tutor_critic.py``).
        self.critic_session = None
        self.critic_inputs: dict[str, Any] = {}
        if critic_path is not None:
            critic_file = Path(critic_path)
            if not critic_file.is_file():
                raise BackendError(f"ONNX critic graph not found: {critic_file}")
            self.critic_session = session(critic_file)
            self.critic_inputs = {item.name: item for item in self.critic_session.get_inputs()}
            available = {item.name for item in self.critic_session.get_outputs()}
            for required in ("battle_critic", "outside_critic"):
                if required not in available:
                    hint = ""
                    if "logits" in available:
                        hint = " -- this looks like the POLICY graph, not a critic companion"
                    raise BackendError(
                        f"critic graph {critic_file} is missing {required!r}; it must expose "
                        f"'battle_critic' and 'outside_critic'. Exported: {sorted(available)}{hint}"
                    )
            # ``obs`` is the only input the feed can supply; anything else means
            # this is not a critic companion graph and would fail at the first
            # Coach press instead of here.
            unknown = set(self.critic_inputs) - {"obs"}
            if "obs" not in self.critic_inputs or unknown:
                raise BackendError(
                    f"critic graph {critic_file} has an unexpected input interface "
                    f"{sorted(self.critic_inputs)}; it must take 'obs' only (int64 [batch, 448])"
                )

        def pick(candidates: Iterable[str], what: str) -> str:
            for name in candidates:
                if name in outputs:
                    return name
            raise BackendError(
                f"ONNX policy is missing the {what} output; it must expose one of "
                f"{list(candidates)}. Exported outputs: {sorted(outputs)}"
            )

        self.logit_name = pick(_ONNX_LOGIT_NAMES, "action-logit")
        self.campaign_name = pick(_ONNX_CAMPAIGN_NAMES, "value_campaign")
        self.battle_name = pick(_ONNX_BATTLE_NAMES, "value_battle")
        # Coach needs the PPO dual critic.  Track B's current artifact exports the
        # *BC auxiliary* heads only, so the search accepts either explicit critic
        # outputs in this graph or a companion critic graph.
        self.critic_battle_name = next(
            (name for name in ("battle_critic", "q_battle") if name in outputs), None)
        self.critic_outside_name = next(
            (name for name in ("outside_critic", "q_outside") if name in outputs), None)
        self.preview_name = next((name for name in _ONNX_PREVIEW_NAMES if name in self.inputs), None)
        self.legal_name = next((name for name in _ONNX_PACKED_LEGAL_NAMES if name in self.inputs),
                               None)
        if "obs" not in self.inputs:
            raise BackendError(
                f"ONNX policy is missing the 'obs' input (int32 [B,448]). Exported inputs: "
                f"{sorted(self.inputs)}"
            )
        if self.legal_name is None:
            raise BackendError(
                f"ONNX policy is missing a legal-mask input; expected one of "
                f"{list(_ONNX_PACKED_LEGAL_NAMES)}. Exported inputs: {sorted(self.inputs)}"
            )
        self.legal_dtype = self.inputs[self.legal_name].type
        self.legal_is_packed = self.legal_name != "legal"
        self.obs_dtype = _numpy_for_onnx_type(self.inputs["obs"].type)

    def forward(self, obs: np.ndarray, legal: np.ndarray,
                preview: np.ndarray) -> tuple[np.ndarray, float, float]:
        feed = self._feed(obs, legal, preview)
        try:
            raw = self.session.run(None, feed)
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise BackendError(f"ONNX inference failed: {exc}") from exc
        named = dict(zip((output.name for output in self.session.get_outputs()), raw))
        logits = np.asarray(named[self.logit_name], dtype=np.float64)
        if logits.size != ACTION_COUNT or logits.ndim != 2 or logits.shape[0] != 1:
            # Track B declares dim 1 as an inferred symbol; assert the runtime
            # shape instead of trusting the declaration.
            raise BackendError(
                f"ONNX logits came back as {logits.shape}; expected (1, {ACTION_COUNT}). "
                "The exported batch or action dimension is wrong."
            )
        campaign = float(np.asarray(named[self.campaign_name], dtype=np.float64).reshape(-1)[0])
        battle = float(np.asarray(named[self.battle_name], dtype=np.float64).reshape(-1)[0])
        if self.campaign_name.endswith("_logit"):
            campaign = _sigmoid(campaign)
        if self.battle_name.endswith("_logit"):
            battle = _sigmoid(battle)
        return logits.reshape(ACTION_COUNT), campaign, battle

    def critic_values(self, obs: np.ndarray, legal: np.ndarray,
                      preview: np.ndarray) -> tuple[float, float]:
        """``(battle_critic, outside_critic)`` -- the search leaf value.

        Uses explicit critic outputs on the policy graph when present, otherwise
        the companion critic graph.  Raises :class:`BackendError` when neither is
        available: substituting a win classifier for a critic is not a neutral
        approximation (it flattens every root action to within ~0.4%), so Coach
        refuses rather than presenting noise as a search result.
        """
        if self.critic_session is not None:
            feed = self._critic_feed(obs, legal, preview)
            try:
                battle, outside = self.critic_session.run(
                    ["battle_critic", "outside_critic"], feed
                )
            except Exception as exc:  # pragma: no cover - runtime dependent
                raise BackendError(f"ONNX critic inference failed: {exc}") from exc
            return (float(np.asarray(battle, dtype=np.float64).reshape(-1)[0]),
                    float(np.asarray(outside, dtype=np.float64).reshape(-1)[0]))
        if self.critic_battle_name is None or self.critic_outside_name is None:
            raise BackendError(
                "the ONNX artifact exposes no critic outputs and no critic companion graph "
                "was configured; Coach needs 'battle_critic' and 'outside_critic'. The BC "
                "campaign/future/battle heads are win classifiers, not action values."
            )
        feed = self._feed(obs, legal, preview)
        try:
            battle, outside = self.session.run(
                [self.critic_battle_name, self.critic_outside_name], feed
            )
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise BackendError(f"ONNX critic inference failed: {exc}") from exc
        return (float(np.asarray(battle, dtype=np.float64).reshape(-1)[0]),
                float(np.asarray(outside, dtype=np.float64).reshape(-1)[0]))

    def _critic_feed(self, obs: np.ndarray, legal: np.ndarray, preview: np.ndarray) -> dict:
        """Feed the companion graph, honouring *its* declared input names/dtypes.

        The two graphs are exported separately and legitimately disagree on
        dtypes (Track B ships int32 obs; the critic companion is int64), so the
        dtype comes from the graph, never from the policy session.
        """
        values = {"obs": obs.reshape(1, OBS_SIZE), "preview": preview.reshape(
            1, ACTION_COUNT, PREVIEW_DIM)}
        feed = {}
        for name, spec in self.critic_inputs.items():
            if name in values:
                feed[name] = values[name].astype(_numpy_for_onnx_type(spec.type))
            elif name in _ONNX_PACKED_LEGAL_NAMES:
                feed[name] = np.frombuffer(pack_legal(legal), dtype=np.uint8).reshape(
                    1, LEGAL_BYTES)
            else:
                raise BackendError(f"critic graph has an unexpected input {name!r}")
        return feed

    def _feed(self, obs: np.ndarray, legal: np.ndarray, preview: np.ndarray) -> dict:
        return self._feed_batch(obs.reshape(1, -1), legal.reshape(1, -1),
                                preview.reshape(1, ACTION_COUNT, PREVIEW_DIM))

    def _feed_batch(self, obs: np.ndarray, legal: np.ndarray,
                    preview: np.ndarray) -> dict:
        """Batched feed for the policy graph (the batch axis is dynamic)."""
        rows = len(obs)
        feed = {"obs": obs.reshape(rows, OBS_SIZE).astype(self.obs_dtype)}
        if self.legal_is_packed:
            packed = np.stack([np.frombuffer(pack_legal(row), dtype=np.uint8)
                               for row in legal])
            feed[self.legal_name] = packed.reshape(rows, LEGAL_BYTES)
        else:
            feed[self.legal_name] = legal.reshape(rows, ACTION_COUNT).astype(bool)
        if self.preview_name is not None:
            feed[self.preview_name] = preview.reshape(
                rows, ACTION_COUNT, PREVIEW_DIM).astype(np.int16)
        return feed

    def forward_many(self, obs: np.ndarray, legal: np.ndarray,
                     preview: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One session call for a whole search round.

        This is what keeps Coach inside its latency budget: an unbatched loop
        pays a full encoder pass per leaf (measured 13.9 ms/lane, i.e. 1.8 s at
        128 sims) instead of one pass for the round.
        """
        rows = len(obs)
        if rows == 0:
            return np.zeros((0, ACTION_COUNT)), np.zeros(0), np.zeros(0)
        try:
            raw = self.session.run(None, self._feed_batch(obs, legal, preview))
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise BackendError(f"ONNX batch inference failed: {exc}") from exc
        named = dict(zip((output.name for output in self.session.get_outputs()), raw))
        logits = np.asarray(named[self.logit_name], dtype=np.float64)
        if logits.ndim != 2 or logits.shape != (rows, ACTION_COUNT):
            raise BackendError(
                f"ONNX batched logits came back as {logits.shape}; expected "
                f"({rows}, {ACTION_COUNT}). The exported batch or action dimension is wrong."
            )
        campaign = np.asarray(named[self.campaign_name], dtype=np.float64).reshape(rows)
        battle = np.asarray(named[self.battle_name], dtype=np.float64).reshape(rows)
        if self.campaign_name.endswith("_logit"):
            campaign = 1.0 / (1.0 + np.exp(-campaign))
        if self.battle_name.endswith("_logit"):
            battle = 1.0 / (1.0 + np.exp(-battle))
        return logits, campaign, battle

    def critic_many(self, obs: np.ndarray, legal: np.ndarray,
                    preview: np.ndarray) -> np.ndarray:
        """One session call for a whole round's ``[B, 2]`` critic values."""
        rows = len(obs)
        if rows == 0:
            return np.zeros((0, 2))
        if self.critic_session is not None:
            feed = self._critic_feed_batch(obs, legal, preview)
            session, battle_name, outside_name = (
                self.critic_session, "battle_critic", "outside_critic")
        elif self.critic_battle_name is not None and self.critic_outside_name is not None:
            feed = self._feed_batch(obs, legal, preview)
            session, battle_name, outside_name = (
                self.session, self.critic_battle_name, self.critic_outside_name)
        else:
            raise BackendError(
                "the ONNX artifact exposes no critic outputs and no critic companion graph "
                "was configured; Coach needs 'battle_critic' and 'outside_critic'."
            )
        try:
            battle, outside = session.run([battle_name, outside_name], feed)
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise BackendError(f"ONNX critic inference failed: {exc}") from exc
        return np.stack([np.asarray(battle, dtype=np.float64).reshape(rows),
                         np.asarray(outside, dtype=np.float64).reshape(rows)], axis=1)

    def _critic_feed_batch(self, obs: np.ndarray, legal: np.ndarray,
                           preview: np.ndarray) -> dict:
        rows = len(obs)
        values = {"obs": obs.reshape(rows, OBS_SIZE),
                  "preview": preview.reshape(rows, ACTION_COUNT, PREVIEW_DIM)}
        feed = {}
        for name, spec in self.critic_inputs.items():
            if name in values:
                feed[name] = values[name].astype(_numpy_for_onnx_type(spec.type))
            elif name in _ONNX_PACKED_LEGAL_NAMES:
                packed = np.stack([np.frombuffer(pack_legal(row), dtype=np.uint8)
                                   for row in legal])
                feed[name] = packed.reshape(rows, LEGAL_BYTES)
            else:
                raise BackendError(f"critic graph has an unexpected input {name!r}")
        return feed

    def future_clear(self, obs: np.ndarray, legal: np.ndarray, preview: np.ndarray) -> float | None:
        """The exported ``future_clear`` head, already a probability (diagnostic only)."""
        if "future_clear" not in {output.name for output in self.session.get_outputs()}:
            return None
        try:
            raw = self.session.run(["future_clear"], self._feed(obs, legal, preview))[0]
        except Exception:  # pragma: no cover - runtime dependent
            return None
        return float(np.asarray(raw, dtype=np.float64).reshape(-1)[0])


def _sigmoid(value: float) -> float:
    """Overflow-free logistic for an unbounded logit."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    scale = math.exp(value)
    return scale / (1.0 + scale)


def _numpy_for_onnx_type(type_name: str):
    """Map an ORT input type string (``tensor(int32)``) to a numpy dtype."""
    inner = type_name[len("tensor("):-1] if type_name.startswith("tensor(") else type_name
    mapping = {
        "int32": np.int32, "int64": np.int64, "uint8": np.uint8, "int16": np.int16,
        "float": np.float32, "float32": np.float32, "double": np.float64,
        "bool": np.bool_,
    }
    if inner not in mapping:
        raise BackendError(f"unsupported ONNX input type {type_name!r}; expected an integer/bool tensor")
    return mapping[inner]


class TorchPolicyBackend(PolicyBackend):
    """Development fallback that runs the raw ``best.pt`` checkpoint.

    This lets the engine, its tests and Track D's mock harness run before (and
    independently of) the ONNX export.  It is *not* the shipping path -- it
    loads torch and the checkpoint, so it cannot be the <=30 ms Intuition
    backend.  The JSON it produces has exactly the same shape as the ONNX path,
    which is the point: the contract is backend independent.
    """

    name = "torch"

    def __init__(self, checkpoint: str | Path, *, threads: int = 1):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise BackendError("torch is not installed; cannot use the checkpoint fallback") from exc
        path = Path(checkpoint)
        if not path.is_file():
            raise BackendError(f"checkpoint not found: {path}")
        torch.set_grad_enabled(False)
        torch.set_num_threads(max(1, int(threads)))
        try:
            from train_offline import checkpoint_model, load_checkpoint
        except ImportError as exc:
            raise BackendError(
                "the torch fallback needs python/ on sys.path (train_offline); set PYTHONPATH=python"
            ) from exc
        self._torch = torch
        payload = load_checkpoint(path)
        self.model = checkpoint_model(payload).eval()
        # The PPO critic heads live beside the adapter in the checkpoint.
        self._battle_w = payload["ppo_battle_critic"]["weight"].float()
        self._battle_b = payload["ppo_battle_critic"]["bias"].float()
        self._outside_w = payload["ppo_outside_critic"]["weight"].float()
        self._outside_b = payload["ppo_outside_critic"]["bias"].float()

    def _run(self, obs: np.ndarray, legal: np.ndarray, preview: np.ndarray):
        torch = self._torch
        rows = len(obs)
        obs_t = torch.as_tensor(obs.reshape(rows, OBS_SIZE), dtype=torch.long)
        legal_t = torch.as_tensor(legal.reshape(rows, ACTION_COUNT), dtype=torch.bool)
        preview_t = torch.as_tensor(preview.reshape(rows, ACTION_COUNT, PREVIEW_DIM),
                                    dtype=torch.int16)
        with torch.inference_mode():
            return self.model(obs_t, legal_t, preview_dense=preview_t)

    def forward_many(self, obs: np.ndarray, legal: np.ndarray,
                     preview: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = self._torch
        rows = len(obs)
        if rows == 0:
            return np.zeros((0, ACTION_COUNT)), np.zeros(0), np.zeros(0)
        out = self._run(obs, legal, preview)
        with torch.inference_mode():
            logits = out.logits.float().cpu().numpy().astype(np.float64).reshape(rows, ACTION_COUNT)
            campaign = torch.sigmoid(out.campaign_logit.float()).cpu().numpy().reshape(rows)
            battle = torch.sigmoid(out.battle_logit.float()).cpu().numpy().reshape(rows)
        return logits, campaign.astype(np.float64), battle.astype(np.float64)

    def critic_many(self, obs: np.ndarray, legal: np.ndarray,
                    preview: np.ndarray) -> np.ndarray:
        torch = self._torch
        rows = len(obs)
        out = self._run(obs, legal, preview)
        with torch.inference_mode():
            hidden = out.hidden.float()
            battle = torch.nn.functional.linear(hidden, self._battle_w, self._battle_b).reshape(-1)
            outside = torch.nn.functional.linear(hidden, self._outside_w,
                                                 self._outside_b).reshape(-1)
            return np.stack([battle.cpu().numpy(), outside.cpu().numpy()],
                            axis=1).astype(np.float64).reshape(rows, 2)

    def forward(self, obs: np.ndarray, legal: np.ndarray,
                preview: np.ndarray) -> tuple[np.ndarray, float, float]:
        torch = self._torch
        with torch.inference_mode():
            out = self._run(obs.reshape(1, -1), legal.reshape(1, -1),
                            preview.reshape(1, ACTION_COUNT, PREVIEW_DIM))
            logits = np.asarray(out.logits.float().cpu().numpy(), dtype=np.float64).reshape(ACTION_COUNT)
            campaign = float(torch.sigmoid(out.campaign_logit.float()).cpu().item())
            battle = float(torch.sigmoid(out.battle_logit.float()).cpu().item())
        return logits, campaign, battle

    def critic_values(self, obs: np.ndarray, legal: np.ndarray,
                      preview: np.ndarray) -> tuple[float, float]:
        """Raw ``(battle_critic, outside_critic)`` outputs -- the search leaf values."""
        torch = self._torch
        with torch.inference_mode():
            out = self._run(obs.reshape(1, -1), legal.reshape(1, -1),
                            preview.reshape(1, ACTION_COUNT, PREVIEW_DIM))
            hidden = out.hidden.float()
            battle = torch.nn.functional.linear(hidden, self._battle_w, self._battle_b).reshape(-1)
            outside = torch.nn.functional.linear(hidden, self._outside_w, self._outside_b).reshape(-1)
            return float(battle[0]), float(outside[0])


def _open_backend(config: "TutorConfig") -> PolicyBackend:
    """Pick a backend: explicit choice wins, otherwise infer from the suffix."""
    path = Path(config.model_path) if config.model_path else None
    choice = config.backend
    if choice == "auto":
        if path is None:
            raise BackendError("no model path configured")
        if path.suffix == ".onnx":
            choice = "onnx"
        elif path.suffix in (".pt", ".pth"):
            choice = "torch"
        else:
            raise BackendError(f"cannot infer a backend for {path}; pass backend='onnx' or 'torch'")
    if choice == "onnx":
        return OnnxPolicyBackend(path, threads=config.threads, critic_path=config.critic_path)
    if choice == "torch":
        return TorchPolicyBackend(path, threads=config.threads)
    if isinstance(choice, PolicyBackend):
        return choice
    if callable(choice):
        backend = choice()
        if not isinstance(backend, PolicyBackend):
            raise BackendError("injected backend factory must return a PolicyBackend")
        return backend
    raise BackendError(f"unknown backend {choice!r}")


# ---------------------------------------------------------------------------
# configuration


@dataclass
class SearchConfig:
    """Search parameters.  Defaults mirror the verified 128-sim teacher run."""

    sims: int = 32
    k: int = 4
    tau: float = 0.90
    min_visits: int = 4
    strength: float = 0.06
    leaf_critic: str = "battle"
    search_seed: int = 217
    max_battle_actions: int = 128
    max_decisions: int = 512

    def __post_init__(self) -> None:
        if self.sims < 0:
            raise EngineError("sims must be non-negative")
        if self.k < 2:
            raise EngineError("k must be at least 2")
        if not 0.0 <= self.tau <= 1.0:
            raise EngineError("tau must be in [0, 1]")
        if self.min_visits < 1:
            raise EngineError("min_visits must be positive")
        if not math.isfinite(self.strength) or self.strength <= 0:
            raise EngineError("strength must be finite and positive")
        if self.leaf_critic not in ("battle", "outside"):
            raise EngineError("leaf_critic must be 'battle' or 'outside'")
        if not 0 <= self.search_seed < 2**64:
            raise EngineError("search_seed must be a uint64")

    def replace(self, **changes: Any) -> "SearchConfig":
        return SearchConfig(**{**self.__dict__, **changes})


@dataclass
class TutorConfig:
    """Engine configuration.

    ``model_path`` is Track B's ONNX artifact; ``backend="onnx"`` is the
    shipping path and matches what the GDExtension loads.  ``backend="torch"``
    (or a ``.pt``/``.pth`` path) selects the checkpoint fallback for debugging;
    the JSON is identical either way, so the contract never depends on which one
    ran.  ``backend`` may also be a :class:`PolicyBackend` instance or a
    zero-argument factory returning one, which is how the tests inject a
    deterministic backend.

    ``critic_path`` is the optional critic companion graph
    (``python/export_tutor_critic.py``) that supplies the search's leaf value.
    Track B's policy export carries only BC win classifiers, which cannot rank
    actions, so Coach reports ``coach_unavailable`` without it.

    ``threads`` is the ONNX ``intra_op_num_threads`` count; Track B measured
    4 as the best CPU default (p95 6.97 ms at batch 1).

    ``snapshot_bridge`` is an optional object with ``restore(bytes) ->
    Simulator``; it lets the tests (and a future Track A wrapper) run the full
    Coach aggregation over a deterministic simulator.  When it is absent the
    engine asks :func:`tutor_snapshot_ok`, which is the real gate.
    """

    model_path: str | Path | None = None
    critic_path: str | Path | None = None
    threads: int = 4
    top_k: int = TOP_K
    backend: Any = "auto"
    search: SearchConfig = field(default_factory=SearchConfig)
    value_note: str = (
        "relative strength in [-1,1] from the frozen critics (tanh of the search mean); "
        "not a calibrated win rate"
    )
    reward_settings: Mapping[str, Any] = field(default_factory=dict)
    snapshot_bridge: Any = None

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= TOP_K:
            raise EngineError(f"top_k must be in [1, {TOP_K}]")
        if self.threads < 1:
            raise EngineError("threads must be positive")


# ---------------------------------------------------------------------------
# vendored search core (transcribed from legend_tree_search.py)


def public_key(obs: np.ndarray, legal: np.ndarray) -> bytes:
    """Exact state+mask identity, as in ``legend_tree_search.public_key``."""
    return obs.tobytes() + np.packbits(legal).tobytes()


def log_policy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax over a 1-D score vector."""
    shifted = np.asarray(logits, dtype=np.float64) - max(logits)
    return shifted - math.log(np.exp(shifted).sum())


@dataclass(slots=True)
class SearchEdge:
    visits: int = 0
    total: float = 0.0
    children: dict[bytes, "SearchNode"] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return self.total / self.visits


class SearchNode:
    """Interior node: candidate actions, log priors, mixed value, child edges."""

    def __init__(self, actions: np.ndarray, logits: np.ndarray, value: float):
        self.actions = actions
        self.log_prior = log_policy(logits)
        self.value = value
        self.edges: dict[int, SearchEdge] = {}

    def edge(self, index: int) -> SearchEdge:
        if index not in self.edges:
            self.edges[index] = SearchEdge()
        return self.edges[index]

    def select(self) -> tuple[int, SearchEdge]:
        """Gumbel MuZero allocation with mixed-value completion of unvisited Q."""
        visits = np.zeros(len(self.actions), dtype=np.int32)
        seen = tuple(self.edges.items())
        n = sum(edge.visits for _, edge in seen)
        mixed = (self.value + sum(edge.total for _, edge in seen)) / (1 + n)
        q = np.full(len(self.actions), mixed, dtype=np.float64)
        for index, edge in seen:
            if edge.visits:
                q[index], visits[index] = edge.mean, edge.visits
        spread = float(q.max() - q.min())
        if spread > 1e-12:
            q = (q - q.min()) / spread
        else:
            q.fill(0)
        scores = np.exp(log_policy(self.log_prior + q)) - visits / (1 + n)
        index = int(scores.argmax())
        return int(self.actions[index]), self.edge(index)


class SearchRoot:
    """One searched decision: top-``k`` actions, halving budget, world seeding."""

    def __init__(self, obs: np.ndarray, legal: np.ndarray, legal_logits: np.ndarray,
                 config: SearchConfig, battle_actions: int, decisions: int,
                 *, slot: int = 0, include: int | None = None):
        self.slot = int(slot)
        self.obs = np.array(obs, copy=True)
        self.legal = np.array(legal, copy=True)
        scores = np.asarray(legal_logits, dtype=np.float64)
        positions = np.flatnonzero(legal)
        # A root cannot hold more candidates than the budget can draw from: the
        # halving schedule spends at least one lane per round-1 candidate.
        size = max(1, min(config.k, max(config.sims, 1)))
        order = np.argsort(-scores, kind="stable")[:size]
        actions = positions[order]
        log_prior = log_policy(scores)[order]
        if include is not None and int(include) not in actions.tolist():
            # ``tutor_blunder`` must score an action outside the policy top-k.
            # It enters the root carrying its own prior, displacing the weakest
            # candidate when the root is already at capacity.
            forced = int(include)
            prior = log_policy(scores)[int(np.flatnonzero(positions == forced)[0])]
            if len(actions) >= size:
                actions = np.append(actions[:-1], np.asarray([forced], dtype=actions.dtype))
                log_prior = np.append(log_prior[:-1], prior)
            else:
                actions = np.append(actions, np.asarray([forced], dtype=actions.dtype))
                log_prior = np.append(log_prior, prior)
        self.actions = actions
        self.log_prior = log_prior
        self.edges = [SearchEdge() for _ in actions]
        self.candidates = list(range(len(actions)))
        self.budget = config.sims
        self.round = 0
        self.battle_actions = int(battle_actions)
        self.decisions = int(decisions)
        self.seed_material = (
            config.search_seed.to_bytes(8, "little")
            + self.decisions.to_bytes(8, "little")
            + public_key(obs, legal)
        )

    def world_seed(self, draw: int) -> int:
        encoded = self.round.to_bytes(4, "little") + draw.to_bytes(4, "little")
        digest = hashlib.blake2b(self.seed_material + encoded, digest_size=8).digest()
        return int.from_bytes(digest, "little")

    def draws(self) -> int:
        width = len(self.candidates)
        rounds_left = max(1, (width - 1).bit_length())
        return min(self.budget // width, max(1, self.budget // (width * rounds_left)))

    def score(self, index: int, strength: float) -> float:
        return float(self.log_prior[index] + self.edges[index].mean / strength)

    def halve(self, draws: int, strength: float) -> None:
        width = len(self.candidates)
        self.budget -= draws * width
        if width > 1:
            order = sorted(self.candidates, key=lambda i: (-self.score(i, strength), i))
            self.candidates = order[:(width + 1) // 2]
        self.round += 1

    def choose(self, config: SearchConfig) -> int:
        """Greedy pick under the KL-margin rule (``Root.choose``)."""
        if self.edges[0].visits < config.min_visits:
            return int(self.actions[0])
        eligible = [i for i, e in enumerate(self.edges) if e.visits >= config.min_visits]
        index = max(eligible, key=lambda i: (self.score(i, config.strength), -i))
        return int(self.actions[index])

    @property
    def simulations(self) -> int:
        """Total simulations spent: every lane credits each root edge once."""
        return int(sum(edge.visits for edge in self.edges))

    def ranked(self) -> list[dict[str, Any]]:
        """Every root action with visits (descending) and its contract ``q``."""
        rows = []
        for action, edge in zip(self.actions, self.edges):
            searched = edge.visits > 0
            rows.append(
                {
                    "action": int(action),
                    "visits": int(edge.visits),
                    "mean": float(edge.mean) if searched else None,
                    "q": tanh_clamp(edge.mean) if searched else None,
                }
            )
        rows.sort(key=lambda row: (-row["visits"], row["action"]))
        return rows

    def visit_share(self) -> dict[int, float]:
        total = max(1, self.simulations)
        return {int(action): edge.visits / total for action, edge in zip(self.actions, self.edges)}


def tanh_clamp(value: float) -> float:
    """Map an unbounded search mean into the contract's ``[-1, 1]`` band."""
    return float(math.tanh(float(value)))


@dataclass(slots=True)
class Simulation:
    """One simulated lane: the root action plus the interior edges it visits."""

    root: SearchRoot
    action: int
    edges: list[SearchEdge]
    steps: int = 0
    reward: float = 0.0

    def backup(self, value: float) -> None:
        # Searches stop at the first battle boundary, so nonzero rewards occur
        # only on the final edge.  With gamma=1 every path edge sees it.
        result = self.reward + value
        for edge in self.edges:
            edge.visits += 1
            edge.total += result


@dataclass(frozen=True)
class CampaignReward:
    """Battle-boundary reward, transcribed from ``legend_tree_search.Reward``."""

    clear: float = 0.1
    xp_scale: float = 0.0005
    xp_cap: float = 100.0
    timeout_as_defeat: bool = True
    timeout_penalty: float = -1.0

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, Any]) -> "CampaignReward":
        training = payload["training"]
        settings = training["settings"]
        if training.get("single_battle") or training.get("gamma") != 1:
            raise EngineError("search requires a gamma=1 campaign PPO checkpoint")
        return cls(float(settings["clear_reward"]), float(training["xp_reward_scale"]),
                   float(settings["xp_reward_cap"]), bool(training["battle_timeout_as_defeat"]),
                   float(training["battle_timeout_penalty"]))

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any]) -> "CampaignReward":
        defaults = cls()
        return cls(
            float(settings.get("clear_reward", defaults.clear)),
            float(settings.get("xp_reward_scale", defaults.xp_scale)),
            float(settings.get("xp_reward_cap", defaults.xp_cap)),
            bool(settings.get("battle_timeout_as_defeat", defaults.timeout_as_defeat)),
            float(settings.get("battle_timeout_penalty", defaults.timeout_penalty)),
        )

    def boundary(self, before: np.ndarray, after: np.ndarray, native_reward: float,
                 timeout: bool) -> float:
        clear_delta = int(cleared(after)) - int(cleared(before))
        xp = min(self.xp_cap, max(0, int(after[4]) - int(before[4]))) if clear_delta > 0 else 0
        return (float(native_reward) + self.clear * clear_delta + self.xp_scale * xp
                + (self.timeout_penalty if timeout and self.timeout_as_defeat else 0.0))


def cleared(obs_row: np.ndarray) -> int:
    """``eval_legend_model.cleared``: how many of the 12 battles are done."""
    phase, region, encounter = int(obs_row[0]), int(obs_row[1]), int(obs_row[2])
    return 12 if phase == VICTORY else min(12, region * 3 + encounter + (phase == CAMP))


class Simulator:
    """The simulator surface the search needs.

    Implemented for real by :class:`NativeSimulator` (Track A's bridge) and by
    the deterministic fake in ``test_tutor_engine.py``.  Keeping the search
    generic over this interface is what lets the Coach aggregation be tested
    without the native library.
    """

    def fork(self, lane_seeds: Sequence[int]) -> "SimulatorBranch":
        """Create a branch of this position, one row per world seed."""
        raise NotImplementedError


class SimulatorBranch:
    """A batched fork: ``step`` all rows, ``previews`` them, then discard."""

    def step(self, actions: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(obs, legal, result)`` with ``result[:, 3]`` a native status."""
        raise NotImplementedError

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def previews(self, rows: np.ndarray | None = None) -> np.ndarray | None:
        """Dense ``[len(rows), 592, 10]`` previews, or ``None`` if unsupported."""
        return None

    def close(self) -> None:  # pragma: no cover - trivial
        pass


def simulate_lanes(branch: SimulatorBranch, root: SearchRoot, lanes: Sequence[tuple[int, int]],
                   infer: Callable[[np.ndarray, np.ndarray, np.ndarray | None],
                                   tuple[np.ndarray, np.ndarray]],
                   config: SearchConfig, reward: CampaignReward) -> None:
    """Run one search round for ``lanes`` of ``(candidate index, world seed)``.

    Transcription of ``Advisor.simulate`` restricted to a single root: every
    lane takes its root action, walks interior nodes while the public state is
    known, and backs up the leaf value.
    """
    sims: dict[int, Simulation] = {
        lane: Simulation(root, int(root.actions[candidate]), [root.edges[candidate]])
        for lane, (candidate, _seed) in enumerate(lanes)
    }
    actions = np.full(len(lanes), -1, dtype=np.int32)
    while sims:
        actions.fill(-1)
        for lane, sim in sims.items():
            actions[lane] = sim.action
        obs, legal, result = branch.step(actions)
        leaves: dict[int, tuple[bytes | None, np.ndarray]] = {}
        for lane, sim in list(sims.items()):
            if int(result[lane, 3]) != STATUS_OK:
                raise EngineError(f"illegal search action {sim.action}")
            sim.steps += 1
            phase = int(obs[lane, 0])
            timeout = not result[lane, 1] and (
                bool(result[lane, 2])
                or (phase == BATTLE and root.battle_actions + sim.steps >= config.max_battle_actions)
            )
            campaign_limit = root.decisions + sim.steps >= config.max_decisions
            terminal = bool(result[lane, 1]) or (timeout and reward.timeout_as_defeat)
            if terminal or phase != BATTLE or timeout:
                sim.reward = reward.boundary(root.obs, obs[lane], result[lane, 0], timeout)
            if terminal:
                sim.backup(0.0)
                del sims[lane]
                continue
            candidates = np.flatnonzero(legal[lane])
            if not len(candidates):
                raise EngineError("nonterminal search state has no legal action")
            if phase == CAMP or timeout or campaign_limit:
                leaves[lane] = (None, candidates)
            elif len(candidates) == 1:
                sim.action = int(candidates[0])
            else:
                key = public_key(obs[lane], legal[lane])
                node = sim.edges[-1].children.get(key)
                if node is None:
                    leaves[lane] = (key, candidates)
                else:
                    sim.action, edge = node.select()
                    sim.edges.append(edge)
        if not leaves:
            continue
        rows = np.fromiter(leaves, dtype=np.intp)
        preview = branch.previews(rows)
        logits, values = infer(obs[rows], legal[rows], preview)
        for offset, lane in enumerate(rows):
            lane = int(lane)
            sim = sims.pop(lane)
            key, candidates = leaves[lane]
            # The battle head learns full campaign returns on battle rows; camp
            # boundaries always use the outside head's trained phase.
            head = int(obs[lane, 0] != BATTLE or config.leaf_critic == "outside")
            value = float(values[offset, head])
            if key is not None:
                sim.edges[-1].children[key] = SearchNode(candidates, logits[offset, candidates], value)
            sim.backup(value)


def run_search(factory: Callable[[Sequence[int]], SimulatorBranch], root: SearchRoot,
               infer: Callable[[np.ndarray, np.ndarray, np.ndarray | None],
                               tuple[np.ndarray, np.ndarray]],
               config: SearchConfig, reward: CampaignReward, *, max_rounds: int = 512) -> SearchRoot:
    """Drive the halving-budget schedule of ``Root`` until ``budget == 0``.

    One branch per *round*, not per draw: every lane of the round (all candidate
    actions x all draws) is forked into a single batched simulator and evaluated
    with one batched network call.  That is what keeps Coach in budget -- the
    algorithm is the same as ``Advisor``'s lane batching, which also simulates
    every lane of a round together.
    """
    if config.sims <= 0:
        return root
    rounds = 0
    while root.budget > 0:
        draws = root.draws()
        lanes = [(candidate, root.world_seed(draw))
                 for draw in range(draws) for candidate in root.candidates]
        branch = factory([seed for _candidate, seed in lanes])
        try:
            simulate_lanes(branch, root, lanes, infer, config, reward)
        finally:
            branch.close()
        root.halve(draws, config.strength)
        rounds += 1
        if rounds > max_rounds:
            raise EngineError("search did not converge: the halving schedule never spent its budget")
    return root


# ---------------------------------------------------------------------------
# snapshot bridge (Track A)


def _astrals_library():
    """The loaded ``libastrals_sim`` CDLL plus its path, or ``(None, None)``."""
    try:
        import astrals  # local import: never required for Intuition
    except Exception:  # pragma: no cover - in-repo astrals is always importable
        return None, None
    try:
        lib = astrals._library(False, False, "legend-full-random")  # type: ignore[attr-defined]
    except Exception:
        return None, None
    return lib, getattr(lib, "_name", None)


def _has_symbol(lib, name: str) -> bool:
    """True when the CDLL exports ``name``.

    ``hasattr`` on a CDLL only sees attributes the binding code assigned
    explicitly, so it reports False for a symbol that is exported but unbound --
    which is exactly how ``astrals_legend_fork_battles`` first appeared.
    ``dlsym`` (``lib[name]``) is the authoritative test, and it is the *only*
    test used here so the gate can never disagree with itself.
    """
    try:
        return bool(lib[name])
    except (AttributeError, OSError):
        return False


#: Everything the Coach path needs from ABI v8.  ``observe``/``step``/``destroy``
#: are ordinary v7 batch symbols that ``astrals._library`` binds as attributes
#: rather than leaving to ``dlsym``, so they are checked separately by
#: :func:`_simulator_backed` and not listed here.
_REQUIRED_SYMBOLS = (
    "astrals_v8_legend_snapshot",
    "astrals_v8_legend_restore",
    "astrals_legend_fork_battles",
)


def _last_error(lib) -> int:
    """Track A's ``astrals_v8_legend_last_error`` code, or 0 when absent."""
    try:
        return int(lib["astrals_v8_legend_last_error"]())
    except (AttributeError, OSError, TypeError):  # pragma: no cover - older build
        return 0


def snapshot_diagnostics() -> dict:
    """Report which native symbols the Coach path needs and which exist.

    ``tutor_snapshot_ok()`` is exactly ``available``.  The dict is explicit so
    the overlay and the tests can say *why* Coach is unavailable instead of
    guessing.
    """
    needed = _REQUIRED_SYMBOLS
    lib, path = _astrals_library()
    present = {name: False for name in needed}
    if lib is not None:
        present = {name: _has_symbol(lib, name) for name in needed}
        # The batch entry points are bound as attributes by astrals._library, so
        # they are present exactly when the attribute is callable.
        present.update({
            name: callable(getattr(lib, name, None))
            for name in ("observe", "step", "destroy")
        })
    available = all(present.values())
    return {
        "library": path,
        "symbols": present,
        "available": available,
        "missing": sorted(name for name, ok in present.items() if not ok),
        "reason": (
            "snapshot bridge ready"
            if available
            else "the loaded libastrals_sim is missing "
                 f"{sorted(name for name, ok in present.items() if not ok)}; "
                 "Coach degrades to a policy-only result. Track A's ABI v8 lives in "
                 "src/ffi/snapshot.rs and builds into target/snapshot-a/release."
        ),
    }


def tutor_snapshot_ok() -> bool:
    """True when the loaded simulator can snapshot, restore and fork a battle."""
    return bool(snapshot_diagnostics()["available"])


class NativeSimulator(Simulator):
    """Real simulator over Track A's ABI v8 (``src/ffi/snapshot.rs``).

    Symbols used, all resolved through ``dlsym`` so an unbound-but-exported entry
    point is still found:

    ``astrals_v8_legend_restore``
        snapshot bytes -> a one-slot handle holding the real position.
    ``astrals_v8_legend_snapshot``
        re-encode slot 0 (used by the acceptance test, not the search itself).
    ``astrals_legend_fork_battles``
        destination batch + source handle + per-row ``(index, seed)`` -> each row
        becomes the source position with its *future* RNG reseeded.  This is what
        makes a search search: without it, N slots restored from one snapshot
        share RNG state and produce N identical futures (verified: they diverge
        only once the future RNG is reseeded).
    ``step`` / ``observe`` / ``destroy``
        the ordinary v7 batch entry points, still valid on a v8 handle.

    Construction fails loudly when a symbol is absent; callers gate on
    :func:`tutor_snapshot_ok` first, which is what ``tutor_coach`` does.
    """

    def __init__(self, snapshot: bytes, *, workers: int = 2):
        import ctypes as C

        import astrals

        self._C = C
        self.snapshot = bytes(snapshot)
        lib = astrals._library(False, False, "legend-full-random")  # type: ignore[attr-defined]
        self._lib = lib
        missing = [name for name in _REQUIRED_SYMBOLS if not _has_symbol(lib, name)]
        if missing:
            raise EngineError(
                f"snapshot bridge unavailable: libastrals_sim does not export {missing}. "
                f"Rebuild with Track A's ABI v8 (src/ffi/snapshot.rs)."
            )
        restore = lib.astrals_v8_legend_restore
        restore.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]
        restore.restype = C.c_void_p
        buffer = np.frombuffer(self.snapshot, dtype=np.uint8)
        if buffer.size == 0:
            raise EngineError("empty snapshot")
        handle = restore(buffer.ctypes.data, buffer.size, max(1, int(workers)))
        if not handle:
            raise EngineError(
                f"astrals_v8_legend_restore rejected the snapshot (error "
                f"{_last_error(lib)}) -- corrupt or wrong version?"
            )
        self._handle = handle
        self._rows = 1
        self._obs = np.empty((1, OBS_SIZE), dtype=np.int16)
        self._legal = np.empty((1, ACTION_COUNT), dtype=np.bool_)
        self._snapshot_symbol = lib.astrals_v8_legend_snapshot
        self._snapshot_symbol.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
        self._snapshot_symbol.restype = C.c_size_t
        self._fork = lib.astrals_legend_fork_battles
        self._fork.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p]
        self._fork.restype = C.c_int32
        self._step = lib.step
        self._observe = lib.observe
        self._destroy = lib.destroy
        self.observe()

    # -- source view ------------------------------------------------------ #
    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        if self._observe(self._handle, self._rows, self._obs.ctypes.data,
                         self._legal.ctypes.data):
            raise EngineError("native observe failed on the restored campaign")
        return self._obs, self._legal

    def counters(self) -> tuple[int, int]:
        """``(battle_actions, decisions)`` best-effort from the restored position.

        ``obs[6]`` is the battle turn.  The exact action/decision counters live in
        the campaign but are not part of the 448-field observation, so the search
        limit is enforced from the turn instead; see ``tutor_coach``.
        """
        return int(max(0, self._obs[0, 6])), 0

    def fork(self, lane_seeds: Sequence[int]) -> "NativeBranch":
        return NativeBranch(self, [int(seed) for seed in lane_seeds])

    def snapshot_bytes(self) -> bytes:
        """Round-trip the restored position back to bytes (acceptance helper).

        The size comes from ``astrals_v8_legend_snapshot_len``, not from a
        zero-capacity probe: ``astrals_v8_legend_snapshot`` treats a null ``out``
        as ``ERR_BAD_ARGUMENT`` and returns 0, which would read as "empty".
        """
        length = self._snapshot_len()
        if not length:
            raise EngineError("astrals_v8_legend_snapshot_len reported 0 bytes")
        buffer = np.empty(length, dtype=np.uint8)
        written = int(self._snapshot_symbol(self._handle, 0, buffer.ctypes.data, length))
        if written != length:
            raise EngineError(f"snapshot size mismatch: {written} != {length} "
                              f"(error {_last_error(self._lib)})")
        return buffer.tobytes()

    def _snapshot_len(self) -> int:
        try:
            return int(self._lib.astrals_v8_legend_snapshot_len())
        except (AttributeError, OSError):  # pragma: no cover - older build
            return 0

    def close(self) -> None:  # pragma: no cover - exercised only with Track A
        if getattr(self, "_handle", None):
            self._destroy(self._handle)
            self._handle = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


class NativeBranch(SimulatorBranch):
    """Batched world fork of one restored campaign, for one search round.

    Each row is the source position with a distinct future RNG seed, so the rows
    start in byte-identical positions and diverge as soon as chance matters --
    exactly what ``fork_rows`` documents.  Uses ``astrals.Batch`` as the
    destination container (ordinary v7 create/destroy) and overwrites its slots
    through ``astrals_legend_fork_battles``.
    """

    def __init__(self, source: NativeSimulator, seeds: Sequence[int]):
        import astrals

        self.source = source
        values = [int(seed) for seed in seeds]
        n = len(values)
        if n == 0:
            raise EngineError("a search round needs at least one world")
        self.rows = n
        self._indices = np.zeros(n, dtype=np.uint32)  # every row forks source row 0
        self._seeds = np.ascontiguousarray(np.asarray(values, dtype=np.uint64))
        self._actions = np.empty(n, dtype=np.int32)
        self._obs = np.empty((n, OBS_SIZE), dtype=np.int16)
        self._legal = np.empty((n, ACTION_COUNT), dtype=np.bool_)
        self._result = np.empty((n, 4), dtype=np.int8)
        self._batch = astrals.Batch(np.zeros(n, dtype=np.uint64), workers=1,
                                    scenario="legend-full-random")
        try:
            code = source._fork(self._batch._handle, source._handle, n,
                                self._indices.ctypes.data, self._seeds.ctypes.data)
        except Exception:
            self._batch.close()
            raise
        if code:
            self._batch.close()
            raise EngineError(
                f"astrals_legend_fork_battles rejected the fork (error {code}); the source "
                "position may not be a mid-battle state"
            )

    def step(self, actions: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._actions[:] = np.asarray(actions, dtype=np.int32)
        code = self.source._step(self._batch._handle, self.rows, self._actions.ctypes.data,
                                 self._result.ctypes.data, self._obs.ctypes.data,
                                 self._legal.ctypes.data)
        if code:
            raise EngineError(f"native step failed on a search branch ({code})")
        return self._obs, self._legal, self._result

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        if self.source._observe(self._batch._handle, self.rows, self._obs.ctypes.data,
                                self._legal.ctypes.data):
            raise EngineError("native observe failed on a search branch")
        return self._obs, self._legal

    def previews(self, rows: np.ndarray | None = None) -> np.ndarray | None:
        preview = self._batch.battle_previews()
        return preview if rows is None else preview[rows]

    def close(self) -> None:  # pragma: no cover - exercised only with Track A
        if getattr(self, "_batch", None) is not None:
            self._batch.close()
            self._batch = None


# ---------------------------------------------------------------------------
# engine


class TutorEngine:
    """Contract-facing engine.

    One instance owns one policy session and, when available, one snapshot
    bridge.  Calls are not thread safe: the GDExtension owns the worker pool on
    its side, exactly as the contract describes.
    """

    def __init__(self, config: TutorConfig):
        self.config = config
        self.backend: PolicyBackend | None = None

    # -- lifecycle ---------------------------------------------------------
    def tutor_init(self, policy_path: str | Path | None = None,
                   critic_path: str | Path | None = None,
                   threads: int | None = None) -> "TutorEngine":
        """Load the policy (and optionally the critic); mirrors the contract call
        ``tutor_init(policy_path, critic_path, threads)``.

        ``critic_path`` is optional: Intuition works without it.  Coach does not,
        so ``tutor_coach`` returns ``coach_unavailable`` with a clear reason when
        no critic was loaded -- it never degrades silently into a classifier.
        """
        if policy_path is not None:
            self.config.model_path = policy_path
        if critic_path is not None:
            self.config.critic_path = critic_path
        if threads is not None:
            self.config.threads = int(threads)
        self.backend = _open_backend(self.config)
        return self

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None

    def __enter__(self) -> "TutorEngine":
        return self.tutor_init()

    def __exit__(self, *_exc) -> None:
        self.close()

    def _require_backend(self) -> PolicyBackend:
        if self.backend is None:
            self.tutor_init()
        assert self.backend is not None
        return self.backend

    # -- helpers -----------------------------------------------------------
    def _prepare(self, obs: Any, legal_bits: Any, preview: Any):
        row = _as_obs(obs)
        legal = unpack_legal(legal_bits)
        dense = _as_preview(preview)
        if not legal.any():
            raise IllegalMaskError("legal mask selects no action; the position has no decision")
        return row, legal, dense

    def _labels(self, actions: Iterable[int], obs: np.ndarray) -> dict[int, str]:
        return {int(action): describe_action(int(action), obs) for action in actions}

    # -- Intuition ---------------------------------------------------------
    def tutor_policy(self, obs: Any, legal_bits: Any, preview: Any) -> dict:
        """Intuition: top-3 legal actions with renormalised policy mass (2.1)."""
        row, legal, dense = self._prepare(obs, legal_bits, preview)
        backend = self._require_backend()
        start = time.perf_counter()
        logits, value_campaign, value_battle = backend.forward(row, legal, dense)
        ranked = softmax_legal(logits, legal, self.config.top_k)
        latency_ms = (time.perf_counter() - start) * 1000.0
        labels = self._labels((action for action, _prob in ranked), row)
        return contract.policy_result(
            [
                {"action": action, "prob": prob, "label": labels[action]}
                for action, prob in _round_shares(ranked)
            ],
            value_campaign=round(_clip_unit(value_campaign, "value_campaign"), 6),
            value_battle=round(_clip_unit(value_battle, "value_battle"), 6),
            latency_ms=round(latency_ms, 3),
            truncated=len(ranked) < self.config.top_k,
        )

    # -- Coach -------------------------------------------------------------
    def tutor_coach(self, obs: Any, legal_bits: Any, preview: Any, snapshot: Any = None,
                    sims: int | None = None, *, counters: tuple[int, int] | None = None,
                    debug: dict | None = None) -> dict:
        """Coach: top-3 by visit share plus q and PV (2.2), or a clean degradation.

        ``snapshot`` is Track A's serialised position.  When it is absent, or
        the native bridge cannot take it, the result is policy-only with
        ``"coach_unavailable": true`` -- never invented visit or q values.

        Latency note: ``latency_ms`` is measured from entry and therefore
        includes the policy forward.  On a warmed session that is ~8 ms for a
        typical mask (the same cost as ``tutor_policy``); the first call in a
        fresh process is ~22 ms while ONNX Runtime initialises.  The degraded
        path launches no search, so its steady-state cost is one forward and not
        a Coach budget -- do not design around a 100 ms estimate.
        """
        row, legal, dense = self._prepare(obs, legal_bits, preview)
        started = time.perf_counter()
        if snapshot is None or not self._bridge_ready(snapshot):
            return self._degraded_coach(row, legal, dense, started, debug)

        config = self._search_config(sims)
        backend = self._require_backend()
        logits, _campaign, _battle = backend.forward(row, legal, dense)
        battle_actions, decisions = counters if counters is not None else _counters_from_obs(row)
        root = SearchRoot(row, legal, logits[legal], config, battle_actions, decisions)
        try:
            close_source = self._search_with(root, snapshot, backend, config)
        except (EngineError, ValueError, OSError) as exc:
            # A snapshot this build cannot restore, or a backend that cannot
            # supply a critic, means Coach is unavailable *for this decision*.
            # Degrading beats raising: the overlay runs inside the game and must
            # never take the session down.  A failure inside the search itself
            # still propagates below.
            reason = f"coach engine unavailable: {exc}"
            if debug is not None:
                debug.update(coach_unavailable=True, reason=reason)
            return self._degraded_coach(row, legal, dense, started, debug, reason=reason)

        try:
            ranked = root.ranked()
            share = root.visit_share()
            probability = dict(softmax_legal(logits, legal, ACTION_COUNT))
            # Contract 2.2: report the searched root actions by visit share, and
            # fill any shortfall from the policy ranking with an honest
            # ``unsearched`` marker rather than dropping the action or inventing
            # a q for it.  This happens when k (or sims) is below top_k.
            reported = [item["action"] for item in ranked[: self.config.top_k]]
            if len(reported) < self.config.top_k:
                for action, _prob in _policy_ranking(logits, legal, self.config.top_k):
                    if action not in reported:
                        reported.append(action)
                    if len(reported) == self.config.top_k:
                        break
            searched = {item["action"]: item for item in ranked if item["visits"] > 0}
            labels = self._labels(reported, row)
            actions = [
                {
                    "action": action,
                    "prob": probability[action],
                    "label": labels[action],
                    "visits": share.get(action, 0.0),
                    **({"q": round(searched[action]["q"], 6)}
                       if action in searched else {"q": None, "unsearched": True}),
                }
                for action in reported
            ]
            actions = _round_shares(actions, visits=True)
            # Visit share decides the Coach ranking; policy mass breaks ties (an
            # unsearched filler has 0.0 visits and therefore sorts last).
            actions.sort(key=lambda item: (-item["visits"], -item["prob"], item["action"]))
            pv = [{"action": item["action"], "label": labels[item["action"]]}
                  for item in ranked[:2]]
            if debug is not None:
                debug.update(
                    backend=getattr(backend, "name", "?"),
                    search=dict(config.__dict__),
                    root_actions=[int(a) for a in root.actions],
                    root_visits=[edge.visits for edge in root.edges],
                    root_means=[edge.mean if edge.visits else None for edge in root.edges],
                    chosen=root.choose(config),
                    simulations=root.simulations,
                )
            return contract.coach_result(
                actions,
                pv=pv,
                sims=root.simulations,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
                value_note=self.config.value_note,
            )
        finally:
            close_source()

    def tutor_blunder(self, snapshot_before: Any, action: int, sims: int | None = None,
                      *, obs: Any = None, legal_bits: Any = None, preview: Any = None,
                      debug: dict | None = None) -> dict:
        """Compare a committed action against the searched best (2.3)."""
        if obs is None or legal_bits is None or preview is None:
            raise IllegalMaskError("tutor_blunder needs the obs/legal_bits/preview of the position")
        row, legal, dense = self._prepare(obs, legal_bits, preview)
        chosen = int(action)
        if not 0 <= chosen < ACTION_COUNT:
            raise IllegalMaskError(f"action {chosen} outside [0, {ACTION_COUNT})")
        if not bool(legal[chosen]):
            raise IllegalMaskError(f"action {chosen} is illegal under the supplied mask")
        if snapshot_before is None or not self._bridge_ready(snapshot_before):
            return contract.blunder_unavailable_result(chosen=chosen)

        config = self._search_config(sims)
        backend = self._require_backend()
        logits, _c, _b = backend.forward(row, legal, dense)
        battle_actions, decisions = _counters_from_obs(row)
        root = SearchRoot(row, legal, logits[legal], config, battle_actions, decisions,
                          include=chosen)
        try:
            close_source = self._search_with(root, snapshot_before, backend, config)
        except (EngineError, ValueError, OSError) as exc:
            if debug is not None:
                debug.update(coach_unavailable=True, reason=f"coach engine unavailable: {exc}")
            return contract.blunder_unavailable_result(chosen=chosen)
        try:
            # Severity bands on the *linear* raw-mean gap (contract 2.3):
            # ``q = tanh(mean)`` is monotone but not linear, so a fixed band on
            # delta_q would mean a different raw gap mid-range than at the
            # extremes and two consumers could classify the same position
            # differently.  delta_raw is authoritative; delta_q is presentation.
            means = {item["action"]: item["mean"] for item in root.ranked()
                     if item["mean"] is not None}
            if chosen not in means or not means:
                return contract.blunder_unavailable_result(chosen=chosen)
            best = max(means, key=lambda candidate: means[candidate])
            delta_raw = max(0.0, means[best] - means[chosen])
            labels = self._labels((best, chosen), row)
            if delta_raw <= 1e-9:
                # A tie means the committed move *is* the searched best; calling
                # it a blunder against a coin-flip twin would be dishonest.
                best = chosen
            # The PV must not repeat an action; when the committed move is the
            # best there is nothing to compare it against.
            order = [best] if best == chosen else [best, chosen]
            pv = [{"action": candidate, "label": labels[candidate]} for candidate in order]
            delta_q = contract.tanh(delta_raw)
            if debug is not None:
                debug.update(raw_means=means, best=best, delta_raw=delta_raw, delta_q=delta_q)
            return contract.blunder_result(
                chosen=chosen, best=best, delta_raw=round(delta_raw, 6),
                delta_q=round(delta_q, 6), pv=pv,
            )
        finally:
            close_source()

    # -- internals ---------------------------------------------------------
    def _search_config(self, sims: int | None) -> SearchConfig:
        if sims is None:
            return self.config.search
        if int(sims) < 1:
            raise EngineError("sims must be positive for Coach")
        return self.config.search.replace(sims=int(sims))

    def _reward(self) -> CampaignReward:
        return CampaignReward.from_settings(self.config.reward_settings or {})

    def _bridge_ready(self, snapshot: Any) -> bool:
        if snapshot is None:
            return False
        if self.config.snapshot_bridge is not None:
            return True
        return tutor_snapshot_ok()

    def _search_with(self, root: SearchRoot, snapshot: Any, backend: PolicyBackend,
                     config: SearchConfig) -> Callable[[], None]:
        """Run the search; return the cleanup the caller invokes in ``finally``."""
        source = self._open_source(snapshot)
        try:
            run_search(source.fork, root, self._leaf_inference(backend), config,
                       self._reward(), max_rounds=max(8, config.sims + 4))
        except BaseException:
            getattr(source, "close", lambda: None)()
            raise
        return lambda: getattr(source, "close", lambda: None)()

    def _open_source(self, snapshot: Any) -> Simulator:
        if self.config.snapshot_bridge is not None:
            return self.config.snapshot_bridge.restore(snapshot)
        return NativeSimulator(snapshot)

    def _degraded_coach(self, row: np.ndarray, legal: np.ndarray, dense: np.ndarray,
                        started: float, debug: dict | None, *, reason: str | None = None) -> dict:
        """Policy-only Coach object: no search, and nothing invented.

        Timing: exactly one policy forward.  Measured on a warmed session it is
        ~8 ms for a typical mask and ~16 ms when all 592 actions are legal, i.e.
        the same cost as ``tutor_policy``.  The first call in a fresh process is
        ~22 ms while ONNX Runtime initialises its arena, which is why a naive
        single-shot sample reads high.
        """
        backend = self._require_backend()
        logits, _vc, _vb = backend.forward(row, legal, dense)
        ranked = softmax_legal(logits, legal, self.config.top_k)
        labels = self._labels((action for action, _prob in ranked), row)
        if debug is not None:
            debug.update(coach_unavailable=True,
                         reason=reason or snapshot_diagnostics()["reason"])
        return contract.coach_unavailable_result(
            _round_shares(
                [{"action": action, "prob": prob, "label": labels[action]}
                 for action, prob in ranked]
            ),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            value_note="policy mass only: no simulator snapshot, so no visits or q are reported",
        )

    def _leaf_inference(self, backend: PolicyBackend):
        """Batched leaf evaluation: policy logits plus both critic heads.

        The critic is mandatory.  Substituting a win classifier for it is not a
        neutral approximation: on a real position the BC ``campaign`` head spread
        the four root means over a 0.004 band (~0.4%) while the real PPO dual
        critic spread them over 0.040 (~4%), so every root action would have
        looked equally good and the Coach ranking would have been noise dressed
        up as a search result.  A backend without critics raises here, and
        ``tutor_coach`` turns that into a degraded result.
        """
        values_fn = getattr(backend, "critic_values", None)
        if values_fn is None:
            raise BackendError(
                f"backend {getattr(backend, 'name', '?')!r} provides no critic values; "
                "Coach needs battle_critic and outside_critic to rank root actions"
            )
        blank = np.zeros((ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)

        def infer(obs_rows: np.ndarray, legal_rows: np.ndarray,
                  preview_rows: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
            count = len(obs_rows)
            if count == 0:
                return np.zeros((0, ACTION_COUNT)), np.zeros((0, 2))
            legal_matrix = np.asarray(legal_rows, dtype=bool)
            if not legal_matrix.any(axis=1).all():
                raise EngineError("search reached a nonterminal state without a legal action")
            dense = (np.zeros((count, ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)
                     if preview_rows is None else np.ascontiguousarray(preview_rows))
            # One session call per round, not per lane.
            logits, _campaign, _battle = backend.forward_many(obs_rows, legal_matrix, dense)
            logits = np.where(legal_matrix, logits, -np.inf)
            values = backend.critic_many(obs_rows, legal_matrix, dense)
            if not np.isfinite(values).all() or not np.isfinite(logits[legal_matrix]).all():
                raise EngineError("nonfinite search policy or critic output")
            return logits, values

        return infer


def _clip_unit(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise BackendError(f"policy {what} head produced a non-finite value: {value!r}")
    return float(min(1.0, max(0.0, float(value))))


def _policy_ranking(logits: np.ndarray, legal: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    """Top-``top_k`` legal actions by policy mass (the Intuition ranking)."""
    capacity = min(top_k, max(1, int(legal.sum())))
    return softmax_legal(logits, legal, capacity)


def _round_shares(entries: list, *, visits: bool = False, digits: int = 6) -> list:
    """Round reported masses to a fixed grid without exceeding the true total.

    Accepts either ``(action, prob)`` pairs (Intuition, ranked before the labels
    are attached) or action dicts (Coach).  Plain ``round`` can push three
    renormalised masses from 0.9999994 to 1.000001, violating the contract's
    ``<= 1`` invariant for a reported subset; the excess is taken off the first
    (largest) entry, which cannot reorder the ranking.
    """
    scale = 10 ** digits

    def grid(values):
        rounded = [round(value * scale) / scale for value in values]
        excess = sum(rounded) - 1.0
        if excess > 0.0:
            rounded[0] = max(0.0, rounded[0] - excess)
        return rounded

    if entries and isinstance(entries[0], tuple):
        actions = [entry[0] for entry in entries]
        probabilities = grid([entry[1] for entry in entries])
        return list(zip(actions, probabilities))
    for key in (("prob", "visits") if visits else ("prob",)):
        for entry, value in zip(entries, grid([entry[key] for entry in entries])):
            entry[key] = value
    return entries


def _counters_from_obs(obs: np.ndarray) -> tuple[int, int]:
    """Fallback ``(battle_actions, decisions)`` when the snapshot cannot supply them.

    ``obs[6]`` is the battle turn, a strict lower bound for the action count;
    ``decisions`` has no observation field at all and defaults to zero.  The
    native path should pass the counters recorded in the restored campaign
    (contract section 5 lists them as part of the snapshot), which is why
    ``tutor_coach`` accepts them explicitly.
    """
    return int(max(0, obs[6])), 0


# ---------------------------------------------------------------------------
# action labels for the overlay

#: Draft order, ``data/legend-camp-catalog.json`` ``champions`` (action 95 + i).
_CHAMPIONS = (
    "Acolyte", "Architect", "Bastion", "Bombard", "Butcher", "Druid",
    "Gladiator", "Hunter", "Oracle", "Sorcerer", "Templar", "Tyrant",
)  # fmt: skip
_SUMMON_SLOTS = 4


class IllegalAction(EngineError):
    """Action id outside the 592-action space."""


def describe_action(action: int, obs: np.ndarray | None = None) -> str:
    """Human label for the overlay, e.g. ``"Acolyte -> (3,4)"`` (contract 2.1).

    This is the Python reference; Track D ships the localised version.  Labels
    are ASCII on purpose -- i18n happens in GDScript, and the contract forbids
    concatenating translated fragments at runtime.
    """
    action = int(action)
    if not 0 <= action < ACTION_COUNT:
        raise IllegalAction(f"action {action} outside [0, {ACTION_COUNT})")
    if action == 0:
        return "End turn"
    if action < 94:  # 1..93 basic skill: 1 + actor * 31 + destination tile
        actor, tile = (action - 1) // 31, (action - 1) % 31
        return f"Hero {actor + 1} -> {_tile_label(tile, obs)}"
    if action == 94:
        return "Continue"
    if action < 107:
        champion = action - 95
        name = _CHAMPIONS[champion] if 0 <= champion < len(_CHAMPIONS) else f"champion {champion + 1}"
        return f"Draft {name}"
    if action < 110:
        return f"Leader slot {action - 106}"
    if action == 110:
        return "Open scrolls"
    if action == 111:
        return "Open summons"
    if action == 112:
        return "Open upgrade"
    if action == 113:
        return "Skip scrolls"
    if action < 117:
        return f"Pick summon {action - 113}"
    if action < 120:
        return f"Pick upgrade {action - 116}"
    if action < 216:
        off = action - 120
        return f"Swap scroll side {off // 48} replace {((off // 3) % 16) + 1} drop {off % 3 + 1}"
    if action < 220:
        return f"Cast scroll slot {action - 215}"
    off = action - 220
    actor = off // (_SUMMON_SLOTS * 31)
    slot = (off % (_SUMMON_SLOTS * 31)) // 31
    tile = off % 31
    return f"Summon H{actor + 1}.{slot + 1} -> {_tile_label(tile, obs)}"


def _tile_label(tile: int, obs: np.ndarray | None) -> str:
    """Board coordinates for ``tile`` from the observation's tile block.

    Every tile row carries ``(x, y)`` unconditionally (``src/lib.rs`` writes
    them into ``base_obs`` for all 31 tiles), and both axes can be negative --
    the board is laid out around the origin -- so a ``>= 0`` guard here would
    silently turn real coordinates into ``"tile 11"``.
    """
    if obs is not None and 0 <= tile < 31:
        return f"({int(obs[8 + tile * 7])},{int(obs[8 + tile * 7 + 1])})"
    return f"tile {tile}"
