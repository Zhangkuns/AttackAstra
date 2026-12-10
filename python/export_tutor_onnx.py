"""Export the AI Decision Tutor policy to a CPU-only ONNX graph (``tutor-policy-v1``).

The graph is the single inference artifact for the "Intuition" mode of
``docs/mod-tutor/CONTRACT.md`` section 1: one policy forward, top-3 legal
actions, no search.  It is written for ONNX Runtime's CPU execution provider
only; there is no CUDA/DirectML/tensorrt path.

Graph contract (frozen, machine-checked by ``python/test_tutor_onnx.py``)
-----------------------------------------------------------------------
Inputs, in order:

==============  ==========  ========================  ==========================
name            dtype       shape                     meaning
==============  ==========  ========================  ==========================
``obs``         ``int32``   ``[batch, 448]``          ABI v6 observation row,
                                                      exactly the 448 fields
                                                      ``astrals_legend_batch_*``
                                                      writes (``int16`` in
                                                      NumPy; widened to int32
                                                      on the bridge).
``legal_bits``  ``uint8``   ``[batch, 74]``           packed 592-bit legal mask,
                                                      74 bytes, BIG-endian bit
                                                      order (see below).
``preview``     ``int16``   ``[batch, 592, 10]``      dense 1-step battle
                                                      preview, row-major
                                                      ``[action, dim]``, as
                                                      produced by
                                                      ``astrals_legend_batch_battle_previews``.
                                                      Rows outside battle are
                                                      all zeros.
==============  ==========  ========================  ==========================

``batch`` is a dynamic axis (1..N; the exporter traces at 1 and every other
size is exercised by the tests).

One cosmetic wart: ONNX shape inference cannot prove the width of ``logits``
(it comes out of a ``ScatterND`` over a ``NonZero``), so it labels dim 1 with a
symbol instead of ``592``.  The runtime shape is always ``[batch, 592]``, the
tests assert it, and no consumer should read that symbol as "variable width".

Outputs, in order:

==================  ===========  ==============  ================================
name                dtype        shape           meaning
==================  ===========  ==============  ================================
``logits``          ``float32``  ``[batch, 592]`` policy logits; every illegal
                                                  action is exactly ``-inf``, so
                                                  ``softmax`` over the legal
                                                  entries is the contract's
                                                  ``prob`` (section 2.1).
``campaign_logit``  ``float32``  ``[batch]``      campaign value head, raw
                                                  (pre-sigmoid) logit.
``future_clear``    ``float32``  ``[batch]``      campaign-clear head, already
                                                  ``sigmoid``-ed (0..1).
``battle_logit``    ``float32``  ``[batch]``      battle value head, raw
                                                  (pre-sigmoid) logit.
==================  ===========  ==============  ================================

The three value heads come for free from the same forward pass and are what
section 2.1's ``value_campaign``/``value_battle`` fields are read from; they
are *not* the PPO dual-critic heads (``ppo_battle_critic`` /
``ppo_outside_critic``), which only the Coach search uses on leaf states.

Legal-mask bit order
--------------------
``docs/mod-tutor/CONTRACT.md`` section 2 freezes the pack as the "existing
592-bit, 74-byte, big-endian bit order used by ``python/astrals.py``"::

    big    action a is legal  <=>  legal_bits[b, a >> 3] & (1 << (7 - (a & 7)))
    little action a is legal  <=>  legal_bits[b, a >> 3] & (1 << (a & 7))

``big`` is exactly ``numpy.packbits`` / ``np.unpackbits(..., bitorder="big")``,
the NumPy default, which is what ``collect_exit.py`` writes and what
``train_search_bc.py`` reads back - so it is the packing of the archived
``legend-exit-v1`` shards.

Two cautions, because the codebase does **not** have a single convention:

* ``python/astrals.py`` never packs anything.  It exposes the legal mask as
  ``bool[N, 592]`` decoded straight from the FFI's byte-per-action array, so
  the contract's phrase has no referent in that file; the pack is defined by
  whoever builds the bridge, not by ``astrals.py``.
* ``python/legend_p5.py`` uses ``bitorder="little"``, and
  ``src/legend/campaign.rs`` (``pack_row[bit >> 3] |= 1u8 << (bit & 7)``) writes
  **LSB-first**, i.e. ``little``.  A bridge that reuses that Rust writer must be
  paired with ``--mask-bitorder little`` or every action index >= 8 will be
  silently wrong.

Both orders are unit-tested against ``numpy`` end to end (export, mask
dynamism, parity), so either can be shipped; the default artifact is ``big``
because that is the frozen contract.  See ``--mask-bitorder``.

Precision
---------
The shipped artifact is **fp32** and is not silently narrowed.  ``--precision
fp16`` / ``--precision int8`` write a *separately named* artifact plus a
parity report, for the "is a smaller exported model needed" decision; they are
never selected implicitly.

Why the legacy TorchScript exporter
-----------------------------------
``entity_v2.forward_compact(sparse=True)`` is the traced path.  Its sparse
scorer calls ``torch.nonzero`` and branches on ``b_rows.numel() > 0``, which
``torch.export``/dynamo rejects (``GuardOnDataDependentSymNode``) and which
the TorchScript tracer would freeze into constant indices if the values were
assigned through advanced indexing.  ``_install_export_safe_sparse()`` below
therefore swaps in a scoring routine with no Python-level data-dependent
branch and a single ``index_put`` scatter, and asserts it is numerically
identical to the original before exporting.  The exported graph keeps
``NonZero`` live, so the legal mask really is an input; ``verify_mask_dynamism``
proves it by changing the mask without touching ``obs``.

Usage
-----
::

    .venv/bin/python python/export_tutor_onnx.py \
        --checkpoint .local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt \
        --out .local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx \
        --rows 512

``--verify`` (default on) runs the parity gate on real archived rows and exits
non-zero when greedy agreement < 99.5% or the legal-logit bound is exceeded.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from entity_v2 import ACTION_COUNT, BATTLE_FLAGS, EntityV2  # noqa: E402
from train_offline import checkpoint_model, load_checkpoint  # noqa: E402

OBS_FIELDS = 448
PREVIEW_DIM = 10
LEGAL_BYTES = ACTION_COUNT // 8  # 592 / 8 == 74, no padding bits
OPSET = 18

DEFAULT_CHECKPOINT = (".local/offline-training/p7-p2-ablation/"
                      "p2-struct-anneal-100m/best.pt")
DEFAULT_DATA = (".local/offline-training/p7-p2-ablation/archive/"
                "exit-search-data-v1/shard-*.npz")
DEFAULT_OUT = ".local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx"

# ONNX Runtime CPU EP standard-op surface that this graph is allowed to use.
# Anything outside this set (or in a non-default domain) means a custom op
# leaked into the graph and the export must fail.
STANDARD_OPS = frozenset({
    "Abs", "Add", "And", "ArgMax", "BitwiseAnd", "Cast", "Clip", "Concat",
    "Constant", "ConstantOfShape", "Div", "Equal", "Erf", "Expand", "Flatten",
    "Gather", "GatherElements", "Gemm", "Greater", "GreaterOrEqual", "Identity",
    "If", "LayerNormalization", "Less", "LessOrEqual", "MatMul", "Mul", "Neg",
    "NonZero", "Not", "Or", "Pad", "Pow", "Range", "ReduceMax", "ReduceMean",
    "ReduceSum", "Relu", "Reshape", "ScatterND", "Shape", "Sigmoid", "Slice",
    "Softmax", "Split", "Sqrt", "Squeeze", "Sub", "Tanh", "Tile", "Transpose",
    "Unsqueeze", "Where",
})
FORBIDDEN_GRAPH_TOKENS = ("triton", "flash_attn", "flash-attn", "torch_library",
                          "__torch_function__", "aten::", "com.microsoft",
                          "cuda", "cublas", "custom_op")


# ---------------------------------------------------------------------------
# legal-mask packing
# ---------------------------------------------------------------------------


def unpack_table(bitorder: str) -> torch.Tensor:
    """Return a ``[256, 8]`` bool lookup that expands one packed byte."""
    if bitorder not in ("big", "little"):
        raise ValueError(f"bitorder must be 'big' or 'little', got {bitorder!r}")
    shifts = range(7, -1, -1) if bitorder == "big" else range(8)
    table = torch.zeros((256, 8), dtype=torch.bool)
    for byte in range(256):
        for bit, shift in enumerate(shifts):
            table[byte, bit] = bool((byte >> shift) & 1)
    return table


def pack_legal(legal: np.ndarray, bitorder: str = "big") -> np.ndarray:
    """``[N, 592]`` bool -> ``[N, 74]`` uint8, matching the graph input."""
    legal = np.asarray(legal, dtype=bool)
    if legal.ndim != 2 or legal.shape[1] != ACTION_COUNT:
        raise ValueError(f"legal must be [N, {ACTION_COUNT}], got {legal.shape}")
    return np.packbits(legal, axis=1, bitorder=bitorder)


def unpack_legal(packed: np.ndarray, bitorder: str = "big") -> np.ndarray:
    """``[N, 74]`` uint8 -> ``[N, 592]`` bool."""
    packed = np.asarray(packed)
    if packed.ndim != 2 or packed.shape[1] != LEGAL_BYTES:
        raise ValueError(f"packed mask must be [N, {LEGAL_BYTES}], got {packed.shape}")
    return np.unpackbits(packed, axis=1, count=ACTION_COUNT, bitorder=bitorder).view(np.bool_)


# ---------------------------------------------------------------------------
# export-safe sparse scoring
# ---------------------------------------------------------------------------

_ORIGINAL_SPARSE = EntityV2._score_sparse_legal


def _export_safe_sparse_legal(self, b_left, b_right, c_left, c_static, legal,
                              preview_dense=None):
    """``_score_sparse_legal`` without data-dependent Python branches.

    Semantically identical to ``EntityV2._score_sparse_legal``: same tensors,
    same arithmetic, same ``-inf`` for illegal actions.  The two differences
    are both export mechanics:

    * no ``if b_rows.numel() > 0`` guard (the tracer would freeze the branch),
    * one ``index_put`` instead of two advanced-index assignments (the tracer
      turns those into constant ``ScatterND`` indices).
    """
    batch = b_left.shape[0]
    scores = torch.full((batch, ACTION_COUNT), float("-inf"),
                        dtype=torch.float32, device=b_left.device)

    b_rows, b_acts = (legal & self._is_battle_action).nonzero(as_tuple=True)
    z_b = (b_left[b_rows, self._b_left_idx[b_acts]]
           + b_right[b_rows, self._b_right_idx[b_acts]])
    if self.config.preview_dim > 0 and preview_dense is not None:
        bw_preview = self.battle_candidate[0].weight[
            :, 5 * self.d_model + 2 * self.id_dim + BATTLE_FLAGS:
        ]
        p_scaled = preview_dense[b_rows, b_acts].to(z_b.dtype) / self.preview_scale.to(z_b.dtype)
        z_b = z_b + F.linear(p_scaled, bw_preview.to(z_b.dtype))
    s_b = self._mlp_tail(self.battle_candidate, z_b).float()

    c_rows, c_acts = (legal & self._is_camp_action).nonzero(as_tuple=True)
    z_c = c_left[c_rows, self._c_left_idx[c_acts]] + c_static[self._c_static_idx[c_acts]]
    s_c = self._mlp_tail(self.camp_candidate, z_c).float()

    rows = torch.cat((b_rows, c_rows))
    acts = torch.cat((b_acts, c_acts))
    values = torch.cat((s_b, s_c))
    return scores.index_put((rows, acts), values)


def _install_export_safe_sparse() -> None:
    EntityV2._score_sparse_legal = _export_safe_sparse_legal


def _restore_sparse() -> None:
    EntityV2._score_sparse_legal = _ORIGINAL_SPARSE


# ---------------------------------------------------------------------------
# graph module
# ---------------------------------------------------------------------------


class TutorPolicyGraph(torch.nn.Module):
    """Thin, export-only wrapper: packed mask + dense preview -> logits + values.

    All model logic stays in ``EntityV2.forward_compact(sparse=True)``; this
    class only (a) expands the 74 packed mask bytes with a constant lookup and
    (b) drops the unused encoder hidden state from the output tuple.
    """

    def __init__(self, backbone: EntityV2, *, bitorder: str = "big") -> None:
        super().__init__()
        self.backbone = backbone
        self.bitorder = bitorder
        self.register_buffer("_bit_table", unpack_table(bitorder), persistent=False)

    def forward(self, obs: torch.Tensor, legal_bits: torch.Tensor, preview: torch.Tensor):
        legal = self._bit_table[legal_bits.long().reshape(-1)].reshape(
            legal_bits.shape[0], ACTION_COUNT
        )
        logits, campaign_logit, future_clear, battle_logit, _hidden = (
            self.backbone.forward_compact(
                obs.long(), legal, sparse=True, canonical_board=False,
                preview_dense=preview,
            )
        )
        return logits, campaign_logit, future_clear, battle_logit


# ---------------------------------------------------------------------------
# real rows from the archived legend-exit-v1 shards
# ---------------------------------------------------------------------------


def load_real_rows(pattern: str, rows: int, *, seed: int = 20261210) -> dict:
    """Read ``rows`` stratified real decisions from archived npz shards.

    Battle and non-battle rows are sampled in proportion to the archive
    (roughly 78% battle) so both candidate heads are exercised.  Every shard is
    opened exactly once; only the sampled rows are decoded into RAM, so this
    stays flat in the archive size.
    """
    shards = sorted(glob.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"no shards match {pattern!r}")
    rng = np.random.default_rng(seed)

    counts, battle_parts = [], []
    for path in shards:
        with np.load(path, allow_pickle=False) as archive:
            battle = np.asarray(archive["is_battle"])
        counts.append(len(battle))
        battle_parts.append(battle)
    total = int(sum(counts))
    rows = min(int(rows), total)
    if rows < 1:
        raise ValueError("rows must be positive")
    is_battle = np.concatenate(battle_parts)
    del battle_parts

    n_battle = int(round(rows * is_battle.mean()))
    groups = []
    for want, mask in ((n_battle, is_battle), (rows - n_battle, ~is_battle)):
        pool = np.flatnonzero(mask)
        if len(pool) and want:
            groups.append(np.sort(rng.choice(pool, size=min(want, len(pool)), replace=False)))
    chosen = np.sort(np.concatenate(groups))

    obs = np.empty((len(chosen), OBS_FIELDS), dtype=np.int32)
    packed = np.empty((len(chosen), LEGAL_BYTES), dtype=np.uint8)
    preview = np.zeros((len(chosen), ACTION_COUNT, PREVIEW_DIM), dtype=np.int16)
    actions = np.empty(len(chosen), dtype=np.int64)
    is_battle_out = np.empty(len(chosen), dtype=bool)

    ends = np.cumsum(counts)
    for shard_index, path in enumerate(shards):
        lo = 0 if shard_index == 0 else int(ends[shard_index - 1])
        hi = int(ends[shard_index])
        local_rows = chosen[(chosen >= lo) & (chosen < hi)] - lo
        if not len(local_rows):
            continue
        positions = np.flatnonzero((chosen >= lo) & (chosen < hi))
        with np.load(path, allow_pickle=False) as archive:
            obs[positions] = np.asarray(archive["obs"][local_rows], dtype=np.int32)
            packed[positions] = np.asarray(archive["legal_packed"][local_rows])
            actions[positions] = np.asarray(archive["action"][local_rows], dtype=np.int64)
            is_battle_out[positions] = np.asarray(archive["is_battle"][local_rows])
            offsets = np.asarray(archive["preview_row_offsets"])
            preview_actions = np.asarray(archive["preview_actions"])
            preview_vals = np.asarray(archive["preview_vals"], dtype=np.int16)
        for position, row in zip(positions, local_rows):
            start, end = int(offsets[row]), int(offsets[row + 1])
            preview[position, preview_actions[start:end]] = preview_vals[start:end]
    return dict(obs=obs, legal_packed=packed, preview=preview, action=actions,
                is_battle=is_battle_out, shards=shards)


# ---------------------------------------------------------------------------
# reference forward (fp32 torch, the pre-export teacher)
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_chunked(backbone: EntityV2, rows: dict, *, bitorder="big", batch=64) -> np.ndarray:
    """``forward_compact(sparse=True)`` over real rows, in fixed-size chunks.

    The chunk size is part of the comparison: BLAS reduction order depends on
    the batch dimension, so two runs are only bit-comparable when they are fed
    the same shapes.  Every caller that compares against this function passes
    the same ``batch``.
    """
    obs = torch.from_numpy(rows["obs"])
    legal = torch.from_numpy(unpack_legal(rows["legal_packed"], bitorder))
    preview = torch.from_numpy(rows["preview"])
    outs = []
    was_training = backbone.training
    backbone.eval()
    for start in range(0, len(obs), batch):
        logits, _, _, _, _ = backbone.forward_compact(
            obs[start:start + batch].long(), legal[start:start + batch],
            sparse=True, canonical_board=False,
            preview_dense=preview[start:start + batch],
        )
        outs.append(logits.float().cpu())
    backbone.train(was_training)
    return torch.cat(outs).numpy()


def reference_logits(backbone: EntityV2, rows: dict, *, bitorder="big", batch=64):
    """The pre-export fp32 torch teacher."""
    return forward_chunked(backbone, rows, bitorder=bitorder, batch=batch)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def build_graph(checkpoint: Path, *, bitorder: str = "big") -> tuple[TutorPolicyGraph, dict]:
    payload = load_checkpoint(checkpoint)
    adapter = checkpoint_model(payload)
    backbone = adapter.backbone
    if not hasattr(backbone, "forward_compact"):
        raise TypeError(f"{checkpoint}: backbone has no forward_compact sparse path")
    config = backbone.config
    if int(config.preview_dim) != PREVIEW_DIM:
        raise ValueError(
            f"{checkpoint}: preview_dim={config.preview_dim}, the tutor contract needs "
            f"{PREVIEW_DIM}"
        )
    if int(config.obs_fields) != OBS_FIELDS or int(config.action_count) != ACTION_COUNT:
        raise ValueError(f"{checkpoint}: obs_fields/action_count are not 448/592")
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    graph = TutorPolicyGraph(backbone, bitorder=bitorder).eval()
    info = {
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": os.path.getsize(checkpoint),
        "module": payload["model"]["config"]["module"],
        "kwargs": payload["model"]["config"]["kwargs"],
        "parameters": int(sum(p.numel() for p in backbone.parameters())),
        "preview_dim": int(config.preview_dim),
        "d_model": int(config.d_model),
        "layers": int(config.layers),
        "heads": int(config.heads),
        "mask_bitorder": bitorder,
    }
    return graph, info


def export_fp32(graph: TutorPolicyGraph, out: Path, rows: dict, *,
                bitorder: str = "big", opset: int = OPSET) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    obs = torch.from_numpy(rows["obs"][:1])
    packed = torch.from_numpy(rows["legal_packed"][:1])
    preview = torch.from_numpy(rows["preview"][:1])
    dynamic = {name: {0: "batch"} for name in
               ("obs", "legal_bits", "preview", "logits", "campaign_logit",
                "future_clear", "battle_logit")}
    with torch.no_grad():
        torch.onnx.export(
            graph,
            (obs, packed, preview),
            os.fspath(out),
            input_names=["obs", "legal_bits", "preview"],
            output_names=["logits", "campaign_logit", "future_clear", "battle_logit"],
            opset_version=opset,
            do_constant_folding=True,
            dynamic_axes=dynamic,
            dynamo=False,
        )
    return out


def quantize_variant(source: Path, out: Path, precision: str) -> Path:
    """Write a separately labelled low-precision artifact (never the default)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.parent.mkdir(parents=True, exist_ok=True)
    if precision == "int8":
        quantize_dynamic(os.fspath(source), os.fspath(out),
                         weight_type=QuantType.QUInt8, per_channel=True)
        return out
    if precision == "fp16":
        from onnxconverter_common import float16

        model = onnx.load(os.fspath(source))
        converted = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(converted, os.fspath(out))
        return out
    raise ValueError(f"unknown precision {precision!r}")


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


# Ops that onnxruntime.quantization.quantize_dynamic introduces.  They are
# standard ai.onnx ops (opset 10/11) supported by the CPU EP, but they only
# appear in a quantized variant, never in the fp32 contract artifact.
QUANTIZED_OPS = frozenset({"DequantizeLinear", "DynamicQuantizeLinear", "MatMulInteger",
                           "QuantizeLinear"})

_CUSTOM_OP_TOKENS = frozenset({"com.microsoft", "com.microsoft.experimental"})


def graph_audit(path: Path, *, quantized: bool = False) -> dict:
    """Prove the graph is standard-ONNX only and free of custom/torch ops.

    ``quantized=True`` additionally admits the ops a dynamic int8 conversion
    inserts; the fp32 contract artifact is always audited with the strict set.
    """
    import onnx

    model = onnx.load(os.fspath(path))
    ops = sorted({node.op_type for node in model.graph.node})
    domains = sorted({node.domain for node in model.graph.node if node.domain not in ("", "ai.onnx")})
    allowed = STANDARD_OPS | QUANTIZED_OPS if quantized else STANDARD_OPS
    unknown = sorted(set(ops) - allowed)
    raw = Path(path).read_bytes()
    lowered = raw.lower()
    hits = [token for token in FORBIDDEN_GRAPH_TOKENS if token.encode() in lowered]
    report = {
        "bytes": len(raw),
        "nodes": len(model.graph.node),
        "ops": ops,
        "custom_domains": domains,
        "non_standard_ops": unknown,
        "forbidden_token_hits": hits,
        "opset": [(entry.domain, entry.version) for entry in model.opset_import],
        "inputs": [(i.name, i.type.tensor_type.elem_type,
                    [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                   for i in model.graph.input],
        "outputs": [(o.name, o.type.tensor_type.elem_type,
                     [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
                    for o in model.graph.output],
    }
    if domains or unknown or hits:
        raise SystemExit(
            "FAIL: exported graph is not standard-ONNX/CPU-only: "
            f"domains={domains} unknown_ops={unknown} token_hits={hits}"
        )
    return report


def verify_mask_dynamism(session, rows: dict, *, bitorder: str, limit: int = 8) -> dict:
    """Same ``obs``/``preview``, different masks -> different legal sets.

    This is the check that catches the failure mode this exporter exists to
    avoid: a traced graph with the legal mask baked into ``ScatterND`` indices
    still scores 100% greedy agreement on the mask it was traced with.
    """
    limit = min(int(limit), len(rows["obs"]))
    if limit < 1:
        raise ValueError("verify_mask_dynamism needs at least one row")
    obs = rows["obs"][:limit]
    preview = rows["preview"][:limit]
    base = np.zeros((limit, LEGAL_BYTES), dtype=np.uint8)
    alt = np.zeros((limit, LEGAL_BYTES), dtype=np.uint8)
    expected = np.zeros((limit, ACTION_COUNT), dtype=bool)
    expected_alt = np.zeros((limit, ACTION_COUNT), dtype=bool)
    for index in range(limit):
        # Two disjoint action shapes, so a baked mask cannot satisfy both.
        chosen = ([0, 1, 2, 3] if index % 2
                  else [94, 95, 96, 216, 220, 221, 591])
        shifted = list(range(len(chosen)))
        expected[index, chosen] = True
        expected_alt[index, shifted] = True
        base[index] = pack_legal(expected[index][None], bitorder)[0]
        alt[index] = pack_legal(expected_alt[index][None], bitorder)[0]
    first = session.run(["logits"], {"obs": obs, "legal_bits": base, "preview": preview})[0]
    second = session.run(["logits"], {"obs": obs, "legal_bits": alt, "preview": preview})[0]
    finite_first = np.isfinite(first)
    finite_second = np.isfinite(second)
    return {
        "legal_sets_match_mask": bool(np.array_equal(finite_first, expected)
                                      and np.array_equal(finite_second, expected_alt)),
        "mask_changes_output": bool(not np.array_equal(finite_first, finite_second)),
        "max_abs_delta_between_masks": float(np.abs(np.nan_to_num(first, neginf=0.0)
                                                    - np.nan_to_num(second, neginf=0.0)).max()),
    }


def parity_report(session, rows: dict, reference: np.ndarray, *, bitorder: str,
                  batch: int = 64, gate: float = 99.5, logit_bound: float = 0.01) -> dict:
    """Greedy-action agreement and legal-logit deviation against fp32 torch."""
    legal = unpack_legal(rows["legal_packed"], bitorder)
    observed = np.empty_like(reference)
    for start in range(0, len(rows["obs"]), batch):
        stop = start + batch
        observed[start:stop] = session.run(["logits"], {
            "obs": rows["obs"][start:stop],
            "legal_bits": rows["legal_packed"][start:stop],
            "preview": rows["preview"][start:stop],
        })[0]

    finite_match = bool(np.array_equal(np.isfinite(observed), np.isfinite(reference)))
    ref_greedy = reference.argmax(axis=1)
    out_greedy = observed.argmax(axis=1)
    agree = out_greedy == ref_greedy
    delta = np.abs(observed[legal] - reference[legal])
    nontrivial = legal.sum(axis=1) > 1
    chosen_legal = legal[np.arange(len(legal)), rows["action"]]
    # Margin at the reference decision: when it is below the numerical noise
    # floor, a flipped argmax is expected and harmless, so it is reported
    # rather than silently counted as a parity loss.
    margins = []
    for index in range(len(legal)):
        scores = reference[index]
        top = scores[ref_greedy[index]]
        mask = legal[index].copy()
        mask[ref_greedy[index]] = False
        margins.append(float(top - scores[mask].max()) if mask.any() else float("inf"))
    margins = np.asarray(margins)
    disagreements = np.flatnonzero(~agree)
    report = {
        "rows": int(len(legal)),
        "battle_rows": int(rows["is_battle"].sum()),
        "camp_rows": int((~rows["is_battle"]).sum()),
        "rows_with_multiple_legal": int(nontrivial.sum()),
        "legal_actions_per_row_mean": float(legal.sum(axis=1).mean()),
        "finite_pattern_matches": finite_match,
        "greedy_agreement_pct": float(agree.mean() * 100.0),
        "greedy_agreement_pct_nontrivial": float(agree[nontrivial].mean() * 100.0),
        "greedy_disagreements": int(len(disagreements)),
        "greedy_disagreement_rows": [int(i) for i in disagreements[:10]],
        "greedy_disagreement_margins": [round(float(margins[i]), 6) for i in disagreements[:10]],
        "min_reference_margin": float(margins.min()) if len(margins) else 0.0,
        "max_abs_logit_diff_legal": float(delta.max()),
        "mean_abs_logit_diff_legal": float(delta.mean()),
        "p99_abs_logit_diff_legal": float(np.percentile(delta, 99)),
        "recorded_actions_legal": float(chosen_legal.mean()),
        "logit_range_legal": [float(reference[legal].min()), float(reference[legal].max())],
        "gate_greedy_pct": gate,
        "gate_max_abs_logit": logit_bound,
    }
    failures = []
    if not finite_match:
        failures.append("finite/-inf pattern differs from the reference")
    if report["greedy_agreement_pct"] < gate:
        failures.append(f"greedy agreement {report['greedy_agreement_pct']:.3f}% < {gate}%")
    if report["max_abs_logit_diff_legal"] > logit_bound:
        failures.append(f"max |logit diff| {report['max_abs_logit_diff_legal']:.5g} > {logit_bound}")
    if report["recorded_actions_legal"] != 1.0:
        failures.append("some archived recorded actions are illegal under the packed mask")
    report["failures"] = failures
    report["passed"] = not failures
    return report


def onnxruntime_only_check(path: Path, rows: dict, reference: np.ndarray, *,
                           workdir: Path) -> dict:
    """Run the graph in a child that cannot import torch (or triton).

    The child gets a stub directory first on ``sys.path`` holding ``torch.py``,
    ``triton.py`` and ``entity_v2_triton.py`` that raise ``ImportError``, so a
    graph that secretly needed the training stack cannot pass.
    """
    import subprocess
    import tempfile

    path = Path(path).resolve()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="ort-only-", dir=os.fspath(workdir)))
    stub_dir = tmpdir / "stubs"
    stub_dir.mkdir()
    for name in ("torch", "triton", "entity_v2_triton"):
        (stub_dir / f"{name}.py").write_text(
            'raise ImportError("blocked: this verification process is onnxruntime-only")\n'
        )
    payload = tmpdir / "rows.npz"
    np.savez_compressed(payload, obs=rows["obs"][:64], legal_bits=rows["legal_packed"][:64],
                        preview=rows["preview"][:64], reference=reference[:64])
    script = tmpdir / "ortsession_check.py"
    script.write_text(
        "import json, sys\n"
        "import numpy as np\n"
        "import onnxruntime as ort\n"
        "def main():\n"
        "    assert 'torch' not in sys.modules\n"
        "    data = np.load(sys.argv[2])\n"
        "    session = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])\n"
        "    out = session.run(['logits'], {k: data[k] for k in ('obs', 'legal_bits', 'preview')})[0]\n"
        "    legal = np.isfinite(data['reference'])\n"
        "    print(json.dumps({'torch_importable': False,\n"
        "                      'providers': session.get_providers(),\n"
        "                      'max_abs_legal': float(np.abs(out[legal] - data['reference'][legal]).max()),\n"
        "                      'finite_match': bool(np.array_equal(np.isfinite(out), legal))}))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.fspath(stub_dir)
    env["OMP_NUM_THREADS"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, os.fspath(script), os.fspath(path), os.fspath(payload)],
            capture_output=True, text=True, env=env, cwd=os.fspath(tmpdir), timeout=900,
        )
        if proc.returncode != 0:
            raise SystemExit(
                "FAIL: onnxruntime-only replay failed (the graph is not self-contained):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        report = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        import shutil

        shutil.rmtree(tmpdir, ignore_errors=True)
    report["stubbed_imports"] = ["torch", "triton", "entity_v2_triton"]
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--data", default=DEFAULT_DATA,
                        help="glob of archived legend-exit-v1 npz shards")
    parser.add_argument("--rows", type=int, default=512,
                        help="real rows used for the parity gate (>=512 per contract)")
    parser.add_argument("--mask-bitorder", choices=("big", "little"), default="big")
    parser.add_argument("--precision", choices=("fp32", "fp16", "int8"), default="fp32",
                        help="fp16/int8 write a SEPARATE artifact and report their parity")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compare-batch", type=int, default=64,
                        help="chunk size shared by the torch reference and the patched "
                             "scorer, so the comparison is bit-level (BLAS reduction order "
                             "depends on the batch dimension)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the parity gate (export only; never used for release)")
    parser.add_argument("--report", type=Path, default=None,
                        help="write the JSON report here (default: <out>.report.json)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out = Path(os.path.abspath(os.fspath(args.out)))
    torch.set_num_threads(max(1, args.threads))
    started = time.time()

    rows = load_real_rows(args.data, args.rows, seed=args.seed)
    print(f"[rows] {len(rows['obs'])} real rows "
          f"({int(rows['is_battle'].sum())} battle / {int((~rows['is_battle']).sum())} camp) "
          f"from {len(rows['shards'])} archived shards", flush=True)

    graph, info = build_graph(args.checkpoint, bitorder=args.mask_bitorder)

    # Prove the export-safe scorer is the original one, bit for bit.
    reference = reference_logits(graph.backbone, rows, bitorder=args.mask_bitorder,
                                 batch=args.compare_batch)
    _install_export_safe_sparse()
    try:
        patched = forward_chunked(graph.backbone, rows, bitorder=args.mask_bitorder,
                                  batch=args.compare_batch)
    finally:
        _restore_sparse()
    finite = np.isfinite(reference)
    scorer_delta = float(np.abs(patched[finite] - reference[finite]).max())
    if not np.array_equal(np.isfinite(patched), finite) or scorer_delta != 0.0:
        raise SystemExit(
            f"FAIL: export-safe sparse scorer differs from the original "
            f"(max |diff| = {scorer_delta}, finite pattern unchanged = "
            f"{np.array_equal(np.isfinite(patched), finite)})"
        )
    print(f"[scorer] export-safe sparse scorer is bit-identical to "
          f"forward_compact(sparse=True) on {len(reference)} rows "
          f"(max |diff| = {scorer_delta})", flush=True)

    _install_export_safe_sparse()
    try:
        out = export_fp32(graph, args.out, rows, bitorder=args.mask_bitorder)
    finally:
        _restore_sparse()
    audit = graph_audit(out)
    print(f"[export] {out} ({audit['bytes']:,} bytes, {audit['nodes']} nodes, "
          f"domains={audit['custom_domains'] or ['ai.onnx']})", flush=True)

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, args.threads)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(os.fspath(out), options,
                                   providers=["CPUExecutionProvider"])
    dynamism = verify_mask_dynamism(session, rows, bitorder=args.mask_bitorder)
    if not (dynamism["legal_sets_match_mask"] and dynamism["mask_changes_output"]):
        raise SystemExit(f"FAIL: legal mask is not a live input: {dynamism}")
    print(f"[mask] live input confirmed: {dynamism}", flush=True)

    report = {
        "artifact": os.fspath(out),
        "artifact_bytes": audit["bytes"],
        "artifact_mib": round(audit["bytes"] / 2**20, 3),
        "precision": "fp32",
        "graph": audit,
        "mask": dynamism,
        "model": info,
        "export_seconds": round(time.time() - started, 2),
    }

    if not args.no_verify:
        parity = parity_report(session, rows, reference, bitorder=args.mask_bitorder)
        report["parity"] = parity
        print(f"[parity] greedy {parity['greedy_agreement_pct']:.3f}% "
              f"({parity['greedy_agreement_pct_nontrivial']:.3f}% on "
              f"{parity['rows_with_multiple_legal']} multi-legal rows), "
              f"max |logit diff| {parity['max_abs_logit_diff_legal']:.6g}, "
              f"p99 {parity['p99_abs_logit_diff_legal']:.6g}, "
              f"finite_pattern_ok={parity['finite_pattern_matches']}", flush=True)
        if not parity["passed"]:
            raise SystemExit("FAIL: parity gate not met: " + "; ".join(parity["failures"]))

    if args.precision != "fp32":
        variant = out.with_name(out.stem.replace("-fp32", "") + f"-{args.precision}.onnx")
        quantize_variant(out, variant, args.precision)
        variant_audit = {"bytes": os.path.getsize(variant)}
        variant_session = ort.InferenceSession(os.fspath(variant),
                                               providers=["CPUExecutionProvider"])
        variant_parity = parity_report(variant_session, rows, reference,
                                       bitorder=args.mask_bitorder)
        variant_report = {
            "artifact": os.fspath(variant), "precision": args.precision,
            "bytes": variant_audit["bytes"], "parity": variant_parity,
            "source_artifact": os.fspath(out),
            "note": "separately labelled low-precision artifact; the fp32 graph stays the "
                    "contract artifact, this one is measured, never shipped implicitly",
        }
        report["variant"] = {
            "artifact": os.fspath(variant),
            "precision": args.precision,
            "bytes": variant_audit["bytes"],
            "passes_parity_gate": variant_parity["passed"],
            "report": os.fspath(variant) + ".report.json",
        }
        variant_path = Path(os.fspath(variant) + ".report.json")
        variant_path.write_text(json.dumps(
            {"variant": variant_report, "model": info,
             "graph": graph_audit(variant, quantized=args.precision == "int8")},
            indent=2) + "\n")
        print(f"[{args.precision}-report] {variant_path}", flush=True)
        print(f"[{args.precision}] {variant} ({variant_audit['bytes']:,} bytes) "
              f"greedy {variant_parity['greedy_agreement_pct']:.3f}%, "
              f"max |logit diff| {variant_parity['max_abs_logit_diff_legal']:.6g}, "
              f"passes={variant_parity['passed']}", flush=True)

    workdir = Path(out).parent
    only = onnxruntime_only_check(out, rows, reference, workdir=workdir)
    report["onnxruntime_only"] = only
    print(f"[ort-only] {only}", flush=True)

    report_path = args.report or Path(os.fspath(out) + ".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[report] {report_path}", flush=True)
    print(json.dumps({k: report[k] for k in ("artifact", "artifact_bytes", "artifact_mib")},
                     indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
