"""CPU tests for the tutor ONNX export and latency benchmark (Track B).

Pure CPU and pure NumPy/onnxruntime where possible, so a machine without the
85 MiB checkpoint can still run everything except the two artifact tests,
which skip themselves when the exported file is absent.

Coverage
--------
1. Legal-mask packing: ``big`` and ``little`` orders round-trip against
   ``numpy``, and ``74`` bytes covers all ``592`` actions with no spare bits.
2. The 74-byte layout has no padding, so ``pack`` -> ``unpack`` is lossless for
   every one-hot action, including the last action (591).
3. The export-safe sparse scorer is bit-identical to
   ``EntityV2._score_sparse_legal`` on a tiny model - the property the exporter
   relies on and the reason it can swap the routine at all.
4. The exported graph is standard ONNX only: no custom domains, no forbidden
   token (``triton``/``flash``/``aten::``/``com.microsoft``/cuda), CPU-only ops.
5. The legal mask is a live input: two different masks over identical ``obs``
   and ``preview`` produce different legal sets.  This is the regression test
   for a traced graph with baked ``ScatterND`` indices.
6. Dynamic batch: the same session serves batch 1, 3 and 7.
7. Parity on real archived rows, when the artifact and shards are present:
   greedy agreement >= 99.5% and max |logit diff| <= 0.01.
8. ``bench_tutor`` plumbing: input factory dtypes/shapes, artifact parsing,
   Markdown table shape, and that the memory helpers do not crash.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_tutor  # noqa: E402
import export_tutor_onnx as exporter  # noqa: E402
from entity_v2 import ACTION_COUNT, EntityV2  # noqa: E402
from train_offline import make_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / ".local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx"
SHARDS = ROOT / ".local/offline-training/p7-p2-ablation/archive/exit-search-data-v1/shard-*.npz"
HAVE_ORT = importlib.util.find_spec("onnxruntime") is not None


def tiny_backbone(seed: int = 3) -> EntityV2:
    torch.manual_seed(seed)
    adapter = make_policy("entity_v2", {
        "d_model": 32, "layers": 2, "heads": 2, "ffn_width": 64,
        "preview_dim": 10, "use_entity_priors": False,
    })
    adapter.eval()
    for parameter in adapter.parameters():
        parameter.requires_grad_(False)
    return adapter.backbone


def tiny_rows(count: int = 4, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, 5, size=(count, exporter.OBS_FIELDS), dtype=np.int32)
    obs[:, 0] = 0
    legal = np.zeros((count, ACTION_COUNT), dtype=bool)
    legal[:, 0] = True
    legal[:, 7] = True
    legal[:, 216] = True
    legal[:, 591] = (np.arange(count) % 2 == 0)
    for row in range(count):
        legal[row, 95 + row] = True
    if count > 1:
        legal[1] = False
        legal[1, 94:97] = True
    preview = np.zeros((count, ACTION_COUNT, exporter.PREVIEW_DIM), dtype=np.int16)
    preview[:, :94] = rng.integers(-3, 12, size=(count, 94, exporter.PREVIEW_DIM))
    return {
        "obs": obs,
        "legal_packed": exporter.pack_legal(legal),
        "preview": preview,
        "action": np.where(legal.any(axis=1), legal.argmax(axis=1), 0),
        "is_battle": np.zeros(count, dtype=bool),
        "shards": [],
        "legal": legal,
    }


class LegalMaskPacking(unittest.TestCase):
    def test_layout_covers_592_actions_with_no_spare_bits(self):
        self.assertEqual(ACTION_COUNT, 592)
        self.assertEqual(exporter.LEGAL_BYTES, 74)
        self.assertEqual(exporter.LEGAL_BYTES * 8, ACTION_COUNT)

    def test_one_hot_round_trip_every_action(self):
        legal = np.eye(ACTION_COUNT, dtype=bool)
        for order in ("big", "little"):
            with self.subTest(order=order):
                packed = exporter.pack_legal(legal, order)
                self.assertEqual(packed.shape, (ACTION_COUNT, 74))
                self.assertEqual(packed.dtype, np.uint8)
                back = exporter.unpack_legal(packed, order)
                np.testing.assert_array_equal(back, legal)

    def test_big_order_matches_numpy_packbits(self):
        legal = np.random.default_rng(5).random((8, ACTION_COUNT)) < 0.1
        np.testing.assert_array_equal(exporter.pack_legal(legal, "big"),
                                      np.packbits(legal, axis=1))

    def test_little_order_is_lsb_first(self):
        legal = np.zeros((1, ACTION_COUNT), dtype=bool)
        legal[0, 0] = True
        legal[0, 8] = True
        big = exporter.pack_legal(legal, "big")
        little = exporter.pack_legal(legal, "little")
        self.assertEqual(int(big[0, 0]), 0b10000000)
        self.assertEqual(int(little[0, 0]), 0b00000001)
        self.assertEqual(int(big[0, 1]), 0b10000000)
        self.assertEqual(int(little[0, 1]), 0b00000001)

    def test_the_two_orders_disagree(self):
        legal = np.zeros((1, ACTION_COUNT), dtype=bool)
        legal[0, 3] = True
        self.assertNotEqual(int(exporter.pack_legal(legal, "big")[0, 0]),
                            int(exporter.pack_legal(legal, "little")[0, 0]))

    def test_rejects_wrong_shapes(self):
        with self.assertRaises(ValueError):
            exporter.pack_legal(np.zeros((2, 93), dtype=bool))
        with self.assertRaises(ValueError):
            exporter.unpack_legal(np.zeros((2, 93), dtype=np.uint8))

    def test_unpack_table_is_a_permutation_per_byte(self):
        for order in ("big", "little"):
            table = exporter.unpack_table(order)
            self.assertEqual(tuple(table.shape), (256, 8))
            self.assertEqual(table.dtype, torch.bool)
            # Each byte expands to exactly its popcount bits.
            for byte in (0, 1, 0b10101010, 0xFF):
                self.assertEqual(int(table[byte].sum()), bin(byte).count("1"))


class ExportSafeScorer(unittest.TestCase):
    """The exporter swaps ``_score_sparse_legal``; prove the swap is a no-op."""

    @classmethod
    def setUpClass(cls):
        cls.backbone = tiny_backbone()
        cls.rows = tiny_rows(4)

    def _score(self, patched: bool) -> np.ndarray:
        obs = torch.from_numpy(self.rows["obs"]).long()
        legal = torch.from_numpy(self.rows["legal"])
        preview = torch.from_numpy(self.rows["preview"])
        if patched:
            exporter._install_export_safe_sparse()
        try:
            with torch.no_grad():
                logits = self.backbone.forward_compact(
                    obs, legal, sparse=True, canonical_board=False,
                    preview_dense=preview,
                )[0]
        finally:
            exporter._restore_sparse()
        return logits.float().numpy()

    def test_patched_scorer_is_bit_identical(self):
        original = self._score(patched=False)
        patched = self._score(patched=True)
        np.testing.assert_array_equal(patched, original)

    def test_restore_puts_the_original_method_back(self):
        self.assertIs(EntityV2._score_sparse_legal, exporter._ORIGINAL_SPARSE)

    def test_illegal_actions_stay_negative_infinity(self):
        logits = self._score(patched=True)
        legal = self.rows["legal"]
        self.assertTrue(np.isneginf(logits[~legal]).all())
        self.assertTrue(np.isfinite(logits[legal]).all())

    def test_patched_scorer_handles_an_all_illegal_row(self):
        """A finished slot has an empty mask; the scatter must not invent scores."""
        rows = tiny_rows(2)
        rows["legal"][0] = False
        rows["legal_packed"] = exporter.pack_legal(rows["legal"])
        obs = torch.from_numpy(rows["obs"]).long()
        legal = torch.from_numpy(rows["legal"])
        preview = torch.from_numpy(rows["preview"])
        exporter._install_export_safe_sparse()
        try:
            with torch.no_grad():
                logits = self.backbone.forward_compact(
                    obs, legal, sparse=True, preview_dense=preview)[0]
        finally:
            exporter._restore_sparse()
        self.assertTrue(np.isneginf(logits[0]).all())
        self.assertTrue(np.isfinite(logits[1][rows["legal"][1]]).all())


class ExportMechanics(unittest.TestCase):
    """Export a tiny graph so the contract is tested without the 85 MiB model."""

    @classmethod
    def setUpClass(cls):
        if not HAVE_ORT:
            raise unittest.SkipTest("onnxruntime is not installed")
        import onnxruntime  # noqa: F401

        cls.tmp = tempfile.TemporaryDirectory(prefix="tutor-export-")
        cls.dir = Path(cls.tmp.name)
        cls.backbone = tiny_backbone()
        cls.rows = tiny_rows(7)
        exporter._install_export_safe_sparse()
        try:
            cls.graph = exporter.TutorPolicyGraph(cls.backbone, bitorder="big").eval()
            cls.path = exporter.export_fp32(cls.graph, cls.dir / "tiny-fp32.onnx",
                                            cls.rows, bitorder="big")
        finally:
            exporter._restore_sparse()
        import onnxruntime as ort

        cls.session = ort.InferenceSession(os.fspath(cls.path),
                                           providers=["CPUExecutionProvider"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_graph_audit_is_standard_onnx_only(self):
        report = exporter.graph_audit(self.path)
        self.assertEqual(report["custom_domains"], [])
        self.assertEqual(report["non_standard_ops"], [])
        self.assertEqual(report["forbidden_token_hits"], [])
        self.assertIn("MatMul", report["ops"])

    def test_graph_has_no_triton_or_flash_attention_custom_op(self):
        raw = Path(self.path).read_bytes().lower()
        for token in (b"triton", b"flash_attn", b"flash-attn", b"aten::", b"com.microsoft"):
            self.assertNotIn(token, raw, f"{token!r} leaked into the exported graph")

    def test_input_and_output_names_and_dtypes(self):
        inputs = {entry.name: entry for entry in self.session.get_inputs()}
        outputs = {entry.name: entry for entry in self.session.get_outputs()}
        self.assertEqual(sorted(inputs), ["legal_bits", "obs", "preview"])
        self.assertEqual(sorted(outputs),
                         ["battle_logit", "campaign_logit", "future_clear", "logits"])
        self.assertEqual(inputs["obs"].type, "tensor(int32)")
        self.assertEqual(inputs["legal_bits"].type, "tensor(uint8)")
        self.assertEqual(inputs["preview"].type, "tensor(int16)")
        self.assertEqual(outputs["logits"].type, "tensor(float)")
        self.assertEqual(inputs["obs"].shape[1], 448)
        self.assertEqual(inputs["legal_bits"].shape[1], 74)
        self.assertEqual(inputs["preview"].shape[1:], [592, 10])
        self.assertEqual(outputs["logits"].shape[1], "ScatterNDlogits_dim_1")

    def test_dynamic_batch(self):
        for batch in (1, 3, 7):
            with self.subTest(batch=batch):
                logits = self.session.run(["logits"], {
                    "obs": self.rows["obs"][:batch],
                    "legal_bits": self.rows["legal_packed"][:batch],
                    "preview": self.rows["preview"][:batch],
                })[0]
                self.assertEqual(logits.shape, (batch, ACTION_COUNT))

    def test_legal_mask_is_a_live_input(self):
        report = exporter.verify_mask_dynamism(self.session, self.rows, bitorder="big")
        self.assertTrue(report["legal_sets_match_mask"], report)
        self.assertTrue(report["mask_changes_output"], report)

    def test_baked_mask_would_be_caught(self):
        """A graph traced with one mask must fail ``verify_mask_dynamism``."""
        class FixedMask(torch.nn.Module):
            def __init__(self, logits: np.ndarray):
                super().__init__()
                self.register_buffer("logits", torch.from_numpy(logits))

            def forward(self, obs, legal_bits, preview):
                # Touch every input: TorchScript drops unused trace inputs, and
                # this fixture must keep the full three-input signature.
                batch = obs.shape[0]
                zero = (obs.sum(dim=1, keepdim=True) * 0.0
                        + legal_bits.to(torch.float32).sum(dim=1, keepdim=True) * 0.0
                        + preview.to(torch.float32).sum(dim=(1, 2), keepdim=True) * 0.0)
                return self.logits.expand(batch, -1) + zero

        baked = np.zeros((1, ACTION_COUNT), dtype=np.float32)
        baked[0, :3] = 1.0
        model = FixedMask(baked).eval()
        path = self.dir / "baked.onnx"
        with torch.no_grad():
            torch.onnx.export(
                model, (torch.from_numpy(self.rows["obs"][:1]),
                        torch.from_numpy(self.rows["legal_packed"][:1]),
                        torch.from_numpy(self.rows["preview"][:1])),
                os.fspath(path), input_names=["obs", "legal_bits", "preview"],
                output_names=["logits"], opset_version=exporter.OPSET,
                dynamic_axes={"obs": {0: "batch"}, "legal_bits": {0: "batch"},
                              "preview": {0: "batch"}, "logits": {0: "batch"}},
                dynamo=False,
            )
        import onnxruntime as ort

        session = ort.InferenceSession(os.fspath(path),
                                       providers=["CPUExecutionProvider"])
        report = exporter.verify_mask_dynamism(session, self.rows, bitorder="big")
        self.assertFalse(report["legal_sets_match_mask"])
        self.assertFalse(report["mask_changes_output"])

    def test_reference_and_graph_agree_on_tiny_model(self):
        reference = exporter.reference_logits(self.backbone, self.rows, batch=7)
        report = exporter.parity_report(self.session, self.rows, reference, batch=7,
                                        bitorder="big")
        self.assertTrue(report["finite_pattern_matches"])
        self.assertGreaterEqual(report["greedy_agreement_pct"], 99.5)
        self.assertLess(report["max_abs_logit_diff_legal"], 1e-3)
        self.assertEqual(report["recorded_actions_legal"], 1.0)
        self.assertTrue(report["passed"], report["failures"])

    def test_parity_report_rejects_a_broken_graph(self):
        reference = exporter.reference_logits(self.backbone, self.rows, batch=7)
        corrupted = reference + 5.0
        report = exporter.parity_report(self.session, self.rows, corrupted, batch=7,
                                        bitorder="big")
        self.assertFalse(report["passed"])
        self.assertTrue(report["failures"])

    def test_onnxruntime_only_replay_is_self_contained(self):
        reference = exporter.reference_logits(self.backbone, self.rows, batch=7)
        report = exporter.onnxruntime_only_check(self.path, self.rows, reference,
                                                 workdir=self.dir)
        self.assertEqual(report["providers"], ["CPUExecutionProvider"])
        self.assertFalse(report["torch_importable"])
        self.assertTrue(report["finite_match"])

    def test_little_bitorder_export_matches_a_little_order_mask(self):
        """The Rust writer (`pack_row[a>>3] |= 1 << (a&7)`) is LSB-first.

        The contract freezes the big-endian pack, but an FFI that reuses the
        Rust writer must be able to get a matching graph without editing the
        exporter, so both orders are exercised end to end.
        """
        graph = exporter.TutorPolicyGraph(self.backbone, bitorder="little").eval()
        rows = dict(self.rows)
        rows["legal_packed"] = exporter.pack_legal(self.rows["legal"], "little")
        exporter._install_export_safe_sparse()
        try:
            path = exporter.export_fp32(graph, self.dir / "tiny-little.onnx",
                                        rows, bitorder="little")
        finally:
            exporter._restore_sparse()
        import onnxruntime as ort

        session = ort.InferenceSession(os.fspath(path),
                                       providers=["CPUExecutionProvider"])
        report = exporter.verify_mask_dynamism(session, rows, bitorder="little")
        self.assertTrue(report["legal_sets_match_mask"], report)
        reference = exporter.reference_logits(self.backbone, rows, bitorder="little",
                                              batch=7)
        parity = exporter.parity_report(session, rows, reference, bitorder="little",
                                        batch=7)
        self.assertTrue(parity["passed"], parity["failures"])

    def test_unsupported_precision_is_rejected(self):
        with self.assertRaises(ValueError):
            exporter.quantize_variant(self.path, self.dir / "x.onnx", "int4")


class CheckpointContract(unittest.TestCase):
    """The real checkpoint's shape, read-only, no export."""

    def test_checkpoint_matches_the_tutor_contract(self):
        path = ROOT / exporter.DEFAULT_CHECKPOINT
        if not path.is_file():
            self.skipTest(f"{path} is not present")
        from train_offline import checkpoint_model, load_checkpoint

        backbone = checkpoint_model(load_checkpoint(path)).backbone
        config = backbone.config
        self.assertEqual(int(config.obs_fields), 448)
        self.assertEqual(int(config.action_count), 592)
        self.assertEqual(int(config.preview_dim), exporter.PREVIEW_DIM)
        self.assertTrue(hasattr(backbone, "forward_compact"))

    def test_load_checkpoint_is_train_offline_not_entity_v2(self):
        self.assertIs(exporter.load_checkpoint.__module__, "train_offline")
        self.assertIs(exporter.checkpoint_model.__module__, "train_offline")


@unittest.skipUnless(HAVE_ORT, "onnxruntime is not installed")
class RealArtifactParity(unittest.TestCase):
    """The release gate, on the shipped artifact and real rows."""

    def setUp(self):
        if not ARTIFACT.is_file():
            self.skipTest(f"{ARTIFACT} has not been exported")
        import glob

        if not glob.glob(str(SHARDS)):
            self.skipTest("archived legend-exit-v1 shards are not present")

    def test_exported_artifact_is_standard_onnx_cpu_only(self):
        report = exporter.graph_audit(ARTIFACT)
        self.assertGreater(report["bytes"], 1_000_000)
        self.assertEqual(report["custom_domains"], [])
        self.assertEqual(report["non_standard_ops"], [])
        self.assertEqual(report["forbidden_token_hits"], [])

    def test_parity_gate_on_512_real_rows(self):
        import onnxruntime as ort

        rows = exporter.load_real_rows(str(SHARDS), 512)
        self.assertEqual(len(rows["obs"]), 512)
        self.assertGreater(int(rows["is_battle"].sum()), 0)
        self.assertGreater(int((~rows["is_battle"]).sum()), 0)
        from train_offline import checkpoint_model, load_checkpoint

        backbone = checkpoint_model(load_checkpoint(ROOT / exporter.DEFAULT_CHECKPOINT)).backbone
        reference = exporter.reference_logits(backbone, rows)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(os.fspath(ARTIFACT), options,
                                       providers=["CPUExecutionProvider"])
        report = exporter.parity_report(session, rows, reference, bitorder="big")
        self.assertTrue(report["finite_pattern_matches"], report)
        self.assertGreaterEqual(report["greedy_agreement_pct"], 99.5, report)
        self.assertLessEqual(report["max_abs_logit_diff_legal"], 0.01, report)
        self.assertEqual(report["recorded_actions_legal"], 1.0)
        self.assertTrue(report["passed"], report["failures"])

    def test_mask_is_live_on_the_real_artifact(self):
        import onnxruntime as ort

        rows = exporter.load_real_rows(str(SHARDS), 8)
        session = ort.InferenceSession(os.fspath(ARTIFACT),
                                       providers=["CPUExecutionProvider"])
        report = exporter.verify_mask_dynamism(session, rows, bitorder="big")
        self.assertTrue(report["legal_sets_match_mask"], report)
        self.assertTrue(report["mask_changes_output"], report)


class BenchmarkPlumbing(unittest.TestCase):
    def test_input_factory_shapes_and_dtypes(self):
        for batch in (1, 8):
            inputs = bench_tutor.make_inputs(batch)
            self.assertEqual(inputs["obs"].shape, (batch, bench_tutor.OBS_FIELDS))
            self.assertEqual(inputs["obs"].dtype, np.int32)
            self.assertEqual(inputs["legal_bits"].shape, (batch, bench_tutor.LEGAL_BYTES))
            self.assertEqual(inputs["legal_bits"].dtype, np.uint8)
            self.assertEqual(inputs["preview"].shape,
                             (batch, bench_tutor.ACTION_COUNT, bench_tutor.PREVIEW_DIM))
            self.assertEqual(inputs["preview"].dtype, np.int16)
            legal = exporter.unpack_legal(inputs["legal_bits"])
            self.assertTrue(legal.any(axis=1).all())
            self.assertTrue(legal[:, 0].all())

    def test_input_factory_is_deterministic(self):
        first = bench_tutor.make_inputs(4)
        second = bench_tutor.make_inputs(4)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_artifact_spec_parsing(self):
        label, path = bench_tutor.parse_artifact("int8=/tmp/a/b/c.onnx")
        self.assertEqual(label, "int8")
        self.assertEqual(path, Path("/tmp/a/b/c.onnx"))
        label, path = bench_tutor.parse_artifact("/tmp/a/d.onnx")
        self.assertEqual(label, "d")

    def test_markdown_table_has_a_row_per_cell(self):
        cells = [{
            "label": "fp32", "threads": 1, "batch": 1, "forward_p50_ms": 8.0,
            "forward_p95_ms": 8.5, "forward_p99_ms": 9.0, "decision_p50_ms": 9.0,
            "decision_p95_ms": 9.5,
        }]
        table = bench_tutor.markdown(cells, gate=30.0)
        self.assertIn("| artifact | threads | batch |", table)
        self.assertIn("PASS", table)
        self.assertEqual(len(table.strip().splitlines()), 3)
        # The gate is a one-decision gate: batch 8/32 must not be labelled.
        cells[0]["batch"] = 8
        self.assertIn("n/a", bench_tutor.markdown(cells, gate=30.0))

    def test_memory_status_returns_bytes_or_none(self):
        status = bench_tutor.memory_status()
        self.assertIn("rss_bytes", status)
        self.assertIn("peak_rss_bytes", status)
        for value in status.values():
            self.assertTrue(value is None or (isinstance(value, int) and value > 0))

    def test_percentile_matches_numpy(self):
        values = list(range(100))
        self.assertAlmostEqual(bench_tutor.percentile(values, 50), 49.5)
        self.assertAlmostEqual(bench_tutor.percentile(values, 95), 94.05)


if __name__ == "__main__":
    unittest.main()
