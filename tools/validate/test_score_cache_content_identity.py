"""Warm score/FIT caches must verify bytes even when metadata hints collide."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from core import file_integrity
from filters.breakout_quality import binary_pit_score_store as binary
from filters.breakout_quality import strategy_score_projection as projection
from filters.breakout_quality import workflow_runtime_score_store as workflow
from filters.breakout_quality.artifacts import build_file_manifest
from services.breakout_quality import fitted_model_artifacts as fitted


class ScoreCacheContentIdentityTests(unittest.TestCase):
    def test_permission_denial_survives_fallback_only_for_strict_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            path.write_bytes(b"ok")
            def probe():
                with file_integrity.read_only_file_observation_scope(), \
                        patch.object(file_integrity, "file_change_signature", side_effect=PermissionError):
                    with self.assertRaises(PermissionError):
                        file_integrity.file_content_signature(path)

            with file_integrity.read_only_file_observation_scope():
                probe()
            with self.assertRaisesRegex(PermissionError, "evidence.json"):
                with file_integrity.read_only_file_observation_scope(require_access=True):
                    probe()
            with file_integrity.read_only_file_observation_scope(require_access=True):
                self.assertEqual(file_integrity.file_content_signature(path.with_suffix(".missing")), ("missing",))
                self.assertTrue(file_integrity.compute_file_sha256(path))

    def test_snapshot_stage_lifetime_and_windows_directory_inheritance(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest = Path(tmp) / "latest"
            latest.mkdir()
            with ExitStack() as stack:
                if os.name == "nt":
                    stack.enter_context(patch.object(file_integrity.tempfile, "TemporaryDirectory",
                                        side_effect=AssertionError("Private ACL would follow published files")))
                with file_integrity._latest_snapshot_stage(latest) as stage:
                    self.assertEqual(stage.parent, latest if os.name == "nt" else latest.parent)
                self.assertFalse(stage.exists())
                file_integrity.publish_latest_snapshot(latest, (("result.json", b"ok"),))
                self.assertEqual((latest / "result.json").read_bytes(), b"ok")

    def test_parallel_read_only_guard_rehashes_every_file_with_colliding_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'{index}.bin' for index in range(3)]
            for path in paths:
                path.write_bytes(b'before')
            with patch.object(file_integrity, 'file_change_signature', return_value=('collision',)), \
                 patch('config.runtime.READ_ONLY_CONTENT_HASH_WORKERS', 2):
                with self.assertRaisesRegex(RuntimeError, 'read-only content observation'):
                    with file_integrity.read_only_file_observation_scope():
                        for path in paths:
                            file_integrity.file_content_signature(path)
                        paths[1].write_bytes(b'after!')

    def test_read_only_signature_preserves_missing_file_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.bin'
            with file_integrity.read_only_file_observation_scope():
                self.assertEqual(file_integrity.file_content_signature(path), ('missing',))
                with self.assertRaises(FileNotFoundError):
                    file_integrity.compute_observed_file_sha256(path)
                path.write_bytes(b'now present')
                self.assertNotEqual(file_integrity.file_content_signature(path), ('missing',))

    def test_read_only_view_checks_same_metadata_rewrite_before_returning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.bin"
            path.write_bytes(b"before")
            with patch.object(file_integrity, "file_change_signature", return_value=("collision",)):
                with self.assertRaisesRegex(RuntimeError, "read-only content observation"):
                    with file_integrity.read_only_file_observation_scope():
                        initial = file_integrity.compute_observed_file_sha256(path)
                        path.write_bytes(b"after!")
                        # Intermediate projections belong to the unpublished view.
                        self.assertEqual(file_integrity.compute_file_sha256(path), initial)
                self.assertNotEqual(file_integrity.compute_observed_file_sha256(path), initial)

    def test_read_only_view_deduplicates_reads_and_rehashes_at_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.bin"
            path.write_bytes(b"same")
            with patch.object(file_integrity, "_read_file_sha256",
                              wraps=file_integrity._read_file_sha256) as read:
                with file_integrity.read_only_file_observation_scope():
                    initial = file_integrity.compute_observed_file_sha256(path)
                    with file_integrity.read_only_file_observation_scope():
                        self.assertEqual(file_integrity.compute_file_sha256(path), initial)
                    self.assertEqual(read.call_count, 1)
                self.assertEqual(read.call_count, 2)
                file_integrity.compute_observed_file_sha256(path)
                self.assertEqual(read.call_count, 3)

    def test_failed_read_only_view_does_not_leak_into_mutable_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.bin"
            path.write_bytes(b"before")
            with self.assertRaisesRegex(ValueError, "stop"):
                with file_integrity.read_only_file_observation_scope():
                    initial = file_integrity.compute_file_sha256(path)
                    raise ValueError("stop")
            path.write_bytes(b"after!")
            self.assertNotEqual(file_integrity.compute_file_sha256(path), initial)

    def setUp(self):
        for cache in (binary.load_binary_point_in_time_score_table,
                      workflow.load_workflow_runtime_score_bundle,
                      fitted._cached_fitting_cache_header,
                      projection._selection_pit_projection_cached):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

    @staticmethod
    def _rewrite(path, old, new):
        before = path.stat()
        content = path.read_bytes()
        changed = content.replace(old, new)
        if changed == content or len(changed) != len(content):
            raise AssertionError("fixture must change same-size bytes")
        path.write_bytes(changed)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    @staticmethod
    def _collisions(owner):
        stack = ExitStack()
        observe = lambda p: ("collision",) if Path(p).is_file() else ("missing",)
        stack.enter_context(patch.object(file_integrity, "file_change_signature", side_effect=observe))
        stack.enter_context(patch.object(owner, "file_change_signature", side_effect=observe, create=True))
        return stack

    @staticmethod
    def _binary(root, *, hashed):
        scores = root / "scores.csv"
        scores.write_text("ticker,date,group_index,dl_quality_score,fold_id,model_information_cutoff\n"
                          "2330,2020-01-02,1,0.7,fold1,2020-01-01\n", encoding="utf-8")
        manifest = root / "manifest.json"
        record = {"row_count": 1}
        if hashed:
            record["sha256"] = file_integrity.compute_file_sha256(scores)
        manifest.write_text(json.dumps({"schema_type": "binary_point_in_time_scores",
            "score_table": record, "score_period": {"start": "2020-01-02", "end": "2020-01-02"}}))
        return manifest, scores

    def test_binary_warm_cache_rejects_score_hash_corruption(self):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(binary):
            manifest, scores = self._binary(Path(tmp), hashed=True)
            binary.load_binary_point_in_time_score_table(str(manifest), str(scores))
            self._rewrite(scores, b"0.7", b"0.2")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                binary.load_binary_point_in_time_score_table(str(manifest), str(scores))

    def test_binary_legacy_warm_cache_reloads_changed_score(self):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(binary):
            manifest, scores = self._binary(Path(tmp), hashed=False)
            binary.load_binary_point_in_time_score_table(str(manifest), str(scores))
            self._rewrite(scores, b"0.7", b"0.2")
            table, _ = binary.load_binary_point_in_time_score_table(str(manifest), str(scores))
            self.assertEqual(float(table.iloc[0, 0]), 0.2)

    def test_binary_warm_cache_revalidates_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(binary):
            manifest, scores = self._binary(Path(tmp), hashed=True)
            binary.load_binary_point_in_time_score_table(str(manifest), str(scores))
            self._rewrite(manifest, b'"row_count": 1', b'"row_count": 2')
            with self.assertRaisesRegex(ValueError, "row_count"):
                binary.load_binary_point_in_time_score_table(str(manifest), str(scores))

    @staticmethod
    def _workflow(root):
        paths = {name: root / filename for name, filename in (
            ("manifest", "runtime_manifest.json"), ("score", "scores.csv"),
            ("unavailable", "unavailable.csv"))}
        paths["score"].write_text("ticker,date,model_score\n2330,2020-01-02,0.7\n")
        paths["unavailable"].write_text("ticker,date,reason\n")
        model = root / "model.bin"
        model.write_bytes(b"model0")
        upstream = root / "upstream.json"
        upstream.write_text("{}")
        record = lambda p: {"sha256": file_integrity.compute_file_sha256(p)}
        paths["manifest"].write_text(json.dumps({"filter_id": "f", "model_architecture": "m",
            "experiment_profile": "p", "runtime_eligibility": {"eligible": True,
                "scope": workflow.RUNTIME_SCOPE_WORKFLOW,
                "causal_information_contract": "same_day_and_earlier_ohlcv_only"},
            "model_identity": {"model_checkpoint": record(model), "model_information_cutoff": "2020-01-01"},
            "score_table": {**record(paths["score"]), "columns": ["ticker", "date", "model_score"],
                            "key_columns": ["ticker", "date"], "row_count": 1},
            "conservative_unscorable_events": record(paths["unavailable"]),
            "shared_group_score_broadcast": True}))
        return paths, SimpleNamespace(model_path=model, manifest_path=upstream)

    def _workflow_corruption(self, target):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(workflow):
            paths, upstream = self._workflow(Path(tmp))
            loader = Mock(return_value=SimpleNamespace(model_information_cutoff="2020-01-01", manifest={}))
            with patch.object(workflow, "resolve_workflow_runtime_score_paths", return_value=paths), \
                 patch.object(workflow, "resolve_filter_artifact_paths", return_value=upstream), \
                 patch.object(workflow, "load_continuous_ranker_oos_contract", loader):
                kwargs = dict(project_root=tmp, filter_id="f", model_architecture="m", experiment_profile="p")
                first = workflow.load_workflow_runtime_score_bundle(**kwargs)
                self.assertEqual(float(first["score_lookup"].iloc[0, 0]), 0.7)
                if target == "score":
                    self._rewrite(paths["score"], b"0.7", b"0.2")
                else:
                    self._rewrite(upstream.model_path, b"model0", b"model1")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    workflow.load_workflow_runtime_score_bundle(**kwargs)

    def test_workflow_warm_cache_rejects_score_hash_corruption(self):
        self._workflow_corruption("score")

    def test_workflow_warm_cache_rechecks_source_model(self):
        self._workflow_corruption("model")

    def test_fit_locator_rechecks_changed_manifest_contract(self):
        original = {"fold_id": "fixture", "experiment_profile": "daily_universal_no_time_full_list_ndcg_pairwise",
            "seed": 42, "model_information_cutoff": "2020-12-31", "planned_periods": {},
            "observed_periods": {}, "group_counts": {}, "event_row_counts": {},
            "training_settings": {"batch_size": 128, "learning_rate": 0.001,
                                  "train_prefetch_batches": 0, "train_prefetch_workers": 1}}
        expected = deepcopy(original)
        expected["training_settings"].update(train_prefetch_batches=8, train_prefetch_workers=4)
        with tempfile.TemporaryDirectory() as tmp, self._collisions(fitted):
            cache = Path(tmp)
            entry = cache / fitted.fold_training_identity(original)
            entry.mkdir()
            model = entry / fitted.DEFAULT_MODEL_FILENAME
            model.write_bytes(b"model0")
            manifest = entry / "manifest.json"
            manifest.write_text(json.dumps({**original, "artifacts": {"checkpoint": build_file_manifest(model)}}))
            self.assertEqual(fitted.resource_equivalent_fitting_cache_entry(cache, expected), entry)
            with patch.object(Path, "read_text", side_effect=AssertionError("unchanged header reparsed")):
                self.assertEqual(fitted.resource_equivalent_fitting_cache_entry(cache, expected), entry)
            self._rewrite(manifest, b"0.001", b"0.002")
            self.assertEqual(fitted.resource_equivalent_fitting_cache_entry(cache, expected),
                             cache / fitted.fold_training_identity(expected))

    def test_projection_rejects_same_metadata_mutation_during_cached_lookup(self):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(projection):
            scores = Path(tmp) / "scores.csv"
            scores.write_text("ticker,date,breakout_quality_score,fold_id,group_index,model_information_cutoff\n"
                              "2330,2020-01-02,0.7,fold1,1,2020-01-01\n")
            kwargs = dict(score_path=scores, score_source="selection_point_in_time",
                          columns=("breakout_quality_score",))
            first = projection.compute_score_projection_sha256s(**kwargs)
            cached = projection._selection_pit_projection_cached
            def mutate(*args, **kw):
                answer = cached(*args, **kw)
                self._rewrite(scores, b"0.7", b"0.2")
                return answer
            with patch.object(projection, "_selection_pit_projection_cached", side_effect=mutate):
                with self.assertRaises((ValueError, RuntimeError)):
                    projection.compute_score_projection_sha256s(**kwargs)
            self.assertNotEqual(projection.compute_score_projection_sha256s(**kwargs), first)

    def test_projection_rechecks_bytes_after_disk_cache_lookup(self):
        with tempfile.TemporaryDirectory() as tmp, self._collisions(projection):
            root = Path(tmp)
            scores = root / "scores.csv"
            scores.write_text("ticker,date,breakout_quality_score,fold_id,group_index,model_information_cutoff\n"
                              "2330,2020-01-02,0.7,fold1,1,2020-01-01\n")
            kwargs = dict(score_path=scores, score_source="selection_point_in_time",
                          columns=("breakout_quality_score",), projection_cache_dir=root / "derived")
            projection.compute_score_projection_sha256s(**kwargs)
            read = projection._read_projection_cache
            def mutate(*args, **kw):
                answer = read(*args, **kw)
                self.assertIsNotNone(answer)
                self._rewrite(scores, b"0.7", b"0.2")
                return answer
            with patch.object(projection, "_read_projection_cache", side_effect=mutate):
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    projection.compute_score_projection_sha256s(**kwargs)


if __name__ == "__main__":
    unittest.main()
