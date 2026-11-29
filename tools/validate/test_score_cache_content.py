"""Score consumers must revalidate bytes even when all metadata collides."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core import file_integrity
from filters.breakout_quality import ranking_score_store as ranking
from filters.breakout_quality import score_store as runtime
from filters.breakout_quality import pit_fold_provenance as folds
from services.breakout_quality import forward_model_source as forward


PROFILE = "daily_universal_shared_safety_hs_conditional_mfe_full_list_ndcg_pairwise"


@contextmanager
def colliding_metadata():
    # Windows ChangeTime can repeat during rapid rewrites. Force that condition
    # deterministically, including inode/size/mtime, without mocking file bytes.
    def observed(path):
        return (1, 2, 8, 3, 4) if Path(path).exists() else ("missing",)

    with ExitStack() as stack:
        for owner in (file_integrity, ranking, runtime, folds):
            stack.enter_context(patch.object(owner, "file_change_signature", side_effect=observed, create=True))
        yield


class ScoreContentCacheCases(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ranking.clear_selection_point_in_time_ranking_contract_cache()
        ranking.clear_continuous_ranker_oos_score_caches()
        runtime._invalidate_runtime_score_cache_stack()
        self.addCleanup(ranking.clear_selection_point_in_time_ranking_contract_cache)
        self.addCleanup(ranking.clear_continuous_ranker_oos_score_caches)
        self.addCleanup(runtime._invalidate_runtime_score_cache_stack)

    def test_pit_path_cache_reloads_changed_bytes_with_fixed_metadata(self):
        path = self.root / "pit.csv"
        path.write_text(
            "ticker,date,group_index,breakout_quality_score,fold_id,model_information_cutoff\n"
            "2330,2021-01-04,0,0.2,f,2020-12-31\n", encoding="utf-8",
        )
        with colliding_metadata():
            original = ranking.load_selection_point_in_time_score_table_from_path(str(path))
            self.assertIs(original, ranking.load_selection_point_in_time_score_table_from_path(str(path)))
            path.write_bytes(path.read_bytes().replace(b"0.2", b"0.9"))
            changed = ranking.load_selection_point_in_time_score_table_from_path(str(path))
            self.assertEqual(float(changed.iloc[0]["breakout_quality_score"]), 0.9)
            self.assertEqual(float(original.iloc[0]["breakout_quality_score"]), 0.2)

    def test_forward_path_cache_reloads_changed_bytes_with_fixed_metadata(self):
        path = self.root / "forward.csv"
        path.write_text(
            "ticker,date,group_index,model_score,raw_safety_score\n"
            "2330,2021-01-04,0,0.2,0.6\n", encoding="utf-8",
        )
        with colliding_metadata():
            original = ranking.load_continuous_ranker_oos_score_table_from_path(str(path), PROFILE)
            self.assertIs(original, ranking.load_continuous_ranker_oos_score_table_from_path(str(path), PROFILE))
            path.write_bytes(path.read_bytes().replace(b"0.2", b"0.9"))
            changed = ranking.load_continuous_ranker_oos_score_table_from_path(str(path), PROFILE)
            self.assertEqual(float(changed.iloc[0]["model_score"]), 0.9)
            self.assertEqual(float(original.iloc[0]["model_score"]), 0.2)

    def test_forward_contract_revalidates_every_changed_publication_file(self):
        manifest, model, report, score = [self.root / name for name in (
            "manifest.json", "model.pt", ranking.CONTINUOUS_RANKER_REPORT_FILENAME, "scores.csv",
        )]
        for path in (manifest, model, report, score):
            path.write_bytes(b"original")
        with colliding_metadata(), patch.object(
            ranking, "resolve_filter_artifact_paths", return_value=SimpleNamespace(manifest_path=manifest, model_path=model),
        ), patch.object(ranking, "resolve_filter_model_output_dir", return_value=self.root), patch.object(
            ranking, "resolve_continuous_ranker_oos_score_path", return_value=score,
        ), patch.object(ranking, "_load_continuous_ranker_oos_contract_uncached", side_effect=lambda *a, **k: object()) as validate:
            load = lambda: ranking.load_continuous_ranker_oos_contract(str(self.root), "fixture", "fixture", PROFILE)
            previous = load()
            self.assertIs(previous, load())
            for path in (manifest, model, report, score):
                with self.subTest(file=path.name):
                    path.write_bytes(b"modified")
                    current = load()
                    self.assertIsNot(current, previous)
                    previous = current
            self.assertEqual(validate.call_count, 5)

    def test_pit_contract_revalidates_each_changed_aggregate_file(self):
        from filters.breakout_quality import artifact_dependency_registry as dependencies
        paths = tuple(self.root / name for name in ("score.csv", "manifest.json", "coverage.csv", "audit.json"))
        for path in paths:
            path.write_bytes(b'{"x":1}')
        with colliding_metadata(), patch.object(ranking, "_selection_pit_artifact_paths", return_value=paths), patch.object(
            dependencies, "model_upstream_publication_signature", return_value=(),
        ), patch.object(ranking, "pit_fold_file_signatures", return_value=()), patch.object(
            ranking, "_load_selection_point_in_time_ranking_contract_uncached", side_effect=lambda *a, **k: object(),
        ) as validate:
            load = lambda: ranking.load_selection_point_in_time_ranking_contract(str(self.root), "fixture", "fixture", PROFILE)
            previous = load()
            self.assertIs(previous, load())
            for path in paths:
                with self.subTest(file=path.name):
                    path.write_bytes(b'{"x":2}')
                    current = load()
                    self.assertIsNot(current, previous)
                    previous = current
            self.assertEqual(validate.call_count, 5)

    def test_pit_fold_signatures_include_every_referenced_file_content(self):
        directory = self.root / "folds" / "f"
        directory.mkdir(parents=True)
        manifest = {"folds": [{"fold_id": "f", "fold_manifest": {"sha256": "a" * 64},
                    "artifacts": {key: {"sha256": "a" * 64} for key, _ in folds.FOLD_EVIDENCE_FILES if key != "fold_manifest"}}]}
        for _, name in folds.FOLD_EVIDENCE_FILES:
            (directory / name).write_bytes(b"original")
        kwargs = dict(filter_id="fixture", model_architecture="fixture", experiment_profile=PROFILE,
                      manifest=manifest, point_in_time_dir_override=self.root)
        with colliding_metadata():
            before = folds.pit_fold_file_signatures(self.root, **kwargs)
            for _, name in folds.FOLD_EVIDENCE_FILES:
                with self.subTest(file=name):
                    (directory / name).write_bytes(b"modified")
                    after = folds.pit_fold_file_signatures(self.root, **kwargs)
                    self.assertNotEqual(before, after)
                    before = after

    def test_runtime_candidate_cache_revalidates_with_fixed_metadata(self):
        from tools.validate.synthetic_breakout_quality_artifact_cases import _validate_canonical_runtime_score_cache_revision
        rows = []
        with colliding_metadata():
            _validate_canonical_runtime_score_cache_revision(rows, "FIXED_METADATA")
        self.assertTrue(rows)
        self.assertTrue(all(row["status"] == "PASS" for row in rows), rows)

    def test_forward_admission_binding_rejects_changed_bytes_with_fixed_metadata(self):
        model_dir, output_dir = self.root / "model", self.root / "report"
        model_dir.mkdir(); output_dir.mkdir()
        score = output_dir / ranking.resolve_continuous_ranker_oos_score_path(
            self.root, "breakout_quality_v1", "inception_time_v1", PROFILE,
        ).name
        paths = (model_dir / "model.pt", model_dir / "manifest.json",
                 model_dir / "fitted_model_manifest.json", output_dir / ranking.CONTINUOUS_RANKER_REPORT_FILENAME, score)
        for path in paths:
            path.write_bytes(b"original")
        contract = SimpleNamespace(filter_id="breakout_quality_v1", model_architecture="inception_time_v1",
                                   experiment_profile=PROFILE, score_path=score)
        kwargs = dict(score_path=score, filter_id=contract.filter_id, model_architecture=contract.model_architecture,
                      experiment_profile=PROFILE)
        with colliding_metadata(), patch.object(forward, "load_forward_model_source", return_value=(contract, None)):
            for path in paths:
                with self.subTest(file=path.name):
                    binding = forward.load_forward_score_binding(
                        project_root=self.root, filter_id=contract.filter_id, model_architecture=contract.model_architecture,
                        experiment_profile=PROFILE, expected_seed=42, dataset="full", max_tickers=0,
                        model_dir=model_dir, research_output_dir=output_dir,
                    )
                    self.assertIs(binding.verify(**kwargs), contract)
                    path.write_bytes(b"modified")
                    with self.assertRaisesRegex(ValueError, "binding changed"):
                        binding.verify(**kwargs)


if __name__ == "__main__":
    unittest.main()
