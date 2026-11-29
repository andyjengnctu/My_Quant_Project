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

    def test_explicit_canonical_pit_directory_keeps_audit_in_output_domain(self):
        args = (self.root, "breakout_quality_v1", "inception_time_v1", PROFILE)
        canonical = ranking._selection_pit_artifact_paths(*args)
        self.assertNotEqual(canonical[0].parent, canonical[3].parent)
        for directory in (canonical[0].parent, canonical[0].parent.relative_to(self.root)):
            with self.subTest(directory=directory):
                self.assertEqual(ranking._selection_pit_artifact_paths(*args, directory), canonical)

    def test_isolated_pit_directory_preserves_its_own_colocated_audit(self):
        args = (self.root, "breakout_quality_v1", "inception_time_v1", PROFILE)
        isolated = self.root / "isolated_publication"
        for directory in (isolated, isolated.relative_to(self.root)):
            with self.subTest(directory=directory):
                paths = ranking._selection_pit_artifact_paths(*args, directory)
                self.assertEqual({path.parent for path in paths}, {isolated})
                self.assertNotEqual(paths[3], ranking._selection_pit_artifact_paths(*args)[3])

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

    def _replay_lookup_fixture(self):
        path = self.root / "replay_scores.csv"
        path.write_text(
            "ticker,date,group_index,breakout_quality_score,raw_safety_score,fold_id,model_information_cutoff\n"
            "2330,2021-01-04,0,0.2,0.7,f,2020-12-31\n", encoding="utf-8",
        )
        kwargs = dict(project_root=str(self.root), ticker="2330", signal_date="2021-01-04",
                      filter_id="fixture", model_architecture="fixture", experiment_profile=PROFILE,
                      score_path_override=str(path))
        return path, kwargs

    def test_replay_snapshot_lookup_values_equal_mutable_owner_with_constant_hash_reads(self):
        _, kwargs = self._replay_lookup_fixture()
        requests = [kwargs, {**kwargs, "ticker": "missing"}, {**kwargs, "signal_date": "2020-01-01"}]
        expected = [ranking.lookup_selection_point_in_time_candidate_score(**item) for item in requests]
        counts = []
        for repetitions in (1, 40):
            ranking.clear_selection_point_in_time_ranking_contract_cache()
            with patch.object(file_integrity, "compute_file_sha256", wraps=file_integrity.compute_file_sha256) as reads:
                with ranking.selection_pit_score_replay_snapshot():
                    for _ in range(repetitions):
                        actual = [ranking.lookup_selection_point_in_time_candidate_score(**item) for item in requests]
                        self.assertEqual(actual, expected)
                counts.append(reads.call_count)
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1], "row lookup count must not multiply whole-file SHA reads")

    def test_replay_snapshot_rejects_changed_bytes_before_scenario_return(self):
        path, kwargs = self._replay_lookup_fixture()
        original = path.read_bytes()
        for mutation in ("rewrite", "atomic_replace", "delete_recreate", "delete"):
            with self.subTest(mutation=mutation), colliding_metadata():
                path.write_bytes(original)
                with self.assertRaisesRegex(RuntimeError, "replay input changed"):
                    with ranking.selection_pit_score_replay_snapshot():
                        first = ranking.lookup_selection_point_in_time_candidate_score(**kwargs)
                        changed = original.replace(b"0.2", b"0.9")
                        if mutation == "atomic_replace":
                            replacement = self.root / "replacement.csv"
                            replacement.write_bytes(changed)
                            replacement.replace(path)
                        elif mutation in ("delete", "delete_recreate"):
                            path.unlink()
                            if mutation == "delete_recreate":
                                path.write_bytes(changed)
                        else:
                            path.write_bytes(changed)
                        self.assertEqual(ranking.lookup_selection_point_in_time_candidate_score(**kwargs), first)
                if mutation == "delete":
                    with self.assertRaises(FileNotFoundError):
                        ranking.lookup_selection_point_in_time_candidate_score(**kwargs)
                else:
                    self.assertEqual(ranking.lookup_selection_point_in_time_candidate_score(**kwargs)["score"], 0.9)

    def test_mutable_table_reads_remain_fresh_inside_replay_snapshot(self):
        path, _ = self._replay_lookup_fixture()
        with colliding_metadata(), self.assertRaisesRegex(RuntimeError, "replay input changed"):
            with ranking.selection_pit_score_replay_snapshot():
                ranking.load_selection_point_in_time_score_table_from_path(str(path))
                path.write_bytes(path.read_bytes().replace(b"0.2", b"0.9"))
                ranking.load_selection_point_in_time_score_table_from_path(str(path))

    def test_daily_score_universe_read_is_checked_even_without_candidate_lookups(self):
        path, _ = self._replay_lookup_fixture()
        with colliding_metadata(), self.assertRaisesRegex(RuntimeError, "replay input changed"):
            with ranking.selection_pit_score_replay_snapshot():
                ranking.load_selection_point_in_time_score_table_from_path(str(path))
                path.write_bytes(path.read_bytes().replace(b"0.2", b"0.9"))

    def test_replay_snapshot_owns_values_independently_of_mutable_parser_cache(self):
        path, kwargs = self._replay_lookup_fixture()
        shared = ranking.load_selection_point_in_time_score_table_from_path(str(path), experiment_profile=PROFILE)
        with ranking.selection_pit_score_replay_snapshot():
            first = ranking.lookup_selection_point_in_time_candidate_score(**kwargs)
            shared.iloc[0, shared.columns.get_loc("breakout_quality_score")] = 0.9
            self.assertEqual(ranking.lookup_selection_point_in_time_candidate_score(**kwargs), first)

    def test_canonical_replay_snapshot_rechecks_full_contract_dependencies(self):
        path, kwargs = self._replay_lookup_fixture()
        table = ranking.load_selection_point_in_time_score_table_from_path(str(path), experiment_profile=PROFILE)
        kwargs.pop("score_path_override")
        dependency = {"value": "initial"}
        contract = SimpleNamespace(available_from="2021-01-04", available_through="2021-01-04")
        with (
            patch.object(ranking, "_selection_pit_contract_file_signature", side_effect=lambda *args: (dependency["value"],)),
            patch.object(ranking, "load_selection_point_in_time_ranking_contract", return_value=contract) as validate,
            patch.object(ranking, "load_selection_point_in_time_score_table", return_value=table),
            self.assertRaisesRegex(RuntimeError, "replay input changed"),
        ):
            with ranking.selection_pit_score_replay_snapshot():
                first = ranking.lookup_selection_point_in_time_candidate_score(**kwargs)
                for _ in range(20):
                    self.assertEqual(ranking.lookup_selection_point_in_time_candidate_score(**kwargs), first)
                self.assertEqual(validate.call_count, 1)
                dependency["value"] = "changed upstream/Fold/Audit evidence"

    def test_engine_rejects_mutated_snapshot_before_active_result_publication(self):
        from services.research import strategy_compare_engine as engine
        from filters.breakout_quality.strategy_compare_contracts import comparison_labels
        path, kwargs = self._replay_lookup_fixture()
        parameters = self.root / "parameters.json"
        parameters.write_text("{}", encoding="utf-8")
        runtime = SimpleNamespace(
            comparison_mode=engine.COMPARISON_MODE_SCORE_RANKING, ranking_policy="fixture", ranking_options={},
            optional_entry_filter_policy=engine.OPTIONAL_ENTRY_FILTER_POLICY_CURRENT,
            score_source=ranking.SCORE_SOURCE_SELECTION_POINT_IN_TIME, filter_id="fixture",
            model_architecture="fixture", experiment_profile=PROFILE, configured_threshold=0.5,
            labels=comparison_labels(engine.COMPARISON_MODE_SCORE_RANKING), runtime_contract=None,
            pit_contract=None, continuous_contract=None, continuous_score_override=None,
            ranking_source={}, filter_source=None, binary_filter_manifest=None,
            binary_filter_manifest_path=None, binary_filter_scores_path=None,
            effective_score_source=ranking.SCORE_SOURCE_SELECTION_POINT_IN_TIME,
            manifest_architecture="fixture", manifest_profile=PROFILE,
            start_date="2021-01-04", end_date="2021-01-04",
        )

        def simulate(**_):
            ranking.lookup_selection_point_in_time_candidate_score(**kwargs)
            path.write_bytes(path.read_bytes().replace(b"0.2", b"0.9"))
            return {}

        destination = self.root / "must_not_publish"
        with (
            colliding_metadata(),
            patch.object(engine, "resolve_strategy_compare_runtime_contract", return_value=runtime),
            patch.object(engine, "load_strategy_param_evaluation_view", return_value=({"kind": "single_param"}, "fixture")),
            patch.object(engine, "_validate_requested_param_policy", return_value={}),
            patch.object(engine, "_build_controlled_param_source_pair", return_value=("single_param", None, None, {}, {}, None)),
            patch.object(engine, "get_dataset_dir", return_value=str(self.root)),
            patch.object(engine, "_run_scenario", side_effect=simulate),
            patch.object(engine, "_materialize_active_observation") as publish,
        ):
            with self.assertRaisesRegex(RuntimeError, "replay input changed"):
                engine.run_comparison(
                    project_root=self.root, params_path=str(parameters), allow_static_diagnostic=True,
                    output_dir_override=destination, replay_active_only=True,
                    capture_selection_target_diagnostics=False, quiet=True,
                )
            publish.assert_not_called()
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
