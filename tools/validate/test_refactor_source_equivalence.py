"""Exact source-subgraph certificates must never hide a later owner/helper edit."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.file_integrity import canonical_json_sha256
from core.research_execution_equivalence import (
    _REVIEWED_SOURCE_INVENTORIES,
    project_reviewed_source_inventory,
)
from services.audit import oracle_score_artifacts as prices
from services.audit import fulltrade_oracle_truth as full_truth
from services.research import oracle_artifact_contract as replay


ROOT = Path(__file__).resolve().parents[2]


class SourceInventoryProofTests(unittest.TestCase):
    def test_sqlite_cache_hint_tracks_manifest_database_and_wal(self):
        import os
        from core.file_integrity import sqlite_manifest_stat_signature
        from services.market_data.provider_snapshot_repository import _ready_archive_stat_signature
        from services.trading.market_data_v2_view import _overlay_batch_stat_signature

        with TemporaryDirectory() as temporary:
            manifest, ledger = Path(temporary) / "manifest.json", Path(temporary) / "ledger.db"
            manifest.write_bytes(b"a")
            ledger.write_bytes(b"bb")
            os.utime(manifest, ns=(1_000_000_000, 1_000_000_000))
            os.utime(ledger, ns=(2_000_000_000, 2_000_000_000))
            readers = (sqlite_manifest_stat_signature, _ready_archive_stat_signature,
                       _overlay_batch_stat_signature)
            for read in readers:
                self.assertEqual(read(manifest, ledger), (1_000_000_000, 1, 2_000_000_000, 2, 0, 0))
            wal = Path(str(ledger) + "-wal")
            wal.write_bytes(b"ccc")
            os.utime(wal, ns=(3_000_000_000, 3_000_000_000))
            for read in readers:
                self.assertEqual(read(manifest, ledger),
                                 (1_000_000_000, 1, 2_000_000_000, 2, 3_000_000_000, 3))
            wal.unlink()
            for read in readers:
                self.assertEqual(read(manifest, ledger)[-2:], (0, 0))

    def test_padding_preserves_ambiguous_width_and_combining_characters(self):
        from core.console_report import pad_display_cell
        from services.breakout_quality.report import _display_width as wide_ambiguous

        value = "中·e\u0301"
        self.assertEqual(pad_display_cell(value, 8, align="center"), "  " + value + "  ")
        self.assertEqual(pad_display_cell(value, 8, align="center", display_width=wide_ambiguous),
                         " " + value + "  ")
        colored = "\x1b[31m" + value + "\x1b[0m"
        self.assertEqual(pad_display_cell(colored, 8, align="right"), "    " + colored)
        self.assertEqual(pad_display_cell(colored, 0, align="center"), colored)

    def test_optional_json_reader_preserves_encoding_and_nonobject_policy(self):
        from core.file_integrity import load_json_object_or_none

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "payload.json"
            self.assertIsNone(load_json_object_or_none(path))
            path.write_text('{"name":"中文"}', encoding="utf-8-sig")
            self.assertIsNone(load_json_object_or_none(path))
            self.assertEqual(load_json_object_or_none(path, encoding="utf-8-sig"), {"name": "中文"})
            for text in ("[]", "null", "{broken"):
                path.write_text(text, encoding="utf-8")
                self.assertIsNone(load_json_object_or_none(path))

    def test_schedule_end_dates_and_date_coercion_remain_consistent(self):
        from datetime import date, datetime
        from core.active_param_ensemble import coerce_trade_date
        from core.rolling_oos_params import build_active_param_schedule, get_active_params_for_date

        payload = {
            "params_by_effective_date": {"2020": {"high_len": 5}, "2021-01-01": {"high_len": 10}},
            "summary": {"oos_period": "2020-01-01 ~ 2021-06-30"},
        }
        records = build_active_param_schedule(payload)
        self.assertEqual([record["effective_end_date"] for record in records],
                         [date(2020, 12, 31), date(2021, 6, 30)])
        self.assertEqual(get_active_params_for_date(payload, datetime(2020, 7, 1)), {"high_len": 5})
        self.assertEqual(coerce_trade_date("2021"), date(2021, 1, 1))

    def tearDown(self):
        replay.portfolio_candidate_execution_sha256.cache_clear()
        full_truth.truth_producer_fingerprint.cache_clear()

    def test_inference_prefetch_literal_preserves_only_the_certified_config(self):
        from core.research_execution_equivalence import _certified_model_selection_only_config_sha256
        relative = "config/breakout_quality.py"
        path = ROOT / relative
        source = path.read_text(encoding="utf-8")
        declaration = "BREAKOUT_QUALITY_CUDA_INFERENCE_PREFETCH = True"
        self.assertEqual(source.count(declaration), 1)
        actual = sha256(path.read_bytes()).hexdigest()
        expected = _certified_model_selection_only_config_sha256(relative, actual)
        self.assertNotEqual(expected, actual)
        cases = (
            (source.replace(declaration, declaration.replace("True", "False")), True),
            (source.replace(declaration, declaration.replace("True", "bool(1)")), False),
            (source + "\nBREAKOUT_QUALITY_CUDA_INFERENCE_PREFETCH = False\n", False),
            (source + "\n_UNKNOWN_FEATURE_EDIT = True\n", False),
        )
        read_bytes, read_text = Path.read_bytes, Path.read_text
        for candidate, admitted in cases:
            digest = sha256(candidate.encode("utf-8")).hexdigest()
            with (patch.object(Path, "read_bytes", lambda p: candidate.encode("utf-8") if p == path else read_bytes(p)),
                  patch.object(Path, "read_text", lambda p, **kw: candidate if p == path else read_text(p, **kw))):
                observed = _certified_model_selection_only_config_sha256(relative, digest)
            self.assertEqual(observed, expected if admitted else digest)

    def test_whole_group_is_required_and_unknown_owners_remain_effective(self):
        for scope, proof in _REVIEWED_SOURCE_INVENTORIES.items():
            current = {name: value if isinstance(value, str) else value[0]
                       for name, value in proof["current"].items()}
            current["unrelated/future_owner.py"] = "1" * 64
            projected = project_reviewed_source_inventory(current, scope=scope)
            self.assertEqual("1" * 64, projected["unrelated/future_owner.py"])
            for name in proof["current"]:
                with self.subTest(scope=scope, changed=name):
                    changed = {**current, name: "2" * 64}
                    self.assertEqual(changed, project_reviewed_source_inventory(changed, scope=scope))
                    missing = {key: value for key, value in current.items() if key != name}
                    self.assertEqual(missing, project_reviewed_source_inventory(missing, scope=scope))
            changed_extra = {**current, "unrelated/future_owner.py": "3" * 64}
            self.assertNotEqual(canonical_json_sha256(projected), canonical_json_sha256(
                project_reviewed_source_inventory(changed_extra, scope=scope)))

    def test_external_source_root_cannot_use_project_local_proof(self):
        with TemporaryDirectory() as directory:
            for scope, proof in _REVIEWED_SOURCE_INVENTORIES.items():
                values = {name: value if isinstance(value, str) else value[0]
                          for name, value in proof["current"].items()}
                with self.subTest(scope=scope):
                    self.assertEqual(values, project_reviewed_source_inventory(
                        values, scope=scope, project_root=directory))

    def test_price_source_preserves_only_complete_historical_inventory(self):
        current = prices.oracle_daily_source_fingerprint()
        proof = _REVIEWED_SOURCE_INVENTORIES["oracle_daily_provider"]
        old_names = tuple(name for name in prices._DAILY_SCORE_SOURCE_MODULES
                          if name not in proof["current"] or name in proof["baseline"])
        read_sha = prices.compute_file_sha256
        def before_refactor(path):
            name = Path(path).relative_to(ROOT).as_posix()
            prior = proof["baseline"].get(name)
            return prior[0] if prior is not None else read_sha(path)
        # Reconstruct the original inventory/raw hashes, then run the unchanged
        # original per-file attestation and ordered digest. Non-scope bytes stay live.
        with patch.object(prices, "_DAILY_SCORE_SOURCE_MODULES", old_names), \
             patch.object(prices, "compute_file_sha256", before_refactor), \
             patch.object(prices, "project_reviewed_source_inventory", lambda parts, **_kwargs: dict(parts)):
            previous = prices.oracle_daily_source_fingerprint()
        # The live PIT/price repair is outside this historical certificate.
        self.assertNotEqual(previous, current)

        # Isolate the exact reviewed physical hashes to retain a positive
        # reconstruction test without certifying today's changed price owner.
        def reviewed_inventory(path):
            name = Path(path).relative_to(ROOT).as_posix()
            approved = proof["current"].get(name)
            return approved[0] if approved is not None else read_sha(path)
        with patch.object(prices, "compute_file_sha256", reviewed_inventory):
            self.assertEqual(previous, prices.oracle_daily_source_fingerprint())

    def test_lf_crlf_and_mixed_encoding_proofs_keep_all_reviewed_owners(self):
        proof = _REVIEWED_SOURCE_INVENTORIES["oracle_daily_provider"]
        values = {name: {None: record[0], b"\n": record[1], b"\r\n": record[2]}
                  for name, record in proof["current"].items()}
        for encoding in (1, 2):
            encoded = {name: {**options, None: proof["current"][name][encoding]}
                       for name, options in values.items()}
            projected = project_reviewed_source_inventory(encoded, scope="oracle_daily_provider")
            self.assertEqual(set(proof["baseline"]), set(projected))
            for name, record in proof["baseline"].items():
                self.assertEqual({None: record[0], b"\n": record[1], b"\r\n": record[2]}, projected[name])
        current, variants = prices.oracle_daily_source_fingerprint_proof()
        self.assertEqual(prices.oracle_daily_source_fingerprint(), current)
        self.assertIn(current, variants)

    def test_every_new_price_owner_mutation_changes_executing_source(self):
        original = prices.oracle_daily_source_fingerprint()
        read_bytes = Path.read_bytes
        read_sha = prices.compute_file_sha256
        for relative in ("filters/breakout_quality/daily_sample_accumulator.py",
                         "filters/breakout_quality/daily_model_input_context.py"):
            with self.subTest(helper=relative):
                target = ROOT / relative
                modified = read_bytes(target) + b"\n_REFACTOR_MUTATION_PROBE = True\n"
                def changed_bytes(path):
                    return modified if path == target else read_bytes(path)
                def changed_sha(path):
                    return sha256(modified).hexdigest() if Path(path) == target else read_sha(path)
                with patch.object(Path, "read_bytes", changed_bytes), patch.object(prices, "compute_file_sha256", changed_sha):
                    actual = prices.oracle_daily_source_fingerprint()
                    executing, variants = prices.oracle_daily_source_fingerprint_proof()
                self.assertNotEqual(original, actual)
                self.assertEqual(actual, executing)
                self.assertNotIn(original, variants)

    def test_candidate_scopes_reject_corrected_origin_and_history_sources(self):
        from core.research_execution_equivalence import _reviewed_source_group
        previous = {
            "daily_atr_limit_v2": "48139e7e98220b53659fc42060761c063c3914942dacd8b038f3c5f591c4d302",
            "daily_atr_limit_common_filters_v2": "1d3791e5965caff6548b6eeada3d571ab0472bf49eedf4fc9c26ab3989ed7803",
        }
        replay.portfolio_candidate_execution_sha256.cache_clear()
        proof = _reviewed_source_group("portfolio_candidates")
        benchmark = "core/portfolio_benchmark.py"
        self.assertNotIn(benchmark, proof["current"])
        self.assertNotIn(benchmark, proof["baseline"])
        for mode, old_digest in previous.items():
            parts = {"daily_execution_contract": mode, **proof["baseline"],
                     benchmark: canonical_json_sha256(replay._source_owner_payload(ROOT / benchmark))}
            if mode == "daily_atr_limit_common_filters_v2":
                optional = "core/daily_common_entry_filters.py"
                parts[optional] = _REVIEWED_SOURCE_INVENTORIES["portfolio_full_filters"]["baseline"][optional]
            current = replay.portfolio_candidate_execution_sha256(daily_execution_contract=mode)
            self.assertNotEqual(canonical_json_sha256(parts), current)
            self.assertNotEqual(old_digest, current)

            # Positive projection uses a complete historical certificate,
            # independently of the live correctness revision above.
            reviewed = {"daily_execution_contract": mode, **{
                name: value if isinstance(value, str) else value[0]
                for name, value in proof["current"].items()},
                benchmark: parts[benchmark]}
            if mode == "daily_atr_limit_common_filters_v2":
                optional_proof = _REVIEWED_SOURCE_INVENTORIES["portfolio_full_filters"]
                reviewed.update(optional_proof["current"])
                reviewed = project_reviewed_source_inventory(reviewed, scope="portfolio_full_filters")
            self.assertEqual(parts, project_reviewed_source_inventory(reviewed, scope="portfolio_candidates"))

    def test_oracle_observation_requires_complete_historical_producer_and_consumer_proof(self):
        from core.execution_source_dependencies import execution_source_inventory
        from core.research_execution_equivalence import (
            ORACLE_STRATEGY_OBSERVATION_SCOPE, _ORACLE_BENCHMARK_SOURCE,
            _ORACLE_OBSERVATION_CONSUMERS, project_oracle_observation_sources,
            _reviewed_source_group,
        )
        benchmark = "core/portfolio_benchmark.py"
        removed = _REVIEWED_SOURCE_INVENTORIES["replay_numerics"]["current"]
        legacy_parts = {name: replay._source_owner_payload(ROOT / name)
                        for name in execution_source_inventory("replay")
                        if name not in removed and name != benchmark}
        legacy_digest = canonical_json_sha256(legacy_parts)
        replay.replay_implementation_sha256.cache_clear()
        replay.portfolio_candidate_execution_sha256.cache_clear()
        scoped = replay.replay_implementation_sha256(observation_scope=ORACLE_STRATEGY_OBSERVATION_SCOPE)
        # The extracted current observer is admitted by the new build proof.
        # It must NOT inherit the older whole-consumer AST certificate.
        self.assertNotEqual(legacy_digest, scoped)
        self.assertNotEqual(replay.replay_implementation_sha256(), scoped)
        self.assertFalse(replay.oracle_observation_equivalence_proven())
        current_consumer_records = {
            name: replay._source_owner_attestation(ROOT / name)[1]
            for name in _ORACLE_OBSERVATION_CONSUMERS
        }
        self.assertNotEqual(_ORACLE_OBSERVATION_CONSUMERS, current_consumer_records)

        # Historical consumer records alone must not certify corrected live
        # producers. The complete positive certificate is isolated below.
        original_attestation = replay._source_owner_attestation
        def approved_consumer_fixture(path, **kwargs):
            payload, digest = original_attestation(path, **kwargs)
            relative = Path(path).relative_to(ROOT).as_posix()
            return payload, _ORACLE_OBSERVATION_CONSUMERS.get(relative, digest)

        # Current fixture pins include every independently reviewed transition;
        # the original baseline records remain immutable.
        proof = _reviewed_source_group("portfolio_candidates")
        try:
            replay.replay_implementation_sha256.cache_clear()
            replay.portfolio_candidate_execution_sha256.cache_clear()
            # Keep the changed producer closure live while substituting only
            # historical consumer records; the old proof must still fail.
            with (patch.object(replay, "_source_owner_attestation", approved_consumer_fixture),
                  patch.object(replay, "reviewed_replay_predecessor_sources", return_value={})):
                historical = replay.replay_implementation_sha256(
                    observation_scope=ORACLE_STRATEGY_OBSERVATION_SCOPE)
                self.assertNotEqual(legacy_digest, historical)
                self.assertFalse(replay.oracle_observation_equivalence_proven())
                self.assertNotEqual(replay.replay_implementation_sha256(), historical)
                for mode in ("daily_atr_limit_v2", "daily_atr_limit_common_filters_v2"):
                    parts = {"daily_execution_contract": mode, **proof["baseline"],
                             benchmark: _ORACLE_BENCHMARK_SOURCE[1]}
                    if mode == "daily_atr_limit_common_filters_v2":
                        optional = "core/daily_common_entry_filters.py"
                        parts[optional] = _REVIEWED_SOURCE_INVENTORIES["portfolio_full_filters"]["baseline"][optional]
                    historical = replay.portfolio_candidate_execution_sha256(
                        daily_execution_contract=mode, observation_scope=ORACLE_STRATEGY_OBSERVATION_SCOPE)
                    self.assertNotEqual(canonical_json_sha256(parts), historical)
                    self.assertFalse(replay.oracle_observation_equivalence_proven(daily_execution_contract=mode))
                    self.assertNotEqual(replay.portfolio_candidate_execution_sha256(daily_execution_contract=mode), historical)
        finally:
            replay.replay_implementation_sha256.cache_clear()
            replay.portfolio_candidate_execution_sha256.cache_clear()

        evidence = {name: value if isinstance(value, str) else value[0]
                    for name, value in proof["current"].items()}
        evidence.update(_ORACLE_OBSERVATION_CONSUMERS)
        evidence[benchmark] = _ORACLE_BENCHMARK_SOURCE[0]
        for scope in ("replay_numerics", "portfolio_candidates"):
            with self.subTest(scope=scope):
                approved = {**evidence, "@execution_sources":
                            _reviewed_source_group(scope)["current"]["@execution_sources"]}
                self.assertNotEqual(approved, project_oracle_observation_sources(
                    approved, scope=scope, project_root=ROOT))
                current = {**approved, **current_consumer_records}
                self.assertEqual(current, project_oracle_observation_sources(
                    current, scope=scope, project_root=ROOT))
                for owner in (*_ORACLE_OBSERVATION_CONSUMERS, benchmark, "@execution_sources"):
                    with self.subTest(changed=owner):
                        changed = {**approved, owner: "0" * 64}
                        self.assertEqual(changed, project_oracle_observation_sources(
                            changed, scope=scope, project_root=ROOT))
                with TemporaryDirectory() as external:
                    self.assertEqual(approved, project_oracle_observation_sources(
                        approved, scope=scope, project_root=external))

    def test_full_oracle_teacher_matches_original_inventory_and_tracks_contract_helper(self):
        proof = _REVIEWED_SOURCE_INVENTORIES["full_oracle_teacher"]
        prior = sha256(b"formal_full_p17_netpnl_truth_v1\0")
        prior.update(full_truth.min_truth_producer_fingerprint("net_pnl").encode("ascii") + b"\n")
        for name, hashes in proof["baseline"].items():
            prior.update(name.encode("utf-8") + b"\0" + hashes[0].encode("ascii") + b"\n")
        full_truth.truth_producer_fingerprint.cache_clear()
        original = full_truth.truth_producer_fingerprint()
        self.assertEqual(prior.hexdigest(), original)
        read_bytes = Path.read_bytes
        for relative in proof["current"]:
            with self.subTest(owner=relative):
                target = ROOT / relative
                def changed_bytes(path):
                    data = read_bytes(path)
                    return data + b"\n_REFACTOR_MUTATION_PROBE = True\n" if path == target else data
                with patch.object(Path, "read_bytes", changed_bytes):
                    full_truth.truth_producer_fingerprint.cache_clear()
                    self.assertNotEqual(original, full_truth.truth_producer_fingerprint())
                full_truth.truth_producer_fingerprint.cache_clear()

    def test_each_extracted_candidate_helper_mutation_invalidates_both_scopes(self):
        modes = ("daily_atr_limit_v2", "daily_atr_limit_common_filters_v2")
        replay.portfolio_candidate_execution_sha256.cache_clear()
        original = {mode: replay.portfolio_candidate_execution_sha256(daily_execution_contract=mode) for mode in modes}
        read_text = Path.read_text
        for relative in ("core/ranking_policy.py", "core/portfolio_run_state.py"):
            with self.subTest(helper=relative):
                target = ROOT / relative
                def changed_text(path, *args, **kwargs):
                    text = read_text(path, *args, **kwargs)
                    return text + "\n_REFACTOR_MUTATION_PROBE = True\n" if path == target else text
                with patch.object(Path, "read_text", changed_text):
                    replay.portfolio_candidate_execution_sha256.cache_clear()
                    for mode in modes:
                        self.assertNotEqual(original[mode], replay.portfolio_candidate_execution_sha256(daily_execution_contract=mode))
                replay.portfolio_candidate_execution_sha256.cache_clear()

    def test_min_truth_proof_tracks_added_dependencies_and_all_reviewed_encodings(self):
        from services.audit import daily_trade40_oracle as truth, mintrade_truth_source_attestation as attestation
        proof = _REVIEWED_SOURCE_INVENTORIES["mintrade_source_graph"]
        original = truth._truth_source_sha(ROOT)
        attestation._mintrade_source_fingerprint_proof.cache_clear()
        executing, variants = attestation._mintrade_source_fingerprint_proof()
        self.assertEqual(original, executing)
        self.assertIn(original, variants)
        source_values = {name: value if isinstance(value, str) else value[0]
                         for name, value in proof["current"].items()}
        for index, encoding in enumerate((None, b"\n", b"\r\n")):
            projected = project_reviewed_source_inventory(
                source_values, scope="mintrade_source_graph", source_encoding=encoding,
            )
            self.assertEqual(list(projected), list(proof["baseline_order"]))
            self.assertEqual(projected, {name: value[index] for name, value in proof["baseline"].items()})
        read_bytes, read_sha = Path.read_bytes, attestation.compute_file_sha256
        for relative in set(proof["current"]) - set(proof["baseline"]) - {"@execution_sources"}:
            with self.subTest(helper=relative):
                target = ROOT / relative
                changed = read_bytes(target) + b"\n_MIN_SOURCE_MUTATION = True\n"
                with patch.object(Path, "read_bytes", lambda path: changed if path == target else read_bytes(path)), \
                     patch.object(attestation, "compute_file_sha256", lambda path: sha256(changed).hexdigest() if Path(path) == target else read_sha(path)):
                    self.assertNotEqual(original, truth._truth_source_sha(ROOT))
                    attestation._mintrade_source_fingerprint_proof.cache_clear()
                    current, altered_variants = attestation._mintrade_source_fingerprint_proof()
                    self.assertEqual(current, truth._truth_source_sha(ROOT))
                    self.assertNotIn(original, altered_variants)
        attestation._mintrade_source_fingerprint_proof.cache_clear()


if __name__ == "__main__":
    unittest.main()
