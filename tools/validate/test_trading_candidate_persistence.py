"""Trading snapshots keep frozen policy evidence without runtime data objects."""
from dataclasses import replace
import json
import unittest

from core.file_integrity import canonical_json_sha256
from core.params_io import params_to_json_dict
from core.portfolio_ensemble import annotate_ensemble_candidate, aggregate_ensemble_candidate_rows
from core.portfolio_origin_context import PortfolioOriginContext
from core.portfolio_param_runtime import build_portfolio_params_signature
from core.strategy_params import V16StrategyParams
from services.trading.daily_workflow import _persistable_trading_candidate_row
from services.trading import signal_lineage
from services.trading.strategy_param_runtime import resolve_trading_candidate_frozen_params


class _RuntimeData:
    def __deepcopy__(self, memo):
        raise AssertionError("Persistence copied shared market/history data")

    def __repr__(self):
        raise AssertionError("Persistence stringified shared market/history data")


def _candidate(member_count):
    rows, expected = [], {}
    for index in range(1, member_count + 1):
        key = str(index)
        original = V16StrategyParams(atr_len=3 * index)
        replacement = replace(original, atr_len=30)
        expected[key] = params_to_json_dict(original)
        origin = PortfolioOriginContext(
            original, {"2330": _RuntimeData()}, {"2330": _RuntimeData()},
        )
        row = annotate_ensemble_candidate({
            "ticker": "2330", "kind": "buy", "signal_date": "2026-09-04",
            "trade_date": "2026-09-04", "sort_value": float(index),
            "_origin_context": origin,
            "execution_plan_seed": {"ticker": "2330", "limit_price": 101.0,
                                    "entry_atr": float(index), "trade_date": "2026-09-04"},
        }, member={"member_key": key, "member_index": index},
            params_obj=replacement, member_key=key)
        rows.append(row)
    if member_count == 1:
        candidate = rows[0]
        candidate.update(ensemble_vote_count=1, ensemble_min_agree=1,
                         ensemble_member_count=1, ensemble_member_keys=["1"],
                         ensemble_member_params_by_key={"1": candidate["params_obj"]})
    else:
        candidate = aggregate_ensemble_candidate_rows(rows, min_agree=member_count)[0]
    return candidate, expected


class TradingCandidatePersistenceTests(unittest.TestCase):
    def _assert_roundtrip(self, persisted, original, expected):
        self.assertTrue({"params_obj", "_ensemble_context", "_origin_context",
                         "ensemble_member_origin_contexts_by_key"}.isdisjoint(persisted))
        self.assertEqual(expected, persisted["ensemble_member_params_by_key"])
        self.assertEqual(original["execution_plan_seed"], persisted["execution_plan_seed"])
        self.assertEqual(original["params_signature"], persisted["params_signature"])
        params, member = resolve_trading_candidate_frozen_params(persisted)
        self.assertEqual(expected[member["member_key"]], params_to_json_dict(params))
        self.assertEqual(original["params_signature"], build_portfolio_params_signature(params))

    def test_single_and_ensemble_snapshot_roundtrip_preserves_original_voter_params(self):
        for count in (1, 2):
            with self.subTest(member_count=count):
                row, expected = _candidate(count)
                origin = row["_origin_context"]
                encoded = json.dumps(_persistable_trading_candidate_row(row), allow_nan=False)
                self._assert_roundtrip(json.loads(encoded), row, expected)
                self.assertIs(origin, row["_origin_context"])

    def test_single_and_ensemble_lineage_roundtrip_hashes_only_durable_evidence(self):
        for count in (1, 2):
            with self.subTest(member_count=count):
                row, expected = _candidate(count)
                record = signal_lineage._record(
                    row, strategy_id="fixture", observed_date="2026-09-04",
                    source_binding="original-binding",
                    first_observation_source=signal_lineage.FIRST_OBSERVATION_CURRENT_SIGNAL,
                )
                snapshot = json.loads(json.dumps(_persistable_trading_candidate_row(
                    {**row, "signal_lineage": record}), allow_nan=False))
                restored = snapshot["signal_lineage"]
                self._assert_roundtrip(restored["origin_candidate"], row, expected)
                self.assertEqual(canonical_json_sha256(restored["origin_candidate"]),
                                 restored["identity"]["frozen_candidate_sha256"])
                signal_lineage._validate_registry({
                    "schema_version": signal_lineage.SIGNAL_LINEAGE_SCHEMA_VERSION,
                    "signals": {restored["identity"]["signal_key"]: restored},
                })


if __name__ == "__main__":
    unittest.main()
