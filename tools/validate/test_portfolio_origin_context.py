"""Counterfactuals for origin policy, PIT history cache and market clock."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.portfolio_candidates import build_daily_candidates, track_normal_setup_signals_for_day
from core.portfolio_engine import run_portfolio_timeline
from core.portfolio_ensemble import annotate_ensemble_candidate, _aggregate_ensemble_candidate_rows
from core.portfolio_fast_data import (
    build_neutral_candidate_stats_index, build_normal_setup_index,
    build_trade_stats_index, get_pit_stats_from_index, pack_prepared_stock_data,
)
from core.portfolio_origin_context import get_portfolio_origin_context
from core.portfolio_param_runtime import build_portfolio_params_signature
from core.strategy_params import V16StrategyParams
from tools.validate.synthetic_premarket_evidence_cases import make_synthetic_premarket_evidence
from tools.validate.synthetic_portfolio_market import with_synthetic_portfolio_market

build_daily_candidates = with_synthetic_portfolio_market(build_daily_candidates)
track_normal_setup_signals_for_day = with_synthetic_portfolio_market(track_normal_setup_signals_for_day)
run_portfolio_timeline = with_synthetic_portfolio_market(run_portfolio_timeline)


def _fixture(*, missed_first=False, reentry=False):
    dates = pd.bdate_range("2026-03-02", periods=6)
    params = V16StrategyParams(
        atr_len=3, atr_buy_tol=0., atr_times_init=2., atr_times_trail=3.,
        initial_capital=1_000_000., fixed_risk=.01,
        max_position_cap_pct=.5, min_entry_notional=0.,
        use_history_threshold=True, min_history_trades=1,
        min_history_ev=.1, min_history_win_rate=0.,
        use_breakout_quality_ranking=False,
        use_breakout_reclaim_reentry=reentry,
    )
    new_params = replace(params, atr_len=30, atr_buy_tol=.5)
    frame = pd.DataFrame({
        "Open": [100.] * 6, "High": [101.] * 6,
        "Low": [99.5] * 6, "Close": [100.] * 6,
        "Volume": [1_000_000.] * 6, "ATR": [1., 1.5, 2., 2.5, 3., 3.5],
        "buy_limit": [100.] * 6,
        "is_setup": [True, False, False, False, False, False],
        "ind_sell_signal": [False, False, False, False, True, False],
    }, index=dates)
    if missed_first:
        frame.loc[dates[1], ["Open", "High", "Low", "Close"]] = [101., 101.5, 100.5, 101.]
    if reentry:
        frame.loc[dates[2], "Low"] = 96.

    old_stats = build_trade_stats_index([
        {"exit_date": dates[0] - pd.Timedelta(days=1), "r_mult": .2, "pnl": 200.}
    ])
    new_stats = build_trade_stats_index([
        {"exit_date": dates[0] - pd.Timedelta(days=1), "r_mult": -1., "pnl": -1000.}
    ])

    def context(data, stats):
        market = {"2330": pack_prepared_stock_data(data)}
        return {"all_dfs_fast": market, "all_pit_stats_index": {"2330": stats},
                "normal_setup_index": build_normal_setup_index(market, trading_dates=dates)}

    old = context(frame, old_stats)
    changed = frame.copy()
    changed["ATR"] = 9.
    changed["ind_sell_signal"] = True
    changed["is_setup"] = False
    new = context(changed, new_stats)
    return dates, params, new_params, old, new


def _run_fixture(fixture, mode, *, rollover, training=False):
    dates, old_params, new_params, old, new = fixture
    switch = dates[2]
    params_for_day = lambda day: new_params if rollover and day >= switch else old_params
    context_for_day = lambda day: new if rollover and day >= switch else old
    if mode == "ordinary":
        callbacks = dict(active_params_resolver=params_for_day,
                         active_context_resolver=context_for_day)
    else:
        count = 1 if mode == "single_member" else 2
        callbacks = dict(
            active_param_ensemble_resolver=lambda day: [
                {"member_key": str(i), "member_index": i, "seed": i,
                 "params_obj": params_for_day(day),
                 "params_signature": build_portfolio_params_signature(params_for_day(day))}
                for i in range(1, count + 1)
            ],
            active_context_ensemble_resolver=lambda day: [context_for_day(day)] * count,
            ensemble_min_agree=count,
        )
    profile = {"capture_equity_curve": True, "_timing_enabled": False}
    result = run_portfolio_timeline(
        old["all_dfs_fast"], {}, list(dates[1:]), 2026, old_params, 5, False,
        is_training=training, verbose=False, profile_stats=profile,
        pit_stats_index=old["all_pit_stats_index"], **callbacks,
    )
    return result, profile


class PortfolioOriginContextTests(unittest.TestCase):
    def _assert_rollover_matches_original(self, *, missed_first=False, reentry=False):
        fixture = _fixture(missed_first=missed_first, reentry=reentry)
        for mode in ("ordinary", "single_member", "multi_member"):
            with self.subTest(mode=mode, missed_first=missed_first, reentry=reentry):
                expected, expected_profile = _run_fixture(fixture, mode, rollover=False)
                actual, actual_profile = _run_fixture(fixture, mode, rollover=True)
                pd.testing.assert_frame_equal(actual[0], expected[0])
                pd.testing.assert_frame_equal(actual[1], expected[1])
                self.assertEqual(actual[8], expected[8])  # Exact final account equity.
                self.assertEqual(actual[4], expected[4])  # Completed real trades.
                self.assertEqual(actual_profile["closed_trade_rows"], expected_profile["closed_trade_rows"])
                fills = actual[1][actual[1]["Type"].str.startswith("買進")]
                self.assertGreater(len(fills), 0)
                first_fill = fixture[0][2 if missed_first else 1].strftime("%Y-%m-%d")
                self.assertEqual(fills.iloc[0]["Date"], first_fill)
                if reentry:
                    self.assertTrue(any(fills["Type"].str.contains("Re-entry")))
                else:
                    # Original indicators still refresh daily: the later original
                    # sell signal must execute, rather than freezing signal-day values.
                    exits = actual[1][actual[1]["Type"] == "全倉結算(指標)"]
                    self.assertEqual(list(exits["Date"]), [fixture[0][5].strftime("%Y-%m-%d")])
                self.assertNotEqual(actual[8], fixture[1].initial_capital)

    def test_held_policy_and_daily_indicators_survive_parameter_rollover(self):
        self._assert_rollover_matches_original()

    def test_pending_signal_keeps_history_context_and_fills_after_rollover(self):
        self._assert_rollover_matches_original(missed_first=True)

    def test_stop_reentry_keeps_origin_policy_market_and_history(self):
        self._assert_rollover_matches_original(reentry=True)

    def test_compact_training_path_preserves_the_same_origin_lifecycle(self):
        for missed_first, reentry in ((False, False), (True, False), (False, True)):
            fixture = _fixture(missed_first=missed_first, reentry=reentry)
            expected, expected_profile = _run_fixture(fixture, "ordinary", rollover=False, training=True)
            actual, actual_profile = _run_fixture(fixture, "ordinary", rollover=True, training=True)
            with self.subTest(missed_first=missed_first, reentry=reentry):
                self.assertEqual(actual, expected)
                self.assertGreater(actual[2], 0)
                self.assertEqual(actual_profile["equity_curve"], expected_profile["equity_curve"])

    def test_full_capacity_tracking_and_annotation_share_frozen_sources(self):
        dates, params, new_params, old, new = _fixture()
        signals = {}
        track_normal_setup_signals_for_day(
            normal_setup_entries=old["normal_setup_index"][dates[1]],
            portfolio={}, sold_today=set(), all_dfs_fast=old["all_dfs_fast"],
            active_extended_signals=signals, pit_stats_index=old["all_pit_stats_index"],
            pit_stats_cursor={}, today=dates[1], params=params,
        )
        origin = get_portfolio_origin_context(signals["2330"])
        self.assertIs(origin.params, params)
        self.assertIs(origin.all_dfs_fast, old["all_dfs_fast"])
        self.assertIs(origin.all_pit_stats_index, old["all_pit_stats_index"])
        with self.assertRaises(FrozenInstanceError):
            origin.params = new_params
        _, orderable, _ = build_daily_candidates(
            normal_setup_index={}, active_extended_signals=signals,
            portfolio={}, sold_today=set(), all_dfs_fast=new["all_dfs_fast"],
            pit_stats_index=new["all_pit_stats_index"], pit_stats_cursor={},
            today=dates[2], sizing_equity=1_000_000., params=new_params,
        )
        self.assertEqual(len(orderable), 1)
        annotated = [annotate_ensemble_candidate(
            orderable[0], member={"params_signature": "replacement-policy"},
            params_obj=new_params, member_key=key, context=new,
        ) for key in ("1", "2")]
        combined = _aggregate_ensemble_candidate_rows(annotated, min_agree=2)[0]
        self.assertIs(combined["params_obj"], params)
        self.assertEqual(combined["params_signature"], build_portfolio_params_signature(params))
        self.assertIs(get_portfolio_origin_context(combined), origin)
        self.assertEqual(set(combined["ensemble_member_origin_contexts_by_key"]), {"1", "2"})
        self.assertTrue(all(value is origin for value in combined["ensemble_member_origin_contexts_by_key"].values()))

    def test_member_reentry_uses_each_members_original_atr_context(self):
        from core import portfolio_exits

        dates, params, new_params, old, new = _fixture(reentry=True)
        second_params = replace(params, atr_len=4)
        second_market = {'2330': dict(old['all_dfs_fast']['2330'])}
        second_market['2330']['ATR'] = second_market['2330']['ATR'] * 2.
        second = dict(old, all_dfs_fast=second_market)
        origin_contexts = (old, second)
        watched = []
        create_watch = portfolio_exits.create_breakout_reentry_watch_state

        def capture_watch(position, **kwargs):
            state = create_watch(position, **kwargs)
            if state is not None:
                watched.append((state, kwargs['exit_atr']))
            return state

        with patch.object(portfolio_exits, 'create_breakout_reentry_watch_state', side_effect=capture_watch):
            run_portfolio_timeline(
                old['all_dfs_fast'], {}, list(dates[1:]), 2026, params, 5, False,
                is_training=False, verbose=False, pit_stats_index=old['all_pit_stats_index'],
                active_param_ensemble_resolver=lambda day: [
                    {'member_key': str(i), 'params_obj': policy if day < dates[2] else new_params}
                    for i, policy in enumerate((params, second_params), 1)
                ],
                active_context_ensemble_resolver=lambda day: origin_contexts if day < dates[2] else (new, new),
                ensemble_min_agree=2,
            )
        self.assertGreaterEqual(len(watched), 2)
        for (state, exit_atr), policy, context in zip(watched[:2], (params, second_params), origin_contexts):
            origin = get_portfolio_origin_context(state)
            self.assertIs(origin.params, policy)
            self.assertIs(origin.all_dfs_fast, context['all_dfs_fast'])
            self.assertEqual(exit_atr, context['all_dfs_fast']['2330']['ATR'][1])
        self.assertNotEqual(watched[0][1], watched[1][1])

    def test_new_normal_setup_supersedes_old_pending_signal(self):
        dates, params, new_params, old, new = _fixture(missed_first=True)
        # This is a genuinely new setup and must retain the existing supersession
        # semantics, even though the previous signal now carries frozen context.
        new["all_pit_stats_index"] = old["all_pit_stats_index"]
        new["all_dfs_fast"]["2330"]["is_setup"][1] = True
        new["all_dfs_fast"]["2330"]["buy_limit"][1] = 101.
        new["normal_setup_index"] = build_normal_setup_index(new["all_dfs_fast"], trading_dates=dates)
        for mode in ("ordinary", "single_member", "multi_member"):
            actual, _ = _run_fixture((dates, params, new_params, old, new), mode, rollover=True)
            fills = actual[1][actual[1]["Type"].str.startswith("買進")]
            self.assertEqual(fills.iloc[0]["買訊日"], dates[1].strftime("%Y-%m-%d"))
            self.assertEqual(fills.iloc[0]["候選類型"], "新訊號")


class PitHistoryPolicyCacheTests(unittest.TestCase):
    def test_cached_aggregates_reapply_thresholds_ev_policy_and_capital(self):
        dates, params, _, old, _ = _fixture()
        stats = old["all_pit_stats_index"]["2330"]
        cursor = {}
        with patch("core.history_filters.get_ev_calc_method", return_value="A"):
            first = get_pit_stats_from_index(stats, dates[1], params, cursor_state=cursor, ticker="2330")
            self.assertTrue(first[0])
            params.min_history_ev = .5
            second = get_pit_stats_from_index(stats, dates[1], params, cursor_state=cursor, ticker="2330")
            self.assertFalse(second[0])
            self.assertEqual(second, get_pit_stats_from_index(stats, dates[1], params))
        params.use_history_threshold = False
        params.initial_capital = 2_000_000.
        for method in ("A", "B"):
            with patch("core.history_filters.get_ev_calc_method", return_value=method):
                cached = get_pit_stats_from_index(stats, dates[2], params, cursor_state=cursor, ticker="2330")
                fresh = get_pit_stats_from_index(stats, dates[2], params)
                self.assertEqual(cached, fresh)
                self.assertTrue(cached[0])
                self.assertAlmostEqual(cached[4], .01)

    def test_index_replacement_backward_dates_and_same_day_exclusion(self):
        dates, params, _, old, new = _fixture()
        cursor = {}
        for context, day in ((old, dates[2]), (new, dates[2]), (old, dates[0] - pd.Timedelta(days=1))):
            stats = context["all_pit_stats_index"]["2330"]
            self.assertEqual(
                get_pit_stats_from_index(stats, day, params, cursor_state=cursor, ticker="2330"),
                get_pit_stats_from_index(stats, day, params),
            )
        self.assertEqual(get_pit_stats_from_index(stats, day, params)[3], 0)

    def test_neutral_history_fast_path_does_not_freeze_candidate_policy(self):
        params = V16StrategyParams(use_history_threshold=False)
        stats = build_neutral_candidate_stats_index(params)
        self.assertTrue(get_pit_stats_from_index(stats, pd.Timestamp("2026-01-01"), params)[0])
        params.use_history_threshold = True
        params.min_history_trades = 1
        self.assertFalse(get_pit_stats_from_index(stats, pd.Timestamp("2026-01-01"), params)[0])


class TradingMarketClockTimezoneTests(unittest.TestCase):
    def test_equivalent_instants_share_completed_date_at_cutoff_and_midnight(self):
        from core.trading_market_clock import latest_allowed_completed_daily_date

        taipei = ZoneInfo("Asia/Taipei")
        zones = (timezone.utc, taipei, timezone(timedelta(hours=14)), timezone(timedelta(hours=-12)))
        cases = ((0, 1, "2026-03-01"), (12, 0, "2026-03-01"),
                 (17, 44, "2026-03-01"), (17, 45, "2026-03-02"),
                 (23, 59, "2026-03-02"))
        with patch("core.trading_market_clock._completion_hour_minute", return_value=(17, 45)):
            for hour, minute, expected in cases:
                current = datetime(2026, 3, 2, hour, minute, tzinfo=taipei)
                for zone in zones:
                    with self.subTest(clock=current, zone=zone):
                        self.assertEqual(latest_allowed_completed_daily_date(now=current.astimezone(zone)), expected)
                self.assertEqual(latest_allowed_completed_daily_date(now=current.replace(tzinfo=None)), expected)

    def test_date_selection_and_assertion_use_same_market_clock(self):
        from core.trading_market_clock import (
            assert_completed_daily_information_date, select_latest_completed_daily_date,
        )
        current = datetime(2026, 3, 2, 9, 44, tzinfo=timezone.utc)
        with patch("core.trading_market_clock._completion_hour_minute", return_value=(17, 45)):
            self.assertEqual(select_latest_completed_daily_date(["2026-03-01", "2026-03-02"], now=current), "2026-03-01")
            with self.assertRaises(RuntimeError):
                assert_completed_daily_information_date("2026-03-02", now=current)
            self.assertEqual(assert_completed_daily_information_date("2026-03-02", now=current + timedelta(minutes=1)), "2026-03-02")


class TradePathOriginContextTests(unittest.TestCase):
    @staticmethod
    def _inputs(missed_first):
        fixture = _fixture(missed_first=missed_first)
        dates, params, new_params, old, new = fixture
        data = old['all_dfs_fast']['2330']
        frame = pd.DataFrame({key: data[key] for key in ('Open', 'High', 'Low', 'Close', 'Volume')}, index=dates)
        frame.attrs["premarket_evidence"] = make_synthetic_premarket_evidence(["2330"])
        caches = {build_portfolio_params_signature(p): tuple(
            context['all_dfs_fast']['2330'][key]
            for key in ('ATR', 'is_setup', 'ind_sell_signal', 'buy_limit'))
            for p, context in ((params, old), (new_params, new))}
        return fixture, frame, caches

    def test_shared_trade_path_keeps_origin_indicators_with_current_supersession(self):
        from filters.breakout_quality.trade_path_label import simulate_realized_trade_path_label

        for missed_first in (False, True):
            fixture, frame, caches = self._inputs(missed_first)
            dates, params, new_params, _, _ = fixture
            original_cache = caches[build_portfolio_params_signature(params)]
            changed_cache = caches[build_portfolio_params_signature(new_params)]
            args = dict(ticker='2330', signal_pos=0, params=params,
                        teacher_effective_date=str(dates[0].date()),
                        precomputed_signals=original_cache, horizon_end_date=dates[-1], exchange_calendar=dates)
            expected = simulate_realized_trade_path_label(frame, **args)
            actual = simulate_realized_trade_path_label(
                frame, **args, active_signal_cache_resolver=lambda day:
                    changed_cache if day >= dates[2] else original_cache,
            )
            with self.subTest(missed_first=missed_first):
                self.assertEqual(actual, expected)
                self.assertEqual(actual.fill_date, str(dates[2 if missed_first else 1].date()))
                self.assertEqual(actual.exit_date, str(dates[-1].date()))

    def test_formal_pending_reconstruction_and_resumed_labels_use_origin_cache(self):
        from filters.breakout_quality.daily_trade40_target import (
            ExecutableMinPeriod, compute_counterfactual_trade40_batch,
        )

        fixture, frame, caches = self._inputs(True)
        dates, params, new_params, _, _ = fixture
        origin = ExecutableMinPeriod(dates[0], None, params, 'fixture', build_portfolio_params_signature(params))
        replacement = ExecutableMinPeriod(dates[2], None, new_params, 'fixture', build_portfolio_params_signature(new_params))
        schedule = (replace(origin, end=dates[2] - pd.Timedelta(days=1)), replacement)
        # Inject only deterministic indicator inputs. Candidate lifecycle, shadow
        # management, fills, costs and outcome/maturity calculations remain real.
        with patch('filters.breakout_quality.daily_trade40_target.build_signal_cache',
                   side_effect=lambda _frame, policy, **_: caches[build_portfolio_params_signature(policy)]):
            args = dict(ticker='2330', exchange_calendar=dates, horizon_sessions=None,
                        research_cutoff=dates[-1], include_net_pnl=True)
            expected = compute_counterfactual_trade40_batch(frame, np.asarray([0, 1]), schedule=(origin,), **args)
            actual = compute_counterfactual_trade40_batch(frame, np.asarray([0, 1]), schedule=schedule, **args)
        np.testing.assert_array_equal(actual.valid_mask, [True, True])
        np.testing.assert_array_equal(actual.valid_mask, expected.valid_mask)
        np.testing.assert_array_equal(actual.target_raw_r, expected.target_raw_r)
        np.testing.assert_array_equal(actual.target_raw_pnl, expected.target_raw_pnl)
        np.testing.assert_array_equal(actual.maturity_dates, expected.maturity_dates)
        self.assertEqual(actual.reasons, expected.reasons)


if __name__ == "__main__":
    unittest.main()
