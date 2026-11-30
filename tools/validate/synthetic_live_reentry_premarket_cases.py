"""Focused live re-entry checks, aggregated by the registered broker-truth case."""
from copy import deepcopy
import json
from unittest.mock import patch

import pandas as pd

from core.entry_plans import build_position_from_entry_fill
from core.market_data_premarket_policy import (
    MarketEvidenceBlocked, PremarketEvidenceContext, SessionPathEvidence,
)
from core.strategy_params import V16StrategyParams
from services.scanner.stock_processor import build_extended_scanner_row_from_plan
from services.trading.live_reentry import _replay_member_reentry_signal
from services.trading.premarket_context import TradingPremarketContext
from services.trading.scanner_state import partition_trading_candidate_rows_for_information_date
from .check_result_utils import raises_expected
from .synthetic_market_evidence_fixtures import make_synthetic_premarket_evidence


class SyntheticReentryMarketView:
    """Explicit raw/calendar publications for disposable synthetic fixtures."""

    def __init__(self, frame, calendar):
        self.frame = frame
        self.calendar = tuple(calendar)

    def read_dataset_frame(self, dataset, **kwargs):
        if dataset == "TaiwanStockTradingDate":
            result = pd.DataFrame({"date": self.calendar})
        elif dataset == "TaiwanStockPrice":
            result = self.frame.rename_axis("date").reset_index().rename(columns={
                "Open": "open", "High": "max", "Low": "min", "Close": "close",
                "Volume": "Trading_Volume",
            })
            result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
            result["stock_id"] = "2330"
        else:
            raise AssertionError(f"Unexpected synthetic dataset: {dataset}")
        if kwargs.get("start_date"):
            result = result[result["date"] >= kwargs["start_date"]]
        if kwargs.get("end_date"):
            result = result[result["date"] <= kwargs["end_date"]]
        return result


def run_live_reentry_premarket_checks(check, check_true):
    params = V16StrategyParams(
        use_breakout_buy=False, high_len=120, atr_len=2, use_breakout_ema_filter=False,
        use_bb=False, use_kc=False, use_vol=False, use_breakout_return_filter=False,
        use_breakout_false_filter=False, use_history_threshold=False,
        use_breakout_quality_filter=False, use_breakout_quality_ranking=False,
        use_breakout_reclaim_reentry=True, breakout_reclaim_confirm_atr=0.8,
        atr_times_init=1., atr_times_trail=1.5, tp_percent=0.,
    )
    dates = pd.bdate_range(end="2026-09-03", periods=130)
    frame = pd.DataFrame({"Open": 105., "High": 106., "Low": 104., "Close": 105.,
                          "Volume": 1000.}, index=dates)
    frame.loc[dates[-1], ["High", "Close"]] = [111., 110.]
    calendar = tuple(d.strftime("%Y-%m-%d") for d in dates) + ("2026-09-04", "2026-09-07")
    payload = make_synthetic_premarket_evidence(["2330"])
    position = build_position_from_entry_fill(
        buy_price=110., qty=1000, entry_atr=5., params=params, limit_price=110.,
        ticker="2330", trade_date=dates[-3],
    )
    record = dict(stop_trade_date="2026-09-03", position_snapshot=position,
                  exit_qty=1000, entry_order_id="SYNTHETIC-ENTRY")

    def replay(evidence_payload, *, information="2026-09-04", source_frame=frame, stop_record=record):
        current = source_frame.copy()
        evidence = PremarketEvidenceContext.from_payload(evidence_payload)
        current.attrs["session_path_evidence"] = SessionPathEvidence(
            calendar, source_frame, evidence, information,
        )
        execution = calendar[calendar.index(information) + 1]
        context = TradingPremarketContext(information, execution, calendar, evidence)
        return _replay_member_reentry_signal(
            frame=current, ticker="2330", information_date=information,
            stop_record=stop_record, params=params, quality_rank=None,
            premarket_context=context,
        )

    check_true("reentry_stale_quote_cannot_be_relabelled_current",
               raises_expected(MarketEvidenceBlocked, lambda: replay(payload)))
    halted = deepcopy(payload)
    halted["sources"]["halt"] = {
        **payload["sources"]["synthetic_original"], "source_sha256": "b" * 64,
        "original_published_at": "2026-09-04T14:00:00+08:00",
    }
    halted["announcements"] = [dict(
        record_id="halt", source_id="halt", stock_id="2330", kind="suspend",
        effective_from="2026-09-04", effective_through=None, full_session=True,
    )]
    halted["sources"]["resume"] = {
        **payload["sources"]["synthetic_original"], "source_sha256": "c" * 64,
        "original_published_at": "2026-09-04T15:00:00+08:00",
    }
    halted["announcements"].append(dict(
        record_id="resume", source_id="resume", stock_id="2330", kind="resume",
        effective_from="2026-09-07", resumes_event_id="halt",
    ))
    prior_signal, prior_plan, prior_orderable = replay(halted, information="2026-09-03")
    signal, plan, orderable = replay(halted)
    check("reentry_known_halt_preserves_original_signal_and_bar_clock",
          json.dumps(prior_signal, sort_keys=True, default=str),
          json.dumps(signal, sort_keys=True, default=str))
    check("reentry_known_halt_preserves_orderability", prior_orderable, orderable)
    check_true("reentry_known_halt_retains_real_plan", plan is not None and orderable)
    check("reentry_plan_uses_verified_requested_information_date", "2026-09-04", str(plan["trade_date"])[:10])
    check("reentry_halt_preserves_limit", prior_plan["limit_price"], plan["limit_price"])
    row = build_extended_scanner_row_from_plan(
        ticker="2330", trade_date="2026-09-04", params=params, candidate_plan=plan,
        orderable_today=orderable, label_prefix="Re-entry", kind_if_orderable="reentry",
        stats=dict(is_candidate=True, expected_value=1., win_rate=50., trade_count=10,
                   asset_growth=5., close_last=110.),
    )
    current, stale = partition_trading_candidate_rows_for_information_date(
        [row], information_date="2026-09-04",
    )
    check("verified_reentry_halt_continuation_is_current", (1, 0), (len(current), len(stale)))
    check("verified_reentry_keeps_original_signal_date", "2026-09-03", row["signal_date"])
    late = deepcopy(halted)
    late["sources"]["halt"]["original_published_at"] = "2026-09-07T08:30:01+08:00"
    check_true("reentry_later_announcement_cannot_rewrite_decision",
               raises_expected(MarketEvidenceBlocked, lambda: replay(late)))
    cutoff = deepcopy(halted)
    cutoff["sources"]["halt"]["original_published_at"] = "2026-09-07T08:30:00+08:00"
    check_true("reentry_announcement_at_cutoff_is_available", replay(cutoff)[1] is not None)
    date_only = deepcopy(halted)
    date_only["sources"]["halt"]["original_published_at"] = "2026-09-04"
    check_true("reentry_date_only_announcement_is_not_premarket_proof",
               raises_expected(MarketEvidenceBlocked, lambda: replay(date_only)))
    internal_gap = frame.drop(pd.Timestamp("2026-09-02"))
    earlier_stop = {**record, "stop_trade_date": "2026-09-01"}
    check_true("reentry_current_tail_does_not_hide_internal_unknown_session",
               raises_expected(MarketEvidenceBlocked, lambda: replay(
                   payload, information="2026-09-03", source_frame=internal_gap,
                   stop_record=earlier_stop,
               )))

    # Exercise the real storage-binding/row builder seam as well as the inner
    # replay. Only external inputs and unrelated historical statistics are fake.
    import services.trading.live_reentry as live_reentry
    import services.trading.premarket_context as premarket_adapter
    from core.params_io import params_to_json_dict
    candidate_record = {
        **record, "ticker": "2330", "member_keys": ["1"], "min_agree": 1,
        "member_params_by_key": {"1": params_to_json_dict(params)},
        "member_quality_rank_by_key": {},
    }
    stats = dict(is_candidate=True, expected_value=1., win_rate=50., trade_count=10,
                 asset_growth=5., close_last=110.)
    for label, evidence_payload in (("unknown", payload), ("known_halt", halted)):
        with patch.object(live_reentry, "build_trading_live_reentry_watch_records", return_value=[candidate_record]), \
             patch.object(live_reentry, "open_trading_v2_consumer_view", return_value=SyntheticReentryMarketView(frame, calendar)), \
             patch.object(live_reentry, "load_trading_v2_sanitized_ohlcv_frame", return_value=frame.copy()), \
             patch.object(premarket_adapter, "load_premarket_evidence_context", return_value=PremarketEvidenceContext.from_payload(evidence_payload)), \
             patch.object(live_reentry, "run_v16_backtest", return_value=stats) as statistics:
            if label == "unknown":
                check_true("reentry_builder_blocks_unknown_before_statistics_and_row",
                           raises_expected(MarketEvidenceBlocked, lambda: live_reentry.build_trading_live_reentry_candidate_rows(
                               ".", information_date="2026-09-04")))
                check("reentry_unknown_does_not_compute_statistics", 0, statistics.call_count)
            else:
                rows = live_reentry.build_trading_live_reentry_candidate_rows(".", information_date="2026-09-04")
                check("reentry_builder_accepts_verified_halt_continuation", 1, len(rows))
                check("reentry_statistics_uses_requested_end", "2026-09-04", statistics.call_args.kwargs["evaluation_end_date"])
                check("reentry_statistics_uses_canonical_calendar", calendar, statistics.call_args.kwargs["trading_calendar"])
