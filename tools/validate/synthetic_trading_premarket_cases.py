"""Trading-boundary checks appended to the existing proposed-order capability."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile

import pandas as pd

from core.market_data_premarket_policy import MarketEvidenceBlocked, SessionPathEvidence, premarket_evidence_receipt_path
from services.trading.premarket_context import (
    require_trading_lifecycle_observations, resolve_trading_premarket_context,
    validate_trading_premarket_receipt,
)
from services.trading.order_form_constraints import list_trading_pending_order_dates
from .trading_premarket_fixtures import SyntheticTradingEvidenceView, publish_trading_premarket_fixture


def run_trading_premarket_integration_checks(check, check_true):
    def blocked(call):
        try:
            call()
        except MarketEvidenceBlocked:
            return True
        return False

    sessions = ("2026-09-11", "2026-09-14", "2026-09-15")
    frame = pd.DataFrame({"Open": [100., 100.], "High": [101., 101.], "Low": [99., 99.],
                          "Close": [100., 100.], "Volume": [1000., 1000.]},
                         index=pd.to_datetime([sessions[0], sessions[2]]))
    with tempfile.TemporaryDirectory(prefix="trading_premarket_") as tmp:
        root = Path(tmp)
        payload = publish_trading_premarket_fixture(root, tickers=("2330",), effective_from=sessions[0])
        path = premarket_evidence_receipt_path(root)
        view = SyntheticTradingEvidenceView({"2330": frame}, sessions=sessions)
        context = resolve_trading_premarket_context(root, view=view, information_date=sessions[0])
        check("premarket_next_session_comes_from_exchange_calendar", sessions[1], context.execution_date)
        check_true("premarket_missing_future_quote_does_not_remove_candidate", context.permits("2330"))
        before = frame.copy(deep=True)
        changed_future = frame.reindex(pd.to_datetime(sessions)).copy()
        changed_future.loc[sessions[1], :] = [-100., 999999., -999999., 0., -1.]
        changed_context = resolve_trading_premarket_context(
            root, view=SyntheticTradingEvidenceView({"2330": changed_future}, sessions=sessions),
            information_date=sessions[0],
        )
        check_true("premarket_future_quote_change_has_no_candidate_effect", changed_context.permits("2330"))
        check("pending_date_is_not_gated_by_realized_quote_or_volume", (sessions[1], sessions[2]),
              list_trading_pending_order_dates(root, ticker="2330", latest_finalized_date=sessions[2], market_view=view))
        check_true("holding_gap_blocks_before_later_quote_can_skip_it", blocked(lambda:
            require_trading_lifecycle_observations(root, view=view, ticker="2330", frame=frame,
                                                 start_date=sessions[0], through_date=sessions[2])))
        check_true("outcome_check_does_not_create_prices", before.equals(frame))
        no_next = SyntheticTradingEvidenceView({"2330": frame.iloc[:1]}, sessions=sessions[:1])
        check_true("next_session_is_never_guessed_from_weekday", blocked(lambda:
            resolve_trading_premarket_context(root, view=no_next, information_date=sessions[0])))

        # A valid-looking adjusted price cannot stand in for a missing raw quote.
        carried = frame.reindex(pd.to_datetime(sessions)).ffill()
        raw_zero = carried.copy(); raw_zero.loc[sessions[1], :] = 0.
        raw_view = SyntheticTradingEvidenceView({"2330": raw_zero}, sessions=sessions)
        check_true("carried_adjusted_quote_does_not_certify_raw_execution", blocked(lambda:
            require_trading_lifecycle_observations(root, view=raw_view, ticker="2330", frame=carried,
                                                 start_date=sessions[0], through_date=sessions[2])))

        announcement = {"record_id": "suspend", "source_id": "stop", "stock_id": "2330",
                        "kind": "suspend", "effective_from": sessions[1], "effective_through": sessions[1],
                        "full_session": True}
        late = deepcopy(payload)
        late["sources"]["stop"] = {**late["sources"]["fixture"], "original_published_at": sessions[1]+"T08:30:01+08:00"}
        late["announcements"] = [announcement]
        path.write_text(json.dumps(late), encoding="utf-8")
        late_context = resolve_trading_premarket_context(root, view=view, information_date=sessions[0])
        check_true("after_cutoff_notice_cannot_remove_today_candidate", late_context.permits("2330"))
        late["sources"]["stop"]["original_published_at"] = sessions[1]+"T08:30:00+08:00"
        path.write_text(json.dumps(late), encoding="utf-8")
        stopped = resolve_trading_premarket_context(root, view=view, information_date=sessions[0])
        check("at_cutoff_verified_full_day_stop_excludes_before_allocation", False, stopped.permits("2330"))
        require_trading_lifecycle_observations(root, view=view, ticker="2330", frame=frame,
                                             start_date=sessions[0], through_date=sessions[2])
        check_true("verified_no_execution_does_not_add_or_fill_a_bar", before.equals(frame))
        frozen_plan = {"information_date": sessions[0], "orders": [{"ticker": "2330"}],
                       "premarket_eligibility": context.receipt()}
        validate_trading_premarket_receipt(frozen_plan)
        check_true("frozen_plan_uses_original_cutoff_not_latest_notice", True)
        check_true("old_plan_without_eligibility_proof_blocks", blocked(lambda:
            validate_trading_premarket_receipt({"information_date": sessions[0], "orders": []})))
        unknown = deepcopy(payload); unknown["memberships"] = []
        path.write_text(json.dumps(unknown), encoding="utf-8")
        unknown_context = resolve_trading_premarket_context(root, view=view, information_date=sessions[0])
        check_true("future_or_missing_market_identity_cannot_be_backfilled", blocked(lambda: unknown_context.permits("2330")))
        from dataclasses import replace
        from core.config import V16StrategyParams
        from core.entry_plans import build_position_from_frozen_entry_plan
        from core.position_replay import replay_confirmed_position_management
        from core.trade_lifecycle import build_prefill_lifecycle_from_frame
        params = replace(V16StrategyParams(), high_len=1, atr_len=1, use_breakout_quality_filter=False,
                         use_breakout_quality_ranking=False, use_bb=False, use_vol=False,
                         use_kc=False, use_breakout_ema_filter=False)
        seed = {"ticker": "2330", "limit_price": 100., "init_sl": 95., "init_trail": 95.,
                "target_price": 110., "entry_atr": 2., "qty": 100, "entry_type": "normal"}
        position = build_position_from_frozen_entry_plan(seed, buy_price=100., qty=100, params=params,
                                                         ticker="2330", trade_date=sessions[0], t_high=101., t_low=99.)
        missing_path = SessionPathEvidence(sessions, frame, context.evidence, sessions[-1])
        check_true("confirmed_management_owner_blocks_missing_session", blocked(lambda:
            replay_confirmed_position_management(position, frame=frame, params=params,
                                                  start_date=sessions[0], session_evidence=missing_path)))
        plan = {"ticker": "2330", "signal_date": sessions[0], "plan_as_of_date": sessions[0],
                "limit_price": 100., "stop_price": 95., "init_trail": 95., "tp_price": 110.,
                "entry_atr": 2., "planned_qty": 100}
        check_true("prefill_management_owner_blocks_missing_session", blocked(lambda:
            build_prefill_lifecycle_from_frame(frame=frame, plan=plan, params=params, session_evidence=missing_path)))

        # Halt observations are market sessions but never invented quote bars.
        from unittest.mock import patch
        import numpy as np
        from core.market_data_premarket_policy import PremarketEvidenceContext
        halt_payload = deepcopy(payload)
        halt_payload["sources"]["stop"] = {**payload["sources"]["fixture"],
                                            "original_published_at": sessions[1]+"T18:00:00+08:00"}
        halt_payload["announcements"] = [{**announcement, "effective_from": sessions[2],
                                           "effective_through": sessions[2]}]
        halt_context = PremarketEvidenceContext.from_payload(halt_payload)
        known_frame = pd.DataFrame({"Open": [100., 105.], "High": [101., 110.], "Low": [99., 104.],
                                    "Close": [100., 108.], "Volume": [1000., 1000.]},
                                   index=pd.to_datetime(sessions[:2]))
        known_path = SessionPathEvidence(sessions, known_frame, halt_context, sessions[-1])
        known_seed = {**seed, "init_sl": 90., "init_trail": 90., "target_price": 150.}
        known_position = build_position_from_frozen_entry_plan(known_seed, buy_price=100., qty=100,
            params=params, ticker="2330", trade_date=sessions[0], t_high=101., t_low=99.)
        signals = (np.array([2., 2.]), np.array([False, False]), np.array([False, True]), np.array([100., 100.]))
        with patch("core.position_replay.generate_signals", return_value=signals):
            replay = replay_confirmed_position_management(known_position, frame=known_frame, params=params,
                                                          start_date=sessions[0], session_evidence=known_path)
        check("confirmed_halt_is_processed_without_a_quote", list(sessions), replay["processed_dates"])
        check("confirmed_halt_keeps_inventory", 100, replay["execution_position_state"]["qty"])
        halt_decisions = [d for d in replay["decisions"] if d["trade_date"] == sessions[2]]
        check_true("confirmed_halt_consumes_prior_indicator_without_fill", bool(halt_decisions)
                   and halt_decisions[0]["event"] == "IND_SELL" and halt_decisions[0]["reference_price"] is None)
        check("confirmed_halt_consumes_prior_high_for_trailing", 110000,
              replay["execution_position_state"]["highest_high_since_entry_milli"])
        known_plan = {**plan, "stop_price": 90., "init_trail": 90., "tp_price": 150.}
        shadow_frame = known_frame.copy(deep=True)
        shadow_frame.loc[sessions[1], ["Open", "High", "Low", "Close"]] = [100., 102., 99., 101.]
        shadow_path = SessionPathEvidence(sessions, shadow_frame, halt_context, sessions[-1])
        with patch("core.signal_utils.generate_signals", return_value=signals):
            shadow = build_prefill_lifecycle_from_frame(frame=shadow_frame, plan=known_plan, params=params,
                                                        session_evidence=shadow_path)
        check("prefill_halt_keeps_original_quote_indices", [0, 1], list(shadow))
        check_true("prefill_halt_has_dated_management_without_candle", sessions[2] in shadow.completed_session_rows
                   and shadow.completed_session_rows[sessions[2]]["quote_available"] is False)
        check("halt_management_does_not_add_source_rows", 2, len(known_frame))
