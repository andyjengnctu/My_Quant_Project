"""Public synthetic evidence for the neutral P1/P2/P3 owner; no market replay."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from core.market_data_premarket_policy import (
    MarketEvidenceBlocked, PremarketEvidenceContext, SessionPathEvidence,
    evaluate_premarket_eligibility, get_premarket_evidence_context,
    load_premarket_evidence_context, load_premarket_evidence_receipt,
    premarket_decision_time, require_premarket_eligibility,
    require_session_outcome, require_session_path, require_completed_prefix_gaps,
)
from .checks import bind_synthetic_case, raises_expected
from .synthetic_market_evidence_fixtures import make_synthetic_premarket_evidence


def run_premarket_evidence_checks(base_params=None):
    results, summary, check, check_true = bind_synthetic_case("SYNTH_PREMARKET_EVIDENCE", "synthetic_premarket_evidence")
    calendar = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    payload = make_synthetic_premarket_evidence(["2330"])
    arguments = dict(stock_id="2330", information_date=calendar[0], execution_date=calendar[1], trading_dates=calendar)
    def decision(value=payload, **overrides):
        return evaluate_premarket_eligibility(**{**arguments, **overrides}, context=value).status
    check("positive_historical_membership", "ALLOW", decision())
    check("missing_identity_blocked", "BLOCKED", decision({}))
    current = deepcopy(payload)
    current["sources"]["synthetic_original"]["kind"] = "current_vintage"
    check("current_metadata_not_identity", "BLOCKED", decision(current))
    future = deepcopy(payload)
    future["sources"]["synthetic_original"]["original_published_at"] = "2025-01-01T00:00:00+08:00"
    check("future_listing_not_backfilled", "BLOCKED", decision(future))
    missing_time = deepcopy(payload)
    missing_time["sources"]["synthetic_original"]["original_published_at"] = "2024-01-02"
    check("date_only_not_timestamp", "BLOCKED", decision(missing_time))
    conflict = deepcopy(payload)
    conflict["sources"]["synthetic_original"]["revision_conflict"] = True
    check("revision_conflict_blocked", "BLOCKED", decision(conflict))
    reviewed = deepcopy(payload)
    reviewed["sources"]["synthetic_original"]["review_source_ids"] = ["revision_query"]
    review_archive = dict(payload["sources"]["synthetic_original"])
    review_archive.pop("original_published_at")
    review_archive["kind"] = "review_dependency"
    review_archive["captured_at"] = "2026-12-01T08:30:00+08:00"
    check("declared_missing_review_source_blocks", "BLOCKED", decision(reviewed))
    reviewed["sources"]["revision_query"] = review_archive
    check("later_review_query_is_integrity_only_not_decision_time", "ALLOW", decision(reviewed))
    review_archive["review_source_ids"] = ["synthetic_original"]
    check("cyclic_review_source_blocks", "BLOCKED", decision(reviewed))
    review_archive["review_source_ids"] = ["missing_nested_query"]
    check("nested_missing_review_source_blocks", "BLOCKED", decision(reviewed))
    review_archive.pop("review_source_ids")
    for field, bad_value in (("source_sha256", "bad"), ("source_url", "https://unofficial.invalid/query"),
                             ("verification_error", "ORIGINAL_SOURCE_BYTES_MISSING")):
        broken_review = deepcopy(reviewed)
        broken_review["sources"]["revision_query"][field] = bad_value
        check(f"review_archive_invalid_{field}_blocks", "BLOCKED", decision(broken_review))
    for bad_ids in ("revision_query", ["revision_query", "revision_query"], [None]):
        invalid_review = deepcopy(reviewed)
        invalid_review["sources"]["synthetic_original"]["review_source_ids"] = bad_ids
        check(f"review_dependency_schema_{str(bad_ids)}", "BLOCKED", decision(invalid_review))
    check("market_calendar_gap_rejected", "BLOCKED", decision(execution_date=calendar[2]))
    emerging = make_synthetic_premarket_evidence(["2330"], market="emerging")
    check("known_emerging_excluded", "EXCLUDE", decision(emerging))
    etf = make_synthetic_premarket_evidence(["2330"], instrument_kind="etf")
    check("etf_requires_original_rule", "EXCLUDE", decision(etf))
    check("original_etf_allowed", "ALLOW", decision(etf, original_etf_allowed=True))
    check("taipei_cutoff", "2024-01-03T08:30:00+08:00", premarket_decision_time(calendar[1]).isoformat())
    stopped = deepcopy(payload)
    stopped["sources"]["stop_source"] = {**payload["sources"]["synthetic_original"], "original_published_at": "2024-01-03T08:30:00+08:00"}
    stopped["announcements"] = [dict(record_id="stop", source_id="stop_source", stock_id="2330", kind="suspend", effective_from=calendar[1], effective_through=None, full_session=True)]
    check("announcement_at_cutoff", "EXCLUDE", decision(stopped))
    late = deepcopy(stopped)
    late["sources"]["stop_source"]["original_published_at"] = "2024-01-03T08:30:01+08:00"
    check("late_announcement_not_premarket", "ALLOW", decision(late))
    unknown_time = deepcopy(stopped)
    unknown_time["sources"]["stop_source"]["original_published_at"] = "2024-01-03"
    check("undated_announcement_not_premarket_exclusion", "ALLOW", decision(unknown_time))
    future_resume = deepcopy(stopped)
    future_resume["sources"]["resume_source"] = {**payload["sources"]["synthetic_original"], "original_published_at": "2024-01-04T08:00:00+08:00"}
    future_resume["sources"]["resume_source"]["source_sha256"] = "b" * 64
    future_resume["announcements"].append(dict(record_id="resume", source_id="resume_source", stock_id="2330", kind="resume", effective_from=calendar[2], resumes_event_id="stop"))
    check("future_resume_prefix_invariant", "EXCLUDE", decision(future_resume))
    check("independent_resume", "ALLOW", decision(future_resume, information_date=calendar[1], execution_date=calendar[2]))
    alias = deepcopy(future_resume)
    alias["sources"]["resume_source"]["source_sha256"] = alias["sources"]["stop_source"]["source_sha256"]
    check("source_alias_not_independent_resume", "EXCLUDE", decision(alias, information_date=calendar[1], execution_date=calendar[2]))
    future_resume["announcements"][1]["source_id"] = "stop_source"
    check("later_resume_field_not_independent", "EXCLUDE", decision(future_resume, information_date=calendar[1], execution_date=calendar[2]))
    closed_stop = deepcopy(stopped)
    closed_stop["announcements"][0]["effective_through"] = calendar[1]
    check("closed_stop_requires_resume_proof", "BLOCKED", decision(closed_stop, information_date=calendar[1], execution_date=calendar[2]))
    partial = deepcopy(stopped)
    partial["announcements"][0]["full_session"] = False
    check("partial_stop_not_whole_day_exclusion", "ALLOW", decision(partial))
    utc = deepcopy(stopped)
    utc["sources"]["stop_source"]["original_published_at"] = "2024-01-03T00:30:00Z"
    check("utc_same_taipei_cutoff", "EXCLUDE", decision(utc))
    frame = pd.DataFrame({"Open": [10., 11.], "High": [12., 13.], "Low": [9., 10.], "Close": [11., 12.], "Volume": [100., 100.]}, index=pd.to_datetime(calendar[:2]))
    frame.attrs["premarket_evidence"] = payload
    packed = {"dates": tuple(frame.index), "date_to_pos": {dt: i for i, dt in enumerate(frame.index)}, **{c: frame[c].to_numpy() for c in frame.columns}, "premarket_evidence": payload}
    dated = {dt: row.to_dict() for dt, row in frame.iterrows()}
    for name, data in (("frame", frame), ("packed", packed), ("date_rows", dated)):
        check(f"{name}_exact_quote", "QUOTE", require_session_outcome(stock_id="2330", session=calendar[1], frame=data).status)
        check_true(f"{name}_missing_outcome_blocked", raises_expected(MarketEvidenceBlocked, lambda data=data: require_session_outcome(stock_id="2330", session=calendar[2], frame=data)))
    zero = frame.copy()
    zero.loc[calendar[1], "Volume"] = 0
    check("legal_zero_volume_no_execution", "NO_EXECUTION", require_session_outcome(stock_id="2330", session=calendar[1], frame=zero).status)
    invalid = frame.copy()
    invalid.loc[calendar[1], "Open"] = 50
    check_true("invalid_open_not_repaired", raises_expected(MarketEvidenceBlocked, lambda: require_session_outcome(stock_id="2330", session=calendar[1], frame=invalid)))
    _check_publication_upper_bounds(payload, arguments, check, check_true)
    _check_independent_optional_source_integrity(payload, stopped, frame, arguments, check, check_true)
    _check_expired_stop_outcome_boundary(stopped, frame, arguments, check, check_true)
    zero_prices = frame.copy()
    zero_prices.loc[calendar[1], :] = 0
    check_true("all_zero_raw_possible_no_quote_not_assumed_no_execution", raises_expected(MarketEvidenceBlocked, lambda: require_session_outcome(stock_id="2330", session=calendar[1], frame=zero_prices)))
    duplicate = pd.concat([frame, frame.iloc[-1:]])
    check_true("ambiguous_duplicate_quote_blocked", raises_expected(MarketEvidenceBlocked, lambda: require_session_outcome(stock_id="2330", session=calendar[1], frame=duplicate)))
    check("missing_quote_known_full_stop", "NO_EXECUTION", require_session_outcome(stock_id="2330", session=calendar[1], frame=frame.iloc[:1], context=stopped).status)
    check("late_stop_only_resolves_outcome_not_premarket", ("ALLOW", "NO_EXECUTION"),
          (decision(late), require_session_outcome(stock_id="2330", session=calendar[1],
                                                  frame=frame.iloc[:1], context=late).status))
    after_prefix = deepcopy(late)
    after_prefix["sources"]["stop_source"]["original_published_at"] = "2024-01-04T08:30:01+08:00"
    check_true("later_stop_cannot_rewrite_next_premarket_prefix", raises_expected(
        MarketEvidenceBlocked, lambda: require_session_outcome(
            stock_id="2330", session=calendar[1], frame=frame.iloc[:1], context=after_prefix,
            known_at=premarket_decision_time(calendar[2]))))
    check_true("positive_quote_conflicts_with_stop", raises_expected(MarketEvidenceBlocked, lambda: require_session_outcome(stock_id="2330", session=calendar[1], frame=frame, context=stopped)))
    check("attrs_context_same_identity", PremarketEvidenceContext.from_payload(payload).fingerprint, get_premarket_evidence_context(frame).fingerprint)
    check_true("missing_p1_raises_common_block", raises_expected(MarketEvidenceBlocked, lambda: require_premarket_eligibility(**arguments)))
    path_args = dict(stock_id="2330", frame=frame, start_date=calendar[0], through_date=calendar[1])
    path_evidence = SessionPathEvidence(tuple(calendar), frame, payload, calendar[1])
    check("complete_observed_path", None, require_session_path(**path_args, evidence=path_evidence))
    gap_evidence = SessionPathEvidence(tuple(calendar), frame.iloc[:1], payload, calendar[1])
    check_true("path_raw_gap_blocked", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(**path_args, evidence=gap_evidence)))
    check_true("path_canonical_gap_blocked", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(**{**path_args, "frame": frame.iloc[:1]}, evidence=path_evidence)))
    stop_evidence = SessionPathEvidence(tuple(calendar), frame.iloc[:1], stopped, calendar[1])
    check("known_stop_path_needs_no_fabricated_bar", None, require_session_path(**{**path_args, "frame": frame.iloc[:1]}, evidence=stop_evidence))
    check_true("path_horizon_unverified_blocked", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(**{**path_args, "through_date": calendar[2]}, evidence=path_evidence)))
    check_true("path_evidence_required", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(**path_args)))
    zero_evidence = SessionPathEvidence(tuple(calendar), zero, payload, calendar[1])
    check_true("raw_zero_canonical_positive_volume_conflict", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(**path_args, evidence=zero_evidence)))
    resumed = deepcopy(stopped)
    resumed["announcements"][0]["effective_through"] = calendar[1]
    resumed["sources"]["resume_source"] = {**payload["sources"]["synthetic_original"],
                                           "original_published_at": "2024-01-03T18:00:00+08:00",
                                           "source_sha256": "b" * 64}
    resumed["announcements"].append(dict(record_id="resume", source_id="resume_source", stock_id="2330",
                                          kind="resume", effective_from=calendar[2], resumes_event_id="stop"))
    prefix_args = dict(stock_id="2330", frame=frame.iloc[:1], information_date=calendar[0],
                       execution_date=calendar[2], trading_dates=calendar)
    check("known_halt_gap_allows_completed_prefix", None, require_completed_prefix_gaps(**prefix_args, context=resumed))
    check_true("unknown_gap_not_silent_candidate_exclusion", raises_expected(MarketEvidenceBlocked, lambda: require_completed_prefix_gaps(**prefix_args, context=payload)))
    later_observation = deepcopy(payload)
    later_observation["sources"]["late_outcome"] = {**payload["sources"]["synthetic_original"],
                                                   "original_published_at": "2024-01-04T08:30:01+08:00"}
    later_observation["outcomes"] = [dict(record_id="no_trade", source_id="late_outcome", stock_id="2330",
                                           session=calendar[1], status="NO_EXECUTION", full_session=True)]
    check_true("later_gap_publication_cannot_rewrite_premarket", raises_expected(MarketEvidenceBlocked, lambda: require_completed_prefix_gaps(**prefix_args, context=later_observation)))
    later_observation["sources"]["late_outcome"]["original_published_at"] = "2024-01-04T08:30:00+08:00"
    check("gap_publication_available_at_cutoff", None, require_completed_prefix_gaps(**prefix_args, context=later_observation))
    from core.portfolio_candidates import build_daily_candidates
    from core.portfolio_fast_data import pack_prepared_stock_data, build_trade_stats_index
    from core.portfolio_market_context import portfolio_market_context
    from core.trade_plans import create_signal_tracking_state
    from core.strategy_params import V16StrategyParams
    from .checks import make_synthetic_validation_params
    params = make_synthetic_validation_params(base_params or V16StrategyParams(), tp_percent=0.)
    params.use_history_threshold = False
    continuation_frame = pd.DataFrame(dict(Open=[100.,100.], High=[102.,102.], Low=[98.,98.],
                                           Close=[100.,100.], Volume=[1000.,1000.], ATR=[2.,2.],
                                           buy_limit=[100.,100.], is_setup=[False,False],
                                           ind_sell_signal=[False,False]), index=pd.to_datetime([calendar[0],calendar[2]]))
    continuation_frame.attrs["premarket_evidence"] = resumed
    changed_today = continuation_frame.copy()
    changed_today.loc[calendar[2], ["Open","High","Low","Close","Volume"]] = [150.,160.,140.,155.,9000.]
    observed_plans = []
    for current in (continuation_frame, continuation_frame.iloc[:1], changed_today):
        state = create_signal_tracking_state(100.,2.,params,ticker="2330",signal_date=pd.Timestamp(calendar[0]))
        with portfolio_market_context(pd.to_datetime(calendar), resumed):
            _, orders, _ = build_daily_candidates(normal_setup_index={}, active_extended_signals={"2330":state},
                portfolio={}, sold_today=set(), all_dfs_fast={"2330":pack_prepared_stock_data(current)},
                pit_stats_index={"2330":build_trade_stats_index([])}, today=pd.Timestamp(calendar[2]),
                sizing_equity=1_000_000., params=params)
        observed_plans.append([(row["ticker"],row["limit_px"],row["init_sl"],row["qty"],row["yesterday_pos"]) for row in orders])
    check("resumption_first_session_continuation_is_orderable", 1, len(observed_plans[0]))
    check("resumption_continuation_today_row_prefix_invariance", [observed_plans[0]] * 3, observed_plans)
    from .portfolio_tool_checks import _verified_single_stock_validation_calendar
    # Import consumers before patching: a cold import must not retain a mock
    # through trade_count_source's module-level archive-loader binding.
    from services.market_data import provider_snapshot_repository
    from services.breakout_quality import trade_count_source
    archive_loader = provider_snapshot_repository.load_ready_provider_snapshot_archive
    calendar_loader = trade_count_source.load_verified_exchange_calendar
    with patch.object(provider_snapshot_repository, "load_ready_provider_snapshot_archive", return_value=SimpleNamespace(snapshot_fingerprint="c"*64)), \
         patch.object(trade_count_source, "load_verified_exchange_calendar", return_value=pd.DatetimeIndex(calendar)):
        verified, lower, upper, identity = _verified_single_stock_validation_calendar(pd.to_datetime([calendar[0],calendar[2]]), start_year=2024)
        check("single_stock_missing_row_keeps_market_session", calendar[:3], verified[(verified>=lower)&(verified<=upper)].strftime("%Y-%m-%d").tolist())
        check("single_stock_calendar_source_identity", "c"*64, identity["provider_snapshot_fingerprint"])
        check_true("calendar_missing_coverage_blocks", raises_expected(MarketEvidenceBlocked, lambda: _verified_single_stock_validation_calendar(pd.to_datetime(["2023-12-29",calendar[2]]),start_year=2023)))
    with patch.object(provider_snapshot_repository, "load_ready_provider_snapshot_archive", side_effect=FileNotFoundError("fixture has no official calendar")):
        check_true("single_stock_no_calendar_source_blocks", raises_expected(MarketEvidenceBlocked, lambda: _verified_single_stock_validation_calendar(pd.to_datetime(calendar),start_year=2024)))
    check_true("single_stock_calendar_patch_restores_archive_loader", provider_snapshot_repository.load_ready_provider_snapshot_archive is archive_loader)
    check_true("single_stock_calendar_cold_import_keeps_real_archive_loader", trade_count_source.load_ready_provider_snapshot_archive is archive_loader)
    check_true("single_stock_calendar_patch_restores_calendar_loader", trade_count_source.load_verified_exchange_calendar is calendar_loader)
    with TemporaryDirectory(prefix="premarket-evidence-validation-") as directory:
        check("missing_formal_receipt_empty", [], load_premarket_evidence_context(directory).to_payload()["memberships"])
        root = Path(directory)
        original = root / "original.txt"
        original.write_text("synthetic original announcement", encoding="utf-8")
        receipt = deepcopy(payload)
        receipt["sources"]["synthetic_original"].update(source_path=original.name, source_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
        path = root / "receipt.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        check("source_bytes_verified", "ALLOW", decision(load_premarket_evidence_receipt(path)))
        review_file = root / "review.txt"
        review_file.write_text("synthetic revision search", encoding="utf-8")
        receipt["sources"]["synthetic_original"]["review_source_ids"] = ["revision_query"]
        receipt["sources"]["revision_query"] = {
            **review_archive, "source_path": review_file.name,
            "source_sha256": hashlib.sha256(review_file.read_bytes()).hexdigest(),
        }
        path.write_text(json.dumps(receipt), encoding="utf-8")
        check("review_source_bytes_verified", "ALLOW", decision(load_premarket_evidence_receipt(path)))
        review_file.write_text("changed synthetic revision search", encoding="utf-8")
        check("review_source_byte_drift_blocks_primary", "BLOCKED", decision(load_premarket_evidence_receipt(path)))
        review_file.unlink()
        check("review_source_missing_bytes_blocks_primary", "BLOCKED", decision(load_premarket_evidence_receipt(path)))
        receipt["sources"]["synthetic_original"].pop("review_source_ids")
        receipt["sources"].pop("revision_query")
        path.write_text(json.dumps(receipt), encoding="utf-8")
        original.write_text("changed synthetic original", encoding="utf-8")
        check("source_drift_blocks", "BLOCKED", decision(load_premarket_evidence_receipt(path)))
    _check_cross_year_service_calendars(params, check)
    from services.market_data.research_execution_context import bind_research_execution_context
    explicit_frame = frame.copy()
    explicit_frame.attrs["exchange_calendar"] = calendar
    original_values = explicit_frame.to_numpy().copy()
    with patch("services.market_data.research_execution_context.load_research_exchange_calendar", side_effect=AssertionError("explicit source must be preserved")):
        bind_research_execution_context({"2330": explicit_frame})
    check("explicit_runtime_calendar_preserved", calendar, explicit_frame.attrs["exchange_calendar"])
    check_true("execution_metadata_does_not_change_price_values", (original_values == explicit_frame.to_numpy()).all())
    missing_metadata = frame.copy()
    missing_metadata.attrs.pop("exchange_calendar", None)
    with patch("services.market_data.research_execution_context.load_research_exchange_calendar", return_value=(calendar, {"calendar_sha256":"f"*64})):
        bind_research_execution_context({"2330": missing_metadata})
    check("runtime_calendar_is_complete_verified_source", calendar, missing_metadata.attrs["exchange_calendar"])
    missing_metadata.attrs.pop("exchange_calendar")
    with patch("services.market_data.research_execution_context.load_research_exchange_calendar", side_effect=MarketEvidenceBlocked("missing source")):
        check_true("no_calendar_source_never_uses_quote_row_union", raises_expected(MarketEvidenceBlocked, lambda: bind_research_execution_context({"2330": missing_metadata})))
    from services.market_data.research_execution_context import research_market_execution_identity
    calendar_proof = dict(source_dataset="TaiwanStockTradingDate", calendar_sha256="c"*64,
                          provider_snapshot_fingerprint="d"*64)
    with patch("services.market_data.research_execution_context.premarket_execution_identity", side_effect=lambda _root: {"contract":{"fixture":True},"evidence_sha256":"a"*64}), \
         patch("services.market_data.research_execution_context.load_research_exchange_calendar", return_value=(calendar, calendar_proof)):
        identity = research_market_execution_identity("synthetic-project")
        check("execution_identity_binds_calendar_content", "c"*64, identity["exchange_calendar"]["calendar_sha256"])
        calendar_proof["provider_snapshot_fingerprint"] = "e"*64
        check("unrelated_snapshot_refresh_keeps_execution_identity", identity, research_market_execution_identity("synthetic-project"))
        calendar_proof["calendar_sha256"] = "f"*64
        check_true("calendar_content_change_invalidates_execution_identity", identity != research_market_execution_identity("synthetic-project"))
    with patch("services.market_data.research_execution_context.premarket_execution_identity", return_value={}), \
         patch("services.market_data.research_execution_context.load_research_exchange_calendar", side_effect=MarketEvidenceBlocked("calendar source unavailable")):
        blocked_identity = research_market_execution_identity("synthetic-project")
        check("missing_calendar_identity_is_blocked", "BLOCKED", blocked_identity["exchange_calendar"]["status"])
        check("missing_calendar_identity_preserves_reason", "calendar source unavailable", blocked_identity["exchange_calendar"]["reason"])
        check("missing_calendar_never_fakes_hash", False, "calendar_sha256" in blocked_identity["exchange_calendar"])
    short, full = explicit_frame.iloc[:1].copy(), explicit_frame.copy()
    bind_research_execution_context({"SHORT":short, "FULL":full}, declare_batch_end=True)
    check("shared_data_end_does_not_use_short_ticker_tail", str(full.index[-1].date()), short.attrs["execution_evaluation_end"])
    bind_research_execution_context({"SHORT":short}, declare_batch_end=True)
    check("subset_prefix_cannot_shrink_declared_data_end", str(full.index[-1].date()), short.attrs["execution_evaluation_end"])
    bind_research_execution_context({"SHORT":short}, evaluation_end_date=calendar[2])
    check("explicit_requested_data_end_is_preserved", calendar[2], short.attrs["execution_evaluation_end"])
    standalone = explicit_frame.copy()
    standalone.attrs.pop("execution_evaluation_end", None)
    bind_research_execution_context({"2330":standalone})
    check("direct_standalone_keeps_original_local_data_end_contract", False, "execution_evaluation_end" in standalone.attrs)
    empty = standalone.iloc[:0].copy()
    empty.attrs.clear()
    with patch('services.market_data.research_execution_context.load_research_exchange_calendar',
               side_effect=AssertionError('empty execution must not read provider data')), \
         patch('services.market_data.research_execution_context.load_premarket_evidence_context',
               side_effect=AssertionError('empty execution must not request admission')):
        bind_research_execution_context({'EMPTY': empty}, declare_batch_end=True)
    check('empty_execution_has_no_fabricated_evidence', {}, empty.attrs)
    from services.market_data.research_execution_context import research_execution_dates
    from core.portfolio_fast_data import pack_prepared_stock_data
    from services import portfolio_replay as replay_service
    all_sessions = tuple(pd.to_datetime(['2023-12-29','2024-01-02','2024-01-03','2024-01-04','2024-01-05']))
    gap_frame = pd.DataFrame(dict(Open=[100.]*3,High=[102.]*3,Low=[98.]*3,Close=[100.]*3,
                                 Volume=[1000.]*3,ATR=[2.]*3,buy_limit=[100.]*3,
                                 is_setup=[True,False,False],ind_sell_signal=[False]*3),
                             index=[all_sessions[0],all_sessions[1],all_sessions[3]])
    gap_frame.attrs.update(exchange_calendar=[str(day.date()) for day in all_sessions],
                           premarket_evidence=make_synthetic_premarket_evidence(['2330']))
    gap_market = {'2330':pack_prepared_stock_data(gap_frame)}
    full_calendar, bounded = research_execution_dates(gap_market)
    check('packed_metadata_retains_full_calendar',all_sessions,full_calendar)
    check('all_tickers_missing_session_remains_in_execution_grid',all_sessions[:4],bounded)
    check_true('missing_global_session_blocks_held_outcome', raises_expected(MarketEvidenceBlocked,
        lambda: replay_service.run_portfolio_simulation_prepared(gap_market,{},bounded,params,
            max_positions=1,start_year=2024,benchmark_ticker='2330',verbose=False,
            pit_stats_index={'2330':build_trade_stats_index([])})))
    conflicting = gap_frame.copy()
    conflicting.attrs['exchange_calendar'] = [str(day.date()) for day in all_sessions if day != all_sessions[2]]
    check_true('conflicting_market_calendar_sources_block',raises_expected(MarketEvidenceBlocked,
        lambda: research_execution_dates({'2330':gap_frame,'2317':conflicting})))
    from tools.validate.synthetic_daily_trade40_cases import fixture as trade_fixture
    from services.optimizer.trial_inputs import prepare_trial_inputs
    trade_dates, raw_frame, trade_params, _period = trade_fixture(count=150)
    raw_gap = raw_frame.drop(trade_dates[60])
    prepared = prepare_trial_inputs({'2330':raw_gap},trade_params,default_max_workers=1,
        executor_bundle={'executor_kind':'inline'},static_master_dates=set(raw_gap.index),
        include_trade_logs=False,include_pit_stats_index=False)
    check('trial_master_dates_use_canonical_grid_not_static_union',list(trade_dates),sorted(prepared['master_dates']))
    check('trial_preserves_full_calendar_for_first_session',tuple(trade_dates),prepared['trading_calendar'])
    summary["scope"] = "synthetic evidence only; no frozen data or market execution"
    return results, summary


def _check_publication_upper_bounds(payload, arguments, check, check_true):
    """A proof of public availability is distinct from an invented exact time."""
    bounded = deepcopy(payload)
    source = bounded["sources"]["synthetic_original"]
    source.pop("original_published_at")
    source.update(available_by="2024-01-03T00:00:00+08:00", available_by_verified=True,
                  availability_basis="original_publication_date", original_published_on="2024-01-02",
                  availability_source_ids=["availability_proof"])
    bounded["sources"]["availability_proof"] = {
        "authority": "TWSE", "source_url": "https://www.twse.com.tw/synthetic-availability-proof",
        "source_sha256": "c" * 64, "kind": "review_dependency",
    }
    def decision(context):
        return evaluate_premarket_eligibility(**arguments, context=context)
    check("verified_publication_date_upper_bound_allows_next_day", "ALLOW", decision(bounded).status)
    check("upper_bound_is_not_written_as_original_timestamp", False,
          "original_published_at" in bounded["sources"]["synthetic_original"])
    alias = deepcopy(bounded)
    alias["sources"]["availability_proof"]["source_sha256"] = alias["sources"]["synthetic_original"]["source_sha256"]
    check("publication_bound_requires_independent_original_bytes",
          "PUBLICATION_UPPER_BOUND_EVIDENCE_NOT_INDEPENDENT", decision(alias).reason)
    nested_alias = deepcopy(bounded)
    nested_alias["sources"]["availability_proof"]["availability_source_ids"] = ["availability_alias"]
    nested_alias["sources"]["availability_alias"] = {
        **bounded["sources"]["availability_proof"],
        "source_url": "https://www.twse.com.tw/synthetic-availability-alias",
    }
    check("nested_publication_bound_proof_requires_independent_bytes",
          "PUBLICATION_UPPER_BOUND_EVIDENCE_NOT_INDEPENDENT", decision(nested_alias).reason)
    with TemporaryDirectory(prefix="publication-bound-independence-") as directory:
        root = Path(directory)
        receipt = deepcopy(bounded)
        for source_id, item in receipt["sources"].items():
            path = root / f"{source_id}.txt"
            path.write_text(f"synthetic original bytes: {source_id}", encoding="utf-8")
            item.update(source_path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        receipt_path = root / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        check("publication_bound_separate_archived_proof_allows", "ALLOW",
              decision(load_premarket_evidence_receipt(receipt_path)).status)
        original = receipt["sources"]["synthetic_original"]
        receipt["sources"]["availability_proof"].update(
            source_path=original["source_path"], source_sha256=original["source_sha256"])
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        check("publication_bound_same_archived_original_alias_blocks",
              "PUBLICATION_UPPER_BOUND_EVIDENCE_NOT_INDEPENDENT",
              decision(load_premarket_evidence_receipt(receipt_path)).reason)
    for field, value in (("available_by_verified", False), ("availability_source_ids", []),
                         ("availability_source_ids", ["absent_availability_proof"]),
                         ("availability_source_ids", ["availability_proof", "availability_proof"]),
                         ("available_by", "2024-01-03"),
                         ("available_by", "2024-01-02T08:00:00+08:00"),
                         ("original_published_on", None),
                         ("original_publication_verified", False),
                         ("revision_conflict", True),
                         ("availability_basis", "retrieved_at"),
                         ("original_published_at", "2024-01-02T09:00:00+08:00")):
        bad = deepcopy(bounded)
        bad["sources"]["synthetic_original"][field] = value
        check(f"upper_bound_invalid_{field}_{value}", "BLOCKED", decision(bad).status)
    not_published = deepcopy(bounded)
    not_published["sources"]["synthetic_original"].update(
        original_published_on="2024-01-03", available_by="2024-01-04T00:00:00+08:00")
    check("publication_date_cannot_authorize_same_day_premarket", "HISTORICAL_MARKET_MEMBERSHIP_MISSING",
          decision(not_published).reason)
    not_published["sources"]["availability_proof"]["verification_error"] = "ORIGINAL_SOURCE_SHA256_MISMATCH"
    check("unverified_future_bound_cannot_hide_corrupt_source", "ORIGINAL_SOURCE_SHA256_MISMATCH",
          decision(not_published).reason)
    for field in ("effective_from", "retrieved_at", "captured_at"):
        not_publication_date = deepcopy(bounded)
        not_publication_date["sources"]["synthetic_original"].pop("original_published_on")
        not_publication_date["sources"]["synthetic_original"][field] = "2024-01-02"
        check(f"{field}_never_substitutes_publication_date", "BLOCKED", decision(not_publication_date).status)
    cycle = deepcopy(bounded)
    cycle["sources"]["availability_proof"]["review_source_ids"] = ["synthetic_original"]
    check("availability_review_dependency_cycle_blocks", "CYCLIC_REVIEW_SOURCE_DEPENDENCY", decision(cycle).reason)
    late = deepcopy(bounded)
    late["sources"]["synthetic_original"].update(kind="historical_vintage",
        availability_basis="historical_vintage", vintage_as_of="2024-01-02",
        available_by="2024-01-03T08:30:00+08:00")
    late["sources"]["synthetic_original"].pop("original_published_on")
    late["memberships"][0].update(effective_from="2024-01-02", effective_through="2024-01-05")
    check("bounded_historical_vintage_available_at_cutoff", "ALLOW", decision(late).status)
    unavailable = deepcopy(late)
    unavailable["sources"]["synthetic_original"]["available_by"] = "2024-01-03T08:30:01+08:00"
    check("historical_vintage_after_cutoff_not_usable", "BLOCKED", decision(unavailable).status)
    for field, value in (("effective_from", "2024-01-01"), ("effective_through", None)):
        bad = deepcopy(late)
        bad["memberships"][0][field] = value
        check(f"vintage_membership_invalid_{field}", "BLOCKED", decision(bad).status)
    for field, value in (("vintage_as_of", None), ("kind", "current_vintage"),
                         ("available_by", "2024-01-01T23:59:59+08:00")):
        bad = deepcopy(late)
        bad["sources"]["synthetic_original"][field] = value
        check(f"vintage_source_invalid_{field}", "BLOCKED", decision(bad).status)
    check_true("upper_bound_fixture_preserves_original_payload", "available_by" not in payload["sources"]["synthetic_original"])


def _check_independent_optional_source_integrity(payload, stopped, frame, arguments, check, check_true):
    """Independent stop/resume/outcome proofs cannot silently become absent."""
    independent = deepcopy(stopped)
    independent["sources"]["stop_source"]["review_source_ids"] = ["stop_review"]
    independent["sources"]["stop_review"] = {
        "authority": "TWSE", "source_url": "https://www.twse.com.tw/synthetic-stop-review",
        "source_sha256": "d" * 64, "kind": "review_dependency",
    }
    def decision(context, **overrides):
        return evaluate_premarket_eligibility(**{**arguments, **overrides}, context=context)
    check("independent_stop_valid_source_excludes", "EXCLUDE", decision(independent).status)
    mutations = (
        ("missing_bytes", "verification_error", "ORIGINAL_SOURCE_BYTES_MISSING"),
        ("changed_bytes", "verification_error", "ORIGINAL_SOURCE_SHA256_MISMATCH"),
        ("unofficial", "source_url", "https://unofficial.invalid/stop"),
        ("missing_digest", "source_sha256", ""),
        ("cycle", "review_source_ids", ["stop_source"]),
        ("missing_nested", "review_source_ids", ["absent_review"]),
    )
    for label, field, value in mutations:
        broken = deepcopy(independent)
        broken["sources"]["stop_review"][field] = value
        check(f"independent_stop_{label}_blocks_admission", "BLOCKED", decision(broken).status)
        for volume in (100., 0.):
            observed = frame.copy()
            observed.loc[arguments["execution_date"], "Volume"] = volume
            check_true(f"independent_stop_{label}_blocks_outcome_volume_{volume}", raises_expected(
                MarketEvidenceBlocked, lambda observed=observed, broken=broken: require_session_outcome(
                    stock_id="2330", session=arguments["execution_date"], frame=observed, context=broken)))
    missing_reference = deepcopy(independent)
    missing_reference["sources"].pop("stop_review")
    check("independent_stop_missing_review_record_blocks", "BLOCKED", decision(missing_reference).status)
    missing_primary = deepcopy(independent)
    missing_primary["sources"].pop("stop_source")
    check("independent_stop_missing_primary_record_blocks", "BLOCKED", decision(missing_primary).status)
    undated_broken = deepcopy(missing_reference)
    undated_broken["sources"]["stop_source"]["original_published_at"] = "2024-01-03"
    check("undated_stop_does_not_hide_missing_review", "BLOCKED", decision(undated_broken).status)
    undated_broken = deepcopy(stopped)
    undated_broken["sources"]["stop_source"].update(original_published_at=None,
        verification_error="ORIGINAL_SOURCE_SHA256_MISMATCH")
    check("undated_stop_does_not_hide_corrupt_original", "BLOCKED", decision(undated_broken).status)
    # Unknown publication time is not permission to discard a declared conflict
    # or an unverified source; only otherwise valid undated notices are skipped.
    for field, value in (("kind", "current_vintage"),
                         ("original_publication_verified", False),
                         ("revision_review_complete", False), ("revision_conflict", True)):
        invalid_undated = deepcopy(stopped)
        invalid_undated["sources"]["stop_source"].update(original_published_at=None, **{field: value})
        check(f"undated_stop_invalid_{field}_blocks_admission", "BLOCKED", decision(invalid_undated).status)
        for volume in (100., 0.):
            observed = frame.copy()
            observed.loc[arguments["execution_date"], "Volume"] = volume
            check_true(f"undated_stop_invalid_{field}_blocks_outcome_{volume}", raises_expected(
                MarketEvidenceBlocked, lambda observed=observed, invalid_undated=invalid_undated:
                    require_session_outcome(stock_id="2330", session=arguments["execution_date"],
                                            frame=observed, context=invalid_undated)))
    valid_undated = deepcopy(stopped)
    valid_undated["sources"]["stop_source"]["original_published_at"] = None
    check("valid_undated_stop_keeps_original_premarket_decision", "ALLOW", decision(valid_undated).status)
    check("valid_undated_stop_does_not_override_observed_outcome", "QUOTE", require_session_outcome(
        stock_id="2330", session=arguments["execution_date"], frame=frame, context=valid_undated).status)
    future = deepcopy(missing_reference)
    future["sources"]["stop_source"]["original_published_at"] = "2024-01-03T08:30:01+08:00"
    check("future_stop_missing_review_does_not_rewrite_decision_prefix", "ALLOW", decision(future).status)
    unrelated = deepcopy(missing_reference)
    unrelated["announcements"][0]["stock_id"] = "2317"
    check("unrelated_stock_broken_stop_does_not_block", "ALLOW", decision(unrelated).status)
    duplicate_stop = deepcopy(missing_reference)
    duplicate_stop["announcements"].insert(0, {**stopped["announcements"][0], "record_id": "valid_stop", "source_id": "valid_source"})
    duplicate_stop["sources"]["valid_source"] = deepcopy(stopped["sources"]["stop_source"])
    check("valid_stop_cannot_hide_later_broken_stop", "BLOCKED", decision(duplicate_stop).status)
    duplicate_stop["announcements"].reverse()
    check("stop_integrity_does_not_depend_on_record_order", "BLOCKED", decision(duplicate_stop).status)
    check_true("broken_stop_propagates_through_path", raises_expected(MarketEvidenceBlocked, lambda: require_session_path(
        stock_id="2330", frame=frame, start_date=arguments["information_date"], through_date=arguments["execution_date"],
        evidence=SessionPathEvidence(tuple(arguments["trading_dates"]), frame, missing_reference, arguments["execution_date"]))))
    check_true("broken_stop_propagates_through_completed_prefix", raises_expected(MarketEvidenceBlocked,
        lambda: require_completed_prefix_gaps(stock_id="2330", frame=frame.iloc[:1],
            information_date=arguments["information_date"], execution_date="2024-01-04",
            trading_dates=arguments["trading_dates"], context=missing_reference)))
    resumed = deepcopy(stopped)
    resumed["announcements"][0]["effective_through"] = "2024-01-03"
    resumed["announcements"].append(dict(record_id="resume", source_id="resume_source", stock_id="2330",
        kind="resume", effective_from="2024-01-04", resumes_event_id="stop"))
    resumed["sources"]["resume_source"] = {**payload["sources"]["synthetic_original"],
        "source_sha256": "e" * 64, "original_published_at": "2024-01-03T18:00:00+08:00",
        "review_source_ids": ["absent_resume_review"]}
    check("independent_resume_bad_review_blocks", "BLOCKED", decision(resumed,
        information_date="2024-01-03", execution_date="2024-01-04").status)
    resume_quote = frame.iloc[-1:].copy()
    resume_quote.index = pd.to_datetime(["2024-01-04"])
    check_true("resume_integrity_propagates_to_quote_outcome", raises_expected(MarketEvidenceBlocked,
        lambda: require_session_outcome(stock_id="2330", session="2024-01-04", frame=resume_quote, context=resumed)))
    undated_resume = deepcopy(resumed)
    undated_resume["sources"]["resume_source"].update(
        original_published_at=None, revision_conflict=True, review_source_ids=[])
    check("undated_conflicting_resume_blocks_admission", "BLOCKED", decision(undated_resume,
        information_date="2024-01-03", execution_date="2024-01-04").status)
    check_true("undated_conflicting_resume_cannot_fall_back_to_quote", raises_expected(MarketEvidenceBlocked,
        lambda: require_session_outcome(stock_id="2330", session="2024-01-04",
                                        frame=resume_quote, context=undated_resume)))
    observed = deepcopy(payload)
    observed["sources"]["outcome_source"] = {**payload["sources"]["synthetic_original"],
        "review_source_ids": ["missing_outcome_review"]}
    observed["outcomes"] = [dict(record_id="no_execution", source_id="outcome_source", stock_id="2330",
        session=arguments["execution_date"], status="NO_EXECUTION", full_session=True)]
    check_true("declared_no_execution_bad_review_cannot_fall_back_to_quote", raises_expected(MarketEvidenceBlocked,
        lambda: require_session_outcome(stock_id="2330", session=arguments["execution_date"], frame=frame, context=observed)))
    undated_outcome = deepcopy(observed)
    undated_outcome["sources"]["outcome_source"].update(
        original_published_at=None, revision_conflict=True, review_source_ids=[])
    check_true("undated_conflicting_no_execution_cannot_fall_back_to_quote", raises_expected(MarketEvidenceBlocked,
        lambda: require_session_outcome(stock_id="2330", session=arguments["execution_date"],
                                        frame=frame, context=undated_outcome)))
    with TemporaryDirectory(prefix="independent-stop-integrity-") as directory:
        root = Path(directory)
        receipt = deepcopy(independent)
        for source_id, source in receipt["sources"].items():
            path = root / f"{source_id}.txt"
            path.write_text(f"synthetic official bytes: {source_id}", encoding="utf-8")
            source.update(source_path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        receipt_path = root / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        check("independent_stop_real_files_valid", "EXCLUDE", decision(load_premarket_evidence_receipt(receipt_path)).status)
        review_path = root / "stop_review.txt"
        review_path.write_text("changed review bytes", encoding="utf-8")
        check("independent_stop_real_file_sha_mismatch_blocks", "BLOCKED", decision(load_premarket_evidence_receipt(receipt_path)).status)
        review_path.unlink()
        check("independent_stop_real_missing_file_blocks", "BLOCKED", decision(load_premarket_evidence_receipt(receipt_path)).status)


def _check_expired_stop_outcome_boundary(stopped, frame, arguments, check, check_true):
    """A later legal observation resolves outcomes, never premarket admission."""
    expired = deepcopy(stopped)
    expired["announcements"][0]["effective_through"] = arguments["execution_date"]
    later_day = "2024-01-04"
    later_quote = frame.iloc[-1:].copy()
    later_quote.index = pd.to_datetime([later_day])
    later_zero = later_quote.copy()
    later_zero["Volume"] = 0.
    missing_later = frame.iloc[:1].copy()
    admission = evaluate_premarket_eligibility(**{**arguments,
        "information_date": arguments["execution_date"], "execution_date": later_day}, context=expired)
    check("expired_stop_without_resume_still_blocks_admission", ("BLOCKED", "RESUMPTION_EVIDENCE_REQUIRED"),
          (admission.status, admission.reason))
    for label, observed, expected in (("positive", later_quote, "QUOTE"), ("zero", later_zero, "NO_EXECUTION")):
        check(f"expired_stop_allows_exact_{label}_outcome", expected, require_session_outcome(
            stock_id="2330", session=later_day, frame=observed, context=expired).status)
        broken = deepcopy(expired)
        broken["sources"]["stop_source"]["verification_error"] = "ORIGINAL_SOURCE_SHA256_MISMATCH"
        check_true(f"expired_stop_broken_source_blocks_{label}_outcome", raises_expected(MarketEvidenceBlocked,
            lambda observed=observed, broken=broken: require_session_outcome(
                stock_id="2330", session=later_day, frame=observed, context=broken)))
    check_true("expired_stop_does_not_prove_later_missing_outcome", raises_expected(MarketEvidenceBlocked,
        lambda: require_session_outcome(stock_id="2330", session=later_day, frame=missing_later, context=expired)))
    observed_path = pd.concat([missing_later, later_quote])
    original_path = observed_path.copy(deep=True)
    check("expired_stop_allows_verified_holding_path", None, require_session_path(
        stock_id="2330", frame=observed_path, start_date=arguments["information_date"], through_date=later_day,
        evidence=SessionPathEvidence(tuple(arguments["trading_dates"]), observed_path, expired, later_day)))
    check_true("expired_stop_path_does_not_create_quote_or_resume", observed_path.equals(original_path)
               and len(expired["announcements"]) == 1)
    for order in ("expired_first", "expired_last"):
        multiple = deepcopy(expired)
        multiple["announcements"].append({**expired["announcements"][0], "record_id": "later_stop",
            "source_id": "later_source", "effective_from": later_day, "effective_through": later_day})
        multiple["sources"]["later_source"] = deepcopy(expired["sources"]["stop_source"])
        if order == "expired_last":
            multiple["announcements"].reverse()
        broken = deepcopy(multiple)
        broken["sources"]["later_source"]["review_source_ids"] = ["missing_later_review"]
        check_true(f"{order}_cannot_hide_later_source_failure", raises_expected(MarketEvidenceBlocked,
            lambda broken=broken: require_session_outcome(stock_id="2330", session=later_day,
                                                          frame=later_quote, context=broken)))
        check_true(f"{order}_cannot_hide_active_stop_quote_conflict", raises_expected(MarketEvidenceBlocked,
            lambda multiple=multiple: require_session_outcome(stock_id="2330", session=later_day,
                                                              frame=later_quote, context=multiple)))
        check(f"{order}_retains_active_stop_no_execution", "NO_EXECUTION", require_session_outcome(
            stock_id="2330", session=later_day, frame=missing_later, context=multiple).status)


def _check_cross_year_service_calendars(params, check):
    """Run both service callers on a public three-session source fixture."""
    from contextlib import ExitStack
    from core.portfolio_fast_data import pack_prepared_stock_data, build_normal_setup_index, build_trade_stats_index
    from services import portfolio_replay as service

    calendar = tuple(pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"]))
    frame = pd.DataFrame(dict(Open=[100.] * 3, High=[102.] * 3, Low=[98.] * 3,
                              Close=[100.] * 3, Volume=[1000.] * 3, ATR=[2.] * 3,
                              buy_limit=[100.] * 3, is_setup=[True, False, False],
                              ind_sell_signal=[False] * 3), index=calendar)
    frame.attrs["premarket_evidence"] = make_synthetic_premarket_evidence(["2330"])
    frame.attrs["exchange_calendar"] = [str(day.date()) for day in calendar]
    market = {"2330": pack_prepared_stock_data(frame)}
    context = dict(sorted_dates=calendar, all_dfs_fast=market, all_trade_logs={},
                   all_pit_stats_index={"2330": build_trade_stats_index([])},
                   normal_setup_index=build_normal_setup_index(market, calendar), prep_wall_sec=0.)
    record = dict(effective_date_text="2024-01-02", effective_end_date_text="2024-01-03",
                  effective_date=calendar[1].date(), year=2024, params_obj=params,
                  params_signature="synthetic-calendar")
    ensemble_record = {**record, "members": [dict(params_obj=params, params_signature="synthetic-calendar", member_index=1, seed=42)]}
    kwargs = dict(max_positions=1, enable_rotation=False, start_year=2024,
                  start_date="2024-01-02", end_date="2024-01-03", benchmark_ticker="2330",
                  verbose=False, use_prepared_cache=False, write_prepared_cache=False)
    # Only the prepared source and published schedule are fixture substitutions.
    # The actual timeline, admission, reservation and outcomes all execute.
    for name, runner in (("schedule", service.run_portfolio_simulation_with_param_schedule),
                         ("ensemble", service.run_portfolio_simulation_with_param_ensemble)):
        with ExitStack() as stack:
            stack.enter_context(patch.object(service, "resolve_raw_universe_required_min_rows", return_value=None))
            stack.enter_context(patch.object(service, "build_active_param_objects_from_payload", return_value=[record]))
            stack.enter_context(patch.object(service, "_load_contexts_for_active_schedule", return_value={"2024-01-02": context}))
            stack.enter_context(patch.object(service, "build_active_param_ensemble_objects_from_payload", return_value=[ensemble_record]))
            stack.enter_context(patch.object(service, "_load_contexts_for_active_ensemble_schedule", return_value={"2024-01-02": [context]}))
            stack.enter_context(patch.object(service, "get_active_param_ensemble_policy", return_value=dict(seed_count=1, min_agree=1)))
            stack.enter_context(patch.object(service, "resolve_active_param_ensemble_mode", return_value="rolling"))
            stack.enter_context(patch.object(service, "get_active_param_ensemble_date_range", return_value=("2024-01-02", "2024-01-03")))
            timeline = stack.enter_context(patch.object(service, "run_portfolio_timeline", wraps=service.run_portfolio_timeline))
            result = runner("synthetic-calendar-fixture", {}, **kwargs)
        check(name + "_forwards_prior_year_session", list(calendar), list(timeline.call_args.kwargs["trading_calendar"]))
        buys = result[1].loc[result[1]["Type"].str.startswith("買進")]
        check(name + "_first_session_uses_prior_year_signal", ["2024-01-02"], pd.to_datetime(buys["Date"]).dt.strftime("%Y-%m-%d").tolist())
        check(name + "_evaluation_stays_in_requested_year", ["2024-01-02", "2024-01-03"], pd.to_datetime(result[0]["Date"]).dt.strftime("%Y-%m-%d").tolist())
