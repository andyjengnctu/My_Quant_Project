import copy
from unittest.mock import patch

import pandas as pd

from core.data_utils import get_required_min_rows, sanitize_ohlcv_dataframe
from core.portfolio_fast_data import pack_prepared_stock_data, prep_stock_data_and_trades

from .module_loader import load_module_from_candidates, get_project_root_path
from .portfolio_payloads import build_portfolio_stats_payload
from .tool_check_common import resolve_source_date_column, suppress_tool_output


def _verified_single_stock_validation_calendar(requested_dates, *, start_year, project_root=None):
    """A single ticker's observed dates only declare the evaluation bounds.

    The neutral immutable Provider Snapshot verifies the actual market sessions.
    No quote union, business-day generator, or audit output is a substitute.
    """
    from core.file_integrity import canonical_json_sha256
    from core.market_data_premarket_policy import MarketEvidenceBlocked
    from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive
    from services.breakout_quality.trade_count_source import load_verified_exchange_calendar

    root = get_project_root_path() if project_root is None else project_root
    try:
        requested = pd.DatetimeIndex(requested_dates).normalize()
        if requested.empty or requested.hasnans:
            raise ValueError("Evaluation dates are empty or invalid")
        lower = max(requested.min(), pd.Timestamp(year=int(start_year), month=1, day=1))
        upper = requested.max()
        if lower > upper:
            raise ValueError("Evaluation date bounds are empty")
        archive = load_ready_provider_snapshot_archive(root)
        calendar = load_verified_exchange_calendar(root, archive.snapshot_fingerprint)
        if calendar.empty or calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
            raise ValueError("Verified exchange calendar is invalid")
        if calendar.min() > lower or calendar.max() < upper:
            raise ValueError("Verified exchange calendar does not cover the evaluation bounds")
        if not requested[(requested >= lower) & (requested <= upper)].isin(calendar).all():
            raise ValueError("Stock observation lies outside the verified exchange calendar")
        identity = {
            "source_dataset": "TaiwanStockTradingDate",
            "provider_snapshot_fingerprint": archive.snapshot_fingerprint,
            "calendar_sha256": canonical_json_sha256(calendar.strftime("%Y-%m-%d").tolist()),
            "start_date": lower.strftime("%Y-%m-%d"), "end_date": upper.strftime("%Y-%m-%d"),
        }
        return calendar, lower, upper, identity
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise MarketEvidenceBlocked(f"Single-stock validation requires verified exchange-calendar evidence: {exc}") from exc


def _build_portfolio_stats_from_result(result, module_path, *, sorted_dates=None, start_year=None):
    (
        _df_eq,
        _df_tr,
        tot_ret,
        mdd,
        trade_count,
        win_rate,
        pf_ev,
        pf_payoff,
        final_eq,
        avg_exp,
        max_exp,
        bm_ret,
        bm_mdd,
        total_missed,
        total_missed_sells,
        r_sq,
        m_win_rate,
        bm_r_sq,
        bm_m_win_rate,
        normal_trade_count,
        extended_trade_count,
        annual_trades,
        reserved_buy_fill_rate,
        annual_return_pct,
        bm_annual_return_pct,
        pf_profile,
    ) = result

    return build_portfolio_stats_payload(
        module_path=module_path,
        df_trades=_df_tr,
        total_return=tot_ret,
        mdd=mdd,
        trade_count=trade_count,
        win_rate=win_rate,
        pf_ev=pf_ev,
        pf_payoff=pf_payoff,
        final_eq=final_eq,
        avg_exp=avg_exp,
        max_exp=max_exp,
        bm_ret=bm_ret,
        bm_mdd=bm_mdd,
        total_missed=total_missed,
        total_missed_sells=total_missed_sells,
        r_sq=r_sq,
        m_win_rate=m_win_rate,
        bm_r_sq=bm_r_sq,
        bm_m_win_rate=bm_m_win_rate,
        normal_trade_count=normal_trade_count,
        extended_trade_count=extended_trade_count,
        annual_trades=annual_trades,
        reserved_buy_fill_rate=reserved_buy_fill_rate,
        annual_return_pct=annual_return_pct,
        bm_annual_return_pct=bm_annual_return_pct,
        profile_stats=pf_profile,
        sorted_dates=sorted_dates,
        start_year=start_year,
    )


def run_portfolio_sim_tool_check_for_dir(data_dir, params, *, max_positions, enable_rotation, start_year, benchmark_ticker):
    module, module_path = load_module_from_candidates(
        "portfolio_sim_module",
        ["apps/portfolio_sim.py"],
        required_attrs=["run_portfolio_simulation"],
    )

    # This directory adapter is used only by the disposable synthetic bundles.
    # Supply their declared market evidence at the public engine boundary; the
    # production policy, candidate/reservation, and outcome code still run.
    from services import portfolio_replay
    from .synthetic_portfolio_market import with_synthetic_portfolio_market, synthetic_frame_market_readers
    from core.data_utils import discover_unique_csv_inputs
    inputs, _ = discover_unique_csv_inputs(data_dir)
    frames = {ticker: pd.read_csv(path) for ticker, path in inputs}
    with synthetic_frame_market_readers(frames), patch.object(portfolio_replay, "run_portfolio_timeline",
                      with_synthetic_portfolio_market(portfolio_replay.run_portfolio_timeline)):
        result = suppress_tool_output(
            module.run_portfolio_simulation,
            data_dir=data_dir,
            params=copy.deepcopy(params),
            max_positions=max_positions,
            enable_rotation=enable_rotation,
            start_year=start_year,
            benchmark_ticker=benchmark_ticker,
            verbose=False,
        )
    return _build_portfolio_stats_from_result(result, module_path)


def run_portfolio_sim_tool_check(ticker, file_path, params, *, prepared_df=None, standalone_logs=None, packed_fast_data=None, sorted_dates=None, start_year=None):
    module, module_path = load_module_from_candidates(
        "portfolio_sim_module",
        ["apps/portfolio_sim.py"],
        required_attrs=["run_portfolio_simulation_prepared"],
    )

    if prepared_df is None or standalone_logs is None:
        source_df = pd.read_csv(file_path)
        date_col = resolve_source_date_column(source_df, ticker)
        parsed_dates = pd.to_datetime(source_df[date_col], errors="coerce")
        min_year = parsed_dates.dt.year.min()
        if pd.isna(min_year):
            raise ValueError(f"{ticker}: 日期欄位 {date_col} 無任何可解析日期")
        if start_year is not None:
            min_year = int(start_year)

        min_rows_needed = get_required_min_rows(params)
        clean_df, _sanitize_stats = sanitize_ohlcv_dataframe(source_df, ticker, min_rows=min_rows_needed)
        from services.market_data.research_execution_context import bind_research_execution_context
        bind_research_execution_context({ticker: clean_df})
        prepared_df, standalone_logs = prep_stock_data_and_trades(clean_df, params)
    else:
        if prepared_df.empty:
            raise ValueError(f"{ticker}: prepared_df 不可為空")
        min_year = int(pd.Timestamp(prepared_df.index.min()).year) if start_year is None else int(start_year)

    fast_data = packed_fast_data if packed_fast_data is not None else pack_prepared_stock_data(prepared_df)
    requested_dates = sorted_dates if sorted_dates is not None else prepared_df.index
    effective_sorted_dates, evaluation_start, evaluation_end, calendar_identity = (
        _verified_single_stock_validation_calendar(requested_dates, start_year=int(min_year))
    )

    result = suppress_tool_output(
        module.run_portfolio_simulation_prepared,
        all_dfs_fast={ticker: fast_data},
        all_trade_logs={ticker: standalone_logs},
        sorted_dates=effective_sorted_dates,
        params=copy.deepcopy(params),
        max_positions=1,
        enable_rotation=False,
        start_year=int(min_year),
        start_date=evaluation_start,
        end_date=evaluation_end,
        benchmark_ticker=ticker,
        verbose=False,
    )
    stats = _build_portfolio_stats_from_result(
        result,
        module_path,
        sorted_dates=effective_sorted_dates[(effective_sorted_dates >= evaluation_start) & (effective_sorted_dates <= evaluation_end)].tolist(),
        start_year=int(min_year),
    )
    stats["market_calendar_evidence"] = calendar_identity
    return stats
