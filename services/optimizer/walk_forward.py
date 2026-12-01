from __future__ import annotations

import csv
import json
import os
from typing import Iterable

import pandas as pd

# Standalone walk-forward service also composes the original Filter callback port.
from filters.breakout_quality import runtime as _breakout_quality_runtime_adapter

from core.portfolio_engine import run_portfolio_timeline
from services.market_data.research_execution_context import research_execution_dates
from core.portfolio_run_result import as_portfolio_training_result
from core.portfolio_stats import calc_plain_romd, calc_portfolio_score
from core.runtime_utils import get_taipei_now
from core.display_policy import format_system_score_for_display

WF_MIN_TRAIN_YEARS = 8


def _safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _align_to_half_year_boundary(candidate_start: pd.Timestamp) -> pd.Timestamp:
    candidate_start = pd.Timestamp(candidate_start).normalize()
    jan_boundary = pd.Timestamp(year=candidate_start.year, month=1, day=1)
    jul_boundary = pd.Timestamp(year=candidate_start.year, month=7, day=1)
    if candidate_start <= jan_boundary:
        return jan_boundary
    if candidate_start <= jul_boundary:
        return jul_boundary
    return pd.Timestamp(year=candidate_start.year + 1, month=1, day=1)


def resolve_first_walk_forward_test_boundary(
    sorted_dates,
    *,
    min_train_years: int = WF_MIN_TRAIN_YEARS,
    train_start_year: int | None = None,
) -> pd.Timestamp | None:
    if sorted_dates is None or len(sorted_dates) == 0:
        return None

    sorted_timestamps = [pd.Timestamp(dt).normalize() for dt in sorted_dates]
    first_market_date = sorted_timestamps[0]
    if train_start_year is None:
        first_train_date = first_market_date
    else:
        requested_start = pd.Timestamp(year=int(train_start_year), month=1, day=1)
        first_train_date = max(first_market_date, requested_start)
    return _align_to_half_year_boundary(first_train_date + pd.DateOffset(years=int(min_train_years)))


def build_test_holdout_period(
    sorted_dates,
    *,
    min_train_years: int = WF_MIN_TRAIN_YEARS,
    train_start_year: int | None = None,
    oos_start_year: int | None = None,
    train_start_date: str | None = None,
    oos_start_date: str | None = None,
    oos_end_date: str | None = None,
) -> dict | None:
    if sorted_dates is None or len(sorted_dates) == 0:
        return None

    sorted_timestamps = [pd.Timestamp(dt).normalize() for dt in sorted_dates]
    first_market_date = sorted_timestamps[0]
    data_last_date = sorted_timestamps[-1]
    if train_start_date:
        requested_start = max(first_market_date, pd.Timestamp(train_start_date).normalize())
    elif train_start_year is None:
        requested_start = first_market_date
    else:
        requested_start = max(first_market_date, pd.Timestamp(year=int(train_start_year), month=1, day=1))
    if oos_start_date:
        first_test_start = pd.Timestamp(oos_start_date).normalize()
    elif oos_start_year is not None:
        first_test_start = pd.Timestamp(year=int(oos_start_year), month=1, day=1)
    else:
        first_test_start = resolve_first_walk_forward_test_boundary(
            sorted_timestamps,
            min_train_years=min_train_years,
            train_start_year=train_start_year,
        )
    if first_test_start is None:
        return None

    last_date = min(data_last_date, pd.Timestamp(oos_end_date).normalize()) if oos_end_date else data_last_date
    train_end = first_test_start - pd.Timedelta(days=1)
    if train_end < requested_start:
        return None

    test_dates = [dt for dt in sorted_timestamps if first_test_start <= dt <= last_date]
    if not test_dates:
        return None

    return {
        'label': 'OOS',
        'train_start': requested_start.strftime('%Y-%m-%d'),
        'train_end': train_end.strftime('%Y-%m-%d'),
        'oos_start': first_test_start.strftime('%Y-%m-%d'),
        'oos_end': last_date.strftime('%Y-%m-%d'),
        'test_dates': test_dates,
    }


def _evaluate_single_holdout_period(
    *,
    holdout_period: dict,
    trading_calendar,
    all_dfs_fast,
    all_trade_logs,
    params,
    max_positions,
    enable_rotation,
    benchmark_ticker: str,
    pit_stats_index=None,
    include_equity_curve: bool = False,
) -> dict | None:
    test_dates = list(holdout_period.get('test_dates') or [])
    if not test_dates:
        return None
    benchmark_data = all_dfs_fast.get(str(benchmark_ticker), None)
    pf_profile = {"_timing_enabled": False, "capture_equity_curve": bool(include_equity_curve)}
    equity_curve_rows = []
    portfolio_metrics = as_portfolio_training_result(
        run_portfolio_timeline(
            all_dfs_fast,
            all_trade_logs,
            test_dates,
            pd.Timestamp(test_dates[0]).year,
            params,
            max_positions,
            enable_rotation,
            benchmark_ticker=benchmark_ticker,
            benchmark_data=benchmark_data,
            is_training=True,
            profile_stats=pf_profile,
            verbose=False,
            pit_stats_index=pit_stats_index,
            trading_calendar=trading_calendar,
        )
    )
    if include_equity_curve:
        benchmark_col = f"Benchmark_{benchmark_ticker}_Pct"
        for row in list(pf_profile.get("equity_curve") or []):
            equity_curve_rows.append({
                "date": str(row.get("Date") or ""),
                "equity": float(row.get("Equity", 0.0) or 0.0),
                "strategy_return_pct": float(row.get("Strategy_Return_Pct", 0.0) or 0.0),
                "benchmark_return_pct": float(row.get(benchmark_col, 0.0) or 0.0),
            })
    min_full_year_return_pct = float(pf_profile.get('min_full_year_return_pct', 0.0))
    min_month_return_pct = float(pf_profile.get('min_month_return_pct', 0.0))
    min_quarter_return_pct = float(pf_profile.get('min_quarter_return_pct', 0.0))
    portfolio_total_r = float(pf_profile.get('portfolio_total_r', 0.0))
    portfolio_median_r = float(pf_profile.get('portfolio_median_r', 0.0))
    score_total_r = float(pf_profile.get('score_total_r', pf_profile.get('single_stock_total_r', 0.0)) or 0.0)
    score_median_r = float(pf_profile.get('score_median_r', pf_profile.get('single_stock_median_r', 0.0)) or 0.0)
    benchmark_min_full_year_return_pct = float(pf_profile.get('bm_min_full_year_return_pct', 0.0))
    benchmark_min_month_return_pct = float(pf_profile.get('bm_min_month_return_pct', 0.0))
    benchmark_min_quarter_return_pct = float(pf_profile.get('bm_min_quarter_return_pct', 0.0))
    test_score_romd = calc_portfolio_score(
        portfolio_metrics.total_return_pct,
        portfolio_metrics.max_drawdown_pct,
        portfolio_metrics.monthly_win_rate_pct,
        portfolio_metrics.log_r_squared,
        annual_return_pct=portfolio_metrics.annual_return_pct,
        trade_win_rate_pct=portfolio_metrics.win_rate_pct,
        min_full_year_return_pct=min_full_year_return_pct,
        min_month_return_pct=min_month_return_pct,
        min_quarter_return_pct=min_quarter_return_pct,
        total_r=score_total_r,
        median_r=score_median_r,
    )
    return {
        'label': str(holdout_period.get('label') or 'OOS'),
        'train_start': str(holdout_period.get('train_start') or ''),
        'train_end': str(holdout_period.get('train_end') or ''),
        'oos_start': str(holdout_period.get('oos_start') or ''),
        'oos_end': str(holdout_period.get('oos_end') or ''),
        'test_score_romd': float(test_score_romd),
        'ret_pct': float(portfolio_metrics.total_return_pct),
        'annual_return_pct': float(portfolio_metrics.annual_return_pct),
        'min_full_year_return_pct': min_full_year_return_pct,
        'full_year_count': int(pf_profile.get('full_year_count', 0)),
        'min_month_return_pct': min_month_return_pct,
        'full_month_count': int(pf_profile.get('full_month_count', 0)),
        'min_quarter_return_pct': min_quarter_return_pct,
        'full_quarter_count': int(pf_profile.get('full_quarter_count', 0)),
        'mdd': float(portfolio_metrics.max_drawdown_pct),
        'trade_count': int(portfolio_metrics.trade_count),
        'normal_trades': int(pf_profile.get('normal_trades', portfolio_metrics.normal_trade_count) or 0),
        'extended_trades': int(pf_profile.get('extended_trades', portfolio_metrics.extended_trade_count) or 0),
        'breakout_trades': int(pf_profile.get('breakout_trades', pf_profile.get('normal_trades', portfolio_metrics.normal_trade_count)) or 0),
        'reentry_trades': int(pf_profile.get('reentry_trades', 0) or 0),
        'annual_trades': float(portfolio_metrics.annual_trades),
        'reserved_buy_fill_rate': float(portfolio_metrics.reserved_buy_fill_rate),
        'win_rate': float(portfolio_metrics.win_rate_pct),
        'pf_payoff': float(portfolio_metrics.portfolio_payoff),
        'pf_ev': float(portfolio_metrics.portfolio_ev),
        'portfolio_total_r': float(portfolio_total_r),
        'portfolio_median_r': float(portfolio_median_r),
        'score_total_r': float(score_total_r),
        'score_median_r': float(score_median_r),
        'score_r_source': str(pf_profile.get('score_r_source', 'single_stock')),
        'r_squared': float(portfolio_metrics.log_r_squared),
        'monthly_win_rate': float(portfolio_metrics.monthly_win_rate_pct),
        'final_equity': float(portfolio_metrics.final_equity),
        'avg_exposure': float(portfolio_metrics.average_exposure),
        'max_exposure': float(portfolio_metrics.maximum_exposure),
        'missed_buys': int(portfolio_metrics.missed_buy_count),
        'missed_sells': int(portfolio_metrics.missed_sell_count),
        'benchmark_return_pct': float(portfolio_metrics.benchmark_return_pct),
        'benchmark_annual_return_pct': float(portfolio_metrics.benchmark_annual_return_pct),
        'benchmark_min_full_year_return_pct': benchmark_min_full_year_return_pct,
        'benchmark_min_month_return_pct': benchmark_min_month_return_pct,
        'benchmark_min_quarter_return_pct': benchmark_min_quarter_return_pct,
        'benchmark_mdd': float(portfolio_metrics.benchmark_max_drawdown_pct),
        'benchmark_r_squared': float(portfolio_metrics.benchmark_log_r_squared),
        'benchmark_monthly_win_rate': float(portfolio_metrics.benchmark_monthly_win_rate_pct),
        'benchmark_score_romd': float(calc_plain_romd(portfolio_metrics.benchmark_return_pct, portfolio_metrics.benchmark_max_drawdown_pct)),
        'initial_capital': float(getattr(params, 'initial_capital', 0.0) or 0.0),
        'equity_curve': equity_curve_rows,
    }


def evaluate_walk_forward(
    *,
    all_dfs_fast,
    all_trade_logs,
    sorted_dates,
    params,
    max_positions,
    enable_rotation,
    benchmark_ticker: str = '0050',
    min_train_years: int = WF_MIN_TRAIN_YEARS,
    train_start_year: int | None = None,
    oos_start_year: int | None = None,
    train_start_date: str | None = None,
    oos_start_date: str | None = None,
    oos_end_date: str | None = None,
    pit_stats_index=None,
    holdout_period: dict | None = None,
    include_equity_curve: bool = False,
):
    # AI: Direct callers also validate the original request; a projected prep
    # grid cannot silently move an uncovered train/OOS boundary forward.
    trading_calendar, _execution_dates = research_execution_dates(
        all_dfs_fast, start_date=train_start_date, start_year=train_start_year,
    )
    if holdout_period is None:
        holdout_period = build_test_holdout_period(
            sorted_dates,
            min_train_years=min_train_years,
            train_start_year=train_start_year,
            oos_start_year=oos_start_year,
            train_start_date=train_start_date,
            oos_start_date=oos_start_date,
            oos_end_date=oos_end_date,
        )
    period_metrics = None
    if holdout_period is not None:
        period_metrics = _evaluate_single_holdout_period(
            holdout_period=holdout_period,
            trading_calendar=trading_calendar,
            all_dfs_fast=all_dfs_fast,
            all_trade_logs=all_trade_logs,
            params=params,
            max_positions=max_positions,
            enable_rotation=enable_rotation,
            benchmark_ticker=benchmark_ticker,
            pit_stats_index=pit_stats_index,
            include_equity_curve=bool(include_equity_curve),
        )

    summary = {
        'period_count': 1 if period_metrics is not None else 0,
        'train_start_year': None if train_start_year is None else int(train_start_year),
        'min_train_years': int(min_train_years),
        'oos_start': '' if period_metrics is None else str(period_metrics.get('oos_start') or ''),
        'oos_end': '' if period_metrics is None else str(period_metrics.get('oos_end') or ''),
        'oos_start_year': None if oos_start_year is None else int(oos_start_year),
        'train_start_date': '' if train_start_date is None else str(train_start_date),
        'oos_start_date': '' if oos_start_date is None else str(oos_start_date),
        'oos_end_date': '' if oos_end_date is None else str(oos_end_date),
        'test_score_romd': 0.0 if period_metrics is None else float(period_metrics.get('test_score_romd', 0.0)),
        'test_return_pct': 0.0 if period_metrics is None else float(period_metrics.get('ret_pct', 0.0)),
        'test_mdd': 0.0 if period_metrics is None else float(period_metrics.get('mdd', 0.0)),
        'test_annual_trades': 0.0 if period_metrics is None else float(period_metrics.get('annual_trades', 0.0)),
        'test_fill_rate': 0.0 if period_metrics is None else float(period_metrics.get('reserved_buy_fill_rate', 0.0)),
    }
    upgrade_gate = build_upgrade_gate_assessment(summary=summary)
    return {
        'summary': summary,
        'upgrade_gate': upgrade_gate,
        'period': period_metrics,
    }


def build_upgrade_gate_assessment(*, summary: dict) -> dict:
    period_count = int(summary.get('period_count', 0) or 0)
    quality_checks = [
        {
            'name': 'test_period_available',
            'actual': period_count,
            'threshold': '>= 1',
            'passed': period_count >= 1,
            'severity': 'quality',
            'note': '必須成功產生單一連續 test holdout 績效。',
        }
    ]
    quality_pass = all(bool(check['passed']) for check in quality_checks)
    status = 'pass' if quality_pass else 'fail'
    recommendation = '已產生單一連續 OOS 績效，可用於固定區間驗證。' if quality_pass else '無法產生單一連續 OOS 績效，暫不可驗證。'
    return {
        'status': status,
        'oos_ready': bool(quality_pass),
        'quality_gate': {'status': status, 'checks': quality_checks},
        'coverage_gate': {'status': 'pass', 'checks': []},
        'checks': quality_checks,
        'recommendation': recommendation,
    }


def _empty_test_period_metrics() -> dict:
    return {
        'period_count': 0,
        'oos_start': '',
        'oos_end': '',
        'total_return_pct': 0.0,
        'annualized_return_pct': 0.0,
        'min_full_year_return_pct': 0.0,
        'min_month_return_pct': 0.0,
        'min_quarter_return_pct': 0.0,
        'max_drawdown_pct': 0.0,
        'test_score_romd': 0.0,
        'trade_count': 0,
        'normal_trades': 0,
        'extended_trades': 0,
        'breakout_trades': 0,
        'reentry_trades': 0,
        'annual_trades': 0.0,
        'fill_rate': 0.0,
        'win_rate': 0.0,
        'payoff': 0.0,
        'ev': 0.0,
        'portfolio_total_r': 0.0,
        'portfolio_median_r': 0.0,
        'r_squared': 0.0,
        'monthly_win_rate': 0.0,
        'avg_exposure': 0.0,
        'final_equity': 0.0,
        'benchmark_total_return_pct': 0.0,
        'benchmark_annualized_return_pct': 0.0,
        'benchmark_min_full_year_return_pct': 0.0,
        'benchmark_min_month_return_pct': 0.0,
        'benchmark_min_quarter_return_pct': 0.0,
        'benchmark_max_drawdown_pct': 0.0,
        'benchmark_score_romd': 0.0,
        'benchmark_r_squared': 0.0,
        'benchmark_monthly_win_rate': 0.0,
    }


def build_test_period_metrics(report: dict | None) -> dict:
    period = dict((report or {}).get('period') or {})
    if not period:
        return _empty_test_period_metrics()
    return {
        'period_count': 1,
        'oos_start': str(period.get('oos_start') or ''),
        'oos_end': str(period.get('oos_end') or ''),
        'total_return_pct': float(period.get('ret_pct', 0.0)),
        'annualized_return_pct': float(period.get('annual_return_pct', 0.0)),
        'min_full_year_return_pct': float(period.get('min_full_year_return_pct', 0.0)),
        'min_month_return_pct': float(period.get('min_month_return_pct', 0.0)),
        'min_quarter_return_pct': float(period.get('min_quarter_return_pct', 0.0)),
        'max_drawdown_pct': float(period.get('mdd', 0.0)),
        'test_score_romd': float(period.get('test_score_romd', 0.0)),
        'trade_count': int(period.get('trade_count', 0) or 0),
        'normal_trades': int(period.get('normal_trades', 0) or 0),
        'extended_trades': int(period.get('extended_trades', 0) or 0),
        'breakout_trades': int(period.get('breakout_trades', period.get('normal_trades', 0)) or 0),
        'reentry_trades': int(period.get('reentry_trades', 0) or 0),
        'annual_trades': float(period.get('annual_trades', 0.0)),
        'fill_rate': float(period.get('reserved_buy_fill_rate', 0.0)),
        'win_rate': float(period.get('win_rate', 0.0)),
        'payoff': float(period.get('pf_payoff', 0.0)),
        'ev': float(period.get('pf_ev', 0.0)),
        'portfolio_total_r': float(period.get('portfolio_total_r', 0.0)),
        'portfolio_median_r': float(period.get('portfolio_median_r', 0.0)),
        'r_squared': float(period.get('r_squared', 0.0)),
        'monthly_win_rate': float(period.get('monthly_win_rate', 0.0)),
        'avg_exposure': float(period.get('avg_exposure', 0.0)),
        'final_equity': float(period.get('final_equity', 0.0)),
        'benchmark_total_return_pct': float(period.get('benchmark_return_pct', 0.0)),
        'benchmark_annualized_return_pct': float(period.get('benchmark_annual_return_pct', 0.0)),
        'benchmark_min_full_year_return_pct': float(period.get('benchmark_min_full_year_return_pct', 0.0)),
        'benchmark_min_month_return_pct': float(period.get('benchmark_min_month_return_pct', 0.0)),
        'benchmark_min_quarter_return_pct': float(period.get('benchmark_min_quarter_return_pct', 0.0)),
        'benchmark_max_drawdown_pct': float(period.get('benchmark_mdd', 0.0)),
        'benchmark_score_romd': float(period.get('benchmark_score_romd', 0.0)),
        'benchmark_r_squared': float(period.get('benchmark_r_squared', 0.0)),
        'benchmark_monthly_win_rate': float(period.get('benchmark_monthly_win_rate', 0.0)),
    }


def _format_pct(value: float) -> str:
    return f"{float(value):.2f}%"


def _format_gate_actual(name: str, actual) -> str:
    if 'score' in name:
        return format_system_score_for_display(actual, decimals=2)
    if 'trades' in name or 'available' in name or 'count' in name:
        return str(int(actual))
    if isinstance(actual, bool):
        return 'PASS' if actual else 'FAIL'
    return _format_pct(actual)


def write_walk_forward_report(*, output_dir: str, params_payload: dict, dataset_label: str, report: dict, best_trial_number: int | None, source_db_path: str, session_ts: str | None = None):
    os.makedirs(output_dir, exist_ok=True)
    resolved_session_ts = session_ts or get_taipei_now().strftime('%Y%m%d_%H%M%S_%f')
    base_name = f'oos_period_report_{resolved_session_ts}'
    json_path = os.path.join(output_dir, f'{base_name}.json')
    csv_path = os.path.join(output_dir, f'{base_name}.csv')
    md_path = os.path.join(output_dir, f'{base_name}.md')

    summary = dict(report.get('summary') or {})
    upgrade_gate = dict(report.get('upgrade_gate') or build_upgrade_gate_assessment(summary=summary))
    test_total = build_test_period_metrics(report)
    benchmark_test_total = {
        'oos_start': str(test_total.get('oos_start') or ''),
        'oos_end': str(test_total.get('oos_end') or ''),
        'total_return_pct': float(test_total.get('benchmark_total_return_pct', 0.0)),
        'annualized_return_pct': float(test_total.get('benchmark_annualized_return_pct', 0.0)),
        'min_full_year_return_pct': float(test_total.get('benchmark_min_full_year_return_pct', 0.0)),
        'min_month_return_pct': float(test_total.get('benchmark_min_month_return_pct', 0.0)),
        'min_quarter_return_pct': float(test_total.get('benchmark_min_quarter_return_pct', 0.0)),
        'max_drawdown_pct': float(test_total.get('benchmark_max_drawdown_pct', 0.0)),
        'test_score_romd': float(test_total.get('benchmark_score_romd', 0.0)),
        'r_squared': float(test_total.get('benchmark_r_squared', 0.0)),
        'monthly_win_rate': float(test_total.get('benchmark_monthly_win_rate', 0.0)),
    }
    payload = {
        'meta': {
            'dataset_label': str(dataset_label),
            'best_trial_number': None if best_trial_number is None else int(best_trial_number),
            'source_db_path': str(source_db_path),
            'session_ts': str(resolved_session_ts),
        },
        'params': dict(params_payload),
        'summary': summary,
        'upgrade_gate': upgrade_gate,
        'test_total': test_total,
        'benchmark_test_total': benchmark_test_total,
        'period': dict(report.get('period') or {}),
    }
    with open(json_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    period = dict(payload.get('period') or {})
    if period:
        fieldnames = list(period.keys())
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(period)
    else:
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['label', 'train_start', 'train_end', 'oos_start', 'oos_end', 'test_score_romd', 'ret_pct', 'mdd'])

    lines = [
        '# OOS 驗證報表',
        '',
        f'- 資料集：{dataset_label}',
        f"- 最佳 trial：{payload['meta']['best_trial_number'] if payload['meta']['best_trial_number'] is not None else 'N/A'}",
        f'- 記憶庫：`{source_db_path}`',
        f'- 產生時間：{resolved_session_ts}',
        '',
        '## Policy',
        '',
        '| 項目 | 數值 |',
        '|---|---:|',
        f"| train_start_year | {summary.get('train_start_year', 'N/A')} |",
        f"| min_train_years | {int(summary.get('min_train_years', 0))} |",
        '',
        '## OOS Period Total',
        '',
        '| 指標 | 策略 | 0050 |',
        '|---|---:|---:|',
        f"| OOS 區間 | {test_total.get('oos_start', '')} ~ {test_total.get('oos_end', '')} | {benchmark_test_total.get('oos_start', '')} ~ {benchmark_test_total.get('oos_end', '')} |",
        f"| OOS 系統得分 | {format_system_score_for_display(test_total.get('test_score_romd', 0.0), decimals=2)} | - |",
        f"| OOS RoMD | {calc_plain_romd(test_total.get('total_return_pct', 0.0), test_total.get('max_drawdown_pct', 0.0)):.2f} | {float(benchmark_test_total.get('test_score_romd', 0.0)):.2f} |",
        f"| OOS 總報酬率 | {_format_pct(test_total.get('total_return_pct', 0.0))} | {_format_pct(benchmark_test_total.get('total_return_pct', 0.0))} |",
        f"| 年化報酬率 | {_format_pct(test_total.get('annualized_return_pct', 0.0))} | {_format_pct(benchmark_test_total.get('annualized_return_pct', 0.0))} |",
        f"| 完整年度最差報酬 | {_format_pct(test_total.get('min_full_year_return_pct', 0.0))} | {_format_pct(benchmark_test_total.get('min_full_year_return_pct', 0.0))} |",
        f"| 完整季度最差報酬 | {_format_pct(test_total.get('min_quarter_return_pct', 0.0))} | {_format_pct(benchmark_test_total.get('min_quarter_return_pct', 0.0))} |",
        f"| 完整月度最差報酬 | {_format_pct(test_total.get('min_month_return_pct', 0.0))} | {_format_pct(benchmark_test_total.get('min_month_return_pct', 0.0))} |",
        f"| 最大回撤 | {_format_pct(test_total.get('max_drawdown_pct', 0.0))} | {_format_pct(benchmark_test_total.get('max_drawdown_pct', 0.0))} |",
        '',
        '## Gate',
        '',
        f"- 狀態：`{upgrade_gate.get('status', 'fail')}`",
        f"- 建議：{upgrade_gate.get('recommendation', 'N/A')}",
        '',
        '| Gate | 檢查項目 | 實際值 | 門檻 | 結果 | 說明 |',
        '|---|---|---:|---:|---|---|',
    ]
    for gate_name, gate_payload in (('quality', upgrade_gate.get('quality_gate') or {}), ('coverage', upgrade_gate.get('coverage_gate') or {})):
        for check in list(gate_payload.get('checks') or []):
            lines.append(
                f"| {gate_name} | {check['name']} | {_format_gate_actual(str(check['name']), check.get('actual'))} | {check.get('threshold', '')} | {'PASS' if check.get('passed') else 'FAIL'} | {check.get('note', '')} |"
            )
    lines.extend([
        '',
        '## OOS Period Detail',
        '',
        '| 區間 | 訓練區間 | OOS 區間 | OOS 系統得分 | OOS RoMD | 總報酬率 | MDD | 年化交易次數 | 買進成交率 | 0050 報酬率 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    if period:
        lines.append(
            f"| {period.get('label', 'TEST')} | {period.get('train_start', '')} ~ {period.get('train_end', '')} | {period.get('oos_start', '')} ~ {period.get('oos_end', '')} | {format_system_score_for_display(period.get('test_score_romd', 0.0), decimals=2)} | {calc_plain_romd(period.get('ret_pct', 0.0), period.get('mdd', 0.0)):.2f} | {_format_pct(period.get('ret_pct', 0.0))} | {_format_pct(period.get('mdd', 0.0))} | {float(period.get('annual_trades', 0.0)):.2f} | {_format_pct(period.get('reserved_buy_fill_rate', 0.0))} | {_format_pct(period.get('benchmark_return_pct', 0.0))} |"
        )
    with open(md_path, 'w', encoding='utf-8') as handle:
        handle.write("\n".join(lines) + "\n")
    return {'json_path': json_path, 'csv_path': csv_path, 'md_path': md_path}


