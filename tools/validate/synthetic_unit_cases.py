import copy
from unittest.mock import patch

import numpy as np
import pandas as pd

from core import backtest_core as backtest_core_module
from core import portfolio_fast_data as portfolio_fast_data_module
from core.backtest_finalize import finalize_open_position_at_end
from core.config import V16StrategyParams
from core.entry_plans import build_cash_capped_entry_plan, build_position_from_entry_fill
from core.exact_accounting import (
    calc_reconciled_exit_display_pnl,
    build_buy_ledger_from_price,
    build_sell_ledger_from_price,
    calc_entry_total_cost,
    calc_buy_net_total_milli_from_milli,
    calc_sell_net_total_milli_from_milli,
    calc_liquidation_net_total_milli_from_price,
    calc_exit_net_total,
    calc_risk_budget_milli,
    milli_to_money,
    money_to_milli,
    price_to_milli,
    infer_security_profile,
    resolve_sell_tax_ppm,
    round_money_for_display,
    round_price_to_tick_milli,
    sync_position_display_fields,
)
from core.fee_rebate import (
    accrue_fee_rebate,
    create_fee_rebate_state,
    get_fee_rebate_receivable_milli,
    settle_fee_rebate,
)
from core.history_filters import evaluate_history_candidate_metrics
from core.portfolio_engine import run_portfolio_timeline
from core.portfolio_run_result import (
    as_portfolio_training_result,
    as_portfolio_reporting_result,
)
from core.portfolio_fast_data import (
    merge_static_market_with_dynamic,
    pack_static_market_data,
    prep_optimizer_stock_data_bundle,
)
from core.portfolio_stats import (
    build_full_month_return_stats,
    build_full_quarter_return_stats,
    build_full_year_return_stats,
    calc_annual_return_pct,
    calc_portfolio_score,
    calc_curve_stats,
    calc_sim_years,
    find_sim_start_idx,
)
from core.portfolio_exits import closeout_open_positions
from core.position_step import SETTLEMENT_BASIS_BROKER_CASH, SETTLEMENT_BASIS_LEDGER_NET, execute_bar_step
from core import price_utils as price_utils_module
from core.native_optimizer_hotpath import (
    is_native_optimizer_hotpath_available,
    rolling_max_shift1_into,
    ewm_adjust_false_from_seed_into,
    scan_reentry_watch_span,
)
from core.price_utils import (
    adjust_long_buy_limit,
    adjust_long_sell_fill_price,
    calc_entry_price,
    calc_half_take_profit_sell_qty,
    calc_limit_down_price,
    calc_limit_up_price,
    calc_net_sell_price,
    calc_position_size,
    can_execute_half_take_profit,
    get_tick_size,
    get_tick_size_array,
    is_limit_down_bar,
    is_limit_up_bar,
)
from core import signal_utils as signal_utils_module
from core.signal_utils import generate_signals

from .checks import bind_synthetic_case, bind_checks, add_check, raises_expected


def validate_price_utils_unit_case(_base_params):
    params = V16StrategyParams()
    case_id = "UNIT_PRICE_UTILS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_price_utils')

    sized_qty = calc_position_size(100.0, 95.0, 10_000.0, 0.02, params)
    entry_ledger = build_buy_ledger_from_price(100.0, sized_qty, params)
    stop_ledger = build_sell_ledger_from_price(95.0, sized_qty, params)
    entry_cost = milli_to_money(entry_ledger["net_buy_total_milli"])
    exit_net = milli_to_money(stop_ledger["net_sell_total_milli"])
    actual_risk = entry_cost - exit_net

    check("buy_limit_rounds_down_to_tick", 10.0, adjust_long_buy_limit(10.03), tol=1e-9)
    check("sell_fill_rounds_down_to_tick", 10.0, adjust_long_sell_fill_price(10.03), tol=1e-9)
    check("entry_price_uses_min_fee", 100.1, calc_entry_price(100.0, 10, params), tol=1e-9)
    check("net_sell_price_includes_fee_and_tax", 99.6, calc_net_sell_price(100.0, 10, params), tol=1e-9)
    check("position_size_expected_qty", 29, sized_qty)
    check("position_size_entry_cost_respects_cap", True, entry_cost <= 10_000.0)
    check("position_size_actual_risk_respects_limit", True, actual_risk <= 200.0 + 1e-9)
    check("invalid_stop_returns_zero_qty", 0, calc_position_size(100.0, 101.0, 10_000.0, 0.02, params))
    # A previously compiled kernel knows only the board-lot NT$20 minimum.
    # Sub-board-lot sizing must fall back to the same NT$1 Python contract.
    with patch.object(price_utils_module, "_NATIVE_HOTPATH_ENABLED", False):
        _odd_python_qty = calc_position_size(100.0, 95.0, 20_000.0, 0.05, params)
    with patch.object(price_utils_module, "_NATIVE_HOTPATH_ENABLED", True), patch.object(
        price_utils_module, "_native_calc_position_size_exact", return_value=0,
    ):
        _odd_native_fallback_qty = calc_position_size(100.0, 95.0, 20_000.0, 0.05, params)
    check("native_sizing_odd_lot_policy_falls_back_to_canonical_python", _odd_python_qty, _odd_native_fallback_qty)

    # The native extension is optional at formal-test time.  When it is built,
    # require exact parity with the canonical Python sizing path; when it is
    # absent, require the Python fallback to remain fully operational.
    native_available = is_native_optimizer_hotpath_available()
    with patch.object(price_utils_module, "_NATIVE_HOTPATH_ENABLED", False):
        reference_qty = price_utils_module.calc_position_size(
            100.0, 95.0, 10_000.0, 0.02, params, ticker="2330", trade_date="2026-01-02"
        )
    if native_available:
        with patch.object(price_utils_module, "_NATIVE_HOTPATH_ENABLED", True):
            native_qty = price_utils_module.calc_position_size(
                100.0, 95.0, 10_000.0, 0.02, params, ticker="2330", trade_date="2026-01-02"
            )
        check("native_position_size_matches_python_reference_exactly", reference_qty, native_qty)
    else:
        check("native_hotpath_optional_python_fallback_operational", reference_qty, sized_qty)
    check("half_take_profit_qty_for_odd_lot", 1, calc_half_take_profit_sell_qty(3, 0.5))
    check("half_take_profit_qty_blocks_full_liquidation", 0, calc_half_take_profit_sell_qty(1, 0.5))
    check("can_execute_half_tp_false_for_single_share", False, can_execute_half_take_profit(1, 0.5))
    check("can_execute_half_tp_true_for_three_shares", True, can_execute_half_take_profit(3, 0.5))

    summary["checked_qty"] = sized_qty
    summary["native_hotpath_available"] = bool(native_available)
    return results, summary


def validate_history_filters_unit_case(_base_params):
    import config.training_policy as training_policy

    case_id = "UNIT_HISTORY_FILTERS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_history_filters')
    params = V16StrategyParams()
    params.use_history_threshold = True

    params.min_history_trades = 0
    params.min_history_ev = -1e9
    params.min_history_win_rate = 0.0

    original_ev_method = training_policy.EV_CALC_METHOD
    try:
        params.min_history_trades = 0
        params.min_history_ev = 0.0
        params.min_history_win_rate = 0.0
        zero_allowed = evaluate_history_candidate_metrics(0, 0, 0.0, 0.0, 0.0, params)
        check("zero_history_can_be_allowed", (True, 0.0, 0.0, 0), zero_allowed)

        params.min_history_trades = 5
        insufficient = evaluate_history_candidate_metrics(4, 3, 2.0, 3.0, -1.0, params)
        check("insufficient_trade_count_rejected", False, insufficient[0])
        check("insufficient_trade_count_preserved", 4, insufficient[3])

        training_policy.EV_CALC_METHOD = "A"
        params.min_history_trades = 1
        params.min_history_ev = 0.4
        params.min_history_win_rate = 0.7
        method_a = evaluate_history_candidate_metrics(4, 3, 2.0, 3.0, -1.0, params)
        check("method_a_candidate_true", True, method_a[0])
        check("method_a_expected_value", 0.5, method_a[1], tol=1e-9)
        check("method_a_win_rate", 0.75, method_a[2], tol=1e-9)

        training_policy.EV_CALC_METHOD = "B"
        params.min_history_ev = 1.4
        params.min_history_win_rate = 0.5
        method_b = evaluate_history_candidate_metrics(4, 2, 0.0, 4.0, -1.0, params)
        check("method_b_candidate_true", True, method_b[0])
        check("method_b_expected_value", 1.5, method_b[1], tol=1e-9)
        check("method_b_win_rate", 0.5, method_b[2], tol=1e-9)

        params.min_history_ev = 90.0
        params.min_history_win_rate = 1.0
        all_win = evaluate_history_candidate_metrics(3, 3, 0.0, 6.0, 0.0, params)
        check("method_b_all_win_candidate_true", True, all_win[0])
        check("method_b_all_win_payoff_cap_fallback", 99.9, all_win[1], tol=1e-9)

        params.min_history_ev = -0.5
        params.min_history_win_rate = 0.1
        all_loss = evaluate_history_candidate_metrics(3, 0, -3.0, 0.0, -3.0, params)
        check("method_b_all_loss_expected_value", -1.0, all_loss[1], tol=1e-9)
        check("method_b_all_loss_win_rate", 0.0, all_loss[2], tol=1e-9)
    finally:
        training_policy.EV_CALC_METHOD = original_ev_method

    summary["ev_methods_checked"] = ["A", "B"]
    return results, summary


def _build_compiled_signal_equivalence_df():
    close_values = []
    base = 100.0
    for idx in range(80):
        cycle_pos = idx % 12
        if cycle_pos < 6:
            close_value = base + 0.1 * cycle_pos
        elif cycle_pos == 6:
            close_value = base + 5.0
        elif cycle_pos == 7:
            close_value = base + 7.0
        elif cycle_pos == 8:
            close_value = base + 9.0
        elif cycle_pos == 9:
            close_value = base + 8.0
        elif cycle_pos == 10:
            close_value = base + 6.0
        else:
            close_value = base + 3.0
            base += 2.0
        close_values.append(close_value)

    close = np.asarray(close_values, dtype=np.float64)
    open_px = close.copy()
    open_px[0] = close[0] - 0.2
    open_px[1:] = close[:-1]
    high = np.maximum(open_px, close) + 0.3
    low = np.minimum(open_px, close) - 0.3
    df = pd.DataFrame(
        {
            "Open": open_px,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(close.shape, 1000.0, dtype=np.float64),
        },
        index=pd.bdate_range("2024-01-01", periods=len(close)),
    )
    df.attrs["ticker"] = "2330"
    return df


def _optimizer_bundle_arrays_exact(left, right):
    if set(left) != set(right):
        return False
    for key in sorted(left):
        if not np.array_equal(
            np.asarray(left[key]),
            np.asarray(right[key]),
            equal_nan=True,
        ):
            return False
    return True


def _pit_stats_index_exact(left, right):
    if set(left) != set(right):
        return False
    for key in sorted(left):
        left_value = left[key]
        right_value = right[key]
        if isinstance(left_value, np.ndarray) or isinstance(right_value, np.ndarray):
            if not np.array_equal(
                np.asarray(left_value),
                np.asarray(right_value),
                equal_nan=True,
            ):
                return False
        elif left_value != right_value:
            return False
    return True


def _exact_scalar_equal(left, right):
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
        if np.isnan(left) and np.isnan(right):
            return True
    return bool(left == right)


def _portfolio_training_result_exact(left, right):
    if len(left) != len(right):
        return False
    return all(_exact_scalar_equal(left_value, right_value) for left_value, right_value in zip(left, right))


def _run_compiled_signal_equivalence_path(df, params, *, compiled_enabled):
    from .synthetic_portfolio_market import declare_synthetic_frame_market
    declare_synthetic_frame_market({"2330": df}, calendar=df.index)
    with (
        patch(
            "core.portfolio_fast_data.is_optimizer_compiled_signal_kernels_enabled",
            return_value=bool(compiled_enabled),
        ),
        patch(
            "core.portfolio_fast_data.is_optimizer_native_hotpath_kernels_enabled",
            return_value=False,
        ),
    ):
        dynamic_data, standalone_logs, pit_stats_index = prep_optimizer_stock_data_bundle(
            df,
            params,
            ticker="2330",
            include_trade_logs=True,
            include_pit_stats_index=True,
        )

    fast_data = merge_static_market_with_dynamic(pack_static_market_data(df), dynamic_data)
    profile_stats = {"_timing_enabled": False}
    portfolio_result = run_portfolio_timeline(
        all_dfs_fast={"2330": fast_data},
        all_standalone_logs={"2330": standalone_logs},
        sorted_dates=list(df.index),
        start_year=2024,
        params=params,
        max_positions=1,
        enable_rotation=False,
        benchmark_ticker="2330",
        benchmark_data=fast_data,
        is_training=True,
        profile_stats=profile_stats,
        verbose=False,
        pit_stats_index={"2330": pit_stats_index},
    )
    objective_score = calc_portfolio_score(
        portfolio_result[0],
        portfolio_result[1],
        portfolio_result[14],
        portfolio_result[13],
        annual_return_pct=portfolio_result[21],
        trade_win_rate_pct=portfolio_result[8],
        min_full_year_return_pct=profile_stats.get("min_full_year_return_pct"),
        min_month_return_pct=profile_stats.get("min_month_return_pct"),
        min_quarter_return_pct=profile_stats.get("min_quarter_return_pct"),
        total_r=profile_stats.get("portfolio_total_r"),
        median_r=profile_stats.get("portfolio_median_r"),
    )
    return {
        "dynamic_data": dynamic_data,
        "standalone_logs": standalone_logs,
        "pit_stats_index": pit_stats_index,
        "portfolio_result": portfolio_result,
        "profile_stats": profile_stats,
        "objective_score": objective_score,
    }


def _run_native_backtest_equivalence_path(df, params, *, native_enabled):
    with (
        patch.object(backtest_core_module, "_NATIVE_POSITION_SCAN_ENABLED", bool(native_enabled)),
        patch.object(backtest_core_module, "_NATIVE_REENTRY_SCAN_ENABLED", bool(native_enabled)),
        patch.object(price_utils_module, "_NATIVE_HOTPATH_ENABLED", bool(native_enabled)),
        patch.object(portfolio_fast_data_module, "is_optimizer_native_hotpath_kernels_enabled", return_value=bool(native_enabled)),
    ):
        dynamic_data, _logs, pit_stats_index = prep_optimizer_stock_data_bundle(
            df,
            params,
            ticker="2330",
            include_trade_logs=False,
            include_pit_stats_index=True,
        )
    return {
        "dynamic_data": dynamic_data,
        "pit_stats_index": pit_stats_index,
    }


def validate_signal_utils_unit_case(_base_params):
    case_id = "UNIT_SIGNAL_UTILS"
    results = []
    summary = {"ticker": case_id, "synthetic": True}

    df = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=7, freq="D"),
            "Open": [10.0, 10.4, 10.8, 11.2, 13.5, 14.0, 14.2],
            "High": [10.5, 11.0, 12.5, 13.8, 14.0, 14.2, 14.4],
            "Low": [9.8, 10.2, 10.6, 11.0, 13.3, 13.9, 14.0],
            "Close": [10.3, 10.7, 11.2, 12.0, 13.7, 14.1, 14.3],
            "Volume": [1000, 1000, 1000, 1000, 1000, 1000, 1000],
        }
    )
    params = V16StrategyParams(
        use_breakout_buy=True,
        high_len=3,
        use_breakout_ema_filter=False,
        use_bb=False,
        use_kc=False,
        use_vol=False,
        atr_len=3,
    )

    _, buy_disabled, _, _ = generate_signals(df, params)
    add_check(results, "unit_signal_utils", case_id, "return_filter_disabled_allows_breakout", True, bool(buy_disabled[5]))

    params.use_breakout_return_filter = True
    params.breakout_return_min = 0.03
    _, buy_rejected, _, _ = generate_signals(df, params)
    add_check(results, "unit_signal_utils", case_id, "return_filter_rejects_weak_breakout", False, bool(buy_rejected[5]))

    params.breakout_return_min = 0.025
    _, buy_allowed, _, _ = generate_signals(df, params)
    add_check(results, "unit_signal_utils", case_id, "return_filter_accepts_strong_enough_breakout", True, bool(buy_allowed[5]))

    equivalence_df = _build_compiled_signal_equivalence_df()
    equivalence_params = V16StrategyParams(
        use_breakout_buy=True,
        high_len=5,
        use_breakout_ema_filter=False,
        use_bb=False,
        use_vol=False,
        use_kc=False,
        atr_len=3,
        atr_times_trail=1.5,
        atr_buy_tol=0.2,
        tp_percent=0.03,
        min_history_trades=0,
        min_history_win_rate=0.0,
        min_history_ev=-99.0,
        initial_capital=2_000_000,
    )
    reference_path = _run_compiled_signal_equivalence_path(
        equivalence_df,
        equivalence_params,
        compiled_enabled=False,
    )
    compiled_path = _run_compiled_signal_equivalence_path(
        equivalence_df,
        equivalence_params,
        compiled_enabled=True,
    )
    compiled_dispatcher = signal_utils_module._NUMBA_SUPERTREND_LOOP
    compiled_signatures = list(getattr(compiled_dispatcher, "signatures", ()) or ())

    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_supertrend_native_signature_materialized",
        True,
        bool(compiled_dispatcher is not None and compiled_signatures),
    )
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_optimizer_signal_arrays_exact",
        True,
        _optimizer_bundle_arrays_exact(
            reference_path["dynamic_data"],
            compiled_path["dynamic_data"],
        ),
    )
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_optimizer_standalone_trade_logs_exact",
        reference_path["standalone_logs"],
        compiled_path["standalone_logs"],
    )
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_optimizer_pit_stats_index_exact",
        True,
        _pit_stats_index_exact(
            reference_path["pit_stats_index"],
            compiled_path["pit_stats_index"],
        ),
    )
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_optimizer_portfolio_result_exact",
        True,
        _portfolio_training_result_exact(
            reference_path["portfolio_result"],
            compiled_path["portfolio_result"],
        ),
    )
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "compiled_optimizer_objective_score_exact",
        reference_path["objective_score"],
        compiled_path["objective_score"],
        tol=0.0,
    )

    native_hotpath_available = is_native_optimizer_hotpath_available()
    if native_hotpath_available and rolling_max_shift1_into is not None:
        rolling_source = np.ascontiguousarray([10.0, 12.0, np.nan, 11.0, 15.0, 14.0, 16.0], dtype=np.float64)
        rolling_native = np.empty_like(rolling_source)
        rolling_max_shift1_into(rolling_source, rolling_native, 3)
        rolling_reference = pd.Series(rolling_source).shift(1).rolling(3, min_periods=3).max().to_numpy()
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_shifted_rolling_high_matches_pandas_exactly",
            True,
            bool(np.array_equal(rolling_reference, rolling_native, equal_nan=True)),
        )
    if native_hotpath_available and ewm_adjust_false_from_seed_into is not None:
        ewm_source = np.ascontiguousarray([10.0, 11.5, 9.25, 13.0, 12.75, 15.5], dtype=np.float64)
        ema_com = (5.0 - 1.0) / 2.0
        ema_alpha = 1.0 / (1.0 + ema_com)
        ema_native = np.empty_like(ewm_source)
        ewm_adjust_false_from_seed_into(ewm_source, ema_native, 0, float(ewm_source[0]), ema_alpha)
        ema_reference = pd.Series(ewm_source).ewm(span=5, adjust=False).mean().to_numpy(dtype=np.float64, copy=False)
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_ema_ewm_matches_pandas_exactly",
            True,
            bool(np.array_equal(ema_reference, ema_native, equal_nan=True)),
        )

        rma_length = 3
        rma_first = rma_length - 1
        rma_seed = float(np.mean(ewm_source[:rma_length]))
        rma_alpha_input = 1.0 / float(rma_length)
        rma_com = (1.0 - rma_alpha_input) / rma_alpha_input
        rma_alpha = 1.0 / (1.0 + rma_com)
        rma_native = np.full_like(ewm_source, np.nan)
        ewm_adjust_false_from_seed_into(
            ewm_source,
            rma_native,
            rma_first,
            rma_seed,
            rma_alpha,
        )
        rma_tail = np.empty(ewm_source.size - rma_first, dtype=np.float64)
        rma_tail[0] = rma_seed
        rma_tail[1:] = ewm_source[rma_first + 1:]
        rma_reference = np.full_like(ewm_source, np.nan)
        rma_reference[rma_first:] = pd.Series(rma_tail).ewm(
            alpha=1.0 / float(rma_length), adjust=False
        ).mean().to_numpy(dtype=np.float64, copy=False)
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_rma_ewm_matches_pandas_exactly",
            True,
            bool(np.array_equal(rma_reference, rma_native, equal_nan=True)),
        )
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_ema_wrapper_matches_canonical_exactly",
            True,
            bool(np.array_equal(
                signal_utils_module.tv_ema(ewm_source, 5, use_native_hotpath=False),
                signal_utils_module.tv_ema(ewm_source, 5, use_native_hotpath=True),
                equal_nan=True,
            )),
        )
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_rma_wrapper_matches_canonical_exactly",
            True,
            bool(np.array_equal(
                signal_utils_module.tv_rma(ewm_source, rma_length, use_native_hotpath=False),
                signal_utils_module.tv_rma(ewm_source, rma_length, use_native_hotpath=True),
                equal_nan=True,
            )),
        )
    if native_hotpath_available and scan_reentry_watch_span is not None:
        reentry_close = np.ascontiguousarray([10.0, 10.5, 11.0, 11.5, 12.0, 12.5], dtype=np.float64)
        reentry_atr = np.ascontiguousarray([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        reentry_buy = np.ascontiguousarray([False, False, False, False, False, False], dtype=np.bool_)
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_reentry_scan_stops_before_reclaim_trigger",
            (4, 3, 0),
            tuple(scan_reentry_watch_span(reentry_close, reentry_atr, reentry_buy, 1, len(reentry_close), 0, 5, 11.2)),
        )
        reentry_buy_with_setup = reentry_buy.copy()
        reentry_buy_with_setup[2] = True
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_reentry_scan_stops_before_normal_setup",
            (3, 2, 0),
            tuple(scan_reentry_watch_span(reentry_close, reentry_atr, reentry_buy_with_setup, 1, len(reentry_close), 0, 5, 99.0)),
        )
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_reentry_scan_expires_exact_window",
            (4, 3, 1),
            tuple(scan_reentry_watch_span(reentry_close, reentry_atr, reentry_buy, 1, len(reentry_close), 0, 3, 99.0)),
        )

    if native_hotpath_available:
        native_reference = _run_native_backtest_equivalence_path(
            equivalence_df,
            equivalence_params,
            native_enabled=False,
        )
        native_path = _run_native_backtest_equivalence_path(
            equivalence_df,
            equivalence_params,
            native_enabled=True,
        )
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_optimizer_dynamic_arrays_exact",
            True,
            _optimizer_bundle_arrays_exact(
                native_reference["dynamic_data"],
                native_path["dynamic_data"],
            ),
        )
        add_check(
            results,
            "unit_signal_utils",
            case_id,
            "native_optimizer_pit_stats_index_exact",
            True,
            _pit_stats_index_exact(
                native_reference["pit_stats_index"],
                native_path["pit_stats_index"],
            ),
        )

    # Runtime acceleration caches must never be persisted in DataFrame.attrs.
    # Formal shared-prep cache pickles these frames, and pandas propagates attrs
    # through normal operations; large Timestamp/ndarray caches there can turn a
    # small reduced chain check into a platform-specific performance regression.
    transient_attr_keys = {
        "_optimizer_backtest_dates",
        "_optimizer_backtest_month_end_exclusive",
    }
    add_check(
        results,
        "unit_signal_utils",
        case_id,
        "optimizer_runtime_index_cache_not_persisted_in_dataframe_attrs",
        True,
        not bool(transient_attr_keys.intersection(equivalence_df.attrs)),
    )

    summary["breakout_return_pct"] = round((14.1 / 13.7 - 1.0) * 100.0, 4)
    summary["compiled_equivalence"] = {
        "native_signature_count": len(compiled_signatures),
        "setup_count": int(np.count_nonzero(compiled_path["dynamic_data"]["is_setup"])),
        "sell_signal_count": int(np.count_nonzero(compiled_path["dynamic_data"]["ind_sell_signal"])),
        "standalone_trade_count": len(compiled_path["standalone_logs"]),
        "portfolio_trade_count": int(compiled_path["portfolio_result"][2]),
        "objective_score": float(compiled_path["objective_score"]),
        "native_hotpath_available": bool(native_hotpath_available),
    }
    return results, summary


def validate_portfolio_stats_unit_case(_base_params):
    case_id = "UNIT_PORTFOLIO_STATS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_portfolio_stats')

    empty_r_sq, empty_monthly_win = calc_curve_stats([])
    growth_r_sq, growth_monthly_win = calc_curve_stats([100.0, 110.0, 121.0, 133.1])

    sorted_dates = list(pd.to_datetime([
        "2024-01-02",
        "2024-12-31",
        "2025-01-02",
        "2025-12-31",
    ]))
    full_year_stats = build_full_year_return_stats(
        sorted_dates,
        year_start_equity={2024: 100.0, 2025: 120.0},
        year_end_equity={2024: 110.0, 2025: 90.0},
        year_first_sim_date={2024: sorted_dates[1], 2025: sorted_dates[2]},
        year_last_sim_date={2024: sorted_dates[1], 2025: sorted_dates[3]},
    )
    clipped_year_dates = list(pd.to_datetime([
        "2025-01-02",
        "2025-12-31",
        "2026-01-02",
        "2026-03-02",
    ]))
    clipped_year_stats = build_full_year_return_stats(
        clipped_year_dates,
        year_start_equity={2025: 100.0, 2026: 120.0},
        year_end_equity={2025: 110.0, 2026: 126.0},
        year_first_sim_date={2025: clipped_year_dates[0], 2026: clipped_year_dates[2]},
        year_last_sim_date={2025: clipped_year_dates[1], 2026: clipped_year_dates[3]},
    )
    truncated_december = list(pd.to_datetime(["2025-01-02", "2025-12-22"]))
    truncated_result = build_full_year_return_stats(
        truncated_december, {2025: 100.0}, {2025: 110.0},
        {2025: truncated_december[0]}, {2025: truncated_december[-1]},
        reference_sessions=pd.to_datetime(["2025-01-02", "2025-12-22", "2025-12-31", "2026-01-02"]),
    )
    check("december_22_is_not_full_year", False,
          truncated_result["yearly_return_rows"][0]["is_full_year"])
    complete_december = list(pd.to_datetime(["2025-01-02", "2025-12-31"]))
    complete_result = build_full_year_return_stats(
        complete_december, {2025: 100.0}, {2025: 110.0},
        {2025: complete_december[0]}, {2025: complete_december[-1]},
        reference_sessions=pd.to_datetime(["2025-01-02", "2025-12-31", "2026-01-02"]),
    )
    check("complete_exchange_year_retained", True,
          complete_result["yearly_return_rows"][0]["is_full_year"])
    month_sorted_dates = list(pd.to_datetime([
        "2024-01-02",
        "2024-01-31",
        "2024-02-01",
        "2024-02-29",
    ]))
    full_month_stats = build_full_month_return_stats(
        month_sorted_dates,
        month_start_equity={(2024, 1): 100.0, (2024, 2): 120.0},
        month_end_equity={(2024, 1): 110.0, (2024, 2): 90.0},
        month_first_sim_date={(2024, 1): month_sorted_dates[1], (2024, 2): month_sorted_dates[2]},
        month_last_sim_date={(2024, 1): month_sorted_dates[1], (2024, 2): month_sorted_dates[3]},
    )
    quarter_sorted_dates = list(pd.to_datetime([
        "2024-01-02",
        "2024-03-29",
        "2024-04-01",
        "2024-06-28",
    ]))
    full_quarter_stats = build_full_quarter_return_stats(
        quarter_sorted_dates,
        quarter_start_equity={(2024, 1): 100.0, (2024, 2): 120.0},
        quarter_end_equity={(2024, 1): 110.0, (2024, 2): 90.0},
        quarter_first_sim_date={(2024, 1): quarter_sorted_dates[1], (2024, 2): quarter_sorted_dates[2]},
        quarter_last_sim_date={(2024, 1): quarter_sorted_dates[1], (2024, 2): quarter_sorted_dates[3]},
    )
    sim_years = calc_sim_years(sorted_dates, start_idx=1)

    check("empty_curve_r_squared", 0.0, empty_r_sq, tol=1e-12)
    check("empty_curve_monthly_win_rate", 0.0, empty_monthly_win, tol=1e-12)
    check("growth_curve_r_squared_near_one", True, growth_r_sq > 0.9999)
    check("growth_curve_monthly_win_rate", 100.0, growth_monthly_win, tol=1e-9)
    check("partial_year_excluded_from_full_year_count", 1, full_year_stats["full_year_count"])
    check("partial_year_still_kept_in_rows", 2, len(full_year_stats["yearly_return_rows"]))
    check("clipped_final_year_does_not_become_full_year",
        [True, False],
        [row["is_full_year"] for row in clipped_year_stats["yearly_return_rows"]],
    )
    check("full_year_min_return_uses_only_complete_years", -25.0, full_year_stats["min_full_year_return_pct"], tol=1e-9)
    check("partial_month_excluded_from_full_month_count", 1, full_month_stats["full_month_count"])
    check("partial_month_still_kept_in_rows", 2, len(full_month_stats["monthly_return_rows"]))
    check("full_month_min_return_uses_only_complete_months", -25.0, full_month_stats["min_month_return_pct"], tol=1e-9)
    check("partial_quarter_excluded_from_full_quarter_count", 1, full_quarter_stats["full_quarter_count"])
    check("partial_quarter_still_kept_in_rows", 2, len(full_quarter_stats["quarterly_return_rows"]))
    check("full_quarter_min_return_uses_only_complete_quarters", -25.0, full_quarter_stats["min_quarter_return_pct"], tol=1e-9)
    check("find_sim_start_idx_hits_first_date_ge_start_year", 2, find_sim_start_idx(sorted_dates, 2025))
    check("calc_sim_years_shared_period_basis", 366.0 / 365.25, sim_years, tol=1e-9)
    check("calc_annual_return_pct_cagr", 10.0, calc_annual_return_pct(100.0, 121.0, 2.0), tol=1e-9)
    check("calc_annual_return_pct_end_value_non_positive", -100.0, calc_annual_return_pct(100.0, 0.0, 2.0), tol=1e-9)

    # AI註: 具名轉換只命名原 Portfolio tuple 的欄位，不得重排數值或改變公開回傳形狀。
    train_legacy = tuple(range(23))
    report_legacy = tuple(range(25))
    train_named = as_portfolio_training_result(train_legacy)
    report_named = as_portfolio_reporting_result(report_legacy)
    check("training_result_preserves_legacy_tuple", train_legacy, tuple(train_named))
    check(
        "training_result_named_field_order",
        (0, 1, 3, 6, 11, 13, 20, 21, 22),
        (
            train_named.total_return_pct, train_named.max_drawdown_pct,
            train_named.final_equity, train_named.benchmark_return_pct,
            train_named.missed_buy_count, train_named.log_r_squared,
            train_named.reserved_buy_fill_rate, train_named.annual_return_pct,
            train_named.benchmark_annual_return_pct,
        ),
    )
    check("reporting_result_preserves_legacy_tuple", report_legacy, tuple(report_named))
    check(
        "reporting_result_named_field_order",
        (0, 1, 2, 4, 8, 11, 23, 24),
        (
            report_named.equity_curve, report_named.trade_history,
            report_named.total_return_pct, report_named.trade_count,
            report_named.final_equity, report_named.benchmark_return_pct,
            report_named.annual_return_pct, report_named.benchmark_annual_return_pct,
        ),
    )
    check(
        "portfolio_result_wrong_shape_fails_fast",
        True,
        raises_expected(TypeError, lambda: as_portfolio_training_result((0,))),
    )

    # AI註: 26-field replay contract extends the canonical 25-field reporting
    # result by exactly one profile; public tuple and report names stay frozen.
    from core.portfolio_run_result import (
        PortfolioReplayResult,
        append_portfolio_replay_profile,
        as_portfolio_replay_result,
    )
    from services.research.strategy_compare_replay import _unpack_result
    from services.optimizer.outer_rolling_active_replay import _extract_active_replay_metrics
    from services.optimizer.callbacks import _portfolio_replay_metrics_from_result

    replay_profile = {"score_total_r": 1.25, "min_full_year_return_pct": -5.0}
    replay_legacy = append_portfolio_replay_profile(report_legacy, replay_profile)
    replay_named = as_portfolio_replay_result(replay_legacy)
    check("replay_field_schema_extends_reporting", (*report_named._fields, "profile"), PortfolioReplayResult._fields)
    check("replay_legacy_return_is_plain_tuple", tuple, type(replay_legacy))
    check("replay_named_preserves_original_tuple", replay_legacy, tuple(replay_named))
    check("replay_named_profile_identity", True, replay_named.profile is replay_profile)
    check("replay_named_pass_through_identity", True, as_portfolio_replay_result(replay_named) is replay_named)
    check("replay_append_wrong_reporting_shape_rejected", True, raises_expected(TypeError, lambda: append_portfolio_replay_profile((0,), {})))
    check("replay_missing_profile_rejected", True, raises_expected(TypeError, lambda: as_portfolio_replay_result(report_legacy)))
    check("replay_extra_field_rejected", True, raises_expected(TypeError, lambda: as_portfolio_replay_result((*replay_legacy, None))))
    check("replay_named_field_order", (2, 5, 6, 7, 9, 10, 22, 23, 24), (
        replay_named.total_return_pct, replay_named.win_rate_pct,
        replay_named.portfolio_ev, replay_named.portfolio_payoff,
        replay_named.average_exposure, replay_named.maximum_exposure,
        replay_named.reserved_buy_fill_rate, replay_named.annual_return_pct,
        replay_named.benchmark_annual_return_pct,
    ))

    # Independent replay consumers must preserve their published metrics and
    # historical report labels; this is not a new metric or report schema.
    replay_fixture = (
        None, None, 141.48, -17.56, 10, 40.0, 0.4, 2.0, 2414813.0,
        79.32, 88.0, 203.67, -33.96, 0, 0, 0.7, 58.73, 0.6, 61.90,
        10, 0, 10.0, 95.0, 18.64, 24.03,
        {"score_total_r": 728.1, "score_median_r": -0.117,
         "min_full_year_return_pct": -5.89, "bm_min_full_year_return_pct": -21.84},
    )
    compare_payload = _unpack_result(replay_fixture)
    dashboard_metrics, benchmark_metrics, _ = _portfolio_replay_metrics_from_result(
        replay_fixture, initial_capital=1_000_000.0,
    )
    active_metrics = _extract_active_replay_metrics(replay_fixture)
    check("strategy_compare_legacy_ev_report_name", 0.4, compare_payload["expected_value_r"])
    check("strategy_compare_legacy_payoff_report_name", 2.0, compare_payload["payoff_ratio"])
    check("strategy_compare_legacy_exposure_report_name", 79.32, compare_payload["avg_exposure_pct"])
    check("strategy_compare_legacy_annual_trade_report_name", 10.0, compare_payload["annual_trade_count"])
    check("strategy_compare_legacy_fill_rate_report_name", 95.0, compare_payload["reserved_buy_fill_rate_pct"])
    check("strategy_compare_no_internal_alias_leak", False, "portfolio_ev" in compare_payload or "annual_trades" in compare_payload)
    check("dashboard_replay_return_matches_legacy", 141.48, dashboard_metrics["pf_return"])
    check("dashboard_replay_benchmark_matches_legacy", 203.67, benchmark_metrics["pf_return"])
    check("active_replay_return_matches_legacy", 141.48, active_metrics["return_pct"])
    check("active_replay_without_optional_profile_supported", 141.48, _extract_active_replay_metrics(replay_fixture[:25])["return_pct"])
    check("strategy_compare_rejects_missing_profile", True, raises_expected(ValueError, lambda: _unpack_result(replay_fixture[:25])))
    check("dashboard_replay_rejects_missing_profile", True, raises_expected(ValueError, lambda: _portfolio_replay_metrics_from_result(replay_fixture[:25], initial_capital=1_000_000.0)))
    check("active_replay_rejects_short_result", True, raises_expected(RuntimeError, lambda: _extract_active_replay_metrics(replay_fixture[:24])))

    summary["full_year_count"] = full_year_stats["full_year_count"]
    summary["full_month_count"] = full_month_stats["full_month_count"]
    summary["full_quarter_count"] = full_quarter_stats["full_quarter_count"]
    return results, summary



def validate_exact_accounting_ledger_conservation_case(_base_params):
    params = V16StrategyParams()
    case_id = "UNIT_EXACT_LEDGER"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    buy_ledger = build_buy_ledger_from_price(10.05, 3000, params)
    sell_ledger = build_sell_ledger_from_price(10.95, 3000, params)

    check("buy_ledger_gross_plus_fee_equals_net", buy_ledger["gross_buy_milli"] + buy_ledger["buy_fee_milli"], buy_ledger["net_buy_total_milli"])
    check("sell_ledger_gross_minus_fee_minus_tax_equals_net", sell_ledger["gross_sell_milli"] - sell_ledger["sell_fee_milli"] - sell_ledger["tax_milli"], sell_ledger["net_sell_total_milli"])
    check("entry_total_helper_matches_buy_ledger", milli_to_money(buy_ledger["net_buy_total_milli"]), calc_entry_total_cost(10.05, 3000, params), tol=1e-12)
    check("exit_total_helper_matches_sell_ledger", milli_to_money(sell_ledger["net_sell_total_milli"]), calc_exit_net_total(10.95, 3000, params), tol=1e-12)
    check("buy_broker_cash_minus_rebate_equals_economic_cost", buy_ledger["net_buy_total_milli"], buy_ledger["cash_buy_total_milli"] - buy_ledger["buy_fee_rebate_receivable_milli"])
    check("sell_broker_cash_plus_rebate_equals_economic_proceeds", sell_ledger["net_sell_total_milli"], sell_ledger["cash_sell_total_milli"] + sell_ledger["sell_fee_rebate_receivable_milli"])
    check(
        "direct_buy_net_total_matches_full_ledger",
        buy_ledger["net_buy_total_milli"],
        calc_buy_net_total_milli_from_milli(price_to_milli(10.05), 3000, params),
    )
    check(
        "direct_sell_net_total_matches_full_ledger",
        sell_ledger["net_sell_total_milli"],
        calc_sell_net_total_milli_from_milli(price_to_milli(10.95), 3000, params),
    )

    summary["buy_net_total_milli"] = buy_ledger["net_buy_total_milli"]
    return results, summary


def validate_exact_accounting_cost_basis_allocation_case(_base_params):
    params = V16StrategyParams()
    params.tp_percent = 0.5
    case_id = "UNIT_EXACT_COST_BASIS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    position = build_position_from_entry_fill(100.0, 3, init_sl=95.0, init_trail=95.0, params=params, target_price=110.0)
    original_cost_basis_milli = position["remaining_cost_basis_milli"]

    position, _tp_freed_cash, _tp_pnl_realized, tp_events = execute_bar_step(
        position,
        y_atr=1.0,
        y_ind_sell=False,
        y_close=100.0,
        t_open=100.0,
        t_high=110.0,
        t_low=99.0,
        t_close=109.0,
        t_volume=1000.0,
        params=params,
        settlement_basis=SETTLEMENT_BASIS_LEDGER_NET,
    )
    tp_context = position.get("_last_exec_contexts", [])[0]

    position, _stop_freed_cash, _stop_pnl_realized, stop_events = execute_bar_step(
        position,
        y_atr=1.0,
        y_ind_sell=False,
        y_close=109.0,
        t_open=94.0,
        t_high=96.0,
        t_low=90.0,
        t_close=92.0,
        t_volume=1000.0,
        params=params,
        settlement_basis=SETTLEMENT_BASIS_LEDGER_NET,
    )
    stop_context = position.get("_last_exec_contexts", [])[0]

    check("tp_half_event_fired", True, "TP_HALF" in tp_events)
    check("stop_event_fired", True, "STOP" in stop_events)
    check("allocated_cost_basis_sums_back_to_original", original_cost_basis_milli, int(tp_context["allocated_cost_milli"]) + int(stop_context["allocated_cost_milli"]))
    check("remaining_cost_basis_zero_after_tail_exit", 0, position["remaining_cost_basis_milli"])
    check("realized_pnl_tracks_sum_of_legs", int(tp_context["pnl_milli"]) + int(stop_context["pnl_milli"]), position["realized_pnl_milli"])

    summary["original_cost_basis_milli"] = original_cost_basis_milli
    return results, summary


def validate_exact_accounting_tick_limit_integer_case(_base_params):
    case_id = "UNIT_EXACT_TICK_LIMIT"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    up_limit = calc_limit_up_price(95.1)
    down_limit = calc_limit_down_price(95.1)
    near_up = np.nextafter(up_limit, 0.0)
    near_down = np.nextafter(down_limit, np.inf)
    raw_stop = 34.35033333333333
    raw_tick_boundary = 9.9996
    raw_limit_cross_up_ref = 9.22
    raw_limit_cross_down_ref = 10.01

    check("limit_up_price_rounds_to_expected_tick", 104.5, up_limit, tol=1e-12)
    check("limit_down_price_rounds_to_expected_tick", 85.6, down_limit, tol=1e-12)
    check("limit_up_price_uses_raw_limit_price_tick_band_when_crossing_band", 10.1, calc_limit_up_price(raw_limit_cross_up_ref), tol=1e-12)
    check("limit_down_price_uses_raw_limit_price_tick_band_when_crossing_band", 9.01, calc_limit_down_price(raw_limit_cross_down_ref), tol=1e-12)
    check("nearby_float_normalizes_to_same_limit_up_milli", price_to_milli(up_limit), price_to_milli(near_up))
    check("nearby_float_normalizes_to_same_limit_down_milli", price_to_milli(down_limit), price_to_milli(near_down))
    check("limit_up_bar_uses_integer_price_comparison", True, is_limit_up_bar(near_up, near_up, near_up, near_up, 95.1))
    check("limit_down_bar_uses_integer_price_comparison", True, is_limit_down_bar(near_down, near_down, near_down, near_down, 95.1))
    check("directional_up_rounding_preserves_raw_price_ceiling", 34.4, milli_to_money(round_price_to_tick_milli(raw_stop, direction="up")), tol=1e-12)
    check("directional_up_rounding_result_not_below_raw_price", True, milli_to_money(round_price_to_tick_milli(raw_stop, direction="up")) >= raw_stop)
    check("directional_down_rounding_preserves_raw_price_floor", 34.35, milli_to_money(round_price_to_tick_milli(raw_stop, direction="down")), tol=1e-12)
    check("directional_down_rounding_result_not_above_raw_price", True, milli_to_money(round_price_to_tick_milli(raw_stop, direction="down")) <= raw_stop)
    check("tick_band_lookup_uses_raw_price_before_milli_quantization", 0.01, get_tick_size(raw_tick_boundary), tol=1e-12)
    check("tick_band_lookup_array_uses_raw_price_before_milli_quantization", 0.01, get_tick_size_array(np.array([raw_tick_boundary], dtype=np.float64))[0], tol=1e-12)

    profile_stock = infer_security_profile("2330")
    profile_etf = infer_security_profile("0050")
    profile_leveraged = infer_security_profile("00631L")
    profile_bond = infer_security_profile("00679B")
    profile_etn = infer_security_profile("020032")
    profile_reit = infer_security_profile("01001T")

    check("security_profile_stock_detects_stock_family", ("stock", "stock"), (profile_stock["family"], profile_stock["broad_type"]))
    check("security_profile_etf_detects_etf_family", ("etf", "etf"), (profile_etf["family"], profile_etf["broad_type"]))
    check("security_profile_leveraged_detects_broad_type", "leveraged_inverse", profile_leveraged["broad_type"])
    check("security_profile_bond_detects_broad_type", "bond", profile_bond["broad_type"])
    check("security_profile_etn_detects_two_tier_family", ("etn", "fund_two_tier"), (profile_etn["family"], profile_etn["tick_profile"]))
    check("security_profile_reit_detects_two_tier_family", ("reit", "fund_two_tier"), (profile_reit["family"], profile_reit["tick_profile"]))

    check("etf_tick_size_uses_two_tier_profile", 0.01, get_tick_size(10.17, ticker="0050"), tol=1e-12)
    check("stock_tick_size_keeps_stock_ladder", 0.05, get_tick_size(10.17, ticker="1101"), tol=1e-12)
    check("etf_round_to_tick_preserves_legal_price", 10.17, round_money_for_display(milli_to_money(round_price_to_tick_milli(10.17, direction="nearest", ticker="0050"))), tol=1e-12)
    check("stock_round_to_tick_uses_stock_ladder", 10.15, round_money_for_display(milli_to_money(round_price_to_tick_milli(10.17, direction="nearest", ticker="1101"))), tol=1e-12)
    check("etf_limit_up_uses_two_tier_tick_profile", 11.18, calc_limit_up_price(10.17, ticker="0050"), tol=1e-12)
    check("etf_limit_down_uses_two_tier_tick_profile", 9.16, calc_limit_down_price(10.17, ticker="0050"), tol=1e-12)
    check("stock_limit_up_keeps_stock_tick_profile", 11.15, calc_limit_up_price(10.17, ticker="1101"), tol=1e-12)
    check("etf_limit_up_bar_uses_etf_tick_profile", True, is_limit_up_bar(11.18, 11.18, 11.18, 11.18, 10.17, ticker="0050"))
    check("stock_limit_up_bar_uses_stock_tick_profile", True, is_limit_up_bar(11.15, 11.15, 11.15, 11.15, 10.17, ticker="1101"))

    check("stock_sell_tax_ppm_uses_stock_policy_rate", 3000, resolve_sell_tax_ppm(V16StrategyParams(), ticker="1101", trade_date="2026-03-02"))
    check("etf_sell_tax_ppm_uses_fund_rate", 1000, resolve_sell_tax_ppm(V16StrategyParams(), ticker="0050", trade_date="2026-03-02"))
    check("leveraged_etf_sell_tax_ppm_uses_fund_rate", 1000, resolve_sell_tax_ppm(V16StrategyParams(), ticker="00631L", trade_date="2026-03-02"))
    check("etn_sell_tax_ppm_uses_fund_rate", 1000, resolve_sell_tax_ppm(V16StrategyParams(), ticker="020032", trade_date="2026-03-02"))
    check("reit_sell_tax_ppm_is_exempt", 0, resolve_sell_tax_ppm(V16StrategyParams(), ticker="01001T", trade_date="2026-03-02"))
    check("bond_etf_sell_tax_ppm_is_exempt_before_deadline", 0, resolve_sell_tax_ppm(V16StrategyParams(), ticker="00679B", trade_date="2026-03-02"))
    check("bond_etf_sell_tax_ppm_reverts_after_deadline", 1000, resolve_sell_tax_ppm(V16StrategyParams(), ticker="00679B", trade_date="2027-01-02"))
    check("etf_sell_ledger_uses_fund_tax_rate", 80000, build_sell_ledger_from_price(80.35, 1000, V16StrategyParams(), ticker="0050", trade_date="2026-03-02")["tax_milli"])
    check("bond_etf_sell_ledger_zero_tax_before_deadline", 0, build_sell_ledger_from_price(28.0, 1000, V16StrategyParams(), ticker="00679B", trade_date="2026-03-02")["tax_milli"])
    check("bond_etf_sell_ledger_tax_after_deadline_uses_fund_rate", 28000, build_sell_ledger_from_price(28.0, 1000, V16StrategyParams(), ticker="00679B", trade_date="2027-01-02")["tax_milli"])
    check("reit_sell_ledger_tax_is_exempt", 0, build_sell_ledger_from_price(10.0, 1000, V16StrategyParams(), ticker="01001T", trade_date="2026-03-02")["tax_milli"])

    # AI註: mark-to-market now consumes the direct exact-accounting sell-total
    # primitive. Keep it locked to the full ledger across security/date tax rules.
    direct_sell_cases = [
        ("stock", 100.0, 1000, "1101", "2026-03-02"),
        ("etf", 80.35, 1000, "0050", "2026-03-02"),
        ("bond_before_deadline", 28.0, 1000, "00679B", "2026-03-02"),
        ("bond_after_deadline", 28.0, 1000, "00679B", "2027-01-02"),
        ("reit", 10.0, 1000, "01001T", "2026-03-02"),
    ]
    for direct_case, direct_price, direct_qty, direct_ticker, direct_date in direct_sell_cases:
        direct_params = V16StrategyParams()
        direct_ledger = build_sell_ledger_from_price(
            direct_price, direct_qty, direct_params, ticker=direct_ticker, trade_date=direct_date
        )
        check(
            f"direct_sell_total_matches_full_ledger_{direct_case}",
            direct_ledger["net_sell_total_milli"],
            calc_sell_net_total_milli_from_milli(
                price_to_milli(direct_price),
                direct_qty,
                direct_params,
                ticker=direct_ticker,
                trade_date=direct_date,
            ),
        )

    liquidation_cases = [
        ("stock_raw", 34.35033333333333, 777, "1101", "2026-03-02"),
        ("etf_raw", 80.3577, 1000, "0050", "2026-03-02"),
        ("bond_before_deadline_raw", 28.0177, 1000, "00679B", "2026-03-02"),
        ("bond_after_deadline_raw", 28.0177, 1000, "00679B", "2027-01-02"),
        ("reit_raw", 10.0177, 1000, "01001T", "2026-03-02"),
    ]
    for liquidation_case, mark_price, qty, ticker, trade_date in liquidation_cases:
        liquidation_params = V16StrategyParams()
        expected_exec_milli = round_price_to_tick_milli(
            mark_price,
            direction="down",
            ticker=ticker,
        )
        expected_total_milli = calc_sell_net_total_milli_from_milli(
            expected_exec_milli,
            qty,
            liquidation_params,
            ticker=ticker,
            trade_date=trade_date,
        )
        check(
            f"liquidation_fused_path_matches_composed_exact_path_{liquidation_case}",
            expected_total_milli,
            calc_liquidation_net_total_milli_from_price(
                mark_price,
                qty,
                liquidation_params,
                ticker=ticker,
                trade_date=trade_date,
            ),
        )

    summary["limit_up"] = up_limit
    summary["etf_tick_size"] = get_tick_size(10.17, ticker="0050")
    return results, summary


def validate_exact_accounting_cash_risk_boundary_case(_base_params):
    params = V16StrategyParams()
    params.min_entry_notional = 0.0
    case_id = "UNIT_EXACT_CASH_RISK"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    candidate_plan = {
        "limit_price": 5.0,
        "init_sl": 4.999,
        "init_trail": 4.999,
        "target_price": 5.01,
        "entry_atr": 0.001,
        "sizing_capital": 10_000.0,
    }
    resized = build_cash_capped_entry_plan(candidate_plan, 10_000.0, params)
    exact_cash = milli_to_money(resized["reserved_cost_milli"])
    below_cash = milli_to_money(resized["reserved_cost_milli"] - 1)

    accepted = build_cash_capped_entry_plan(candidate_plan, exact_cash, params)
    resized_down = build_cash_capped_entry_plan(candidate_plan, below_cash, params)

    check("cash_cap_accepts_exact_reserved_total", True, accepted is not None)
    check("one_milli_shortfall_triggers_qty_resize", True, resized_down is not None and resized_down["qty"] < resized["qty"])
    check("resized_plan_stays_within_one_milli_shortfall_cash_cap", True, resized_down is not None and resized_down["reserved_cost_milli"] <= money_to_milli(below_cash))
    check("reserved_cost_stored_as_integer_total", resized["reserved_cost_milli"], money_to_milli(resized["reserved_cost"]))

    summary["reserved_cost_milli"] = resized["reserved_cost_milli"]
    summary["resized_down_qty"] = None if resized_down is None else resized_down["qty"]
    return results, summary


def validate_research_fee_rebate_cash_timing_case(_base_params):
    # This part validates historical frozen Research rebate evidence, not
    # the current broker-cash policy (which has no automatic receivable).
    from config.execution_policy import HISTORICAL_RESEARCH_FEE_RATE
    params = V16StrategyParams(
        buy_fee=HISTORICAL_RESEARCH_FEE_RATE,
        sell_fee=HISTORICAL_RESEARCH_FEE_RATE,
    )
    params.min_entry_notional = 0.0
    params.fixed_risk = 1.0
    params.max_position_cap_pct = 1.0
    case_id = "UNIT_RESEARCH_FEE_REBATE_CASH_TIMING"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    initial_cash_milli = money_to_milli(200_000.0)
    position = build_position_from_entry_fill(
        100.0, 1000, init_sl=90.0, init_trail=90.0, params=params, target_price=130.0, ticker="2330", trade_date="2026-01-30"
    )
    rebate_state = create_fee_rebate_state()
    accrue_fee_rebate(rebate_state, position["buy_fee_rebate_receivable_milli"])
    cash_after_buy = initial_cash_milli - position["cash_buy_total_milli"]
    economic_equity_after_buy = cash_after_buy + get_fee_rebate_receivable_milli(rebate_state) + position["net_buy_total_milli"]

    check("research_buy_cash_uses_raw_broker_fee", initial_cash_milli - position["cash_buy_total_milli"], cash_after_buy)
    check("research_buy_rebate_is_receivable_not_cash", position["buy_fee_rebate_receivable_milli"], get_fee_rebate_receivable_milli(rebate_state))
    check("research_buy_economic_equity_conserves_rebate", initial_cash_milli, economic_equity_after_buy)

    missing_basis_rejected = False
    try:
        execute_bar_step(
            copy.deepcopy(position), y_atr=1.0, y_ind_sell=True, y_close=110.0, t_open=110.0,
            t_high=111.0, t_low=109.0, t_close=110.0, t_volume=1000.0, params=params,
            current_date="2026-01-30", return_milli=True, fee_rebate_state=create_fee_rebate_state(),
        )
    except ValueError:
        missing_basis_rejected = True
    check("research_sell_requires_explicit_settlement_basis", True, missing_basis_rejected)

    missing_rebate_state_rejected = False
    try:
        execute_bar_step(
            copy.deepcopy(position), y_atr=1.0, y_ind_sell=True, y_close=110.0, t_open=110.0,
            t_high=111.0, t_low=109.0, t_close=110.0, t_volume=1000.0, params=params,
            current_date="2026-01-30", return_milli=True,
            settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
        )
    except ValueError:
        missing_rebate_state_rejected = True
    check("research_broker_cash_sell_rejects_missing_rebate_state", True, missing_rebate_state_rejected)

    position, freed_cash_milli, _pnl_milli, events = execute_bar_step(
        position, y_atr=1.0, y_ind_sell=True, y_close=110.0, t_open=110.0, t_high=111.0, t_low=109.0, t_close=110.0, t_volume=1000.0,
        params=params, current_date="2026-01-30", return_milli=True, fee_rebate_state=rebate_state,
        settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
    )
    check("research_sell_executes", True, "IND_SELL" in events)
    sell_context = position.get("_last_exec_contexts", [])[0]
    check("research_sell_returns_broker_cash_not_economic_proceeds", int(sell_context["cash_total_milli"]), int(freed_cash_milli))
    pre_settlement_cash = cash_after_buy + freed_cash_milli
    pre_settlement_receivable = get_fee_rebate_receivable_milli(rebate_state)
    economic_equity_before_settlement = pre_settlement_cash + pre_settlement_receivable
    settled = settle_fee_rebate(rebate_state)
    post_settlement_cash = pre_settlement_cash + settled
    check("month_end_settlement_moves_full_receivable_to_cash", pre_settlement_receivable, settled)
    check("month_end_settlement_clears_receivable", 0, get_fee_rebate_receivable_milli(rebate_state))
    check("month_end_settlement_preserves_economic_equity", economic_equity_before_settlement, post_settlement_cash)

    # Current Research must match live Trading *before* discretionary refunds.
    # The original 72%-rebate policy is tested above only as frozen evidence.
    from config.execution_policy import DEFAULT_FEE_RATE
    from core.execution_policy import build_yuanta_research_execution_overrides
    from config.broker_accounting import (
        BROKER_FEE_RATE,
        BROKER_MIN_FEE_TWD,
        BROKER_ODD_LOT_MIN_FEE_TWD,
    )
    from services.trading.accounting_policy import overlay_trading_accounting_params
    from core.exact_accounting import calc_cash_buy_total_milli_from_milli, resolve_charge_rounding_mode

    check("current_research_default_equals_broker_fee", float(BROKER_FEE_RATE), DEFAULT_FEE_RATE)
    current_params = V16StrategyParams()
    check("current_research_buy_fee_equals_trading", float(BROKER_FEE_RATE), current_params.buy_fee)
    check("current_research_sell_fee_equals_trading", float(BROKER_FEE_RATE), current_params.sell_fee)
    yuanta_overrides = build_yuanta_research_execution_overrides()
    yuanta_params = V16StrategyParams(**yuanta_overrides)
    for attr in ("buy_fee", "sell_fee", "tax_rate", "min_fee"):
        check(f"current_research_trading_policy_{attr}", getattr(overlay_trading_accounting_params(current_params), attr), getattr(yuanta_params, attr))
    check("current_research_uses_broker_integer_TWD_rounding", "floor_twd", resolve_charge_rounding_mode(yuanta_params))
    _frozen_legacy = V16StrategyParams(buy_fee=HISTORICAL_RESEARCH_FEE_RATE, sell_fee=HISTORICAL_RESEARCH_FEE_RATE)
    check("historical_research_fee_rounding_policy_not_overwritten", "nearest_milli", resolve_charge_rounding_mode(_frozen_legacy))

    regular_buy = build_buy_ledger_from_price(100, 1000, yuanta_params)
    check("research_stock_board_lot_broker_fee", money_to_milli(142), regular_buy["broker_buy_fee_milli"])
    check("research_stock_board_lot_actual_fee", money_to_milli(142), regular_buy["buy_fee_milli"])
    check("research_no_automatic_fee_rebate_receivable", 0, regular_buy["buy_fee_rebate_receivable_milli"])
    check("research_board_lot_cash_buy_matches_direct_helper", regular_buy["net_buy_total_milli"], calc_cash_buy_total_milli_from_milli(price_to_milli(100), 1000))

    small_board_buy = build_buy_ledger_from_price(10, 1000, yuanta_params)
    check("research_small_board_lot_cash_minimum", money_to_milli(20), small_board_buy["broker_buy_fee_milli"])
    check("research_small_board_lot_net_minimum", money_to_milli(20), small_board_buy["buy_fee_milli"])
    check("research_small_board_lot_zero_rebate", 0, small_board_buy["buy_fee_rebate_receivable_milli"])

    odd_buy = build_buy_ledger_from_price(10, 100, yuanta_params)
    odd_sell = build_sell_ledger_from_price(10, 100, yuanta_params, ticker="2330")
    check("research_odd_lot_broker_minimum", money_to_milli(BROKER_ODD_LOT_MIN_FEE_TWD), odd_buy["broker_buy_fee_milli"])
    check("research_odd_lot_economic_minimum", money_to_milli(BROKER_ODD_LOT_MIN_FEE_TWD), odd_buy["buy_fee_milli"])
    check("research_odd_lot_sell_minimum", money_to_milli(1), odd_sell["sell_fee_milli"])
    check("research_stock_sell_tax", money_to_milli(300), build_sell_ledger_from_price(100, 1000, yuanta_params, ticker="2330")["tax_milli"])
    check("research_etf_sell_tax", money_to_milli(100), build_sell_ledger_from_price(100, 1000, yuanta_params, ticker="0050")["tax_milli"])

    # The same canonical ledger must be identical for Research and Trading
    # on stocks, ETFs, board lots and pure odd lots.
    trading_params = overlay_trading_accounting_params(current_params)
    for ticker in ("2330", "0050"):
        for qty in (100, 1000):
            buy_r = build_buy_ledger_from_price(100, qty, current_params)
            buy_t = build_buy_ledger_from_price(100, qty, trading_params)
            sell_r = build_sell_ledger_from_price(100, qty, current_params, ticker=ticker, trade_date="2026-10-11")
            sell_t = build_sell_ledger_from_price(100, qty, trading_params, ticker=ticker, trade_date="2026-10-11")
            check(f"research_trading_buy_ledger_same_{ticker}_{qty}", buy_t, buy_r)
            check(f"research_trading_sell_ledger_same_{ticker}_{qty}", sell_t, sell_r)
            check(f"research_rebate_zero_{ticker}_{qty}", 0, buy_r["buy_fee_rebate_receivable_milli"] + sell_r["sell_fee_rebate_receivable_milli"])

    from core.strategy_param_policy import assert_broker_cash_research_build_identity
    check(
        "historical_p14_rebuild_fails_fast_under_new_broker_cost",
        True,
        raises_expected(RuntimeError, lambda: assert_broker_cash_research_build_identity("PARAM-P14")),
    )
    check(
        "new_p15_research_producer_authorized_to_use_broker_cash",
        None,
        assert_broker_cash_research_build_identity("PARAM-P15"),
    )

    # All scientific fee semantics must come from the explicit profile field.
    # Registration is independently managed evidence and cannot pick the fee
    # rate, either when a historical SHA is removed or a new SHA is assigned.
    from pathlib import Path
    import core.strategy_param_policy as strategy_param_policy
    from config.strategy_params import STRATEGY_PARAM_PROFILES
    from core.strategy_param_scientific_contract import (
        build_strategy_param_scientific_contract,
        build_registered_strategy_param_scientific_identity,
    )

    project_root = Path(__file__).resolve().parents[2]
    declared_fee_profiles = {
        name: dict(raw) for name, raw in STRATEGY_PARAM_PROFILES.items()
    }
    check(
        "strategy_fee_policy_all_profiles_explicit_and_supported",
        True,
        bool(declared_fee_profiles)
        and all(
            raw.get("fee_accounting_policy") in ("broker_cash_v1", "frozen_research_rebate_v1")
            for raw in declared_fee_profiles.values()
        ),
    )
    for profile_id, raw in declared_fee_profiles.items():
        profile = strategy_param_policy.get_strategy_param_training_profile(profile_id)
        check(
            f"strategy_fee_policy_resolves_declared_{profile_id}",
            raw["fee_accounting_policy"],
            profile.fee_accounting_policy,
        )
        original = build_registered_strategy_param_scientific_identity(project_root, profile_id)
        if profile.registered_scientific_fingerprint_sha256:
            check(
                f"strategy_fee_policy_registered_identity_retained_{profile_id}",
                True,
                original["registration_matches"],
            )
        switched_registration = dict(raw)
        if profile.registered_scientific_fingerprint_sha256:
            switched_registration.pop("registered_scientific_fingerprint_sha256")
        else:
            switched_registration["registered_scientific_fingerprint_sha256"] = "f" * 64
        with patch.object(
            strategy_param_policy,
            "STRATEGY_PARAM_PROFILES",
            {profile_id: switched_registration},
        ):
            switched_profile = strategy_param_policy.get_strategy_param_training_profile(profile_id)
            switched_contract = build_strategy_param_scientific_contract(project_root, profile_id)
        check(
            f"strategy_fee_policy_is_registration_independent_{profile_id}",
            profile.fee_accounting_policy,
            switched_profile.fee_accounting_policy,
        )
        check(
            f"strategy_scientific_fingerprint_is_registration_independent_{profile_id}",
            original["scientific_fingerprint_sha256"],
            switched_contract["scientific_fingerprint_sha256"],
        )

    # Synthetic new profiles cannot inherit a fee regime from a registration
    # field, nor silently fallback after an explicit field is cleared.
    sample_id, sample_raw = next(iter(declared_fee_profiles.items()))
    for invalid_label, invalid_value in (
        ("absent", None),
        ("blank", ""),
        ("unknown", "unregistered_fee_policy"),
    ):
        broken_profile = dict(sample_raw)
        if invalid_label == "absent":
            broken_profile.pop("fee_accounting_policy")
        else:
            broken_profile["fee_accounting_policy"] = invalid_value
        with patch.object(
            strategy_param_policy,
            "STRATEGY_PARAM_PROFILES",
            {sample_id: broken_profile},
        ):
            rejected = raises_expected(
                ValueError,
                lambda: strategy_param_policy.get_strategy_param_training_profile(sample_id),
            )
        check(f"strategy_fee_policy_{invalid_label}_fails_closed", True, rejected)

    # Flipping a declared fee regime is a scientific change.  It must not
    # accidentally match the registered SHA and must never be auto-accepted.
    for original_policy in ("broker_cash_v1", "frozen_research_rebate_v1"):
        sample_id = next(
            key for key, raw in declared_fee_profiles.items()
            if raw["fee_accounting_policy"] == original_policy
            and raw.get("registered_scientific_fingerprint_sha256")
        )
        original_science = build_registered_strategy_param_scientific_identity(project_root, sample_id)
        changed = dict(declared_fee_profiles[sample_id])
        changed["fee_accounting_policy"] = (
            "broker_cash_v1" if original_policy == "frozen_research_rebate_v1"
            else "frozen_research_rebate_v1"
        )
        with patch.object(strategy_param_policy, "STRATEGY_PARAM_PROFILES", {sample_id: changed}):
            modified_science = build_registered_strategy_param_scientific_identity(project_root, sample_id)
        check(
            f"strategy_fee_policy_change_creates_new_scientific_fingerprint_{original_policy}",
            True,
            original_science["scientific_fingerprint_sha256"]
            != modified_science["scientific_fingerprint_sha256"]
            and not modified_science["registration_matches"],
        )

    summary["strategy_fee_profiles_checked"] = len(declared_fee_profiles)
    summary["rebate_settled_milli"] = settled
    return results, summary


def validate_exact_accounting_display_leg_reconciliation_case(_base_params):
    case_id = "UNIT_EXACT_DISPLAY_RECONCILIATION"
    results = []
    summary = {"ticker": case_id, "synthetic": True}

    position = {"display_realized_pnl_sum": 12.34}
    total_trade_pnl = 29.33
    reconciled_exit_pnl = calc_reconciled_exit_display_pnl(position, total_trade_pnl)

    add_check(results, "unit_exact_accounting", case_id, "reconciled_exit_leg_absorbs_rounding_residual", 16.99, reconciled_exit_pnl, tol=1e-12)
    add_check(results, "unit_exact_accounting", case_id, "display_leg_sum_matches_total_trade_pnl", 29.33, round_money_for_display(position["display_realized_pnl_sum"] + reconciled_exit_pnl), tol=1e-12)

    summary["reconciled_exit_pnl"] = reconciled_exit_pnl
    return results, summary


def validate_strategy_semantic_scanner_portfolio_parity_case(_base_params):
    params = V16StrategyParams()
    params.scanner_live_capital = 2_000_000.0
    case_id = "UNIT_STRATEGY_SCANNER_PORTFOLIO_PARITY"
    results, summary, check, check_true = bind_synthetic_case(case_id, "strategy_semantic_parity")

    from pathlib import Path

    from core.capital_policy import resolve_scanner_live_capital
    from core.portfolio_entry_plans import build_candidate_plan_seed
    from core.trade_plans import build_cash_capped_entry_plan, build_normal_candidate_plan, execute_pre_market_entry_plan
    from services.scanner.stock_processor import build_history_qualified_row_from_stats

    ticker = "2330"
    trade_date = "2026-09-11"
    sizing_capital = resolve_scanner_live_capital(params)
    stats = {
        "is_candidate": True,
        "hasOpenPositionAtEnd": False,
        "current_position": 0,
        "expected_value": 0.55,
        "win_rate": 62.5,
        "trade_count": 40,
        "asset_growth": 12.0,
        "close_last": 99.0,
        "is_setup_today": True,
        "buy_limit": 100.0,
        "stop_loss": 94.0,
        "entry_atr": 2.0,
        "extended_candidate_today": None,
        "extended_candidate_tbd_today": None,
    }
    scanner_row = build_history_qualified_row_from_stats(
        ticker=ticker,
        stats=stats,
        params=params,
        sanitize_stats={},
        trade_date=trade_date,
    )
    check_true("scanner_normal_setup_produces_actionable_row", isinstance(scanner_row, dict) and scanner_row.get("kind") == "buy")
    scanner_seed = dict(scanner_row.get("execution_plan_seed") or {})

    timestamp_row = build_history_qualified_row_from_stats(
        ticker=ticker,
        stats=stats,
        params=params,
        sanitize_stats={},
        trade_date=pd.Timestamp("2026-09-11 00:00:00"),
    )
    timestamp_seed = dict(timestamp_row.get("execution_plan_seed") or {})
    check("scanner_timestamp_trade_date_is_canonical_iso_date", trade_date, timestamp_row.get("trade_date"))
    check("scanner_timestamp_seed_trade_date_is_canonical_iso_date", trade_date, timestamp_seed.get("trade_date"))

    canonical_plan = build_normal_candidate_plan(
        stats["buy_limit"],
        stats["entry_atr"],
        sizing_capital,
        params,
        ticker=ticker,
        trade_date=trade_date,
    )
    check_true("canonical_normal_candidate_plan_exists", isinstance(canonical_plan, dict))
    portfolio_candidate = {
        "ticker": ticker,
        "limit_px": canonical_plan["limit_price"],
        "init_sl": canonical_plan["init_sl"],
        "init_trail": canonical_plan["init_trail"],
        "target_price": canonical_plan["target_price"],
        "entry_atr": canonical_plan["entry_atr"],
        "security_profile": canonical_plan.get("security_profile"),
        "trade_date": trade_date,
        "sizing_capital": sizing_capital,
        "orig_limit": canonical_plan.get("orig_limit"),
        "orig_atr": canonical_plan.get("orig_atr"),
        "max_qty": canonical_plan.get("max_qty"),
    }
    portfolio_seed = build_candidate_plan_seed(portfolio_candidate, sizing_equity=sizing_capital)

    parity_fields = (
        "limit_price",
        "init_sl",
        "init_trail",
        "target_price",
        "entry_atr",
        "ticker",
        "trade_date",
    )
    for field in parity_fields:
        check(f"scanner_portfolio_{field}_parity", portfolio_seed.get(field), scanner_seed.get(field))

    scanner_entry_plan = build_cash_capped_entry_plan(scanner_seed, sizing_capital, params)
    portfolio_entry_plan = build_cash_capped_entry_plan(portfolio_seed, sizing_capital, params)
    check_true("scanner_cash_capped_entry_plan_exists", isinstance(scanner_entry_plan, dict))
    check_true("portfolio_cash_capped_entry_plan_exists", isinstance(portfolio_entry_plan, dict))
    for field in ("qty", "limit_price", "init_sl", "init_trail", "target_price", "reserved_cost_milli"):
        check(f"scanner_portfolio_entry_plan_{field}_parity", portfolio_entry_plan.get(field), scanner_entry_plan.get(field))

    scenarios = (
        ("filled", {"t_open": 99.0, "t_high": 101.0, "t_low": 98.0, "t_close": 100.0, "t_volume": 1_000_000.0, "y_close": 98.0}),
        ("missed_buy", {"t_open": 102.0, "t_high": 103.0, "t_low": 101.0, "t_close": 102.0, "t_volume": 1_000_000.0, "y_close": 98.0}),
    )
    for label, market in scenarios:
        scanner_exec = execute_pre_market_entry_plan(
            entry_plan=scanner_entry_plan, params=params, entry_type="normal", ticker=ticker, trade_date=trade_date, **market
        )
        portfolio_exec = execute_pre_market_entry_plan(
            entry_plan=portfolio_entry_plan, params=params, entry_type="normal", ticker=ticker, trade_date=trade_date, **market
        )
        for field in (
            "filled",
            "count_as_missed_buy",
            "is_worse_than_initial_stop",
            "entry_fill_price",
            "entry_price",
            "tp_half",
            "entry_day_pending_action",
            "net_buy_total_milli",
        ):
            scanner_value = scanner_exec.get(field)
            portfolio_value = portfolio_exec.get(field)
            if isinstance(scanner_value, float) and np.isnan(scanner_value):
                check_true(f"{label}_{field}_parity", isinstance(portfolio_value, float) and np.isnan(portfolio_value))
            else:
                check(f"{label}_{field}_parity", portfolio_value, scanner_value)

    project_root = Path(__file__).resolve().parents[2]
    scanner_source = (project_root / "services" / "scanner" / "stock_processor.py").read_text(encoding="utf-8")
    portfolio_candidates_source = (project_root / "core" / "portfolio_candidates.py").read_text(encoding="utf-8")
    backtest_source = (project_root / "core" / "backtest_core.py").read_text(encoding="utf-8")
    portfolio_entries_source = (project_root / "core" / "portfolio_entries.py").read_text(encoding="utf-8")
    check_true("scanner_delegates_normal_plan_to_core_trade_plans", "from core.trade_plans import build_normal_candidate_plan" in scanner_source)
    check_true("portfolio_delegates_normal_plan_to_core_trade_plans", "build_normal_candidate_plan," in portfolio_candidates_source and "from core.trade_plans import" in portfolio_candidates_source)
    check_true("single_backtest_delegates_entry_execution_to_core_trade_plans", "execute_pre_market_entry_plan," in backtest_source and "from core.trade_plans import" in backtest_source)
    check_true("portfolio_delegates_entry_execution_to_core_trade_plans", "execute_pre_market_entry_plan," in portfolio_entries_source and "from core.trade_plans import" in portfolio_entries_source)
    check("scanner_does_not_redefine_normal_candidate_plan", False, "def build_normal_candidate_plan(" in scanner_source)
    check("portfolio_does_not_redefine_normal_candidate_plan", False, "def build_normal_candidate_plan(" in portfolio_candidates_source)
    check("single_backtest_does_not_redefine_entry_execution", False, "def execute_pre_market_entry_plan(" in backtest_source)
    check("portfolio_does_not_redefine_entry_execution", False, "def execute_pre_market_entry_plan(" in portfolio_entries_source)

    summary["checks"] = len(results)
    return results, summary


def validate_position_management_rollforward_parity_case(_base_params):
    params = V16StrategyParams()
    case_id = "UNIT_POSITION_MANAGEMENT_ROLLFORWARD_PARITY"
    results, summary, check, check_true = bind_synthetic_case(case_id, "strategy_semantic_parity")

    from core.entry_plans import build_position_from_entry_fill
    from core.position_step import execute_bar_step, rollforward_position_management_from_completed_bar

    base_position = build_position_from_entry_fill(
        100.0,
        100,
        init_sl=90.0,
        init_trail=90.0,
        params=params,
        target_price=140.0,
        ticker="2454",
        trade_date="2026-09-03",
    )
    live_management = copy.deepcopy(base_position)
    historical_management = copy.deepcopy(base_position)
    completed_high = 105.0
    completed_atr = 2.0

    rollforward_position_management_from_completed_bar(
        live_management,
        completed_high=completed_high,
        completed_atr=completed_atr,
        params=params,
    )
    historical_management, freed_cash, realized_pnl, events = execute_bar_step(
        historical_management,
        y_atr=completed_atr,
        y_ind_sell=False,
        y_close=104.0,
        t_open=106.0,
        t_high=108.0,
        t_low=104.0,
        t_close=107.0,
        t_volume=1_000_000.0,
        params=params,
        current_date=pd.Timestamp("2026-09-04"),
        y_high=completed_high,
        settlement_basis=SETTLEMENT_BASIS_LEDGER_NET,
    )
    check("no_exit_fixture_events", [], events)
    check("no_exit_fixture_freed_cash", 0.0, freed_cash)
    check("no_exit_fixture_realized_pnl", 0.0, realized_pnl)
    for field in (
        "qty",
        "highest_high_since_entry_milli",
        "trailing_stop_milli",
        "sl_milli",
        "highest_high_since_entry",
        "trailing_stop",
        "sl",
        "sold_half",
        "pending_exit_action",
    ):
        check(f"live_rollforward_matches_execute_bar_step_{field}", historical_management.get(field), live_management.get(field))

    summary["checks"] = len(results)
    return results, summary


def validate_exact_accounting_single_vs_portfolio_parity_case(_base_params):
    params = V16StrategyParams()
    case_id = "UNIT_EXACT_SINGLE_PORTFOLIO_PARITY"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'unit_exact_accounting')

    base_position = build_position_from_entry_fill(100.0, 10, init_sl=95.0, init_trail=95.0, params=params, target_price=110.0, entry_type="normal")
    single_position = copy.deepcopy(base_position)
    portfolio_position = copy.deepcopy(base_position)
    portfolio_position["last_px"] = 110.0
    initial_capital_milli = money_to_milli(params.initial_capital)
    starting_cash_milli = initial_capital_milli - base_position["cash_buy_total_milli"]
    single_rebate_state = create_fee_rebate_state()
    portfolio_rebate_state = create_fee_rebate_state()
    accrue_fee_rebate(single_rebate_state, base_position["buy_fee_rebate_receivable_milli"])
    accrue_fee_rebate(portfolio_rebate_state, base_position["buy_fee_rebate_receivable_milli"])

    single_state = finalize_open_position_at_end(
        position=single_position,
        final_close=110.0,
        final_date=pd.Timestamp("2025-01-03"),
        current_capital_milli=starting_cash_milli,
        current_equity_milli=starting_cash_milli,
        peak_capital_milli=initial_capital_milli,
        max_drawdown_pct=0.0,
        trade_count=0,
        full_wins=0,
        total_profit_milli=0,
        total_loss_milli=0,
        total_r_multiple=0.0,
        total_r_win=0.0,
        total_r_loss=0.0,
        trade_logs=[],
        return_logs=False,
        params=params,
        fee_rebate_state=single_rebate_state,
        settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
    )
    closed_trades_stats = []
    portfolio_cash_milli, normal_trade_count, extended_trade_count = closeout_open_positions(
        portfolio={"2330": portfolio_position},
        cash=starting_cash_milli,
        params=params,
        trade_history=[],
        is_training=True,
        closed_trades_stats=closed_trades_stats,
        normal_trade_count=0,
        extended_trade_count=0,
        last_date=pd.Timestamp("2025-01-03"),
        fee_rebate_state=portfolio_rebate_state,
        all_dfs_fast={"2330": {
            pd.Timestamp("2025-01-03"): {
                "Open":110.,"High":111.,"Low":109.,"Close":110.,"Volume":1000.,
            },
            "premarket_evidence": {},
        }},
    )

    check("single_and_portfolio_closeout_final_cash_match", single_state["current_capital_milli"], portfolio_cash_milli)
    check("single_and_portfolio_closeout_trade_pnl_match", milli_to_money(single_state["total_profit_milli"]), closed_trades_stats[0]["pnl"], tol=1e-12)
    check("portfolio_closeout_counts_normal_trade", 1, normal_trade_count)
    check("portfolio_closeout_keeps_extended_trade_count_zero", 0, extended_trade_count)

    summary["final_cash_milli"] = portfolio_cash_milli
    return results, summary


def validate_exact_accounting_display_derived_case(_base_params):
    params = V16StrategyParams()
    case_id = "UNIT_EXACT_DISPLAY_DERIVED"
    results = []
    summary = {"ticker": case_id, "synthetic": True}

    position = build_position_from_entry_fill(100.0, 10, init_sl=95.0, init_trail=95.0, params=params, target_price=110.0)
    position["entry"] = -1.0
    position["entry_capital_total"] = -1.0
    position["realized_pnl"] = -1.0
    sync_position_display_fields(position)

    add_check(results, "unit_exact_accounting", case_id, "entry_display_is_derived_from_integer_ledger", milli_to_money(position["net_buy_total_milli"]) / position["initial_qty"], position["entry"], tol=1e-12)
    add_check(results, "unit_exact_accounting", case_id, "entry_capital_display_is_derived_from_integer_ledger", milli_to_money(position["net_buy_total_milli"]), position["entry_capital_total"], tol=1e-12)
    add_check(results, "unit_exact_accounting", case_id, "realized_pnl_display_is_derived_from_integer_ledger", milli_to_money(position["realized_pnl_milli"]), position["realized_pnl"], tol=1e-12)

    summary["entry_capital_total"] = position["entry_capital_total"]
    return results, summary


def _oracle_net_sell_price(price: float, qty: int, params) -> float:
    ledger = build_sell_ledger_from_price(price, int(qty), params)
    return milli_to_money(ledger["net_sell_total_milli"]) / max(int(qty), 1)


def _oracle_position_size(buy_price: float, stop_price: float, capital: float, risk_fraction: float, params) -> int:
    if stop_price >= buy_price or capital <= 0 or risk_fraction <= 0:
        return 0

    cap_milli = money_to_milli(capital)
    risk_budget_milli = calc_risk_budget_milli(cap_milli, risk_fraction)
    max_position_cap_pct = float(getattr(params, "max_position_cap_pct", 1.0))
    max_position_cap_milli = min(money_to_milli(capital), calc_risk_budget_milli(capital, max_position_cap_pct))
    max_qty = int(capital // buy_price)

    for qty in range(max_qty, 0, -1):
        entry_ledger = build_buy_ledger_from_price(buy_price, qty, params)
        if entry_ledger["net_buy_total_milli"] > cap_milli:
            continue
        if entry_ledger["net_buy_total_milli"] > max_position_cap_milli:
            continue
        stop_ledger = build_sell_ledger_from_price(stop_price, qty, params)
        realized_risk_milli = entry_ledger["net_buy_total_milli"] - stop_ledger["net_sell_total_milli"]
        if realized_risk_milli <= risk_budget_milli:
            return qty
    return 0


def _oracle_history_expected_value(method: str, trade_count: int, win_count: int, total_r_sum: float, avg_win_r: float, avg_loss_r: float) -> float:
    if trade_count <= 0:
        return 0.0
    win_rate = win_count / trade_count
    if method == 'A':
        return total_r_sum / trade_count
    if avg_loss_r < 0:
        payoff = abs(avg_win_r / avg_loss_r) if avg_loss_r != 0 else 99.9
    elif win_count == trade_count:
        payoff = 99.9
    else:
        payoff = 0.0
    return win_rate * payoff - (1.0 - win_rate)


def validate_independent_oracle_golden_case(_base_params):
    import config.training_policy as training_policy

    case_id = 'UNIT_INDEPENDENT_ORACLE_GOLDEN'
    results = []
    summary = {'ticker': case_id, 'synthetic': True}
    check, check_true = bind_checks(results, 'unit_independent_oracle', case_id)
    params = V16StrategyParams()

    params.min_history_trades = 0
    params.min_history_ev = -1e9
    params.min_history_win_rate = 0.0

    original_ev_method = training_policy.EV_CALC_METHOD
    try:
        oracle_net = _oracle_net_sell_price(100.0, 10, params)
        prod_net = calc_net_sell_price(100.0, 10, params)
        check('oracle_net_sell_price_matches_production', oracle_net, prod_net, tol=1e-9)

        oracle_qty = _oracle_position_size(100.0, 95.0, 10_000.0, 0.02, params)
        prod_qty = calc_position_size(100.0, 95.0, 10_000.0, 0.02, params)
        check('oracle_position_size_matches_production', oracle_qty, prod_qty)

        training_policy.EV_CALC_METHOD = 'A'
        method_a = evaluate_history_candidate_metrics(4, 3, 2.0, 3.0, -1.0, params)
        check('oracle_history_ev_method_a_matches_production', _oracle_history_expected_value('A', 4, 3, 2.0, 3.0, -1.0), method_a[1], tol=1e-9)

        training_policy.EV_CALC_METHOD = 'B'
        method_b = evaluate_history_candidate_metrics(4, 2, 0.0, 4.0, -1.0, params)
        check('oracle_history_ev_method_b_matches_production', _oracle_history_expected_value('B', 4, 2, 0.0, 4.0, -1.0), method_b[1], tol=1e-9)

        check('oracle_calc_sim_years_matches_production', 366.0 / 365.25, calc_sim_years(list(pd.to_datetime(['2024-12-31', '2025-12-31'])), start_idx=0), tol=1e-9)
        check('oracle_annual_return_pct_matches_production', 10.0, calc_annual_return_pct(100.0, 121.0, 2.0), tol=1e-9)
    finally:
        training_policy.EV_CALC_METHOD = original_ev_method

    summary['oracle_checks'] = 6
    return results, summary
