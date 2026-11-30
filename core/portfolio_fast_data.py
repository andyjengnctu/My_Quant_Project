import bisect
import time
from collections import defaultdict

import numpy as np
from pandas import DatetimeIndex

from core.backtest_core import run_v16_backtest
from core.history_filters import evaluate_history_candidate_metrics
from core.exact_accounting import (
    calc_liquidation_net_total_milli_from_price,
    coerce_money_like_to_milli,
    restore_money_like_from_milli,
)
from core.signal_utils import generate_signals, unpack_precomputed_signals
from core.training_performance import (
    is_optimizer_compiled_signal_kernels_enabled,
    is_optimizer_native_hotpath_kernels_enabled,
)
from core.portfolio_fast_access import (
    FAST_STATIC_FLOAT_FIELDS,
    FAST_DYNAMIC_FLOAT_FIELDS,
    FAST_DYNAMIC_BOOL_FIELDS,
    FAST_DYNAMIC_INT_FIELDS,
    FAST_FLOAT_FIELDS,
    FAST_BOOL_FIELDS,
    FAST_INT_FIELDS,
    is_packed_market_data,
    get_fast_security_profile,
    get_fast_dates,
    get_fast_pos,
    has_fast_date,
    get_fast_value,
    get_fast_close,
    get_fast_normal_signal_values,
    get_fast_extended_signal_values,
    get_fast_entry_session_values,
    get_fast_previous_management_values,
    get_fast_current_high_low_values,
    get_fast_current_session_values,
    get_fast_management_session_values,
    get_fast_live_shadow_cleanup_values,
    get_fast_extended_day_market_values,
    get_fast_close_on_or_before,
)


# # (AI註: 單一真理來源 - 浮動權益估值與延續候選的 next-day sizing 共用同一口徑)
def calc_mark_to_market_equity(
    cash,
    portfolio,
    all_dfs_fast,
    today,
    params,
    fee_rebate_receivable_milli=0,
    *,
    use_cached_last_px=False,
):
    cash_template = cash
    equity_milli = coerce_money_like_to_milli(cash) + int(fee_rebate_receivable_milli or 0)

    settled_tickers = tuple(sorted(portfolio.keys()))
    for ticker in settled_tickers:
        pos = portfolio[ticker]
        position_params = pos.get('_entry_params_obj') or params
        px = pos.get('last_px') if use_cached_last_px else None
        if px is None:
            position_context = pos.get('_entry_context') if isinstance(pos.get('_entry_context'), dict) else {}
            position_all_dfs_fast = position_context.get('all_dfs_fast') or all_dfs_fast
            pt_data = position_all_dfs_fast[ticker]
            pt_pos = get_fast_pos(pt_data, today)

            if pt_pos >= 0:
                px = get_fast_close(pt_data, pos=pt_pos)
            else:
                px = pos.get('last_px', pos.get('pure_buy_price', pos['entry']))

            pos['last_px'] = px

        security_profile = pos.get('security_profile')
        equity_milli += calc_liquidation_net_total_milli_from_price(
            px,
            pos['qty'],
            position_params,
            ticker=ticker,
            security_profile=security_profile,
            trade_date=today,
        )

    return restore_money_like_from_milli(equity_milli, cash_template)


def pack_static_market_data(df):
    # AI: the sequence and lookup share immutable Timestamp keys. Iterating the
    # DatetimeIndex a second time boxes another full set in every seed worker.
    dates = tuple(df.index.tolist())
    packed = {
        '_packed_market_data': True,
        'dates': dates,
        'date_to_pos': {
            dt: i for i, dt in enumerate(dates if isinstance(df.index, DatetimeIndex) else df.index)
        },
        'security_profile': df.attrs.get('security_profile'),
        'premarket_evidence': df.attrs.get('premarket_evidence'),
        'exchange_calendar': df.attrs.get('exchange_calendar'),
        'exchange_calendar_evidence': df.attrs.get('exchange_calendar_evidence'),
        'execution_evaluation_start': df.attrs.get('execution_evaluation_start'),
        'execution_evaluation_end': df.attrs.get('execution_evaluation_end'),
    }
    for field in FAST_STATIC_FLOAT_FIELDS:
        packed[field] = df[field].to_numpy(dtype=np.float64, copy=True)
    return packed


def pack_optimizer_dynamic_data(precomputed_signals):
    atr_main, buy_condition, sell_condition, buy_limits = unpack_precomputed_signals(precomputed_signals)
    return {
        'ATR': np.asarray(atr_main, dtype=np.float64),
        'buy_limit': np.asarray(buy_limits, dtype=np.float64),
        'is_setup': np.asarray(buy_condition, dtype=bool),
        'ind_sell_signal': np.asarray(sell_condition, dtype=bool),
    }


def merge_static_market_with_dynamic(static_data, dynamic_data):
    merged = dict(static_data)
    merged.update(dynamic_data)
    return merged


def pack_prepared_stock_data(df):
    packed = pack_static_market_data(df)
    for field in FAST_DYNAMIC_FLOAT_FIELDS:
        packed[field] = df[field].to_numpy(dtype=np.float64, copy=True)
    for field in FAST_DYNAMIC_BOOL_FIELDS:
        packed[field] = df[field].to_numpy(dtype=bool, copy=True)
    for field in FAST_DYNAMIC_INT_FIELDS:
        if field in df.columns:
            packed[field] = df[field].to_numpy(dtype=np.uint8, copy=True)
    return packed


def build_normal_setup_index(all_dfs_fast, trading_dates=None):
    # Candidate replay requires deterministic ticker order.  Sort the ticker
    # universe once, then append into day buckets in that order.  This preserves
    # the exact observable ordering while avoiding thousands of tiny per-day sorts.
    setup_index = defaultdict(list)
    # AI註: a setup belongs to the next exchange session, including a session
    # absent from this ticker. Never defer it to the ticker's next quote.
    if trading_dates is None:
        from core.portfolio_market_context import current_market_context
        trading_dates = current_market_context()[0]
    calendar = tuple(trading_dates)
    next_session = dict(zip(calendar, calendar[1:]))
    for ticker in sorted(all_dfs_fast):
        fast_df = all_dfs_fast[ticker]
        dates = get_fast_dates(fast_df)
        if not dates:
            continue

        if is_packed_market_data(fast_df):
            setup_positions = np.flatnonzero(fast_df['is_setup'])
            for y_pos in setup_positions:
                today = next_session.get(dates[y_pos])
                if today is not None:
                    setup_index[today].append((ticker, y_pos, y_pos + 1))
        else:
            for y_pos, y_date in enumerate(dates):
                today = next_session.get(y_date)
                if today is not None and fast_df[y_date]['is_setup']:
                    setup_index[today].append((ticker, y_pos, y_pos + 1))
    return dict(setup_index)


def prep_optimizer_stock_data_bundle(df, params, profile_stats=None, ticker=None, include_trade_logs=True, include_pit_stats_index=False, feature_bank=None, execution_contract=None, prepared_dynamic_data=None):
    t_total_start = time.perf_counter() if profile_stats is not None else None
    resolved_ticker = ticker or df.attrs.get('ticker')

    if profile_stats is not None:
        profile_stats['copy_sec'] = 0.0
        profile_stats['assign_columns_sec'] = 0.0

    t0 = time.perf_counter() if profile_stats is not None else None
    # AI: deferred PIT materialization may reuse this same trial's already
    # filtered signal arrays. They are neither a cross-trial cache nor raw
    # breakout signals: the execution contract has already been applied.
    if prepared_dynamic_data is None:
        precomputed_signals = generate_signals(
            df,
            params,
            ticker=resolved_ticker,
            feature_bank=feature_bank,
            use_compiled_kernels=is_optimizer_compiled_signal_kernels_enabled(),
            use_native_hotpath=is_optimizer_native_hotpath_kernels_enabled(),
        )
    else:
        precomputed_signals = (
            prepared_dynamic_data['ATR'], prepared_dynamic_data['is_setup'],
            prepared_dynamic_data['ind_sell_signal'], prepared_dynamic_data['buy_limit'],
        )
    from core.portfolio_entry_policy import (
        resolve_portfolio_execution_contract, daily_execution_uses_common_filters,
    )
    execution_contract = resolve_portfolio_execution_contract(execution_contract)
    if prepared_dynamic_data is None and daily_execution_uses_common_filters(execution_contract.daily_execution_contract):
        from core.daily_common_entry_filters import daily_common_filter_signals
        atr, _old_setup, sell, _old_limits = unpack_precomputed_signals(precomputed_signals)
        setup, limits = daily_common_filter_signals(
            df, params, atr_main=atr, ticker=resolved_ticker,
            feature_bank=feature_bank,
            use_native_hotpath=is_optimizer_native_hotpath_kernels_enabled(),
            execution_contract=execution_contract,
        )
        precomputed_signals = (atr, setup, sell, limits)
    if profile_stats is not None:
        profile_stats['generate_signals_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter() if profile_stats is not None else None
    _atr_main, buy_condition, _sell_condition, _buy_limits = unpack_precomputed_signals(precomputed_signals)
    has_executable_setup = (
        not daily_execution_uses_common_filters(execution_contract.daily_execution_contract)
        and bool(np.any(np.asarray(buy_condition, dtype=bool)[:-1]))
    )
    if not include_trade_logs and not include_pit_stats_index:
        # Optimizer fast path: when neither standalone logs nor PIT history stats
        # are observable outputs, the standalone backtest has no consumer.
        standalone_logs = None
        pit_stats_index = None
    elif not has_executable_setup:
        standalone_logs = [] if include_trade_logs else None
        pit_stats_index = build_trade_stats_index([]) if include_pit_stats_index else None
    else:
        backtest_result = run_v16_backtest(
            df,
            params,
            return_logs=include_trade_logs,
            precomputed_signals=precomputed_signals,
            ticker=resolved_ticker,
            collect_stats=False,
            return_pit_stats_index=include_pit_stats_index,
        )
        if include_trade_logs and include_pit_stats_index:
            _stats_unused, standalone_logs, pit_stats_index = backtest_result
        elif include_trade_logs:
            _stats_unused, standalone_logs = backtest_result
            pit_stats_index = None
        else:
            _stats_unused, pit_stats_index = backtest_result
            standalone_logs = None
    if profile_stats is not None:
        profile_stats["run_backtest_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter() if profile_stats is not None else None
    dynamic_data = pack_optimizer_dynamic_data(precomputed_signals)
    if profile_stats is not None:
        profile_stats['to_dict_sec'] = time.perf_counter() - t0
        profile_stats['total_sec'] = time.perf_counter() - t_total_start

    return dynamic_data, standalone_logs, pit_stats_index


def prep_stock_data_and_trades(df, params, profile_stats=None, return_stats=False, ticker=None, return_pit_stats_index=False):
    t_total_start = time.perf_counter() if profile_stats is not None else None

    t0 = time.perf_counter() if profile_stats is not None else None
    df = df.copy()
    resolved_ticker = ticker or df.attrs.get('ticker')
    if profile_stats is not None:
        profile_stats['copy_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter() if profile_stats is not None else None
    precomputed_signals = generate_signals(df, params, ticker=resolved_ticker)
    ATR_main, buyCondition, sellCondition, buy_limits = unpack_precomputed_signals(precomputed_signals)
    if profile_stats is not None:
        profile_stats['generate_signals_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter() if profile_stats is not None else None
    df['ATR'] = ATR_main
    df['is_setup'] = buyCondition
    df['ind_sell_signal'] = sellCondition
    df['buy_limit'] = buy_limits
    if profile_stats is not None:
        profile_stats['assign_columns_sec'] = time.perf_counter() - t0

    t0 = time.perf_counter() if profile_stats is not None else None
    if return_stats:
        backtest_result = run_v16_backtest(
            df,
            params,
            return_logs=True,
            precomputed_signals=precomputed_signals,
            ticker=resolved_ticker,
            collect_stats=True,
            return_pit_stats_index=return_pit_stats_index,
        )
        if return_pit_stats_index:
            stats_dict, standalone_logs, pit_stats_index = backtest_result
        else:
            stats_dict, standalone_logs = backtest_result
            pit_stats_index = None
    else:
        backtest_result = run_v16_backtest(
            df,
            params,
            return_logs=True,
            precomputed_signals=precomputed_signals,
            ticker=resolved_ticker,
            collect_stats=False,
            return_pit_stats_index=return_pit_stats_index,
        )
        if return_pit_stats_index:
            _stats_unused, standalone_logs, pit_stats_index = backtest_result
        else:
            _stats_unused, standalone_logs = backtest_result
            pit_stats_index = None
        stats_dict = None
    if profile_stats is not None:
        profile_stats['run_backtest_sec'] = time.perf_counter() - t0
        profile_stats['total_sec'] = time.perf_counter() - t_total_start

    if return_stats:
        if return_pit_stats_index:
            return df, standalone_logs, stats_dict, pit_stats_index
        return df, standalone_logs, stats_dict
    if return_pit_stats_index:
        return df, standalone_logs, pit_stats_index
    return df, standalone_logs


_NEUTRAL_CANDIDATE_METRICS_KEY = "_neutral_candidate_metrics"


def build_neutral_candidate_stats_index(params):
    """Return an empty PIT index whose candidate metrics are intentionally neutral.

    This marker is only legal when the optimizer has already proved that history
    thresholds, history-sensitive ranking, rotation and inner validation do not
    consume single-stock PIT metrics.  Consumers can then skip bisect/cache work
    without changing candidate membership or ordering.
    """
    index = build_trade_stats_index([])
    index[_NEUTRAL_CANDIDATE_METRICS_KEY] = _evaluate_pit_stats_at_cutoff(index, 0, params)
    return index


def build_trade_stats_index(trade_logs):
    if not trade_logs:
        return {
            'exit_dates': [],
            'trade_r_mult': np.array([], dtype=np.float64),
            'cum_trade_count': np.array([], dtype=np.int32),
            'cum_win_count': np.array([], dtype=np.int32),
            'cum_win_r_sum': np.array([], dtype=np.float64),
            'cum_loss_r_sum': np.array([], dtype=np.float64),
            'cum_total_r_sum': np.array([], dtype=np.float64),
            'cum_pnl_sum': np.array([], dtype=np.float64),
        }

    ordered_logs = sorted(trade_logs, key=lambda t: t['exit_date'])

    exit_dates = []
    trade_r_mult_values = []
    cum_trade_count = []
    cum_win_count = []
    cum_win_r_sum = []
    cum_loss_r_sum = []
    cum_total_r_sum = []
    cum_pnl_sum = []

    trade_count = 0
    win_count = 0
    win_r_sum = 0.0
    loss_r_sum = 0.0
    total_r_sum = 0.0
    pnl_sum = 0.0

    for trade in ordered_logs:
        trade_count += 1

        pnl = float(trade.get('pnl', 0.0))
        r_mult = float(trade.get('r_mult', 0.0))
        total_r_sum += r_mult
        pnl_sum += pnl

        if pnl > 0:
            win_count += 1
            win_r_sum += r_mult
        else:
            loss_r_sum += r_mult

        exit_dates.append(trade['exit_date'])
        trade_r_mult_values.append(r_mult)
        cum_trade_count.append(trade_count)
        cum_win_count.append(win_count)
        cum_win_r_sum.append(win_r_sum)
        cum_loss_r_sum.append(loss_r_sum)
        cum_total_r_sum.append(total_r_sum)
        cum_pnl_sum.append(pnl_sum)

    return {
        'exit_dates': exit_dates,
        'trade_r_mult': np.array(trade_r_mult_values, dtype=np.float64),
        'cum_trade_count': np.array(cum_trade_count, dtype=np.int32),
        'cum_win_count': np.array(cum_win_count, dtype=np.int32),
        'cum_win_r_sum': np.array(cum_win_r_sum, dtype=np.float64),
        'cum_loss_r_sum': np.array(cum_loss_r_sum, dtype=np.float64),
        'cum_total_r_sum': np.array(cum_total_r_sum, dtype=np.float64),
        'cum_pnl_sum': np.array(cum_pnl_sum, dtype=np.float64),
    }




def summarize_single_stock_r_values(r_values):
    values = []
    for raw_value in list([] if r_values is None else r_values):
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)

    trade_count = len(values)
    if trade_count <= 0:
        return {
            'trade_count': 0,
            'win_rate': 0.0,
            'payoff_r': 0.0,
            'avg_r': 0.0,
            'median_r': 0.0,
            'total_r': 0.0,
        }

    value_array = np.asarray(values, dtype=np.float64)
    wins = value_array[value_array > 0.0]
    losses = value_array[value_array <= 0.0]
    win_count = int(len(wins))
    loss_count = int(len(losses))
    win_r_sum = float(np.sum(wins)) if win_count > 0 else 0.0
    loss_r_sum = float(np.sum(losses)) if loss_count > 0 else 0.0
    total_r_sum = float(np.sum(value_array))
    avg_win_r = (win_r_sum / win_count) if win_count > 0 else 0.0
    avg_loss_r = abs(loss_r_sum / loss_count) if loss_count > 0 else 0.0
    payoff_r = (avg_win_r / avg_loss_r) if avg_loss_r > 0 else (99.9 if avg_win_r > 0 else 0.0)
    return {
        'trade_count': int(trade_count),
        'win_rate': float(win_count / trade_count * 100.0),
        'payoff_r': float(payoff_r),
        'avg_r': float(total_r_sum / trade_count),
        'median_r': float(np.median(value_array)),
        'total_r': float(total_r_sum),
    }


def collect_single_stock_r_values_from_pit_index(all_pit_stats_index, target_dates):
    sorted_dates = sorted([] if target_dates is None else target_dates)
    if not sorted_dates:
        return []

    start_date = sorted_dates[0]
    end_date = sorted_dates[-1]
    r_chunks = []

    for stats_index in (all_pit_stats_index or {}).values():
        if not isinstance(stats_index, dict):
            continue
        exit_dates = stats_index.get('exit_dates') or []
        if not exit_dates:
            continue

        start_idx = bisect.bisect_left(exit_dates, start_date)
        end_idx = bisect.bisect_right(exit_dates, end_date)
        if end_idx <= start_idx:
            continue

        trade_r_mult = stats_index.get('trade_r_mult')
        if trade_r_mult is not None and len(trade_r_mult) >= end_idx:
            r_chunks.append(np.asarray(trade_r_mult[start_idx:end_idx], dtype=np.float64))

    if not r_chunks:
        return []
    return [float(value) for value in np.concatenate(r_chunks).astype(np.float64)]


def summarize_single_stock_trade_stats_from_pit_index(all_pit_stats_index, target_dates):
    return summarize_single_stock_r_values(
        collect_single_stock_r_values_from_pit_index(all_pit_stats_index, target_dates)
    )


def build_score_single_stock_profile_fields(single_stock_trade_stats):
    stats = dict(single_stock_trade_stats or {})
    total_r = float(stats.get('total_r', 0.0) or 0.0)
    median_r = float(stats.get('median_r', 0.0) or 0.0)

    return {
        'score_r_source': 'single_stock',
        'score_total_r': float(total_r),
        'score_median_r': float(median_r),
        'single_stock_trade_count': int(stats.get('trade_count', 0) or 0),
        'single_stock_win_rate': float(stats.get('win_rate', 0.0) or 0.0),
        'single_stock_payoff_r': float(stats.get('payoff_r', 0.0) or 0.0),
        'single_stock_avg_r': float(stats.get('avg_r', 0.0) or 0.0),
        'single_stock_median_r': float(median_r),
        'single_stock_total_r': float(total_r),
    }


def _pit_sufficient_stats_at_cutoff(stats_index, cutoff):
    """Read policy-independent aggregates for a strict-before-date cutoff."""
    if cutoff <= 0:
        return 0, 0, 0.0, 0.0, 0.0, 0.0

    return (
        int(stats_index['cum_trade_count'][cutoff - 1]),
        int(stats_index['cum_win_count'][cutoff - 1]),
        float(stats_index['cum_total_r_sum'][cutoff - 1]),
        float(stats_index['cum_win_r_sum'][cutoff - 1]),
        float(stats_index['cum_loss_r_sum'][cutoff - 1]),
        float(stats_index['cum_pnl_sum'][cutoff - 1]),
    )


def _evaluate_pit_sufficient_stats(sufficient_stats, params):
    trade_count, win_count, total_r_sum, win_r_sum, loss_r_sum, pnl_sum = sufficient_stats
    is_candidate, expected_value, history_win_rate, history_trade_count = evaluate_history_candidate_metrics(
        trade_count,
        win_count,
        total_r_sum,
        win_r_sum,
        loss_r_sum,
        params,
    )
    asset_growth_pct = (
        pnl_sum / float(params.initial_capital) * 100.0
        if trade_count > 0 and float(params.initial_capital) > 0 else 0.0
    )
    return is_candidate, expected_value, history_win_rate, history_trade_count, asset_growth_pct


def _evaluate_pit_stats_at_cutoff(stats_index, cutoff, params):
    return _evaluate_pit_sufficient_stats(_pit_sufficient_stats_at_cutoff(stats_index, cutoff), params)


def get_pit_stats_from_index(stats_index, current_date, params, *, cursor_state=None, ticker=None):
    neutral_metrics = stats_index.get(_NEUTRAL_CANDIDATE_METRICS_KEY)
    if neutral_metrics is not None:
        # Empty-history optimization skips date/index work, but policy remains a
        # property of this call. A caller may use another Params object or update
        # thresholds on the same one while reusing the prepared index.
        return _evaluate_pit_stats_at_cutoff(stats_index, 0, params)

    exit_dates = stats_index['exit_dates']
    if cursor_state is None or ticker is None:
        cutoff = bisect.bisect_left(exit_dates, current_date)
        return _evaluate_pit_stats_at_cutoff(stats_index, cutoff, params)

    stats_index_id = id(stats_index)
    state = cursor_state.get(ticker)
    state_matches_index = (
        isinstance(state, dict)
        and state.get('stats_index') is stats_index
    )
    if (
        state_matches_index
        and state.get('last_date') is not None
        and current_date >= state.get('last_date')
    ):
        cutoff = bisect.bisect_left(exit_dates, current_date, int(state.get('cutoff', 0)))
    else:
        cutoff = bisect.bisect_left(exit_dates, current_date)

    sufficient_stats_cache = state.get('sufficient_stats_cache') if state_matches_index else None
    if not isinstance(sufficient_stats_cache, dict):
        sufficient_stats_cache = {}

    cutoff_key = int(cutoff)
    sufficient_stats = sufficient_stats_cache.get(cutoff_key)
    if sufficient_stats is None:
        sufficient_stats = _pit_sufficient_stats_at_cutoff(stats_index, cutoff_key)
        sufficient_stats_cache[cutoff_key] = sufficient_stats

    cursor_state[ticker] = {
        'stats_index_id': stats_index_id,
        'stats_index': stats_index,
        'last_date': current_date,
        'cutoff': cutoff_key,
        'sufficient_stats_cache': sufficient_stats_cache,
    }
    return _evaluate_pit_sufficient_stats(sufficient_stats, params)


def is_extended_entry_type(entry_type):
    return str(entry_type or "") in {"extended", "reentry"}
