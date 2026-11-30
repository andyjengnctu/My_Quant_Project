import weakref

import numpy as np
import pandas as pd

from core.market_data_premarket_policy import (
    MarketEvidenceBlocked, get_premarket_evidence_context,
    require_premarket_eligibility, require_session_outcome, require_completed_prefix_gaps,
)

from core.training_performance import is_optimizer_native_hotpath_kernels_enabled

from core.native_optimizer_hotpath import (
    scan_position_span as _native_scan_position_span,
    scan_reentry_watch_span as _native_scan_reentry_watch_span,
)

_NATIVE_POSITION_SCAN_ENABLED = bool(
    _native_scan_position_span is not None and is_optimizer_native_hotpath_kernels_enabled()
)
_NATIVE_REENTRY_SCAN_ENABLED = bool(
    _native_scan_reentry_watch_span is not None and is_optimizer_native_hotpath_kernels_enabled()
)

# AI註: Optimizer runtime index caches must remain process-local.  Storing long
# Timestamp tuples / numpy arrays in DataFrame.attrs makes pandas propagate and
# compare that payload on normal DataFrame/Series operations (especially costly
# under pandas 3.x) and also serializes it into formal shared-prep-cache pickles.
# Key by index identity and let weakref cleanup prevent stale/id-reuse entries.
_BACKTEST_INDEX_RUNTIME_CACHE = {}


def _get_backtest_index_runtime_state(df, *, need_month_end: bool = False):
    index = df.index
    cache_key = id(index)
    cached = _BACKTEST_INDEX_RUNTIME_CACHE.get(cache_key)
    if cached is None or cached[0]() is not index:
        dates = tuple(index.tolist())

        def _cleanup(_ref, key=cache_key):
            _BACKTEST_INDEX_RUNTIME_CACHE.pop(key, None)

        cached = [weakref.ref(index, _cleanup), dates, None]
        _BACKTEST_INDEX_RUNTIME_CACHE[cache_key] = cached

    dates = cached[1]
    month_end_exclusive = cached[2]
    if need_month_end and (month_end_exclusive is None or len(month_end_exclusive) != len(dates)):
        month_end_exclusive = np.empty(len(dates), dtype=np.int32)
        start = 0
        while start < len(dates):
            current_key = (int(dates[start].year), int(dates[start].month))
            end = start + 1
            while end < len(dates) and (int(dates[end].year), int(dates[end].month)) == current_key:
                end += 1
            month_end_exclusive[start:end] = end
            start = end
        cached[2] = month_end_exclusive
    return dates, month_end_exclusive

from core.backtest_finalize import build_backtest_stats, finalize_open_position_at_end
from core.breakout_reentry import create_breakout_reentry_signal_state, create_breakout_reentry_watch_state
from core.capital_policy import resolve_scanner_live_capital, resolve_single_backtest_sizing_capital
from core.exact_accounting import build_sell_ledger_from_price, calc_ratio_from_milli, milli_to_money, money_to_milli, price_to_milli
from core.fee_rebate import (
    accrue_fee_rebate,
    create_fee_rebate_state,
    get_fee_rebate_receivable_milli,
    settle_fee_rebate,
)
from core.strategy_params import V16StrategyParams
from core.position_step import SETTLEMENT_BASIS_BROKER_CASH, execute_bar_step
from core.price_utils import adjust_long_sell_fill_price
from core.signal_utils import generate_signals, unpack_precomputed_signals
from core.trade_plans import (
    build_extended_entry_plan_from_signal,
    build_normal_entry_plan,
    create_signal_tracking_state,
    execute_pre_market_entry_plan,
    resolve_extended_signal_order_limit,
    should_clear_extended_signal,
)


def _empty_pit_stats_index():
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


def _create_pit_stats_builder():
    return {
        'exit_dates': [],
        'trade_r_mult': [],
        'cum_trade_count': [],
        'cum_win_count': [],
        'cum_win_r_sum': [],
        'cum_loss_r_sum': [],
        'cum_total_r_sum': [],
        'cum_pnl_sum': [],
        '_trade_count': 0,
        '_win_count': 0,
        '_win_r_sum': 0.0,
        '_loss_r_sum': 0.0,
        '_total_r_sum': 0.0,
        '_pnl_sum': 0.0,
    }


def _append_pit_trade(builder, *, exit_date, pnl, r_mult):
    if builder is None:
        return

    builder['_trade_count'] += 1
    builder['_total_r_sum'] += float(r_mult)
    builder['_pnl_sum'] += float(pnl)
    if float(pnl) > 0.0:
        builder['_win_count'] += 1
        builder['_win_r_sum'] += float(r_mult)
    else:
        builder['_loss_r_sum'] += float(r_mult)

    builder['exit_dates'].append(exit_date)
    builder['trade_r_mult'].append(float(r_mult))
    builder['cum_trade_count'].append(builder['_trade_count'])
    builder['cum_win_count'].append(builder['_win_count'])
    builder['cum_win_r_sum'].append(builder['_win_r_sum'])
    builder['cum_loss_r_sum'].append(builder['_loss_r_sum'])
    builder['cum_total_r_sum'].append(builder['_total_r_sum'])
    builder['cum_pnl_sum'].append(builder['_pnl_sum'])


def _finalize_pit_stats_index(builder):
    if builder is None:
        return None
    if not builder['exit_dates']:
        return _empty_pit_stats_index()
    return {
        'exit_dates': list(builder['exit_dates']),
        'trade_r_mult': np.array(builder['trade_r_mult'], dtype=np.float64),
        'cum_trade_count': np.array(builder['cum_trade_count'], dtype=np.int32),
        'cum_win_count': np.array(builder['cum_win_count'], dtype=np.int32),
        'cum_win_r_sum': np.array(builder['cum_win_r_sum'], dtype=np.float64),
        'cum_loss_r_sum': np.array(builder['cum_loss_r_sum'], dtype=np.float64),
        'cum_total_r_sum': np.array(builder['cum_total_r_sum'], dtype=np.float64),
        'cum_pnl_sum': np.array(builder['cum_pnl_sum'], dtype=np.float64),
    }


def _optimizer_limit_reachable_for_entry_day(t_low, t_open, t_volume, limit_price):
    """Cheap no-fill guard for optimizer PIT mode.

    The formal entry function remains the single source of truth for fills.
    This guard only skips building full entry plans on days that cannot fill
    because required bar fields are invalid or the day low never reaches the
    plan limit. It is used only when collect_stats=False, so scanner/display
    miss-buy accounting stays on the original full path.
    """
    if np.isnan(t_low) or np.isnan(t_open) or np.isnan(t_volume) or np.isnan(limit_price):
        return False
    if float(t_volume) <= 0.0:
        return False
    return price_to_milli(t_low) <= price_to_milli(limit_price)


def _optimizer_extended_entry_limit(active_extended_signal):
    if active_extended_signal is None:
        return np.nan
    shadow_position = active_extended_signal.get("shadow_position")
    if shadow_position is not None and int(shadow_position.get("qty", 0) or 0) > 0:
        if shadow_position.get("pending_exit_action") is not None:
            return np.nan
    return resolve_extended_signal_order_limit(active_extended_signal)


def run_v16_backtest(df, params=None, return_logs=False, precomputed_signals=None, ticker=None, collect_stats=True, return_pit_stats_index=False, include_tracking_evidence=False, trading_calendar=None, premarket_evidence_context=None, evaluation_end_date=None):
    if params is None:
        params = V16StrategyParams()

    resolved_ticker = ticker or df.attrs.get('ticker')
    resolved_security_profile = df.attrs.get('security_profile')

    H = df['High'].to_numpy(dtype=np.float64, copy=False)
    L = df['Low'].to_numpy(dtype=np.float64, copy=False)
    C = df['Close'].to_numpy(dtype=np.float64, copy=False)
    O = df['Open'].to_numpy(dtype=np.float64, copy=False)
    V = df['Volume'].to_numpy(dtype=np.float64, copy=False)
    # AI註: immutable raw-cache DataFrames are reused across optimizer trials,
    # but runtime caches must not live in DataFrame.attrs because attrs propagate
    # into pandas objects and formal shared-cache pickles.
    Dates, _runtime_month_end_unused = _get_backtest_index_runtime_state(df)

    if precomputed_signals is None:
        ATR_main, buyCondition, sellCondition, buy_limits = generate_signals(df, params, ticker=resolved_ticker)
    else:
        ATR_main, buyCondition, sellCondition, buy_limits = unpack_precomputed_signals(precomputed_signals)

    native_sell_flags = None
    native_buy_flags = None
    native_month_end_exclusive = None
    if (
        not collect_stats
        and not return_logs
        and (_NATIVE_POSITION_SCAN_ENABLED or _NATIVE_REENTRY_SCAN_ENABLED)
    ):
        candidate_atr = np.asarray(ATR_main, dtype=np.float64)
        if candidate_atr.flags.c_contiguous:
            ATR_main = candidate_atr
            if _NATIVE_POSITION_SCAN_ENABLED:
                candidate_sell_flags = np.asarray(sellCondition, dtype=np.bool_)
                if (
                    H.flags.c_contiguous
                    and L.flags.c_contiguous
                    and candidate_sell_flags.flags.c_contiguous
                ):
                    native_sell_flags = candidate_sell_flags
                    _runtime_dates, native_month_end_exclusive = _get_backtest_index_runtime_state(
                        df,
                        need_month_end=True,
                    )
            if _NATIVE_REENTRY_SCAN_ENABLED and C.flags.c_contiguous:
                candidate_buy_flags = np.asarray(buyCondition, dtype=np.bool_)
                if candidate_buy_flags.flags.c_contiguous:
                    native_buy_flags = candidate_buy_flags

    position = {'qty': 0}
    active_extended_signal = None
    active_reentry_watchlist = {}
    scanner_extended_signal = None
    pit_stats_builder = _create_pit_stats_builder() if return_pit_stats_index else None
    currentCapital_milli = money_to_milli(params.initial_capital)
    fee_rebate_state = create_fee_rebate_state()
    rebate_month_key = None
    tradeCount, fullWins, missedBuyCount, missedSellCount = 0, 0, 0, 0
    totalProfit_milli, totalLoss_milli = 0, 0
    peakCapital_milli, maxDrawdownPct = currentCapital_milli, 0.0
    total_r_multiple, total_r_win, total_r_loss, total_bars_held = 0.0, 0.0, 0.0, 0
    trade_logs = []
    currentEquity_milli = currentCapital_milli
    collect_stats = bool(collect_stats)
    optimizer_setup_entry_positions = None
    optimizer_setup_entry_cursor = 0
    if not collect_stats:
        valid_setup_mask = np.asarray(buyCondition[:-1], dtype=bool) & ~np.isnan(np.asarray(ATR_main[:-1], dtype=np.float64))
        optimizer_setup_entry_positions = np.flatnonzero(valid_setup_mask) + 1

    if len(C) == 0:
        stats_dict = build_backtest_stats(
            params=params,
            ticker=resolved_ticker,
            current_capital=milli_to_money(currentCapital_milli),
            current_equity=milli_to_money(currentEquity_milli),
            max_drawdown_pct=maxDrawdownPct,
            trade_count=tradeCount,
            full_wins=fullWins,
            total_profit=0.0,
            total_loss=0.0,
            total_r_multiple=total_r_multiple,
            total_r_win=total_r_win,
            total_r_loss=total_r_loss,
            missed_buy_count=missedBuyCount,
            missed_sell_count=missedSellCount,
            buy_condition_last=False,
            atr_last=float('nan'),
            close_last=float('nan'),
            buy_limit_last=None,
            low_last=float('nan'),
            had_open_position_at_end=False,
            active_extended_signal=None,
            end_position_qty=0,
            avg_bars_held=0,
            final_date=None,
            security_profile=resolved_security_profile,
            include_tracking_evidence=include_tracking_evidence,
        )
        stats_dict['is_candidate'] = False
        if return_pit_stats_index:
            pit_stats_index = _empty_pit_stats_index()
            if return_logs:
                return (stats_dict if collect_stats else None), trade_logs, pit_stats_index
            return (stats_dict if collect_stats else None), pit_stats_index
        if return_logs:
            return (stats_dict if collect_stats else None), trade_logs
        return stats_dict if collect_stats else None

    # AI註: Execution sessions come from the canonical calendar. Original
    # quote/indicator arrays are never expanded, forward-filled or recomputed.
    raw_calendar = trading_calendar if trading_calendar is not None else df.attrs.get('exchange_calendar')
    if raw_calendar is None:
        from core.portfolio_market_context import current_market_context
        raw_calendar, _calendar_positions, context_evidence = current_market_context()
        if premarket_evidence_context is None:
            premarket_evidence_context = context_evidence
    calendar = pd.DatetimeIndex(raw_calendar).normalize()
    if calendar.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise MarketEvidenceBlocked('Standalone backtest requires a verified ordered market calendar')
    quote_dates = tuple(Dates)
    quote_index = pd.DatetimeIndex(quote_dates).normalize()
    if (calendar.get_indexer(quote_index) < 0).any():
        raise MarketEvidenceBlocked('Standalone quote history exceeds verified calendar coverage')
    # AI註: A calendar can include future sessions beyond frozen DATA_END.
    # Preserve the original standalone observation end unless its caller
    # explicitly declares a required terminal session.
    declared_end = evaluation_end_date if evaluation_end_date is not None else df.attrs.get('execution_evaluation_end')
    evaluation_end = quote_index[-1] if declared_end is None else pd.Timestamp(declared_end).normalize()
    if evaluation_end < quote_index[0] or evaluation_end not in calendar:
        raise MarketEvidenceBlocked('Standalone evaluation end is outside the verified market calendar')
    Dates = tuple(calendar[(calendar >= quote_index[0]) & (calendar <= evaluation_end)])
    terminal_data_pos = int(quote_index.searchsorted(evaluation_end, side='right')) - 1
    quote_positions = quote_index.get_indexer(pd.DatetimeIndex(Dates))
    completed_positions = quote_index.searchsorted(pd.DatetimeIndex(Dates), side='left') - 1
    evidence = get_premarket_evidence_context(df, premarket_evidence_context)
    # AI註: Native spans remain legal only on a fully aligned positive-volume
    # quote history without an exceptional session receipt; otherwise the same
    # canonical Python lifecycle handles each necessary session explicitly.
    payload = evidence.to_payload()
    native_complete = (tuple(quote_index) == Dates and not payload.get('announcements')
                       and not payload.get('outcomes') and np.all(np.isfinite(V)) and np.all(V > 0)
                       and np.all(np.isfinite(O)) and np.all(np.isfinite(H))
                       and np.all(np.isfinite(L)) and np.all(np.isfinite(C))
                       and np.all(L > 0) and np.all(H >= np.maximum(O, C))
                       and np.all(L <= np.minimum(O, C)))
    if not native_complete:
        native_sell_flags = native_buy_flags = native_month_end_exclusive = None
    if not collect_stats:
        valid_setup_mask = np.asarray(buyCondition, dtype=bool) & np.isfinite(np.asarray(ATR_main, dtype=np.float64))
        setup_market_positions = pd.DatetimeIndex(Dates).get_indexer(quote_index[valid_setup_mask])
        setup_market_positions = setup_market_positions[setup_market_positions >= 0] + 1
        optimizer_setup_entry_positions = setup_market_positions[setup_market_positions < len(Dates)]

    j = 1
    while j < len(Dates):
        current_date = Dates[j]
        quote_pos = int(quote_positions[j])
        completed_pos = int(completed_positions[j])
        information_date = quote_dates[completed_pos]
        exact_information_bar = information_date == Dates[j - 1]
        y_atr, y_sell, y_close, y_high = (ATR_main[completed_pos], sellCondition[completed_pos],
                                        C[completed_pos], H[completed_pos])
        y_setup = bool(buyCondition[completed_pos]) and exact_information_bar
        y_limit = buy_limits[completed_pos]
        t_open, t_high, t_low, t_close, t_volume = (
            (O[quote_pos], H[quote_pos], L[quote_pos], C[quote_pos], V[quote_pos])
            if quote_pos >= 0 else (None, None, None, None, None)
        )
        outcome = None
        unavailable_reason = None
        current_rebate_month_key = (int(current_date.year), int(current_date.month))
        if rebate_month_key is None:
            rebate_month_key = current_rebate_month_key
        elif current_rebate_month_key != rebate_month_key:
            currentCapital_milli += settle_fee_rebate(fee_rebate_state)
            rebate_month_key = current_rebate_month_key

        if np.isnan(y_atr):
            if collect_stats:
                currentEquity_milli = currentCapital_milli + get_fee_rebate_receivable_milli(fee_rebate_state)
                peakCapital_milli = max(peakCapital_milli, currentEquity_milli)
                currentDrawdownPct = ((peakCapital_milli - currentEquity_milli) / peakCapital_milli) * 100 if peakCapital_milli > 0 else 0.0
                maxDrawdownPct = max(maxDrawdownPct, currentDrawdownPct)
            j += 1
            continue

        pos_start_of_current_bar = position['qty']
        if not exact_information_bar and (pos_start_of_current_bar > 0 or active_extended_signal is not None
                                          or active_reentry_watchlist or scanner_extended_signal is not None):
            require_completed_prefix_gaps(
                stock_id=resolved_ticker, frame=df, information_date=information_date,
                execution_date=current_date, trading_dates=calendar, context=evidence,
            )
        if (
            not collect_stats
            and pos_start_of_current_bar == 0
            and active_extended_signal is None
            and not active_reentry_watchlist
            and not bool(y_setup)
        ):
            if optimizer_setup_entry_positions is not None:
                while (
                    optimizer_setup_entry_cursor < len(optimizer_setup_entry_positions)
                    and int(optimizer_setup_entry_positions[optimizer_setup_entry_cursor]) <= j
                ):
                    optimizer_setup_entry_cursor += 1
                if optimizer_setup_entry_cursor < len(optimizer_setup_entry_positions):
                    j = int(optimizer_setup_entry_positions[optimizer_setup_entry_cursor])
                    continue
            break

        if pos_start_of_current_bar > 0:
            outcome = require_session_outcome(
                stock_id=resolved_ticker, session=current_date, frame=df, context=evidence,
            )
            if outcome.quote_position is None:
                unavailable_reason = outcome.reason
            if collect_stats and quote_pos >= 0:
                total_bars_held += 1

            # AI註: Optimizer no-log PIT mode can batch consecutive active-position
            # bars in native C.  The kernel never executes a sell: it stops before
            # the first indicator/STOP/TP/boundary bar, so canonical Python still
            # owns every actual transition and exact-accounting side effect.
            if (
                native_sell_flags is not None
                and native_month_end_exclusive is not None
                and position.get("pending_exit_action") is None
            ):
                security_profile = position.get("security_profile")
                tick_profile = security_profile.get("tick_profile") if isinstance(security_profile, dict) else None
                if tick_profile in {"stock_six_tier", "fund_two_tier"}:
                    span_end = int(native_month_end_exclusive[j])
                    native_result = _native_scan_position_span(
                        H,
                        L,
                        ATR_main,
                        native_sell_flags,
                        int(j),
                        int(span_end),
                        int(position.get("highest_high_since_entry_milli", position["entry_fill_price_milli"])),
                        int(position["initial_stop_milli"]),
                        int(position.get("trailing_stop_milli", 0)),
                        int(position["tp_half_milli"]),
                        int(position["qty"]),
                        bool(position.get("sold_half", False)),
                        float(params.atr_times_trail),
                        float(params.tp_percent),
                        tick_profile == "fund_two_tier",
                    )
                    next_j, highest_high_milli, trailing_stop_milli, sl_milli = native_result
                    if int(next_j) > j:
                        position["highest_high_since_entry_milli"] = int(highest_high_milli)
                        position["trailing_stop_milli"] = int(trailing_stop_milli)
                        position["sl_milli"] = int(sl_milli)
                        j = int(next_j)
                        continue

            position, freed_cash_milli, _pnl_realized_milli, events = execute_bar_step(
                position,
                y_atr,
                y_sell,
                y_close,
                t_open,
                t_high,
                t_low,
                t_close,
                t_volume,
                params,
                current_date=current_date,
                y_high=y_high,
                return_milli=True,
                record_exec_contexts=return_logs,
                sync_display_fields=collect_stats or return_logs,
                fee_rebate_state=fee_rebate_state,
                settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
                execution_unavailable_reason=unavailable_reason,
            )
            currentCapital_milli += freed_cash_milli
            if 'STOP' in events or 'IND_SELL' in events:
                total_pnl_milli = int(position.get('realized_pnl_milli', 0) or 0)
                total_pnl = position['realized_pnl'] if (collect_stats or return_logs) else milli_to_money(total_pnl_milli)
                trade_r_mult = calc_ratio_from_milli(position['realized_pnl_milli'], position.get('initial_risk_total_milli', 0))
                if collect_stats:
                    total_r_multiple += trade_r_mult
                    tradeCount += 1
                if return_logs:
                    terminal_event = 'STOP' if 'STOP' in events else 'IND_SELL'
                    terminal_context = next(
                        (
                            context
                            for context in reversed(position.get('_last_exec_contexts', []))
                            if str(context.get('event')) == terminal_event
                        ),
                        None,
                    )
                    trade_logs.append(
                        {
                            'signal_date': position.get('signal_date'),
                            'entry_date': position.get('entry_trade_date'),
                            'entry_price': position.get('entry_fill_price'),
                            'entry_type': position.get('entry_type'),
                            'exit_date': current_date,
                            'exit_price': None if terminal_context is None else terminal_context.get('exec_price'),
                            'exit_reason': terminal_event,
                            'pnl': total_pnl,
                            'r_mult': trade_r_mult,
                        }
                    )
                if pit_stats_builder is not None:
                    _append_pit_trade(pit_stats_builder, exit_date=current_date, pnl=total_pnl, r_mult=trade_r_mult)
                if 'STOP' in events:
                    watch_state = create_breakout_reentry_watch_state(
                        position,
                        exit_date=current_date,
                        params=params,
                        exit_atr=y_atr,
                        exit_qty=pos_start_of_current_bar,
                    )
                    if watch_state is not None:
                        active_reentry_watchlist[resolved_ticker] = watch_state
                if collect_stats:
                    if position['realized_pnl_milli'] > 0:
                        fullWins += 1
                        totalProfit_milli += position['realized_pnl_milli']
                        total_r_win += trade_r_mult
                    else:
                        totalLoss_milli += abs(position['realized_pnl_milli'])
                        total_r_loss += abs(trade_r_mult)
            elif 'MISSED_SELL' in events and collect_stats:
                missedSellCount += 1

        if pos_start_of_current_bar == 0 and active_extended_signal is None and active_reentry_watchlist:
            state = active_reentry_watchlist.get(resolved_ticker)
            if isinstance(state, dict):
                last_checked_date = information_date
                last_checked_key = last_checked_date.strftime('%Y-%m-%d') if hasattr(last_checked_date, 'strftime') else str(last_checked_date)

                # AI註: Optimizer no-log mode can skip failed re-entry-watch checks
                # in native C.  The scanner stops before any normal setup or
                # valid reclaim trigger, so Python still owns signal creation,
                # setup precedence, price rounding and every executable action.
                if native_buy_flags is not None and state.get('last_checked_date') != last_checked_key:
                    bars_checked_before = int(state.get('bars_checked', 0) or 0)
                    window_bars = int(state.get('window_bars', 0) or 0)
                    confirm_price = state.get('confirm_price')
                    try:
                        confirm_price_value = float(confirm_price)
                    except (TypeError, ValueError):
                        confirm_price_value = float('nan')
                    if window_bars > bars_checked_before and np.isfinite(confirm_price_value) and confirm_price_value > 0.0:
                        next_j, consumed_checks, expired = _native_scan_reentry_watch_span(
                            C,
                            ATR_main,
                            native_buy_flags,
                            int(j),
                            int(len(C)),
                            int(bars_checked_before),
                            int(window_bars),
                            float(confirm_price_value),
                        )
                        consumed_checks = int(consumed_checks)
                        next_j = int(next_j)
                        if consumed_checks > 0:
                            state['bars_checked'] = bars_checked_before + consumed_checks
                            consumed_last_date = Dates[j + consumed_checks - 2]
                            state['last_checked_date'] = (
                                consumed_last_date.strftime('%Y-%m-%d')
                                if hasattr(consumed_last_date, 'strftime')
                                else str(consumed_last_date)
                            )
                        if bool(expired):
                            active_reentry_watchlist.pop(resolved_ticker, None)
                            if next_j > j:
                                j = next_j
                                continue
                        elif next_j > j:
                            j = next_j
                            continue

                if resolved_ticker in active_reentry_watchlist:
                    last_checked_date = information_date
                    last_checked_key = last_checked_date.strftime('%Y-%m-%d') if hasattr(last_checked_date, 'strftime') else str(last_checked_date)
                    if state.get('last_checked_date') != last_checked_key:
                        state['last_checked_date'] = last_checked_key
                        state['bars_checked'] = int(state.get('bars_checked', 0) or 0) + 1
                        active_reentry_signal = create_breakout_reentry_signal_state(
                            state,
                            close_price=y_close,
                            atr=y_atr,
                            params=params,
                            ticker=resolved_ticker,
                            security_profile=resolved_security_profile,
                            signal_date=information_date,
                        )
                        if active_reentry_signal is not None:
                            active_extended_signal = active_reentry_signal
                            active_reentry_watchlist.pop(resolved_ticker, None)
                        elif int(state.get('bars_checked', 0) or 0) >= int(state.get('window_bars', 0) or 0):
                            active_reentry_watchlist.pop(resolved_ticker, None)
                    elif int(state.get('bars_checked', 0) or 0) >= int(state.get('window_bars', 0) or 0):
                        active_reentry_watchlist.pop(resolved_ticker, None)
            else:
                active_reentry_watchlist.pop(resolved_ticker, None)

        isSetup_prev = bool(y_setup) and (pos_start_of_current_bar == 0)
        admission = False
        if pos_start_of_current_bar == 0 and (isSetup_prev or active_extended_signal is not None):
            admission = require_premarket_eligibility(
                stock_id=resolved_ticker, information_date=Dates[j - 1],
                execution_date=current_date, trading_dates=calendar, context=evidence,
                original_etf_allowed=True,
            )
        buyTriggered = False
        sizing_cap = None

        if isSetup_prev:
            sizing_cap = resolve_single_backtest_sizing_capital(params, milli_to_money(currentCapital_milli))
            signal_state = create_signal_tracking_state(
                y_limit,
                y_atr,
                params,
                ticker=resolved_ticker,
                security_profile=resolved_security_profile,
                signal_date=information_date,
            )
            if signal_state is not None:
                active_extended_signal = signal_state
                active_reentry_watchlist.pop(resolved_ticker, None)
                if collect_stats:
                    scanner_extended_signal = create_signal_tracking_state(
                        y_limit,
                        y_atr,
                        params,
                        ticker=resolved_ticker,
                        security_profile=resolved_security_profile,
                        signal_date=information_date,
                    )

            entry_plan = None
            if admission:
                entry_plan = build_normal_entry_plan(
                    y_limit,
                    y_atr,
                    sizing_cap,
                    params,
                    ticker=resolved_ticker,
                    security_profile=resolved_security_profile,
                    trade_date=current_date,
                )
            if outcome is None and (entry_plan is not None or active_extended_signal is not None or scanner_extended_signal is not None):
                outcome = require_session_outcome(
                    stock_id=resolved_ticker, session=current_date, frame=df, context=evidence,
                )
                if outcome.quote_position is None:
                    unavailable_reason = outcome.reason
            should_try_normal_entry = entry_plan is not None and unavailable_reason is None and (collect_stats or _optimizer_limit_reachable_for_entry_day(
                t_low, t_open, t_volume, y_limit
            ))
            if should_try_normal_entry:
                entry_result = execute_pre_market_entry_plan(
                    entry_plan=entry_plan,
                    t_open=t_open,
                    t_high=t_high,
                    t_low=t_low,
                    t_close=t_close,
                    t_volume=t_volume,
                    y_close=y_close,
                    params=params,
                    entry_type='normal',
                    ticker=resolved_ticker,
                    trade_date=current_date,
                )
                entry_filled = bool(entry_result['filled'])
                entry_count_as_missed_buy = bool(entry_result['count_as_missed_buy'])
            else:
                entry_filled = False
                entry_count_as_missed_buy = bool(entry_plan is not None and unavailable_reason is not None)
            if entry_filled:
                position = entry_result['position']
                position['signal_date'] = information_date
                currentCapital_milli -= position['cash_buy_total_milli']
                accrue_fee_rebate(fee_rebate_state, position['buy_fee_rebate_receivable_milli'])
                buyTriggered = True
                active_extended_signal = None
            elif entry_count_as_missed_buy and collect_stats:
                missedBuyCount += 1

        elif active_extended_signal is not None and pos_start_of_current_bar == 0:
            sizing_cap = resolve_single_backtest_sizing_capital(params, milli_to_money(currentCapital_milli))
            entry_plan = None
            if admission:
                entry_plan = build_extended_entry_plan_from_signal(
                    active_extended_signal,
                    sizing_cap,
                    params,
                    y_close=y_close,
                    ticker=resolved_ticker,
                    security_profile=active_extended_signal.get('security_profile'),
                    trade_date=current_date,
                )
            if outcome is None and (entry_plan is not None or active_extended_signal is not None or scanner_extended_signal is not None):
                outcome = require_session_outcome(
                    stock_id=resolved_ticker, session=current_date, frame=df, context=evidence,
                )
                if outcome.quote_position is None:
                    unavailable_reason = outcome.reason
            should_try_extended_entry = entry_plan is not None and unavailable_reason is None and (collect_stats or _optimizer_limit_reachable_for_entry_day(
                t_low, t_open, t_volume, _optimizer_extended_entry_limit(active_extended_signal)
            ))
            if should_try_extended_entry:
                entry_result = execute_pre_market_entry_plan(
                    entry_plan=entry_plan,
                    t_open=t_open,
                    t_high=t_high,
                    t_low=t_low,
                    t_close=t_close,
                    t_volume=t_volume,
                    y_close=y_close,
                    params=params,
                    entry_type=str(active_extended_signal.get('source') or 'extended'),
                    ticker=resolved_ticker,
                    trade_date=current_date,
                )
                entry_filled = bool(entry_result['filled'])
                entry_count_as_missed_buy = bool(entry_result['count_as_missed_buy'])
            else:
                entry_filled = False
                entry_count_as_missed_buy = bool(entry_plan is not None and unavailable_reason is not None)
            if entry_filled:
                position = entry_result['position']
                position['signal_date'] = active_extended_signal.get('signal_date')
                currentCapital_milli -= position['cash_buy_total_milli']
                accrue_fee_rebate(fee_rebate_state, position['buy_fee_rebate_receivable_milli'])
                buyTriggered = True
                active_extended_signal = None
            elif entry_count_as_missed_buy and collect_stats:
                missedBuyCount += 1

        if scanner_extended_signal is not None and outcome is None:
            outcome = require_session_outcome(
                stock_id=resolved_ticker, session=current_date, frame=df, context=evidence,
            )
            if outcome.quote_position is None:
                unavailable_reason = outcome.reason

        if not buyTriggered and position['qty'] == 0 and active_extended_signal is not None:
            if sizing_cap is None:
                sizing_cap = resolve_single_backtest_sizing_capital(params, milli_to_money(currentCapital_milli))
            if should_clear_extended_signal(
                active_extended_signal,
                t_low,
                t_high,
                t_open=t_open,
                t_close=t_close,
                t_volume=t_volume,
                y_close=y_close,
                y_high=y_high,
                y_atr=y_atr,
                y_ind_sell=y_sell,
                sizing_capital=sizing_cap,
                current_date=current_date,
                params=params,
                copy_shadow_position=collect_stats,
                execution_unavailable_reason=unavailable_reason,
            ):
                active_extended_signal = None

        if collect_stats and scanner_extended_signal is not None:
            scanner_sizing_cap = resolve_scanner_live_capital(params)
            should_clear_scanner_extended = should_clear_extended_signal(
                scanner_extended_signal,
                t_low,
                t_high,
                t_open=t_open,
                t_close=t_close,
                t_volume=t_volume,
                y_close=y_close,
                y_high=y_high,
                y_atr=y_atr,
                y_ind_sell=y_sell,
                sizing_capital=scanner_sizing_cap,
                current_date=current_date,
                params=params,
                execution_unavailable_reason=unavailable_reason,
            )
            if should_clear_scanner_extended:
                scanner_extended_signal = None

        if collect_stats:
            currentEquity_milli = currentCapital_milli + get_fee_rebate_receivable_milli(fee_rebate_state)
            if position['qty'] > 0:
                floating_exec_price = adjust_long_sell_fill_price(y_close if t_close is None else t_close, ticker=resolved_ticker)
                floating_sell_ledger = build_sell_ledger_from_price(
                    floating_exec_price,
                    position['qty'],
                    params,
                    ticker=position.get('ticker', resolved_ticker),
                    security_profile=position.get('security_profile'),
                    trade_date=current_date,
                )
                currentEquity_milli = (
                    currentCapital_milli
                    + get_fee_rebate_receivable_milli(fee_rebate_state)
                    + floating_sell_ledger['net_sell_total_milli']
                )

            peakCapital_milli = max(peakCapital_milli, currentEquity_milli)
            currentDrawdownPct = ((peakCapital_milli - currentEquity_milli) / peakCapital_milli) * 100 if peakCapital_milli > 0 else 0.0
            maxDrawdownPct = max(maxDrawdownPct, currentDrawdownPct)

        j += 1

    # AI註: Existing terminal Close accounting is preserved, including a legal
    # zero-volume Close. An absent terminal quote cannot be replaced by an old
    # Close or treated as an actual sale on a known suspended session.
    if position['qty'] > 0:
        terminal_outcome = require_session_outcome(
            stock_id=resolved_ticker, session=Dates[-1], frame=df, context=evidence,
        )
        if terminal_outcome.quote_position is None:
            raise MarketEvidenceBlocked('Standalone terminal accounting requires an exact-session Close')

    final_state = finalize_open_position_at_end(
        position=position,
        ticker=resolved_ticker,
        final_close=C[terminal_data_pos],
        final_date=Dates[-1],
        current_capital_milli=currentCapital_milli,
        current_equity_milli=currentEquity_milli,
        peak_capital_milli=peakCapital_milli,
        max_drawdown_pct=maxDrawdownPct,
        trade_count=tradeCount,
        full_wins=fullWins,
        total_profit_milli=totalProfit_milli,
        total_loss_milli=totalLoss_milli,
        total_r_multiple=total_r_multiple,
        total_r_win=total_r_win,
        total_r_loss=total_r_loss,
        trade_logs=trade_logs,
        return_logs=return_logs,
        params=params,
        collect_stats=collect_stats,
        fee_rebate_state=fee_rebate_state,
        settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
    )
    currentCapital_milli = final_state['current_capital_milli']
    currentEquity_milli = final_state['current_equity_milli']
    maxDrawdownPct = final_state['max_drawdown_pct']
    tradeCount = final_state['trade_count']
    fullWins = final_state['full_wins']
    totalProfit_milli = final_state['total_profit_milli']
    totalLoss_milli = final_state['total_loss_milli']
    total_r_multiple = final_state['total_r_multiple']
    total_r_win = final_state['total_r_win']
    total_r_loss = final_state['total_r_loss']
    had_open_position_at_end = final_state['had_open_position_at_end']
    end_position_qty = final_state['end_position_qty']
    trade_logs = final_state['trade_logs']
    if pit_stats_builder is not None and final_state.get('final_trade_exit_date') is not None:
        _append_pit_trade(
            pit_stats_builder,
            exit_date=final_state['final_trade_exit_date'],
            pnl=final_state['final_trade_pnl'],
            r_mult=final_state['final_trade_r_mult'],
        )
    pit_stats_index = _finalize_pit_stats_index(pit_stats_builder) if return_pit_stats_index else None

    if not collect_stats:
        if return_pit_stats_index:
            if return_logs:
                return None, trade_logs, pit_stats_index
            return None, pit_stats_index
        if return_logs:
            return None, trade_logs
        return None

    avg_bars_held = total_bars_held / tradeCount if tradeCount > 0 else 0
    stats_dict = build_backtest_stats(
        params=params,
        ticker=resolved_ticker,
        current_capital=milli_to_money(currentCapital_milli),
        current_equity=milli_to_money(currentEquity_milli),
        max_drawdown_pct=maxDrawdownPct,
        trade_count=tradeCount,
        full_wins=fullWins,
        total_profit=milli_to_money(totalProfit_milli),
        total_loss=milli_to_money(totalLoss_milli),
        total_r_multiple=total_r_multiple,
        total_r_win=total_r_win,
        total_r_loss=total_r_loss,
        missed_buy_count=missedBuyCount,
        missed_sell_count=missedSellCount,
        buy_condition_last=bool(buyCondition[terminal_data_pos]) and quote_dates[terminal_data_pos] == Dates[-1],
        atr_last=ATR_main[terminal_data_pos],
        close_last=C[terminal_data_pos],
        buy_limit_last=buy_limits[terminal_data_pos],
        low_last=L[terminal_data_pos],
        had_open_position_at_end=had_open_position_at_end,
        active_extended_signal=active_extended_signal,
        active_extended_signal_tbd=scanner_extended_signal,
        end_position_qty=end_position_qty,
        avg_bars_held=avg_bars_held,
        final_date=Dates[-1],
        security_profile=resolved_security_profile,
        include_tracking_evidence=include_tracking_evidence,
    )

    if return_pit_stats_index:
        if return_logs:
            return stats_dict, trade_logs, pit_stats_index
        return stats_dict, pit_stats_index
    if return_logs:
        return stats_dict, trade_logs
    return stats_dict
