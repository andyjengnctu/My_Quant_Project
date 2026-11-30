import numpy as np
import pandas as pd

from filters.breakout_quality import runtime as _breakout_quality_runtime_adapter

from core.backtest_core import run_v16_backtest
from core.breakout_reentry import create_breakout_reentry_signal_state
from core.capital_policy import resolve_single_backtest_sizing_capital
from core.entry_plans import build_normal_candidate_plan, build_normal_entry_plan
from core.extended_signals import build_extended_candidate_plan_from_signal
from core.history_filters import evaluate_history_candidate_metrics
from core.market_data_premarket_policy import (
    SessionPathEvidence, get_premarket_evidence_context, require_completed_prefix_gaps,
    require_premarket_eligibility, require_session_outcome,
)
from core.exact_accounting import (
    build_sell_ledger_from_price,
    calc_entry_total_cost,
    calc_total_from_average_price_milli,
    coerce_money_like_to_milli,
    milli_to_money,
    round_money_for_display,
)
from core.fee_rebate import create_fee_rebate_state, settle_fee_rebate
from core.portfolio_fast_data import build_trade_stats_index
from core.signal_utils import extract_precomputed_signals as _extract_precomputed_signals, generate_signals, unpack_precomputed_signals
from core.trade_lifecycle import (
    TRADE_LIFECYCLE_SIGNAL,
    build_prefill_lifecycle_timeline_from_plans,
    build_trade_lifecycle_row,
    record_lifecycle_row,
)
from services.trade_analysis.charting import (
    create_debug_chart_context,
    record_active_levels,
    record_shadow_active_levels,
    record_signal_annotation,
    resolve_chart_price_overlay_specs,
    resolve_position_tp_half_line,
    set_chart_status_box,
    set_chart_summary_box,
    set_chart_future_preview,
)
from services.trade_analysis.entry_flow import process_debug_entry_for_day
from services.trade_analysis.exit_flow import append_debug_forced_closeout, process_debug_position_step
from services.trade_analysis.history_snapshot import build_pit_history_snapshot
from services.trade_analysis.reporting import finalize_debug_analysis


# 保留 stable patch seam 供 synthetic contract / GUI coverage 路徑覆寫 PIT history snapshot。
_build_pit_history_snapshot = build_pit_history_snapshot





def _resolve_chart_tp_line(position):
    return resolve_position_tp_half_line(position)


def _apply_chart_future_preview_from_plan(chart_context, preview_plan):
    if chart_context is None or preview_plan is None:
        return False

    has_shadow_state = preview_plan.get('shadow_position_state') is not None
    stop_price = preview_plan.get('continuation_invalidation_barrier', np.nan) if has_shadow_state else np.nan
    tp_half_price = preview_plan.get('continuation_completion_barrier', np.nan) if has_shadow_state else np.nan
    limit_price = preview_plan['limit_price']
    entry_price = preview_plan.get('entry_ref_price', np.nan) if has_shadow_state else np.nan
    set_chart_future_preview(
        chart_context,
        stop_price=stop_price,
        tp_half_price=tp_half_price,
        limit_price=limit_price,
        entry_price=entry_price,
    )

    dates = chart_context.get('dates')
    if has_shadow_state and dates is not None and len(dates) > 0:
        record_shadow_active_levels(
            chart_context,
            current_date=chart_context.get('execution_preview_date', dates[-1]),
            stop_price=stop_price,
            tp_half_price=tp_half_price,
            limit_price=limit_price,
            entry_price=entry_price,
        )
    return True


def _record_buy_signal_annotation(*, chart_context, signal_date, signal_low, entry_plan, history_snapshot, params):
    if chart_context is None:
        return
    meta = dict(history_snapshot or {})
    current_capital = meta.get('current_capital')
    anchor_price = float(signal_low)
    detail_lines = []
    if current_capital is not None:
        detail_lines.append(f"資金: {float(current_capital):,.0f}")
    if entry_plan is None:
        detail_lines.append('本次資金不足，無法掛單')
    else:
        reserved_capital = calc_entry_total_cost(entry_plan['limit_price'], entry_plan['qty'], params)
        detail_lines.extend([
            f"股數: {int(entry_plan['qty']):,}",
            f"限價: {entry_plan['limit_price']:.2f}",
            f"預留: {reserved_capital:,.0f}",
        ])
        meta.update({
            'current_capital': None if current_capital is None else float(current_capital),
            'entry_price': float(entry_plan['limit_price']),
            'limit_price': float(entry_plan['limit_price']),
            'reserved_capital': float(reserved_capital),
            'qty': int(entry_plan['qty']),
        })
        chart_context.setdefault("strategy_prefill_plans", []).append({
            "signal_date": signal_date,
            "information_date": signal_date,
            "limit_price": entry_plan.get("limit_price"),
            "stop_price": entry_plan.get("init_sl"),
            "init_trail": entry_plan.get("init_trail"),
            "tp_price": entry_plan.get("target_price"),
            "entry_atr": entry_plan.get("entry_atr"),
            "planned_qty": entry_plan.get("qty"),
            "reserved_capital": float(reserved_capital),
            "ticker": entry_plan.get("ticker"),
            "security_profile": entry_plan.get("security_profile"),
            "entry_type": "normal",
            "source": "research_signal_plan",
        })
    record_signal_annotation(
        chart_context,
        current_date=signal_date,
        signal_type='buy',
        anchor_price=anchor_price,
        title='買訊',
        detail_lines=detail_lines,
        meta=meta,
    )
    lifecycle_store = chart_context.setdefault("strategy_lifecycle_by_date", {})
    record_lifecycle_row(
        lifecycle_store,
        signal_date,
        build_trade_lifecycle_row(
            TRADE_LIFECYCLE_SIGNAL,
            source="research_buy_signal",
            signal_date=signal_date,
            information_date=signal_date,
            entry_type="normal",
            limit_price=(None if entry_plan is None else entry_plan.get("limit_price")),
            stop_price=(None if entry_plan is None else entry_plan.get("init_sl")),
            tp_price=(None if entry_plan is None else entry_plan.get("target_price")),
            reserved_capital=(None if entry_plan is None else calc_entry_total_cost(entry_plan['limit_price'], entry_plan['qty'], params)),
            planned_qty=(None if entry_plan is None else entry_plan.get("qty")),
            remaining_order_qty=(None if entry_plan is None else entry_plan.get("qty")),
        ),
    )


def _finalize_strategy_prefill_lifecycle(chart_context, *, dates, o, h, l, c, v, atr_main, sell_condition, params, session_frame=None, session_evidence=None):
    if chart_context is None:
        return
    plans = [dict(row) for row in list(chart_context.get("strategy_prefill_plans") or []) if isinstance(row, dict)]
    chart_context["strategy_prefill_lifecycle_by_index"] = build_prefill_lifecycle_timeline_from_plans(
        date_labels=list(dates),
        open_values=o,
        high_values=h,
        low_values=l,
        close_values=c,
        volume_values=v,
        atr_values=atr_main,
        sell_signals=sell_condition,
        plans=plans,
        params=params,
        session_frame=session_frame,
        session_evidence=session_evidence,
    )


def _resolve_sell_signal_profit_pct(position, signal_close, params, signal_date=None):
    remaining_qty = int(position.get('qty', 0) or 0)
    if remaining_qty <= 0:
        return 0.0

    full_entry_total_milli = int(position.get('net_buy_total_milli', 0) or 0)
    if full_entry_total_milli <= 0:
        display_entry_capital = float(position.get('entry_capital_total', 0.0) or 0.0)
        if display_entry_capital > 0:
            full_entry_total_milli = coerce_money_like_to_milli(round_money_for_display(display_entry_capital))

    if full_entry_total_milli <= 0:
        entry_price = float(position.get('entry', signal_close) or signal_close or 0.0)
        initial_qty = int(position.get('initial_qty', remaining_qty) or remaining_qty or 0)
        if entry_price <= 0 or initial_qty <= 0:
            return 0.0
        full_entry_total_milli = calc_total_from_average_price_milli(entry_price, initial_qty)

    if full_entry_total_milli <= 0:
        return 0.0

    realized_pnl_milli = int(position.get('realized_pnl_milli', 0) or 0)
    remaining_cost_basis_milli = int(position.get('remaining_cost_basis_milli', 0) or 0)
    if remaining_cost_basis_milli > 0:
        signal_sell_ledger = build_sell_ledger_from_price(
            signal_close,
            remaining_qty,
            params,
            ticker=position.get('ticker'),
            security_profile=position.get('security_profile'),
            trade_date=signal_date,
        )
        floating_pnl_milli = signal_sell_ledger['net_sell_total_milli'] - remaining_cost_basis_milli
        total_trade_pnl_milli = realized_pnl_milli + floating_pnl_milli
        return float(total_trade_pnl_milli * 100.0 / full_entry_total_milli)

    signal_sell_ledger = build_sell_ledger_from_price(
        signal_close,
        remaining_qty,
        params,
        ticker=position.get('ticker'),
        security_profile=position.get('security_profile'),
        trade_date=signal_date,
    )
    signal_trade_pnl_milli = signal_sell_ledger['net_sell_total_milli'] - full_entry_total_milli
    return float(signal_trade_pnl_milli * 100.0 / full_entry_total_milli)


def _record_sell_signal_annotation(*, chart_context, signal_date, signal_low, signal_close, position, history_snapshot, params):
    if chart_context is None or position.get('qty', 0) <= 0:
        return
    signal_trade_pct = _resolve_sell_signal_profit_pct(position, signal_close, params, signal_date=signal_date)
    snapshot = dict(history_snapshot or {})
    record_signal_annotation(
        chart_context,
        current_date=signal_date,
        signal_type='sell',
        anchor_price=signal_low,
        title='賣訊',
        detail_lines=[],
        meta={
            'current_capital': snapshot.get('current_capital'),
            'qty': int(position.get('qty', 0) or 0),
            'reference_price': float(signal_close),
            'profit_pct': float(signal_trade_pct),
            'max_drawdown': float(snapshot.get('max_drawdown', 0.0) or 0.0),
        },
    )


def _count_trade_type_split_from_trade_logs(trade_logs):
    normal_trade_count = 0
    extended_trade_count = 0
    reentry_trade_count = 0
    active_entry_type = None
    for row in trade_logs or []:
        action = str(row.get('動作', '') or '').strip()
        if action.startswith('買進'):
            if '重進' in action or 'Re-entry' in action:
                active_entry_type = 'reentry'
            elif '延續' in action:
                active_entry_type = 'extended'
            else:
                active_entry_type = 'normal'
            continue
        if action in {'停損殺出', '指標賣出', '期末強制結算'}:
            if active_entry_type == 'reentry':
                reentry_trade_count += 1
            elif active_entry_type == 'extended':
                extended_trade_count += 1
            else:
                normal_trade_count += 1
            active_entry_type = None
    return int(normal_trade_count), int(extended_trade_count), int(reentry_trade_count)


def _apply_chart_sidebars(*, chart_context, stats_dict, sell_condition, trade_logs=None):
    if chart_context is None or stats_dict is None:
        return
    trade_count = int(stats_dict.get('trade_count', 0) or 0)
    normal_trade_count, extended_trade_count, reentry_trade_count = _count_trade_type_split_from_trade_logs(trade_logs)
    if normal_trade_count + extended_trade_count + reentry_trade_count != trade_count:
        normal_trade_count = max(trade_count - extended_trade_count - reentry_trade_count, 0)
    summary_lines = [
        f"資產成長: {stats_dict.get('asset_growth', 0.0):.1f}%",
        f"交易次數: {trade_count} (正常: {normal_trade_count} | 延續: {extended_trade_count} | 重進: {reentry_trade_count})",
        f"錯失買點: {int(stats_dict.get('missed_buys', 0) or 0)}次",
        f"單筆報酬: {stats_dict.get('score', 0.0):.2f}%",
        '',
        f"勝率: {stats_dict.get('win_rate', 0.0):.2f}%",
        f"風報比: {stats_dict.get('payoff_ratio', 0.0):.2f}",
        f"期望值: {stats_dict.get('expected_value', 0.0):.2f} R",
        f"最大回撤: {stats_dict.get('max_drawdown', 0.0):.2f}%",
    ]
    set_chart_summary_box(chart_context, summary_lines=summary_lines)
    has_raw_buy_signal = bool(stats_dict.get('is_setup_today')) or stats_dict.get('extended_candidate_today') is not None or stats_dict.get('extended_candidate_tbd_today') is not None
    sell_signal_today = bool(sell_condition[-1]) if len(sell_condition) > 0 else False
    history_gate_ok = bool(stats_dict.get('is_candidate', False))
    if sell_signal_today:
        primary_signal_line = "出現賣訊"
    elif has_raw_buy_signal:
        primary_signal_line = "出現買入訊號"
    else:
        primary_signal_line = "無買入訊號"
    status_lines = [
        primary_signal_line,
        '符合歷史績效' if history_gate_ok else '未符合歷史績效',
    ]
    set_chart_status_box(chart_context, status_lines=status_lines, ok=history_gate_ok)


def run_debug_analysis(df, ticker, params, output_dir, colors, export_excel=True, export_chart=True, return_chart_payload=False, verbose=True, precomputed_signals=None):
    """以正式核心邏輯為準，輸出可讀交易明細與 K 線圖 artifact。"""
    from services.market_data.research_execution_context import bind_research_execution_context
    bind_research_execution_context({ticker: df})
    h = df['High'].to_numpy(dtype=np.float64, copy=False)
    l = df['Low'].to_numpy(dtype=np.float64, copy=False)
    c = df['Close'].to_numpy(dtype=np.float64, copy=False)
    o = df['Open'].to_numpy(dtype=np.float64, copy=False)
    v = df['Volume'].to_numpy(dtype=np.float64, copy=False)
    # Box timestamps once: the replay repeatedly indexes today's/prior date.
    # Keep Timestamp (including timezone) semantics without pandas scalar lookup.
    dates = tuple(df.index)
    resolved_security_profile = df.attrs.get('security_profile')
    if precomputed_signals is None:
        precomputed_signals = _extract_precomputed_signals(df)
    if precomputed_signals is None:
        precomputed_signals = generate_signals(df, params, ticker=ticker)
    atr_main, buy_condition, sell_condition, buy_limits = unpack_precomputed_signals(precomputed_signals)
    stats_dict, standalone_logs = run_v16_backtest(df.copy(), params, return_logs=True, precomputed_signals=precomputed_signals, ticker=ticker)
    stats_index = build_trade_stats_index(standalone_logs)
    position = {'qty': 0}
    active_extended_signal = None
    active_reentry_watchlist = {}
    current_capital = params.initial_capital
    fee_rebate_state = create_fee_rebate_state()
    rebate_month_key = None
    trade_logs = []
    chart_context = create_debug_chart_context(df, price_overlay_specs=resolve_chart_price_overlay_specs(params=params)) if (export_chart or return_chart_payload) else None
    if chart_context is not None:
        chart_context["strategy_lifecycle_inputs"] = {
            "atr": np.asarray(atr_main, dtype=np.float64).copy(),
            "buy_signal": np.asarray(buy_condition, dtype=bool).copy(),
            "sell_signal": np.asarray(sell_condition, dtype=bool).copy(),
            "buy_limit": np.asarray(buy_limits, dtype=np.float64).copy(),
        }
    # The chart keeps observed candles only; execution and management use the
    # same declared market sessions as the canonical standalone replay.
    calendar = pd.DatetimeIndex(df.attrs.get('exchange_calendar', ()))
    evidence = get_premarket_evidence_context(df)
    evaluation_end = pd.Timestamp(df.attrs.get('execution_evaluation_end', dates[-1])) if dates else None
    sessions = tuple(calendar[(calendar >= dates[0]) & (calendar <= evaluation_end)]) if dates else ()
    quote_index = pd.DatetimeIndex(dates)
    session_evidence = SessionPathEvidence(tuple(calendar), df, evidence, str(evaluation_end)[:10]) if dates else None
    for session_index in range(1, len(sessions)):
        current_date = sessions[session_index]
        completed_pos = int(quote_index.searchsorted(current_date, side='left')) - 1
        quote_pos = int(quote_index.get_indexer([current_date])[0])
        signal_date = dates[completed_pos]
        exact_information_bar = signal_date == sessions[session_index - 1]
        setup_previous = bool(buy_condition[completed_pos]) and exact_information_bar
        t_open, t_high, t_low, t_close, t_volume = (
            (o[quote_pos], h[quote_pos], l[quote_pos], c[quote_pos], v[quote_pos])
            if quote_pos >= 0 else (None, None, None, None, None)
        )
        day_chart_context = chart_context if quote_pos >= 0 else None
        execution_unavailable_reason = None
        current_rebate_month_key = (int(current_date.year), int(current_date.month))
        if rebate_month_key is None:
            rebate_month_key = current_rebate_month_key
        elif current_rebate_month_key != rebate_month_key:
            current_capital += milli_to_money(settle_fee_rebate(fee_rebate_state))
            rebate_month_key = current_rebate_month_key
        if np.isnan(atr_main[completed_pos]):
            continue
        pos_qty_start_of_bar = position['qty']
        if not exact_information_bar and (pos_qty_start_of_bar > 0 or active_extended_signal is not None or active_reentry_watchlist):
            require_completed_prefix_gaps(stock_id=ticker, frame=df, information_date=signal_date,
                                         execution_date=current_date, trading_dates=calendar, context=evidence)
        admission = False
        if pos_qty_start_of_bar == 0 and (setup_previous or active_extended_signal is not None):
            admission = require_premarket_eligibility(stock_id=ticker,
                information_date=sessions[session_index - 1], execution_date=current_date,
                trading_dates=calendar, context=evidence, original_etf_allowed=True)
        signal_history_snapshot = _build_pit_history_snapshot(stats_index, signal_date, params, current_capital, stats_dict.get('max_drawdown', 0.0))
        if chart_context is not None and setup_previous and pos_qty_start_of_bar == 0 and admission:
            sizing_cap = resolve_single_backtest_sizing_capital(params, current_capital)
            entry_plan_preview = build_normal_entry_plan(
                buy_limits[completed_pos],
                atr_main[completed_pos],
                sizing_cap,
                params,
                ticker=ticker,
                security_profile=resolved_security_profile,
                trade_date=current_date,
            )
            _record_buy_signal_annotation(
                chart_context=chart_context,
                signal_date=signal_date,
                signal_low=l[completed_pos],
                entry_plan=entry_plan_preview,
                history_snapshot=signal_history_snapshot,
                params=params,
            )
        if chart_context is not None and pos_qty_start_of_bar > 0 and exact_information_bar and sell_condition[completed_pos]:
            _record_sell_signal_annotation(
                chart_context=chart_context,
                signal_date=signal_date,
                signal_low=l[completed_pos],
                signal_close=c[completed_pos],
                position=position,
                history_snapshot=signal_history_snapshot,
                params=params,
            )
        if pos_qty_start_of_bar > 0:
            outcome = require_session_outcome(stock_id=ticker, session=current_date, frame=df, context=evidence)
            if outcome.quote_position is None:
                execution_unavailable_reason = outcome.reason
            position, freed_cash, reentry_watch_state = process_debug_position_step(
                position=position,
                atr_prev=atr_main[completed_pos],
                sell_condition_prev=sell_condition[completed_pos],
                close_prev=c[completed_pos],
                high_prev=h[completed_pos],
                t_open=t_open,
                t_high=t_high,
                t_low=t_low,
                t_close=t_close,
                t_volume=t_volume,
                current_date=current_date,
                params=params,
                trade_logs=trade_logs,
                chart_context=day_chart_context,
                history_snapshot=signal_history_snapshot,
                stats_index=stats_index,
                current_capital_before_event=current_capital,
                overall_max_drawdown=stats_dict.get('max_drawdown', 0.0),
                fee_rebate_state=fee_rebate_state,
                execution_unavailable_reason=execution_unavailable_reason,
            )
            if reentry_watch_state is not None:
                active_reentry_watchlist[ticker] = reentry_watch_state
            current_capital += freed_cash
        if pos_qty_start_of_bar == 0 and active_extended_signal is None and active_reentry_watchlist:
            state = active_reentry_watchlist.get(ticker)
            if isinstance(state, dict):
                last_checked_date = signal_date
                last_checked_key = last_checked_date.strftime('%Y-%m-%d') if hasattr(last_checked_date, 'strftime') else str(last_checked_date)
                if state.get('last_checked_date') != last_checked_key:
                    state['last_checked_date'] = last_checked_key
                    state['bars_checked'] = int(state.get('bars_checked', 0) or 0) + 1
                    active_reentry_signal = create_breakout_reentry_signal_state(
                        state,
                        close_price=c[completed_pos],
                        atr=atr_main[completed_pos],
                        params=params,
                        ticker=ticker,
                        security_profile=resolved_security_profile,
                        signal_date=signal_date,
                    )
                    if active_reentry_signal is not None:
                        active_extended_signal = active_reentry_signal
                        active_reentry_watchlist.pop(ticker, None)
                    elif int(state.get('bars_checked', 0) or 0) >= int(state.get('window_bars', 0) or 0):
                        active_reentry_watchlist.pop(ticker, None)
                elif int(state.get('bars_checked', 0) or 0) >= int(state.get('window_bars', 0) or 0):
                    active_reentry_watchlist.pop(ticker, None)
            else:
                active_reentry_watchlist.pop(ticker, None)

        if pos_qty_start_of_bar == 0 and (setup_previous or active_extended_signal is not None):
            admission = require_premarket_eligibility(stock_id=ticker,
                information_date=sessions[session_index - 1], execution_date=current_date,
                trading_dates=calendar, context=evidence, original_etf_allowed=True)
            outcome = require_session_outcome(stock_id=ticker, session=current_date, frame=df, context=evidence)
            if outcome.quote_position is None:
                execution_unavailable_reason = outcome.reason
        sizing_cap = resolve_single_backtest_sizing_capital(params, current_capital)
        previous_extended_signal = active_extended_signal
        position, active_extended_signal, spent_cash = process_debug_entry_for_day(
            position=position,
            pos_qty_start_of_bar=pos_qty_start_of_bar,
            active_extended_signal=active_extended_signal,
            buy_condition_prev=setup_previous,
            buy_limit_prev=buy_limits[completed_pos],
            atr_prev=atr_main[completed_pos],
            close_prev=c[completed_pos],
            high_prev=h[completed_pos],
            sell_condition_prev=sell_condition[completed_pos],
            sizing_cap=sizing_cap,
            t_open=t_open,
            t_high=t_high,
            t_low=t_low,
            t_close=t_close,
            t_volume=t_volume,
            current_date=current_date,
            params=params,
            trade_logs=trade_logs,
            chart_context=day_chart_context,
            current_capital=current_capital,
            ticker=ticker,
            security_profile=resolved_security_profile,
            trade_date=current_date,
            signal_date=signal_date,
            fee_rebate_state=fee_rebate_state,
            admission_allowed=admission,
            execution_unavailable_reason=execution_unavailable_reason,
        )
        if setup_previous and pos_qty_start_of_bar == 0 and active_extended_signal is not previous_extended_signal:
            active_reentry_watchlist.pop(ticker, None)
        current_capital -= spent_cash
        if day_chart_context is not None and position['qty'] > 0:
            record_active_levels(
                chart_context,
                current_date=current_date,
                stop_price=position.get('sl', np.nan),
                tp_half_price=_resolve_chart_tp_line(position),
                limit_price=position.get('limit_price', np.nan),
                entry_price=position.get('pure_buy_price', np.nan),
            )
            tp_half_value = position.get('tp_half', np.nan)
            if position.get('qty', 0) > 0 and not pd.isna(tp_half_value) and t_high is not None and t_high >= tp_half_value:
                position['_debug_tp_preview_done'] = True
    terminal_pos = int(quote_index.searchsorted(evaluation_end, side="right")) - 1 if dates else -1
    if len(c) > 0:
        if chart_context is not None:
            chart_context['execution_preview_date'] = dates[terminal_pos]
        latest_history_snapshot = _build_pit_history_snapshot(stats_index, dates[terminal_pos], params, current_capital, stats_dict.get('max_drawdown', 0.0))
        if chart_context is not None and position.get('qty', 0) == 0 and bool(buy_condition[terminal_pos]):
            latest_sizing_cap = resolve_single_backtest_sizing_capital(params, current_capital)
            latest_entry_plan_preview = build_normal_candidate_plan(
                buy_limits[terminal_pos],
                atr_main[terminal_pos],
                latest_sizing_cap,
                params,
                ticker=ticker,
                security_profile=resolved_security_profile,
                trade_date=dates[terminal_pos],
            ) if not np.isnan(atr_main[terminal_pos]) else None
            _record_buy_signal_annotation(
                chart_context=chart_context,
                signal_date=dates[terminal_pos],
                signal_low=l[terminal_pos],
                entry_plan=latest_entry_plan_preview,
                history_snapshot=latest_history_snapshot,
                params=params,
            )
            if latest_history_snapshot.get('is_candidate', False):
                _apply_chart_future_preview_from_plan(chart_context, latest_entry_plan_preview)
        elif chart_context is not None and position.get('qty', 0) == 0 and active_extended_signal is not None:
            latest_sizing_cap = resolve_single_backtest_sizing_capital(params, current_capital)
            latest_extended_preview = build_extended_candidate_plan_from_signal(
                active_extended_signal,
                latest_sizing_cap,
                params,
                ticker=ticker,
                security_profile=resolved_security_profile,
                trade_date=dates[terminal_pos],
            )
            if latest_history_snapshot.get('is_candidate', False):
                _apply_chart_future_preview_from_plan(chart_context, latest_extended_preview)
        if chart_context is not None and position.get('qty', 0) > 0 and bool(sell_condition[terminal_pos]):
            _record_sell_signal_annotation(
                chart_context=chart_context,
                signal_date=dates[terminal_pos],
                signal_low=l[terminal_pos],
                signal_close=c[terminal_pos],
                position=position,
                history_snapshot=latest_history_snapshot,
                params=params,
            )
    _finalize_strategy_prefill_lifecycle(
        chart_context,
        dates=dates,
        o=o,
        h=h,
        l=l,
        c=c,
        v=v,
        atr_main=atr_main,
        sell_condition=sell_condition,
        params=params,
        session_frame=df,
        session_evidence=session_evidence,
    )
    if position['qty'] > 0:
        position['close_price'] = c[terminal_pos]
        append_debug_forced_closeout(
            position=position,
            current_date=dates[terminal_pos],
            atr_last=atr_main[terminal_pos] if len(atr_main) > 0 else np.nan,
            params=params,
            trade_logs=trade_logs,
            chart_context=chart_context,
            current_capital_before_event=current_capital,
            stats_index=stats_index,
            overall_max_drawdown=stats_dict.get('max_drawdown', 0.0),
            fee_rebate_state=fee_rebate_state,
        )
    _apply_chart_sidebars(chart_context=chart_context, stats_dict=stats_dict, sell_condition=sell_condition[:terminal_pos + 1], trade_logs=trade_logs)
    return finalize_debug_analysis(
        trade_logs=trade_logs,
        ticker=ticker,
        output_dir=output_dir,
        colors=colors,
        export_excel=export_excel,
        export_chart=export_chart,
        return_chart_payload=return_chart_payload,
        verbose=verbose,
        price_df=df,
        chart_context=chart_context,
    )


def run_debug_backtest(df, ticker, params, output_dir, colors, export_excel=True, verbose=True, precomputed_signals=None):
    result = run_debug_analysis(
        df=df,
        ticker=ticker,
        params=params,
        output_dir=output_dir,
        colors=colors,
        export_excel=export_excel,
        export_chart=False,
        verbose=verbose,
        precomputed_signals=precomputed_signals,
    )
    return result['trade_logs_df']
