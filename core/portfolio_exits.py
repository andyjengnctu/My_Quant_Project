from core.buy_sort import calc_buy_sort_value, is_sort_value_better
from core.breakout_reentry import create_breakout_reentry_watch_state
from core.config import get_buy_sort_method
from core.fee_rebate import accrue_fee_rebate
from core.exact_accounting import (
    build_sell_ledger_from_price,
    calc_ratio_from_milli,
    calc_reconciled_exit_display_pnl,
    calc_total_from_average_price_milli,
    coerce_money_like_to_milli,
    milli_to_money,
    register_display_realized_pnl,
    round_money_for_display,
)
from core.position_step import (
    SETTLEMENT_BASIS_BROKER_CASH,
    execute_bar_step,
    first_exec_context as _first_exec_context,
    sum_last_exec_context_cash_milli,
)
from core.price_utils import (
    adjust_long_sell_fill_price,
    get_exit_sell_block_reason,
)
from core.portfolio_fast_data import (
    get_fast_close,
    get_fast_management_session_values,
    get_fast_pos,
    get_fast_value,
    get_pit_stats_from_index,
    is_extended_entry_type,
)
from core.portfolio_origin_context import (
    get_portfolio_origin_context,
    resolve_portfolio_origin_market_data,
    resolve_portfolio_origin_pit_stats,
)
from core.portfolio_market_context import portfolio_session_outcome, current_market_context, resolve_portfolio_evidence
from core.portfolio_fast_access import get_fast_extended_day_market_values
from core.market_data_premarket_policy import MarketEvidenceBlocked, require_completed_prefix_gaps



def _round_money_for_history(value):
    return round_money_for_display(value)


def _format_date_or_none(raw_date):
    if raw_date is None:
        return None
    if hasattr(raw_date, 'strftime'):
        return raw_date.strftime('%Y-%m-%d')
    raw_text = str(raw_date).strip()
    return raw_text or None


def _resolve_year_or_none(raw_date):
    if raw_date is None:
        return None
    raw_year = getattr(raw_date, 'year', None)
    if raw_year is not None:
        try:
            year = int(raw_year)
            return year if year > 0 else None
        except (TypeError, ValueError):
            return None
    raw_text = str(raw_date).strip()
    if len(raw_text) < 4:
        return None
    try:
        year = int(raw_text[:4])
    except ValueError:
        return None
    return year if year > 0 else None


def _build_closed_trade_stat(position, *, ticker, pnl, r_mult, exit_date, exit_price=None, exit_type=None):
    entry_trade_date = position.get('entry_trade_date')
    return {
        'pnl': pnl,
        'r_mult': r_mult,
        'entry_type': position.get('entry_type', 'normal'),
        'candidate_type': position.get('candidate_type'),
        'ticker': str(ticker or position.get('ticker') or ''),
        'entry_trade_date': _format_date_or_none(entry_trade_date),
        'entry_year': _resolve_year_or_none(entry_trade_date),
        'signal_date': _format_date_or_none(position.get('signal_date')),
        'candidate_date': _format_date_or_none(position.get('candidate_date')),
        'breakout_quality_score': position.get('breakout_quality_score'),
        'breakout_quality_score_date': _format_date_or_none(position.get('breakout_quality_score_date')),
        'use_breakout_quality_ranking': bool(position.get('use_breakout_quality_ranking', False)),
        'entry_price': position.get('pure_buy_price'),
        'exit_price': exit_price,
        'exit_type': exit_type,
        'exit_date': _format_date_or_none(exit_date),
    }


def _resolve_position_active_tp_half(position):
    if bool(position.get('sold_half', False)) or position.get('pending_exit_action') == 'TP_HALF':
        return None
    return position.get('tp_half')


def _resolve_position_params(position, fallback_params):
    origin = get_portfolio_origin_context(position)
    if origin is not None:
        return origin.params
    return position.get('_entry_params_obj') or fallback_params


def _iter_reentry_watch_targets(position, fallback_params, active_reentry_watchlists_by_member):
    position_rank = position.get('breakout_quality_rank')
    if active_reentry_watchlists_by_member is None:
        yield None, fallback_params, position_rank
        return

    member_params_by_key = position.get('_ensemble_member_params_by_key')
    member_quality_rank_by_key = position.get('_ensemble_member_quality_rank_by_key')
    if isinstance(member_params_by_key, dict) and member_params_by_key:
        for raw_member_key in sorted(member_params_by_key, key=lambda value: str(value)):
            member_key = str(raw_member_key or '').strip()
            if not member_key:
                continue
            member_rank = None
            if isinstance(member_quality_rank_by_key, dict):
                member_rank = member_quality_rank_by_key.get(raw_member_key)
                if member_rank is None:
                    member_rank = member_quality_rank_by_key.get(member_key)
                if member_rank is None and bool(position.get("use_breakout_quality_ranking", False)):
                    raise ValueError(
                        "ensemble re-entry 持倉缺少 member 原始 breakout quality rank: "
                        f"ticker={position.get('ticker')}, member={member_key}"
                    )
            yield member_key, member_params_by_key.get(raw_member_key) or fallback_params, member_rank or position_rank
        return

    # # (AI註: 舊持倉相容路徑；新版 ensemble 成交會保存全部 member 參數與原始 breakout score。)
    member_key = str(position.get('_ensemble_member_key') or '').strip()
    if member_key:
        yield member_key, fallback_params, position_rank


def _resolve_position_all_dfs_fast(position, fallback_all_dfs_fast):
    context = position.get('_entry_context') if isinstance(position.get('_entry_context'), dict) else {}
    legacy_market_data = context.get('all_dfs_fast')
    return resolve_portfolio_origin_market_data(
        position, fallback_all_dfs_fast if legacy_market_data is None else legacy_market_data
    )


def _resolve_position_pit_stats_index(position, fallback_pit_stats_index):
    context = position.get('_entry_context') if isinstance(position.get('_entry_context'), dict) else {}
    legacy_pit_stats = context.get('all_pit_stats_index')
    return resolve_portfolio_origin_pit_stats(
        position, fallback_pit_stats_index if legacy_pit_stats is None else legacy_pit_stats
    )


def append_portfolio_position_active_level_row(active_level_rows, *, ticker, position, today, require_open_qty=True):
    if active_level_rows is None:
        return
    if require_open_qty and int(position.get('qty', 0) or 0) <= 0:
        return
    active_level_rows.append({
        'Date': today.strftime('%Y-%m-%d') if hasattr(today, 'strftime') else str(today),
        'Ticker': str(ticker),
        '停損價': position.get('sl'),
        '半倉停利價': _resolve_position_active_tp_half(position),
        '買入限價': position.get('limit_price'),
        '成交價': position.get('pure_buy_price'),
        'level_scope': 'actual_position',
    })


def _resolve_full_entry_capital_milli(position, fallback_qty):
    exact_total_milli = int(position.get('net_buy_total_milli', 0) or 0)
    if exact_total_milli > 0:
        return exact_total_milli

    display_total = float(position.get('entry_capital_total', 0.0) or 0.0)
    if display_total > 0:
        return coerce_money_like_to_milli(round_money_for_display(display_total))

    avg_entry_price = float(position.get('entry', 0.0) or 0.0)
    initial_qty = int(position.get('initial_qty', fallback_qty) or fallback_qty or 0)
    if avg_entry_price <= 0 or initial_qty <= 0:
        return 0
    return calc_total_from_average_price_milli(avg_entry_price, initial_qty)


def _calc_position_mark_to_market_return(position, mark_price, params, trade_date=None):
    remaining_qty = int(position.get('qty', 0) or 0)
    if remaining_qty <= 0:
        return float('inf')

    full_entry_total_milli = _resolve_full_entry_capital_milli(position, remaining_qty)
    if full_entry_total_milli <= 0:
        return float('inf')

    realized_pnl_milli = int(position.get('realized_pnl_milli', 0) or 0)
    remaining_cost_basis_milli = int(position.get('remaining_cost_basis_milli', 0) or 0)
    sell_ledger = build_sell_ledger_from_price(
        mark_price,
        remaining_qty,
        params,
        ticker=position.get('ticker'),
        security_profile=position.get('security_profile'),
        trade_date=trade_date,
    )

    if remaining_cost_basis_milli > 0:
        floating_pnl_milli = sell_ledger['net_sell_total_milli'] - remaining_cost_basis_milli
        total_trade_pnl_milli = realized_pnl_milli + floating_pnl_milli
    else:
        total_trade_pnl_milli = sell_ledger['net_sell_total_milli'] - full_entry_total_milli

    return total_trade_pnl_milli / full_entry_total_milli


def try_rotate_weakest_position(
    portfolio,
    orderable_candidates_today,
    max_positions,
    enable_rotation,
    sold_today,
    all_dfs_fast,
    today,
    pit_stats_index,
    params,
    cash,
    closed_trades_stats,
    trade_history,
    is_training,
    normal_trade_count,
    extended_trade_count,
    active_level_rows=None,
    fee_rebate_state=None,
):
    if len(portfolio) != max_positions or not enable_rotation or not orderable_candidates_today:
        return cash, normal_trade_count, extended_trade_count

    for cand_idx in range(len(orderable_candidates_today)):
        cand = orderable_candidates_today[cand_idx]
        weakest_ticker = None
        lowest_ret = float('inf')

        for pt in sorted(portfolio.keys()):
            pos = portfolio[pt]
            pos_params = _resolve_position_params(pos, params)
            pt_all_dfs_fast = _resolve_position_all_dfs_fast(pos, all_dfs_fast)
            pt_data = pt_all_dfs_fast[pt]
            prior_market = get_fast_extended_day_market_values(pt_data, today)
            if prior_market[1] is None:
                continue
            require_completed_prefix_gaps(
                stock_id=pt, frame=pt_data, information_date=prior_market[2],
                execution_date=today, trading_dates=current_market_context()[0],
                context=resolve_portfolio_evidence(pt_data),
            )
            pt_y_close = prior_market[1][2]
            ret = _calc_position_mark_to_market_return(pos, pt_y_close, pos_params, trade_date=today)

            holding_cost = milli_to_money(pos.get('remaining_cost_basis_milli', 0))
            pt_pit_stats_index = _resolve_position_pit_stats_index(pos, pit_stats_index)
            _, holding_ev, holding_win_rate, holding_trade_count, holding_asset_growth_pct = get_pit_stats_from_index(
                pt_pit_stats_index[pt],
                today,
                pos_params,
            )
            holding_sort_value = calc_buy_sort_value(
                get_buy_sort_method(),
                holding_ev,
                holding_cost,
                holding_win_rate,
                holding_trade_count,
                holding_asset_growth_pct,
            )
            is_strategically_better = is_sort_value_better(cand['sort_value'], holding_sort_value, get_buy_sort_method())

            if is_strategically_better and ret < lowest_ret:
                lowest_ret = ret
                weakest_ticker = pt

        if weakest_ticker is None:
            continue

        weakest_pos_for_data = portfolio[weakest_ticker]
        w_all_dfs_fast = _resolve_position_all_dfs_fast(weakest_pos_for_data, all_dfs_fast)
        w_data = w_all_dfs_fast[weakest_ticker]
        outcome = portfolio_session_outcome(weakest_ticker, today, w_data)
        if outcome.status == 'NO_EXECUTION':
            return cash, normal_trade_count, extended_trade_count
        w_pos = outcome.quote_position
        if w_pos <= 0:
            raise MarketEvidenceBlocked(f'BLOCKED: rotation has no prior quote: {weakest_ticker} {today}')
        w_y_pos = w_pos - 1
        w_open = get_fast_value(w_data, 'Open', pos=w_pos)
        w_high = get_fast_value(w_data, 'High', pos=w_pos)
        w_low = get_fast_value(w_data, 'Low', pos=w_pos)
        w_close = get_fast_close(w_data, pos=w_pos)
        w_y_close = get_fast_close(w_data, pos=w_y_pos)
        sell_block_reason = get_exit_sell_block_reason(
            w_open,
            w_high,
            w_low,
            w_close,
            get_fast_value(w_data, 'Volume', pos=w_pos),
            w_y_close,
            ticker=weakest_ticker,
        )

        if sell_block_reason is not None:
            # AI註: a failed frozen sale cannot trigger another intraday choice.
            return cash, normal_trade_count, extended_trade_count

        pos = portfolio[weakest_ticker]
        pos_params = _resolve_position_params(pos, params)
        est_sell_px = adjust_long_sell_fill_price(w_open, ticker=weakest_ticker)
        sell_ledger = build_sell_ledger_from_price(
            est_sell_px,
            pos['qty'],
            pos_params,
            ticker=weakest_ticker,
            security_profile=pos.get('security_profile'),
            trade_date=today,
        )
        economic_sell_total_milli = int(sell_ledger['net_sell_total_milli'])
        est_freed_cash_milli = int(sell_ledger['cash_sell_total_milli'])
        pnl_milli = economic_sell_total_milli - pos['remaining_cost_basis_milli']
        cash += est_freed_cash_milli
        accrue_fee_rebate(fee_rebate_state, sell_ledger['sell_fee_rebate_receivable_milli'])

        total_pnl_milli = pos['realized_pnl_milli'] + pnl_milli
        total_pnl = milli_to_money(total_pnl_milli)
        display_tail_pnl = calc_reconciled_exit_display_pnl(pos, total_pnl)
        total_r = calc_ratio_from_milli(total_pnl_milli, pos.get('initial_risk_total_milli', 0))
        closed_trades_stats.append(
            _build_closed_trade_stat(
                pos, ticker=weakest_ticker, pnl=total_pnl, r_mult=total_r, exit_date=today,
                exit_price=est_sell_px, exit_type='汰弱賣出(Open, T+1再評估買進)',
            )
        )
        if is_extended_entry_type(pos.get('entry_type', 'normal')):
            extended_trade_count += 1
        else:
            normal_trade_count += 1

        if not is_training:
            trade_history.append(
                {
                    'Date': today.strftime('%Y-%m-%d'),
                    'Ticker': weakest_ticker,
                    'Type': '汰弱賣出(Open, T+1再評估買進)',
                    '成交價': est_sell_px,
                    '股數': pos['qty'],
                    '單筆損益': _round_money_for_history(display_tail_pnl),
                    '該筆總損益': _round_money_for_history(total_pnl),
                    'R_Multiple': total_r,
                    'Risk': pos_params.fixed_risk,
                }
            )
            register_display_realized_pnl(pos, display_tail_pnl)

        append_portfolio_position_active_level_row(
            active_level_rows,
            ticker=weakest_ticker,
            position=pos,
            today=today,
            require_open_qty=False,
        )
        del portfolio[weakest_ticker]
        sold_today.add(weakest_ticker)
        break

    return cash, normal_trade_count, extended_trade_count


def settle_portfolio_positions(
    portfolio,
    sold_today,
    all_dfs_fast,
    today,
    params,
    cash,
    closed_trades_stats,
    trade_history,
    is_training,
    total_missed_sells,
    normal_trade_count,
    extended_trade_count,
    active_level_rows=None,
    active_reentry_watchlist=None,
    active_reentry_watchlists_by_member=None,
    fee_rebate_state=None,
):
    tickers_to_remove = []
    settled_tickers = tuple(sorted(portfolio.keys()))
    for ticker in settled_tickers:
        pos = portfolio[ticker]
        pre_step_qty = int(pos.get('qty', 0) or 0)
        pos_params = _resolve_position_params(pos, params)
        pos_all_dfs_fast = _resolve_position_all_dfs_fast(pos, all_dfs_fast)
        fast_df = pos_all_dfs_fast[ticker]
        outcome = portfolio_session_outcome(ticker, today, fast_df)
        t_pos = outcome.quote_position
        unavailable = None
        if t_pos is None:
            # AI註: an evidenced halt still consumes completed management input.
            # None denotes unavailable prices; the owner never reads them here.
            planned_pos, previous, _, _, _ = get_fast_extended_day_market_values(fast_df, today)
            if previous is None:
                raise MarketEvidenceBlocked(f'BLOCKED: held position has no prior quote: {ticker} {today}')
            y_pos = planned_pos - 1
            y_atr, y_ind_sell, y_close, y_high = previous
            t_open = t_high = t_low = t_close = t_volume = None
            unavailable = outcome.reason
        else:
            if t_pos <= 0:
                raise MarketEvidenceBlocked(f'BLOCKED: held position has no prior quote: {ticker} {today}')
            y_pos = t_pos - 1
            (
                y_atr, y_ind_sell, y_close, y_high, t_open, t_high, t_low,
                t_close, t_volume,
            ) = get_fast_management_session_values(fast_df, t_pos)
        pos, freed_cash_milli, _pnl_realized_milli, events = execute_bar_step(
            pos,
            y_atr,
            bool(y_ind_sell),
            y_close,
            t_open,
            t_high,
            t_low,
            t_close,
            t_volume,
            pos_params,
            current_date=today,
            y_high=y_high,
            return_milli=is_training,
            record_exec_contexts=not is_training,
            sync_display_fields=not is_training,
            fee_rebate_state=fee_rebate_state,
            settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
            execution_unavailable_reason=unavailable,
        )
        if not is_training:
            freed_cash_milli = sum_last_exec_context_cash_milli(pos)
        cash += int(freed_cash_milli)
        # This bar has already been consumed by canonical settlement; cache the
        # same close for the later end-of-day mark instead of re-reading market data.
        if t_close is not None:
            pos['last_px'] = t_close

        if is_training:
            tp_context = stop_context = ind_sell_context = None
        else:
            tp_context = _first_exec_context(pos, 'TP_HALF')
            stop_context = _first_exec_context(pos, 'STOP')
            ind_sell_context = _first_exec_context(pos, 'IND_SELL')

        if 'TP_HALF' in events and not is_training:
            trade_history.append(
                {
                    'Date': today.strftime('%Y-%m-%d'),
                    'Ticker': ticker,
                    'Type': '半倉停利',
                    '成交價': None if tp_context is None else tp_context['exec_price'],
                    '股數': None if tp_context is None else tp_context['qty'],
                    '單筆損益': 0.0 if tp_context is None else _round_money_for_history(round_money_for_display(tp_context['pnl'])),
                    'R_Multiple': 0.0,
                    'Risk': pos_params.fixed_risk,
                }
            )
            if tp_context is not None:
                register_display_realized_pnl(pos, round_money_for_display(tp_context['pnl']))

        if 'STOP' in events or 'IND_SELL' in events:
            total_pnl_milli = int(pos.get('realized_pnl_milli', 0) or 0)
            total_pnl = milli_to_money(total_pnl_milli) if is_training else pos['realized_pnl']
            total_r = calc_ratio_from_milli(pos.get('realized_pnl_milli', 0), pos.get('initial_risk_total_milli', 0))
            t_type = '全倉結算(停損)' if 'STOP' in events else '全倉結算(指標)'
            exit_context = stop_context if 'STOP' in events else ind_sell_context
            closed_trades_stats.append(
                _build_closed_trade_stat(
                    pos, ticker=ticker, pnl=total_pnl, r_mult=total_r, exit_date=today,
                    exit_price=None if exit_context is None else exit_context.get('exec_price'),
                    exit_type=t_type,
                )
            )
            if 'STOP' in events:
                for member_key, watch_params, watch_quality_rank in _iter_reentry_watch_targets(
                    pos,
                    pos_params,
                    active_reentry_watchlists_by_member,
                ):
                    member_origins = pos.get('_ensemble_member_origin_contexts_by_key') or {}
                    watch_origin = member_origins.get(member_key) if member_key else get_portfolio_origin_context(pos)
                    watch_exit_atr = y_atr
                    if watch_origin is not None and watch_origin.all_dfs_fast is not None:
                        watch_fast_df = watch_origin.all_dfs_fast.get(ticker)
                        watch_t_pos = -1 if watch_fast_df is None else get_fast_pos(watch_fast_df, today)
                        if watch_t_pos <= 0:
                            raise ValueError(f"re-entry 缺少原始 member 的退出日指標: ticker={ticker}, member={member_key}")
                        watch_exit_atr = get_fast_management_session_values(watch_fast_df, watch_t_pos)[0]
                    watch_state = create_breakout_reentry_watch_state(
                        pos,
                        exit_date=today,
                        params=watch_params,
                        exit_atr=watch_exit_atr,
                        exit_qty=pre_step_qty,
                        quality_rank=watch_quality_rank,
                        origin_context=watch_origin,
                    )
                    if watch_state is None:
                        continue
                    if active_reentry_watchlists_by_member is not None and member_key:
                        active_reentry_watchlists_by_member.setdefault(member_key, {})[ticker] = watch_state
                    elif active_reentry_watchlist is not None:
                        active_reentry_watchlist[ticker] = watch_state
            if is_extended_entry_type(pos.get('entry_type', 'normal')):
                extended_trade_count += 1
            else:
                normal_trade_count += 1

            if not is_training:
                display_exit_pnl = calc_reconciled_exit_display_pnl(pos, total_pnl)
                exit_trigger_price = None
                if 'STOP' in events and exit_context is not None:
                    exit_trigger_price = exit_context.get('trigger_price')
                trade_history.append(
                    {
                        'Date': today.strftime('%Y-%m-%d'),
                        'Ticker': ticker,
                        'Type': t_type,
                            '成交價': None if exit_context is None else exit_context['exec_price'],
                        '停損價': exit_trigger_price,
                        '股數': None if exit_context is None else exit_context['qty'],
                        '單筆損益': _round_money_for_history(display_exit_pnl),
                        '該筆總損益': _round_money_for_history(total_pnl),
                        'R_Multiple': total_r,
                        'Risk': pos_params.fixed_risk,
                    }
                )
                register_display_realized_pnl(pos, display_exit_pnl)

            append_portfolio_position_active_level_row(
                active_level_rows,
                ticker=ticker,
                position=pos,
                today=today,
                require_open_qty=False,
            )
            tickers_to_remove.append(ticker)
        elif 'MISSED_SELL' in events:
            total_missed_sells += 1
            if not is_training:
                sell_block_reason = unavailable or get_exit_sell_block_reason(
                    t_open, t_high, t_low, t_close, t_volume, y_close,
                    ticker=ticker,
                )
                reason_note = {
                    'NO_VOLUME': '零量，當日無法賣出',
                    'LOCKED_DOWN': '一字跌停鎖死，當日無法賣出',
                }.get(sell_block_reason, '賣出受阻，當日無法賣出')
                trade_history.append(
                    {
                        'Date': today.strftime('%Y-%m-%d'),
                        'Ticker': ticker,
                        'Type': '錯失賣出',
                        '成交價': None,
                        '停損價': pos.get('trailing_stop', pos.get('initial_stop')),
                        '參考收盤價': t_close,
                        '股數': pos.get('qty'),
                        '單筆損益': 0.0,
                        '該筆總損益': _round_money_for_history(pos['realized_pnl']),
                        'R_Multiple': 0.0,
                        'Risk': pos_params.fixed_risk,
                        '備註': reason_note,
                    }
                )

    for ticker in tickers_to_remove:
        del portfolio[ticker]
        sold_today.add(ticker)

    return cash, total_missed_sells, normal_trade_count, extended_trade_count


def closeout_open_positions(
    portfolio,
    cash,
    params,
    trade_history,
    is_training,
    closed_trades_stats,
    normal_trade_count,
    extended_trade_count,
    last_date,
    active_level_rows=None,
    fee_rebate_state=None,
    all_dfs_fast=None,
):
    final_cash = cash

    for ticker in sorted(list(portfolio.keys())):
        pos = portfolio[ticker]
        pos_params = _resolve_position_params(pos, params)
        market = _resolve_position_all_dfs_fast(pos, all_dfs_fast or {})
        if ticker not in market:
            raise MarketEvidenceBlocked(f'BLOCKED: closeout has no market evidence: {ticker} {last_date}')
        outcome = portfolio_session_outcome(ticker, last_date, market[ticker])
        if outcome.quote_position is None:
            raise MarketEvidenceBlocked(f'BLOCKED: terminal accounting has no observed close: {ticker} {last_date}')
        # AI註: existing period-end accounting uses the observed terminal close,
        # including a legal zero-volume bar. It is distinct from an executable
        # order and from a Teacher's separately defined deadline-null contract.
        append_portfolio_position_active_level_row(
            active_level_rows,
            ticker=ticker,
            position=pos,
            today=last_date,
            require_open_qty=False,
        )
        raw_exit_price = get_fast_close(market[ticker], pos=outcome.quote_position, date=last_date)
        exec_price = adjust_long_sell_fill_price(raw_exit_price, ticker=ticker)
        sell_ledger = build_sell_ledger_from_price(
            exec_price,
            pos['qty'],
            pos_params,
            ticker=ticker,
            security_profile=pos.get('security_profile'),
            trade_date=last_date,
        )
        final_cash += int(sell_ledger['cash_sell_total_milli'])
        accrue_fee_rebate(fee_rebate_state, sell_ledger['sell_fee_rebate_receivable_milli'])

        pnl_milli = sell_ledger['net_sell_total_milli'] - pos['remaining_cost_basis_milli']
        total_pnl_milli = pos['realized_pnl_milli'] + pnl_milli
        total_pnl = milli_to_money(total_pnl_milli)
        display_tail_pnl = calc_reconciled_exit_display_pnl(pos, total_pnl)
        total_r = calc_ratio_from_milli(total_pnl_milli, pos.get('initial_risk_total_milli', 0))
        closed_trades_stats.append(
            _build_closed_trade_stat(
                pos, ticker=ticker, pnl=total_pnl, r_mult=total_r, exit_date=last_date,
                exit_price=exec_price, exit_type='期末強制結算',
            )
        )
        if is_extended_entry_type(pos.get('entry_type', 'normal')):
            extended_trade_count += 1
        else:
            normal_trade_count += 1

        if not is_training:
            trade_history.append(
                {
                    'Date': last_date.strftime('%Y-%m-%d') if last_date else '',
                    'Ticker': ticker,
                    'Type': '期末強制結算',
                    '成交價': exec_price,
                    '股數': pos['qty'],
                    '單筆損益': _round_money_for_history(display_tail_pnl),
                    '該筆總損益': _round_money_for_history(total_pnl),
                    'R_Multiple': total_r,
                    'Risk': pos_params.fixed_risk,
                }
            )
            register_display_realized_pnl(pos, display_tail_pnl)

    return final_cash, normal_trade_count, extended_trade_count
