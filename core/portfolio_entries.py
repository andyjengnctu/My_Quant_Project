from core.fee_rebate import accrue_fee_rebate
from core.exact_accounting import (
    coerce_money_like_to_milli,
    milli_to_money,
    restore_money_like_from_milli,
)
from core.portfolio_entry_plans import (
    _build_cash_capped_entry_plan_for_candidate,
    _resolve_training_entry_plan,
    reserve_entry_plans_for_day,
)
from core.portfolio_market_context import portfolio_session_outcome
from core.portfolio_fast_access import get_fast_extended_day_market_values
from core.portfolio_fast_data import (
    get_fast_dates,
    get_fast_entry_session_values,
    get_fast_live_shadow_cleanup_values,
    get_fast_management_session_values,
    get_fast_current_high_low_values,
    get_fast_current_session_values,
    get_fast_pos,
    get_fast_previous_management_values,
    get_fast_security_profile,
)
from core.native_optimizer_hotpath import (
    cleanup_live_shadow_batch as _native_cleanup_live_shadow_batch,
    cleanup_live_shadow_cached_batch as _native_cleanup_live_shadow_cached_batch,
)
from core.training_performance import is_optimizer_native_hotpath_kernels_enabled
from core.portfolio_origin_context import (
    get_portfolio_origin_context,
    resolve_portfolio_origin_market_data,
)

_NATIVE_LIVE_SHADOW_BATCH_ENABLED = bool(
    _native_cleanup_live_shadow_batch is not None
    and is_optimizer_native_hotpath_kernels_enabled()
)
_NATIVE_LIVE_SHADOW_CACHED_BATCH_ENABLED = bool(
    _native_cleanup_live_shadow_cached_batch is not None
    and is_optimizer_native_hotpath_kernels_enabled()
)

from core.trade_plans import (
    execute_pre_market_entry_plan,
    execute_pre_market_entry_plan_training,
    should_clear_extended_signal,
    resolve_extended_tbd_shadow_position,
    should_clear_live_extended_signal_without_accounting,
    should_clear_live_extended_signal_training_fast,
)


def _format_candidate_date(value):
    if value is None or value != value:
        return ""
    if hasattr(value, "strftime"):
        return value.strftime('%Y-%m-%d')
    return str(value)


def _candidate_kind_label(candidate_type):
    normalized = str(candidate_type or '')
    if normalized == 'extended':
        return '延續候選'
    if normalized == 'reentry':
        return 'Re-entry'
    return '新訊號'


def execute_reserved_entries_for_day(
    portfolio,
    active_extended_signals,
    orderable_candidates_today,
    sold_today,
    all_dfs_fast,
    today,
    params,
    cash,
    available_cash,
    sizing_equity,
    max_positions,
    trade_history,
    is_training,
    total_missed_buys,
    entry_stats=None,
    replay_execution_rows=None,
    fee_rebate_state=None,
    extended_day_market_cache=None,
    reserved_entry_plans=None,
):
    pre_market_occupied = len(portfolio) + len(sold_today)
    cash_template = cash
    cash_milli = coerce_money_like_to_milli(cash)
    available_cash_milli = coerce_money_like_to_milli(available_cash)

    compact_training_execution = bool(is_training and replay_execution_rows is None)

    if reserved_entry_plans is None:
        reserved_entry_plans = reserve_entry_plans_for_day(
            orderable_candidates_today, available_cash=available_cash,
            sizing_equity=sizing_equity, pre_market_occupied=pre_market_occupied,
            max_positions=max_positions, params=params,
            compact_training=compact_training_execution,
        )
    for cand, chosen_entry_plan, candidate_params, reserved_budget in reserved_entry_plans:
        origin_context = get_portfolio_origin_context(cand)
        # Portfolio entry budget is the currently available broker cash. Keep the
        # canonical milli-money value end-to-end; only the rare cash-cap fallback
        # needs a display-money conversion.
        effective_entry_budget = None
        effective_entry_budget_milli = int(reserved_budget)

        if cand.get('is_orderable') is False:
            continue
        if compact_training_execution:
            # Attribution accepts Timestamp/date values and formats them only when
            # a closed-trade diagnostic is materialized.  Avoid two strftime calls
            # for every attempted training order, including misses.
            signal_date_value = cand.get('signal_date')
            candidate_date_value = cand.get('candidate_date') or cand.get('trade_date') or today
            candidate_kind_label = None
        else:
            candidate_kind_label = _candidate_kind_label(cand.get('type'))
            signal_date_value = _format_candidate_date(cand.get('signal_date'))
            candidate_date_value = _format_candidate_date(cand.get('candidate_date') or cand.get('trade_date') or today)

        execution_snapshot = None
        if replay_execution_rows is not None:
            execution_snapshot = {
                "_event_type": "entry_execution",
                "execution_order": int(len(replay_execution_rows)),
                "ticker": cand.get("ticker"),
                "type": cand.get("type"),
                "entry_source": cand.get("entry_source"),
                "signal_date": signal_date_value,
                "candidate_date": candidate_date_value,
                "trade_date": _format_candidate_date(today),
                "limit_px": chosen_entry_plan.get("limit_price"),
                "init_sl": chosen_entry_plan.get("init_sl"),
                "candidate_qty": int(cand.get("qty", 0) or 0),
                "chosen_qty": int(chosen_entry_plan.get("qty", 0) or 0),
                "max_qty": cand.get("max_qty"),
                "candidate_sizing_capital": cand.get("sizing_capital"),
                "sizing_equity": sizing_equity,
                "effective_entry_budget": milli_to_money(effective_entry_budget_milli),
                "available_cash_before": milli_to_money(available_cash_milli),
                "reserved_cost": chosen_entry_plan.get("reserved_cost"),
                "params_obj": candidate_params,
                "security_profile": cand.get("security_profile"),
                "entry_filled": False,
                "filled_qty": 0,
                "actual_initial_risk_total_milli": 0,
            }
            replay_execution_rows.append(execution_snapshot)

        candidate_context = (
            origin_context.runtime_context if origin_context is not None
            else cand.get('_ensemble_context') if isinstance(cand.get('_ensemble_context'), dict) else {}
        )
        candidate_all_dfs_fast = candidate_context.get('all_dfs_fast')
        if candidate_all_dfs_fast is None:
            candidate_all_dfs_fast = all_dfs_fast
        fast_df = candidate_all_dfs_fast[cand['ticker']]
        outcome = portfolio_session_outcome(cand['ticker'], today, fast_df)
        no_execution = outcome.status == 'NO_EXECUTION'
        t_pos = outcome.quote_position
        y_pos = cand['yesterday_pos']
        if not no_execution:
            t_open, t_high, t_low, t_close, t_volume, y_close = (
                get_fast_entry_session_values(fast_df, t_pos, y_pos)
            )
        if extended_day_market_cache is not None and not no_execution:
            if candidate_all_dfs_fast is not all_dfs_fast:
                extended_day_market_cache[("__meta__", "has_origin_market_override")] = True
            cached_day_market = extended_day_market_cache.get(cand['ticker'])
            current_session_values = (t_open, t_high, t_low, t_close, t_volume)
            if (
                cached_day_market is not None
                and int(cached_day_market[0]) == int(t_pos)
            ):
                extended_day_market_cache[cand['ticker']] = (
                    cached_day_market[0],
                    cached_day_market[1],
                    cached_day_market[2],
                    cached_day_market[3],
                    current_session_values,
                )
            else:
                # Normal setups are intentionally skipped by the extended-candidate
                # scan on their signal day.  If such an order is attempted, attach
                # the completed-bar context here so EOD cleanup can reuse both the
                # previous bar and the session that execution already consumed.
                extended_day_market_cache[cand['ticker']] = (
                    int(t_pos),
                    get_fast_previous_management_values(fast_df, t_pos),
                    get_fast_dates(fast_df)[y_pos],
                    get_fast_security_profile(fast_df),
                    current_session_values,
                )

        reserved_cost_milli = int(chosen_entry_plan.get('reserved_cost_milli', chosen_entry_plan.get('proj_cost_milli', 0)) or 0)
        available_cash_milli -= reserved_cost_milli
        pre_market_occupied += 1

        if no_execution:
            entry_filled = False
            filled_position = None
            count_as_missed_buy = True
            entry_fill_price = None
        elif compact_training_execution:
            filled_position, count_as_missed_buy = execute_pre_market_entry_plan_training(
                entry_plan=chosen_entry_plan,
                t_open=t_open,
                t_high=t_high,
                t_low=t_low,
                t_close=t_close,
                t_volume=t_volume,
                y_close=y_close,
                params=candidate_params,
                entry_type=cand['type'],
                ticker=cand['ticker'],
                trade_date=today,
            )
            entry_filled = filled_position is not None
            entry_fill_price = (
                None if filled_position is None else filled_position.get("entry_fill_price")
            )
        else:
            entry_result = execute_pre_market_entry_plan(
                entry_plan=chosen_entry_plan,
                t_open=t_open,
                t_high=t_high,
                t_low=t_low,
                t_close=t_close,
                t_volume=t_volume,
                y_close=y_close,
                params=candidate_params,
                entry_type=cand['type'],
                ticker=cand['ticker'],
                trade_date=today,
            )
            entry_filled = bool(entry_result.get("filled", False))
            filled_position = entry_result.get("position")
            count_as_missed_buy = bool(entry_result.get("count_as_missed_buy", False))
            entry_fill_price = entry_result.get(
                "entry_fill_price", entry_result.get("buy_price")
            )

        if execution_snapshot is not None:
            execution_snapshot["entry_filled"] = bool(entry_filled)
            if entry_filled:
                execution_snapshot["filled_qty"] = int(filled_position.get("initial_qty", 0) or 0)
                execution_snapshot["actual_initial_risk_total_milli"] = int(
                    filled_position.get("initial_risk_total_milli", 0) or 0
                )
                execution_snapshot["entry_fill_price"] = entry_fill_price

        if entry_filled:
            if candidate_kind_label is None:
                candidate_kind_label = _candidate_kind_label(cand.get('type'))
            # The fill session already read today's close; preserve it for the
            # later end-of-day equity mark so the same bar is not fetched twice.
            filled_position['last_px'] = t_close
            actual_total_cost_milli = int(filled_position['cash_buy_total_milli'])
            cash_milli -= actual_total_cost_milli
            accrue_fee_rebate(
                fee_rebate_state,
                filled_position['buy_fee_rebate_receivable_milli'],
            )
            filled_position['_entry_params_obj'] = candidate_params
            if origin_context is not None:
                filled_position['_origin_context'] = origin_context
            params_signature = (
                origin_context.params_signature if origin_context is not None
                else cand.get('params_signature')
            )
            if params_signature:
                filled_position['_entry_params_signature'] = str(params_signature)
            ensemble_vote_count = cand.get('ensemble_vote_count')
            if ensemble_vote_count is not None:
                filled_position['_ensemble_vote_count'] = ensemble_vote_count
            ensemble_member_key = cand.get('ensemble_member_key')
            if ensemble_member_key is not None:
                filled_position['_ensemble_member_key'] = ensemble_member_key
            ensemble_min_agree = cand.get('ensemble_min_agree')
            if ensemble_min_agree is not None:
                filled_position['_ensemble_min_agree'] = ensemble_min_agree
            ensemble_member_keys = cand.get('ensemble_member_keys')
            if isinstance(ensemble_member_keys, (list, tuple, set)):
                filled_position['_ensemble_member_keys'] = sorted({str(key) for key in ensemble_member_keys if str(key).strip()})
            ensemble_member_params_by_key = cand.get('ensemble_member_params_by_key')
            if isinstance(ensemble_member_params_by_key, dict):
                # # (AI註: 持倉需承接本次共識的全部 member 參數，讓 STOP 後各 member 能獨立進入 reclaim watchlist。)
                filled_position['_ensemble_member_params_by_key'] = dict(ensemble_member_params_by_key)
            ensemble_member_quality_rank_by_key = cand.get('ensemble_member_quality_rank_by_key')
            if isinstance(ensemble_member_quality_rank_by_key, dict):
                filled_position['_ensemble_member_quality_rank_by_key'] = {
                    str(key): dict(value)
                    for key, value in ensemble_member_quality_rank_by_key.items()
                    if str(key).strip() and isinstance(value, dict)
                }
            ensemble_member_origins = cand.get('ensemble_member_origin_contexts_by_key')
            if isinstance(ensemble_member_origins, dict):
                filled_position['_ensemble_member_origin_contexts_by_key'] = dict(ensemble_member_origins)
            if candidate_context:
                filled_position['_entry_context'] = candidate_context
            # # (AI註: 保存本次實際進場對應的訊號／候選日期，只供 round-trip 歸因與稽核，不介入交易決策。)
            filled_position['signal_date'] = signal_date_value
            filled_position['candidate_date'] = candidate_date_value
            filled_position['candidate_type'] = candidate_kind_label
            # (AI註: 保存進場時的 quality ranking 診斷欄位；只供事後歸因，不介入持倉管理。)
            if bool(cand.get('use_breakout_quality_ranking', False)):
                filled_position['breakout_quality_score'] = cand.get('breakout_quality_score')
                filled_position['breakout_quality_score_date'] = cand.get('breakout_quality_score_date')
                filled_position['use_breakout_quality_ranking'] = True
            quality_rank_payload = cand.get('breakout_quality_rank')
            if isinstance(quality_rank_payload, dict):
                filled_position['breakout_quality_rank'] = dict(quality_rank_payload)
            portfolio[cand['ticker']] = filled_position
            if entry_stats is not None:
                entry_stats['filled_buy_count'] = int(entry_stats.get('filled_buy_count', 0) or 0) + 1

            if cand['ticker'] in active_extended_signals:
                del active_extended_signals[cand['ticker']]
            if not is_training:
                buy_position = filled_position
                tp_half_price = buy_position.get('tp_half')
                if bool(buy_position.get('sold_half', False)):
                    tp_half_price = None
                trade_history.append(
                    {
                        'Date': today.strftime('%Y-%m-%d'),
                        'Ticker': cand['ticker'],
                        'Type': f"買進 ({candidate_kind_label}, EV:{cand['ev']:.2f}R)",
                        '買訊日': signal_date_value,
                        '候選日': candidate_date_value,
                        '候選類型': candidate_kind_label,
                        '買入限價': chosen_entry_plan['limit_price'],
                        '成交價': entry_fill_price,
                        '成本均價': entry_result.get('cost_basis_price', entry_result['entry_price']),
                        '停損價': buy_position.get('sl'),
                        '半倉停利價': tp_half_price,
                        'Shadow買進價': buy_position.get('shadow_entry_fill_price'),
                        '股數': buy_position['initial_qty'],
                        '預留總金額': milli_to_money(reserved_cost_milli),
                        '投入總金額': milli_to_money(actual_total_cost_milli),
                        '進場類型': cand['type'],
                        '單筆損益': 0.0,
                        '該筆總損益': 0.0,
                        'R_Multiple': 0.0,
                        'Risk': candidate_params.fixed_risk,
                        'Quality Score': cand.get('breakout_quality_score'),
                        'Quality Score Date': cand.get('breakout_quality_score_date'),
                        'Quality Ranking': bool(cand.get('use_breakout_quality_ranking', False)),
                        'Ensemble Vote Count': cand.get('ensemble_vote_count'),
                    }
                )
        elif count_as_missed_buy:
            total_missed_buys += 1
            if not is_training:
                if candidate_kind_label is None:
                    candidate_kind_label = _candidate_kind_label(cand.get('type'))
                miss_buy_type = '錯失買進(Re-entry)' if cand['type'] == 'reentry' else ('錯失買進(延續候選)' if cand['type'] == 'extended' else '錯失買進(新訊號)')
                trade_history.append(
                    {
                        'Date': today.strftime('%Y-%m-%d'),
                        'Ticker': cand['ticker'],
                        'Type': miss_buy_type,
                        '買訊日': signal_date_value,
                        '候選日': candidate_date_value,
                        '候選類型': candidate_kind_label,
                        '進場類型': cand['type'],
                        '單筆損益': 0.0,
                        '該筆總損益': 0.0,
                        'R_Multiple': 0.0,
                        'Risk': candidate_params.fixed_risk,
                        '買入限價': chosen_entry_plan['limit_price'],
                        '成交價': None,
                        '成本均價': None,
                        '股數': chosen_entry_plan['qty'],
                        '預留總金額': milli_to_money(reserved_cost_milli),
                        '投入總金額': 0.0,
                        'Quality Score': cand.get('breakout_quality_score'),
                        'Quality Score Date': cand.get('breakout_quality_score_date'),
                        'Quality Ranking': bool(cand.get('use_breakout_quality_ranking', False)),
                        'Ensemble Vote Count': cand.get('ensemble_vote_count'),
                        '備註': f"預掛限價 {chosen_entry_plan['limit_price']:.2f} 未成交",
                    }
                )

    return restore_money_like_from_milli(cash_milli, cash_template), total_missed_buys


def cleanup_extended_signals_for_day(
    active_extended_signals,
    portfolio,
    all_dfs_fast,
    today,
    params,
    sizing_capital,
    extended_day_market_cache=None,
    candidate_rows_by_ticker=None,
    training_fast_path=False,
):
    # Independent first-day shadows share exact sizing inputs.  Keep the cache
    # local to this cleanup so capital/params updates cannot leak across days.
    counterfactual_sizing_context_cache = {} if training_fast_path else None
    sorted_tickers = (
        None if extended_day_market_cache is None
        else extended_day_market_cache.get(("__meta__", "sorted_extended_tickers"))
    )
    if sorted_tickers is None:
        sorted_tickers = sorted(active_extended_signals)
    # AI註: validate exact-session outcomes before either Python or native
    # cleanup can dereference the premarket planned position. A known halt is
    # no shadow execution; an unknown outcome may not silently preserve state.
    quote_tickers = []
    for ticker in sorted_tickers:
        signal_state = active_extended_signals.get(ticker)
        if signal_state is None or ticker in portfolio:
            quote_tickers.append(ticker)
            continue
        signal_market = resolve_portfolio_origin_market_data(signal_state, all_dfs_fast)
        fast_df = signal_market.get(ticker)
        outcome = portfolio_session_outcome(ticker, today, fast_df)
        if outcome.status == 'NO_EXECUTION' and outcome.quote_position is None:
            shadow = resolve_extended_tbd_shadow_position(signal_state)
            if shadow is not None:
                _, previous, _, _, _ = get_fast_extended_day_market_values(fast_df, today)
                if previous is None:
                    from core.market_data_premarket_policy import MarketEvidenceBlocked
                    raise MarketEvidenceBlocked(f'BLOCKED: continuation has no completed information: {ticker} {today}')
                y_atr, y_ind_sell, y_close, y_high = previous
                origin = get_portfolio_origin_context(signal_state)
                signal_params = origin.params if origin is not None else (signal_state.get('_params_obj') or params)
                if should_clear_live_extended_signal_without_accounting(
                    signal_state, shadow_position=shadow, t_low=None, t_high=None,
                    t_open=None, t_close=None, t_volume=None, y_close=y_close,
                    y_high=y_high, y_atr=y_atr, y_ind_sell=y_ind_sell,
                    params=signal_params, execution_unavailable_reason=outcome.reason,
                ):
                    del active_extended_signals[ticker]
            continue
        if outcome.quote_position <= 0:
            from core.market_data_premarket_policy import MarketEvidenceBlocked
            raise MarketEvidenceBlocked(f'BLOCKED: continuation has no prior quote: {ticker} {today}')
        quote_tickers.append(ticker)
        if extended_day_market_cache is not None:
            old = extended_day_market_cache.get(ticker)
            t_pos = outcome.quote_position
            extended_day_market_cache[ticker] = (
                t_pos, get_fast_previous_management_values(fast_df, t_pos),
                get_fast_dates(fast_df)[t_pos - 1], get_fast_security_profile(fast_df),
                old[4] if old is not None and old[0] == t_pos else None,
            )
    sorted_tickers = tuple(quote_tickers)
    native_live_items = (
        [] if training_fast_path and _NATIVE_LIVE_SHADOW_BATCH_ENABLED else None
    )
    if (
        training_fast_path
        and _NATIVE_LIVE_SHADOW_CACHED_BATCH_ENABLED
        and extended_day_market_cache is not None
        and sorted_tickers
        and not extended_day_market_cache.get(("__meta__", "has_origin_market_override"), False)
    ):
        # Common optimizer continuation days are already represented in the
        # PIT-safe pre-market cache.  Let native code consume that cache plus
        # packed OHLCV arrays directly, avoiding a Python per-ticker data-prep
        # pass and the temporary 13-field tuple/list batch allocation.
        sorted_tickers = tuple(
            _native_cleanup_live_shadow_cached_batch(
                active_extended_signals,
                portfolio,
                extended_day_market_cache,
                sorted_tickers,
                all_dfs_fast,
                params,
            )
        )
        native_live_items = None
    for ticker in sorted_tickers:
        signal_state = active_extended_signals.get(ticker)
        if signal_state is None:
            continue
        signal_origin = get_portfolio_origin_context(signal_state)
        signal_params = signal_origin.params if signal_origin is not None else (signal_state.get("_params_obj") or params)

        if ticker in portfolio:
            del active_extended_signals[ticker]
            continue

        signal_all_dfs_fast = resolve_portfolio_origin_market_data(signal_state, all_dfs_fast)
        fast_df = signal_all_dfs_fast.get(ticker)
        if fast_df is None:
            continue

        cached_day_market = (
            None if extended_day_market_cache is None
            else extended_day_market_cache.get(ticker)
        )
        t_pos = get_fast_pos(fast_df, today)
        if t_pos <= 0:
            continue
        cached_previous = (
            cached_day_market[1]
            if cached_day_market is not None and int(cached_day_market[0]) == int(t_pos)
            else None
        )
        cached_current = (
            cached_day_market[4]
            if cached_day_market is not None
            and len(cached_day_market) > 4
            and int(cached_day_market[0]) == int(t_pos)
            else None
        )

        live_shadow_position = resolve_extended_tbd_shadow_position(signal_state)
        if live_shadow_position is not None:
            if cached_previous is not None:
                y_atr, y_ind_sell, y_close, y_high = cached_previous
                if cached_current is not None:
                    t_open_cached, t_high, t_low, t_close_cached, t_volume_cached = cached_current
                else:
                    t_high, t_low = get_fast_current_high_low_values(fast_df, t_pos)
                    t_open_cached = t_close_cached = t_volume_cached = float('nan')
                if y_ind_sell:
                    if cached_current is not None:
                        t_open, t_close, t_volume = t_open_cached, t_close_cached, t_volume_cached
                    else:
                        t_open, t_high, t_low, t_close, t_volume = get_fast_current_session_values(
                            fast_df, t_pos
                        )
                else:
                    t_open = t_close = t_volume = y_close = float('nan')
            else:
                t_high, t_low, y_high, y_atr, y_ind_sell = (
                    get_fast_live_shadow_cleanup_values(fast_df, t_pos)
                )
                if y_ind_sell:
                    (
                        _y_atr, _y_ind_sell, y_close, _y_high, t_open,
                        _t_high, _t_low, t_close, t_volume,
                    ) = get_fast_management_session_values(fast_df, t_pos)
                else:
                    t_open = t_close = t_volume = y_close = float('nan')
        else:
            if cached_previous is not None:
                y_atr, y_ind_sell, y_close, y_high = cached_previous
                if cached_current is not None:
                    t_open, t_high, t_low, t_close, t_volume = cached_current
                else:
                    t_open, t_high, t_low, t_close, t_volume = get_fast_current_session_values(
                        fast_df, t_pos
                    )
            else:
                (
                    y_atr, y_ind_sell, y_close, y_high, t_open, t_high, t_low,
                    t_close, t_volume,
                ) = get_fast_management_session_values(fast_df, t_pos)
        if live_shadow_position is not None:
            if native_live_items is not None:
                native_live_items.append((
                    ticker,
                    signal_state,
                    live_shadow_position,
                    float(t_low),
                    float(t_high),
                    float(t_open),
                    float(t_close),
                    float(t_volume),
                    float(y_close),
                    float(y_high),
                    float(y_atr),
                    bool(y_ind_sell),
                    signal_params,
                ))
                continue
            if training_fast_path:
                should_clear = should_clear_live_extended_signal_training_fast(
                    signal_state,
                    shadow_position=live_shadow_position,
                    t_low=t_low,
                    t_high=t_high,
                    t_open=t_open,
                    t_close=t_close,
                    t_volume=t_volume,
                    y_close=y_close,
                    y_high=y_high,
                    y_atr=y_atr,
                    y_ind_sell=y_ind_sell,
                    params=signal_params,
                )
            else:
                should_clear = should_clear_live_extended_signal_without_accounting(
                    signal_state, shadow_position=live_shadow_position,
                    t_low=t_low, t_high=t_high, t_open=t_open, t_close=t_close,
                    t_volume=t_volume, y_close=y_close, y_high=y_high, y_atr=y_atr,
                    y_ind_sell=y_ind_sell, params=signal_params,
                )
        else:
            counterfactual_anchor_plan = None
            if candidate_rows_by_ticker is not None:
                candidate_row = candidate_rows_by_ticker.get(ticker)
                if candidate_row is not None:
                    # Candidate rows already contain the frozen geometry and exact
                    # quantity consumed by the counterfactual shadow constructor.
                    # The constructor accepts the compact ``limit_px`` alias, so no
                    # second plan dict is needed for optimizer cleanup.
                    counterfactual_anchor_plan = candidate_row
            should_clear = should_clear_extended_signal(
                signal_state, t_low, t_high, t_open=t_open, t_close=t_close,
                t_volume=t_volume, y_close=y_close, y_high=y_high, y_atr=y_atr,
                y_ind_sell=y_ind_sell, sizing_capital=sizing_capital,
                current_date=today, params=signal_params, copy_shadow_position=False,
                counterfactual_anchor_plan=counterfactual_anchor_plan,
                sizing_context_cache=counterfactual_sizing_context_cache,
            )
        if should_clear:
            del active_extended_signals[ticker]

    if native_live_items:
        fallback_indexes = _native_cleanup_live_shadow_batch(
            active_extended_signals, native_live_items
        )
        for item_index in fallback_indexes:
            (
                ticker, signal_state, live_shadow_position, t_low, t_high,
                t_open, t_close, t_volume, y_close, y_high, y_atr,
                y_ind_sell, signal_params,
            ) = native_live_items[int(item_index)]
            if ticker not in active_extended_signals:
                continue
            should_clear = should_clear_live_extended_signal_training_fast(
                signal_state,
                shadow_position=live_shadow_position,
                t_low=t_low,
                t_high=t_high,
                t_open=t_open,
                t_close=t_close,
                t_volume=t_volume,
                y_close=y_close,
                y_high=y_high,
                y_atr=y_atr,
                y_ind_sell=y_ind_sell,
                params=signal_params,
            )
            if should_clear:
                del active_extended_signals[ticker]


