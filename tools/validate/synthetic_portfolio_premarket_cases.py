"""Synthetic regression of the shared candidate/reservation/outcome boundary."""
import operator
from copy import deepcopy
from unittest.mock import patch

import pandas as pd

from core.market_data_premarket_policy import MarketEvidenceBlocked
from core.portfolio_entry_policy import DailyEntrySource, UnscoredDailyEntrySource
from core.portfolio_fast_data import pack_prepared_stock_data, build_normal_setup_index
from core.portfolio_fast_access import get_fast_extended_day_market_values
from core.portfolio_market_context import portfolio_market_context, portfolio_entry_is_eligible
from core.portfolio_entry_plans import reserve_entry_plans_for_day
from core.portfolio_entries import execute_reserved_entries_for_day
from core.entry_plans import build_normal_candidate_plan
from core.exact_accounting import money_to_milli, calc_cash_buy_total_milli_from_price, milli_to_money
from .checks import bind_synthetic_case, make_synthetic_validation_params, raises_expected
from .synthetic_premarket_evidence_cases import make_synthetic_premarket_evidence


def run_portfolio_premarket_separation_checks(base_params):
    results, summary, check, _ = bind_synthetic_case('SYNTH_PORTFOLIO_PREMARKET_SEPARATION', 'premarket_separation')
    params = make_synthetic_validation_params(base_params, tp_percent=0.0)
    calendar = tuple(pd.to_datetime(['2023-12-29', '2024-01-02', '2024-01-03']))
    prior, today, future = calendar
    evidence = make_synthetic_premarket_evidence(['2330', '2317'])
    base = pd.DataFrame(dict(Open=[100.,100.,100.], High=[102.,102.,102.],
                             Low=[98.,98.,98.], Close=[100.,100.,100.],
                             Volume=[1000.,1000.,1000.], ATR=[2.,2.,2.],
                             buy_limit=[100.,100.,100.], is_setup=[True,False,False],
                             ind_sell_signal=[False,False,False]), index=calendar)
    base.attrs['premarket_evidence'] = evidence
    missing = base.drop(today)
    changed = base.copy()
    changed.loc[today, ['Open','High','Low','Close','Volume']] = [200.,210.,190.,201.,9999.]
    prefix = base.loc[:prior].copy()
    variants = [base, missing, changed, prefix]
    for source in (DailyEntrySource([('2330', prior)]), UnscoredDailyEntrySource()):
        source.configure_calendar(calendar)
        observed = [source.entries_for(today, {'2330':pack_prepared_stock_data(frame)}) for frame in variants]
        check(type(source).__name__+'_prefix_invariant', [observed[0]] * len(observed), observed)
        check(type(source).__name__+'_intent_on_missing_day', {today:[('2330',0,1)]}, observed[1])
    for i, frame in enumerate(variants):
        packed = pack_prepared_stock_data(frame)
        setup = build_normal_setup_index({'2330':packed}, calendar)
        check(f'normal_market_session_{i}', [('2330',0,1)], setup[today])
        check(f'normal_not_deferred_{i}', False, future in setup)
        snap = get_fast_extended_day_market_values(packed, today, prior)
        check(f'extended_completed_prefix_{i}', (1,(2.,False,100.,102.),prior), snap[:3])
    with portfolio_market_context(calendar, evidence):
        statuses = [portfolio_entry_is_eligible('2330',today,pack_prepared_stock_data(frame)) for frame in variants]
        check('admission_never_reads_outcome', [True]*4, statuses)
        no_fill = base.copy()
        no_fill.loc[today,'Volume'] = 0.
        markets = {'2330':pack_prepared_stock_data(no_fill), '2317':pack_prepared_stock_data(base)}
        rows=[]
        for ticker in markets:
            plan = build_normal_candidate_plan(100.,2.,params.initial_capital,params,ticker=ticker,trade_date=today)
            cost = calc_cash_buy_total_milli_from_price(plan['limit_price'],plan['qty'])
            row = dict(plan)
            row.update(ticker=ticker,type='normal',limit_px=plan['limit_price'],
                       today_pos=1,yesterday_pos=0,params_obj=params,
                       signal_date=prior,candidate_date=today,trade_date=today,
                       proj_cost_milli=cost,
                       proj_cost=milli_to_money(cost),is_orderable=True)
            rows.append(row)
        orders = reserve_entry_plans_for_day(rows,available_cash=params.initial_capital,
                    sizing_equity=params.initial_capital,pre_market_occupied=0,max_positions=1,
                    params=params,compact_training=True)
        check('one_slot_frozen_before_outcome', ['2330'], [row[0]['ticker'] for row in orders])
        check('reservation_is_immutable', True, raises_expected(TypeError,lambda:operator.setitem(orders[0][1],'qty',1)))
        execution=[]
        holdings={}
        cash=money_to_milli(params.initial_capital)
        returned,misses=execute_reserved_entries_for_day(
            holdings,{},rows,set(),markets,today,params,cash,cash,params.initial_capital,
            1,[],True,0,replay_execution_rows=execution,reserved_entry_plans=orders)
        check('verified_no_fill_preserves_cash',cash,returned)
        check('verified_no_fill_not_reallocated',{},holdings)
        check('only_reserved_security_attempted',['2330'],[r['ticker'] for r in execution])
        check('known_no_fill_recorded',1,misses)
        missing_market={**markets,'2330':pack_prepared_stock_data(missing)}
        check('missing_selected_quote_blocks_instead_of_no_fill',True,raises_expected(
            MarketEvidenceBlocked,lambda:execute_reserved_entries_for_day(
                {},{},rows,set(),missing_market,today,params,cash,cash,params.initial_capital,
                1,[],True,0,reserved_entry_plans=orders)))
    from core.entry_plans import build_position_from_entry_fill
    from core.position_step import execute_bar_step, SETTLEMENT_BASIS_BROKER_CASH
    from core.portfolio_exits import settle_portfolio_positions
    from core.portfolio_engine import run_portfolio_timeline
    from core.portfolio_run_result import as_portfolio_training_result
    from services.research.strategy_compare_reuse import _market_execution_inputs_match
    from core.market_data_premarket_policy import premarket_execution_contract
    position = build_position_from_entry_fill(100.,10,init_sl=90.,init_trail=90.,params=params,target_price=150.)
    position['ticker'] = '2330'
    mgmt = no_fill.copy()
    mgmt.loc[prior,'High'] = 120.
    expected = deepcopy(position)
    expected,_,_,events = execute_bar_step(expected,2.,False,100.,100.,102.,98.,100.,0.,params,
                  current_date=today,y_high=120.,return_milli=True,settlement_basis=SETTLEMENT_BASIS_BROKER_CASH)
    held={'2330':deepcopy(position)}
    with portfolio_market_context(calendar,evidence):
        result = settle_portfolio_positions(held,set(),{'2330':pack_prepared_stock_data(mgmt)},today,
                   params,0,[],[],True,0,0,0)
    check('zero_volume_keeps_canonical_stop_management',expected['sl_milli'],held['2330']['sl_milli'])
    check('zero_volume_records_original_missed_sell',int('MISSED_SELL' in events),result[1])
    stopped=deepcopy(evidence)
    stopped['announcements']=[dict(record_id='known_stop',source_id='synthetic_original',stock_id='2330',
                                 kind='suspend',effective_from=str(today.date()),full_session=True)]
    halted=mgmt.drop(today)
    halted.attrs['premarket_evidence']=stopped
    held={'2330':deepcopy(position)}
    with portfolio_market_context(calendar,stopped):
        result=settle_portfolio_positions(held,set(),{'2330':pack_prepared_stock_data(halted)},today,
                   params,0,[],[],True,0,0,0)
    check('halt_consumes_completed_high_without_fabricated_bar',expected['sl_milli'],held['2330']['sl_milli'])
    check('halt_no_invented_exit_or_cash',(10,0),(held['2330']['qty'],result[0]))
    # Reference fields survive the new outcome seam. A real zero-volume Close
    # remains observable; a proven halt without a quote must display no Close.
    for label, observed, receipt, expected_close in (
        ('zero_volume', mgmt, evidence, 100.), ('known_halt', halted, stopped, None),
    ):
        history = []
        held = {'2330': deepcopy(position)}
        held['2330'].update(pending_exit_action='STOP', pending_exit_trigger_price=90.)
        with portfolio_market_context(calendar, receipt):
            settle_portfolio_positions(held, set(), {'2330': pack_prepared_stock_data(observed)},
                today, params, 0, [], history, False, 0, 0, 0)
        misses = [row for row in history if row['Type'] == '錯失賣出']
        check(label + '_missed_sell_recorded', 1, len(misses))
        record = misses[0] if misses else {}
        check(label + '_missed_sell_reference_close', expected_close, record.get('參考收盤價'))
        check(label + '_missed_sell_preserves_qty_and_no_fill', (10, None),
              (record.get('股數'), record.get('成交價')))
    # No stock exists in the middle session: its market decision still occurs.
    empty_market=pack_prepared_stock_data(base.drop(today).assign(is_setup=False))
    profile={'capture_equity_curve':True,'_timing_enabled':False}
    run_portfolio_timeline({'2330':empty_market},{},[prior,future],2023,params,1,False,
        verbose=False,profile_stats=profile,trading_calendar=calendar,premarket_evidence_context=evidence)
    curve=profile.get('equity_curve')
    check('calendar_session_not_skipped',3,len(curve))
    policy={'contract':premarket_execution_contract(),'receipt_sha256':'synthetic-v1'}
    check('old_execution_identity_not_reused',False,_market_execution_inputs_match(status={'market_execution_inputs':policy},run_payload={}))
    check('same_execution_identity_reusable',True,_market_execution_inputs_match(status={'market_execution_inputs':policy},run_payload={'market_execution_inputs':deepcopy(policy)}))
    check('receipt_change_invalidates_only_economic_reuse',False,_market_execution_inputs_match(status={'market_execution_inputs':policy},run_payload={'market_execution_inputs':{**policy,'receipt_sha256':'synthetic-v2'}}))
    _check_rotation_and_terminal_contract(check, params=params, calendar=calendar, evidence=evidence,
                                          base=base, no_fill=no_fill, halted=halted)
    _check_execution_scope_contract(check, params=params, calendar=calendar, evidence=evidence, base=base)
    _check_preparation_prefix_scope(check)
    summary['market_replay_executed'] = False
    return results,summary


def _check_preparation_prefix_scope(check):
    """AI: Real preparation retains old prices without executing absent history."""
    from types import SimpleNamespace
    from dataclasses import replace
    from core.portfolio_entry_policy import PortfolioExecutionContract, DAILY_EXECUTION_CLOSE_FILTERS
    from core import portfolio_fast_data
    from services import portfolio_replay as service
    from services.optimizer.trial_inputs import prepare_trial_inputs
    from services.optimizer.session import OptimizerSession
    from services.optimizer.walk_forward import evaluate_walk_forward
    from .synthetic_daily_trade40_cases import fixture

    dates, frame, breakout_params, _ = fixture(count=130)
    params = replace(breakout_params, use_breakout_buy=False)
    old = frame.iloc[:1].copy()
    old.index = pd.to_datetime(['1992-01-06'])
    full = pd.concat([old, frame])
    full.attrs.update(frame.attrs)
    preparation_calendar = [pd.Timestamp('2022-12-30'), *dates]
    full.attrs['exchange_calendar'] = preparation_calendar
    raw = {'2330': full}
    original = full.copy(deep=True)
    contract = PortfolioExecutionContract('Daily', DAILY_EXECUTION_CLOSE_FILTERS, 'daily_unscored')
    with patch.object(portfolio_fast_data, 'run_v16_backtest',
                      side_effect=AssertionError('Daily common filters has no standalone consumer')):
        sequential = service._prepare_portfolio_context_from_raw_sequential(
            raw, params, verbose=False, execution_contract=contract)
        trial = prepare_trial_inputs(raw, params, 1, executor_bundle={'executor_kind': 'inline'},
            include_trade_logs=True, include_pit_stats_index=True, execution_contract=contract)
        source = service._build_in_memory_raw_context_source('synthetic', [params], verbose=False,
            raw_data_loader=lambda *_args, **_kwargs: raw)
    check('daily_prep_preserves_all_price_values', True, full.equals(original))
    for label, prepared, date_key in (('sequential', sequential, 'sorted_dates'),
                                      ('trial', trial, 'master_dates')):
        check(label + '_prep_retains_1992_feature_prefix', tuple(full.index),
              tuple(prepared['all_dfs_fast']['2330']['dates']))
        check(label + '_prep_only_projects_calendar', preparation_calendar, sorted(prepared[date_key]))
        check(label + '_prep_does_not_produce_trade_history', [], prepared['all_trade_logs']['2330'])
        check(label + '_original_execution_bound_not_rewritten', '1992-01-06',
              prepared['all_dfs_fast']['2330']['execution_evaluation_start'])
    check('raw_source_keeps_full_prefix', tuple(full.index), tuple(source['raw_data_cache']['2330'].index))
    check('actual_uncovered_replay_blocks_after_successful_prep', True, raises_expected(
        MarketEvidenceBlocked, lambda: service.run_portfolio_simulation_prepared(
            sequential['all_dfs_fast'], {}, sequential['sorted_dates'], params,
            start_year=1992, verbose=False, execution_contract=contract)))
    # Exercise the real session installation gate without starting search or pools.
    session = SimpleNamespace(close_trial_prep_executor=lambda: None,
        _precompute_optimizer_true_range=lambda: None, _precompute_optimizer_security_profiles=lambda: None,
        _prepared_trial_input_cache_is_shared=False, _prepared_trial_input_cache={}, _full_evaluation_cache={},
        walk_forward_policy={}, train_start_year=1992)
    check('optimizer_original_train_request_blocks_before_projection', True, raises_expected(
        MarketEvidenceBlocked, lambda: OptimizerSession.install_raw_data_cache(session, 'synthetic', raw)))
    session.train_start_year = 2023
    OptimizerSession.install_raw_data_cache(session, 'synthetic', raw)
    check('optimizer_covered_train_keeps_original_prefix', tuple(full.index),
          tuple(session.static_fast_cache['2330']['dates']))
    check('optimizer_covered_train_preserves_market_grid', list(dates), session.sorted_master_dates)
    check('walk_forward_direct_uncovered_train_blocks', True, raises_expected(
        MarketEvidenceBlocked, lambda: evaluate_walk_forward(
            all_dfs_fast=sequential['all_dfs_fast'], all_trade_logs={}, sorted_dates=list(dates),
            params=params, max_positions=1, enable_rotation=False, train_start_year=1992)))
    check('breakout_actual_historical_pit_still_blocks', True, raises_expected(
        MarketEvidenceBlocked, lambda: service._prepare_portfolio_context_from_raw_sequential(
            raw, breakout_params, verbose=False, execution_contract=PortfolioExecutionContract())))


def _check_execution_scope_contract(check, *, params, calendar, evidence, base):
    """AI: Consumer bounds do not turn a feature prefix into earlier execution."""
    from services.market_data.research_execution_context import (
        research_execution_dates, research_execution_source_bounds,
    )
    from services import portfolio_replay as replay_service

    old_day = pd.Timestamp('1992-01-06')
    old_prefix = base.iloc[:1].copy()
    old_prefix.index = pd.DatetimeIndex([old_day])
    frame = pd.concat([old_prefix, base.drop(calendar[1])]).assign(is_setup=False)
    frame.attrs.update(exchange_calendar=list(calendar), premarket_evidence=deepcopy(evidence),
                       execution_evaluation_end=str(calendar[-1].date()))
    frames = {'2330': frame}
    original_index = tuple(frame.index)
    check('scope_inspection_does_not_claim_old_calendar_coverage', (old_day, calendar[-1]),
          research_execution_source_bounds(frames))
    check('unbounded_historical_execution_still_requires_early_calendar', True, raises_expected(
        MarketEvidenceBlocked, lambda: research_execution_dates(frames)))
    observed_calendar, observed = research_execution_dates(
        frames, start_date=calendar[1], end_date=calendar[-1])
    check('explicit_execution_scope_resolved_before_calendar_coverage', tuple(calendar[1:]), observed)
    check('explicit_execution_keeps_full_prior_session_calendar', calendar, observed_calendar)
    check('execution_scope_does_not_truncate_feature_prefix', original_index, tuple(frame.index))
    check('year_selector_does_not_extend_partial_year_tail', tuple(calendar[1:]),
          research_execution_dates(frames, start_year=2024, end_year=2024)[1])
    for label, bound in (
        ('unknown_date', 'not-a-date'), ('nat', pd.NaT),
        ('intraday', '2024-01-02 09:00'), ('timezone', '2024-01-02T00:00:00+08:00'),
    ):
        check('invalid_execution_start_' + label, True, raises_expected(
            MarketEvidenceBlocked, lambda bound=bound: research_execution_dates(
                frames, start_date=bound, end_date=calendar[-1])))
    check('explicit_uncovered_tail_is_not_clamped', True, raises_expected(
        MarketEvidenceBlocked, lambda: research_execution_dates(
            frames, start_date=calendar[1], end_date=calendar[-1] + pd.Timedelta(days=1))))

    packed = {'2330': pack_prepared_stock_data(frame)}
    context = {'all_dfs_fast': packed}
    for contexts in ([context], [context, context]):
        observed_calendar, observed = replay_service._context_execution_dates(
            iter(contexts), start_date=calendar[1], end_date=calendar[-1])
        label = 'single' if len(contexts) == 1 else 'ensemble'
        check(label + '_context_has_same_bounded_session_grid', tuple(calendar[1:]), observed)
        check(label + '_context_retains_prior_calendar', calendar, observed_calendar)
    check('schedule_default_end_keeps_original_partial_year', tuple(calendar[1:]),
          replay_service._context_execution_dates([context], start_date=calendar[1],
              default_end_date='2024-12-31')[1])
    check('schedule_explicit_uncovered_end_still_blocks', True, raises_expected(
        MarketEvidenceBlocked, lambda: replay_service._context_execution_dates(
            [context], start_date=calendar[1], end_date='2024-12-31',
            default_end_date='2024-12-31')))
    check('schedule_ceiling_cannot_hide_intraday_value_by_clamping', True, raises_expected(
        MarketEvidenceBlocked, lambda: replay_service._context_execution_dates(
            [context], start_date=calendar[1], default_end_date='2024-12-31 09:00')))

    # Execute the real shared engine on synthetic prices. A missing session in
    # the supplied legacy date list must still be in the requested market grid.
    with patch.object(replay_service, 'run_portfolio_timeline', wraps=replay_service.run_portfolio_timeline) as engine:
        result = replay_service.run_portfolio_simulation_prepared(
            packed, {}, [calendar[0], calendar[-1]], params,
            start_year=2024, start_date=calendar[1], end_date=calendar[-1], verbose=False)
    check('prepared_replay_consumes_explicit_canonical_grid', list(calendar[1:]), engine.call_args.args[2])
    check('prepared_replay_keeps_feature_history_rows', original_index,
          tuple(engine.call_args.args[0]['2330']['dates']))
    check('prepared_replay_has_both_requested_sessions', 2, len(result[0]))
    check('prepared_replay_does_not_change_input_history', original_index, tuple(frame.index))

    # Frozen end dates commonly pair with an execution start year. The engine's
    # existing year boundary must be consumed before validating old prefixes.
    with patch.object(replay_service, 'run_portfolio_timeline', wraps=replay_service.run_portfolio_timeline) as engine:
        result = replay_service.run_portfolio_simulation_prepared(
            packed, {}, [calendar[0], calendar[-1]], params,
            start_year=2024, end_date=calendar[-1], verbose=False)
    check('prepared_mixed_year_and_date_resolves_before_coverage', list(calendar[1:]), engine.call_args.args[2])
    check('prepared_mixed_year_and_date_executes_original_start', 2, len(result[0]))
    result = replay_service.run_portfolio_simulation_prepared(
        packed, {}, list(calendar), params, start_year=2024,
        start_date=calendar[1], end_year=2023, verbose=False)
    check('prepared_exact_date_preserves_existing_end_year_precedence', 2, len(result[0]))

    from core import portfolio_engine
    from services.optimizer.outer_rolling_active_replay_runtime import _run_active_replay_metrics_from_schedule_records
    record = dict(effective_date_text='2024-01-02', effective_end_date_text='2024-01-03',
                  effective_date=calendar[1].date(), year=2024, params_obj=params,
                  params_signature='synthetic-execution-scope')
    with patch.object(portfolio_engine, 'run_portfolio_timeline', wraps=portfolio_engine.run_portfolio_timeline) as engine:
        _run_active_replay_metrics_from_schedule_records(
            schedule_records=[record], contexts_by_signature={record['params_signature']: context},
            start_year=2024, end_year=2024, max_positions=1, enable_rotation=False,
            start_date='2024-01-02', end_date='2024-01-03')
    check('outer_prepared_replay_consumes_declared_scope', list(calendar[1:]), engine.call_args.args[2])
    check('outer_prepared_replay_retains_prefix', original_index,
          tuple(engine.call_args.args[0]['2330']['dates']))
    check('outer_prepared_replay_retains_calendar', calendar, engine.call_args.kwargs['trading_calendar'])
    with patch.object(portfolio_engine, 'run_portfolio_timeline', wraps=portfolio_engine.run_portfolio_timeline) as engine:
        _run_active_replay_metrics_from_schedule_records(
            schedule_records=[record], contexts_by_signature={record['params_signature']: context},
            start_year=2024, end_year=2024, max_positions=1, enable_rotation=False,
            start_date='2024-01-02', end_date='2024-12-31')
    check('outer_oos_window_keeps_original_partial_batch', list(calendar[1:]), engine.call_args.args[2])

    # A missing quote tail cannot shorten a declared original batch. The OOS
    # ceiling may intersect that declaration, never replace it with quote max.
    declared_tail = calendar[-1] + pd.Timedelta(days=1)
    tail_frame = frame.copy()
    tail_frame.attrs['execution_evaluation_end'] = str(declared_tail.date())
    tail_context = {'all_dfs_fast': {'2330': pack_prepared_stock_data(tail_frame)}}
    check('oos_window_does_not_hide_uncovered_declared_tail', True, raises_expected(
        MarketEvidenceBlocked, lambda: replay_service._context_execution_dates(
            [tail_context], start_date=calendar[1], default_end_date='2024-12-31')))
    tail_frame.attrs['exchange_calendar'] = [*calendar, declared_tail]
    tail_context = {'all_dfs_fast': {'2330': pack_prepared_stock_data(tail_frame)}}
    check('oos_window_keeps_declared_tail_without_quote', (*calendar[1:], declared_tail),
          replay_service._context_execution_dates(
              [tail_context], start_date=calendar[1], default_end_date='2024-12-31')[1])
    _check_public_wrapper_scope_dates(check, params=params, calendar=calendar, context=context)


def _check_public_wrapper_scope_dates(check, *, params, calendar, context):
    """AI: Exercise public wrappers and the real engine with declared fixture sources."""
    from contextlib import ExitStack
    from services import portfolio_replay as service

    start, end = str(calendar[1].date()), str(calendar[-1].date())
    record = dict(effective_date_text=start, effective_end_date_text=end,
                  effective_date=calendar[1].date(), year=2024, params_obj=params,
                  params_signature='synthetic-wrapper-scope')
    member = dict(params_obj=params, params_signature=record['params_signature'], member_index=1, seed=42)
    ensemble_record = {**record, 'members': [member]}
    expected_dates = [start, end]
    for mode in ('prepared', 'schedule', 'rolling_ensemble', 'static_ensemble'):
        with ExitStack() as stack:
            # Only published parameters and prepared input data are fixtures.
            # Scope validation and the portfolio engine are the real owners.
            stack.enter_context(patch.object(service, 'resolve_raw_universe_required_min_rows', return_value=None))
            stack.enter_context(patch.object(service, 'build_active_param_objects_from_payload', return_value=[record]))
            stack.enter_context(patch.object(service, '_load_contexts_for_active_schedule', return_value={start: context}))
            stack.enter_context(patch.object(service, 'build_active_param_ensemble_objects_from_payload', return_value=[ensemble_record]))
            stack.enter_context(patch.object(service, '_load_contexts_for_active_ensemble_schedule', return_value={start: [context]}))
            stack.enter_context(patch.object(service, 'get_active_param_ensemble_policy', return_value=dict(seed_count=1, min_agree=1)))
            stack.enter_context(patch.object(service, 'resolve_active_param_ensemble_mode',
                                            return_value=service.ACTIVE_PARAM_ENSEMBLE_MODE_STATIC if mode == 'static_ensemble' else 'rolling'))
            stack.enter_context(patch.object(service, 'get_active_param_ensemble_date_range', return_value=(start, end)))
            stack.enter_context(patch.object(service, 'resolve_default_portfolio_start_year', return_value=2025))
            engine = stack.enter_context(patch.object(service, 'run_portfolio_timeline', wraps=service.run_portfolio_timeline))

            def run(**overrides):
                kwargs = dict(start_year=2024, start_date=start, end_date=end, verbose=False)
                kwargs.update(overrides)
                if mode == 'prepared':
                    return service.run_portfolio_simulation_prepared(
                        context['all_dfs_fast'], {}, list(calendar), params, **kwargs)
                runner = (service.run_portfolio_simulation_with_param_schedule if mode == 'schedule'
                          else service.run_portfolio_simulation_with_param_ensemble)
                return runner('synthetic-wrapper-scope', {}, use_prepared_cache=False,
                              write_prepared_cache=False, **kwargs)

            baseline = run()
            baseline_dates = pd.to_datetime(baseline[0]['Date']).dt.strftime('%Y-%m-%d').tolist()
            check(mode + '_valid_exact_scope_unchanged', expected_dates, baseline_dates)
            for label, year in (('conflicting_year', 2025), ('later_default_year', None)):
                result = run(start_year=year)
                actual_dates = pd.to_datetime(result[0]['Date']).dt.strftime('%Y-%m-%d').tolist()
                check(mode + '_' + label + '_keeps_requested_first_session', baseline_dates, actual_dates)
                check(mode + '_' + label + '_engine_year_matches_exact_start', 2024, engine.call_args.args[3])
            for field in ('start_date', 'end_date'):
                for label, value in (('intraday', '2024-01-02 09:00'),
                                     ('timezone', '2024-01-02T00:00:00+08:00'),
                                     ('nat', pd.NaT), ('invalid', 'not-a-date')):
                    before = engine.call_count
                    check(mode + '_' + field + '_' + label + '_blocks', True,
                          raises_expected(MarketEvidenceBlocked, lambda field=field, value=value: run(**{field: value})))
                    check(mode + '_' + field + '_' + label + '_does_not_start_engine', before, engine.call_count)


def _check_rotation_and_terminal_contract(check, *, params, calendar, evidence, base, no_fill, halted):
    """Keep order outcomes separate from the original terminal accounting rule."""
    from core.backtest_finalize import finalize_open_position_at_end
    from core.entry_plans import build_position_from_entry_fill
    from core.fee_rebate import create_fee_rebate_state, SETTLEMENT_BASIS_BROKER_CASH
    from core.portfolio_exits import try_rotate_weakest_position, closeout_open_positions

    today = calendar[1]
    markets = {'2330': pack_prepared_stock_data(no_fill), '2317': pack_prepared_stock_data(base)}
    holdings = {
        ticker: build_position_from_entry_fill(100., 10, init_sl=90., init_trail=90., params=params,
                                               target_price=150., ticker=ticker)
        for ticker in markets
    }
    sold, closed, history = set(), [], []
    # The independent PIT statistics make 2330 the one frozen weakest choice.
    # Actual outcome resolution remains the shared owner, without mocks.
    with portfolio_market_context(calendar, evidence), \
         patch('core.portfolio_exits.get_pit_stats_from_index', return_value=(True, 1., .5, 10, 1.)), \
         patch('core.portfolio_exits.is_sort_value_better', return_value=True), \
         patch('core.portfolio_exits._calc_position_mark_to_market_return',
               side_effect=lambda pos, *args, **kwargs: 0. if pos['ticker'] == '2330' else 1.):
        result = try_rotate_weakest_position(
            holdings, [{'ticker': '2454', 'sort_value': 100.}], 2, True, sold, markets, today,
            {'2330': {}, '2317': {}}, params, 1000000, closed, history, True, 0, 0,
        )
    check('blocked_rotation_does_not_sell_second_choice', ['2317', '2330'], sorted(holdings))
    check('blocked_rotation_keeps_cash', 1000000, result[0])
    check('blocked_rotation_creates_no_sale_or_completed_trade', (set(), [], []), (sold, closed, history))

    terminal = no_fill.copy(deep=True)
    terminal.loc[today, ['Open', 'High', 'Low', 'Close']] = [110., 111., 109., 110.]
    initial = build_position_from_entry_fill(100., 10, init_sl=90., init_trail=90., params=params,
                                             target_price=150., ticker='2330')
    initial['last_px'] = 777.  # Deliberately stale: exact terminal Close must win.
    initial_cash = money_to_milli(params.initial_capital) - initial['cash_buy_total_milli']
    single = finalize_open_position_at_end(
        position=deepcopy(initial), final_close=110., final_date=today,
        current_capital_milli=initial_cash, current_equity_milli=initial_cash,
        peak_capital_milli=money_to_milli(params.initial_capital), max_drawdown_pct=0.,
        trade_count=0, full_wins=0, total_profit_milli=0, total_loss_milli=0,
        total_r_multiple=0., total_r_win=0., total_r_loss=0., trade_logs=[], return_logs=False,
        params=params, ticker='2330', fee_rebate_state=create_fee_rebate_state(),
        settlement_basis=SETTLEMENT_BASIS_BROKER_CASH,
    )
    terminal_closed, terminal_history = [], []
    with portfolio_market_context(calendar, evidence):
        final_cash, normal_count, extended_count = closeout_open_positions(
            {'2330': deepcopy(initial)}, initial_cash, params, terminal_history, False,
            terminal_closed, 0, 0, today, fee_rebate_state=create_fee_rebate_state(),
            all_dfs_fast={'2330': pack_prepared_stock_data(terminal)},
        )
    check('zero_volume_terminal_cash_matches_original_single_owner', single['current_capital_milli'], final_cash)
    check('zero_volume_terminal_pnl_matches_original_single_owner', single['final_trade_pnl'], terminal_closed[0]['pnl'])
    check('zero_volume_terminal_r_matches_original_single_owner', single['final_trade_r_mult'], terminal_closed[0]['r_mult'])
    check('terminal_uses_exact_observed_close_not_stale_mark', single['final_trade_exit_price'], terminal_history[0]['成交價'])
    check('zero_volume_terminal_preserves_accounting_trade_count', (1, 0), (normal_count, extended_count))
    missing_closed = []
    with portfolio_market_context(calendar, evidence):
        check('known_halt_without_terminal_price_blocks_stale_closeout', True, raises_expected(
            MarketEvidenceBlocked, lambda: closeout_open_positions(
                {'2330': deepcopy(initial)}, initial_cash, params, [], True, missing_closed, 0, 0, today,
                fee_rebate_state=create_fee_rebate_state(), all_dfs_fast={'2330': pack_prepared_stock_data(halted)},
            )))
    check('missing_terminal_price_creates_no_completed_trade', [], missing_closed)
