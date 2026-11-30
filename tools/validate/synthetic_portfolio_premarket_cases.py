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
    summary['market_replay_executed'] = False
    return results,summary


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
