"""Real debug-report parity on explicitly constructed session evidence."""
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from core.backtest_core import run_v16_backtest
from core.exact_accounting import round_money_for_display
from core.market_data_premarket_policy import MarketEvidenceBlocked
from core.strategy_params import V16StrategyParams
from services.trade_analysis.trade_log import run_debug_analysis
from .checks import make_synthetic_validation_params
from .synthetic_portfolio_market import declare_synthetic_frame_market


class DebugPremarketReportTests(unittest.TestCase):
    def fixture(self, *, missing_halt=False, emerging=False):
        calendar = pd.date_range('2024-01-01', periods=5, freq='D')
        frame = pd.DataFrame(dict(Open=[100.,100.,105.,105.,105.],
                                  High=[101.,101.,110.,110.,106.],
                                  Low=[99.,99.,104.,104.,104.],
                                  Close=[100.,100.,105.,105.,105.],
                                  Volume=[1000.]*5), index=calendar)
        _, receipt = declare_synthetic_frame_market({'2330':frame}, calendar=calendar)
        if emerging:
            receipt['memberships'][0]['market'] = 'emerging'
        if missing_halt:
            receipt['sources']['resume_original'] = {**receipt['sources']['synthetic_original'],
                'source_sha256':'b'*64, 'original_published_at':'2024-01-04T16:00:00+08:00'}
            receipt['announcements'] = [
                dict(record_id='halt', source_id='synthetic_original', stock_id='2330', kind='suspend',
                     effective_from='2024-01-04', effective_through='2024-01-04', full_session=True),
                dict(record_id='resume', source_id='resume_original', stock_id='2330', kind='resume',
                     effective_from='2024-01-05', resumes_event_id='halt'),
            ]
            frame = frame.drop(calendar[3])
        frame.attrs['premarket_evidence'] = receipt
        params = make_synthetic_validation_params(V16StrategyParams(), tp_percent=0.)
        params.atr_times_init = 2.
        params.atr_times_trail = 1.
        signals = (np.full(len(frame),10.), np.array([True]+[False]*(len(frame)-1)),
                   np.array([day == calendar[2] for day in frame.index]), np.full(len(frame),100.))
        return frame, params, signals, calendar

    def analyze(self, frame, params, signals, *, chart=True):
        stats, trades = run_v16_backtest(frame.copy(),params,return_logs=True,
                                       precomputed_signals=signals,ticker='2330')
        with TemporaryDirectory() as tmp:
            report = run_debug_analysis(frame.copy(),'2330',params,output_dir=tmp,
                       export_excel=False,export_chart=False,return_chart_payload=chart,
                       verbose=False,precomputed_signals=signals)
        return stats, trades, report

    def test_emerging_membership_excludes_actual_debug_buys_and_orders(self):
        frame, params, signals, _ = self.fixture(emerging=True)
        stats, trades, report = self.analyze(frame,params,signals)
        self.assertEqual(stats['trade_count'],0)
        self.assertEqual(trades,[])
        self.assertIsNone(report['trade_logs_df'])
        self.assertFalse(report['chart_payload']['marker_groups'].get('買進'))

    def test_known_halt_runs_prior_management_and_matches_real_core_report(self):
        frame, params, signals, calendar = self.fixture(missing_halt=True)
        stats, trades, report = self.analyze(frame,params,signals)
        records = report['trade_logs_df'].to_dict('records')
        self.assertEqual([r['動作'] for r in records], ['買進','錯失賣出','指標賣出'])
        self.assertEqual([r['日期'] for r in records], ['2024-01-02','2024-01-04','2024-01-05'])
        self.assertEqual(records[1]['設定停損價'],100.)
        self.assertTrue(pd.isna(records[1]['成交價']))
        self.assertEqual(records[1]['股數'],records[0]['股數'])
        self.assertEqual(stats['missed_sells'],1)
        self.assertEqual(stats['trade_count'],len(trades))
        self.assertEqual(str(trades[0]['exit_date'])[:10],records[-1]['日期'])
        self.assertEqual(round_money_for_display(trades[0]['pnl']),sum(r['單筆實質損益'] for r in records))
        self.assertEqual(len(report['chart_payload']['x']),len(frame))
        self.assertEqual(sum(row['signal_type']=='sell' for row in report['chart_payload']['signal_annotations']),1)
        self.assertEqual(len(frame),len(calendar)-1)  # No synthetic halt candle.
        _, _, no_chart = self.analyze(frame,params,signals,chart=False)
        pd.testing.assert_frame_equal(report['trade_logs_df'],no_chart['trade_logs_df'])

    def test_necessary_unknown_gap_blocks_before_report_export(self):
        frame, params, signals, _ = self.fixture(missing_halt=True)
        frame.attrs['premarket_evidence'] = deepcopy(frame.attrs['premarket_evidence'])
        frame.attrs['premarket_evidence']['announcements'] = []
        with self.assertRaises(MarketEvidenceBlocked):
            self.analyze(frame,params,signals)

    def test_declared_terminal_uses_exact_scope_close_not_future_suffix(self):
        frame, params, signals, _ = self.fixture()
        frame.attrs['execution_evaluation_end'] = '2024-01-03'
        frame.loc['2024-01-05',['Open','High','Low','Close']] = [200.,201.,199.,200.]
        stats, trades, report = self.analyze(frame,params,signals)
        records = report['trade_logs_df'].to_dict('records')
        self.assertEqual(records[-1]['動作'],'期末強制結算')
        self.assertEqual(records[-1]['日期'],'2024-01-03')
        self.assertEqual(records[-1]['成交價'],105.)
        self.assertEqual(round_money_for_display(trades[0]['pnl']),sum(r['單筆實質損益'] for r in records))
        self.assertEqual(stats['trade_count'],1)

    def test_late_full_session_notice_keeps_premarket_order_and_missed_report(self):
        frame, params, signals, calendar = self.fixture()
        receipt = deepcopy(frame.attrs['premarket_evidence'])
        receipt['sources']['late_stop'] = {**receipt['sources']['synthetic_original'],
            'source_sha256':'c'*64, 'original_published_at':'2024-01-02T09:00:00+08:00'}
        receipt['sources']['resume_original'] = {**receipt['sources']['synthetic_original'],
            'source_sha256':'b'*64, 'original_published_at':'2024-01-02T16:00:00+08:00'}
        receipt['announcements'] = [
            dict(record_id='halt',source_id='late_stop',stock_id='2330',kind='suspend',
                 effective_from='2024-01-02',effective_through='2024-01-02',full_session=True),
            dict(record_id='resume',source_id='resume_original',stock_id='2330',kind='resume',
                 effective_from='2024-01-03',resumes_event_id='halt'),
        ]
        frame = frame.drop(calendar[1])
        frame.attrs['premarket_evidence'] = receipt
        signals = tuple(values[[0,2,3,4]] for values in signals)
        stats, _, report = self.analyze(frame,params,signals)
        records = report['trade_logs_df'].to_dict('records')
        self.assertEqual((records[0]['日期'],records[0]['動作']),('2024-01-02','錯失買進'))
        self.assertTrue(pd.isna(records[0]['成交價']))
        self.assertGreater(records[0]['股數'],0)
        self.assertEqual(sum(r['動作'].startswith('錯失買進') for r in records),stats['missed_buys'])
        self.assertEqual(len(report['chart_payload']['x']),4)

    def test_terminal_zero_volume_close_keeps_canonical_accounting(self):
        frame, params, signals, _ = self.fixture()
        frame.loc[frame.index[-1],'Volume'] = 0.
        signals = (signals[0],signals[1],np.zeros(len(frame),dtype=bool),signals[3])
        stats, trades, report = self.analyze(frame,params,signals)
        records = report['trade_logs_df'].to_dict('records')
        self.assertEqual(records[-1]['動作'],'期末強制結算')
        self.assertEqual(records[-1]['成交價'],105.)
        self.assertEqual(round_money_for_display(trades[0]['pnl']),sum(r['單筆實質損益'] for r in records))
        self.assertEqual(stats['trade_count'],1)

    def test_missing_required_terminal_quote_remains_blocked(self):
        frame, params, signals, _ = self.fixture(missing_halt=True)
        frame.attrs['execution_evaluation_end'] = '2024-01-04'
        with self.assertRaises(MarketEvidenceBlocked):
            self.analyze(frame,params,signals)

    def test_prefill_wrapper_retains_gap_management_without_new_candle_index(self):
        from core.entry_plans import build_normal_entry_plan
        from core.market_data_premarket_policy import SessionPathEvidence, get_premarket_evidence_context
        from core.trade_lifecycle import build_prefill_lifecycle_timeline_from_plans
        frame, params, signals, calendar = self.fixture(missing_halt=True)
        plan = build_normal_entry_plan(100.,10.,params.initial_capital,params,ticker='2330',trade_date=calendar[1])
        plan.update(signal_date=calendar[0],information_date=calendar[0],stop_price=plan['init_sl'],
                    tp_price=plan['target_price'],planned_qty=plan['qty'])
        timeline = build_prefill_lifecycle_timeline_from_plans(
            date_labels=frame.index,open_values=frame.Open,high_values=frame.High,low_values=frame.Low,
            close_values=frame.Close,volume_values=frame.Volume,atr_values=signals[0],sell_signals=signals[2],
            plans=[plan],params=params,session_frame=frame,
            session_evidence=SessionPathEvidence(tuple(calendar),frame,get_premarket_evidence_context(frame),'2024-01-05'))
        self.assertEqual(list(timeline),[0,1,2,3])
        halted = timeline.completed_session_rows['2024-01-04']
        self.assertFalse(halted['quote_available'])
        self.assertEqual(halted['stop_price'],100.)
        self.assertEqual(halted['execution_unavailable_reason'],'VERIFIED_FULL_SESSION_NO_EXECUTION')
