"""PIT masks, reservation cardinality and purity of conditional admission."""
from copy import deepcopy
from unittest import TestCase

from core.strategy_params import V16StrategyParams
from core.exact_accounting import build_buy_ledger_from_price
from core.portfolio_entry_selection import (
    reorder_candidates_for_resource_aware_quality, build_reserved_candidate_order_plan,
    select_resource_aware_action_candidates,
)


class ConditionalPositiveScopeCases(TestCase):
    policies = ('resource-aware-continuous-score-constrained-optimal',
                'resource-aware-continuous-score-no-k-no-r0')

    def rows(self, policy, probabilities=(.1, .9), scope=True):
        params = V16StrategyParams(min_entry_notional=0., fixed_risk=.01)
        rows = []
        for i, p in enumerate(probabilities):
            options = dict(positive_dl_id='independent_pit_classifier',
                           positive_score_column='positive_p_positive',
                           positive_probability_threshold=.5, selection_only=True)
            if scope:
                options['positive_gate_scope'] = 'multi_reservation_v1'
            qty=1000; price=100.
            ledger=build_buy_ledger_from_price(price,qty,params)
            rows.append(dict(ticker=str(2300+i), qty=qty, limit_px=price, init_sl=90.,
                init_trail=90., proj_cost_milli=ledger['cash_buy_total_milli'], params_obj=params,
                sizing_capital=1_000_000., is_orderable=True, use_breakout_quality_ranking=True,
                breakout_quality_score=.9-i*.1, breakout_quality_ranking_policy=policy,
                breakout_quality_ranking_options=options,
                breakout_quality_rank=dict(available=True, score=.9-i*.1,
                    score_date='2021-01-04', positive_available=True,
                    positive_score_date='2021-01-04', positive_probability=p),
                origin_evidence={'unchanged':[1,{'date':'2021-01-04'}]}))
        return rows,params

    def select(self, rows, params, cash=500_000., slots=10):
        before=deepcopy(rows); params_before=deepcopy(params)
        order, diag=reorder_candidates_for_resource_aware_quality(rows,
            available_cash=cash,sizing_equity=1_000_000.,pre_market_occupied=10-slots,
            max_positions=10,params=params)
        self.assertEqual(rows,before);self.assertEqual(params,params_before)
        plan=build_reserved_candidate_order_plan(select_resource_aware_action_candidates(order,diag),
            available_cash=cash,sizing_equity=1_000_000.,free_slots=slots,params=params)
        return order,diag,plan

    def signature(self, result):
        order,diag,plan=result
        return ([r['ticker'] for r in order],
                [(r['ticker'],p['qty'],p['limit_price'],p['reserved_cost_milli'])
                 for r,p in zip(plan['selected_rows'],plan['selected_plans'])],
                plan['reserved_cost_milli'],diag.get('baseline_selected_count'),
                diag.get('baseline_reserved_cost_milli'))

    def test_zero_cash_or_slots_is_always_gate_equivalent_and_pure(self):
        for policy in self.policies:
            for cash,slots in [(0.,10),(500_000.,0)]:
                with self.subTest(policy=policy,cash=cash,slots=slots):
                    rows,p=self.rows(policy);new=self.select(rows,p,cash,slots)
                    old,_=self.rows(policy,scope=False)
                    self.assertEqual(new[1]['positive_gate_preview_count'],0)
                    self.assertEqual(new[2]['selected_count'],0)
                    self.assertEqual(self.signature(new),self.signature(self.select(old,p,cash,slots)))

    def test_one_feasible_order_bypasses_only_probability_and_keeps_original_size(self):
        for policy in self.policies:
            for prob in [.1,.5]:
                with self.subTest(policy=policy,prob=prob):
                    rows,p=self.rows(policy,(prob,))
                    new=self.select(rows,p)
                    self.assertEqual(new[1]['positive_gate_preview_count'],1)
                    self.assertFalse(new[1]['positive_gate_applied'])
                    self.assertEqual(new[2]['selected_count'],1)
                    self.assertEqual(new[2]['selected_plans'][0]['qty'],1000)
                    old,_=self.rows(policy,(prob,),scope=False)
                    self.assertEqual(self.select(old,p)[2]['selected_count'],0)

    def test_count_is_reservation_count_not_candidate_count_or_future_fill_count(self):
        for policy in self.policies:
            rows,p=self.rows(policy)
            result=self.select(rows,p,slots=1)
            self.assertEqual(len(rows),2)
            self.assertEqual(result[1]['positive_gate_preview_count'],1)
            self.assertEqual(result[2]['selected_rows'][0]['ticker'],'2300')

    def test_multiple_feasible_orders_equal_original_always_gate(self):
        for policy in self.policies:
            rows,p=self.rows(policy);new=self.select(rows,p)
            old,_=self.rows(policy,scope=False)
            self.assertEqual(new[1]['positive_gate_preview_count'],2)
            self.assertTrue(new[1]['positive_gate_applied'])
            self.assertEqual(self.signature(new),self.signature(self.select(old,p)))
            self.assertEqual([r['ticker'] for r in new[2]['selected_rows']],['2301'])

    def test_missing_or_misaligned_scores_remain_closed_at_one_slot(self):
        for policy in self.policies:
            for field,value in [('positive_available',False),('positive_probability',None),
                                ('positive_probability',float('inf')),('positive_score_date','2021-01-05'),
                                ('available',False)]:
                with self.subTest(policy=policy,field=field,value=value):
                    rows,p=self.rows(policy,(.1,));rows[0]['breakout_quality_rank'][field]=value
                    result=self.select(rows,p,slots=1)
                    self.assertEqual(result[1]['positive_gate_preview_count'],0)
                    self.assertEqual(result[2]['selected_count'],0)
            rows,p=self.rows(policy,(.1,));rows[0]['breakout_quality_score']=None
            self.assertEqual(self.select(rows,p)[2]['selected_count'],0)

    def test_unknown_or_mixed_scope_is_rejected(self):
        rows,p=self.rows(self.policies[0])
        rows[0]['breakout_quality_ranking_options'].pop('positive_gate_scope')
        with self.assertRaises(ValueError):self.select(rows,p)
        rows,p=self.rows(self.policies[0]);rows[0]['breakout_quality_ranking_options']['positive_gate_scope']='other'
        with self.assertRaises(ValueError):self.select(rows,p)
