"""Numerical/PIT/domain invariants of the reusable joint distribution capability."""
from unittest import TestCase, main
import math
import numpy as np

from core.distributional_survival import LOGNORMAL_ASINH as capability, expected_money, normal_log_cell


class DistributionalSurvivalCases(TestCase):
    def test_narrow_and_extreme_normal_cells_against_high_precision(self):
        import torch
        import mpmath as mp
        mp.mp.dps=90
        for m,w in [(0.,1e-12),(8.,1e-8),(-40.,1e-6),(0.,3.),(20.,.2)]:
            # Integrating the local density avoids subtractive reference error.
            mm,ww=mp.mpf(m),mp.mpf(w)
            reference=mp.log(mp.quad(lambda x: mp.exp(-x*x/2)/mp.sqrt(2*mp.pi),[mm-ww/2,mm+ww/2]))
            actual=normal_log_cell(torch,torch.tensor([m],dtype=torch.float64),torch.tensor([w],dtype=torch.float64)).item()
            self.assertAlmostEqual(actual,float(reference),places=8)

    def test_event_money_gradients_and_censor_no_money_gradient(self):
        import torch
        v=torch.tensor([[3.,.5,.2,.1,.5],[3.,.5,.2,.1,.5]],dtype=torch.float64,requires_grad=True)
        target=torch.tensor([[1.,10.,1234567.],[-1.,35.,float('nan')]],dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda x: capability.loss(torch,x,target,scale=2000.),(v,),eps=1e-5,atol=1e-5))
        capability.loss(torch,v,target,scale=2000.).backward()
        np.testing.assert_array_equal(v.grad[1,2:].numpy(),[0.,0.,0.])
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_duration_moments_complete_tail_signed_mean_and_precision(self):
        from scipy.special import ndtr
        for beta in [-.8,0.,.8]:
            output=np.array([[3.,.5,.2,beta,.5]])
            actual,proof=expected_money(output,2000.,return_diagnostics=True)
            t=np.arange(1,100001,dtype=float)
            h=lambda x:np.arcsinh(np.arcsinh(x))
            st=np.logaddexp(0,h(.5))+.0001;mu=h(3.)
            pmf=ndtr((np.log(t)-mu)/st)-ndtr((np.log(np.maximum(t-1,1))-mu)/st)
            pmf[0]=ndtr(-mu/st)
            truth=2000.*np.exp(.5*st*st)*np.sum(pmf*np.sinh(h(.2)+h(beta)*np.log(t)))
            self.assertLessEqual(abs(actual[0]-truth),proof['duration_integration_error_bound_twd']+1e-6)
        values=expected_money(np.array([[3.,.5,.2,.1,.5],[3.,.5,-.2,-.1,.5]]),2000.)
        self.assertGreater(values[0],0);self.assertLess(values[1],0)
        self.assertAlmostEqual(values[0],-values[1],places=8)

    def test_invalid_targets_are_not_imputed(self):
        import torch
        for target in [[[1.,0.,1.]],[[1.,2.5,1.]],[[1.,3.,float('nan')]],[[1.,3.,.5]],[[float('nan'),3.,1.]],[[2.,3.,1.]]]:
            with self.assertRaises(ValueError):
                capability.loss(torch,torch.zeros(1,5),torch.tensor(target),scale=2000.)

    def test_heavy_duration_moment_retains_tail_and_converges_within_bound(self):
        invh=lambda v:np.sinh(np.sinh(v))
        inv=lambda v:invh(np.log(np.expm1(v-.0001)))
        output=np.array([[0.,inv(1.766),0.,invh(1.68),inv(1.359)]])
        ordinary,proof=expected_money(output,2500.,locations=(4.031,-.9375),return_diagnostics=True)
        tighter,reference=expected_money(output,2500.,locations=(4.031,-.9375),tolerance=1e-6,return_diagnostics=True)
        self.assertLessEqual(abs(ordinary[0]-tighter[0]),proof['combined_numeric_error_budget_twd']+reference['combined_numeric_error_budget_twd'])
        self.assertGreater(proof['maximum_residual_absolute_moment_share'],.5)
        self.assertLess(proof['maximum_integration_boundary'],1048576)

    def test_all_finite_float32_parameter_corners_keep_finite_signed_expectation(self):
        import itertools
        extreme=float(np.finfo(np.float32).max)
        output=np.array(list(itertools.product((-extreme,extreme),repeat=5)))
        value,proof=expected_money(output,1e6,locations=(8.,.8),return_diagnostics=True)
        self.assertTrue(np.isfinite(value).all())
        self.assertTrue((value<0).any() and (value>0).any())

    def test_signed_domain_is_explicit_and_historical_models_stay_bounded(self):
        from filters.breakout_quality.ranking_score_store import validate_continuous_ranker_score_values
        validate_continuous_ranker_score_values([-10000.,0.,10000.],experiment_profile='daily_universal_formal_mintrade_lognormal_asinh_v1',column='model_score',label='test')
        with self.assertRaises(ValueError):
            validate_continuous_ranker_score_values([-1.],experiment_profile='daily_universal_formal_mintrade_fullcycle_netpnl_per_seed_full_list_ndcg_pairwise',column='model_score',label='test')

    def test_signed_primary_survives_signal_continuation_without_probability_relaxation(self):
        from core.extended_signals import attach_breakout_quality_rank,resolve_breakout_quality_rank
        from core.portfolio_entry_selection_common import _candidate_continuous_score
        for value in (-12345.678,0.,9876543210.123):
            payload={'available':True,'score':value,'score_date':'2021-01-04','score_source':'selection_point_in_time',
                     'experiment_profile':'daily_universal_formal_mintrade_lognormal_asinh_v1'}
            state={};attach_breakout_quality_rank(state,payload)
            self.assertEqual(resolve_breakout_quality_rank(state)['score'],value)
            candidate=dict(state,breakout_quality_score=resolve_breakout_quality_rank(state)['score'])
            self.assertEqual(_candidate_continuous_score(candidate),value)
        for patch in ({'score':float('inf')},{'score':-.1,'score_column':'raw_safety_score'},
                      {'score':-.1,'experiment_profile':'daily_universal_formal_mintrade_fullcycle_netpnl_per_seed_full_list_ndcg_pairwise'}):
            with self.assertRaises(ValueError):
                attach_breakout_quality_rank({},dict(payload,**patch))


if __name__=='__main__':
    main(verbosity=2)
