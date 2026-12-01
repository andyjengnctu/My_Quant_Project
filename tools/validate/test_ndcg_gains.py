"""Independent gain geometry, PIT isolation, legacy and optimizer invariants."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from core.breakout_quality_runtime import (
    ContinuousRankerNDCGGainPolicy, ContinuousRankerObjectivePolicy,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG as NDCG,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE as WITHIN,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING,
)
from filters.breakout_quality.ndcg_gains import build_ndcg_gains
from filters.breakout_quality.phase_supervision import build_phase_supervision
from services.breakout_quality import train_continuous_ranker as trainer


class NDCGGainCases(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_gain_formula_scope_and_invalid_truth_are_not_repaired(self):
        policy = ContinuousRankerNDCGGainPolicy('raw_r_plus_one')
        raw = np.array([5., .5, .4, -1., np.nan], np.float32)
        gain = build_ndcg_gains(policy, raw, np.arange(4))
        np.testing.assert_array_equal(gain[:4], 1 + raw[:4].astype(np.float64))
        np.testing.assert_allclose(gain[:4], [6., 1.5, 1.4, 0.], rtol=1e-8)
        self.assertTrue(np.isnan(gain[4]))
        # A common rank-discount delta and IDCG leave exactly the raw gap ratio.
        weights = np.array([gain[0]-gain[1], gain[1]-gain[2]]) * .25 / 7
        self.assertAlmostEqual(weights[0]/weights[1], 45., places=5)
        for bad, error in ((-1.001, ValueError), (np.inf, FloatingPointError), (np.nan, FloatingPointError)):
            with self.assertRaises(error):
                build_ndcg_gains(policy, np.array([bad]), np.array([0]))
        with self.assertRaisesRegex(ValueError, 'isolated'):
            build_ndcg_gains(policy, np.array([0., 1.]), np.array([0]))
        with self.assertRaises(ValueError):
            build_ndcg_gains(policy, raw, np.array([0, 0]))
        self.assertIsNone(build_ndcg_gains(None, None, None))
        with self.assertRaises(ValueError):
            ContinuousRankerNDCGGainPolicy('percentile_times_magic_weight')
        with self.assertRaises(ValueError):
            ContinuousRankerObjectivePolicy(pairwise_reduction='equal_pair_mean', ndcg_gain=policy)

    def test_phase_external_labels_and_maturity_cannot_affect_gains_or_metrics(self):
        table = pd.DataFrame({'date': ['2019-01-01']*4,
                              'label_eval_end_date': ['2019-03-01']*3+['2021-01-01']})
        raw = np.array([5., .5, -1., 999.], np.float32)
        kw = dict(source_ids=np.arange(3), consumer_ids=np.arange(3), cutoff='2020-01-01',
                  phase='inner_train', target_id='synthetic_raw_r', target_contract={'horizon':40})
        phase = build_phase_supervision(table, raw, **kw)
        raw[3] = -9999
        poisoned = build_phase_supervision(table, raw, **kw)
        policy = ContinuousRankerNDCGGainPolicy('raw_r_plus_one')
        np.testing.assert_array_equal(build_ndcg_gains(policy, phase.raw_target, phase.source_ids),
                                      build_ndcg_gains(policy, poisoned.raw_target, poisoned.source_ids))
        np.testing.assert_array_equal(phase.percentile_target, poisoned.percentile_target)
        np.testing.assert_array_equal(phase.percentile_target[:3], [1., .5, 0.])
        with self.assertRaisesRegex(ValueError, 'legal'):
            build_phase_supervision(table, raw, **{**kw, 'consumer_ids':np.arange(4)})

    def test_full_list_loss_gradient_and_mask_match_independent_scalar_oracle(self):
        pct = torch.tensor([1., 2/3, 1/3, 0., 0., .5, .5, 1.])
        gains = np.array([6., 1.5, 1.4, 0., 0., 2., 2., 40.])
        member = np.array([True, True, True, False, False, True, True, True])
        dates = pd.to_datetime(['2020-01-01']*4+['2020-01-02']*4)
        scores = torch.tensor([.2, -.3, .8, .9, -.1, .7, .3, .5], requires_grad=True)
        actual, count = trainer._pairwise_logistic_loss(torch, scores, pct, dates, reduction=NDCG,
            ndcg_gains=gains, pair_partition_membership=member, pair_partition_relation=WITHIN)
        independent = scores.detach().clone().requires_grad_()
        numerator, denominator = [], []
        for start in (0, 4):
            discount = (1/torch.log2(torch.arange(1, 5, dtype=torch.float32)+1)).numpy()
            order = np.argsort(-independent[start:start+4].detach().numpy(), kind='stable')
            by_item = np.empty(4); by_item[order] = discount
            g = gains[start:start+4]
            idcg = sum(sorted(g, reverse=True)*discount)
            for left in range(4):
                for right in range(left+1, 4):
                    a,b = start+left,start+right
                    if not (member[a] and member[b]) or pct[a] == pct[b]:
                        continue
                    weight = abs(g[left]-g[right])*abs(by_item[left]-by_item[right])/idcg
                    numerator.append(weight*torch.nn.functional.softplus(-torch.sign(pct[a]-pct[b])*(independent[a]-independent[b])))
                    denominator.append(weight)
        expected = torch.stack(numerator).sum()/sum(denominator)
        self.assertEqual(count, len(denominator))
        torch.testing.assert_close(actual, expected.double(), rtol=1e-6, atol=1e-8)
        actual.backward(); expected.backward()
        torch.testing.assert_close(scores.grad, independent.grad, rtol=1e-6, atol=1e-8)
        self.assertTrue(torch.equal(scores.grad[~member], torch.zeros(2)))
        sublist,_ = trainer._pairwise_logistic_loss(torch,scores[member],pct[member],dates[member],
                                                   reduction=NDCG,ndcg_gains=gains[member])
        self.assertGreater(abs(float(actual.detach()-sublist.detach())), 1e-5)

    def test_zero_ties_invalid_and_extreme_gains_are_finite_or_fail_fast(self):
        date = ['2020-01-01']*3
        scores = torch.tensor([.3, -.4, .1], requires_grad=True)
        pct = torch.tensor([0., .5, 1.])
        self.assertEqual(trainer._pairwise_logistic_loss(torch,scores,pct,date,reduction=NDCG,ndcg_gains=[0.,0.,0.]),(None,0))
        self.assertEqual(trainer._pairwise_logistic_loss(torch,scores,torch.ones(3),date,reduction=NDCG,ndcg_gains=[2.,2.,2.]),(None,0))
        for g,error in (([0.,np.inf,2.],FloatingPointError),([np.nan,0.,0.],FloatingPointError),([-1.,2.,3.],ValueError)):
            with self.assertRaises(error):
                trainer._pairwise_logistic_loss(torch,scores,pct,date,reduction=NDCG,ndcg_gains=g)
        extreme = [0., float(np.finfo(np.float32).max)/2, float(np.finfo(np.float32).max)]
        loss,count = trainer._pairwise_logistic_loss(torch,scores,pct,date,reduction=NDCG,ndcg_gains=extreme)
        self.assertEqual(count,3); self.assertTrue(torch.isfinite(loss))
        loss.backward(); self.assertTrue(torch.isfinite(scores.grad).all())
        a,_ = trainer._pairwise_logistic_loss(torch,scores,pct,date,reduction=NDCG)
        b,_ = trainer._pairwise_logistic_loss(torch,scores,pct,date,reduction=NDCG,ndcg_gains=None)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(torch.autograd.grad(a,scores)[0],torch.autograd.grad(b,scores)[0]))

    def test_registered_gain_persists_in_fit_and_reaches_loss_without_changing_target(self):
        from core.breakout_quality_registry import SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES, get_breakout_quality_experiment_profile
        from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
        from filters.breakout_quality.ranker_training_contract import training_semantics
        from services.breakout_quality.fitted_model_artifacts import fold_training_identity
        for name in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES:
            profile = get_breakout_quality_experiment_profile(name)
            recipe = get_continuous_ranker_execution_recipe(name)
            policy = recipe.objective_policy.ndcg_gain
            if policy is None:
                self.assertNotIn('ndcg_gain',profile.as_manifest_payload())
                self.assertNotIn('ndcg_gain',recipe.as_dict())
                continue
            self.assertEqual(profile.as_manifest_payload()['ndcg_gain'],policy.as_dict())
            self.assertEqual(training_semantics(profile)['pairwise_contract']['ndcg_gain'],policy.as_dict())
            self.assertNotEqual(fold_training_identity({'experiment_settings':profile.as_manifest_payload()}),
                fold_training_identity({'experiment_settings':replace(profile,ndcg_gain=None).as_manifest_payload()}))
            target = np.array([0., .5, 1.], np.float32)
            raw = np.array([-1., .5, 5.], np.float32)
            args = SimpleNamespace(batch_size=128,seed=42,gradient_clip_norm=1.,train_prefetch_batches=0)
            with patch.object(trainer,'build_pair_membership',return_value=np.ones(3,bool)), patch.object(trainer,'_train_epoch',return_value=.2) as epoch:
                trainer._train_ranker_fitting_epoch(torch,None,None,object(),None,np.arange(3),target,
                    pd.Series(['2020-01-01']*3),profile=profile,execution_recipe=recipe,args=args,
                    plan=None,grad_scaler=None,epoch=1,raw_r_loss_name=None,raw_r_delta=None,
                    adaptive_horizon_target_provider=None,raw_training_target=raw)
            self.assertIs(epoch.call_args.args[6],target)
            np.testing.assert_array_equal(epoch.call_args.kwargs['ndcg_gains'],[0.,1.5,6.])

    def test_zero_idcg_batch_keeps_forward_but_does_not_step_adam(self):
        class Table(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.logits=torch.nn.Parameter(torch.arange(12,dtype=torch.float32).reshape(6,2)/10); self.ids=[]
            def forward(self,x,_context):
                ids=x[:,0,0].long(); self.ids.append(ids.tolist()); return self.logits[ids]
        plan=trainer.resolve_torch_execution_plan(torch,requested_device='cpu',mixed_precision=False,
            mixed_precision_dtype='auto',deterministic_algorithms=True,allow_tf32=False)
        dates=pd.Series(pd.to_datetime(['2020-01-01']*3+['2020-01-02']*3))
        model=Table(); optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.1)
        optimizer.step=Mock(wraps=optimizer.step)
        loss=trainer._train_epoch(torch,model,optimizer,np.arange(6,dtype=np.float32).reshape(6,1,1),
            np.empty((6,0),np.float32),np.arange(6),np.array([0.,.5,1.]*2,np.float32),dates,
            training_objective=TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING,batch_size=3,seed=43,
            gradient_clip_norm=0.,plan=plan,grad_scaler=None,pairwise_reduction=NDCG,
            ndcg_gains=np.array([0.,0.,0.,0.,1.5,6.]),pair_partition_membership=np.ones(6,bool),pair_partition_relation=WITHIN)
        self.assertTrue(np.isfinite(loss)); self.assertEqual(optimizer.step.call_count,1)
        self.assertEqual(model.ids,[b.tolist() for b in trainer._date_coherent_batches(np.arange(6),dates,batch_size=3,seed=43)])
