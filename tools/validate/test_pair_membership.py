"""Shared pair-subset math preserves full-list geometry and update semantics."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch

from core.breakout_quality_runtime import (
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG as NDCG,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE as WITHIN,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
)
from filters.breakout_quality.pairwise_confidence_ranking import probabilistic_pairwise_loss
from services.breakout_quality import train_continuous_ranker as trainer


class EndpointPairMembershipCases(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_masked_loss_and_gradient_use_full_day_ranks_gains_and_idcg(self):
        dates = pd.to_datetime(['2020-01-01'] * 4 + ['2020-01-02'] * 4)
        gains = torch.tensor([.0, .3, .7, 1., .1, .4, .6, .9])
        margins = torch.tensor([.6, -.4, .1, .8, -.1, .7, .3, .5], requires_grad=True)
        member = np.array([True, True, True, False, False, True, True, True])
        actual, count = trainer._pairwise_logistic_loss(
            torch, margins, gains, dates, reduction=NDCG,
            pair_partition_membership=member, pair_partition_relation=WITHIN,
        )
        independent = margins.detach().clone().requires_grad_()
        weighted, weights = [], []
        for start in (0, 4):
            day_gains, day_scores = gains[start:start+4], independent[start:start+4]
            discount = 1 / torch.log2(torch.arange(1, 5, dtype=torch.float32) + 1)
            by_item = torch.empty_like(discount)
            by_item[torch.argsort(day_scores.detach(), descending=True, stable=True)] = discount
            idcg = torch.dot(torch.sort(day_gains, descending=True).values, discount)
            for left in range(4):
                for right in range(left + 1, 4):
                    if not (member[start+left] and member[start+right]) or day_gains[left] == day_gains[right]:
                        continue
                    weight = abs(day_gains[left] - day_gains[right]) * abs(by_item[left] - by_item[right]) / idcg
                    weights.append(weight)
                    weighted.append(weight * torch.nn.functional.softplus(-torch.sign(day_gains[left] - day_gains[right]) * (day_scores[left] - day_scores[right])))
        expected = torch.stack(weighted).sum() / torch.stack(weights).sum()
        self.assertEqual(count, len(weights))
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        actual.backward(); expected.backward()
        torch.testing.assert_close(margins.grad, independent.grad, rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.equal(margins.grad[~member], torch.zeros(2)))
        # A candidate sublist changes full-day geometry and must not be used.
        sublist, _ = trainer._pairwise_logistic_loss(torch, margins[member], gains[member], dates[member], reduction=NDCG)
        self.assertGreater(abs(float(actual.detach() - sublist.detach())), 1e-5)

    def test_all_members_are_bitwise_legacy_and_no_members_have_no_loss(self):
        dates = pd.to_datetime(['2020-01-01'] * 4)
        margins = torch.tensor([.3, .1, -.2, .8], requires_grad=True)
        gains = torch.tensor([0., .5, .5, 1.])
        legacy, pairs = trainer._pairwise_logistic_loss(torch, margins, gains, dates, reduction=NDCG)
        masked, masked_pairs = trainer._pairwise_logistic_loss(torch, margins, gains, dates, reduction=NDCG, pair_partition_membership=np.ones(4, bool), pair_partition_relation=WITHIN)
        self.assertEqual(pairs, masked_pairs)
        self.assertTrue(torch.equal(legacy, masked))
        self.assertTrue(torch.equal(torch.autograd.grad(legacy, margins)[0], torch.autograd.grad(masked, margins)[0]))
        self.assertEqual(trainer._pairwise_logistic_loss(torch, margins, gains, dates, reduction=NDCG, pair_partition_membership=np.zeros(4, bool), pair_partition_relation=WITHIN), (None, 0))

    def test_bernoulli_membership_masks_the_pair_sum_and_count_with_original_gradients(self):
        dates = pd.to_datetime(['2020-01-01'] * 4 + ['2020-01-02'] * 3)
        target = torch.tensor([0., 1., 1., float('nan'), 3., 2., -1.])
        z = torch.tensor([[.3,.1],[-.2,.7],[.4,-.3],[.6,.2],[-.5,.8],[.7,-.6],[.1,.2]], requires_grad=True)
        member = np.array([True, True, False, True, True, False, True])
        actual, count = probabilistic_pairwise_loss(torch,z,target,dates,
            pair_partition_membership=member,pair_partition_relation=WITHIN)
        independent = z.detach().clone().requires_grad_()
        # Exactly two strict pairs, one on each date. All other rows still forward.
        terms = []
        for i,j in ((0,1),(4,6)):
            u,v = independent[:,0],independent[:,1]
            logit = (u[i]-u[j]) + u[i]*v[j]-v[i]*u[j]
            terms.append(torch.nn.functional.binary_cross_entropy_with_logits(logit,(target[i]>target[j]).float()))
        expected = torch.stack(terms).mean()
        self.assertEqual(count,2)
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,independent)[0],rtol=1e-6,atol=1e-7)
        legacy,n = probabilistic_pairwise_loss(torch,z,target,dates)
        all_masked,m = probabilistic_pairwise_loss(torch,z,target,dates,
            pair_partition_membership=np.ones(7,bool),pair_partition_relation=WITHIN)
        self.assertEqual(n,m)
        self.assertTrue(torch.equal(legacy,all_masked))
        self.assertTrue(torch.equal(torch.autograd.grad(legacy,z)[0],torch.autograd.grad(all_masked,z)[0]))
        self.assertEqual(probabilistic_pairwise_loss(torch,z,target,dates,
            pair_partition_membership=np.zeros(7,bool),pair_partition_relation=WITHIN),(None,0))
        for kwargs in ({'pair_partition_relation':WITHIN},
                       {'pair_partition_membership':np.ones(6,bool)},
                       {'pair_partition_relation':'unknown'}):
            with self.assertRaises(ValueError):
                probabilistic_pairwise_loss(torch,z,target,dates,**kwargs)

    def test_zero_pair_batches_keep_forward_order_but_never_update_optimizer(self):
        class OutputTable(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(6, 2) / 10)
                self.forward_ids = []
            def forward(self, features, _context):
                ids = features[:, 0, 0].long()
                self.forward_ids.append(ids.tolist())
                return self.logits[ids]
        plan = trainer.resolve_torch_execution_plan(torch, requested_device='cpu', mixed_precision=False, mixed_precision_dtype='auto', deterministic_algorithms=True, allow_tf32=False)
        dates = pd.Series(pd.to_datetime(['2020-01-01'] * 3 + ['2020-01-02'] * 3))
        batches = trainer._date_coherent_batches(np.arange(6), dates, batch_size=3, seed=43)
        cases = [(objective, member, steps) for objective in (
            TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING, TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY
        ) for member, steps in ((np.array([True]*3 + [False]*3), 1), (np.zeros(6, bool), 0))]
        for objective, member, expected_steps in cases:
            model = OutputTable()
            before = model.logits.detach().clone()
            optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.1)
            optimizer.step = Mock(wraps=optimizer.step)
            reduction = NDCG if objective == TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING else CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR
            kwargs = dict(training_objective=objective, batch_size=3, seed=43, gradient_clip_norm=0., plan=plan, grad_scaler=None, pairwise_reduction=reduction, pair_partition_membership=member, pair_partition_relation=WITHIN)
            def run():
                return trainer._train_epoch(torch, model, optimizer, np.arange(6, dtype=np.float32).reshape(6, 1, 1), np.empty((6, 0), np.float32), np.arange(6), np.array([0., .5, 1.]*2, np.float32), dates, **kwargs)
            if expected_steps:
                self.assertTrue(np.isfinite(run()))
            else:
                with self.assertRaisesRegex(ValueError, 'supervision'):
                    run()
                self.assertTrue(torch.equal(before, model.logits))
                self.assertFalse(optimizer.state)
            self.assertEqual(optimizer.step.call_count, expected_steps)
            self.assertEqual(model.forward_ids, [batch.tolist() for batch in batches])
