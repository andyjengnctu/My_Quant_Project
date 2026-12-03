"""Endpoint masks preserve full-list geometry, PIT prices, and update semantics."""
from types import SimpleNamespace
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from core.breakout_quality_runtime import (
    ContinuousRankerPairMembershipPolicy,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG as NDCG,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE as WITHIN,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
)
from filters.breakout_quality.pair_membership import build_pair_membership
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

    def test_registered_policy_reaches_the_shared_epoch_adapter(self):
        from core.breakout_quality_registry import SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES, get_breakout_quality_experiment_profile
        from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
        from filters.breakout_quality.ranker_training_contract import training_semantics
        for name in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES:
            recipe = get_continuous_ranker_execution_recipe(name)
            policy = recipe.objective_policy.pair_membership
            if policy is None:
                self.assertNotIn('pair_membership', recipe.as_dict())
                continue
            profile = get_breakout_quality_experiment_profile(name)
            self.assertEqual(training_semantics(profile)['pairwise_contract']['pair_membership'], policy.as_dict())
            membership = np.array([True, False, True])
            args = SimpleNamespace(batch_size=128, seed=42, gradient_clip_norm=1., train_prefetch_batches=0)
            with patch.object(trainer, 'build_pair_membership', return_value=membership) as build, patch.object(trainer, '_train_epoch', return_value=.2) as epoch:
                trainer._train_ranker_fitting_epoch(torch, None, None, object(), None, np.arange(3), np.arange(3), pd.Series(pd.date_range('2020-01-01', periods=3)), profile=profile, execution_recipe=recipe, args=args, plan=None, grad_scaler=None, epoch=1, raw_r_loss_name=None, raw_r_delta=None, adaptive_horizon_target_provider=None)
            self.assertEqual(build.call_args.args[0], policy)
            self.assertIs(epoch.call_args.kwargs['pair_partition_membership'], membership)
            self.assertEqual(epoch.call_args.kwargs['pair_partition_relation'], policy.relation)

    def test_membership_is_persisted_and_changes_the_canonical_fit_key(self):
        from core.breakout_quality_registry import SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES, get_breakout_quality_experiment_profile
        from services.breakout_quality.fitted_model_artifacts import fold_training_identity
        for name in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES:
            profile = get_breakout_quality_experiment_profile(name)
            policy = profile.pair_membership
            if policy is None:
                self.assertNotIn('pair_membership', profile.as_manifest_payload())
                continue
            original = profile.as_manifest_payload()
            self.assertEqual(original['pair_membership'], policy.as_dict())
            changed = replace(profile, pair_membership=replace(policy, relation='cross')).as_manifest_payload()
            self.assertNotEqual(fold_training_identity({'experiment_settings': original}), fold_training_identity({'experiment_settings': changed}))
            self.assertNotEqual(fold_training_identity({'experiment_settings': original}), fold_training_identity({'experiment_settings': replace(profile, pair_membership=None).as_manifest_payload()}))

    def test_retained_capability_is_exercised_without_an_active_membership_profile(self):
        from core.breakout_quality_registry import SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES, get_breakout_quality_experiment_profile
        from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
        from filters.breakout_quality.ranker_training_contract import _pairwise_contract_for_recipe
        from services.breakout_quality.fitted_model_artifacts import fold_training_identity
        # The reusable primitive must remain covered when its research users retire.
        base = next(get_continuous_ranker_execution_recipe(name)
                    for name in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES
                    if get_breakout_quality_experiment_profile(name).training_objective == TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING
                    and get_continuous_ranker_execution_recipe(name).pairwise_reduction == NDCG)
        policy = ContinuousRankerPairMembershipPolicy('fixed_high_len_breakout_union')
        recipe = replace(base, objective_policy=replace(base.objective_policy, pair_membership=policy))
        original = get_breakout_quality_experiment_profile(base.profile_name)
        profile = replace(original, pair_membership=policy)
        self.assertEqual(recipe.as_dict()['pair_membership'], policy.as_dict())
        self.assertEqual(_pairwise_contract_for_recipe(recipe)['pair_membership'], policy.as_dict())
        self.assertNotEqual(fold_training_identity({'experiment_settings': original.as_manifest_payload()}),
                            fold_training_identity({'experiment_settings': profile.as_manifest_payload()}))
        membership = np.array([True, False, True])
        args = SimpleNamespace(batch_size=128, seed=42, gradient_clip_norm=1., train_prefetch_batches=0)
        with patch.object(trainer, 'build_pair_membership', return_value=membership) as build, patch.object(trainer, '_train_epoch', return_value=.2) as epoch:
            trainer._train_ranker_fitting_epoch(torch, None, None, object(), None, np.arange(3), np.arange(3),
                pd.Series(pd.date_range('2020-01-01', periods=3)), profile=profile, execution_recipe=recipe,
                args=args, plan=None, grad_scaler=None, epoch=1, raw_r_loss_name=None, raw_r_delta=None,
                adaptive_horizon_target_provider=None)
        self.assertEqual(build.call_args.args[0], policy)
        self.assertIs(epoch.call_args.kwargs['pair_partition_membership'], membership)
        self.assertEqual(epoch.call_args.kwargs['pair_partition_relation'], policy.relation)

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

    def test_price_membership_is_prefix_and_scale_invariant_and_bank_aligned(self):
        from filters.breakout_quality.contract import BreakoutQualityLabelPolicy
        from filters.breakout_quality.features import build_candidate_event_positions
        close = np.array([10, 9, 11, 10, 13, 12, 14, 13, 16, 15.], dtype=float)
        frame = pd.DataFrame({'Open': close, 'High': close+.2, 'Low': close-.2, 'Close': close, 'Volume': 100.}, index=pd.date_range('2020-01-01', periods=len(close)))
        policy = ContinuousRankerPairMembershipPolicy('fixed_high_len_breakout_union')
        def bank(source):
            return SimpleNamespace(_frame_arrays=(source.to_numpy(),), _frame_dates=(source.index.to_numpy(),), _ticker_ids=np.zeros(len(source), dtype=int), _source_positions=np.arange(len(source)), _policy=BreakoutQualityLabelPolicy(high_len_values=(2, 3)))
        actual = build_pair_membership(policy, bank(frame))
        expected = np.zeros(len(frame), bool)
        for event in build_candidate_event_positions(frame, (2, 3)):
            expected[event['pos']] = True
        np.testing.assert_array_equal(actual, expected)
        for end in range(1, len(frame) + 1):
            np.testing.assert_array_equal(build_pair_membership(policy, bank(frame.iloc[:end])), actual[:end])
        scaled = frame.copy(); scaled.iloc[:, :4] *= 2
        np.testing.assert_array_equal(build_pair_membership(policy, bank(scaled)), actual)
        self.assertIsNone(build_pair_membership(None, object()))
        with self.assertRaisesRegex(ValueError, 'provenance'):
            build_pair_membership(policy, np.zeros((10, 1, 1)))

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
