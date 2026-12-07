"""Synthetic invariants for temporal full-model rank initialization."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import tempfile

import numpy as np
import pandas as pd

from core.breakout_quality_registry import (
    DAILY_UNIVERSAL_FORMAL_MINTRADE_FULLCYCLE_NETPNL_PAIRWISE_PROFILE,
    get_breakout_quality_experiment_profile,
)
from core.breakout_quality_runtime import TRUE_DAILY_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID
from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
from filters.breakout_quality.phase_supervision import build_phase_supervision
from services.breakout_quality import ranker_pretraining as capability


class FullModelRankInitializationCases(TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.control = get_breakout_quality_experiment_profile(
            DAILY_UNIVERSAL_FORMAL_MINTRADE_FULLCYCLE_NETPNL_PAIRWISE_PROFILE)
        self.profile = replace(self.control,
            full_model_pretraining_target_id=TRUE_DAILY_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID)

    def model(self):
        nn = self.torch.nn
        return nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))

    def initialization(self):
        torch = self.torch
        source = self.model()
        with torch.no_grad():
            for p in source.parameters():
                p.fill_(0.37)
            source[1].running_mean.fill_(3.)
            source[1].running_var.fill_(4.)
            source[1].num_batches_tracked.fill_(17)
        state = {k: v.clone() for k,v in source.state_dict().items()}
        return {"state": state, "manifest": {"contract": {"exclusive_cutoff": "2019-01-01"},
            "fitting_identity": "fixture", "checkpoint_sha256": "fixture"}}

    def test_complete_parameter_and_bn_transfer(self):
        model = self.model()
        optimizer = self.torch.optim.Adam(model.parameters())
        source = self.initialization()
        witness = capability.apply_pretraining_state(self.torch, model, optimizer, source, stage="inner")
        self.assertTrue(all(self.torch.equal(v, source['state'][k]) for k,v in model.state_dict().items()))
        self.assertEqual(witness['state_sha256'], capability.state_sha256(self.torch, source['state']))
        self.assertEqual(witness['optimizer_state_entries'], 0)
        self.assertTrue(witness['BN_buffers_equal'])

    def test_both_stages_restart_from_same_state(self):
        source = self.initialization()
        first = self.model(); second = self.model()
        a = capability.apply_pretraining_state(self.torch, first, self.torch.optim.Adam(first.parameters()), source, stage="inner")
        with self.torch.no_grad():
            next(first.parameters()).add_(9.)
        b = capability.apply_pretraining_state(self.torch, second, self.torch.optim.Adam(second.parameters()), source, stage="refit")
        self.assertEqual(a['state_sha256'], b['state_sha256'])
        self.assertFalse(self.torch.equal(next(first.parameters()), next(second.parameters())))

    def test_nonempty_adam_state_rejected(self):
        model = self.model(); optimizer = self.torch.optim.Adam(model.parameters())
        optimizer.state[next(model.parameters())]['step'] = self.torch.tensor(1.)
        with self.assertRaises(RuntimeError):
            capability.apply_pretraining_state(self.torch, model, optimizer, self.initialization(), stage="inner")

    def test_frozen_layer_rejected(self):
        model = self.model(); next(model.parameters()).requires_grad_(False)
        optimizer = self.torch.optim.Adam(p for p in model.parameters() if p.requires_grad)
        with self.assertRaises(RuntimeError):
            capability.apply_pretraining_state(self.torch, model, optimizer, self.initialization(), stage="inner")

    def test_omitted_optimizer_parameter_rejected(self):
        model = self.model(); optimizer = self.torch.optim.Adam(list(model.parameters())[:-1])
        with self.assertRaises(RuntimeError):
            capability.apply_pretraining_state(self.torch, model, optimizer, self.initialization(), stage="inner")

    def test_stage_target_uses_canonical_true_daily_owner(self):
        source = capability.source_stage_profile(self.profile)
        recipe = get_continuous_ranker_execution_recipe(source)
        original = get_continuous_ranker_execution_recipe(self.control.name)
        self.assertEqual(recipe.continuous_target_id, TRUE_DAILY_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID)
        self.assertEqual(recipe.target_policy.contract_kind, 'true_daily_seed_mintrade_fullcycle_netpnl')
        self.assertEqual(recipe.objective_policy, original.objective_policy)
        self.assertEqual(recipe.training_policy, original.training_policy)
        self.assertIsNone(source.full_model_pretraining_target_id)
        self.assertEqual(source.name, self.profile.name)

    def test_no_pretraining_has_no_artifact_side_effect(self):
        with patch.object(capability, '_source_bundle', side_effect=AssertionError('unexpected source read')):
            self.assertIsNone(capability.pretraining_plan(profile=self.control, args=None, exclusive_cutoff=None))
        self.assertNotIn('full_model_pretraining', self.control.as_manifest_payload())

    def test_invalid_recipe_preserves_canonical_value_error(self):
        with self.assertRaises(ValueError):
            get_continuous_ranker_execution_recipe(None)

    def test_strict_information_and_maturity_cutoffs(self):
        table = pd.DataFrame({'date': pd.to_datetime(['2016-01-01','2016-01-01','2018-01-01','2018-01-01','2019-01-01']),
            'label_eval_end_date': pd.to_datetime(['2016-02-01','2017-01-01','2018-02-01','2019-01-01','2019-02-01'])})
        bundle = SimpleNamespace(profile=self.profile, group_table=table, target_valid=np.ones(5,bool))
        ids = capability.pretraining_partitions(bundle, '2019-01-01', 24)
        self.assertEqual(ids['train_ids'].tolist(), [0])
        self.assertEqual(ids['validation_ids'].tolist(), [2])
        self.assertEqual(ids['final_ids'].tolist(), [0,1,2])
        self.assertEqual(ids['validation_start'], pd.Timestamp('2017-01-01'))

    def test_unavailable_labels_cannot_change_percentile_gain(self):
        table = pd.DataFrame({'date':pd.to_datetime(['2016-01-01']*4),
            'label_eval_end_date':pd.to_datetime(['2016-02-01']*3+['2017-01-01'])})
        raw = np.array([1.,1.,3.,1000.],np.float32)
        common = dict(source_ids=np.arange(4),consumer_ids=np.arange(3),cutoff='2017-01-01',
            phase='pretrain',target_id='fixture',target_contract={'target':'fixture'})
        first=build_phase_supervision(table,raw,**common)
        raw[3]=-1000.
        second=build_phase_supervision(table,raw,**common)
        np.testing.assert_array_equal(first.percentile_target,second.percentile_target)
        np.testing.assert_allclose(first.percentile_target[:3],[.25,.25,1.])

    def test_incomplete_checkpoint_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory); (folder/'model.pt').write_bytes(b'incomplete')
            with self.assertRaises(RuntimeError):
                capability._load_verified(self.torch,folder,'fixture',{})

    def test_declared_source_requires_resolved_provider(self):
        from filters.breakout_quality.ranker_initialization import initialization_source_contract
        bundle=SimpleNamespace(profile=self.profile,initialization_provider=None)
        with self.assertRaises(ValueError):
            initialization_source_contract(bundle,args=None,exclusive_cutoff='2019-01-01')

    def test_composition_root_binds_parent_identity_without_changing_data(self):
        from filters.breakout_quality.continuous_ranker_data import ContinuousRankerDataBundle
        bundle=ContinuousRankerDataBundle({},pd.DataFrame(),np.empty(0),np.empty((0,300,10)),
            np.empty(0),pd.DataFrame(),np.empty((0,0)),np.empty(0),np.empty(0),{}, {},self.profile,None)
        bound=capability.bind_pretraining_provider(bundle,project_root=Path.cwd(),
            filter_id='fixture',model_architecture='inception_time_v1',seed=42)
        self.assertIs(bound.raw_target,bundle.raw_target)
        self.assertIs(bound.feature_bank,bundle.feature_bank)
        self.assertIs(bound.initialization_provider.profile,self.profile)
        with self.assertRaises(ValueError):
            bound.initialization_provider._validate(SimpleNamespace(filter_id='fixture',
                model_architecture='inception_time_v1',seed=43))

