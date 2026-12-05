"""Reusable capability tests: tiny tensors and synthetic library calls only."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from services.breakout_quality.fitting_initialization import (
    FittingInitialization, tensor_state_sha256, verify_fitting_initialization,
)
from services.breakout_quality.binary_tree_training import fit_binary_tree
from services.breakout_quality.model_development import inspect_development


class FittingInitializationCases(TestCase):
    def test_pipeline_forwards_initialization_without_changing_default_call_payload(self):
        from services.breakout_quality import continuous_ranker_pipeline as pipeline
        bundle = SimpleNamespace(feature_bank=np.zeros((2,2,1)),group_context=np.empty((2,0)),
            group_table=pd.DataFrame(),raw_target=np.array([0,1]),
            profile=SimpleNamespace(training_sample_scope="synthetic"))
        initialization=FittingInitialization()
        with patch.object(pipeline.ranker_api,"select_epoch",return_value={}) as select, patch.object(pipeline.ranker_api,"fit_final",return_value=None) as final:
            for policy in [None,initialization]:
                pipeline.select_epoch(None,bundle,[0],[1],args=None,plan=None,inner_cutoff="2018-01-01",fit_cutoff="2020-01-01",initialization=policy)
                pipeline.fit_final(None,bundle,[0,1],epochs=1,args=None,plan=None,fit_cutoff="2020-01-01",initialization=policy)
                for call in [select.call_args,final.call_args]:
                    if policy is None:self.assertNotIn("initialization",call.kwargs)
                    else:self.assertIs(call.kwargs["initialization"],initialization)

    def test_canonical_factory_uses_identical_initial_tensors_and_fresh_adam(self):
        import torch
        from services.breakout_quality import train_continuous_ranker as owner
        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
                self.classifier = torch.nn.Linear(4, 2)
            def forward(self, value):
                return self.classifier(self.encoder(value))
        torch.manual_seed(17)
        source = deepcopy(Network().state_dict())
        args = SimpleNamespace(seed=42, model_architecture="synthetic", lr=.001, weight_decay=.0001)
        with patch.object(owner, "build_model", side_effect=lambda **_kw: Network()), patch.object(owner, "seed_torch"):
            full, full_opt = owner._new_model_and_optimizer(
                torch, feature_count=3, context_count=0, args=args, plan=SimpleNamespace(device="cpu"),
                initialization=FittingInitialization(source))
            frozen, frozen_opt = owner._new_model_and_optimizer(
                torch, feature_count=3, context_count=0, args=args, plan=SimpleNamespace(device="cpu"),
                initialization=FittingInitialization(source, ("classifier",)))
        self.assertEqual(tensor_state_sha256(full.state_dict()), tensor_state_sha256(frozen.state_dict()))
        self.assertFalse(full_opt.state)
        self.assertFalse(frozen_opt.state)
        self.assertEqual({id(p) for g in frozen_opt.param_groups for p in g["params"]},
                         {id(p) for p in frozen.classifier.parameters()})
        before = deepcopy(frozen.state_dict())
        for _ in range(2):
            frozen.train()
            self.assertFalse(frozen.encoder[1].training)
            frozen_opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(frozen(torch.ones(4, 3)), torch.tensor([0, 1, 1, 1])).backward()
            self.assertTrue(all(p.grad is None for p in frozen.encoder.parameters()))
            frozen_opt.step()
        verify_fitting_initialization(torch, frozen)
        self.assertTrue(all(torch.equal(v, frozen.state_dict()[k]) for k, v in before.items() if k.startswith("encoder.")))
        self.assertFalse(torch.equal(before["classifier.weight"], frozen.classifier.weight))
        self.assertEqual(tensor_state_sha256(source), tensor_state_sha256(full.state_dict()))
        from services.breakout_quality.fitting_initialization import require_initialization_contract
        with self.assertRaisesRegex(ValueError, "was not applied"):
            require_initialization_contract(torch.nn.Linear(2, 1), {"fitting_initialization": {}})
        with self.assertRaisesRegex(ValueError, "declared fold contract"):
            require_initialization_contract(frozen, {})
        identity = {key:frozen._fitting_initialization_receipt[key] for key in
                    ("source_state_sha256", "trainable_modules", "fresh_optimizer")}
        self.assertEqual(require_initialization_contract(frozen,{"fitting_initialization":identity}),identity)
        frozen.encoder[1].running_mean.add_(1)
        with self.assertRaisesRegex(RuntimeError, "frozen state changed"):
            verify_fitting_initialization(torch, frozen)

    def test_invalid_trainable_boundary_fails_closed(self):
        import torch
        for selected in [(), ("absent",), ("",), ("head", "head")]:
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                FittingInitialization(trainable_modules=selected).apply(torch, torch.nn.Linear(2, 1))


class BinaryTreeCapabilityCases(TestCase):
    def fixture(self):
        from core.breakout_quality_registry import get_breakout_quality_experiment_profile
        profile = get_breakout_quality_experiment_profile("daily_universal_formal_mintrade_fullcycle_netpnl_positive_binary")
        bundle = SimpleNamespace(profile=profile, feature_bank=np.arange(8*2*3, dtype=np.float32).reshape(8, 2, 3),
            raw_target=np.array([-2, 1, -1, 2, -1, 1, np.nan, 3], np.float32),
            group_table=pd.DataFrame({"date":pd.to_datetime(["2017-01-02"]*2+["2019-01-02"]*2+["2019-02-02"]*2+["2020-01-02"]*2),
                "label_eval_end_date":pd.to_datetime(["2017-02-02"]*2+["2019-02-02"]*2+["2019-03-02"]*2+["2021-01-01"]*2), "forced":[False]*8}))
        contract = {"package":"lightgbm", "fixed_parameters":{"objective":"binary"},
            "capacity_candidates_in_fixed_order":[{"candidate_id":2,"num_leaves":3},{"candidate_id":1,"num_leaves":3}],
            "num_iterations_max":4, "early_stopping":{"stopping_rounds":2,"first_metric_only":True,"min_delta":0},
            "compute_budget":{"selection_fits_max":2,"final_fits_max":1,"boosting_iterations_total_max":12,
                "per_fit_wall_seconds_max":10,"all_training_wall_seconds_max":30}}
        events=[]
        class Dataset:
            def __init__(self, data, *, label, reference=None, **kwargs):
                self.data=data.copy();self.label=label.copy();self.reference=reference;events.append(("dataset",self))
        class Booster:
            best_iteration=2
            def predict(self, data, **kwargs): return np.full(len(data), .4)
        def train(params, data, **kwargs):
            events.append(("train",params,data,kwargs))
            for callback in kwargs.get("callbacks",[]):callback(None)
            return Booster()
        backend=SimpleNamespace(Dataset=Dataset,train=train,early_stopping=lambda **_kwargs:lambda _env:None)
        return bundle,contract,backend,events

    def call(self, bundle, contract, backend, **extra):
        return fit_binary_tree(bundle,np.array([0,1]),np.array([2,3]),np.arange(6),
            inner_cutoff="2019-01-01",fit_cutoff="2020-01-01",learner=contract,backend=backend,**extra)

    def test_full_grid_inner_bins_tie_break_and_fresh_final(self):
        bundle,contract,backend,events=self.fixture();original=deepcopy(contract)
        model,receipt=self.call(bundle,contract,backend,authorized=True)
        calls=[row for row in events if row[0]=="train"]
        self.assertEqual(len(calls),3)
        self.assertEqual(receipt["selected"]["candidate_id"],1)
        for call in calls[:2]:
            validation=call[3]["valid_sets"][0]
            self.assertIs(validation.reference,call[2])
            np.testing.assert_equal(call[2].data,bundle.feature_bank[:2].reshape(2,-1))
        self.assertIsNone(calls[-1][2].reference)
        self.assertEqual(len(calls[-1][2].data),6)
        self.assertNotIn("valid_sets",calls[-1][3])
        self.assertNotIn("init_model",calls[-1][3])
        self.assertEqual(calls[-1][3]["num_boost_round"],2)
        self.assertEqual(contract,original)
        self.assertFalse(receipt["published"])

    def test_authorization_and_maturity_fail_before_library_fitting(self):
        bundle,contract,backend,events=self.fixture()
        with self.assertRaises(PermissionError): self.call(bundle,contract,backend)
        self.assertFalse(events)
        bundle.group_table.loc[0,"label_eval_end_date"]=pd.Timestamp("2019-01-01")
        with self.assertRaises(ValueError): self.call(bundle,contract,backend,authorized=True)
        self.assertFalse(events)

    def test_null_and_budget_stop_do_not_choose_partial_grid(self):
        bundle,contract,backend,events=self.fixture()
        bundle.raw_target[0]=np.nan
        with self.assertRaises(ValueError):self.call(bundle,contract,backend,authorized=True)
        self.assertFalse(events)
        bundle,contract,backend,events=self.fixture()
        tick=iter([0,0,100])
        with self.assertRaisesRegex(RuntimeError,"BLOCKED_COMPUTE_BUDGET"):
            self.call(bundle,contract,backend,authorized=True,clock=lambda:next(tick))
        self.assertEqual(len([r for r in events if r[0]=="train"]),1)

    def test_probability_scoring_preserves_raw_endpoint_brier(self):
        from filters.breakout_quality.joint_mfe_d40 import joint_probabilistic_metrics
        scores=joint_probabilistic_metrics(np.array([[1.,0.],[0.,1.]]),np.array([0,1]),
            class_count=2,positive_class=1,input_is_probability=True)
        self.assertEqual(scores["joint_event_brier"],0)
        self.assertTrue(np.isfinite(scores["cross_entropy"]))


class DevelopmentInspectionCases(TestCase):
    def test_selection_uses_base_while_later_final_uses_own_parent(self):
        import torch
        from services.breakout_quality.model_development import resolve_fitting_initialization
        with TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/"evidence";parent=directory/"models/control/2019";parent.mkdir(parents=True)
            torch.save({"model_state_dict":{"weight":torch.tensor([1.])}},root/"base.pt")
            torch.save({"model_state_dict":{"weight":torch.tensor([2.])}},parent/"model.pt")
            plan={"research_id":"synthetic","years":[2019,2020],"base":{"path":"base.pt","sha256":sha256((root/"base.pt").read_bytes()).hexdigest()}}
            (directory/"frozen_plan.json").write_text(json.dumps(plan),encoding="utf-8")
            binding={"directory":"evidence","plan_sha256":sha256((directory/"frozen_plan.json").read_bytes()).hexdigest(),
                "arms":{"control":{"selection_initialization":"base","final_initialization":"previous_final_or_base","trainable_modules":["classifier"]}}}
            (parent/"manifest.json").write_text(json.dumps({"research_id":"synthetic","year":2019,"arm":"control", "plan_sha256":binding["plan_sha256"],"checkpoint_sha256":sha256((parent/"model.pt").read_bytes()).hexdigest()}),encoding="utf-8")
            selected=resolve_fitting_initialization(root,binding,plan,arm="control",year=2020,phase="selection")
            final=resolve_fitting_initialization(root,binding,plan,arm="control",year=2020,phase="final")
            self.assertEqual(selected.state["weight"].item(),1)
            self.assertEqual(final.state["weight"].item(),2)
            self.assertEqual(final.trainable_modules,("classifier",))
            with self.assertRaisesRegex(ValueError,"frozen contract"):
                resolve_fitting_initialization(root,binding,{**plan,"years":[2020]},arm="control",year=2020,phase="final")

    def test_existing_artifacts_are_read_only_and_tampering_blocks(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/"evidence";unit=directory/"models/control/2019";unit.mkdir(parents=True)
            def write(path,value):
                path.write_text(json.dumps(value),encoding="utf-8");return sha256(path.read_bytes()).hexdigest()
            plan_sha=write(directory/"frozen_plan.json",{"research_id":"synthetic","years":[2019]})
            result_sha=write(directory/"scientific_result.json",{"research_id":"synthetic","status":"BLOCKED"})
            (unit/"model.pt").write_bytes(b"preserved model");(unit/"scores.npz").write_bytes(b"preserved scores")
            write(unit/"manifest.json",{"research_id":"synthetic","year":2019,"arm":"control","plan_sha256":plan_sha,
                "checkpoint_sha256":sha256((unit/"model.pt").read_bytes()).hexdigest(),
                "score_sha256":sha256((unit/"scores.npz").read_bytes()).hexdigest(),"score_count":2})
            bindings={"synthetic":{"directory":"evidence","plan_sha256":plan_sha,"result_sha256":result_sha,
                "capability":"initialized_categorical_training","arms":{"control":{
                    "selection_initialization":"random","final_initialization":"random","trainable_modules":None}}}}
            before={p:p.read_bytes() for p in directory.rglob("*") if p.is_file()}
            report=inspect_development(root,"synthetic",bindings)
            self.assertEqual(report["new_fit"],0)
            self.assertEqual(report["existing_fit_units"][0]["action"],"PRESERVE_EXISTING_FIT")
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            (unit/"model.pt").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"SHA conflict"):inspect_development(root,"synthetic",bindings)
