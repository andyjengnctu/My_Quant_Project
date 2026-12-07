"""Stage-source and historical-prefix invariants, using tiny synthetic data only."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.breakout_quality_registry import (
    SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES,
    get_breakout_quality_experiment_profile,
)
from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
from core.breakout_quality_runtime import CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT
from filters.breakout_quality.phase_supervision import build_phase_supervision
from filters.breakout_quality.pit_group_selection import _fold_group_ids
from services.breakout_quality import train_continuous_ranker as trainer


def _profiles(builder=None, reduction=None):
    for name in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES:
        recipe = get_continuous_ranker_execution_recipe(name)
        if builder is not None and recipe.training_policy.target_builder != builder:
            continue
        if reduction is not None and recipe.pairwise_reduction != reduction:
            continue
        yield get_breakout_quality_experiment_profile(name), recipe


def _fixture(profile):
    # Same information date, strictly earlier / equal / later publication dates.
    table = pd.DataFrame({
        "date": pd.to_datetime(["2019-10-01"] * 9 + ["2020-06-01"] * 8),
        "label_eval_end_date": pd.to_datetime(
            ["2019-12-30"] * 6 + ["2020-01-01", "2020-01-02", "2021-01-02"]
            + ["2020-12-30"] * 6 + ["2021-01-01", "2021-01-02"]
        ),
        "ticker": [str(1000 + i) for i in range(17)],
        "label": np.ones(17, dtype=np.int8),
        "group_index": np.arange(17),
        "source_pos": np.arange(17),
        "target_favorable_r": [1., 3., 2., 6., 5., 4., 2.5, 4.5, 7.] + [2., 6., 4., 1., 5., 3., 2.5, 4.5],
        "target_adverse_r": [1., 2., 3., 4., 5., 6., 2.5, 4.5, 7.] + [2., 6., 4., 1., 5., 3., 2.5, 4.5],
        "target_minimum_low_return": [-.01, -.02, -.03, -.04, -.05, -.06, -.025, -.045, -.07]
        + [-.02, -.06, -.04, -.01, -.05, -.03, -.025, -.045],
    })
    raw = np.array([-3., -1., 1., 1., 3., 5., .5, 2., 4.] + [-3., -1., 1., 1., 3., 5., .5, 2.], np.float32)
    bundle = SimpleNamespace(
        profile=profile, group_table=table, raw_target=raw,
        target_valid=np.ones(len(table), dtype=bool),
        feature_bank=np.zeros((len(table), 2, 1), dtype=np.float32),
        group_context=np.empty((len(table), 0), dtype=np.float32),
        target_manifest={},
    )
    fold = {"fold_id": "synthetic", "score_start": "2021-01-01", "score_end": "2021-12-31"}
    ids = _fold_group_ids(bundle, fold, validation_months=12)
    return bundle, fold, ids


def _phase(bundle, ids, *, cutoff="2020-01-01", phase="inner_train", candidates=None):
    return build_phase_supervision(
        bundle.group_table, bundle.raw_target,
        source_ids=ids if candidates is None else candidates, consumer_ids=ids,
        cutoff=cutoff, phase=phase, target_id=bundle.profile.continuous_target_id,
        target_contract=get_continuous_ranker_execution_recipe(bundle.profile.name).target_policy.as_target_calculation_payload(),
    )


def _targets(bundle, phase):
    if phase.training_target is not None:
        return phase.training_target
    return trainer._training_target_for_profile(
        bundle.profile, phase.raw_target, phase.percentile_target, bundle.group_table,
        fit_ids=phase.source_ids,
    )


def _scalar_loss(target, recipe, dates):
    import torch
    margins = torch.tensor([.7, -.2, .1, -.4, .8, .3], requires_grad=True)
    truth = torch.tensor(target, dtype=torch.float32)
    handler = recipe.training_policy.loss_handler
    if handler == "percentile_mse":
        loss = torch.nn.functional.mse_loss(torch.sigmoid(margins), truth)
    elif handler == "listwise":
        loss, _ = trainer._listnet_top_one_loss(torch, margins, truth, dates)
    elif handler == "pairwise_bernoulli_probability":
        loss, _ = trainer.probabilistic_pairwise_loss(
            torch, torch.stack((margins, margins * .2 + .1), dim=1), truth, dates,
        )
    else:
        loss, _ = trainer._pairwise_logistic_loss(
            torch, margins, truth, dates, reduction=recipe.pairwise_reduction,
        )
    loss.backward()
    return float(loss.detach()), margins.grad.numpy().copy()


def _normalized_ndcg_weights(gains):
    margins = np.array([.7, -.2, .1, -.4, .8, .3])
    gains = np.asarray(gains, dtype=np.float64)
    discounts = 1 / np.log2(np.arange(1, len(gains) + 1) + 1)
    by_item = np.empty_like(discounts)
    by_item[np.argsort(-margins, kind="stable")] = discounts
    ideal = np.dot(np.sort(gains)[::-1], discounts)
    left, right = np.triu_indices(len(gains), 1)
    weights = np.abs(gains[left] - gains[right]) * np.abs(by_item[left] - by_item[right]) / ideal
    return weights / weights.sum()


class PhaseSupervisionCases(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def test_event_forward_producer_retains_complete_target_maturity(self):
        # Exercise the actual event Forward orchestration through its phase
        # boundary. Model initialization is the first intercepted operation;
        # no FIT, checkpoint publication or market data is needed for this check.
        profile, _recipe = next(
            (profile, recipe) for profile, recipe in _profiles("percentile")
            if recipe.trainer_family == "event"
        )
        count = 90
        events = pd.DataFrame({
            "ticker": [str(1000 + i) for i in range(count)],
            "date": pd.to_datetime(["2018-06-01"] * 30 + ["2020-06-01"] * 30 + ["2021-06-01"] * 30),
            "label_eval_end_date": pd.to_datetime(["2018-08-01"] * 30 + ["2020-08-01"] * 30 + ["2021-08-01"] * 30),
            "group_index": np.arange(count),
            "high_len": np.full(count, 50),
        })
        labels = np.ones(count, dtype=np.int8)
        indexed = SimpleNamespace(
            feature_bank=np.zeros((count, 300, 10), dtype=np.float32),
            event_group_index=np.arange(count),
        )
        raw = np.tile(np.linspace(-2., 3., 30, dtype=np.float32), 3)
        policy = {
            "selection_start_date": "2010-01-01", "selection_end_date": "2020-12-31",
            "oos_start_date": "2021-01-01", "effective_oos_end_date": "2021-12-31",
        }
        args = trainer.parse_args([
            "--experiment-profile", profile.name, "--model-architecture", "inception_time_v1",
            "--epochs", "1", "--device", "cpu", "--no-mixed-precision",
        ])
        phases = []
        real_phase = trainer.build_phase_supervision

        def capture_phase(*arguments, **kwargs):
            phase = real_phase(*arguments, **kwargs)
            phases.append(phase)
            return phase

        with (
            redirect_stdout(StringIO()),
            patch.object(trainer, "load_validated_dataset_bundle", return_value=(
                {"source_data_date_range": {"end": "2021-12-31"}}, indexed,
                np.empty((count, 0), dtype=np.float32), labels, events,
            )),
            patch.object(trainer, "load_validated_continuous_target_arrays", return_value=(
                {}, raw, np.ones(count, dtype=bool),
            )),
            patch.object(trainer, "resolve_breakout_quality_outer_policy", return_value=policy),
            patch.object(trainer, "build_phase_supervision", side_effect=capture_phase),
            patch.object(trainer, "_initialize_ranker_fitting_stage", side_effect=RuntimeError("synthetic_before_fit")),
            self.assertRaisesRegex(RuntimeError, "synthetic_before_fit"),
        ):
            trainer.run.__wrapped__(args)
        self.assertEqual([phase.phase for phase in phases], ["inner_train", "validation"])
        np.testing.assert_array_equal(phases[0].source_ids, np.arange(30))
        np.testing.assert_array_equal(phases[1].source_ids, np.arange(30, 60))
        self.assertEqual(phases[0].cutoff, pd.Timestamp("2019-01-01"))
        self.assertEqual(phases[1].cutoff, pd.Timestamp("2021-01-01"))

    def test_registered_capabilities_keep_all_phase_loss_gradients_and_updates_local(self):
        import torch
        plan = trainer.resolve_torch_execution_plan(
            torch, requested_device="cpu", mixed_precision=False,
            mixed_precision_dtype="auto", deterministic_algorithms=True, allow_tf32=False,
        )

        # A tiny trainable output table exercises the real batch/loss/optimizer
        # dispatcher without fitting a market model or mocking the loss function.
        class OutputTable(torch.nn.Module):
            def __init__(self, count, width):
                super().__init__()
                values = np.sin(np.arange(count * width).reshape(count, width) * .7)
                self.logits = torch.nn.Parameter(torch.tensor(values, dtype=torch.float32))

            def forward(self, features, _context):
                return self.logits[features[:, 0, 0].long()]

            def forward_safety_mfe_heads(self, features, context):
                logits = self(features, context)
                return logits[:, :2], logits[:, 2:]

        for profile, recipe in _profiles():
            policy = recipe.training_policy
            for phase_name, id_name, cutoff in (
                ("inner_train", "train_ids", "2020-01-01"),
                ("validation", "validation_ids", "2021-01-01"),
                ("final_refit", "final_ids", "2021-01-01"),
            ):
                with self.subTest(profile=profile.name, phase=phase_name):
                    bundle, _fold, ids = _fixture(profile)
                    used = ids[id_name]
                    count = len(bundle.raw_target)
                    features = np.arange(count, dtype=np.float32).reshape(count, 1, 1)
                    width = (
                        4 if policy.independent_head_composition is not None or policy.uses_shared_scoped_head_loss
                        else int(getattr(None, "parameter_width", None) or policy.categorical_class_count or 2)
                    )

                    def train_once():
                        phase = _phase(bundle, used, cutoff=cutoff, phase=phase_name)
                        targets = _targets(bundle, phase)
                        model = OutputTable(count, width)
                        optimizer = torch.optim.SGD(model.parameters(), lr=.05)
                        loss = trainer._train_epoch(
                            torch, model, optimizer, features,
                            np.empty((count, 0), dtype=np.float32), used, targets,
                            bundle.group_table["date"], training_objective=profile.training_objective,
                            batch_size=count, seed=42, gradient_clip_norm=0., plan=plan,
                            grad_scaler=None, prefetch_batches=0,
                            pairwise_reduction=recipe.pairwise_reduction,
                            pair_weight_policy=recipe.objective_policy.pair_weight_policy,
                            secondary_pair_scope=recipe.objective_policy.secondary_pair_scope,
                            secondary_pair_scope_threshold=recipe.objective_policy.secondary_pair_scope_threshold,
                        )
                        return targets[used], loss, model.logits.grad.numpy().copy(), model.logits.detach().numpy().copy()

                    original = train_once()
                    outside = ~np.isin(np.arange(count), used)
                    bundle.raw_target[outside] = np.linspace(-1e8, 1e8, int(outside.sum()))
                    for column in ("target_favorable_r", "target_adverse_r", "target_minimum_low_return"):
                        bundle.group_table.loc[outside, column] = np.linspace(-.5, 1e8, int(outside.sum()))
                    perturbed = train_once()
                    for expected, actual in zip(original, perturbed):
                        np.testing.assert_array_equal(actual, expected)
                    # Full target maturity owns the phase even for a model with
                    # a shorter component horizon. No excluded row gets a gradient.
                    self.assertTrue(np.all(perturbed[2][outside] == 0.))
                    # Positive control proves this is a live loss/gradient path.
                    first = int(used[0])
                    bundle.raw_target[first] = 4.
                    bundle.group_table.loc[first, "target_favorable_r"] = 100.
                    bundle.group_table.loc[first, "target_adverse_r"] = 90.
                    bundle.group_table.loc[first, "target_minimum_low_return"] = -.9
                    changed = train_once()
                    self.assertFalse(np.array_equal(changed[0], original[0], equal_nan=True))
                    self.assertNotEqual(changed[1], original[1])
                    self.assertFalse(np.array_equal(changed[2], original[2]))
                    self.assertFalse(np.array_equal(changed[3], original[3]))

    def test_producer_strict_cutoffs_and_independent_phase_cohorts(self):
        profile, _ = next(_profiles("scalar_pairwise", "full_list_delta_ndcg_weighted"))
        bundle, _fold, ids = _fixture(profile)
        np.testing.assert_array_equal(ids["train_ids"], np.arange(6))
        np.testing.assert_array_equal(ids["validation_ids"], np.arange(9, 15))
        np.testing.assert_array_equal(ids["final_ids"], np.r_[np.arange(8), np.arange(9, 15)])
        train = _phase(bundle, ids["train_ids"], candidates=np.arange(len(bundle.raw_target)))
        np.testing.assert_array_equal(train.source_ids, ids["train_ids"])
        val = _phase(bundle, ids["validation_ids"], cutoff="2021-01-01", phase="validation")
        final = _phase(bundle, ids["final_ids"], cutoff="2021-01-01", phase="final_refit")
        self.assertTrue(np.isfinite(val.percentile_target[ids["validation_ids"]]).all())
        self.assertTrue(np.isnan(train.percentile_target[6:]).all())
        self.assertTrue(np.isfinite(final.percentile_target[[6, 7]]).all())
        self.assertFalse(np.array_equal(train.percentile_target[:6], final.percentile_target[:6]))
        for invalid in (6, 7, 8):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "pre-cutoff"):
                _phase(bundle, np.r_[ids["train_ids"], invalid])

    def test_unavailable_raw_add_remove_and_change_preserve_gains_weights_loss_gradient(self):
        for profile, recipe in _profiles():
            if recipe.training_policy.target_builder not in {"percentile", "scalar_pairwise"}:
                continue
            if recipe.pairwise_reduction == "equal_pair_weight":
                continue
            with self.subTest(profile=profile.name):
                bundle, _fold, ids = _fixture(profile)
                used = ids["train_ids"]
                original = _targets(bundle, _phase(bundle, used))[used]
                before = _scalar_loss(original, recipe, bundle.group_table.iloc[used]["date"])
                original_raw = bundle.raw_target.copy()
                for mode in ("mutate", "append", "delete"):
                    bundle.raw_target = original_raw.copy()
                    original_table = bundle.group_table.copy()
                    if mode == "mutate":
                        bundle.raw_target[6:] = np.linspace(-1e8, 1e8, len(bundle.raw_target) - 6)
                        bundle.group_table.loc[6:, "label_eval_end_date"] = pd.Timestamp("2025-01-01")
                    elif mode == "append":
                        bundle.raw_target = np.r_[bundle.raw_target, np.float32(-1e8)]
                        bundle.group_table = pd.concat([original_table, original_table.iloc[[6]]], ignore_index=True)
                    else:
                        bundle.raw_target = bundle.raw_target[:6]
                        bundle.group_table = bundle.group_table.iloc[:6].copy()
                    actual = _targets(bundle, _phase(bundle, used))[used]
                    np.testing.assert_array_equal(actual, original)
                    np.testing.assert_array_equal(_normalized_ndcg_weights(actual), _normalized_ndcg_weights(original))
                    loss, grad = _scalar_loss(actual, recipe, bundle.group_table.iloc[used]["date"])
                    self.assertEqual(loss, before[0])
                    np.testing.assert_array_equal(grad, before[1])
                    bundle.group_table = original_table
                # Positive control: a legal source change must reach actual gradients.
                bundle.raw_target = original_raw.copy()
                bundle.raw_target[0] = 4.
                changed = _targets(bundle, _phase(bundle, used))[used]
                after = _scalar_loss(changed, recipe, bundle.group_table.iloc[used]["date"])
                self.assertFalse(np.array_equal(changed, original))
                self.assertNotEqual(after[0], before[0])
                self.assertFalse(np.array_equal(after[1], before[1]))

    def test_multihead_component_sources_and_actual_duo_gradients_are_phase_local(self):
        import torch
        for profile, recipe in _profiles():
            if recipe.training_policy.target_builder not in {"hs_conditional_mfe", "safety_raw_mfe"}:
                continue
            bundle, _fold, ids = _fixture(profile)
            used = ids["train_ids"]
            original = _targets(bundle, _phase(bundle, used))[used]

            def loss_and_gradient(target):
                margins = torch.tensor([[.7, .2], [-.2, .4], [.1, -.1], [-.4, .8], [.8, -.4], [.3, .1]], requires_grad=True)
                model = SimpleNamespace(forward_safety_mfe_heads=lambda *_args: (
                    torch.stack((torch.zeros(6), margins[:, 0]), dim=1),
                    torch.stack((torch.zeros(6), margins[:, 1]), dim=1),
                ))
                if recipe.training_policy.independent_head_composition is not None:
                    loss, _ = trainer._compute_independent_head_pairwise_loss(
                        torch, model, None, None, torch.tensor(target), bundle.group_table.iloc[used]["date"],
                        training_policy=recipe.training_policy, pairwise_reduction=recipe.pairwise_reduction,
                        pair_weight_policy=recipe.objective_policy.pair_weight_policy,
                    )
                else:
                    loss, _ = trainer._compute_shared_safety_scoped_mfe_duo_loss(
                        torch, model, None, None, torch.tensor(target), bundle.group_table.iloc[used]["date"],
                        training_policy=recipe.training_policy,
                        secondary_pair_scope=recipe.objective_policy.secondary_pair_scope,
                        secondary_pair_scope_threshold=recipe.objective_policy.secondary_pair_scope_threshold,
                        pairwise_reduction=recipe.pairwise_reduction,
                    )
                loss.backward()
                return float(loss.detach()), margins.grad.numpy().copy()

            before = loss_and_gradient(original)
            for column in ("target_favorable_r", "target_adverse_r", "target_minimum_low_return"):
                with self.subTest(profile=profile.name, column=column):
                    old = bundle.group_table[column].copy()
                    bundle.group_table.loc[6:, column] = np.linspace(-.2, 100., len(bundle.raw_target) - 6)
                    phase = _phase(bundle, used)
                    actual = _targets(bundle, phase)[used]
                    np.testing.assert_array_equal(actual, original)
                    # Dispatcher itself must honor fit_ids, even with a full raw array.
                    direct = trainer._training_target_for_profile(
                        profile, bundle.raw_target, phase.percentile_target, bundle.group_table, fit_ids=used,
                    )[used]
                    np.testing.assert_array_equal(direct, original)
                    aux = trainer._phase_auxiliary_targets(bundle.group_table, phase, recipe)
                    aux_target = (aux["hs_conditional_targets"].training_target
                                  if recipe.training_policy.target_builder == "hs_conditional_mfe"
                                  else aux["conditional_mfe_targets"].safety_raw_mfe_training_target)
                    np.testing.assert_array_equal(aux_target[used], original)
                    actual_loss, actual_grad = loss_and_gradient(actual)
                    self.assertEqual(actual_loss, before[0])
                    np.testing.assert_array_equal(actual_grad, before[1])
                    bundle.group_table[column] = old
            component = ("target_minimum_low_return" if recipe.objective_policy.safety_supervision_source == "full_horizon_mae" else "target_adverse_r")
            # Both safety definitions get a legal perturbation; independent of alias.
            bundle.group_table.loc[0, "target_minimum_low_return"] = -.9
            bundle.group_table.loc[0, "target_adverse_r"] = 90.
            changed = _targets(bundle, _phase(bundle, used))[used]
            self.assertFalse(np.array_equal(changed, original, equal_nan=True), component)
            after = loss_and_gradient(changed)
            self.assertNotEqual(after[0], before[0])
            self.assertFalse(np.array_equal(after[1], before[1]))

    def test_rolling_producer_uses_real_selection_auxiliaries_and_full_final_refit(self):
        from services.breakout_quality import point_in_time_scores as rolling
        import torch
        # One case per reusable target capability; no architecture training here.
        representatives = {}
        for profile, recipe in _profiles():
            if recipe.training_policy.target_builder in {"scalar_pairwise", "safety_raw_mfe", "hs_conditional_mfe"}:
                representatives.setdefault(recipe.training_policy.target_builder, (profile, recipe))
        for profile, recipe in representatives.values():
            with self.subTest(builder=recipe.training_policy.target_builder), redirect_stdout(StringIO()):
                bundle, fold, ids = _fixture(profile)
                args = trainer.parse_args(["--experiment-profile", profile.name, "--epochs", "1", "--device", "cpu", "--no-mixed-precision"])
                captures = []
                auxiliary_phases = []
                model = SimpleNamespace()
                model.eval = lambda: model

                def capture_epoch(*arguments, **_kwargs):
                    captures.append((np.asarray(arguments[5]).copy(), np.asarray(arguments[6]).copy()))
                    return .5

                def predict(_torch, _model, _features, _context, used, **kwargs):
                    margin = np.linspace(-1., 1., len(used), dtype=np.float32)
                    logits = np.column_stack((np.zeros(len(used)), margin))
                    return np.column_stack((logits, logits[:, ::-1])) if kwargs.get("output_head") == "both" else logits

                original_aux = trainer._phase_auxiliary_targets

                def capture_aux(table, phase, execution):
                    auxiliary_phases.append(phase)
                    return original_aux(table, phase, execution)

                # Stop after fitting and before any artifact output. Selection
                # itself executes its real evaluation and epoch-choice path.
                with (
                    patch.object(trainer, "_initialize_ranker_fitting_stage", return_value=(model, None, None, None)),
                    patch.object(trainer, "_train_ranker_fitting_epoch", side_effect=capture_epoch),
                    patch.object(trainer, "_predict_logits", side_effect=predict),
                    patch.object(trainer, "_phase_auxiliary_targets", side_effect=capture_aux),
                    patch.object(rolling, "_predict_primary_score_payload", side_effect=RuntimeError("synthetic_after_refit")),
                    self.assertRaisesRegex(RuntimeError, "synthetic_after_refit"),
                ):
                    rolling._train_fold(args, bundle, fold, ids,
                        {"model_information_cutoff": "2020-12-30"}, "synthetic", torch=torch, plan=None)
                self.assertEqual(len(captures), 2)
                train_phase = _phase(bundle, ids["train_ids"])
                final_phase = _phase(bundle, ids["final_ids"], cutoff="2021-01-01", phase="final_refit")
                for captured, expected, cohort in ((captures[0], train_phase, ids["train_ids"]), (captures[1], final_phase, ids["final_ids"])):
                    np.testing.assert_array_equal(captured[0], cohort)
                    np.testing.assert_array_equal(captured[1], _targets(bundle, expected))
                validation = next(p for p in auxiliary_phases if p.phase == "validation")
                np.testing.assert_array_equal(validation.source_ids, ids["validation_ids"])
                self.assertTrue(np.isfinite(validation.percentile_target[ids["validation_ids"]]).all())
                self.assertEqual(validation.cutoff, pd.Timestamp(fold["score_start"]))

    def test_categorical_evaluation_fallback_keeps_explicit_validation_sources(self):
        import torch
        for profile, recipe in _profiles("netpnl_positive_binary"):
            with self.subTest(profile=profile.name):
                bundle, _fold, ids = _fixture(profile)
                used = ids["validation_ids"]
                phase = _phase(bundle, used, cutoff="2021-01-01", phase="validation")
                logits = np.column_stack((np.zeros(len(used)), np.linspace(-1., 1., len(used))))
                kwargs = dict(args=SimpleNamespace(evaluation_batch_size=64), plan=None, profile=profile,
                    target_builder=recipe.training_policy.target_builder, group_table=bundle.group_table,
                    raw_target=bundle.raw_target, percentile_target=phase.percentile_target,
                    **trainer._phase_auxiliary_targets(bundle.group_table, phase, recipe),
                    raw_r_loss_name=None, raw_r_delta=None, phase_supervision=phase)
                with (
                    patch.object(trainer, "_predict_logits", return_value=logits),
                    patch.object(trainer, "_training_target_for_profile", wraps=trainer._training_target_for_profile) as target,
                ):
                    before = trainer._evaluate_epoch_split(torch, None, None, None, used, **kwargs)
                    np.testing.assert_array_equal(target.call_args.kwargs["fit_ids"], used)
                    bundle.raw_target[:9] = np.linspace(-1e10, 1e10, 9)
                    after = trainer._evaluate_epoch_split(torch, None, None, None, used, **kwargs)
                self.assertEqual(before["joint_quadrant_metrics"], after["joint_quadrant_metrics"])

    def test_ordinal_and_binary_controls_preserve_loss_gradient_and_validation(self):
        import torch
        for profile, recipe in _profiles():
            if recipe.pairwise_reduction != "equal_pair_weight" and recipe.training_policy.categorical_class_count is None:
                continue
            with self.subTest(profile=profile.name):
                bundle, _fold, ids = _fixture(profile)
                old_pct = trainer.build_daily_percentile_targets(
                    bundle.raw_target, np.isin(np.arange(len(bundle.raw_target)), ids["final_ids"]),
                    bundle.group_table["date"],
                )
                train = _phase(bundle, ids["train_ids"])
                old = trainer._training_target_for_profile(profile, bundle.raw_target, old_pct, bundle.group_table, fit_ids=ids["train_ids"])[ids["train_ids"]]
                new = _targets(bundle, train)[ids["train_ids"]]
                if recipe.training_policy.categorical_class_count is not None:
                    np.testing.assert_array_equal(old, new)
                    evidence = []
                    for values in (old, new):
                        logits = torch.tensor(np.column_stack((np.zeros(6), np.linspace(-1., 1., 6))), requires_grad=True)
                        if getattr(recipe.training_policy, "categorical_decision_column", None):
                            from filters.breakout_quality.categorical_decision import payoff_cross_entropy
                            loss = payoff_cross_entropy(torch, logits, torch.tensor(values))
                        else:
                            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(values, dtype=torch.long))
                        loss.backward()
                        evidence.append((float(loss.detach()), logits.grad.numpy().copy()))
                    self.assertEqual(evidence[0][0], evidence[1][0])
                    np.testing.assert_array_equal(evidence[0][1], evidence[1][1])
                else:
                    # Both ordinal objectives depend only on strict directions/ties.
                    np.testing.assert_array_equal(np.sign(old[:, None] - old), np.sign(new[:, None] - new))
                    old_loss = _scalar_loss(old, recipe, bundle.group_table.iloc[ids["train_ids"]]["date"])
                    new_loss = _scalar_loss(new, recipe, bundle.group_table.iloc[ids["train_ids"]]["date"])
                    self.assertEqual(old_loss[0], new_loss[0])
                    np.testing.assert_array_equal(old_loss[1], new_loss[1])
                val = _phase(bundle, ids["validation_ids"], cutoff="2021-01-01", phase="validation")
                np.testing.assert_array_equal(old_pct[ids["validation_ids"]], val.percentile_target[ids["validation_ids"]])


    def test_expected_win_ndcg_uses_full_roster_and_only_mature_rank_positions(self):
        import torch
        from filters.breakout_quality.pairwise_confidence_ranking import expected_pairwise_win_fraction
        z = np.array([[.914, -3.120], [2.251, 2.822], [-5.853, -3.907],
                      [.384, -.949], [-.050, -2.559], [.8, .2], [-.3, .6], [2., -1.]], dtype=np.float32)
        dates = np.array(['2020-01-02'] * 5 + ['2020-01-03'] * 3)
        scores = expected_pairwise_win_fraction(z, dates)
        short = expected_pairwise_win_fraction(z[:3], dates[:3])
        self.assertNotEqual(np.argsort(-scores[:3], kind='stable').tolist(),
                            np.argsort(-short, kind='stable').tolist())
        self.assertNotEqual(np.argsort(-scores[:3], kind='stable').tolist(),
                            np.argsort(-z[:3, 0], kind='stable').tolist())
        y = torch.tensor([.2, 1., .2, float('nan'), float('nan'), 0., 1., float('nan')])
        embedding = torch.tensor(z, requires_grad=True)
        order = torch.tensor(scores, requires_grad=True)
        loss, count = trainer._pairwise_logistic_loss(
            torch, order, y, dates, reduction='full_list_delta_ndcg_weighted',
            pair_comparison_coordinates=embedding,
        )
        # Independent small-list reference: mature positions/IDCG only, then
        # aggregate numerator/denominator across dates rather than average days.
        numerator = torch.tensor(0.)
        denominator = 0.
        day_means = []
        for ids in (np.array([0, 1, 2]), np.array([5, 6])):
            gain = y[ids].numpy()
            discounts = 1 / np.log2(np.arange(1, len(ids) + 1) + 1)
            by_item = np.empty(len(ids))
            by_item[np.argsort(-scores[ids], kind='stable')] = discounts
            idcg = np.dot(np.sort(gain)[::-1], discounts)
            local_num, local_den = torch.tensor(0.), 0.
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    if gain[i] == gain[j]:
                        continue
                    weight = abs(float(gain[i] - gain[j])) * abs(by_item[i] - by_item[j]) / idcg
                    a, b = embedding[ids[i]], embedding[ids[j]]
                    logit = (a[0] - b[0]) + a[0] * b[1] - a[1] * b[0]
                    label = torch.tensor(float(gain[i] > gain[j]))
                    local_num = local_num + weight * torch.nn.functional.binary_cross_entropy_with_logits(logit, label)
                    local_den += weight
            numerator = numerator + local_num
            denominator += local_den
            day_means.append(float(local_num.detach()) / local_den)
        expected = numerator / denominator
        self.assertEqual(count, 3)
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=6)
        self.assertGreater(abs(float(expected.detach()) - np.mean(day_means)), 1e-4)
        actual_grad = torch.autograd.grad(loss, embedding, retain_graph=True)[0]
        ref_grad = torch.autograd.grad(expected, embedding)[0]
        torch.testing.assert_close(actual_grad, ref_grad, atol=2e-6, rtol=2e-6)
        self.assertIsNone(torch.autograd.grad(loss, order, allow_unused=True)[0])
        self.assertTrue(torch.equal(actual_grad[[3, 4, 7]], torch.zeros((3, 2))))

    def test_expected_win_ndcg_stable_ties_and_missing_gain_are_excluded(self):
        import torch
        z = torch.tensor([[.7, .4], [-.2, .6], [.3, -.1], [9., 7.]], requires_grad=True)
        scores = torch.tensor([.5, .5, .5, .99], requires_grad=True)
        y = torch.tensor([1., .5, 0., float('nan')])
        options = dict(reduction='full_list_delta_ndcg_weighted')
        full, count = trainer._pairwise_logistic_loss(torch, scores, y, ['2020'] * 4,
                                                     pair_comparison_coordinates=z, **options)
        short, count2 = trainer._pairwise_logistic_loss(torch, scores[:3], y[:3], ['2020'] * 3,
                                                       pair_comparison_coordinates=z[:3], **options)
        self.assertEqual(count, count2)
        torch.testing.assert_close(full, short, atol=0, rtol=0)
        # Holding S fixed, changing an excluded row or its unavailable outcome
        # cannot alter gain, IDCG, rank membership or the mature gradient.
        changed = y.clone()
        changed[3] = 1e8
        masked, _ = trainer._pairwise_logistic_loss(torch, scores, changed, ['2020'] * 4,
            pair_comparison_coordinates=z, item_eligibility=np.array([True, True, True, False]), **options)
        torch.testing.assert_close(full, masked, atol=0, rtol=0)
        discounts = 1 / np.log2(np.arange(1, 4) + 1)
        pair_weights = []
        pair_losses = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            pair_weights.append(float(y[i] - y[j]) * abs(discounts[i] - discounts[j]) / np.dot(y[:3].numpy(), discounts))
            a, b = z[i], z[j]
            pair_losses.append(torch.nn.functional.softplus(-((a[0]-b[0])+a[0]*b[1]-a[1]*b[0])))
        ref = sum(w * l for w, l in zip(pair_weights, pair_losses)) / sum(pair_weights)
        torch.testing.assert_close(full, ref, atol=1e-7, rtol=1e-6)

    def test_full_roster_order_has_no_bn_rng_gradient_or_mode_side_effects(self):
        import torch
        from filters.breakout_quality.pairwise_confidence_ranking import expected_pairwise_win_fraction
        z = np.array([[.9, -3.], [2.2, 2.8], [-5.8, -3.9], [.4, -.9], [-.1, -2.5]], dtype=np.float32)
        dates = pd.Series(pd.to_datetime(['2020-01-02'] * 4 + ['2020-01-03']))
        model = torch.nn.BatchNorm1d(2)
        model.train()
        buffers = {name: value.clone() for name, value in model.named_buffers()}
        rng = torch.get_rng_state().clone()
        seen = []
        def inference(_torch, current, _features, _context, ids, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            current.eval()
            seen.extend(ids.tolist())
            return current(torch.tensor(z[ids])).numpy()
        with patch.object(trainer, '_predict_logits', side_effect=inference):
            actual = trainer._detached_pairwise_order_scores(
                torch, model, np.zeros((5, 1, 1)), np.zeros((5, 0)), np.array([2, 0, 4]),
                group_dates=dates, date_rosters=dates.groupby(dates).indices,
                batch_size=2, plan=None,
            )
        self.assertEqual(seen, [0, 1, 2, 3, 4])
        self.assertTrue(model.training)
        for name, value in model.named_buffers():
            torch.testing.assert_close(value, buffers[name], atol=0, rtol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        model.eval()
        with torch.no_grad():
            all_z = model(torch.tensor(z)).numpy()
        expected = expected_pairwise_win_fraction(all_z, dates)[[2, 0, 4]]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual[-1], .5)

    def test_probabilistic_ndcg_actual_optimizer_keeps_mature_samples_and_gradients(self):
        import torch
        from core.breakout_quality_runtime import TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY
        from filters.breakout_quality.pairwise_confidence_ranking import expected_pairwise_win_fraction
        z = np.array([[.914, -3.120], [2.251, 2.822], [-5.853, -3.907],
                      [.384, -.949], [-.050, -2.559]], dtype=np.float32)
        class Table(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.values = torch.nn.Parameter(torch.tensor(z))
                self.training_rows = []
            def forward(self, x, context):
                ids = x[:, 0, 0].long()
                if self.training:
                    self.training_rows.extend(ids.tolist())
                return self.values[ids]
        model = Table()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        dates = pd.Series(pd.to_datetime(['2020-01-02'] * 5))
        truth = np.array([.2, 1., .2, np.nan, np.nan], dtype=np.float32)
        scores = torch.tensor(expected_pairwise_win_fraction(z, dates))
        ref_z = torch.tensor(z, requires_grad=True)
        reference, _ = trainer._pairwise_logistic_loss(torch, scores, torch.tensor(truth), dates,
            reduction='full_list_delta_ndcg_weighted', pair_comparison_coordinates=ref_z)
        reference.backward()
        plan = trainer.resolve_torch_execution_plan(torch, requested_device='cpu', mixed_precision=False,
            mixed_precision_dtype='auto', deterministic_algorithms=True, allow_tf32=False)
        actual = trainer._train_epoch(torch, model, optimizer, np.arange(5, dtype=np.float32).reshape(5, 1, 1),
            np.zeros((5, 0), dtype=np.float32), np.array([0, 1, 2]), truth, dates,
            training_objective=TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY, batch_size=8, seed=42,
            gradient_clip_norm=0., plan=plan, grad_scaler=None, prefetch_batches=0,
            pairwise_reduction='full_list_delta_ndcg_weighted')
        self.assertEqual(model.training_rows, [0, 1, 2])
        self.assertAlmostEqual(actual, float(reference.detach()), places=6)
        torch.testing.assert_close(model.values.grad, ref_z.grad, atol=1e-7, rtol=1e-6)
        np.testing.assert_array_equal(model.values.detach().numpy()[3:], z[3:])
        self.assertTrue(model.training)


class HistoricalPrefixCases(TestCase):
    @staticmethod
    def _prices(count=400):
        dates = pd.bdate_range("2018-01-01", periods=count)
        close = np.full(count, 100.)
        close[299:] = 102.
        high = close + 1.
        high[300:] = 110.
        low = close - 1.
        return pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": np.full(count, 1000.)}, index=dates)

    def test_actual_event_producer_and_daily_loader_prefix_membership(self):
        from filters.breakout_quality.contract import DEFAULT_LABEL_POLICY
        from filters.breakout_quality.dataset_store import resolve_dataset_paths
        from filters.breakout_quality import daily_ranker_data as daily
        from services.breakout_quality import dataset_builder as event
        # Pick an existing daily component profile by capability, not model identity.
        profile = next(p for p, r in _profiles("scalar_pairwise", "full_list_delta_ndcg_weighted")
                       if r.target_policy.materialization_mode == CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT)
        full = self._prices()
        benchmark = full.copy()
        benchmark.loc[:, ["Open", "Close"]] = 100.
        benchmark["High"] = 101.
        benchmark["Low"] = 99.
        previous = None
        first_feature = None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_path, bench_path, control_path = (root / name for name in ("2330.csv", "0050.csv", "2317.csv"))
            benchmark.reset_index(names="Date").to_csv(bench_path, index=False)
            full.reset_index(names="Date").to_csv(control_path, index=False)
            for count in (299, 300, 301, 339, 340, 359, 360):
                with self.subTest(prefix=count), redirect_stdout(StringIO()):
                    full.iloc[:count].reset_index(names="Date").to_csv(stock_path, index=False)
                    output = root / f"out_{count}"
                    output.mkdir()
                    paths = resolve_dataset_paths(output)
                    with (
                        patch.object(event, "PROJECT_ROOT", root),
                        patch.object(event, "dataset_output_dir", return_value=output),
                        patch.object(event, "dataset_paths", return_value=paths),
                        patch.object(event, "discover_dataset_csv_inputs", return_value=([("0050", bench_path), ("2330", stock_path)], [])),
                        patch.object(event, "build_source_data_inventory", return_value={"synthetic": True}),
                    ):
                        self.assertEqual(event._full_build(SimpleNamespace(max_tickers=0, filter_id="synthetic", dataset="reduced"), DEFAULT_LABEL_POLICY, started=time.perf_counter()), 0)
                    events = pd.read_csv(paths.events)
                    selected = events[events["date"] == str(full.index[299].date())]
                    self.assertEqual(bool(len(selected)), count >= 300)
                    if count >= 300:
                        feature = np.load(paths.feature_bank, allow_pickle=False)[int(selected.iloc[0]["group_index"])]
                        if first_feature is not None:
                            np.testing.assert_array_equal(feature, first_feature)
                        first_feature = feature.copy()
                    if count >= 340:
                        self.assertTrue(selected["label"].isin([0, 1]).all())
                        if previous is not None:
                            pd.testing.assert_frame_equal(selected.reset_index(drop=True), previous)
                        previous = selected.reset_index(drop=True)
                    elif count >= 300:
                        self.assertTrue((selected["label"] == -1).all())
                    summary = {"dataset": "reduced", "source_data_date_range": {"end": str(full.index[-1].date())}}
                    outer = {"effective_oos_end_date": str(full.index[-1].date()), "oos_start_date": "2019-01-01"}
                    with (
                        patch.object(daily, "load_validated_dataset_bundle", return_value=(summary, None, None, None, events)),
                        patch.object(daily, "resolve_breakout_quality_outer_policy", return_value=outer),
                        patch.object(daily, "discover_dataset_csv_inputs", return_value=([("0050", bench_path), ("2317", control_path), ("2330", stock_path)], [])),
                    ):
                        bundle = daily.load_daily_universal_ranker_data(filter_id="synthetic", model_architecture="inception_time_v1", experiment_profile=profile.name, preload_feature_bank=False, allow_stale_source=True, project_root=root)
                    rows = bundle.group_table[bundle.group_table["ticker"].astype(str) == "2330"]
                    self.assertEqual(len(rows), max(0, count - 299))
                    self.assertEqual(int(bundle.target_valid[rows.index].sum()), max(0, count - 339))
                    if count >= 300:
                        first = rows[rows["source_pos"] == 299]
                        self.assertEqual(len(first), 1)
                        self.assertEqual(bool(bundle.target_valid[first.index[0]]), count >= 340)
            # Old ingestion evidence cannot silently reuse the physical cache,
            # even when its original files and source CSV inventory still match.
            from filters.breakout_quality import dataset_readiness, workflow_io
            current_summary = paths.summary.read_bytes()
            artifact_bytes = {key: value.read_bytes() for key, value in paths.artifact_paths().items()}
            readiness_args = dict(filter_id="synthetic", dataset="reduced", max_tickers=0, model_architecture="inception_time_v1")
            with (
                patch.object(dataset_readiness, "resolve_filter_output_dir", return_value=output),
                patch.object(dataset_readiness, "build_source_data_inventory", return_value={"synthetic": True}),
                patch.object(workflow_io, "dataset_paths", return_value=paths),
            ):
                self.assertTrue(dataset_readiness.collect_dataset_readiness(root, **readiness_args).ready)
                legacy = json.loads(current_summary)
                legacy.pop("dataset_ingestion_contract_version")
                paths.summary.write_text(json.dumps(legacy), encoding="utf-8")
                stale = dataset_readiness.collect_dataset_readiness(root, **readiness_args)
                self.assertFalse(stale.ready)
                self.assertEqual(stale.refresh_mode, "rebuild")
                self.assertTrue(any("ingestion" in reason for reason in stale.reasons))
                with self.assertRaisesRegex(ValueError, "ingestion"):
                    workflow_io.load_validated_dataset_bundle("synthetic", require_current_source=False)
                paths.summary.write_bytes(current_summary)
                self.assertTrue(dataset_readiness.collect_dataset_readiness(root, **readiness_args).ready)
                self.assertEqual(artifact_bytes, {key: value.read_bytes() for key, value in paths.artifact_paths().items()})
            # A stock's complete window cannot manufacture a missing benchmark
            # window. Reader admission still leaves the causal eligibility check.
            benchmark.iloc[:299].reset_index(names="Date").to_csv(bench_path, index=False)
            from filters.breakout_quality.features import build_breakout_quality_dataset_for_frame
            absent = build_breakout_quality_dataset_for_frame(full.iloc[:340], benchmark.iloc[:299], ticker="2330", policy=DEFAULT_LABEL_POLICY)
            self.assertEqual(len(absent.events), 0)

