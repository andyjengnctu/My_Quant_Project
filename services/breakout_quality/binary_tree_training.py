"""Unpublished binary-tree fitting capability using canonical phase supervision.

No artifact publisher, Teacher producer, market inference or research-ID routing
is implemented here. Callers require separate scientific execution authorization.
"""
from __future__ import annotations

from copy import deepcopy
import importlib
import time

import numpy as np

from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
from filters.breakout_quality.phase_supervision import build_phase_supervision


def _phase_matrix(bundle, ids, *, cutoff, phase, recipe):
    ids = np.asarray(ids, dtype=np.int64)
    supervision = build_phase_supervision(
        bundle.group_table, bundle.raw_target, source_ids=ids, consumer_ids=ids,
        cutoff=cutoff, phase=phase, target_id=bundle.profile.continuous_target_id,
        target_contract=recipe.target_policy.as_target_calculation_payload(),
    )
    if "forced" in bundle.group_table and bundle.group_table.iloc[ids]["forced"].any():
        raise ValueError("terminal closeout cannot enter binary fitting")
    features = np.asarray(bundle.feature_bank[ids], dtype=np.float32)
    if features.ndim != 3 or not np.isfinite(features).all():
        raise ValueError("binary tree requires finite canonical sequence features")
    return features.reshape(len(ids), -1, order="C"), (supervision.raw_target[ids] > 0).astype(np.int8)


def fit_binary_tree(bundle, train_ids, validation_ids, final_ids, *,
                    inner_cutoff, fit_cutoff, learner, authorized=False,
                    backend=None, clock=time.monotonic):
    """Select all declared capacities then freshly refit the selected iteration.

    ``backend`` is an injectable library boundary for synthetic tests; it does
    not replace the learner in an actual study. The function never writes files.
    """
    if not authorized:
        raise PermissionError("scientific FIT requires separate execution authorization")
    from core.breakout_quality_runtime import CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE
    recipe = get_continuous_ranker_execution_recipe(bundle.profile.name)
    if (recipe.training_policy.target_builder != CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE
            or recipe.training_policy.categorical_class_count != 2):
        raise ValueError("binary tree requires the canonical natural NetPnL-positive target")
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("inner train and validation must be disjoint")
    if not set(np.concatenate([train_ids, validation_ids])).issubset(set(final_ids)):
        raise ValueError("final FIT must contain the declared legal selection cohorts")
    contract = deepcopy(learner)
    candidates = contract["capacity_candidates_in_fixed_order"]
    if not candidates or len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("candidate identities must be nonempty and unique")
    budget = contract["compute_budget"]
    maximum = int(contract["num_iterations_max"])
    if (maximum <= 0 or len(candidates) > budget["selection_fits_max"]
            or budget["final_fits_max"] < 1
            or maximum * (len(candidates) + 1) > budget["boosting_iterations_total_max"]):
        raise ValueError("declared fit exceeds frozen compute budget")
    library = backend if backend is not None else importlib.import_module(contract["package"])
    x_train, y_train = _phase_matrix(bundle, train_ids, cutoff=inner_cutoff, phase="inner_train", recipe=recipe)
    x_valid, y_valid = _phase_matrix(bundle, validation_ids, cutoff=fit_cutoff, phase="validation", recipe=recipe)
    # Final rows and bins are materialized only after validation selection.
    began = clock()
    def time_guard(started):
        def callback(_env):
            if (clock() - started > budget["per_fit_wall_seconds_max"]
                    or clock() - began > budget["all_training_wall_seconds_max"]):
                raise RuntimeError("BLOCKED_COMPUTE_BUDGET")
        callback.order = 5
        return callback
    rows = []
    for candidate in candidates:
        params = {**contract["fixed_parameters"], **{k: v for k, v in candidate.items() if k != "candidate_id"}}
        training = library.Dataset(x_train, label=y_train, params=params, free_raw_data=False)
        validation = library.Dataset(x_valid, label=y_valid, reference=training, free_raw_data=False)
        started = clock()
        stopping = contract["early_stopping"]
        callbacks = [time_guard(started), library.early_stopping(
            stopping_rounds=int(stopping["stopping_rounds"]),
            first_metric_only=bool(stopping["first_metric_only"]),
            min_delta=float(stopping["min_delta"]), verbose=False)]
        model = library.train(params, training, num_boost_round=maximum,
                              valid_sets=[validation], valid_names=["validation"], callbacks=callbacks)
        callbacks[0](None)
        iteration = int(model.best_iteration)
        if not 1 <= iteration <= maximum:
            raise ValueError("learner returned invalid best_iteration")
        probability = np.asarray(model.predict(x_valid, num_iteration=iteration), dtype=np.float64)
        if probability.shape != y_valid.shape or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError("learner returned invalid validation probabilities")
        from filters.breakout_quality.joint_mfe_d40 import joint_probabilistic_metrics
        # The existing categorical metric owner supplies CE and event Brier.
        metrics = joint_probabilistic_metrics(
            np.column_stack([1 - probability, probability]), y_valid,
            class_count=2, positive_class=1, input_is_probability=True,
        )
        rows.append({"candidate_id": candidate["candidate_id"], "best_iteration": iteration,
                     "validation_ce": metrics["cross_entropy"],
                     "validation_brier": metrics["joint_event_brier"], "parameters": params})
    selected = min(rows, key=lambda row: (row["validation_ce"], row["validation_brier"], row["candidate_id"]))
    x_final, y_final = _phase_matrix(bundle, final_ids, cutoff=fit_cutoff, phase="final_refit", recipe=recipe)
    final_data = library.Dataset(x_final, label=y_final, params=selected["parameters"], free_raw_data=False)
    guard = time_guard(clock())
    guard(None)
    model = library.train(selected["parameters"], final_data,
                          num_boost_round=selected["best_iteration"], callbacks=[guard])
    guard(None)
    return model, {"selection": rows, "selected": selected, "fresh_final_bins": True,
                   "final_early_stopping": False, "published": False}
