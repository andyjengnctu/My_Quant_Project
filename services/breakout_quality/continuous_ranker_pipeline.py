"""Reusable continuous-ranker data, training, and inference pipeline.

The learning implementation remains centralized in ``train_continuous_ranker``.  This module
provides a public orchestration API for full-Selection training and rolling point-in-time folds
without duplicating loss, epoch-selection, refit, or inference semantics.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.breakout_quality_registry import (
    TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS,
)
from core.breakout_quality_runtime import get_continuous_ranker_training_policy
from filters.breakout_quality.inference import strict_parallel_batched_logits
from filters.breakout_quality.same_date_relations import build_previous_relation_date_indices
from filters.breakout_quality.models.factory import (
    count_trainable_parameters,
    require_torch,
)
from filters.breakout_quality.torch_runtime import resolve_torch_execution_plan
from filters.breakout_quality.contract import LABEL_PASS
from filters.breakout_quality.continuous_ranker_data import ContinuousRankerDataBundle
from filters.breakout_quality.pit_group_selection import build_training_scope_mask
from filters.breakout_quality.profile_ranker_data import load_profile_continuous_ranker_data
from services.breakout_quality import ranker_training as ranker_api
from services.breakout_quality.price_input_source import resolve_feature_price_source
from services.breakout_quality.trade_count_source import resolve_trade_count_feature_source


# Execution-only, single-workflow handoff. No persistent artifact, model identity
# or REUSE state is published here. Only an explicitly scoped PIT build->audit
# may reuse the already-computed canonical stock/day bundle.
_PIT_TRADE_PATH_HANDOFF: ContextVar[dict | None] = ContextVar(
    "pit_trade_path_bundle_handoff", default=None,
)


@contextmanager
def same_workflow_pit_bundle_handoff():
    """Bound a model-build/Audit data handoff to exactly one authorized run."""
    token = _PIT_TRADE_PATH_HANDOFF.set({})
    try:
        yield
    finally:
        _PIT_TRADE_PATH_HANDOFF.reset(token)


def _bundle_data_witness(bundle: ContinuousRankerDataBundle) -> str:
    """Detect mutation of canonical Target/sample evidence while model FIT runs."""
    digest = sha256()
    for values in (bundle.raw_target, bundle.target_valid, bundle.group_context):
        arr = np.ascontiguousarray(np.asarray(values))
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(arr.tobytes())
    digest.update(pd.util.hash_pandas_object(bundle.group_table, index=True).to_numpy(
        dtype=np.uint64,
    ).tobytes())
    digest.update(json.dumps(bundle.target_manifest, ensure_ascii=False,
                             sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def _handoff_source_is_current(
    *, root: Path, filter_id: str, bundle: ContinuousRankerDataBundle,
    summary_sha256: str, data_witness: str,
) -> bool:
    """Recheck canonical input *content*, dataset bytes and policy before reuse.

    Any mismatch is a cache miss: the ordinary loader remains the sole
    authority for a changed/stale source. An in-memory handoff must not use
    source mtime or the score manifest's presence as its only evidence.
    """
    from filters.breakout_quality.artifacts import build_file_manifest
    from filters.breakout_quality.source_inventory import build_source_data_inventory
    from filters.breakout_quality.splits import resolve_breakout_quality_outer_policy
    from filters.breakout_quality.workflow_io import dataset_paths
    from core.file_integrity import compute_file_sha256

    paths = dataset_paths(filter_id)
    if compute_file_sha256(paths.summary) != summary_sha256:
        return False
    if (build_source_data_inventory(root, str(bundle.summary["dataset"]))
            != bundle.summary.get("source_data_inventory")):
        return False
    artifact_records = bundle.summary.get("source_dataset_artifacts")
    if not isinstance(artifact_records, dict):
        return False
    for name, path in paths.artifact_paths().items():
        if build_file_manifest(path) != artifact_records.get(name):
            return False
    # The Dataset publication may include a separately stored market-set
    # generation. It is part of the canonical input snapshot even though the
    # in-memory bundle records only the ordinary feature-bank artifacts.
    # Apply the same byte-level attestation as the persistent diagnostic reader
    # before handing an earlier PIT bundle to the subsequent Audit.
    summary = json.loads(paths.summary.read_text(encoding="utf-8-sig"))
    if not isinstance(summary, dict) or compute_file_sha256(paths.summary) != summary_sha256:
        return False
    market_records = summary.get("market_set_artifacts")
    if summary.get("market_set_contract") is not None and not isinstance(market_records, dict):
        return False
    if isinstance(market_records, dict):
        for name, path in paths.market_set_artifact_paths().items():
            if build_file_manifest(path) != market_records.get(name):
                return False
    source_range = bundle.summary.get("source_data_date_range") or {}
    if (resolve_breakout_quality_outer_policy(
            root, source_data_end_date=str(source_range["end"]),
        ) != bundle.outer_policy):
        return False
    return _bundle_data_witness(bundle) == data_witness


def _handoff_key(
    *, root: Path, filter_id: str, model_architecture: str,
    experiment_profile: str, seed: int | None, target_lineage: dict,
) -> str:
    payload = {
        "root": str(root.resolve()), "filter_id": str(filter_id),
        "architecture": str(model_architecture), "profile": str(experiment_profile),
        "seed": seed, "target_lineage": target_lineage,
    }
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                             default=str).encode("utf-8")).hexdigest()


def load_continuous_ranker_data(
    *,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    preload_feature_bank: bool,
    allow_stale_source: bool,
    project_root: Path | None = None,
    progress_callback=None,
    seed: int | None = None,
    authorized_target_dependency_build: bool = False,
) -> ContinuousRankerDataBundle:
    """Compatibility facade for the domain-layer canonical sample provider."""

    kwargs = {
        "filter_id": filter_id,
        "model_architecture": model_architecture,
        "experiment_profile": experiment_profile,
        "preload_feature_bank": bool(preload_feature_bank),
        "allow_stale_source": bool(allow_stale_source),
        "progress_callback": progress_callback,
    }
    if project_root is not None:
        kwargs["project_root"] = Path(project_root)
    alternate = resolve_feature_price_source(
        model_architecture=str(model_architecture),
        project_root=kwargs.get("project_root", Path(__file__).resolve().parents[2]),
        create=True,
    )
    activity = resolve_trade_count_feature_source(
        model_architecture=str(model_architecture),
        project_root=kwargs.get("project_root", Path(__file__).resolve().parents[2]),
    )
    from services.breakout_quality.market_distribution_source import resolve_market_distribution_source
    distribution = resolve_market_distribution_source(
        model_architecture=str(model_architecture),
        project_root=kwargs.get("project_root", Path(__file__).resolve().parents[2]),
    )
    # One capability owner resolves this trade-path recipe and its seed-scoped
    # materializer; the generic FIT loader never selects a model-specific teacher.
    from services.breakout_quality.trade_path_target_source import loader_kwargs_for_trade_path
    kwargs.update(loader_kwargs_for_trade_path(
        experiment_profile=str(experiment_profile),
        project_root=kwargs.get('project_root', Path(__file__).resolve().parents[2]),
        seed=seed, authorized_build=authorized_target_dependency_build,
    ))
    handoff = _PIT_TRADE_PATH_HANDOFF.get()
    # Only the verified real-path, same-seed source without external feature
    # dependencies can be handed off. Every call above still validates the
    # canonical Optimizer/teacher provenance before a handoff is considered.
    eligible_handoff = (
        handoff is not None and kwargs.get("target_materializer") is not None
        and isinstance(kwargs.get("target_lineage"), dict)
        and alternate is None and activity is None and distribution is None
        and not allow_stale_source and not authorized_target_dependency_build
    )
    key = None
    if eligible_handoff:
        key = _handoff_key(
            root=Path(kwargs.get("project_root", Path(__file__).resolve().parents[2])),
            filter_id=filter_id, model_architecture=model_architecture,
            experiment_profile=experiment_profile, seed=seed,
            target_lineage=kwargs["target_lineage"],
        )
        held = handoff.get("bundle")
        if held is not None and held["key"] == key:
            # Source-content attestation is independent of the prior FIT. If
            # the dataset changed, the existing canonical provider reruns.
            if _handoff_source_is_current(
                root=Path(kwargs.get("project_root", Path(__file__).resolve().parents[2])),
                filter_id=filter_id, bundle=held["bundle"],
                summary_sha256=held["summary_sha256"],
                data_witness=held["data_witness"],
            ):
                handoff.pop("bundle", None)  # one shot, never a cross-run cache
                print("[PIT data] 本次工作已驗證的 Target 資料直接交接 Audit", flush=True)
                return held["bundle"]
    bundle = load_profile_continuous_ranker_data(
        **kwargs, feature_price_source=alternate, feature_trade_count_source=activity,
        feature_market_distribution_source=distribution,
    )
    # Publish only a disposable post-replay diagnostic projection from this
    # canonical model data producer. No FIT, score or Replay may read it.
    if (kwargs.get("target_materializer") is not None
            and isinstance(kwargs.get("target_lineage"), dict)
            and alternate is None and activity is None and distribution is None
            and not allow_stale_source and not authorized_target_dependency_build):
        from services.breakout_quality.real_path_diagnostic_cache import publish_real_path_diagnostic
        publish_real_path_diagnostic(
            root=Path(kwargs.get("project_root", Path(__file__).resolve().parents[2])),
            filter_id=filter_id, architecture=model_architecture,
            profile=experiment_profile, seed=int(seed),
            target_lineage=kwargs["target_lineage"], bundle=bundle,
        )
    if eligible_handoff:
        from core.file_integrity import compute_file_sha256
        from filters.breakout_quality.workflow_io import dataset_paths
        handoff["bundle"] = {
            "key": key, "bundle": bundle,
            "summary_sha256": compute_file_sha256(dataset_paths(filter_id).summary),
            "data_witness": _bundle_data_witness(bundle),
        }
    return bundle


def primary_audit_metric_scope(bundle: ContinuousRankerDataBundle) -> str:
    if bundle.profile.training_sample_scope == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS:
        return "all_valid_target"
    return "pass_only_target"


def calculate_descriptive_rank_quality(
    dates: np.ndarray,
    scores: np.ndarray,
    raw_targets: np.ndarray,
    *,
    top_k: int,
    boundary_width: int,
) -> dict[str, Any]:
    """Return canonical same-day rank and Top-K diagnostics for one score scope."""

    date_values = pd.to_datetime(pd.Series(dates), errors="raise").dt.normalize()
    score_values = np.asarray(scores, dtype=np.float64)
    target_values = np.asarray(raw_targets, dtype=np.float64)
    if not (len(date_values) == len(score_values) == len(target_values)):
        raise ValueError("rank quality input長度不一致")
    valid = np.isfinite(score_values) & np.isfinite(target_values)
    date_values = date_values[valid].reset_index(drop=True)
    score_values = score_values[valid]
    target_values = target_values[valid]
    if len(score_values) == 0:
        daily = ranker_api.daily_rank_metrics(
            np.empty(0, dtype="datetime64[ns]"),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
        return {**daily, "top_k_quality": None}
    percentile = ranker_api.build_daily_percentile_targets(
        target_values,
        np.ones(len(target_values), dtype=bool),
        date_values,
    )
    daily = ranker_api.daily_rank_metrics(
        date_values.to_numpy(), score_values, target_values
    )
    top_k_quality = ranker_api.daily_top_k_metrics(
        date_values.to_numpy(),
        score_values,
        target_values,
        percentile,
        top_k=int(top_k),
        boundary_width=int(boundary_width),
    )
    return {**daily, "top_k_quality": top_k_quality}


def calculate_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Return the canonical continuous-ranker Spearman metric."""

    return ranker_api.calculate_spearman(x, y)


def resolve_ranker_execution_plan(args):
    torch, _nn = require_torch()
    plan = resolve_torch_execution_plan(
        torch,
        requested_device=str(args.device),
        mixed_precision=bool(args.mixed_precision),
        mixed_precision_dtype=str(args.mixed_precision_dtype),
        deterministic_algorithms=bool(args.deterministic_algorithms),
        allow_tf32=bool(args.allow_tf32),
    )
    if plan.device_type == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            if "cannot set number of interop threads" not in str(exc):
                raise
    return torch, plan


def build_percentile_target(
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
) -> np.ndarray:
    ids = np.asarray(group_ids, dtype=np.int64)
    mask = np.zeros(bundle.raw_target.shape, dtype=bool)
    mask[ids] = True
    return ranker_api.build_daily_percentile_targets(
        bundle.raw_target,
        mask,
        bundle.group_table["date"],
    )


def select_epoch(
    torch,
    bundle: ContinuousRankerDataBundle,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    *,
    args,
    plan,
    selection_metrics_only: bool = False,
    progress_callback=None,
    information_cutoff: str | None = None,
    inner_cutoff: str,
    fit_cutoff: str,
) -> dict[str, Any]:
    evaluate_train_metrics = (
        bundle.profile.training_sample_scope
        != TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
    )
    return ranker_api.select_epoch(
        torch,
        bundle.feature_bank,
        bundle.group_context,
        bundle.group_table,
        bundle.raw_target,
        np.asarray(train_ids, dtype=np.int64),
        np.asarray(validation_ids, dtype=np.int64),
        args=args,
        plan=plan,
        evaluate_train_metrics=evaluate_train_metrics,
        selection_metrics_only=bool(selection_metrics_only),
        progress_callback=progress_callback,
        information_cutoff=information_cutoff,
        inner_cutoff=inner_cutoff,
        fit_cutoff=fit_cutoff,
    )


def fit_final(
    torch,
    bundle: ContinuousRankerDataBundle,
    final_ids: np.ndarray,
    *,
    epochs: int,
    args,
    plan,
    progress_callback=None,
    epoch_selection: dict | None = None,
    fit_cutoff: str,
):
    return ranker_api.fit_final(
        torch,
        bundle.feature_bank,
        bundle.group_context,
        bundle.raw_target,
        bundle.group_table,
        np.asarray(final_ids, dtype=np.int64),
        epochs=int(epochs),
        args=args,
        plan=plan,
        phase_label="Fold歷史資料重訓",
        progress_callback=progress_callback,
        epoch_selection=epoch_selection,
        fit_cutoff=fit_cutoff,
    )


def predict_scores(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> np.ndarray:
    return ranker_api.predict_scores(
        torch,
        model,
        bundle.feature_bank,
        bundle.group_context,
        np.asarray(group_ids, dtype=np.int64),
        batch_size=int(batch_size),
        plan=plan,
        training_objective=bundle.profile.training_objective,
        group_dates=bundle.group_table["date"],
    )


def predict_score_output_payload(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return canonical primary score plus runtime-owned persisted sidecar heads."""

    training_policy = get_continuous_ranker_training_policy(
        str(bundle.profile.training_objective)
    )
    output_policy = training_policy.score_output_policy
    if training_policy.categorical_class_count is not None:
        ids = np.asarray(group_ids, dtype=np.int64)
        logits = strict_parallel_batched_logits(
            torch, model, bundle.feature_bank, bundle.group_context,
            indices=ids, batch_size=int(batch_size), workers=1, execution_plan=plan,
        ).astype(np.float64)
        if logits.ndim != 2 or logits.shape[1] != int(training_policy.categorical_class_count):
            raise ValueError("categorical score payload width mismatch")
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
        extras = {column: probs[:, i].copy() for i, column in enumerate(training_policy.categorical_score_columns)}
        decision_column = getattr(training_policy, "categorical_decision_column", None)
        if decision_column:
            from filters.breakout_quality.categorical_decision import payoff_trade_decisions
            extras[decision_column] = payoff_trade_decisions(logits)
        return probs[:, int(training_policy.categorical_primary_class)].copy(), extras
    if output_policy is None:
        primary = predict_scores(
            torch, model, bundle, group_ids,
            batch_size=int(batch_size), plan=plan,
        )
        return primary, {}

    ids = np.asarray(group_ids, dtype=np.int64)
    logits = strict_parallel_batched_logits(
        torch,
        model,
        bundle.feature_bank,
        bundle.group_context,
        indices=ids,
        batch_size=int(batch_size),
        workers=1,
        execution_plan=plan,
        output_head=str(output_policy.output_head),
        same_date_group_labels=(
            pd.to_datetime(bundle.group_table.iloc[ids]["date"], errors="raise")
            .dt.normalize()
            .to_numpy(dtype="datetime64[D]")
            if bool(getattr(model, "requires_same_date_relations", False))
            else None
        ),
        same_date_relation_history_indices=(
            build_previous_relation_date_indices(
                bundle.group_table["date"],
                ids,
                history_steps=int(
                    getattr(model, "same_date_relation_history_steps", 0) or 0
                ),
            )
            if int(getattr(model, "same_date_relation_history_steps", 0) or 0) > 0
            else None
        ),
    ).astype(np.float32)
    expected_width = 2 * len(output_policy.head_names)
    if logits.ndim != 2 or int(logits.shape[1]) != expected_width:
        raise ValueError(
            "continuous-ranker score-output logits shape不一致: "
            f"output_head={output_policy.output_head!r}, "
            f"expected=[N,{expected_width}], actual={tuple(logits.shape)}"
        )

    head_scores: dict[str, np.ndarray] = {}
    for head_idx, head_name in enumerate(output_policy.head_names):
        pair = logits[:, 2 * head_idx : 2 * head_idx + 2].astype(np.float64)
        shifted = pair - pair.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        head_scores[str(head_name)] = (
            exp[:, LABEL_PASS] / exp.sum(axis=1)
        ).astype(np.float32)

    primary = np.asarray(head_scores[str(output_policy.primary_head)], dtype=np.float32)
    extras = {
        str(column): np.asarray(head_scores[str(head_name)], dtype=np.float32)
        for head_name, column in output_policy.persisted_columns
        if str(column) != "breakout_quality_score"
    }
    return primary, extras


def predict_conditional_mfe_safety_scores(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return both MR-13P heads from one shared-encoder inference pass."""

    return ranker_api.predict_conditional_mfe_safety_scores(
        torch,
        model,
        bundle.feature_bank,
        bundle.group_context,
        np.asarray(group_ids, dtype=np.int64),
        batch_size=int(batch_size),
        plan=plan,
    )


def predict_safety_conditional_mfe_scores(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return Raw Safety + final Conditional-MFE from one shared-encoder pass."""

    return ranker_api.predict_safety_conditional_mfe_scores(
        torch, model, bundle.feature_bank, bundle.group_context,
        np.asarray(group_ids, dtype=np.int64), batch_size=int(batch_size), plan=plan,
        group_dates=bundle.group_table["date"],
    )


def predict_safety_raw_mfe_scores(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return Raw Safety + final Raw-MFE from one shared-encoder pass."""

    return ranker_api.predict_safety_raw_mfe_scores(
        torch, model, bundle.feature_bank, bundle.group_context,
        np.asarray(group_ids, dtype=np.int64), batch_size=int(batch_size), plan=plan,
    )


def predict_safety_raw_mfe_joint_min_scores(
    torch,
    model,
    bundle: ContinuousRankerDataBundle,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return Raw Safety / Raw-MFE / Joint-Min heads from one shared pass."""

    return ranker_api.predict_safety_raw_mfe_joint_min_scores(
        torch,
        model,
        bundle.feature_bank,
        bundle.group_context,
        np.asarray(group_ids, dtype=np.int64),
        batch_size=int(batch_size),
        plan=plan,
    )


def build_checkpoint_payload(
    model,
    bundle: ContinuousRankerDataBundle,
    *,
    args,
    plan,
    selected_epoch: int,
    fold_contract: dict[str, Any],
) -> dict[str, Any]:
    from core.fitted_sequence_input import fitted_sequence_input_checkpoint
    input_payload = fitted_sequence_input_checkpoint(model)
    expected_input = dict(dict(fold_contract.get("source_contract") or {}).get("fitted_sequence_input") or {}).get("final_refit")
    if input_payload.get("fitted_sequence_input") != expected_input:
        raise ValueError("checkpoint input normalization differs from canonical FIT contract")
    trainable_parameter_count = count_trainable_parameters(model)
    total_parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    return {
        **input_payload,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "feature_count": int(bundle.feature_bank.shape[2]),
        "context_count": int(bundle.group_context.shape[1]),
        "sequence_length": int(bundle.feature_bank.shape[1]),
        "model_spec": bundle.model_spec.as_manifest_payload(),
        "experiment_profile": str(args.experiment_profile),
        "experiment_settings": bundle.profile.as_manifest_payload(),
        "training_objective": bundle.profile.training_objective,
        "training_label_scope": bundle.profile.training_label_scope,
        "continuous_target_contract": bundle.target_manifest.get("target_contract"),
        "selected_epoch": int(selected_epoch),
        "fold_contract": dict(fold_contract),
        "torch_execution": plan.as_manifest_payload(),
        "trainable_parameter_count": int(trainable_parameter_count),
        "total_parameter_count": int(total_parameter_count),
    }


__all__ = [
    "calculate_descriptive_rank_quality",
    "calculate_spearman",
    "ContinuousRankerDataBundle",
    "build_checkpoint_payload",
    "build_percentile_target",
    "build_training_scope_mask",
    "fit_final",
    "load_continuous_ranker_data",
    "predict_conditional_mfe_safety_scores",
    "predict_safety_conditional_mfe_scores",
    "predict_safety_raw_mfe_scores",
    "predict_safety_raw_mfe_joint_min_scores",
    "predict_scores",
    "primary_audit_metric_scope",
    "resolve_ranker_execution_plan",
    "select_epoch",
]
