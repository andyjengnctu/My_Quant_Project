"""Research-only continuous rankers using the active InceptionTime model."""

from __future__ import annotations

from services.breakout_quality.ranker_output_paths import resolve_ranker_training_output_paths
from services.breakout_quality.forward_publication import (
    commit_forward_fit, forward_training_publication, published_forward_path,
)

import argparse
import json
import math
import os
import time
from types import SimpleNamespace
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from filters.breakout_quality.phase_supervision import (
    build_phase_supervision, supervision_source_mask,
)
from filters.breakout_quality.pair_membership import build_pair_membership
from core.breakout_quality_runtime import (
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE,
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
    CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE,
    CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY,
    CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
    CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS,
    CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS,
    CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED,
    CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE,
    CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
    CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
    HEAD_PAIR_WEIGHT_FROM_REQUEST,
    HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK,
    normalize_continuous_ranker_pair_weight_configuration,
    CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT,
    CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED,
    CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
    CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY,
    CONTINUOUS_RANKER_LOSS_HANDLER_DUAL_COMPONENT_R,
    CONTINUOUS_RANKER_LOSS_HANDLER_LISTWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE,
    CONTINUOUS_RANKER_TARGET_BUILDER_JOINT_MFE_D40,
    CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE,
    CONTINUOUS_RANKER_LOSS_HANDLER_PERCENTILE_MSE,
    CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_HS_QUALIFICATION_SCOPED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_DUAL_SUPERVISED_HS_SCOPED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_TOP_HS_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_STRATIFIED_MFE_DUO_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
    CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY,
    CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
    CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R,
    CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN,
    CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY,
    CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE,
    CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS,
    CONTINUOUS_RANKER_TARGET_BUILDER_DUAL_COMPONENT_R,
    CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS,
    CONTINUOUS_RANKER_TARGET_BUILDER_RAW_R,
    CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE,
    CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
    CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_PRIMARY,
    CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS,
    CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN,
    CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
    CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE,
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE,
    CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE,
    CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL,
    CONTINUOUS_RANKER_TRAINER_EVENT,
    get_continuous_ranker_training_policy,
)
from filters.breakout_quality.joint_mfe_d40 import (
    build_joint_mfe_d40_quadrants, joint_probabilistic_metrics,
)
from core.breakout_quality_runtime_resolver import (
    get_continuous_ranker_execution_recipe,
)
from core.breakout_quality_registry import (
    STRATEGY_ALIGNED_DAILY_PERCENTILE_MSE_PROFILE,
    CONTINUOUS_RANKER_TRAINING_OBJECTIVES,
    SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES,
    TRAINING_LABEL_SCOPE_ALL,
    TRAINING_LABEL_SCOPE_PASS_ONLY,
    TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS,
    NUMERICAL_EXECUTION_POLICY_ARCHITECTURE_DEFAULT,
    NUMERICAL_EXECUTION_POLICY_BF16_DYNAMIC_BACKWARD_SCALING,
    get_breakout_quality_experiment_profile,
    get_continuous_ranker_research_spec,
)
from core.breakout_quality_policy import (
    resolve_breakout_quality_random_seed,
)
from core.breakout_quality_runtime import (
    TRAINING_OBJECTIVE_DAILY_PERCENTILE_REGRESSION,
    TRAINING_OBJECTIVE_DAILY_RAW_R_REGRESSION,
    TRAINING_OBJECTIVE_DAILY_DUAL_COMPONENT_R_REGRESSION,
    TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_PARETO_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_LISTWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_SAFETY_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SAFETY_CONDITIONAL_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_HMHS_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_JOINT_MIN_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_CONDITIONAL_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE_PAIRWISE_RANKING,
    TRAINING_OBJECTIVE_DAILY_HMHS_PAIRWISE_RANKING,
)
from config.breakout_quality import (
    BREAKOUT_QUALITY_ALLOW_TF32,
    BREAKOUT_QUALITY_DEFAULT_BATCH_SIZE,
    BREAKOUT_QUALITY_DEFAULT_EPOCHS,
    BREAKOUT_QUALITY_DEFAULT_FILTER_ID,
    BREAKOUT_QUALITY_DEFAULT_GRADIENT_CLIP_NORM,
    BREAKOUT_QUALITY_DEFAULT_LEARNING_RATE,
    BREAKOUT_QUALITY_DEFAULT_WEIGHT_DECAY,
    BREAKOUT_QUALITY_DETERMINISTIC_ALGORITHMS,
    BREAKOUT_QUALITY_EARLY_STOPPING_MIN_DELTA,
    BREAKOUT_QUALITY_EARLY_STOPPING_PATIENCE,
    BREAKOUT_QUALITY_EVALUATION_BATCH_SIZE,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_TRAIN_PREFETCH_BATCHES,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_TOP_K,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_BOUNDARY_WIDTH,
    BREAKOUT_QUALITY_INNER_VALIDATION_MONTHS,
    BREAKOUT_QUALITY_MIXED_PRECISION_DTYPE,
    BREAKOUT_QUALITY_MODEL_ARCHITECTURE,
    BREAKOUT_QUALITY_PRELOAD_FEATURE_BANK,
    BREAKOUT_QUALITY_TORCH_DEVICE,
    BREAKOUT_QUALITY_USE_INNER_VALIDATION,
    BREAKOUT_QUALITY_USE_MIXED_PRECISION,
)
from filters.breakout_quality.artifacts import build_file_manifest
from filters.breakout_quality.adaptive_horizon_safety import (
    AdaptiveHorizonSafetyTargetProvider,
)
from filters.breakout_quality.continuous_ranker_data import (
    _validate_group_consistency, build_same_date_percentile_targets, source_data_end,
)
from filters.breakout_quality.pairwise_confidence_ranking import (
    expected_pairwise_win_fraction, probabilistic_pairwise_loss,
)
from filters.breakout_quality.conditional_mfe_safety import (
    ConditionalMfeSafetyTargets,
    build_conditional_mfe_safety_targets,
)
from filters.breakout_quality.safety_primary_target import build_safety_primary_targets
from filters.breakout_quality.conditional_mfe_opportunity import (
    ConditionalMfeOpportunityTargets,
    HMHS_HIGH_PERCENTILE_CUTOFF,
    build_conditional_mfe_opportunity_targets,
)
from filters.breakout_quality.hs_conditional_mfe import (
    HsConditionalMfeTargets,
    HsPriorityMfeTargets,
    build_hs_conditional_mfe_targets,
    build_hs_priority_mfe_targets,
)
from filters.breakout_quality.continuous_ranker_quality import (
    daily_top_k_metrics as shared_daily_top_k_metrics,
)
from filters.breakout_quality.continuous_target import (
    STRATEGY_ALIGNED_TARGET_ID,
    TARGET_TRADE_MATCHES_CSV_FILENAME,
    load_validated_continuous_target_arrays,
    resolve_continuous_target_dir,
)
from filters.breakout_quality.contract import (
    ARTIFACT_CONTRACT_VERSION,
    CONTEXT_COLUMNS,
    DEFAULT_LABEL_POLICY,
    DEFAULT_MANIFEST_FILENAME,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_SPLIT_FILENAME,
    FEATURE_COLUMNS,
    FILTER_FAMILY,
    LABEL_PASS,
    LABEL_REJECT,
)
from filters.breakout_quality.inference import strict_parallel_batched_logits
from filters.breakout_quality.same_date_relations import (
    build_previous_relation_date_indices,
    normalize_relation_date_key,
)
from filters.breakout_quality.mfe_safety_geometry import truth_geometry_5x5
from filters.breakout_quality.models.active import (
    ACTIVE_MODEL_ARCHITECTURES,
    build_active_model as build_model,
    get_active_model_spec as get_model_spec,
)
from filters.breakout_quality.models.runtime import (
    count_trainable_parameters,
    require_torch,
)
from filters.breakout_quality.models.spec import validate_model_sequence_length
from filters.breakout_quality.paths import (
    build_filter_artifact_paths_from_dir,
    resolve_filter_artifact_paths,
    resolve_filter_model_output_dir,
)
from filters.breakout_quality.ranker_sample_contract import (
    build_score_eligibility_contract,
    resolve_forward_oos_score_group_ids,
)
from filters.breakout_quality.ranker_training_contract import (
    CONDITIONAL_MFE_SAFETY_TRAINING_CONTRACT,
    LISTWISE_TRAINING_CONTRACT,
    PAIRWISE_TRAINING_CONTRACT,
    training_semantics,
)
from filters.breakout_quality.splits import (
    build_selection_oos_split_assignments,
    resolve_breakout_quality_outer_policy,
)
from filters.breakout_quality.torch_runtime import (
    add_torch_execution_cli_arguments,
    SUPPORTED_MIXED_PRECISION_DTYPES,
    SUPPORTED_TORCH_DEVICES,
    autocast_context,
    build_grad_scaler,
    resolve_torch_execution_plan,
    seed_torch,
)
from filters.breakout_quality.workflow_io import (
    PROJECT_ROOT,
    load_validated_dataset_bundle,
    write_json,
)
from core.console_report import (
    compact_console_enabled,
    print_artifact_paths,
    project_relative_display_path,
)
from core.training_progress import emit_trainer_pit_progress_marker

RANKER_SCHEMA_VERSION = 2
RANKER_SCORE_FILENAME = "continuous_ranker_scores.csv"
RANKER_REPORT_JSON_FILENAME = "continuous_ranker_report.json"
RANKER_REPORT_MARKDOWN_FILENAME = "continuous_ranker_report.md"
RANKER_TARGET_FILENAME = "group_target_daily_percentile.npy"
EPOCH_PROGRESS_MARKER_ENV = "BREAKOUT_QUALITY_EPOCH_PROGRESS_MARKERS"
# Canonical original-AO Safety boundary for HS qualification evidence.
HS_QUALIFICATION_P45_P55_BAND = (0.45, 0.55)


def _emit_epoch_progress_marker(phase: str, epoch: int, total_epochs: int) -> None:
    value = os.environ.get(EPOCH_PROGRESS_MARKER_ENV, "").strip().lower()
    if value not in {"1", "true", "yes", "on"}:
        return
    # PIT context is emitted from the same canonical epoch heartbeat when the
    # caller is a point-in-time builder.  This keeps fold progress near the log
    # tail instead of forcing outer orchestrators to infer it from console text.
    emit_trainer_pit_progress_marker()
    print(
        f"__BQ_EPOCH_PROGRESS__ phase={str(phase)} epoch={int(epoch)}/{int(total_epochs)}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Research-only continuous ranking training；保留9A InceptionTime與兩logit head，"
            "由experiment profile決定continuous target與label scope"
        )
    )
    parser.add_argument("--filter-id", default=BREAKOUT_QUALITY_DEFAULT_FILTER_ID)
    parser.add_argument(
        "--model-architecture",
        default=BREAKOUT_QUALITY_MODEL_ARCHITECTURE,
        choices=ACTIVE_MODEL_ARCHITECTURES,
        help="continuous ranker architecture；實際輸入能力由profile sample provider與model spec共同驗證",
    )
    parser.add_argument(
        "--experiment-profile",
        default=STRATEGY_ALIGNED_DAILY_PERCENTILE_MSE_PROFILE,
        choices=SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES,
    )
    parser.add_argument("--epochs", type=int, default=BREAKOUT_QUALITY_DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BREAKOUT_QUALITY_DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--evaluation-batch-size",
        type=int,
        default=BREAKOUT_QUALITY_EVALUATION_BATCH_SIZE,
    )
    parser.add_argument(
        "--train-prefetch-batches",
        type=int,
        default=BREAKOUT_QUALITY_CONTINUOUS_RANKER_TRAIN_PREFETCH_BATCHES,
        help="預先物化後續continuous-ranker training batches；0 表示關閉",
    )
    parser.add_argument(
        "--train-prefetch-workers",
        type=int,
        default=BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS,
        help="continuous-ranker CPU feature materialization workers；只影響feeding效能",
    )
    parser.add_argument("--lr", type=float, default=BREAKOUT_QUALITY_DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=BREAKOUT_QUALITY_DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--gradient-clip-norm",
        type=float,
        default=BREAKOUT_QUALITY_DEFAULT_GRADIENT_CLIP_NORM,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=resolve_breakout_quality_random_seed(),
        help="亂數種子；省略時使用config的BREAKOUT_QUALITY_RANDOM_SEED",
    )
    parser.add_argument(
        "--use-inner-validation",
        action=argparse.BooleanOptionalAction,
        default=BREAKOUT_QUALITY_USE_INNER_VALIDATION,
    )
    parser.add_argument(
        "--inner-validation-months",
        type=int,
        default=BREAKOUT_QUALITY_INNER_VALIDATION_MONTHS,
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=BREAKOUT_QUALITY_EARLY_STOPPING_PATIENCE,
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=BREAKOUT_QUALITY_EARLY_STOPPING_MIN_DELTA,
    )
    add_torch_execution_cli_arguments(
        parser,
        device=BREAKOUT_QUALITY_TORCH_DEVICE,
        mixed_precision=BREAKOUT_QUALITY_USE_MIXED_PRECISION,
        mixed_precision_dtype=BREAKOUT_QUALITY_MIXED_PRECISION_DTYPE,
        deterministic_algorithms=BREAKOUT_QUALITY_DETERMINISTIC_ALGORITHMS,
        allow_tf32=BREAKOUT_QUALITY_ALLOW_TF32,
    )
    parser.add_argument(
        "--preload-feature-bank",
        action=argparse.BooleanOptionalAction,
        default=BREAKOUT_QUALITY_PRELOAD_FEATURE_BANK,
    )
    parser.add_argument(
        "--allow-stale-source",
        action="store_true",
        help="只供離線重現；預設要求來源CSV inventory與dataset一致",
    )
    parser.add_argument("--model-output-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--research-output-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--reuse-fitted-model",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--require-rolling-fit-reuse",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--rolling-folds-root",
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if int(args.seed) < 0:
        parser.error("--seed 必須 >= 0")
    return args


def resolve_training_output_paths(args):
    """Compatibility facade over the shared output namespace owner."""
    return resolve_ranker_training_output_paths(args, project_root=PROJECT_ROOT)


def validate_args(args) -> None:
    profile = get_breakout_quality_experiment_profile(args.experiment_profile)
    model_spec = get_model_spec(str(args.model_architecture))
    if profile.training_objective not in CONTINUOUS_RANKER_TRAINING_OBJECTIVES:
        raise ValueError("continuous ranker命令只接受continuous ranking profile")
    execution_recipe = get_continuous_ranker_execution_recipe(str(args.experiment_profile))
    if bool(model_spec.requires_market_set) or bool(model_spec.derived_context_features):
        raise ValueError("continuous ranker不支援market-set／derived-context architecture")
    if (
        bool(model_spec.use_dataset_context)
        and execution_recipe.trainer_family != CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL
    ):
        raise ValueError("event continuous ranker只允許sequence-only architecture")
    expected_family = (
        CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL
        if profile.training_sample_scope == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
        else CONTINUOUS_RANKER_TRAINER_EVENT
    )
    if execution_recipe.trainer_family != expected_family:
        raise ValueError(
            "continuous ranker research spec與profile sample scope不一致: "
            f"profile={args.experiment_profile}, expected={expected_family}, "
            f"actual={execution_recipe.trainer_family}"
        )
    if not bool(args.use_inner_validation):
        raise ValueError("continuous ranker必須使用inner validation選epoch")
    if int(args.epochs) < 1 or int(args.batch_size) < 2 or int(args.evaluation_batch_size) < 1:
        raise ValueError("epochs>=1、batch-size>=2、evaluation-batch-size>=1")
    if int(args.train_prefetch_batches) < 0:
        raise ValueError("train-prefetch-batches必須 >=0")
    if int(getattr(args, "train_prefetch_workers", BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS)) < 1:
        raise ValueError("train-prefetch-workers必須 >=1")
    if float(args.lr) <= 0.0 or float(args.weight_decay) < 0.0:
        raise ValueError("learning rate必須>0，weight decay必須>=0")
    if float(args.gradient_clip_norm) < 0.0:
        raise ValueError("gradient clip norm必須>=0")
    if int(args.inner_validation_months) < 1 or int(args.early_stopping_patience) < 0:
        raise ValueError("inner validation months必須>=1，patience必須>=0")
    if float(args.early_stopping_min_delta) < 0.0:
        raise ValueError("early stopping min delta必須>=0")


def _group_table(events: pd.DataFrame, event_group_index: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    frame = events[["ticker", "date", "group_index"]].copy()
    frame["event_row"] = np.arange(len(frame), dtype=np.int64)
    frame["label"] = np.asarray(labels, dtype=np.int64)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    group = frame.drop_duplicates("group_index", keep="first").sort_values("group_index", kind="mergesort")
    expected = np.arange(len(group), dtype=np.int64)
    observed = pd.to_numeric(group["group_index"], errors="raise").to_numpy(dtype=np.int64)
    if not np.array_equal(observed, expected):
        raise ValueError("continuous ranker要求group_index連續完整")
    if not np.array_equal(
        np.asarray(event_group_index[group["event_row"].to_numpy(dtype=np.int64)], dtype=np.int64),
        expected,
    ):
        raise ValueError("continuous ranker group representative與event_group_index不一致")
    mixed = frame.groupby("group_index", sort=False)["label"].nunique()
    if bool((mixed != 1).any()):
        raise ValueError("continuous ranker發現同group混合binary label")
    return group.reset_index(drop=True)


def _profile_contract(profile) -> dict[str, str]:
    research_spec = get_continuous_ranker_research_spec(profile.name)
    execution_recipe = get_continuous_ranker_execution_recipe(profile.name)
    return {
        "experiment": research_spec.experiment_name,
        "phase": research_spec.phase,
        "model_research_id": research_spec.model_research_id,
        "target_description": research_spec.target_description,
        "objective_description": research_spec.objective_description,
        "metric_scope": research_spec.metric_scope,
        "score_semantic_id": execution_recipe.score_semantic_id,
    }


def _scope_group_ids(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    *,
    label_scope: str,
) -> np.ndarray:
    ids = np.asarray(group_ids, dtype=np.int64)
    if label_scope == TRAINING_LABEL_SCOPE_ALL:
        return ids
    if label_scope == TRAINING_LABEL_SCOPE_PASS_ONLY:
        labels = group_table.iloc[ids]["label"].to_numpy(dtype=np.int64)
        return ids[labels == LABEL_PASS]
    raise ValueError(f"不支援的training label scope: {label_scope}")


def build_daily_percentile_targets(
    raw_target: np.ndarray,
    valid_mask: np.ndarray,
    group_dates: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compatibility façade for the canonical same-date percentile target helper."""

    return build_same_date_percentile_targets(raw_target, valid_mask, group_dates)


def _group_ids_from_event_rows(event_group_index: np.ndarray, rows: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    group_ids = np.unique(np.asarray(event_group_index[np.asarray(rows, dtype=np.int64)], dtype=np.int64))
    group_ids = group_ids[np.asarray(valid_mask[group_ids], dtype=bool)]
    return np.asarray(group_ids, dtype=np.int64)


def calculate_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    if int(valid.sum()) < 2:
        return None
    x_rank = pd.Series(x_values[valid]).rank(method="average").to_numpy(dtype=np.float64)
    y_rank = pd.Series(y_values[valid]).rank(method="average").to_numpy(dtype=np.float64)
    if float(np.std(x_rank)) == 0.0 or float(np.std(y_rank)) == 0.0:
        return None
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def daily_rank_metrics(dates: np.ndarray, scores: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    frame = pd.DataFrame({"date": pd.to_datetime(dates), "score": scores, "target": targets})
    daily_spearman: list[float] = []
    concordant = 0.0
    pair_count = 0
    for _date, day in frame.groupby("date", sort=True):
        s = day["score"].to_numpy(dtype=np.float64)
        t = day["target"].to_numpy(dtype=np.float64)
        corr = calculate_spearman(s, t)
        if corr is not None:
            daily_spearman.append(float(corr))
        if len(day) >= 2:
            score_diff = s[:, None] - s[None, :]
            target_diff = t[:, None] - t[None, :]
            upper = np.triu(np.ones(score_diff.shape, dtype=bool), k=1)
            comparable = upper & (target_diff != 0.0)
            if bool(comparable.any()):
                signs = score_diff[comparable] * target_diff[comparable]
                concordant += float((signs > 0.0).sum()) + 0.5 * float((signs == 0.0).sum())
                pair_count += int(comparable.sum())
    return {
        "rankable_date_count": int(len(daily_spearman)),
        "mean_daily_spearman": float(np.mean(daily_spearman)) if daily_spearman else None,
        "median_daily_spearman": float(np.median(daily_spearman)) if daily_spearman else None,
        "pairwise_concordance": float(concordant / pair_count) if pair_count else None,
        "comparable_pair_count": int(pair_count),
    }


def daily_top_k_metrics(
    dates: np.ndarray,
    scores: np.ndarray,
    raw_targets: np.ndarray,
    percentile_targets: np.ndarray,
    *,
    top_k: int,
    boundary_width: int,
) -> dict[str, Any]:
    """Return the shared canonical same-day Top-K quality metric."""

    return shared_daily_top_k_metrics(
        dates,
        scores,
        raw_targets,
        percentile_targets,
        top_k=top_k,
        boundary_width=boundary_width,
    )

def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s) & np.isin(y, [0, 1])
    y = y[valid]
    s = s[valid]
    positive_count = int((y == LABEL_PASS).sum())
    if positive_count == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    ranked = (y[order] == LABEL_PASS).astype(np.float64)
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1, dtype=np.float64)
    return float((precision * ranked).sum() / positive_count)


def _coverage_precision(labels: np.ndarray, scores: np.ndarray, coverage: float) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s) & np.isin(y, [0, 1])
    y = y[valid]
    s = s[valid]
    if len(y) == 0:
        return None
    count = max(1, int(math.ceil(len(y) * float(coverage))))
    order = np.argsort(-s, kind="mergesort")[:count]
    return float((y[order] == LABEL_PASS).mean())


def raw_r_regression_metrics(
    scores: np.ndarray,
    raw_target: np.ndarray,
    *,
    huber_delta_r: float | None = None,
) -> dict[str, Any]:
    predicted = np.asarray(scores, dtype=np.float64)
    actual = np.asarray(raw_target, dtype=np.float64)
    finite = np.isfinite(predicted) & np.isfinite(actual)
    predicted = predicted[finite]
    actual = actual[finite]
    if len(actual) == 0:
        return {
            "count": 0,
            "mse_raw_r": None,
            "huber_loss_raw_r": None,
            "mae_raw_r": None,
            "rmse_raw_r": None,
            "bias_raw_r": None,
            "predicted_r_mean": None,
            "target_r_mean": None,
        }
    error = predicted - actual
    squared_error = error * error
    abs_error = np.abs(error)
    huber_loss = None
    if huber_delta_r is not None:
        delta = float(huber_delta_r)
        if not math.isfinite(delta) or delta <= 0.0:
            raise ValueError("raw R regression Huber delta必須為正有限值")
        quadratic = np.minimum(abs_error, delta)
        linear = abs_error - quadratic
        huber = 0.5 * quadratic * quadratic + delta * linear
        huber_loss = float(np.mean(huber))
    return {
        "count": int(len(actual)),
        "mse_raw_r": float(np.mean(squared_error)),
        "huber_loss_raw_r": huber_loss,
        "mae_raw_r": float(np.mean(abs_error)),
        "rmse_raw_r": float(np.sqrt(np.mean(squared_error))),
        "bias_raw_r": float(np.mean(error)),
        "predicted_r_mean": float(np.mean(predicted)),
        "target_r_mean": float(np.mean(actual)),
    }


def split_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    percentile_target: np.ndarray,
    scores: np.ndarray,
    *,
    include_top_k_quality: bool = False,
    raw_r_regression_loss_name: str | None = None,
    raw_r_huber_delta_r: float | None = None,
    ranking_dates: np.ndarray | None = None,
) -> dict[str, Any]:
    ids = np.asarray(group_ids, dtype=np.int64)
    score_values = np.asarray(scores, dtype=np.float64)
    raw_values = np.asarray(raw_target[ids], dtype=np.float64)
    pct_values = np.asarray(percentile_target[ids], dtype=np.float64)
    labels = group_table.iloc[ids]["label"].to_numpy(dtype=np.int64)
    dates = (
        group_table.iloc[ids]["date"].to_numpy()
        if ranking_dates is None
        else np.asarray(ranking_dates)
    )
    if len(dates) != len(ids):
        raise ValueError("split_metrics ranking_dates/group長度不一致")
    if len(score_values) != len(ids):
        raise ValueError("11B score/group長度不一致")
    order = np.argsort(score_values, kind="mergesort")
    decile_count = max(1, int(math.ceil(len(ids) * 0.10)))
    bottom = order[:decile_count]
    top = order[-decile_count:]
    daily = daily_rank_metrics(dates, score_values, raw_values)
    top_k_quality = (
        daily_top_k_metrics(
            dates,
            score_values,
            raw_values,
            pct_values,
            top_k=BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_TOP_K,
            boundary_width=BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_BOUNDARY_WIDTH,
        )
        if include_top_k_quality
        else None
    )
    finite_percentile = np.isfinite(pct_values) & np.isfinite(score_values)
    return {
        "group_count": int(len(ids)),
        "percentile_target_count": int(finite_percentile.sum()),
        "mse_vs_daily_percentile": (
            float(np.mean((score_values[finite_percentile] - pct_values[finite_percentile]) ** 2))
            if bool(finite_percentile.any())
            else None
        ),
        "global_spearman_vs_raw_target": calculate_spearman(score_values, raw_values),
        "global_spearman_vs_daily_percentile": calculate_spearman(
            score_values[finite_percentile],
            pct_values[finite_percentile],
        ),
        **daily,
        "top_k_quality": top_k_quality,
        "score_mean": float(score_values.mean()),
        "score_std": float(score_values.std(ddof=1)) if len(score_values) > 1 else 0.0,
        "top_score_decile_raw_target_mean": float(raw_values[top].mean()),
        "bottom_score_decile_raw_target_mean": float(raw_values[bottom].mean()),
        "binary_pr_auc": _average_precision(labels, score_values),
        "p_at_50pct": _coverage_precision(labels, score_values, 0.50),
        "p_at_60pct": _coverage_precision(labels, score_values, 0.60),
        "p_at_70pct": _coverage_precision(labels, score_values, 0.70),
        "raw_r_regression": (
            raw_r_regression_metrics(
                score_values, raw_values, huber_delta_r=raw_r_huber_delta_r
            )
            if raw_r_regression_loss_name is not None or raw_r_huber_delta_r is not None
            else None
        ),
    }


def epoch_selection_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    percentile_target: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Return only the metrics that can affect ordinary Spearman epoch selection.

    PIT folds do not need pair concordance, Top-K, PR-AUC, 5x5 geometry, or other
    descriptive diagnostics after every epoch.  Those metrics are still computed
    from the final frozen fold score artifact.  This helper deliberately preserves
    the exact canonical mean-daily-Spearman and percentile-MSE definitions used by
    :func:`split_metrics` while avoiding its O(N^2) pair diagnostics.
    """

    ids = np.asarray(group_ids, dtype=np.int64)
    score_values = np.asarray(scores, dtype=np.float64)
    raw_values = np.asarray(raw_target[ids], dtype=np.float64)
    pct_values = np.asarray(percentile_target[ids], dtype=np.float64)
    if len(score_values) != len(ids):
        raise ValueError("epoch-selection score/group長度不一致")
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise")
    frame = pd.DataFrame(
        {
            "date": dates.to_numpy(),
            "score": score_values,
            "target": raw_values,
        }
    )
    daily_spearman: list[float] = []
    for _date, day in frame.groupby("date", sort=True):
        corr = calculate_spearman(
            day["score"].to_numpy(dtype=np.float64),
            day["target"].to_numpy(dtype=np.float64),
        )
        if corr is not None:
            daily_spearman.append(float(corr))
    finite_percentile = np.isfinite(pct_values) & np.isfinite(score_values)
    return {
        "group_count": int(len(ids)),
        "percentile_target_count": int(finite_percentile.sum()),
        "mse_vs_daily_percentile": (
            float(
                np.mean(
                    (score_values[finite_percentile] - pct_values[finite_percentile])
                    ** 2
                )
            )
            if bool(finite_percentile.any())
            else None
        ),
        "rankable_date_count": int(len(daily_spearman)),
        "mean_daily_spearman": (
            float(np.mean(daily_spearman)) if daily_spearman else None
        ),
        "median_daily_spearman": (
            float(np.median(daily_spearman)) if daily_spearman else None
        ),
        "metric_detail": "epoch_selection_only_no_pair_or_geometry",
    }


def _epoch_metric_improved(
    *,
    primary: float,
    best_primary: float,
    secondary: float,
    best_secondary: float,
    min_delta: float,
    primary_direction: str,
    secondary_direction: str,
) -> bool:
    """Canonical directional improvement and exact historical tie-break.

    All four selection families use the same strict min-delta / 1e-12 tie
    semantics. This helper only compares already computed canonical metrics.
    """
    if primary_direction == "max":
        improved = primary > best_primary + min_delta
    elif primary_direction == "min":
        improved = primary < best_primary - min_delta
    else:
        raise ValueError(f"不支援的epoch primary direction: {primary_direction!r}")
    if improved:
        return True
    if secondary_direction == "max":
        tie_improved = secondary > best_secondary
    elif secondary_direction == "min":
        tie_improved = secondary < best_secondary
    else:
        raise ValueError(f"不支援的epoch secondary direction: {secondary_direction!r}")
    return bool(
        math.isclose(primary, best_primary, rel_tol=0.0, abs_tol=1e-12)
        and tie_improved
    )


def _new_model_and_optimizer(
    torch,
    *,
    feature_count: int,
    context_count: int,
    args,
    plan,
):
    seed_torch(torch, seed=int(args.seed), plan=plan)
    model = build_model(
        feature_count=feature_count,
        context_count=context_count,
        architecture=str(args.model_architecture),
    ).to(plan.device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    return model, optimizer






def _initialize_ranker_fitting_stage(
    torch,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    fit_ids: np.ndarray,
    group_table: pd.DataFrame,
    *,
    profile,
    args,
    plan,
    stage: str,
):
    """Initialize the current model fitting stage and preserve its return schema."""
    model, optimizer = _new_model_and_optimizer(
        torch,
        feature_count=int(feature_bank.shape[2]),
        context_count=int(group_context.shape[1]),
        args=args,
        plan=plan,
    )
    grad_scaler = build_grad_scaler(torch, plan)
    return model, optimizer, grad_scaler, None


def _train_ranker_fitting_epoch(
    torch,
    model,
    optimizer,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    training_target: np.ndarray,
    group_dates,
    *,
    profile,
    execution_recipe,
    args,
    plan,
    grad_scaler,
    epoch: int,
    raw_r_loss_name,
    raw_r_delta,
    adaptive_horizon_target_provider,
) -> float:
    """Single profile/recipe-to-epoch mapping for inner selection and final refit.

    The resolved runtime recipe remains the scientific contract owner. This
    adapter only forwards execution settings; it never derives an objective,
    changes samples, or recomputes a fitting/artifact identity.
    """
    task_state = getattr(model, "_alternating_task_state", None)
    if execution_recipe.joint_training is not None and task_state is None:
        raise ValueError("joint fitting stage was not prepared")
    if task_state is not None:
        task_state.begin_epoch(epoch)
    result = _train_epoch(
        torch,
        model,
        optimizer,
        feature_bank,
        group_context,
        group_ids,
        training_target,
        group_dates,
        training_objective=profile.training_objective,
        batch_size=int(args.batch_size),
        seed=int(args.seed) + epoch,
        gradient_clip_norm=float(args.gradient_clip_norm),
        plan=plan,
        grad_scaler=grad_scaler,
        prefetch_batches=int(args.train_prefetch_batches),
        prefetch_workers=int(getattr(args, "train_prefetch_workers", BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS)),
        pairwise_reduction=(
            execution_recipe.pairwise_reduction
            or CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR
        ),
        pair_weight_policy=execution_recipe.objective_policy.pair_weight_policy,
        pair_partition_membership=build_pair_membership(
            execution_recipe.objective_policy.pair_membership, feature_bank
        ),
        pair_partition_relation=(
            execution_recipe.objective_policy.pair_membership.relation
            if execution_recipe.objective_policy.pair_membership is not None
            else CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL
        ),
        secondary_pair_scope=execution_recipe.objective_policy.secondary_pair_scope,
        secondary_pair_scope_threshold=execution_recipe.objective_policy.secondary_pair_scope_threshold,
        raw_r_loss_name=raw_r_loss_name,
        raw_r_huber_delta_r=raw_r_delta,
        numerical_execution_policy=profile.numerical_execution_policy,
        bf16_backward_retry_scales=profile.bf16_backward_retry_scales,
        adaptive_horizon_target_provider=adaptive_horizon_target_provider,
        **({"alternating_task_state": task_state} if task_state is not None else {}),
    )
    if task_state is not None:
        model._joint_last_epoch = task_state.finish_epoch()
    return result


def _date_coherent_batches(
    group_ids: np.ndarray,
    group_dates: pd.Series | np.ndarray,
    *,
    batch_size: int,
    seed: int,
    single_date_per_batch: bool = False,
) -> list[np.ndarray]:
    """Pack whole trading dates into deterministic mini-batches for cross-sectional ranking."""

    ids = np.asarray(group_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("date-coherent ranker group_ids必須是一維")
    dates = pd.to_datetime(pd.Series(group_dates), errors="raise").dt.normalize()
    if len(dates) <= int(ids.max(initial=-1)):
        raise ValueError("date-coherent ranker group_dates長度不足")
    by_date: dict[pd.Timestamp, list[int]] = {}
    selected_dates = dates.iloc[ids].to_numpy()
    if bool(pd.isna(selected_dates).any()):
        # Preserve the historical ordering of NaT dictionary keys as well as its
        # ordinary date keys. Normal research dates take the grouped fast path.
        for group_id, date in zip(ids, selected_dates):
            by_date.setdefault(pd.Timestamp(date), []).append(int(group_id))
    else:
        # Group in native pandas code instead of performing one pandas scalar
        # lookup per stock/day on every epoch. Grouping preserves input order
        # within each date (including repeated/negative IDs). Keep the original
        # date sort, RNG shuffle and whole-date packing below unchanged.
        by_date = {
            pd.Timestamp(date): day_ids.tolist()
            for date, day_ids in pd.Series(ids, index=selected_dates).groupby(
                level=0, sort=False
            )
        }
    date_keys = np.asarray(sorted(by_date), dtype=object)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(date_keys)
    batches: list[np.ndarray] = []
    if bool(single_date_per_batch):
        return [
            np.asarray(by_date[pd.Timestamp(date_key)], dtype=np.int64)
            for date_key in date_keys
        ]
    current: list[int] = []
    for date_key in date_keys:
        day_ids = by_date[pd.Timestamp(date_key)]
        if current and len(current) + len(day_ids) > int(batch_size):
            batches.append(np.asarray(current, dtype=np.int64))
            current = []
        # Never split a date: cross-sectional ranking loss must see the full same-date set.
        if len(day_ids) > int(batch_size):
            if current:
                batches.append(np.asarray(current, dtype=np.int64))
                current = []
            batches.append(np.asarray(day_ids, dtype=np.int64))
        else:
            current.extend(day_ids)
    if current:
        batches.append(np.asarray(current, dtype=np.int64))
    return batches


def _same_date_average_rank_percentile(torch, values, dates):
    """Return detached [0,1] average-rank percentiles within each trading date.

    This preserves the canonical AH predicted-Safety context scale while allowing A1
    to source Safety from the shared head. Dates are never split by the training
    batcher, but a batch may contain multiple complete dates. Ties use the same
    zero-based average-rank/(N-1) contract as the persistent predicted context.
    """

    detached = values.detach().float()
    if detached.ndim != 1:
        raise ValueError("same-date Safety percentile input必須是一維")
    date_values = pd.to_datetime(pd.Series(dates), errors="raise").dt.normalize().to_numpy()
    if len(date_values) != int(detached.shape[0]):
        raise ValueError("same-date Safety percentile日期長度不一致")
    result = torch.empty_like(detached)
    for date_value in pd.unique(date_values):
        positions = np.flatnonzero(date_values == date_value)
        pos = torch.as_tensor(positions, dtype=torch.long, device=detached.device)
        day_values = detached.index_select(0, pos)
        count = int(day_values.numel())
        if count == 1:
            day_percentile = torch.full_like(day_values, 0.5)
        else:
            sorted_values, sorted_to_original = torch.sort(day_values)
            starts_new_group = torch.ones(count, dtype=torch.bool, device=detached.device)
            starts_new_group[1:] = sorted_values[1:] != sorted_values[:-1]
            group_ids = torch.cumsum(starts_new_group.to(torch.int64), dim=0) - 1
            group_counts = torch.bincount(group_ids)
            group_starts = torch.cumsum(group_counts, dim=0) - group_counts
            group_average_zero_based_rank = (
                group_starts.to(detached.dtype)
                + 0.5 * (group_counts.to(detached.dtype) - 1.0)
            )
            sorted_percentile = group_average_zero_based_rank.index_select(0, group_ids) / float(count - 1)
            day_percentile = torch.empty_like(sorted_percentile)
            day_percentile.scatter_(0, sorted_to_original, sorted_percentile)
        result.index_copy_(0, pos, day_percentile)
    return result.detach()


def _binary_threshold_pair_target(torch, targets, threshold: float):
    """Map a continuous cohort score to a binary pairwise truth without identity branches."""

    values = targets.float()
    if values.ndim != 1:
        raise ValueError("binary threshold pair target必須是一維")
    cutoff = float(threshold)
    if not math.isfinite(cutoff) or not 0.0 < cutoff < 1.0:
        raise ValueError("binary threshold pair target cutoff必須位於(0,1)")
    return (values >= cutoff).to(dtype=values.dtype)


def _top_hs_safety_relevance(torch, targets, threshold: float):
    """Keep ordered Safety relevance only inside the true-HS top-half cohort.

    LS rows are tied at zero. HS rows keep their canonical same-date Safety percentile,
    so every HS strictly outranks every LS while safer HS rows retain higher relevance.
    """

    values = targets.float()
    if values.ndim != 1:
        raise ValueError("Top-HS Safety relevance target必須是一維")
    cutoff = float(threshold)
    if not math.isfinite(cutoff) or not 0.0 < cutoff < 1.0:
        raise ValueError("Top-HS Safety cutoff必須位於(0,1)")
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError("Top-HS Safety target必須為有限值")
    if bool((values < 0.0).any().item()) or bool((values > 1.0).any().item()):
        raise ValueError("Top-HS Safety target只接受0～1 percentile")
    return torch.where(values >= cutoff, values, torch.zeros_like(values))


def _pairwise_logistic_loss(
    torch,
    margins,
    targets,
    dates,
    *,
    reduction: str = CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
    pair_weight_policy: str = CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
    item_eligibility=None,
    pair_partition_membership=None,
    pair_partition_relation: str = CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL,
    pair_truth_weight_values=None,
    pair_truth_weight_policy: str = CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE,
    ndcg_top_k_threshold: float | None = None,
) -> tuple[Any | None, int]:
    """Return the configured RankNet loss over comparable within-day pairs.

    Existing equal-pair profiles preserve the original concatenated-pair mean exactly.
    MR-13B uses the absolute same-date percentile-target gap as pair weight, normalizes
    within each date, then gives each rankable date equal loss weight.
    MR-13D keeps the original pair aggregation but weights every comparable pair by the
    arithmetic mean of its two daily target percentiles, emphasizing upper-tail local
    ordering without any K, boundary, threshold, exponent, or mixing coefficient.
    MR-13E also keeps the original pair aggregation, but weights each pair by the absolute
    full-list NDCG change caused by swapping the pair at the current predicted positions.
    Raw 0～1 daily percentiles are the DCG gains and every rank position participates;
    there is no @K cutoff, gain exponent, boundary, threshold, or mixing coefficient.
    MR-13O receives a two-column target ``[MFE percentile, low-adverse percentile]``
    and keeps only strict Pareto-dominance pairs: both component differences must have
    the same non-zero sign. Trade-off or tied pairs receive no supervision and every
    comparable pair has equal weight.
    Context-weighted pair policies receive ``[ranking percentile, context percentile]``.
    Pair direction and Delta-NDCG relevance remain target-driven; the policy registry
    supplies only the supervision multiplier. The final loss remains a normalized weighted
    mean and context is supervision-only. ``pair_truth_weight_values`` is a separate reusable
    truth-side supervision channel: it never changes pair direction or list relevance and may
    only multiply the already-defined pair weight. ``pair_partition_membership`` optionally filters
    comparable pairs by a binary cohort relation *after* the full item list has established
    predicted rank positions and IDCG; unlike ``item_eligibility``, it never changes list
    membership or Delta-NDCG geometry.
    """

    import torch.nn.functional as F

    base_reduction, pair_weight_spec = normalize_continuous_ranker_pair_weight_configuration(
        str(reduction), pair_weight_policy
    )
    weighted_pairwise = bool(pair_weight_spec.weighted)
    truth_weight_policy = str(pair_truth_weight_policy)
    if truth_weight_policy not in {
        CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE,
        CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY,
    }:
        raise ValueError(f"不支援的pair truth weight policy: {pair_truth_weight_policy!r}")
    if (truth_weight_policy == CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE) != (pair_truth_weight_values is None):
        raise ValueError("pair truth weight policy/value必須同時設定或同時省略")
    if (
        truth_weight_policy != CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE
        and base_reduction != CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG
    ):
        raise ValueError("truth-side pair weighting目前只支援full-list Delta-NDCG")
    if ndcg_top_k_threshold is not None:
        cutoff = float(ndcg_top_k_threshold)
        if base_reduction != CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG:
            raise ValueError("NDCG@K supervision目前只支援full-list Delta-NDCG primitive")
        if not math.isfinite(cutoff) or not 0.0 < cutoff < 1.0:
            raise ValueError("NDCG@K target cutoff必須位於(0,1)")

    if base_reduction not in {
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE,
    }:
        raise ValueError(f"不支援的pairwise reduction: {reduction!r}")

    date_values = pd.to_datetime(pd.Series(dates), errors="raise").dt.normalize().to_numpy()
    eligibility_values = None
    if item_eligibility is not None:
        eligibility_tensor = item_eligibility.detach() if hasattr(item_eligibility, "detach") else item_eligibility
        eligibility_values = np.asarray(
            eligibility_tensor.cpu().numpy() if hasattr(eligibility_tensor, "cpu") else eligibility_tensor,
            dtype=bool,
        )
        if eligibility_values.ndim != 1 or len(eligibility_values) != int(margins.shape[0]):
            raise ValueError("pairwise item eligibility必須是一維且與margin長度一致")
    truth_weight_values = None
    if pair_truth_weight_values is not None:
        truth_weight_tensor = (
            pair_truth_weight_values.detach()
            if hasattr(pair_truth_weight_values, "detach")
            else pair_truth_weight_values
        )
        truth_weight_values = np.asarray(
            truth_weight_tensor.cpu().numpy()
            if hasattr(truth_weight_tensor, "cpu")
            else truth_weight_tensor,
            dtype=np.float64,
        )
        if truth_weight_values.ndim != 1 or len(truth_weight_values) != int(margins.shape[0]):
            raise ValueError("pair truth weight values必須是一維且與margin長度一致")
        if not np.isfinite(truth_weight_values).all():
            raise FloatingPointError("pair truth weight values必須為有限值")
        if ((truth_weight_values < 0.0) | (truth_weight_values > 1.0)).any():
            raise ValueError("pair truth weight values只接受0～1 percentile")
    partition_values = None
    relation = str(pair_partition_relation)
    if relation not in {
        CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL,
        CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS,
        CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE,
    }:
        raise ValueError(f"不支援的pair partition relation: {pair_partition_relation!r}")
    if (
        relation != CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL
        and base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE
    ):
        raise ValueError("pair partition relation目前只支援scalar pairwise target，不支援Pareto target")
    if pair_partition_membership is not None:
        partition_tensor = (
            pair_partition_membership.detach()
            if hasattr(pair_partition_membership, "detach")
            else pair_partition_membership
        )
        partition_values = np.asarray(
            partition_tensor.cpu().numpy()
            if hasattr(partition_tensor, "cpu")
            else partition_tensor,
            dtype=bool,
        )
        if partition_values.ndim != 1 or len(partition_values) != int(margins.shape[0]):
            raise ValueError("pair partition membership必須是一維且與margin長度一致")
    elif relation != CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL:
        raise ValueError("非all pair partition relation必須提供membership")
    pair_losses = []
    day_losses = []
    pair_count = 0
    ranked_date_count = 0
    for date_value in pd.unique(date_values):
        positions = np.flatnonzero(date_values == date_value)
        if eligibility_values is not None:
            positions = positions[eligibility_values[positions]]
        day_truth_weight = None
        day_partition = None
        if partition_values is not None:
            day_partition = torch.as_tensor(
                partition_values[positions], dtype=torch.bool, device=margins.device
            )
        if len(positions) < 2:
            continue
        pos = torch.as_tensor(positions, dtype=torch.long, device=margins.device)
        day_margin = margins.index_select(0, pos)
        day_target = targets.index_select(0, pos)
        if truth_weight_values is not None:
            day_truth_weight = torch.as_tensor(
                truth_weight_values[positions], dtype=day_margin.dtype, device=day_margin.device
            )
        margin_diff = day_margin[:, None] - day_margin[None, :]
        if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE:
            if day_target.ndim != 2 or int(day_target.shape[1]) != 2:
                raise ValueError("Pareto pairwise target必須為[N,2] component percentiles")
            component_diff = day_target[:, None, :] - day_target[None, :, :]
            item_count = int(day_target.shape[0])
            upper = torch.triu(
                torch.ones((item_count, item_count), dtype=torch.bool, device=day_target.device),
                diagonal=1,
            )
            positive = (component_diff[:, :, 0] > 0) & (component_diff[:, :, 1] > 0)
            negative = (component_diff[:, :, 0] < 0) & (component_diff[:, :, 1] < 0)
            comparable = upper & (positive | negative)
            count = int(comparable.sum().item())
            if count == 0:
                continue
            signs = torch.where(
                positive[comparable],
                torch.ones(count, dtype=day_margin.dtype, device=day_margin.device),
                -torch.ones(count, dtype=day_margin.dtype, device=day_margin.device),
            )
            losses = F.softplus(-signs * margin_diff[comparable])
            pair_losses.append(losses)
            pair_count += count
            ranked_date_count += 1
            continue

        day_context = None
        if weighted_pairwise:
            if day_target.ndim != 2 or int(day_target.shape[1]) != 2:
                raise ValueError("context-weighted pairwise target必須為[N,2]=[rank_target,context]")
            day_context = day_target[:, 1].detach().float()
            if not bool(torch.isfinite(day_context).all().item()):
                raise FloatingPointError("pair-weight context必須為有限值")
            if bool((day_context < 0.0).any().item()) or bool((day_context > 1.0).any().item()):
                raise ValueError("pair-weight context只接受0～1 same-date percentile")
            day_target = day_target[:, 0]
        if day_target.ndim != 1:
            raise ValueError("scalar pairwise target必須為一維")
        target_diff = day_target[:, None] - day_target[None, :]
        upper = torch.triu(
            torch.ones_like(target_diff, dtype=torch.bool), diagonal=1
        )
        comparable = upper & (target_diff != 0)
        if relation != CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL:
            if day_partition is None:
                raise RuntimeError("pair partition relation缺少day membership")
            left_partition = day_partition[:, None].expand_as(comparable)
            right_partition = day_partition[None, :].expand_as(comparable)
            if relation == CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS:
                comparable = comparable & (left_partition != right_partition)
            elif relation == CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE:
                comparable = comparable & left_partition & right_partition
        count = int(comparable.sum().item())
        if count == 0:
            continue
        selected_target_diff = target_diff[comparable]
        signs = torch.sign(selected_target_diff)
        losses = F.softplus(-signs * margin_diff[comparable])
        pair_count += count
        ranked_date_count += 1
        if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR:
            pair_losses.append(losses)
            continue

        if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED:
            weights = torch.abs(selected_target_diff.detach())
            weight_sum = weights.sum()
            if not bool(torch.isfinite(weight_sum).item()) or float(weight_sum.detach().cpu().item()) <= 0.0:
                raise FloatingPointError("target-gap pairwise weight sum必須為正有限值")
            day_losses.append((losses * weights).sum() / weight_sum)
            continue

        if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE:
            selected_left_target = day_target[:, None].expand_as(target_diff)[comparable].detach()
            selected_right_target = day_target[None, :].expand_as(target_diff)[comparable].detach()
            weights = (selected_left_target + selected_right_target) / 2.0
            if not bool(torch.isfinite(weights).all().item()):
                raise FloatingPointError("upper-tail relevance pairwise weights必須為有限值")
            if bool((weights < 0.0).any().item()) or bool((weights > 1.0).any().item()):
                raise ValueError("upper-tail relevance只接受0～1 daily percentile target")
            pair_losses.append(losses * weights)
            day_losses.append(weights)
            continue

        detached_target = day_target.detach().float()
        detached_margin = day_margin.detach().float()
        # Full-list Delta-NDCG is the only path below. Collapse success-path
        # validation to one host synchronization; on failure, rerun the canonical
        # checks so exception type/message remain unchanged.
        valid_inputs = (
            torch.isfinite(detached_target).all()
            & (detached_target >= 0.0).all()
            & (detached_target <= 1.0).all()
            & torch.isfinite(detached_margin).all()
        )
        if not bool(valid_inputs.item()):
            if not bool(torch.isfinite(detached_target).all().item()):
                raise FloatingPointError("full-list Delta-NDCG target必須為有限值")
            if bool((detached_target < 0.0).any().item()) or bool((detached_target > 1.0).any().item()):
                raise ValueError("full-list Delta-NDCG只接受0～1 daily percentile target")
            if not bool(torch.isfinite(detached_margin).all().item()):
                raise FloatingPointError("full-list Delta-NDCG predicted margins必須為有限值")

        item_count = int(detached_target.numel())
        rank_positions = torch.arange(
            1, item_count + 1, dtype=detached_margin.dtype, device=detached_margin.device
        )
        rank_discounts = 1.0 / torch.log2(rank_positions + 1.0)
        if ndcg_top_k_threshold is not None:
            top_k_count = int((detached_target >= float(ndcg_top_k_threshold)).sum().item())
            if top_k_count < 1:
                raise FloatingPointError("NDCG@K supervision每個rankable date至少需要一個top-K item")
            if top_k_count < item_count:
                rank_discounts = rank_discounts.clone()
                rank_discounts[top_k_count:] = 0.0
        predicted_order = torch.argsort(detached_margin, descending=True, stable=True)
        discount_by_item = torch.empty_like(rank_discounts)
        discount_by_item[predicted_order] = rank_discounts
        ideal_order = torch.argsort(detached_target, descending=True, stable=True)
        ideal_dcg = (detached_target.index_select(0, ideal_order) * rank_discounts).sum()
        ideal_dcg_value = float(ideal_dcg.detach().cpu().item())
        if not math.isfinite(ideal_dcg_value) or ideal_dcg_value <= 0.0:
            raise FloatingPointError("full-list Delta-NDCG ideal DCG必須為正有限值")

        discount_delta = torch.abs(
            discount_by_item[:, None] - discount_by_item[None, :]
        )
        # Keep the canonical comparable mask, pair order, margin-difference
        # autograd path and final reductions unchanged. The target/relevance side
        # is detached, so selecting the same comparable entries before the
        # elementwise multiply/divide avoids two unnecessary full N×N float
        # materializations without changing any model result.
        selected_relevance_delta = torch.abs(selected_target_diff.detach())
        selected_discount_delta = discount_delta[comparable]
        weights = selected_relevance_delta * selected_discount_delta / ideal_dcg
        if weighted_pairwise:
            if day_context is None:
                raise RuntimeError("context-weighted pairwise objective缺少context target")
            selected_left_context = day_context[:, None].expand_as(target_diff)[comparable]
            selected_right_context = day_context[None, :].expand_as(target_diff)[comparable]
            context_pair_weight = pair_weight_spec.apply(
                torch,
                selected_target_diff,
                selected_left_context,
                selected_right_context,
            )
            weights = weights * context_pair_weight
        if truth_weight_policy == CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY:
            if day_truth_weight is None:
                raise RuntimeError("binary-boundary proximity weighting缺少continuous truth percentile")
            left_truth = day_truth_weight[:, None].expand_as(target_diff)[comparable]
            right_truth = day_truth_weight[None, :].expand_as(target_diff)[comparable]
            boundary_proximity = 1.0 - torch.abs(left_truth - right_truth)
            if not bool(torch.isfinite(boundary_proximity).all().item()):
                raise FloatingPointError("binary-boundary proximity pair weight必須為有限值")
            weights = weights * boundary_proximity
        if not bool(torch.isfinite(weights).all().item()):
            raise FloatingPointError("full-list Delta-NDCG pairwise weights必須為有限值")
        pair_losses.append(losses * weights)
        day_losses.append(weights)

    if base_reduction in {
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE,
    }:
        if not pair_losses:
            return None, 0
        return torch.cat(pair_losses).mean(), int(pair_count)
    if base_reduction in {
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE,
        CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,
    }:
        if not pair_losses or not day_losses:
            return None, 0
        all_losses = torch.cat(pair_losses)
        all_weights = torch.cat(day_losses)
        weight_sum = all_weights.sum()
        if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG:
            weight_sum_value = float(weight_sum.detach().cpu().item())
            valid_weight_sum = math.isfinite(weight_sum_value) and weight_sum_value > 0.0
        else:
            valid_weight_sum = (
                bool(torch.isfinite(weight_sum).item())
                and float(weight_sum.detach().cpu().item()) > 0.0
            )
        if not valid_weight_sum:
            label = (
                "upper-tail relevance"
                if base_reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE
                else "context-weighted full-list Delta-NDCG"
                if weighted_pairwise
                else "full-list Delta-NDCG"
            )
            if truth_weight_policy != CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE:
                return None, 0
            raise FloatingPointError(f"{label} pairwise weight sum必須為正有限值")
        return all_losses.sum() / weight_sum, int(pair_count)
    if not day_losses:
        return None, 0
    return torch.stack(day_losses).mean(), int(ranked_date_count)


def _dual_supervised_safety_pairwise_loss(
    torch,
    margins,
    continuous_safety_targets,
    binary_hs_targets,
    dates,
    *,
    reduction: str,
) -> tuple[Any | None, int, int, int]:
    """Combine continuous Safety and binary-HS supervision on the same logits.

    The two supervision sources are normalized independently by the canonical
    pairwise reduction, then averaged with fixed equal weight.  This is a
    reusable supervision primitive: no model/profile identity participates.
    """

    continuous_loss, continuous_pairs = _pairwise_logistic_loss(
        torch,
        margins,
        continuous_safety_targets,
        dates,
        reduction=str(reduction),
        pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
    )
    binary_loss, binary_pairs = _pairwise_logistic_loss(
        torch,
        margins,
        binary_hs_targets,
        dates,
        reduction=str(reduction),
        pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
    )
    available = [loss for loss in (continuous_loss, binary_loss) if loss is not None]
    combined = None if not available else sum(available) / float(len(available))
    return combined, int(continuous_pairs + binary_pairs), int(continuous_pairs), int(binary_pairs)


def _binary_partition_stratified_pairwise_loss(
    torch,
    margins,
    targets,
    dates,
    membership,
    *,
    reduction: str,
) -> tuple[Any | None, int, int]:
    """Normalize cross-partition and positive-within pair strata independently.

    Both strata preserve the identical full item list for predicted rank positions,
    IDCG and Delta-NDCG.  Only the comparable-pair mask differs.  If both strata are
    rankable, their already-normalized losses receive a fixed 1:1 mean; if one stratum
    is absent in a batch, the available stratum remains supervised without inventing
    zero loss.
    """

    boundary_loss, boundary_supervision = _pairwise_logistic_loss(
        torch,
        margins,
        targets,
        dates,
        reduction=str(reduction),
        pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
        pair_partition_membership=membership,
        pair_partition_relation=CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS,
    )
    within_positive_loss, within_positive_supervision = _pairwise_logistic_loss(
        torch,
        margins,
        targets,
        dates,
        reduction=str(reduction),
        pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
        pair_partition_membership=membership,
        pair_partition_relation=CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE,
    )
    if boundary_loss is None and within_positive_loss is None:
        combined = None
    elif boundary_loss is None:
        combined = within_positive_loss
    elif within_positive_loss is None:
        combined = boundary_loss
    else:
        combined = 0.5 * (boundary_loss + within_positive_loss)
    return combined, int(boundary_supervision), int(within_positive_supervision)


def _materialize_feature_batch(
    feature_bank,
    ids: np.ndarray,
    *,
    torch=None,
    pin_memory: bool = False,
):
    features = np.asarray(feature_bank[np.asarray(ids, dtype=np.int64)], dtype=np.float32)
    if not bool(pin_memory):
        return features
    if torch is None:
        raise ValueError("pin_memory=True時必須提供torch")
    return torch.from_numpy(features).pin_memory()


def _iter_materialized_feature_batches(
    feature_bank,
    batches: list[np.ndarray],
    *,
    prefetch_batches: int,
    prefetch_workers: int = 1,
    torch=None,
    pin_memory: bool = False,
):
    """Materialize training batches concurrently while preserving exact batch order."""

    depth = int(prefetch_batches)
    worker_count = max(1, int(prefetch_workers))
    if depth <= 0 or len(batches) <= 1:
        for ids in batches:
            yield ids, _materialize_feature_batch(
                feature_bank, ids, torch=torch, pin_memory=bool(pin_memory)
            )
        return

    queue_depth = min(depth, len(batches))
    with ThreadPoolExecutor(
        max_workers=min(worker_count, queue_depth),
        thread_name_prefix="continuous-ranker-prefetch",
    ) as executor:
        pending = deque(
            (
                batches[index],
                executor.submit(
                    _materialize_feature_batch,
                    feature_bank,
                    batches[index],
                    torch=torch,
                    pin_memory=bool(pin_memory),
                ),
            )
            for index in range(queue_depth)
        )
        next_index = queue_depth
        while pending:
            ids, future = pending.popleft()
            features = future.result()
            if next_index < len(batches):
                next_ids = batches[next_index]
                pending.append(
                    (
                        next_ids,
                        executor.submit(
                            _materialize_feature_batch,
                            feature_bank,
                            next_ids,
                            torch=torch,
                            pin_memory=bool(pin_memory),
                        ),
                    )
                )
                next_index += 1
            yield ids, features


def _iter_device_training_batches(
    torch,
    feature_bank,
    group_context: np.ndarray,
    percentile_target: np.ndarray,
    batches: list[np.ndarray],
    *,
    plan,
    prefetch_batches: int,
    prefetch_workers: int,
):
    """Yield device-ready batches; CUDA overlaps pinned H2D for N+1 with compute of N.

    Batch identity and consumption order are unchanged.  Only feature materialization,
    pinned host staging, and host-to-device transfer are pipelined.
    """

    use_cuda = str(getattr(plan, "device_type", "")) == "cuda"
    cpu_iter = iter(
        _iter_materialized_feature_batches(
            feature_bank,
            batches,
            prefetch_batches=int(prefetch_batches),
            prefetch_workers=int(prefetch_workers),
            torch=torch if use_cuda else None,
            pin_memory=use_cuda,
        )
    )
    if not use_cuda:
        for ids, batch_features in cpu_iter:
            xb = torch.from_numpy(batch_features).to(plan.device)
            cb = torch.from_numpy(
                np.asarray(group_context[ids], dtype=np.float32)
            ).to(plan.device)
            target = torch.from_numpy(
                np.asarray(percentile_target[ids])
            ).to(plan.device)
            yield ids, xb, cb, target
        return

    copy_stream = torch.cuda.Stream(device=plan.device)
    compute_stream = torch.cuda.current_stream(device=plan.device)

    def stage_next():
        try:
            ids, features_cpu = next(cpu_iter)
        except StopIteration:
            return None
        if not isinstance(features_cpu, torch.Tensor):
            features_cpu = torch.from_numpy(features_cpu).pin_memory()
        context_cpu = torch.from_numpy(
            np.asarray(group_context[ids], dtype=np.float32)
        ).pin_memory()
        target_cpu = torch.from_numpy(
            np.asarray(percentile_target[ids])
        ).pin_memory()
        with torch.cuda.stream(copy_stream):
            xb = features_cpu.to(plan.device, non_blocking=True)
            cb = context_cpu.to(plan.device, non_blocking=True)
            target = target_cpu.to(plan.device, non_blocking=True)
        # Keep pinned host buffers alive until the copy stream is synchronized by the
        # consumer on the next iteration.
        return ids, xb, cb, target, (features_cpu, context_cpu, target_cpu)

    staged = stage_next()
    while staged is not None:
        compute_stream.wait_stream(copy_stream)
        ids, xb, cb, target, _host_refs = staged
        xb.record_stream(compute_stream)
        cb.record_stream(compute_stream)
        target.record_stream(compute_stream)
        # Stage N+1 before yielding N so the dedicated copy stream can overlap with
        # the forward/backward compute performed by the consumer.
        staged = stage_next()
        yield ids, xb, cb, target


def _listnet_top_one_loss(torch, margins, targets, dates) -> tuple[Any | None, int]:
    """ListNet top-one cross-entropy over complete same-date candidate lists.

    Daily percentile targets are converted into a target top-one distribution with
    softmax; model margins form the predicted distribution.  Equal targets therefore
    receive equal target mass without any arbitrary tie ordering.  Only dates with at
    least two distinct target levels contribute ranking supervision, and each rankable
    date has equal weight.
    """

    import torch.nn.functional as F

    date_values = pd.to_datetime(pd.Series(dates), errors="raise").dt.normalize().to_numpy()
    day_losses = []
    ranked_date_count = 0
    for date_value in pd.unique(date_values):
        positions = np.flatnonzero(date_values == date_value)
        if len(positions) < 2:
            continue
        pos = torch.as_tensor(positions, dtype=torch.long, device=margins.device)
        day_margin = margins.index_select(0, pos)
        day_target = targets.index_select(0, pos)
        if int(torch.unique(day_target.detach()).numel()) < 2:
            continue
        target_distribution = torch.softmax(day_target.detach(), dim=0)
        prediction_log_distribution = F.log_softmax(day_margin, dim=0)
        day_losses.append(-(target_distribution * prediction_log_distribution).sum())
        ranked_date_count += 1
    if not day_losses:
        return None, 0
    return torch.stack(day_losses).mean(), int(ranked_date_count)


def _combine_training_head_losses(
    head_losses,
    *,
    combination: str,
    component_count: int,
):
    """Combine head losses from the canonical training composition.

    This keeps equal-head weighting out of individual objective branches while preserving
    the historical numeric operations: two heads use ``0.5 * (a + b)`` and three heads
    use ``sum(...) / 3.0``. ``equal_mean_available`` renormalizes over rankable heads,
    matching the existing scoped-secondary fallback semantics.
    """

    losses = list(head_losses)
    expected_count = int(component_count)
    if len(losses) != expected_count:
        raise ValueError(
            "head loss composition component count mismatch: "
            f"expected={expected_count}, actual={len(losses)}"
        )
    available = [loss for loss in losses if loss is not None]
    if combination == CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE:
        if len(losses) != 1 or len(available) != 1:
            raise ValueError("single-head loss combination必須恰有一個有效head")
        return available[0]
    if combination == CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED:
        if len(available) != len(losses):
            return None
    elif combination != CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE:
        raise ValueError(f"不支援的head loss combination: {combination!r}")
    if not available:
        return None
    if len(available) == 1:
        return available[0]
    if len(available) == 2:
        return 0.5 * (available[0] + available[1])
    return sum(available) / float(len(available))


def _combine_pairwise_head_supervision(
    torch,
    head_logits,
    head_targets,
    batch_dates,
    *,
    training_policy,
    pairwise_reduction: str,
    pair_weight_policies,
):
    logits = tuple(head_logits)
    targets = tuple(head_targets)
    policies = tuple(pair_weight_policies)
    if not (len(logits) == len(targets) == len(policies)):
        raise ValueError("pairwise head supervision component count不一致")
    losses_and_counts = []
    for head_logit, head_target, weight_policy in zip(logits, targets, policies):
        margin = head_logit.float()[:, LABEL_PASS] - head_logit.float()[:, LABEL_REJECT]
        losses_and_counts.append(
            _pairwise_logistic_loss(
                torch,
                margin,
                head_target,
                batch_dates,
                reduction=str(pairwise_reduction),
                pair_weight_policy=str(weight_policy),
            )
        )
    loss = _combine_training_head_losses(
        (item[0] for item in losses_and_counts),
        combination=training_policy.head_loss_combination,
        component_count=training_policy.head_loss_component_count,
    )
    return loss, int(max(1, sum(int(item[1]) for item in losses_and_counts)))


def _compute_independent_head_pairwise_loss(
    torch,
    model,
    xb,
    cb,
    target,
    batch_dates,
    *,
    training_policy,
    pairwise_reduction: str,
    pair_weight_policy: str,
):
    """Execute ordered multi-head loss from the canonical composition descriptor.

    The detached predicted-Safety percentile is calculated only for a head that
    declares that specific target transform; this preserves its stop-gradient
    boundary and prevents one objective's pair weights leaking into another.
    """

    composition = training_policy.independent_head_composition
    if composition is None:
        raise ValueError("independent multi-head composition缺少宣告")
    expected_width = len(composition.heads)
    if target.ndim != 2 or int(target.shape[1]) != expected_width:
        raise ValueError(composition.target_error)
    forward = getattr(model, composition.forward_method, None)
    if not callable(forward):
        raise ValueError(composition.architecture_error)
    head_logits = tuple(forward(xb, cb))
    if len(head_logits) != expected_width:
        raise ValueError("multi-head model output與composition的head count不一致")

    detached_primary_rank = None
    targets = []
    pair_weight_policies = []
    for component in composition.heads:
        head_target = target[:, component.target_column]
        if component.target_transform == HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK:
            if detached_primary_rank is None:
                detached_primary_rank = _same_date_average_rank_percentile(
                    torch,
                    torch.softmax(head_logits[0].float(), dim=1)[:, LABEL_PASS].detach(),
                    batch_dates,
                )
            head_target = torch.stack([head_target, detached_primary_rank], dim=1)
        targets.append(head_target)
        pair_weight_policies.append(
            str(pair_weight_policy)
            if component.pair_weight_policy == HEAD_PAIR_WEIGHT_FROM_REQUEST
            else component.pair_weight_policy
        )
    return _combine_pairwise_head_supervision(
        torch,
        head_logits,
        tuple(targets),
        batch_dates,
        training_policy=training_policy,
        pairwise_reduction=str(pairwise_reduction),
        pair_weight_policies=tuple(pair_weight_policies),
    )


def _compute_shared_safety_scoped_mfe_duo_loss(
    torch,
    model,
    xb,
    cb,
    target,
    batch_dates,
    *,
    training_policy,
    secondary_pair_scope: str,
    secondary_pair_scope_threshold: float | None,
    pairwise_reduction: str,
    relation_history_x=None,
    adaptive_horizon_targets=None,
):
    """Canonical shared Safety + scoped Conditional-MFE batch loss.

    This is used by the normal mixed-precision path and by the guarded same-batch
    FP32 retry path.  Keeping one loss owner prevents the numerical fallback from
    silently changing target/scope/weighting semantics.
    """

    quantile_auxiliary = training_policy.quantile_auxiliary
    expected_target_columns = 2 + int(quantile_auxiliary is not None)
    if target.ndim != 2 or int(target.shape[1]) != expected_target_columns:
        raise ValueError(
            "Shared Safety/MFE target shape不符合training composition: "
            f"expected=[N,{expected_target_columns}], actual={tuple(target.shape)}"
        )
    if not hasattr(model, "forward_safety_mfe_heads"):
        raise ValueError("Shared Safety independent-secondary objective需要independent duo-head model architecture")

    secondary_item_eligibility = None
    if str(secondary_pair_scope) == CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN:
        if secondary_pair_scope_threshold is None:
            raise ValueError("scoped secondary objective缺少secondary pair scope threshold")
        threshold = float(secondary_pair_scope_threshold)
        if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("secondary pair scope threshold必須在(0,1)")
        secondary_item_eligibility = target[:, 0] >= threshold
    elif str(secondary_pair_scope) == CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET:
        # The secondary label itself is NaN outside the independently frozen
        # training cohort. In A1 this preserves AO's old true-HS membership
        # even when the Safety head is supervised on full-horizon MAE.
        secondary_item_eligibility = torch.isfinite(target[:, 1])
    elif str(secondary_pair_scope) != CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL:
        raise ValueError(f"unsupported secondary pair scope: {secondary_pair_scope!r}")

    horizon_trajectory_loss = None
    if adaptive_horizon_targets is not None:
        if relation_history_x is not None:
            raise ValueError("adaptive-horizon Safety objective不得使用relation-history tensor")
        if not hasattr(model, "forward_adaptive_horizon_safety_mfe_heads"):
            raise ValueError("adaptive-horizon Safety objective需要trajectory-capable architecture")
        (
            safety_logits,
            conditional_mfe_logits,
            horizon_logits,
            _horizon_weights,
        ) = model.forward_adaptive_horizon_safety_mfe_heads(xb, cb)
        if adaptive_horizon_targets.ndim != 2:
            raise ValueError("adaptive-horizon Safety target必須為[N,H]")
        if horizon_logits.ndim != 3 or int(horizon_logits.shape[2]) != 2:
            raise ValueError("adaptive-horizon Safety logits必須為[N,H,2]")
        if tuple(horizon_logits.shape[:2]) != tuple(adaptive_horizon_targets.shape):
            raise ValueError("adaptive-horizon Safety logits/target shape不一致")
        horizon_margin = (
            horizon_logits.float()[:, :, LABEL_PASS]
            - horizon_logits.float()[:, :, LABEL_REJECT]
        )
        horizon_trajectory_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            horizon_margin,
            adaptive_horizon_targets.float(),
            reduction="mean",
        )
    elif quantile_auxiliary is not None:
        if relation_history_x is not None:
            raise ValueError("AO quantile auxiliary不應使用relation-history tensor")
        if int(quantile_auxiliary.target_column_index) != 2:
            raise ValueError("quantile auxiliary target mapping不符合既有兩個ranking targets")
        (
            safety_logits, conditional_mfe_logits, adverse_quantiles,
        ) = model.forward_safety_mfe_heads(
            xb, cb, include_adverse_quantiles=True
        )
    elif relation_history_x is None:
        safety_logits, conditional_mfe_logits = model.forward_safety_mfe_heads(xb, cb)
    else:
        safety_logits, conditional_mfe_logits = model.forward_safety_mfe_heads(
            xb, cb, relation_history_x=relation_history_x
        )
    safety_margin = safety_logits.float()[:, LABEL_PASS] - safety_logits.float()[:, LABEL_REJECT]
    conditional_mfe_margin = (
        conditional_mfe_logits.float()[:, LABEL_PASS]
        - conditional_mfe_logits.float()[:, LABEL_REJECT]
    )
    primary_pair_target = target[:, 0]
    primary_mode = str(training_policy.primary_supervision_mode)
    binary_hs_pair_target = None
    if primary_mode in {
        CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
        CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS,
        CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS,
    }:
        if secondary_pair_scope_threshold is None:
            raise ValueError("HS supervision composition缺少true-HS threshold")
        binary_hs_pair_target = _binary_threshold_pair_target(
            torch, target[:, 0], float(secondary_pair_scope_threshold)
        )
        if primary_mode == CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS:
            primary_pair_target = binary_hs_pair_target

    top_hs_ndcg_threshold = None
    if primary_mode == CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS:
        if secondary_pair_scope_threshold is None:
            raise ValueError("Top-HS Safety composition缺少true-HS threshold")
        top_hs_ndcg_threshold = float(secondary_pair_scope_threshold)
        primary_pair_target = _top_hs_safety_relevance(
            torch, target[:, 0], top_hs_ndcg_threshold
        )

    primary_truth_weight_policy = str(training_policy.primary_pair_weight_policy)
    if primary_mode == CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS:
        if binary_hs_pair_target is None:
            raise ValueError("dual-supervised HS composition缺少binary HS target")
        (
            safety_loss,
            safety_supervision,
            _continuous_safety_supervision,
            _binary_hs_supervision,
        ) = _dual_supervised_safety_pairwise_loss(
            torch,
            safety_margin,
            target[:, 0],
            binary_hs_pair_target,
            batch_dates,
            reduction=str(pairwise_reduction),
        )
    else:
        safety_loss, safety_supervision = _pairwise_logistic_loss(
            torch,
            safety_margin,
            primary_pair_target,
            batch_dates,
            reduction=str(pairwise_reduction),
            pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
            pair_truth_weight_values=(
                target[:, 0]
                if primary_truth_weight_policy
                != CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE
                else None
            ),
            pair_truth_weight_policy=primary_truth_weight_policy,
            ndcg_top_k_threshold=top_hs_ndcg_threshold,
        )

    if quantile_auxiliary is not None and safety_loss is not None:
        from services.breakout_quality.quantile_auxiliary import date_balanced_pinball_loss

        aux_loss = date_balanced_pinball_loss(
            torch,
            adverse_quantiles,
            target[:, int(quantile_auxiliary.target_column_index)],
            batch_dates,
            quantile_levels=quantile_auxiliary.quantile_levels,
        )
        aux_weight = float(quantile_auxiliary.weight_within_safety)
        safety_loss = (1.0 - aux_weight) * safety_loss + aux_weight * aux_loss

    if horizon_trajectory_loss is not None:
        safety_loss = _combine_training_head_losses(
            (safety_loss, horizon_trajectory_loss),
            combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            component_count=2,
        )

    if (
        training_policy.secondary_supervision_mode
        == CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED
    ):
        if secondary_item_eligibility is not None:
            raise ValueError("stratified secondary composition不得同時使用item-scope mask")
        partition_membership = target[:, 1] > 0.0
        (
            conditional_mfe_loss,
            boundary_supervision,
            within_hs_supervision,
        ) = _binary_partition_stratified_pairwise_loss(
            torch,
            conditional_mfe_margin,
            target[:, 1],
            batch_dates,
            partition_membership,
            reduction=str(pairwise_reduction),
        )
        conditional_mfe_supervision = int(boundary_supervision + within_hs_supervision)
    else:
        conditional_mfe_loss, conditional_mfe_supervision = _pairwise_logistic_loss(
            torch,
            conditional_mfe_margin,
            target[:, 1],
            batch_dates,
            reduction=str(pairwise_reduction),
            pair_weight_policy=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
            item_eligibility=secondary_item_eligibility,
        )

    loss = _combine_training_head_losses(
        (safety_loss, conditional_mfe_loss),
        combination=training_policy.head_loss_combination,
        component_count=training_policy.head_loss_component_count,
    )
    if loss is None:
        return None, 0
    return loss, int(max(1, safety_supervision + conditional_mfe_supervision))


def _record_same_batch_fp32_retry(model, *, reason: str) -> None:
    count = int(getattr(model, "_same_batch_fp32_retry_count", 0)) + 1
    setattr(model, "_same_batch_fp32_retry_count", count)
    print(f"  BF16 Guarded Retry #{count} | {reason} -> same batch FP32 recompute")


def _guarded_retry_enabled(model, plan, grad_scaler, training_policy) -> bool:
    enabled = bool(getattr(model, "same_batch_fp32_nonfinite_retry", False))
    if not enabled:
        return False
    if not training_policy.uses_shared_scoped_head_loss:
        raise ValueError("same-batch FP32 retry目前只支援shared Safety scoped Conditional-MFE loss capability")
    return bool(
        plan.mixed_precision_enabled
        and plan.autocast_dtype_name == "bfloat16"
        and grad_scaler is None
    )


def _fp32_retry_shared_safety_loss(
    torch,
    model,
    xb,
    cb,
    target,
    batch_dates,
    *,
    training_policy,
    secondary_pair_scope: str,
    secondary_pair_scope_threshold: float | None,
    pairwise_reduction: str,
    relation_history_x=None,
    adaptive_horizon_targets=None,
):
    with torch.autocast(device_type=xb.device.type, enabled=False):
        return _compute_shared_safety_scoped_mfe_duo_loss(
            torch,
            model,
            xb.float(),
            cb.float(),
            target.float(),
            batch_dates,
            training_policy=training_policy,
            secondary_pair_scope=secondary_pair_scope,
            secondary_pair_scope_threshold=secondary_pair_scope_threshold,
            pairwise_reduction=pairwise_reduction,
            relation_history_x=(
                None if relation_history_x is None else relation_history_x.float()
            ),
            adaptive_horizon_targets=(
                None
                if adaptive_horizon_targets is None
                else adaptive_horizon_targets.float()
            ),
        )


def _model_gradients_are_finite(torch, model) -> bool:
    flags = [
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    if not flags:
        return False
    return bool(torch.stack(flags).all().item())


def _unscale_model_gradients_(model, scale: float) -> None:
    inverse = 1.0 / float(scale)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(inverse)


def _bf16_dynamic_backward_scaling_enabled(
    model,
    plan,
    grad_scaler,
    training_policy,
    numerical_execution_policy: str,
) -> bool:
    if str(numerical_execution_policy) != NUMERICAL_EXECUTION_POLICY_BF16_DYNAMIC_BACKWARD_SCALING:
        return False
    if not training_policy.uses_shared_scoped_head_loss:
        raise ValueError(
            "BF16 dynamic backward scaling目前只支援shared Safety scoped Conditional-MFE loss capability"
        )
    if not bool(getattr(model, "recurrent_outer_autocast", False)):
        raise ValueError("BF16 dynamic backward scaling只允許outer-autocast recurrent model")
    if not (
        plan.mixed_precision_enabled
        and plan.autocast_dtype_name == "bfloat16"
        and grad_scaler is None
    ):
        raise ValueError("BF16 dynamic backward scaling需要BF16 autocast且不得使用GradScaler")
    return True


def _record_bf16_backward_scaling_rescue(
    model,
    *,
    scale: float,
    attempts: int,
) -> None:
    count = int(getattr(model, "_bf16_backward_scaling_rescue_count", 0)) + 1
    setattr(model, "_bf16_backward_scaling_rescue_count", count)
    setattr(model, "_bf16_backward_scaling_last_scale", float(scale))
    setattr(model, "_bf16_backward_scaling_last_attempts", int(attempts))
    print(
        f"  BF16 Backward Scaling Rescue #{count} | non-finite BF16 gradient "
        f"-> same batch BF16 scale={float(scale):.8g} attempts={int(attempts)}"
    )


def _retry_same_batch_bf16_backward_with_scaling(
    torch,
    model,
    optimizer,
    xb,
    cb,
    target,
    batch_dates,
    *,
    plan,
    training_policy,
    secondary_pair_scope: str,
    secondary_pair_scope_threshold: float | None,
    pairwise_reduction: str,
    gradient_clip_norm: float,
    retry_scales: tuple[float, ...],
):
    if not retry_scales:
        raise ValueError("BF16 dynamic backward scaling缺少retry scales")
    attempted: list[float] = []
    for attempt_index, raw_scale in enumerate(retry_scales, start=1):
        scale = float(raw_scale)
        attempted.append(scale)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(torch, plan):
            retry_loss, retry_loss_weight = _compute_shared_safety_scoped_mfe_duo_loss(
                torch,
                model,
                xb,
                cb,
                target,
                batch_dates,
                training_policy=training_policy,
                secondary_pair_scope=secondary_pair_scope,
                secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                pairwise_reduction=pairwise_reduction,
            )
        if retry_loss is None:
            raise FloatingPointError("same-batch BF16 backward scaling缺少有效ranking supervision")
        retry_scalar = float(retry_loss.detach().cpu().item())
        if not math.isfinite(retry_scalar):
            raise FloatingPointError(
                "same-batch BF16 backward scaling的forward/loss已非有限值；不得切換FP32"
            )
        (retry_loss * scale).backward()
        if not _model_gradients_are_finite(torch, model):
            continue

        # Parameter gradients are FP32 buffers even though recurrent math ran under
        # BF16 autocast. Undo only the loss scale there, then apply the unchanged
        # canonical clip norm. This preserves one batch -> one optimizer update.
        _unscale_model_gradients_(model, scale)
        if not _model_gradients_are_finite(torch, model):
            continue
        if float(gradient_clip_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(gradient_clip_norm),
                error_if_nonfinite=True,
            )
        optimizer.step()
        _record_bf16_backward_scaling_rescue(
            model, scale=scale, attempts=attempt_index
        )
        return retry_loss, int(retry_loss_weight), retry_scalar

    optimizer.zero_grad(set_to_none=True)
    raise FloatingPointError(
        "BF16 dynamic backward scaling耗盡retry scales仍無有限gradient；"
        f"attempted={attempted}"
    )


def _train_epoch(
    torch,
    model,
    optimizer,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    percentile_target: np.ndarray,
    group_dates: pd.Series | np.ndarray,
    *,
    training_objective: str,
    batch_size: int,
    seed: int,
    gradient_clip_norm: float,
    plan,
    grad_scaler,
    prefetch_batches: int = 0,
    prefetch_workers: int = 1,
    pairwise_reduction: str = CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
    pair_weight_policy: str = CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
    pair_partition_membership=None,
    pair_partition_relation: str = CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL,
    secondary_pair_scope: str = CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
    secondary_pair_scope_threshold: float | None = None,
    raw_r_loss_name: str | None = None,
    raw_r_huber_delta_r: float | None = None,
    numerical_execution_policy: str = NUMERICAL_EXECUTION_POLICY_ARCHITECTURE_DEFAULT,
    bf16_backward_retry_scales: tuple[float, ...] = (),
    adaptive_horizon_target_provider=None,
    alternating_task_state=None,
) -> float:
    model.train()
    training_policy = get_continuous_ranker_training_policy(training_objective)
    loss_handler = str(training_policy.loss_handler)
    numerical_policy = str(numerical_execution_policy).strip().lower()
    dynamic_bf16_backward_scaling = _bf16_dynamic_backward_scaling_enabled(
        model, plan, grad_scaler, training_policy, numerical_policy
    )
    architecture_guarded_retry = bool(
        numerical_policy == NUMERICAL_EXECUTION_POLICY_ARCHITECTURE_DEFAULT
        and _guarded_retry_enabled(model, plan, grad_scaler, training_policy)
    )
    ids_all = np.asarray(group_ids, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    if training_policy.batch_mode == CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED:
        order = ids_all.copy()
        rng.shuffle(order)
        batches = [
            order[start:start + int(batch_size)]
            for start in range(0, len(order), int(batch_size))
        ]
    else:
        batches = _date_coherent_batches(
            ids_all,
            group_dates,
            batch_size=int(batch_size),
            seed=int(seed),
            single_date_per_batch=bool(
                getattr(model, "requires_same_date_relations", False)
            ),
        )

    losses: list[float] = []
    weighted_loss_sum = 0.0
    weighted_loss_count = 0
    import torch.nn.functional as F
    group_dates_series = pd.Series(group_dates)
    relation_history_plan = _same_date_relation_history_plan(
        model, group_dates_series, ids_all
    )

    for ids, xb, cb, target in _iter_device_training_batches(
        torch,
        feature_bank,
        group_context,
        percentile_target,
        batches,
        plan=plan,
        prefetch_batches=int(prefetch_batches),
        prefetch_workers=int(prefetch_workers),
    ):
        if len(ids) == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        guarded_retry = bool(architecture_guarded_retry)
        guarded_batch_dates = None
        relation_history_xb = _relation_history_tensor_for_training_batch(
            torch,
            model,
            feature_bank,
            group_dates_series,
            ids,
            relation_history_plan,
            plan=plan,
        )
        adaptive_horizon_targets = None
        if (
            loss_handler
            == CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE
        ):
            if adaptive_horizon_target_provider is None:
                raise ValueError("adaptive-horizon Safety training缺少target provider")
            adaptive_np = adaptive_horizon_target_provider.targets_for_ids(ids)
            adaptive_horizon_targets = torch.from_numpy(
                np.array(adaptive_np, dtype=np.float32, copy=True, order="C")
            ).to(plan.device, non_blocking=True)
        with autocast_context(torch, plan):
            if training_policy.independent_head_composition is not None:
                loss, loss_weight = _compute_independent_head_pairwise_loss(
                    torch,
                    model,
                    xb,
                    cb,
                    target,
                    group_dates_series.iloc[ids].to_numpy(),
                    training_policy=training_policy,
                    pairwise_reduction=pairwise_reduction,
                    pair_weight_policy=pair_weight_policy,
                )
                if loss is None:
                    continue
            elif training_policy.uses_shared_scoped_head_loss:
                batch_dates = group_dates_series.iloc[ids].to_numpy()
                guarded_batch_dates = batch_dates
                try:
                    loss, loss_weight = _compute_shared_safety_scoped_mfe_duo_loss(
                        torch,
                        model,
                        xb,
                        cb,
                        target,
                        batch_dates,
                        training_policy=training_policy,
                        secondary_pair_scope=secondary_pair_scope,
                        secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                        pairwise_reduction=pairwise_reduction,
                        relation_history_x=relation_history_xb,
                        adaptive_horizon_targets=adaptive_horizon_targets,
                    )
                except FloatingPointError as exc:
                    if not guarded_retry:
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    _record_same_batch_fp32_retry(model, reason="non-finite BF16 forward/loss")
                    loss, loss_weight = _fp32_retry_shared_safety_loss(
                        torch,
                        model,
                        xb,
                        cb,
                        target,
                        batch_dates,
                        training_policy=training_policy,
                        secondary_pair_scope=secondary_pair_scope,
                        secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                        pairwise_reduction=pairwise_reduction,
                        relation_history_x=relation_history_xb,
                        adaptive_horizon_targets=adaptive_horizon_targets,
                    )
                    if loss is None:
                        continue
                if loss is None:
                    continue
            else:
                logits = model(xb, cb)
                if training_policy.censored_likelihood is not None:
                    capability = training_policy.censored_likelihood
                    loss = (capability.model_loss(torch, model, logits, target)
                            if hasattr(capability, "model_loss") else capability.loss(torch, logits, target))
                    loss_weight = int(len(ids))
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE:
                    classes = int(training_policy.categorical_class_count or 0)
                    if logits.ndim != 2 or int(logits.shape[1]) != classes:
                        raise ValueError("categorical logits width differs from training contract")
                    if getattr(training_policy, "categorical_decision_column", None):
                        from filters.breakout_quality.categorical_decision import payoff_cross_entropy
                        loss = payoff_cross_entropy(torch, logits, target)
                        if loss is None:
                            continue
                    else:
                        if target.ndim != 1 or torch.any(~torch.isfinite(target)) or torch.any(target != target.long()):
                            raise ValueError("categorical targets must be finite integer classes")
                        if torch.any((target < 0) | (target >= classes)):
                            raise ValueError("categorical target is outside class range")
                        loss = F.cross_entropy(logits.float(), target.long(), reduction="mean")
                    loss_weight = int(len(ids))
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_PERCENTILE_MSE:
                    score = torch.softmax(logits.float(), dim=1)[:, LABEL_PASS]
                    loss = F.mse_loss(score, target, reduction="mean")
                    loss_weight = int(len(ids))
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R:
                    predicted_r = logits.float()[:, LABEL_PASS] - logits.float()[:, LABEL_REJECT]
                    loss_name = str(raw_r_loss_name or ("huber_raw_r" if raw_r_huber_delta_r is not None else "")).strip()
                    if loss_name == "mse_raw_r":
                        loss = F.mse_loss(predicted_r, target, reduction="mean")
                    elif loss_name == "huber_raw_r":
                        if raw_r_huber_delta_r is None:
                            raise ValueError("Huber direct R regression缺少Huber delta")
                        loss = F.huber_loss(
                            predicted_r, target, reduction="mean", delta=float(raw_r_huber_delta_r)
                        )
                    else:
                        raise ValueError(f"不支援的direct R regression loss: {loss_name!r}")
                    loss_weight = int(len(ids))
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_DUAL_COMPONENT_R:
                    if target.ndim != 2 or int(target.shape[1]) != 2:
                        raise ValueError("dual-component R regression target必須為[N,2]")
                    # Existing two output neurons are reinterpreted only by this capability:
                    # LABEL_REJECT -> adverse-to-peak R, LABEL_PASS -> favorable MFE R.
                    loss = F.mse_loss(logits.float(), target, reduction="mean")
                    loss_weight = int(len(ids))
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY:
                    loss, supervision_count = probabilistic_pairwise_loss(
                        torch, logits.float(), target,
                        group_dates_series.iloc[ids].to_numpy(),
                        pair_partition_membership=(
                            pair_partition_membership[ids]
                            if pair_partition_membership is not None else None
                        ),
                        pair_partition_relation=pair_partition_relation,
                    )
                    if loss is None:
                        continue
                    loss_weight = int(supervision_count)
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE:
                    margins = logits.float()[:, LABEL_PASS] - logits.float()[:, LABEL_REJECT]
                    loss, supervision_count = _pairwise_logistic_loss(
                        torch,
                        margins,
                        target,
                        group_dates_series.iloc[ids].to_numpy(),
                        reduction=str(pairwise_reduction),
                        pair_weight_policy=str(pair_weight_policy),
                        pair_partition_membership=(
                            pair_partition_membership[ids]
                            if pair_partition_membership is not None else None
                        ),
                        pair_partition_relation=pair_partition_relation,
                    )
                    if loss is None:
                        continue
                    loss_weight = int(supervision_count)
                elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_LISTWISE:
                    margins = logits.float()[:, LABEL_PASS] - logits.float()[:, LABEL_REJECT]
                    loss, ranked_date_count = _listnet_top_one_loss(
                        torch,
                        margins,
                        target,
                        group_dates_series.iloc[ids].to_numpy(),
                    )
                    if loss is None:
                        continue
                    loss_weight = int(ranked_date_count)
                else:
                    raise ValueError(
                        f"不支援的continuous ranker loss capability: {loss_handler!r}"
                    )
        reuse_loss_scalar = bool(
            training_policy.uses_pairwise_loss
            and str(pairwise_reduction)
            == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG
        )
        loss_scalar_value = None
        if reuse_loss_scalar:
            # Full-list Delta-NDCG already needs a host barrier here for the
            # canonical finite-loss guard. Reuse the same scalar for reporting
            # after optimizer.step instead of synchronizing a second time.
            loss_scalar_value = float(loss.detach().cpu().item())
            loss_is_finite = math.isfinite(loss_scalar_value)
        else:
            loss_is_finite = bool(torch.isfinite(loss).item())
        if not loss_is_finite:
            if not guarded_retry or guarded_batch_dates is None:
                raise FloatingPointError("continuous ranker training loss非有限值")
            optimizer.zero_grad(set_to_none=True)
            _record_same_batch_fp32_retry(model, reason="non-finite BF16 training loss")
            retry_loss, retry_loss_weight = _fp32_retry_shared_safety_loss(
                torch,
                model,
                xb,
                cb,
                target,
                guarded_batch_dates,
                training_policy=training_policy,
                secondary_pair_scope=secondary_pair_scope,
                secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                pairwise_reduction=pairwise_reduction,
                relation_history_x=relation_history_xb,
                adaptive_horizon_targets=adaptive_horizon_targets,
            )
            if retry_loss is None:
                raise FloatingPointError("same-batch FP32 retry缺少有效ranking supervision")
            retry_scalar = float(retry_loss.detach().cpu().item())
            if not math.isfinite(retry_scalar):
                raise FloatingPointError("same-batch FP32 retry training loss非有限值")
            loss = retry_loss
            loss_weight = int(retry_loss_weight)
            loss_scalar_value = retry_scalar if reuse_loss_scalar else None
        if grad_scaler is None:
            loss.backward()
            nonfinite_gradient = False
            if dynamic_bf16_backward_scaling:
                nonfinite_gradient = not _model_gradients_are_finite(torch, model)
                if not nonfinite_gradient and float(gradient_clip_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(gradient_clip_norm),
                        error_if_nonfinite=True,
                    )
            elif float(gradient_clip_norm) > 0.0:
                if guarded_retry:
                    try:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            float(gradient_clip_norm),
                            error_if_nonfinite=True,
                        )
                    except RuntimeError as exc:
                        if "non-finite" not in str(exc).lower():
                            raise
                        nonfinite_gradient = True
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
            elif guarded_retry:
                nonfinite_gradient = any(
                    not bool(torch.isfinite(parameter.grad).all().item())
                    for parameter in model.parameters()
                    if parameter.grad is not None
                )

            if dynamic_bf16_backward_scaling and nonfinite_gradient:
                if guarded_batch_dates is None:
                    raise RuntimeError("BF16 backward scaling缺少canonical batch dates")
                retry_loss, retry_loss_weight, retry_scalar = (
                    _retry_same_batch_bf16_backward_with_scaling(
                        torch,
                        model,
                        optimizer,
                        xb,
                        cb,
                        target,
                        guarded_batch_dates,
                        plan=plan,
                        training_policy=training_policy,
                        secondary_pair_scope=secondary_pair_scope,
                        secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                        pairwise_reduction=pairwise_reduction,
                        gradient_clip_norm=float(gradient_clip_norm),
                        retry_scales=tuple(float(value) for value in bf16_backward_retry_scales),
                    )
                )
                loss = retry_loss
                loss_weight = int(retry_loss_weight)
                loss_scalar_value = retry_scalar if reuse_loss_scalar else None
            elif guarded_retry and nonfinite_gradient:
                if guarded_batch_dates is None:
                    raise RuntimeError("guarded BF16 retry缺少canonical batch dates")
                optimizer.zero_grad(set_to_none=True)
                _record_same_batch_fp32_retry(model, reason="non-finite BF16 gradient")
                retry_loss, retry_loss_weight = _fp32_retry_shared_safety_loss(
                    torch,
                    model,
                    xb,
                    cb,
                    target,
                    guarded_batch_dates,
                    training_policy=training_policy,
                    secondary_pair_scope=secondary_pair_scope,
                    secondary_pair_scope_threshold=secondary_pair_scope_threshold,
                    pairwise_reduction=pairwise_reduction,
                    relation_history_x=relation_history_xb,
                    adaptive_horizon_targets=adaptive_horizon_targets,
                )
                if retry_loss is None:
                    raise FloatingPointError("same-batch FP32 retry缺少有效ranking supervision")
                retry_scalar = float(retry_loss.detach().cpu().item())
                if not math.isfinite(retry_scalar):
                    raise FloatingPointError("same-batch FP32 retry training loss非有限值")
                retry_loss.backward()
                if float(gradient_clip_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(gradient_clip_norm),
                        error_if_nonfinite=True,
                    )
                elif any(
                    not bool(torch.isfinite(parameter.grad).all().item())
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ):
                    raise FloatingPointError("same-batch FP32 retry gradient仍為非有限值")
                optimizer.step()
                loss = retry_loss
                loss_weight = int(retry_loss_weight)
                loss_scalar_value = retry_scalar if reuse_loss_scalar else None
            else:
                optimizer.step()
        else:
            grad_scaler.scale(loss).backward()
            if float(gradient_clip_norm) > 0.0:
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
            grad_scaler.step(optimizer)
            grad_scaler.update()
        value = (
            float(loss_scalar_value)
            if loss_scalar_value is not None
            else float(loss.detach().cpu().item())
        )
        losses.append(value)
        weighted_loss_sum += value * float(loss_weight)
        weighted_loss_count += int(loss_weight)
        if alternating_task_state is not None:
            alternating_task_state.after_primary(
                torch, model, optimizer, feature_bank, group_context, ids, value,
                plan=plan, grad_scaler=grad_scaler,
                gradient_clip_norm=float(gradient_clip_norm),
            )
    if not losses or weighted_loss_count < 1:
        raise ValueError("continuous ranker training沒有任何有效batch／ranking supervision")
    if training_policy.epoch_loss_aggregation == CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH:
        # Preserve historical scalar-regression and multi-head reporting exactly.
        return float(np.mean(losses))
    return float(weighted_loss_sum / float(weighted_loss_count))

def _same_date_relation_history_plan(
    model,
    group_dates: pd.Series | np.ndarray | None,
    ids: np.ndarray,
):
    steps = int(getattr(model, "same_date_relation_history_steps", 0) or 0)
    if steps == 0:
        return None
    if group_dates is None:
        raise ValueError("relation-change model缺少group dates")
    return build_previous_relation_date_indices(
        group_dates,
        np.asarray(ids, dtype=np.int64),
        history_steps=steps,
    )


def _relation_history_tensor_for_training_batch(
    torch,
    model,
    feature_bank,
    group_dates: pd.Series,
    ids: np.ndarray,
    history_plan,
    *,
    plan,
):
    steps = int(getattr(model, "same_date_relation_history_steps", 0) or 0)
    if steps == 0:
        return None
    if history_plan is None:
        raise RuntimeError("relation-change training缺少history plan")
    batch_dates = pd.to_datetime(group_dates.iloc[np.asarray(ids, dtype=np.int64)], errors="raise").dt.normalize()
    unique = pd.unique(batch_dates)
    if len(unique) != 1:
        raise ValueError("relation-change training batch必須恰好一個current date")
    key = normalize_relation_date_key(unique[0])
    if key not in history_plan:
        raise ValueError(f"relation-change training缺少previous-date mapping: {key}")
    previous_ids = np.asarray(history_plan[key], dtype=np.int64)
    previous_features = np.asarray(feature_bank[previous_ids], dtype=np.float32)
    return torch.from_numpy(previous_features).to(plan.device)


def _same_date_inference_labels(
    model,
    group_dates: pd.Series | np.ndarray | None,
    ids: np.ndarray,
) -> np.ndarray | None:
    if not bool(getattr(model, "requires_same_date_relations", False)):
        return None
    if group_dates is None:
        raise ValueError("same-date relational model prediction缺少group dates")
    dates = pd.to_datetime(pd.Series(group_dates), errors="raise").dt.normalize()
    if len(dates) <= int(ids.max(initial=-1)):
        raise ValueError("same-date relational model prediction group dates長度不足")
    return dates.iloc[ids].to_numpy(dtype="datetime64[D]")


def _predict_logits(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
    output_head: str | None = None,
    group_dates: pd.Series | np.ndarray | None = None,
    relational: bool = False,
) -> np.ndarray:
    ids = np.asarray(group_ids, dtype=np.int64)
    kwargs = {}
    if output_head is not None:
        kwargs["output_head"] = str(output_head)
    if relational:
        kwargs["same_date_group_labels"] = _same_date_inference_labels(model, group_dates, ids)
        kwargs["same_date_relation_history_indices"] = _same_date_relation_history_plan(
            model, group_dates, ids
        )
    return strict_parallel_batched_logits(
        torch,
        model,
        feature_bank,
        group_context,
        indices=ids,
        batch_size=int(batch_size),
        workers=1,
        execution_plan=plan,
        **kwargs,
    )


def _pass_probability(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=np.float64) - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp[:, LABEL_PASS] / exp.sum(axis=1)).astype(np.float32)


def predict_distribution_parameters(torch, model, feature_bank, group_context, group_ids, *,
                                    batch_size, plan, training_objective, group_dates=None):
    """Public untransformed distribution outputs for registered report capabilities."""
    policy = get_continuous_ranker_training_policy(training_objective)
    if policy.censored_likelihood is None or not hasattr(policy.censored_likelihood, "diagnostics"):
        raise ValueError("No parametric distribution report capability")
    return _predict_logits(torch, model, feature_bank, group_context, group_ids,
                           batch_size=batch_size, plan=plan, group_dates=group_dates, relational=True)


def predict_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
    training_objective: str,
    group_dates: pd.Series | np.ndarray | None = None,
) -> np.ndarray:
    training_policy = get_continuous_ranker_training_policy(training_objective)
    # Pairwise expected-win probability depends on who else could be scored that
    # day. Never build a different ranking because one consumer requested only
    # mature validation, Breakout, or a subset of PIT stock-days. Expand strictly
    # by information date and decision-time feature-eligible source membership;
    # no future Target mask, portfolio candidate, or hindsight admission.
    if training_policy.score_transform == CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN:
        if group_dates is None:
            raise ValueError("same-date probabilistic pairwise ranking requires full group dates")
        requested = np.asarray(group_ids, dtype=np.int64)
        if requested.ndim != 1 or np.any(requested < 0):
            raise ValueError("pairwise probability group IDs must be nonnegative 1D indices")
        if requested.size == 0:
            return np.empty(0, dtype=np.float32)
        day_values = pd.to_datetime(pd.Series(group_dates), errors="raise").dt.normalize().to_numpy()
        if len(day_values) != int(feature_bank.shape[0]) or requested.max() >= len(day_values):
            raise ValueError("pairwise probability group dates/feature bank/indices mismatch")
        complete_ids = np.flatnonzero(np.isin(day_values, np.unique(day_values[requested])))
        logits = _predict_logits(
            torch, model, feature_bank, group_context, complete_ids,
            batch_size=int(batch_size), plan=plan, group_dates=group_dates, relational=True,
        )
        complete_scores = expected_pairwise_win_fraction(logits, day_values[complete_ids])
        positions = np.searchsorted(complete_ids, requested)
        if np.any(positions >= len(complete_ids)) or np.any(complete_ids[positions] != requested):
            raise ValueError("pairwise score input was not in the complete decision-time day universe")
        return complete_scores[positions]
    logits = _predict_logits(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan, group_dates=group_dates, relational=True,
    )
    capability = training_policy.censored_likelihood
    if capability is not None and hasattr(capability, "predict"):
        return capability.predict(model, logits)
    if training_policy.categorical_class_count is not None:
        if logits.ndim != 2 or int(logits.shape[1]) != int(training_policy.categorical_class_count):
            raise ValueError("categorical inference logits width differs from training contract")
        shifted = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        return (probs[:, int(training_policy.categorical_primary_class)] / probs.sum(axis=1)).astype(np.float32)
    if training_policy.score_transform == CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R:
        return (logits[:, LABEL_PASS] - logits[:, LABEL_REJECT]).astype(np.float32)
    return _pass_probability(logits)


def build_conditional_targets(
    group_table: pd.DataFrame,
    percentile_target: np.ndarray,
) -> ConditionalMfeSafetyTargets:
    """Return aligned MR-13P supervision for every currently-labeled row."""

    primary = np.asarray(percentile_target, dtype=np.float32)
    if primary.ndim != 1 or len(primary) != len(group_table):
        raise ValueError("conditional MFE-safety percentile target shape不一致")
    valid = np.isfinite(primary)
    return build_conditional_mfe_safety_targets(
        group_table,
        valid,
        primary_mfe_percentile=primary,
    )


def build_conditional_mfe_opportunity_targets_for_training(
    group_table: pd.DataFrame,
    primary_mfe_percentile: np.ndarray,
) -> ConditionalMfeOpportunityTargets:
    valid = np.isfinite(np.asarray(primary_mfe_percentile, dtype=np.float32))
    return build_conditional_mfe_opportunity_targets(
        group_table, valid, primary_mfe_percentile=primary_mfe_percentile
    )


def predict_safety_conditional_mfe_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
    group_dates: pd.Series | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    logits = _predict_logits(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan, output_head="both",
        group_dates=group_dates, relational=True,
    )
    if logits.ndim != 2 or int(logits.shape[1]) != 4:
        raise ValueError("Safety→Conditional-MFE model output必須為[N,4]")
    return {
        "raw_safety": _pass_probability(logits[:, :2]),
        "conditional_mfe": _pass_probability(logits[:, 2:]),
    }


def safety_conditional_mfe_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: ConditionalMfeOpportunityTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    ids = np.asarray(group_ids, dtype=np.int64)
    safety_scores = np.asarray(scores["raw_safety"], dtype=np.float32)
    conditional_scores = np.asarray(scores["conditional_mfe"], dtype=np.float32)
    if len(safety_scores) != len(ids) or len(conditional_scores) != len(ids):
        raise ValueError("Safety→Conditional-MFE score/group長度不一致")
    adverse = pd.to_numeric(group_table["target_adverse_r"], errors="coerce").to_numpy(dtype=np.float32)
    return {
        "raw_safety": split_metrics(
            ids, group_table, -adverse, targets.low_adverse_safety_percentile, safety_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "conditional_mfe": split_metrics(
            ids, group_table, targets.conditional_mfe_residual, targets.conditional_mfe_percentile, conditional_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
    }


def hs_conditional_mfe_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: HsConditionalMfeTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
    predicted_safety_percentile: np.ndarray | None = None,
    top_k: int = BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_TOP_K,
) -> dict[str, Any]:
    """Evaluate true-HS upside learnability and lexicographic contamination.

    Truth percentiles are always the canonical daily-universal targets.  When a
    strategy-derived subset (for example breakout candidates) is evaluated, the caller
    may supply the already-computed daily-universal predicted-Safety percentile so the
    subset is filtered only and never re-ranked.
    """

    ids = np.asarray(group_ids, dtype=np.int64)
    safety_scores = np.asarray(scores["raw_safety"], dtype=np.float32)
    conditional_scores = np.asarray(scores["conditional_mfe"], dtype=np.float32)
    if len(safety_scores) != len(ids) or len(conditional_scores) != len(ids):
        raise ValueError("HS-Conditional MFE score/group長度不一致")
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").to_numpy()
    adverse = pd.to_numeric(group_table["target_adverse_r"], errors="coerce").to_numpy(dtype=np.float32)
    favorable = pd.to_numeric(group_table["target_favorable_r"], errors="coerce").to_numpy(dtype=np.float32)
    true_hs = np.asarray(targets.true_hs_mask[ids], dtype=bool)
    true_ls = ~true_hs
    actual_high_mfe = np.asarray(
        targets.primary_mfe_percentile[ids] >= HMHS_HIGH_PERCENTILE_CUTOFF,
        dtype=bool,
    )
    actual_hmhs = true_hs & actual_high_mfe
    actual_hmls = true_ls & actual_high_mfe

    hs_ids = ids[true_hs]
    hs_scores = conditional_scores[true_hs]
    conditional_metrics = (
        split_metrics(
            hs_ids,
            group_table,
            favorable,
            targets.conditional_mfe_percentile,
            hs_scores,
            include_top_k_quality=bool(include_top_k_quality),
        )
        if len(hs_ids)
        else {
            "group_count": 0,
            "mean_daily_spearman": None,
            "pairwise_concordance": None,
            "top_k_quality": None,
            "not_evaluated_reason": "true-HS cohort為空",
        }
    )
    safety_metrics = split_metrics(
        ids,
        group_table,
        -adverse,
        targets.low_adverse_safety_percentile,
        safety_scores,
        include_top_k_quality=bool(include_top_k_quality),
    )
    hs_qualification_metrics = daily_rank_metrics(
        dates, safety_scores, true_hs.astype(np.float32)
    )
    safety_truth = np.asarray(targets.low_adverse_safety_percentile[ids], dtype=np.float32)

    def qualification_band_metrics(low: float, high: float) -> dict[str, Any]:
        band = (safety_truth >= float(low)) & (safety_truth <= float(high))
        if int(band.sum()) < 2:
            return {
                "group_count": int(band.sum()),
                "mean_daily_spearman": None,
                "pairwise_concordance": None,
                "rankable_date_count": 0,
                "not_evaluated_reason": "boundary band有效sample不足",
            }
        return daily_rank_metrics(
            dates[band], safety_scores[band], true_hs[band].astype(np.float32)
        )

    hs_qualification_boundary = {
        "p40_p60": qualification_band_metrics(0.40, 0.60),
        "p45_p55": qualification_band_metrics(*HS_QUALIFICATION_P45_P55_BAND),
    }

    if predicted_safety_percentile is None:
        pred_safety_pct = build_same_date_percentile_targets(
            safety_scores,
            np.ones(len(ids), dtype=bool),
            pd.to_datetime(dates, errors="raise"),
        )
        pred_safety_source = "same_scope_same_date_percentile"
    else:
        pred_safety_pct = np.asarray(predicted_safety_percentile, dtype=np.float32)
        if pred_safety_pct.ndim != 1 or len(pred_safety_pct) != len(ids):
            raise ValueError("predicted-Safety percentile/group長度不一致")
        pred_safety_source = "caller_supplied_daily_universal_percentile_no_subset_rerank"
    predicted_hs = np.asarray(pred_safety_pct >= HMHS_HIGH_PERCENTILE_CUTOFF, dtype=bool)
    conditional_rank_pct = build_same_date_percentile_targets(
        conditional_scores,
        predicted_hs,
        pd.to_datetime(dates, errors="raise"),
    )

    selected = np.zeros(len(ids), dtype=bool)
    oracle_selected = np.zeros(len(ids), dtype=bool)
    k = max(1, int(top_k))
    normalized_dates = pd.to_datetime(dates, errors="raise")
    for date_value in pd.unique(normalized_dates):
        day_mask = normalized_dates == date_value
        for eligibility, destination in ((predicted_hs, selected), (true_hs, oracle_selected)):
            day = np.flatnonzero(day_mask & eligibility)
            if len(day) == 0:
                continue
            order = day[np.argsort(-conditional_scores[day], kind="mergesort")]
            destination[order[: min(k, len(order))]] = True

    def pct(mask: np.ndarray, event: np.ndarray) -> float | None:
        n = int(mask.sum())
        return None if n == 0 else float(event[mask].mean() * 100.0)

    predicted_hs_count = int(predicted_hs.sum())
    selected_count = int(selected.sum())
    oracle_selected_count = int(oracle_selected.sum())
    pred_hs_hmhs = pct(predicted_hs, actual_hmhs)
    selected_hmhs = pct(selected, actual_hmhs)
    oracle_selected_hmhs = pct(oracle_selected, actual_hmhs)
    pred_hs_true_ls = pct(predicted_hs, true_ls)
    selected_true_ls = pct(selected, true_ls)
    ls_tail = np.asarray(conditional_rank_pct[predicted_hs & true_ls], dtype=np.float64)
    ls_tail = ls_tail[np.isfinite(ls_tail)]
    return {
        "raw_safety": safety_metrics,
        "hs_qualification": hs_qualification_metrics,
        "hs_qualification_boundary": hs_qualification_boundary,
        "conditional_mfe_true_hs": conditional_metrics,
        "true_hs_oracle_gate": {
            "qualification": "actual_true_HS",
            "ranking_rule": "true_HS_first_then_conditional_MFE_descending",
            "top_k_per_day": int(k),
            "selected_n": oracle_selected_count,
            "selected_high_mfe_pct": pct(oracle_selected, actual_high_mfe),
            "selected_high_safety_pct": pct(oracle_selected, true_hs),
            "selected_hmhs_pct": oracle_selected_hmhs,
            "selected_hmls_pct": pct(oracle_selected, actual_hmls),
            "selected_mean_favorable_r": (
                None
                if oracle_selected_count == 0
                else float(np.mean(favorable[ids][oracle_selected]))
            ),
            "selected_mean_adverse_r": (
                None
                if oracle_selected_count == 0
                else float(np.mean(adverse[ids][oracle_selected]))
            ),
        },
        "lexicographic_model_gate": {
            "truth_cutoff": float(HMHS_HIGH_PERCENTILE_CUTOFF),
            "predicted_safety_qualification": "same_date_percentile_gte_0.50",
            "predicted_safety_percentile_source": pred_safety_source,
            "ranking_rule": "predicted_HS_first_then_conditional_MFE_descending",
            "top_k_per_day": int(k),
            "population_n": int(len(ids)),
            "true_hs_n": int(true_hs.sum()),
            "predicted_hs_n": predicted_hs_count,
            "predicted_hs_true_ls_pct": pred_hs_true_ls,
            "true_hs_recall_pct": pct(true_hs, predicted_hs),
            "predicted_hs_high_mfe_pct": pct(predicted_hs, actual_high_mfe),
            "predicted_hs_hmhs_pct": pred_hs_hmhs,
            "predicted_hs_hmls_pct": pct(predicted_hs, actual_hmls),
            "selected_n": selected_count,
            "selected_high_mfe_pct": pct(selected, actual_high_mfe),
            "selected_high_safety_pct": pct(selected, true_hs),
            "selected_hmhs_pct": selected_hmhs,
            "selected_hmls_pct": pct(selected, actual_hmls),
            "selected_true_ls_pct": selected_true_ls,
            "selected_mean_favorable_r": (
                None if selected_count == 0 else float(np.mean(favorable[ids][selected]))
            ),
            "selected_mean_adverse_r": (
                None if selected_count == 0 else float(np.mean(adverse[ids][selected]))
            ),
            "hmhs_gap_vs_true_hs_oracle_pp": (
                None
                if selected_hmhs is None or oracle_selected_hmhs is None
                else float(selected_hmhs - oracle_selected_hmhs)
            ),
            "high_mfe_gap_vs_true_hs_oracle_pp": (
                None
                if pct(selected, actual_high_mfe) is None or pct(oracle_selected, actual_high_mfe) is None
                else float(pct(selected, actual_high_mfe) - pct(oracle_selected, actual_high_mfe))
            ),
            "mean_favorable_r_gap_vs_true_hs_oracle": (
                None
                if selected_count == 0 or oracle_selected_count == 0
                else float(np.mean(favorable[ids][selected]) - np.mean(favorable[ids][oracle_selected]))
            ),
            "hmhs_enrichment_vs_predicted_hs": (
                None
                if pred_hs_hmhs is None or pred_hs_hmhs <= 0.0 or selected_hmhs is None
                else float(selected_hmhs / pred_hs_hmhs)
            ),
            "true_ls_contamination_lift_vs_predicted_hs": (
                None
                if pred_hs_true_ls is None or pred_hs_true_ls <= 0.0 or selected_true_ls is None
                else float(selected_true_ls / pred_hs_true_ls)
            ),
            "true_ls_conditional_rank_percentile_p50": (
                None if len(ls_tail) == 0 else float(np.percentile(ls_tail, 50))
            ),
            "true_ls_conditional_rank_percentile_p90": (
                None if len(ls_tail) == 0 else float(np.percentile(ls_tail, 90))
            ),
            "true_ls_conditional_rank_percentile_p99": (
                None if len(ls_tail) == 0 else float(np.percentile(ls_tail, 99))
            ),
            "status": "diagnostic_only_no_fit_no_threshold_sweep",
        },
    }

def hs_priority_mfe_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: HsPriorityMfeTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """Evaluate the non-compensatory all-daily HS-priority final head."""

    ids = np.asarray(group_ids, dtype=np.int64)
    safety_scores = np.asarray(scores["raw_safety"], dtype=np.float32)
    priority_scores = np.asarray(scores["conditional_mfe"], dtype=np.float32)
    if len(safety_scores) != len(ids) or len(priority_scores) != len(ids):
        raise ValueError("HS-Priority MFE score/group長度不一致")

    adverse = pd.to_numeric(group_table["target_adverse_r"], errors="coerce").to_numpy(dtype=np.float32)
    favorable = pd.to_numeric(group_table["target_favorable_r"], errors="coerce").to_numpy(dtype=np.float32)
    true_hs = np.asarray(targets.true_hs_mask[ids], dtype=bool)
    hs_ids = ids[true_hs]
    hs_scores = priority_scores[true_hs]
    hs_only = (
        split_metrics(
            hs_ids,
            group_table,
            favorable,
            targets.conditional_mfe_percentile,
            hs_scores,
            include_top_k_quality=bool(include_top_k_quality),
        )
        if len(hs_ids)
        else {
            "group_count": 0,
            "mean_daily_spearman": None,
            "pairwise_concordance": None,
            "top_k_quality": None,
            "not_evaluated_reason": "true-HS cohort為空",
        }
    )
    dates = group_table.iloc[ids]["date"].to_numpy()
    hs_boundary = daily_rank_metrics(
        dates, priority_scores, true_hs.astype(np.float32)
    )
    return {
        "raw_safety": split_metrics(
            ids,
            group_table,
            -adverse,
            targets.low_adverse_safety_percentile,
            safety_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "hs_priority_mfe": split_metrics(
            ids,
            group_table,
            targets.hs_priority_mfe_relevance,
            targets.hs_priority_mfe_relevance,
            priority_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "conditional_mfe_true_hs": hs_only,
        "hs_vs_ls_boundary": hs_boundary,
    }


def predict_safety_raw_mfe_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return MR-13S Raw-Safety and absolute Raw-MFE head probabilities."""

    legacy = predict_safety_conditional_mfe_scores(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan,
    )
    return {
        "raw_safety": np.asarray(legacy["raw_safety"], dtype=np.float32),
        "raw_mfe": np.asarray(legacy["conditional_mfe"], dtype=np.float32),
    }


def predict_safety_raw_mfe_hmhs_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return all MR-13T head probabilities from one shared-encoder pass."""

    logits = _predict_logits(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan, output_head="tri_head",
    ).astype(np.float32)
    if logits.ndim != 2 or int(logits.shape[1]) != 6:
        raise ValueError("Safety/Raw-MFE/HMHS model output必須為[N,6]")

    return {
        "raw_safety": _pass_probability(logits[:, :2]),
        "raw_mfe": _pass_probability(logits[:, 2:4]),
        "joint_hmhs": _pass_probability(logits[:, 4:6]),
    }


def predict_safety_raw_mfe_joint_min_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return MR-13W tri-head probabilities with target-correct joint key."""

    legacy = predict_safety_raw_mfe_hmhs_scores(
        torch,
        model,
        feature_bank,
        group_context,
        group_ids,
        batch_size=int(batch_size),
        plan=plan,
    )
    return {
        "raw_safety": np.asarray(legacy["raw_safety"], dtype=np.float32),
        "raw_mfe": np.asarray(legacy["raw_mfe"], dtype=np.float32),
        "joint_min": np.asarray(legacy["joint_hmhs"], dtype=np.float32),
    }


def _mean_daily_average_precision(
    dates: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float | None, int]:
    frame = pd.DataFrame({
        "date": pd.to_datetime(dates, errors="raise"),
        "label": np.asarray(labels, dtype=np.int64),
        "score": np.asarray(scores, dtype=np.float64),
    })
    values: list[float] = []
    for _date, day in frame.groupby("date", sort=True):
        ap = _average_precision(
            day["label"].to_numpy(dtype=np.int64),
            day["score"].to_numpy(dtype=np.float64),
        )
        if ap is not None and math.isfinite(float(ap)):
            values.append(float(ap))
    return (float(np.mean(values)) if values else None, int(len(values)))


def _joint_top_fraction_metrics(
    labels: np.ndarray,
    safety_percentile: np.ndarray,
    mfe_percentile: np.ndarray,
    scores: np.ndarray,
    *,
    fraction: float,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0:
        return {
            "n": 0,
            "hmhs_pct": None,
            "hmhs_enrichment": None,
            "mean_actual_safety_percentile": None,
            "mean_actual_mfe_percentile": None,
        }
    count = max(1, int(math.ceil(len(y) * float(fraction))))
    selected = np.argsort(-s, kind="mergesort")[:count]
    population = float(y.mean())
    selected_rate = float(y[selected].mean())
    return {
        "n": int(count),
        "hmhs_pct": selected_rate * 100.0,
        "hmhs_enrichment": None if population <= 0.0 else float(selected_rate / population),
        "mean_actual_safety_percentile": float(np.mean(np.asarray(safety_percentile, dtype=np.float64)[selected])),
        "mean_actual_mfe_percentile": float(np.mean(np.asarray(mfe_percentile, dtype=np.float64)[selected])),
    }


def _joint_min_top_fraction_metrics(
    safety_percentile: np.ndarray,
    mfe_percentile: np.ndarray,
    scores: np.ndarray,
    *,
    fraction: float,
) -> dict[str, Any]:
    safety = np.asarray(safety_percentile, dtype=np.float64)
    mfe = np.asarray(mfe_percentile, dtype=np.float64)
    joint_min = np.minimum(safety, mfe)
    score_values = np.asarray(scores, dtype=np.float64)
    if len(score_values) == 0:
        return {
            "n": 0,
            "mean_joint_min": None,
            "mean_safety": None,
            "mean_mfe": None,
            "hmhs_pct": None,
            "hmhs_enrichment": None,
        }
    count = max(1, int(math.ceil(len(score_values) * float(fraction))))
    selected = np.argsort(-score_values, kind="mergesort")[:count]
    hmhs = (safety >= HMHS_HIGH_PERCENTILE_CUTOFF) & (mfe >= HMHS_HIGH_PERCENTILE_CUTOFF)
    population_hmhs = float(hmhs.mean())
    selected_hmhs = float(hmhs[selected].mean())
    return {
        "n": int(count),
        "mean_joint_min": float(joint_min[selected].mean()),
        "mean_safety": float(safety[selected].mean()),
        "mean_mfe": float(mfe[selected].mean()),
        "hmhs_pct": selected_hmhs * 100.0,
        "hmhs_enrichment": (
            None if population_hmhs <= 0.0 else float(selected_hmhs / population_hmhs)
        ),
    }


def _predicted_quintiles(dates: np.ndarray, values: np.ndarray) -> np.ndarray:
    score = np.asarray(values, dtype=np.float64)
    if score.ndim != 1 or not bool(np.isfinite(score).all()):
        raise ValueError("MR-13S Model Gate prediction必須為finite 1D")
    percentile = build_same_date_percentile_targets(
        score, np.ones(len(score), dtype=bool), pd.to_datetime(dates, errors="raise")
    )
    return np.minimum(4, np.floor(np.asarray(percentile, dtype=np.float64) * 5.0).astype(np.int64)) + 1


def safety_mfe_truth_geometry(
    dates: np.ndarray,
    safety_percentile: np.ndarray,
    mfe_percentile: np.ndarray,
) -> dict[str, Any]:
    """Return actual same-day Safety×Pure-MFE support without re-ranking a subset.

    The inputs must already be the canonical daily-universal same-day percentiles.  This
    matters for breakout-candidate diagnostics: filtering to candidate rows must not
    recompute percentile ranks inside the smaller strategy-derived subset.
    """

    day = pd.to_datetime(np.asarray(dates), errors="raise")
    safety = np.asarray(safety_percentile, dtype=np.float64)
    mfe = np.asarray(mfe_percentile, dtype=np.float64)
    if not (len(day) == len(safety) == len(mfe)):
        raise ValueError("Truth Geometry dates/Safety/MFE長度不一致")
    frame = pd.DataFrame({
        "ticker": [f"row_{idx}" for idx in range(len(day))],
        "date": day.strftime("%Y-%m-%d"),
        "safety_percentile": safety,
        "mfe_percentile": mfe,
    })
    geometry = truth_geometry_5x5(frame)
    return {
        "population_n": int(geometry.get("truth_covered_rows", 0) or 0),
        "safety_to_mfe_mean_daily_spearman": geometry.get("safety_to_mfe_mean_daily_spearman"),
        "valid_days": int(geometry.get("valid_days", 0) or 0),
        "actual_joint_geometry": list(geometry.get("cells") or []),
        "s5_m5": dict(geometry.get("s5_m5") or {}),
        "s4plus_m4plus": dict(geometry.get("s4plus_m4plus") or {}),
        "quintile_source": "canonical_daily_universal_same_date_percentiles_no_subset_rerank",
        "independence_expected_method": "scope_marginals_n_times_p_s_times_p_m",
    }


def safety_primary_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    raw_primary_target: np.ndarray,
    targets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """Return truthful marginal metrics for generic Safety + primary-target duo heads."""

    ids = np.asarray(group_ids, dtype=np.int64)
    safety_scores = np.asarray(scores["raw_safety"], dtype=np.float32)
    primary_scores = np.asarray(scores["primary_target"], dtype=np.float32)
    if len(safety_scores) != len(ids) or len(primary_scores) != len(ids):
        raise ValueError("Safety+Primary score/group長度不一致")
    adverse = pd.to_numeric(
        group_table["target_adverse_r"], errors="coerce"
    ).to_numpy(dtype=np.float32)
    primary_raw = np.asarray(raw_primary_target, dtype=np.float32)
    return {
        "raw_safety": split_metrics(
            ids,
            group_table,
            -adverse,
            targets.low_adverse_safety_percentile,
            safety_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "primary_target": split_metrics(
            ids,
            group_table,
            primary_raw,
            targets.primary_target_percentile,
            primary_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
    }


def safety_raw_mfe_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: ConditionalMfeOpportunityTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """MR-13S marginal-head metrics plus the model-only joint-geometry Gate."""

    ids = np.asarray(group_ids, dtype=np.int64)
    safety_scores = np.asarray(scores["raw_safety"], dtype=np.float32)
    mfe_scores = np.asarray(scores["raw_mfe"], dtype=np.float32)
    if len(safety_scores) != len(ids) or len(mfe_scores) != len(ids):
        raise ValueError("Safety→Raw-MFE score/group長度不一致")
    adverse = pd.to_numeric(group_table["target_adverse_r"], errors="coerce").to_numpy(dtype=np.float32)
    favorable = pd.to_numeric(group_table["target_favorable_r"], errors="coerce").to_numpy(dtype=np.float32)
    head_metrics = {
        "raw_safety": split_metrics(
            ids, group_table, -adverse, targets.low_adverse_safety_percentile, safety_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "raw_mfe": split_metrics(
            ids, group_table, favorable, targets.primary_mfe_percentile, mfe_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
    }
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").to_numpy()
    safety_q = _predicted_quintiles(dates, safety_scores)
    mfe_q = _predicted_quintiles(dates, mfe_scores)
    actual_high_mfe = np.asarray(targets.primary_mfe_percentile[ids] >= HMHS_HIGH_PERCENTILE_CUTOFF, dtype=bool)
    actual_high_safety = np.asarray(targets.low_adverse_safety_percentile[ids] >= HMHS_HIGH_PERCENTILE_CUTOFF, dtype=bool)
    actual_hmhs = actual_high_mfe & actual_high_safety
    cells: list[list[dict[str, Any]]] = []
    for safety_level in range(1, 6):
        row: list[dict[str, Any]] = []
        for mfe_level in range(1, 6):
            mask = (safety_q == safety_level) & (mfe_q == mfe_level)
            n = int(mask.sum())
            row.append({
                "n": n,
                "actual_hmhs_pct": None if n == 0 else float(actual_hmhs[mask].mean() * 100.0),
            })
        cells.append(row)
    cohorts: list[dict[str, Any]] = []
    for safety_level in range(1, 6):
        mask = safety_q == safety_level
        n = int(mask.sum())
        rank = daily_rank_metrics(dates[mask], mfe_scores[mask], favorable[ids][mask]) if n else {}
        cohorts.append({
            "predicted_safety_quintile": int(safety_level),
            "n": n,
            "raw_mfe_to_actual_mfe_mean_daily_spearman": rank.get("mean_daily_spearman"),
            "valid_days": int(rank.get("rankable_date_count", 0) or 0),
            "high_mfe_pct": None if n == 0 else float(actual_high_mfe[mask].mean() * 100.0),
            "hmhs_pct": None if n == 0 else float(actual_hmhs[mask].mean() * 100.0),
        })
    joint_product = safety_scores.astype(np.float64) * mfe_scores.astype(np.float64)
    joint_rank = daily_rank_metrics(dates, joint_product, actual_hmhs.astype(np.float64))
    predicted_relation = daily_rank_metrics(dates, safety_scores, mfe_scores)
    truth_geometry = safety_mfe_truth_geometry(
        dates,
        targets.low_adverse_safety_percentile[ids],
        targets.primary_mfe_percentile[ids],
    )
    upper_right = cells[4][4]
    head_metrics["model_gate"] = {
        "population_n": int(len(ids)),
        "population_hmhs_pct": float(actual_hmhs.mean() * 100.0) if len(ids) else None,
        "predicted_joint_geometry": cells,
        "upper_right_s5_m5": dict(upper_right),
        "safety_cohorts": cohorts,
        "joint_product_to_actual_hmhs_mean_daily_spearman": joint_rank.get("mean_daily_spearman"),
        "joint_product_valid_days": int(joint_rank.get("rankable_date_count", 0) or 0),
        "predicted_safety_to_raw_mfe_mean_daily_spearman": predicted_relation.get("mean_daily_spearman"),
        "predicted_relation_valid_days": int(predicted_relation.get("rankable_date_count", 0) or 0),
        "actual_truth_geometry": truth_geometry,
        "truth_cutoff": float(HMHS_HIGH_PERCENTILE_CUTOFF),
        "predicted_quintile_method": "same_date_average_zero_based_percentile_then_fixed_quintile",
        "status": "diagnostic_only_no_fit_no_threshold_selection",
    }
    return head_metrics


def safety_raw_mfe_hmhs_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: ConditionalMfeOpportunityTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """MR-13T marginal preservation plus direct-HM/HS retrieval diagnostics."""

    ids = np.asarray(group_ids, dtype=np.int64)
    base = safety_raw_mfe_metrics(
        ids,
        group_table,
        targets,
        {"raw_safety": scores["raw_safety"], "raw_mfe": scores["raw_mfe"]},
        include_top_k_quality=bool(include_top_k_quality),
    )
    joint_scores = np.asarray(scores["joint_hmhs"], dtype=np.float32)
    if len(joint_scores) != len(ids):
        raise ValueError("Direct HM/HS score/group長度不一致")
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").to_numpy()
    safety_true = np.asarray(targets.low_adverse_safety_percentile[ids], dtype=np.float32)
    mfe_true = np.asarray(targets.primary_mfe_percentile[ids], dtype=np.float32)
    hmhs = np.asarray(
        (safety_true >= HMHS_HIGH_PERCENTILE_CUTOFF)
        & (mfe_true >= HMHS_HIGH_PERCENTILE_CUTOFF),
        dtype=np.int64,
    )
    population_rate = float(hmhs.mean()) if len(hmhs) else 0.0
    direct_rank = daily_rank_metrics(dates, joint_scores, hmhs.astype(np.float64))
    direct_ap = _average_precision(hmhs, joint_scores)
    direct_daily_ap, direct_daily_ap_days = _mean_daily_average_precision(dates, hmhs, joint_scores)
    product_scores = (
        np.asarray(scores["raw_safety"], dtype=np.float64)
        * np.asarray(scores["raw_mfe"], dtype=np.float64)
    )
    product_rank = daily_rank_metrics(dates, product_scores, hmhs.astype(np.float64))
    product_ap = _average_precision(hmhs, product_scores)
    product_daily_ap, product_daily_ap_days = _mean_daily_average_precision(dates, hmhs, product_scores)

    base["joint_hmhs"] = {
        "group_count": int(len(ids)),
        "positive_count": int(hmhs.sum()),
        "population_hmhs_pct": population_rate * 100.0 if len(hmhs) else None,
        "pairwise_concordance": direct_rank.get("pairwise_concordance"),
        "comparable_pair_count": int(direct_rank.get("comparable_pair_count", 0) or 0),
        "global_average_precision": direct_ap,
        "mean_daily_average_precision": direct_daily_ap,
        "daily_average_precision_days": int(direct_daily_ap_days),
        "top_10pct": _joint_top_fraction_metrics(hmhs, safety_true, mfe_true, joint_scores, fraction=0.10),
        "top_20pct": _joint_top_fraction_metrics(hmhs, safety_true, mfe_true, joint_scores, fraction=0.20),
        "target": "direct_HMHS_indicator",
        "truth_cutoff": float(HMHS_HIGH_PERCENTILE_CUTOFF),
    }
    base["joint_product_control"] = {
        "pairwise_concordance": product_rank.get("pairwise_concordance"),
        "global_average_precision": product_ap,
        "mean_daily_average_precision": product_daily_ap,
        "daily_average_precision_days": int(product_daily_ap_days),
        "top_10pct": _joint_top_fraction_metrics(hmhs, safety_true, mfe_true, product_scores, fraction=0.10),
        "top_20pct": _joint_top_fraction_metrics(hmhs, safety_true, mfe_true, product_scores, fraction=0.20),
        "score": "raw_safety_probability_times_raw_mfe_probability",
    }
    return base


def safety_raw_mfe_joint_min_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: ConditionalMfeOpportunityTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """MR-13W marginal preservation plus continuous maximin joint-quality Gate."""

    ids = np.asarray(group_ids, dtype=np.int64)
    base = safety_raw_mfe_metrics(
        ids,
        group_table,
        targets,
        {"raw_safety": scores["raw_safety"], "raw_mfe": scores["raw_mfe"]},
        include_top_k_quality=bool(include_top_k_quality),
    )
    joint_scores = np.asarray(scores["joint_min"], dtype=np.float32)
    if len(joint_scores) != len(ids):
        raise ValueError("Joint-Min score/group長度不一致")
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").to_numpy()
    safety_true = np.asarray(targets.low_adverse_safety_percentile[ids], dtype=np.float32)
    mfe_true = np.asarray(targets.primary_mfe_percentile[ids], dtype=np.float32)
    joint_true = np.minimum(safety_true, mfe_true).astype(np.float32, copy=False)
    rank = daily_rank_metrics(dates, joint_scores, joint_true)
    base["joint_min"] = {
        "group_count": int(len(ids)),
        "population_joint_min_mean": (
            float(joint_true.mean()) if len(joint_true) else None
        ),
        "mean_daily_spearman": rank.get("mean_daily_spearman"),
        "median_daily_spearman": rank.get("median_daily_spearman"),
        "global_spearman": calculate_spearman(joint_scores, joint_true),
        "pairwise_concordance": rank.get("pairwise_concordance"),
        "comparable_pair_count": int(rank.get("comparable_pair_count", 0) or 0),
        "top_10pct": _joint_min_top_fraction_metrics(
            safety_true, mfe_true, joint_scores, fraction=0.10
        ),
        "top_20pct": _joint_min_top_fraction_metrics(
            safety_true, mfe_true, joint_scores, fraction=0.20
        ),
        "target": "min_same_date_safety_and_pure_mfe_percentiles",
        "status": "continuous_joint_rank_no_threshold_no_oos_fit",
    }
    return base


def direct_hmhs_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    targets: ConditionalMfeOpportunityTargets,
    scores: np.ndarray,
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """MR-13U direct-HM/HS H-only learnability metrics.

    H is the predeclared intersection of the canonical same-date Safety and Pure-MFE
    percentiles.  This evaluator is frozen/read-only and does not fit a threshold.
    """

    ids = np.asarray(group_ids, dtype=np.int64)
    score_values = np.asarray(scores, dtype=np.float64)
    if len(score_values) != len(ids):
        raise ValueError("Direct HM/HS score/group長度不一致")
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").to_numpy()
    safety_true = np.asarray(targets.low_adverse_safety_percentile[ids], dtype=np.float32)
    mfe_true = np.asarray(targets.primary_mfe_percentile[ids], dtype=np.float32)
    hmhs = np.asarray(
        (safety_true >= HMHS_HIGH_PERCENTILE_CUTOFF)
        & (mfe_true >= HMHS_HIGH_PERCENTILE_CUTOFF),
        dtype=np.int64,
    )
    population_rate = float(hmhs.mean()) if len(hmhs) else 0.0
    rank = daily_rank_metrics(dates, score_values, hmhs.astype(np.float64))
    global_ap = _average_precision(hmhs, score_values)
    daily_ap, daily_ap_days = _mean_daily_average_precision(dates, hmhs, score_values)
    order = np.argsort(score_values, kind="mergesort")
    decile_count = max(1, int(math.ceil(len(ids) * 0.10))) if len(ids) else 0
    bottom = order[:decile_count]
    top = order[-decile_count:] if decile_count else np.asarray([], dtype=np.int64)
    top_k_quality = (
        daily_top_k_metrics(
            dates,
            score_values,
            hmhs.astype(np.float64),
            hmhs.astype(np.float64),
            top_k=BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_TOP_K,
            boundary_width=BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_BOUNDARY_WIDTH,
        )
        if include_top_k_quality and len(ids)
        else None
    )
    return {
        "group_count": int(len(ids)),
        "positive_count": int(hmhs.sum()),
        "population_hmhs_pct": population_rate * 100.0 if len(hmhs) else None,
        "percentile_target_count": int(len(ids)),
        "mse_vs_daily_percentile": (
            float(np.mean((score_values - hmhs.astype(np.float64)) ** 2))
            if len(ids)
            else None
        ),
        "global_spearman_vs_raw_target": calculate_spearman(score_values, hmhs.astype(np.float64)),
        "global_spearman_vs_daily_percentile": calculate_spearman(score_values, hmhs.astype(np.float64)),
        **rank,
        "global_average_precision": global_ap,
        "binary_pr_auc": global_ap,
        "mean_daily_average_precision": daily_ap,
        "daily_average_precision_days": int(daily_ap_days),
        "top_10pct": _joint_top_fraction_metrics(
            hmhs, safety_true, mfe_true, score_values, fraction=0.10
        ),
        "top_20pct": _joint_top_fraction_metrics(
            hmhs, safety_true, mfe_true, score_values, fraction=0.20
        ),
        "top_k_quality": top_k_quality,
        "score_mean": float(score_values.mean()) if len(score_values) else None,
        "score_std": float(score_values.std(ddof=1)) if len(score_values) > 1 else 0.0,
        "top_score_decile_raw_target_mean": (
            float(hmhs[top].mean()) if len(top) else None
        ),
        "bottom_score_decile_raw_target_mean": (
            float(hmhs[bottom].mean()) if len(bottom) else None
        ),
        "target": "direct_HMHS_indicator",
        "truth_cutoff": float(HMHS_HIGH_PERCENTILE_CUTOFF),
    }


def predict_conditional_mfe_safety_scores(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return both MR-13P head probabilities from one shared-encoder inference pass."""

    logits = _predict_logits(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan, output_head="conditional_both",
    ).astype(np.float32)
    if logits.ndim != 2 or int(logits.shape[1]) != 4:
        raise ValueError("conditional MFE-safety model output必須為[N,4]")

    return {
        "primary_mfe": _pass_probability(logits[:, :2]),
        "conditional_safety": _pass_probability(logits[:, 2:]),
    }


def conditional_mfe_safety_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    raw_mfe_target: np.ndarray,
    targets: ConditionalMfeSafetyTargets,
    scores: dict[str, np.ndarray],
    *,
    include_top_k_quality: bool = False,
) -> dict[str, Any]:
    """Return explicit primary-preservation and conditional-safety model gates."""

    ids = np.asarray(group_ids, dtype=np.int64)
    primary_scores = np.asarray(scores["primary_mfe"], dtype=np.float32)
    conditional_scores = np.asarray(scores["conditional_safety"], dtype=np.float32)
    if len(primary_scores) != len(ids) or len(conditional_scores) != len(ids):
        raise ValueError("conditional MFE-safety score/group長度不一致")
    return {
        "primary_mfe": split_metrics(
            ids,
            group_table,
            np.asarray(raw_mfe_target, dtype=np.float32),
            targets.primary_mfe_percentile,
            primary_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
        "conditional_safety": split_metrics(
            ids,
            group_table,
            targets.conditional_safety_residual,
            targets.conditional_safety_percentile,
            conditional_scores,
            include_top_k_quality=bool(include_top_k_quality),
        ),
    }


def predict_dual_component_r(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_ids: np.ndarray,
    *,
    batch_size: int,
    plan,
) -> dict[str, np.ndarray]:
    """Return primary MR-13L component predictions in canonical R units."""

    logits = _predict_logits(
        torch, model, feature_bank, group_context, group_ids,
        batch_size=int(batch_size), plan=plan,
    ).astype(np.float32)
    if logits.ndim != 2 or int(logits.shape[1]) != 2:
        raise ValueError("dual-component model output必須為[N,2]")
    adverse_r = logits[:, LABEL_REJECT].astype(np.float32, copy=False)
    favorable_r = logits[:, LABEL_PASS].astype(np.float32, copy=False)
    return {
        "predicted_favorable_r": favorable_r,
        "predicted_adverse_r": adverse_r,
        "model_score": (favorable_r - adverse_r).astype(np.float32, copy=False),
    }


def build_pareto_component_percentile_targets(
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
) -> np.ndarray:
    """Return MR-13O [MFE percentile, low-adverse percentile] supervision targets."""

    required = ("target_favorable_r", "target_adverse_r", "date")
    missing = [column for column in required if column not in group_table.columns]
    if missing:
        raise ValueError(f"Pareto pairwise缺少canonical component columns: {missing}")
    raw = np.asarray(raw_target, dtype=np.float32)
    valid = np.isfinite(raw)
    favorable = pd.to_numeric(
        group_table["target_favorable_r"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    adverse = pd.to_numeric(
        group_table["target_adverse_r"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    component_valid = valid & np.isfinite(favorable) & np.isfinite(adverse)
    if not np.array_equal(component_valid, valid):
        raise ValueError("Pareto component-valid universe與economic target-valid universe不一致")
    mfe_percentile = build_same_date_percentile_targets(
        favorable, valid, group_table["date"]
    )
    low_adverse_percentile = build_same_date_percentile_targets(
        -adverse, valid, group_table["date"]
    )
    targets = np.column_stack([mfe_percentile, low_adverse_percentile]).astype(
        np.float32, copy=False
    )
    if bool(np.any(valid & ~np.isfinite(targets).all(axis=1))):
        raise ValueError("Pareto component percentile target產生non-finite value")
    return targets


def pareto_pair_concordance_metrics(
    group_ids: np.ndarray,
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Measure score ordering only on strict same-date Pareto-comparable pairs."""

    ids = np.asarray(group_ids, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    if len(ids) != len(score):
        raise ValueError("Pareto metric group_ids與scores長度不一致")
    if len(ids) == 0:
        return {
            "group_count": 0,
            "comparable_pair_count": 0,
            "all_pair_count": 0,
            "comparable_pair_rate": None,
            "rankable_date_count": 0,
            "mean_daily_pareto_pair_concordance": None,
            "global_pareto_pair_concordance": None,
        }
    component = build_pareto_component_percentile_targets(group_table, raw_target)[ids]
    dates = pd.to_datetime(group_table.iloc[ids]["date"], errors="raise").dt.normalize().to_numpy()
    valid = np.isfinite(component).all(axis=1) & np.isfinite(score)
    component = component[valid]
    score = score[valid]
    dates = dates[valid]
    daily_values: list[float] = []
    correct_sum = 0.0
    comparable_total = 0
    all_pair_total = 0
    for date_value in pd.unique(dates):
        positions = np.flatnonzero(dates == date_value)
        n = int(len(positions))
        if n < 2:
            continue
        all_pair_total += n * (n - 1) // 2
        target = component[positions]
        day_score = score[positions]
        diff = target[:, None, :] - target[None, :, :]
        upper = np.triu(np.ones((n, n), dtype=bool), k=1)
        positive = (diff[:, :, 0] > 0.0) & (diff[:, :, 1] > 0.0)
        negative = (diff[:, :, 0] < 0.0) & (diff[:, :, 1] < 0.0)
        comparable = upper & (positive | negative)
        count = int(np.count_nonzero(comparable))
        if count == 0:
            continue
        score_diff = day_score[:, None] - day_score[None, :]
        signs = np.where(positive[comparable], 1.0, -1.0)
        ordered = signs * score_diff[comparable]
        correct = np.where(ordered > 0.0, 1.0, np.where(ordered < 0.0, 0.0, 0.5))
        day_value = float(np.mean(correct))
        daily_values.append(day_value)
        correct_sum += float(np.sum(correct))
        comparable_total += count
    return {
        "group_count": int(np.count_nonzero(valid)),
        "comparable_pair_count": int(comparable_total),
        "all_pair_count": int(all_pair_total),
        "comparable_pair_rate": (
            None if all_pair_total < 1 else float(comparable_total / all_pair_total)
        ),
        "rankable_date_count": int(len(daily_values)),
        "mean_daily_pareto_pair_concordance": (
            None if not daily_values else float(np.mean(daily_values))
        ),
        "global_pareto_pair_concordance": (
            None if comparable_total < 1 else float(correct_sum / comparable_total)
        ),
    }


def _training_target_for_profile(
    profile,
    raw_target: np.ndarray,
    percentile_target: np.ndarray,
    group_table: pd.DataFrame,
    *, fit_ids: np.ndarray | None = None,
) -> np.ndarray:
    recipe = get_continuous_ranker_execution_recipe(profile.name)
    if fit_ids is not None:
        # AI: The phase owner validates maturity. Every target adapter must also
        # honor that explicit source, including component-derived multi-heads.
        source = supervision_source_mask(raw_target, fit_ids)
        raw_target = np.where(source, raw_target, np.nan).astype(np.float32)
        percentile_target = np.where(source, percentile_target, np.nan).astype(np.float32)
    if getattr(recipe.training_policy, "categorical_decision_column", None) and fit_ids is not None:
        from filters.breakout_quality.categorical_decision import payoff_training_targets
        return payoff_training_targets(raw_target, fit_ids)
    target_builder = str(recipe.training_policy.target_builder)
    opportunity_target_attrs = {
        CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE: "single_head_training_target",
        CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE: "duo_head_training_target",
        CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE: "safety_raw_mfe_training_target",
        CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS: "safety_raw_mfe_hmhs_training_target",
        CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN: "safety_raw_mfe_joint_min_training_target",
        CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS: "direct_hmhs_target",
    }
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE:
        from core.positive_netpnl_contract import positive_labels
        return positive_labels(raw_target)
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_JOINT_MFE_D40:
        return build_joint_mfe_d40_quadrants(
            group_table, np.isfinite(np.asarray(raw_target, dtype=np.float32))
        )
    if target_builder in opportunity_target_attrs:
        targets = build_conditional_mfe_opportunity_targets_for_training(
            group_table, percentile_target
        )
        return np.asarray(getattr(targets, opportunity_target_attrs[target_builder]), dtype=np.float32)
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY:
        return build_conditional_targets(group_table, percentile_target).training_target
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE:
        ao_targets = build_hs_conditional_mfe_targets(
            group_table,
            np.isfinite(np.asarray(raw_target, dtype=np.float32)),
            true_hs_percentile_cutoff=float(recipe.objective_policy.secondary_pair_scope_threshold),
            safety_supervision_source=recipe.objective_policy.safety_supervision_source,
            true_hs_from_supervised_safety=recipe.objective_policy.true_hs_from_supervised_safety,
        ).training_target
        quantile_auxiliary = recipe.training_policy.quantile_auxiliary
        if quantile_auxiliary is None:
            return ao_targets
        if int(quantile_auxiliary.target_column_index) != int(ao_targets.shape[1]):
            raise ValueError("quantile auxiliary target mapping必須緊接原始AO targets")
        column = str(quantile_auxiliary.target_column)
        if column not in group_table.columns:
            raise ValueError(f"Quantile auxiliary缺少canonical target: {column}")
        adverse = pd.to_numeric(group_table[column], errors="coerce").to_numpy(dtype=np.float32)
        if int(len(adverse)) != int(len(ao_targets)):
            raise ValueError("Quantile auxiliary target與AO group membership不一致")
        valid = np.isfinite(np.asarray(raw_target, dtype=np.float32))
        if np.any(~np.isfinite(adverse[valid])) or np.any(adverse[valid] < 0):
            raise ValueError("Quantile auxiliary的合法且已成熟target不可為空或負數")
        # Even if an incomplete row has a partially populated component, the
        # auxiliary may not extend AO's maturity/membership mask.
        adverse = adverse.copy()
        adverse[~valid] = np.nan
        return np.column_stack((ao_targets, adverse)).astype(np.float32, copy=False)
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE:
        return build_hs_priority_mfe_targets(
            group_table, np.isfinite(np.asarray(raw_target, dtype=np.float32))
        ).training_target
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_PRIMARY:
        return build_safety_primary_targets(group_table, percentile_target).training_target
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS:
        return build_pareto_component_percentile_targets(group_table, raw_target)
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_RAW_R:
        return np.asarray(raw_target, dtype=np.float32)
    if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DUAL_COMPONENT_R:
        required = ("target_adverse_r", "target_favorable_r")
        missing = [column for column in required if column not in group_table.columns]
        if missing:
            raise ValueError(
                "dual-component R regression缺少canonical component target columns: "
                f"{missing}"
            )
        targets = np.column_stack([
            pd.to_numeric(group_table[column], errors="coerce").to_numpy(dtype=np.float32)
            for column in required
        ]).astype(np.float32, copy=False)
        valid = np.isfinite(np.asarray(raw_target, dtype=np.float32))
        if fit_ids is not None:
            targets[~valid] = np.nan
        if not np.array_equal(np.isfinite(targets).all(axis=1), valid):
            raise ValueError("dual-component target-valid universe與composite raw target不一致")
        return targets
    if (
        target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE
        and recipe.objective_policy.pair_target_schema
        == CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT
    ):
        if "predicted_safety_percentile" not in group_table.columns:
            raise ValueError("context-weighted pairwise training缺少predicted_safety_percentile")
        safety = pd.to_numeric(
            group_table["predicted_safety_percentile"], errors="coerce"
        ).to_numpy(dtype=np.float32)
        valid_safety = safety[np.isfinite(safety)]
        if len(valid_safety) and (
            float(valid_safety.min()) < 0.0 or float(valid_safety.max()) > 1.0
        ):
            raise ValueError("predicted-Safety pair context必須為0～1 same-date percentile")
        return np.column_stack([
            np.asarray(percentile_target, dtype=np.float32), safety,
        ]).astype(np.float32, copy=False)
    return np.asarray(percentile_target, dtype=np.float32)


def _raw_r_loss_options(profile, training_policy) -> tuple[str | None, float | None]:
    if str(training_policy.loss_handler) != CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R:
        return None, None
    return (
        str(profile.loss_name),
        None if profile.raw_r_huber_delta_r is None else float(profile.raw_r_huber_delta_r),
    )


def _adaptive_horizon_target_provider(
    *,
    loss_handler: str,
    profile,
    feature_bank: np.ndarray,
    group_table: pd.DataFrame,
    training_target: np.ndarray,
    fit_ids: np.ndarray,
):
    if (
        str(loss_handler)
        != CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE
    ):
        return None
    model_spec = get_model_spec(str(profile.model_architecture))
    provider = AdaptiveHorizonSafetyTargetProvider(
        feature_bank=feature_bank,
        group_dates=group_table["date"],
        final_safety_target=np.asarray(training_target[:, 0], dtype=np.float32),
        horizon_bars=int(model_spec.adaptive_safety_horizon_bars or 0),
    )
    provider.prepare_ids(fit_ids)
    return provider


def _evaluate_epoch_split(
    torch,
    model,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    ids: np.ndarray,
    *,
    args,
    plan,
    profile,
    target_builder: str,
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    percentile_target: np.ndarray,
    conditional_targets,
    conditional_mfe_targets,
    hs_conditional_targets,
    hs_priority_targets,
    raw_r_loss_name: str | None,
    raw_r_delta: float | None,
    selection_metrics_only: bool = False,
    validation_split: bool = False,
    include_pareto_metrics: bool = False,
    phase_supervision=None,
) -> dict[str, Any]:
    details = {
        "conditional_metrics": None,
        "reverse_conditional_metrics": None,
        "safety_raw_mfe_metrics": None,
        "hs_conditional_mfe_metrics": None,
        "hs_priority_mfe_metrics": None,
        "safety_raw_mfe_hmhs_metrics": None,
        "safety_raw_mfe_joint_min_metrics": None,
        "direct_hmhs_metrics": None,
        "pareto_metrics": None,
        "joint_quadrant_metrics": None,
        "distribution_metrics": None,
        "selection_only": False,
    }
    predict_common = dict(batch_size=int(args.evaluation_batch_size), plan=plan)
    if get_continuous_ranker_training_policy(profile.training_objective).score_transform == CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN:
        predict_common["group_dates"] = group_table["date"]
    metric_family = None
    family_keys = None

    policy = get_continuous_ranker_training_policy(profile.training_objective)
    if policy.censored_likelihood is not None:
        if phase_supervision is None or phase_supervision.training_target is None:
            raise ValueError("Censored validation requires explicit as-of phase supervision")
        logits = _predict_logits(torch, model, feature_bank, group_context, ids, **predict_common)
        targets = phase_supervision.training_target[ids]
        natural = targets[:, 0] >= 0
        capability = policy.censored_likelihood
        if hasattr(capability, "diagnostics"):
            details["distribution_metrics"] = capability.diagnostics(model, logits, targets)
        else:
            details["joint_quadrant_metrics"] = joint_probabilistic_metrics(
                logits[natural], targets[natural, 0], class_count=2, positive_class=1,
            )
            details["joint_quadrant_metrics"]["censored_nll"] = capability.nll(logits, targets)
            details["joint_quadrant_metrics"]["likelihood_row_count"] = int(len(ids))
            details["joint_quadrant_metrics"]["administrative_censor_count"] = int(np.sum(~natural))
        scores = predict_scores(torch, model, feature_bank, group_context, ids,
                                training_objective=profile.training_objective, **predict_common)
        metrics = split_metrics(ids[natural], group_table, raw_target, percentile_target, scores[natural])
    elif target_builder in {CONTINUOUS_RANKER_TARGET_BUILDER_JOINT_MFE_D40,
                          CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE}:
        policy = get_continuous_ranker_training_policy(profile.training_objective)
        logits = _predict_logits(
            torch, model, feature_bank, group_context, ids, **predict_common
        )
        labels = _training_target_for_profile(
            profile, raw_target, percentile_target, group_table, fit_ids=ids
        )
        if getattr(policy, "categorical_decision_column", None):
            # Payoff training carries [class, weight]; proper categorical
            # diagnostics still consume only the original class definition.
            labels = labels[:, 0]
        details["joint_quadrant_metrics"] = joint_probabilistic_metrics(
            logits, labels[ids], class_count=int(policy.categorical_class_count),
            positive_class=int(policy.categorical_primary_class),
        )
        if getattr(policy, "categorical_decision_column", None):
            from filters.breakout_quality.categorical_decision import payoff_validation_metrics
            details["joint_quadrant_metrics"].update(payoff_validation_metrics(logits, raw_target[ids]))
        scores = predict_scores(
            torch, model, feature_bank, group_context, ids,
            training_objective=profile.training_objective, **predict_common,
        )
        metrics = split_metrics(ids, group_table, raw_target, percentile_target, scores)
    elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS:
        scores = predict_scores(
            torch, model, feature_bank, group_context, ids,
            training_objective=profile.training_objective, **predict_common,
        )
        metrics = direct_hmhs_metrics(ids, group_table, conditional_mfe_targets, scores)
        details["direct_hmhs_metrics"] = metrics
    elif (
        target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN
        and bool(selection_metrics_only)
    ):
        scores = predict_scores(
            torch, model, feature_bank, group_context, ids,
            training_objective=profile.training_objective, **predict_common,
        )
        metrics = epoch_selection_metrics(
            ids, group_table, raw_target, percentile_target, scores
        )
        details["selection_only"] = True
    else:
        multihead_spec = {
            CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN: (
                predict_safety_raw_mfe_joint_min_scores, safety_raw_mfe_joint_min_metrics,
                conditional_mfe_targets, "raw_mfe", "raw_safety", "raw_mfe",
                "safety_raw_mfe_joint_min_metrics", False, None,
            ),
            CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS: (
                predict_safety_raw_mfe_hmhs_scores, safety_raw_mfe_hmhs_metrics,
                conditional_mfe_targets, "raw_mfe", "raw_safety", "raw_mfe",
                "safety_raw_mfe_hmhs_metrics", False, None,
            ),
            CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE: (
                predict_safety_conditional_mfe_scores, hs_conditional_mfe_metrics,
                hs_conditional_targets, "conditional_mfe", "raw_safety",
                "conditional_mfe_true_hs", "hs_conditional_mfe_metrics", True,
                "HS-Conditional MFE target bundle未建立",
            ),
            CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE: (
                predict_safety_conditional_mfe_scores, hs_priority_mfe_metrics,
                hs_priority_targets, "conditional_mfe", "raw_safety", "hs_priority_mfe",
                "hs_priority_mfe_metrics", False, "HS-Priority MFE target bundle未建立",
            ),
            CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE: (
                predict_safety_raw_mfe_scores, safety_raw_mfe_metrics,
                conditional_mfe_targets, "raw_mfe", "raw_safety", "raw_mfe",
                "safety_raw_mfe_metrics", False, None,
            ),
            CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE: (
                predict_safety_conditional_mfe_scores, safety_conditional_mfe_metrics,
                conditional_mfe_targets, "conditional_mfe", "raw_safety", "conditional_mfe",
                "reverse_conditional_metrics", False, None,
            ),
        }.get(target_builder)
        if multihead_spec is not None:
            (
                predictor, metric_fn, target_bundle, score_key, primary_key, selection_key,
                detail_key, validation_uses_group_dates, missing_target_message,
            ) = multihead_spec
            if target_bundle is None and missing_target_message is not None:
                raise RuntimeError(missing_target_message)
            extra_predict = (
                {"group_dates": group_table["date"]}
                if validation_split and validation_uses_group_dates
                else {}
            )
            head_scores = predictor(
                torch, model, feature_bank, group_context, ids,
                **predict_common, **extra_predict,
            )
            metric_family = metric_fn(ids, group_table, target_bundle, head_scores)
            scores = head_scores[score_key]
            metrics = metric_family[selection_key]
            details[detail_key] = metric_family
            family_keys = (primary_key, selection_key)
        elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE:
            scores = predict_scores(
                torch, model, feature_bank, group_context, ids,
                training_objective=profile.training_objective, **predict_common,
            )
            metrics = split_metrics(
                ids, group_table,
                conditional_mfe_targets.conditional_mfe_residual,
                conditional_mfe_targets.conditional_mfe_percentile,
                scores,
            )
        elif conditional_targets is not None:
            head_scores = predict_conditional_mfe_safety_scores(
                torch, model, feature_bank, group_context, ids, **predict_common,
            )
            duo_metrics = conditional_mfe_safety_metrics(
                ids, group_table, raw_target, conditional_targets, head_scores
            )
            scores = head_scores["primary_mfe"]
            metrics = duo_metrics["primary_mfe"]
            details["conditional_metrics"] = duo_metrics
        else:
            scores = predict_scores(
                torch, model, feature_bank, group_context, ids,
                training_objective=profile.training_objective, **predict_common,
            )
            metrics = split_metrics(
                ids, group_table, raw_target, percentile_target, scores,
                raw_r_regression_loss_name=raw_r_loss_name,
                raw_r_huber_delta_r=raw_r_delta,
            )

    if details["selection_only"]:
        primary_daily_spearman = None
        daily_spearman = metrics.get("mean_daily_spearman")
        validation_mse = float(metrics["mse_vs_daily_percentile"])
    elif details["direct_hmhs_metrics"] is not None:
        primary_daily_spearman = metrics.get("mean_daily_spearman")
        daily_spearman = primary_daily_spearman
        validation_mse = float(metrics["mse_vs_daily_percentile"])
    elif metric_family is not None:
        primary_key, selection_key = family_keys
        primary_daily_spearman = metric_family[primary_key].get("mean_daily_spearman")
        daily_spearman = metric_family[selection_key].get("mean_daily_spearman")
        validation_mse = float(metric_family[selection_key]["mse_vs_daily_percentile"])
    elif details["conditional_metrics"] is not None:
        primary_daily_spearman = metrics.get("mean_daily_spearman")
        daily_spearman = details["conditional_metrics"]["conditional_safety"].get(
            "mean_daily_spearman"
        )
        validation_mse = float(
            details["conditional_metrics"]["conditional_safety"]["mse_vs_daily_percentile"]
        )
    else:
        primary_daily_spearman = metrics.get("mean_daily_spearman")
        daily_spearman = primary_daily_spearman
        validation_mse = float(metrics["mse_vs_daily_percentile"])

    if include_pareto_metrics and target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS:
        details["pareto_metrics"] = pareto_pair_concordance_metrics(
            ids, group_table, raw_target, scores
        )

    return {
        "scores": scores,
        "metrics": metrics,
        "primary_daily_spearman": primary_daily_spearman,
        "daily_spearman": daily_spearman,
        "validation_mse": validation_mse,
        **details,
    }


def _phase_auxiliary_targets(group_table, phase, execution_recipe) -> dict[str, Any]:
    """Build metric auxiliaries from exactly the same source as phase targets."""
    training_policy = execution_recipe.training_policy
    target_builder = str(training_policy.target_builder)
    percentile_target = phase.percentile_target
    auxiliary_target_bundle = str(training_policy.auxiliary_target_bundle)
    conditional_targets = (
        build_conditional_targets(group_table, percentile_target)
        if auxiliary_target_bundle == CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY
        else None
    )
    conditional_mfe_targets = (
        build_conditional_mfe_opportunity_targets_for_training(group_table, percentile_target)
        if auxiliary_target_bundle == CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY
        else None
    )
    hs_conditional_targets = (
        build_hs_conditional_mfe_targets(
            group_table,
            phase.source_mask,
            true_hs_percentile_cutoff=float(execution_recipe.objective_policy.secondary_pair_scope_threshold),
            safety_supervision_source=execution_recipe.objective_policy.safety_supervision_source,
            true_hs_from_supervised_safety=execution_recipe.objective_policy.true_hs_from_supervised_safety,
        )
        if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE
        else None
    )
    hs_priority_targets = (
        build_hs_priority_mfe_targets(
            group_table, phase.source_mask
        )
        if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE
        else None
    )
    return {
        "conditional_targets": conditional_targets,
        "conditional_mfe_targets": conditional_mfe_targets,
        "hs_conditional_targets": hs_conditional_targets,
        "hs_priority_targets": hs_priority_targets,
    }


def select_epoch(
    torch,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    *,
    args,
    plan,
    evaluate_train_metrics: bool = True,
    selection_metrics_only: bool = False,
    progress_callback=None,
    information_cutoff: str | None = None,
    inner_cutoff: str,
    fit_cutoff: str,
) -> dict[str, Any]:
    profile = get_breakout_quality_experiment_profile(args.experiment_profile)
    research_spec = get_continuous_ranker_research_spec(str(args.experiment_profile))
    execution_recipe = get_continuous_ranker_execution_recipe(str(args.experiment_profile))
    training_policy = execution_recipe.training_policy
    target_builder = str(training_policy.target_builder)
    loss_handler = str(training_policy.loss_handler)
    train_supervision = build_phase_supervision(
        group_table, raw_target, source_ids=train_ids, consumer_ids=train_ids,
        cutoff=inner_cutoff, phase="inner_train", target_id=profile.continuous_target_id,
        target_contract=execution_recipe.target_policy.as_target_calculation_payload(),
    )
    validation_supervision = build_phase_supervision(
        group_table, raw_target, source_ids=validation_ids, consumer_ids=validation_ids,
        cutoff=fit_cutoff, phase="validation", target_id=profile.continuous_target_id,
        target_contract=execution_recipe.target_policy.as_target_calculation_payload(),
    )
    validation_auxiliaries = _phase_auxiliary_targets(
        group_table, validation_supervision, execution_recipe
    )
    train_auxiliaries = (
        _phase_auxiliary_targets(group_table, train_supervision, execution_recipe)
        if evaluate_train_metrics else None
    )
    training_target = train_supervision.training_target if train_supervision.training_target is not None else _training_target_for_profile(
        profile, train_supervision.raw_target, train_supervision.percentile_target,
        group_table, fit_ids=train_supervision.source_ids,
    )
    adaptive_horizon_target_provider = _adaptive_horizon_target_provider(
        loss_handler=loss_handler,
        profile=profile,
        feature_bank=feature_bank,
        group_table=group_table,
        training_target=training_target,
        fit_ids=train_ids,
    )
    raw_r_loss_name, raw_r_delta = _raw_r_loss_options(profile, training_policy)
    model, optimizer, grad_scaler, _ = _initialize_ranker_fitting_stage(
        torch,
        feature_bank,
        group_context,
        train_ids,
        group_table,
        profile=profile,
        args=args,
        plan=plan,
        stage="inner_train_epoch_selection",
    )
    if training_policy.censored_likelihood is not None and hasattr(training_policy.censored_likelihood, "prepare_stage"):
        training_policy.censored_likelihood.prepare_stage(torch, model, train_supervision)
    from services.breakout_quality.alternating_tasks import prepare_alternating_stage
    prepare_alternating_stage(
        model, group_table, train_ids, recipe=execution_recipe, cutoff=inner_cutoff,
        seed=int(args.seed), stage="inner_train",
    )
    best_epoch = 0
    best_daily_spearman = -math.inf
    best_primary_mfe_daily_spearman = -math.inf
    best_validation_mse = math.inf
    best_joint_ce = math.inf
    best_censored_nll = math.inf
    best_joint_brier = math.inf
    best_validation_huber = math.inf
    best_validation_mse_raw_r = math.inf
    best_validation_mae = math.inf
    best_pareto_concordance = -math.inf
    best_global_pareto_concordance = -math.inf
    best_hmhs_pairwise_concordance = -math.inf
    best_hmhs_global_average_precision = -math.inf
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    compact_console = compact_console_enabled()
    if not compact_console:
        label = (
            "Validation joint categorical cross-entropy"
            if training_policy.categorical_class_count is not None
            else "Validation Huber raw R"
            if raw_r_loss_name == "huber_raw_r"
            else "Validation MSE raw R"
            if raw_r_loss_name == "mse_raw_r"
            else "Validation mean daily Pareto pair concordance"
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS
            else "Validation conditional-safety mean daily Spearman"
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY
            else "Validation Conditional-MFE mean daily Spearman"
            if target_builder in {
                CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            }
            else "Validation HS-Priority MFE mean daily Spearman"
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE
            else "Validation Raw-MFE mean daily Spearman"
            if target_builder in {
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN,
            }
            else "Validation Direct HM/HS Pair concordance"
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS
            else "Validation mean daily Spearman"
        )
        print(f"\nEpoch選擇（依{label}）")
    for epoch in range(1, int(args.epochs) + 1):
        _emit_epoch_progress_marker("select", epoch, int(args.epochs))
        if progress_callback is not None:
            progress_callback("select", int(epoch), int(args.epochs))
        started = time.perf_counter()
        batch_loss = _train_ranker_fitting_epoch(
            torch,
            model,
            optimizer,
            feature_bank,
            group_context,
            train_ids,
            training_target,
            group_table["date"],
            profile=profile,
            execution_recipe=execution_recipe,
            args=args,
            plan=plan,
            grad_scaler=grad_scaler,
            epoch=epoch,
            raw_r_loss_name=raw_r_loss_name,
            raw_r_delta=raw_r_delta,
            adaptive_horizon_target_provider=adaptive_horizon_target_provider,
        )
        validation_evaluation = _evaluate_epoch_split(
            torch,
            model,
            feature_bank,
            group_context,
            validation_ids,
            args=args,
            plan=plan,
            profile=profile,
            target_builder=target_builder,
            group_table=group_table,
            raw_target=validation_supervision.raw_target,
            percentile_target=validation_supervision.percentile_target,
            **validation_auxiliaries,
            raw_r_loss_name=raw_r_loss_name,
            raw_r_delta=raw_r_delta,
            selection_metrics_only=bool(selection_metrics_only),
            validation_split=True,
            include_pareto_metrics=True,
            phase_supervision=validation_supervision,
        )
        validation_scores = validation_evaluation["scores"]
        validation_metrics = validation_evaluation["metrics"]
        validation_conditional_metrics = validation_evaluation["conditional_metrics"]
        validation_reverse_conditional_metrics = validation_evaluation["reverse_conditional_metrics"]
        validation_safety_raw_mfe_metrics = validation_evaluation["safety_raw_mfe_metrics"]
        validation_hs_conditional_mfe_metrics = validation_evaluation["hs_conditional_mfe_metrics"]
        validation_hs_priority_mfe_metrics = validation_evaluation["hs_priority_mfe_metrics"]
        validation_safety_raw_mfe_hmhs_metrics = validation_evaluation["safety_raw_mfe_hmhs_metrics"]
        validation_safety_raw_mfe_joint_min_metrics = validation_evaluation["safety_raw_mfe_joint_min_metrics"]
        validation_direct_hmhs_metrics = validation_evaluation["direct_hmhs_metrics"]
        validation_pareto_metrics = validation_evaluation["pareto_metrics"]
        validation_joint_metrics = validation_evaluation["joint_quadrant_metrics"]
        validation_used_selection_only_metrics = bool(validation_evaluation["selection_only"])
        primary_daily_spearman = validation_evaluation["primary_daily_spearman"]
        daily_spearman = validation_evaluation["daily_spearman"]
        validation_mse = float(validation_evaluation["validation_mse"])

        if bool(evaluate_train_metrics):
            train_metrics = _evaluate_epoch_split(
                torch,
                model,
                feature_bank,
                group_context,
                train_ids,
                args=args,
                plan=plan,
                profile=profile,
                target_builder=target_builder,
                group_table=group_table,
                raw_target=train_supervision.raw_target,
                percentile_target=train_supervision.percentile_target,
                **train_auxiliaries,
                raw_r_loss_name=raw_r_loss_name,
                raw_r_delta=raw_r_delta,
                phase_supervision=train_supervision,
            )["metrics"]
        else:
            train_metrics = {
                "group_count": int(len(train_ids)),
                "not_evaluated_reason": (
                    "daily-universal sample universe略過每epoch完整train inference；"
                    "epoch selection仍只依完整validation metric"
                ),
            }
        if daily_spearman is None or not math.isfinite(float(daily_spearman)):
            raise ValueError("continuous model validation mean daily Spearman不可用")
        if validation_pareto_metrics is not None:
            pareto_daily = validation_pareto_metrics.get("mean_daily_pareto_pair_concordance")
            pareto_global = validation_pareto_metrics.get("global_pareto_pair_concordance")
            if pareto_daily is None or not math.isfinite(float(pareto_daily)):
                raise ValueError("Pareto validation mean daily pair concordance不可用")
            if pareto_global is None or not math.isfinite(float(pareto_global)):
                raise ValueError("Pareto validation global pair concordance不可用")

        selection_rule = training_policy.epoch_selection_rule
        if selection_rule == "censored_nll_then_event_brier":
            likelihood_nll = float(validation_joint_metrics["censored_nll"])
            joint_brier = float(validation_joint_metrics["joint_event_brier"])
            if not math.isfinite(likelihood_nll) or not math.isfinite(joint_brier):
                raise ValueError("Censored validation likelihood/economic Brier missing")
            comparison = (likelihood_nll, best_censored_nll, joint_brier, best_joint_brier, "min", "min")
            validation_huber = validation_mse_raw_r = validation_mae = None
        elif selection_rule == "categorical_cross_entropy_then_event_brier":
            if not validation_joint_metrics:
                raise ValueError("categorical validation proper-scoring evidence missing")
            joint_ce = float(validation_joint_metrics["cross_entropy"])
            joint_brier = float(validation_joint_metrics["joint_event_brier"])
            if not math.isfinite(joint_ce) or not math.isfinite(joint_brier):
                raise ValueError("categorical validation proper scoring metrics non-finite")
            comparison = (joint_ce, best_joint_ce, joint_brier, best_joint_brier, "min", "min")
            validation_huber = None
            validation_mse_raw_r = None
            validation_mae = None
        elif selection_rule == "regression_loss_then_spearman":
            regression = dict(validation_metrics.get("raw_r_regression") or {})
            validation_huber = regression.get("huber_loss_raw_r")
            validation_mse_raw_r = regression.get("mse_raw_r")
            validation_mae = regression.get("mae_raw_r")
            if validation_mse_raw_r is None or not math.isfinite(float(validation_mse_raw_r)):
                raise ValueError("direct R validation MSE不可用")
            if validation_mae is None or not math.isfinite(float(validation_mae)):
                raise ValueError("direct R validation MAE不可用")
            if raw_r_loss_name == "huber_raw_r":
                if validation_huber is None or not math.isfinite(float(validation_huber)):
                    raise ValueError("direct R validation Huber loss不可用")
                primary_metric = float(validation_huber)
                best_primary_metric = best_validation_huber
            elif raw_r_loss_name == "mse_raw_r":
                primary_metric = float(validation_mse_raw_r)
                best_primary_metric = best_validation_mse_raw_r
            else:
                raise ValueError(f"不支援的direct R epoch-selection loss: {raw_r_loss_name!r}")
            comparison = (primary_metric, best_primary_metric, float(daily_spearman), best_daily_spearman, "min", "max")
        else:
            validation_huber = None
            validation_mse_raw_r = None
            validation_mae = None
            if selection_rule == "hmhs_pair_then_pr_auc":
                hmhs_pair = validation_direct_hmhs_metrics.get("pairwise_concordance")
                hmhs_ap = validation_direct_hmhs_metrics.get("global_average_precision")
                if hmhs_pair is None or not math.isfinite(float(hmhs_pair)):
                    raise ValueError("Direct HM/HS validation Pair concordance不可用")
                if hmhs_ap is None or not math.isfinite(float(hmhs_ap)):
                    raise ValueError("Direct HM/HS validation PR-AUC不可用")
                comparison = (float(hmhs_pair), best_hmhs_pairwise_concordance, float(hmhs_ap), best_hmhs_global_average_precision, "max", "max")
            elif selection_rule == "pareto_daily_then_global":
                pareto_daily = float(
                    validation_pareto_metrics["mean_daily_pareto_pair_concordance"]
                )
                pareto_global = float(
                    validation_pareto_metrics["global_pareto_pair_concordance"]
                )
                comparison = (pareto_daily, best_pareto_concordance, pareto_global, best_global_pareto_concordance, "max", "max")
            elif selection_rule == "daily_spearman_then_percentile_mse":
                comparison = (float(daily_spearman), best_daily_spearman, validation_mse, best_validation_mse, "max", "min")
            else:
                raise ValueError(f"不支援的epoch selection capability: {selection_rule!r}")

        improved = _epoch_metric_improved(
            primary=comparison[0],
            best_primary=comparison[1],
            secondary=comparison[2],
            best_secondary=comparison[3],
            primary_direction=comparison[4],
            secondary_direction=comparison[5],
            min_delta=float(args.early_stopping_min_delta),
        )

        if improved:
            best_epoch = int(epoch)
            best_daily_spearman = float(daily_spearman)
            if primary_daily_spearman is not None and math.isfinite(float(primary_daily_spearman)):
                best_primary_mfe_daily_spearman = float(primary_daily_spearman)
            best_validation_mse = validation_mse
            if validation_joint_metrics is not None:
                best_joint_ce = float(validation_joint_metrics["cross_entropy"])
                best_joint_brier = float(validation_joint_metrics["joint_event_brier"])
                if training_policy.censored_likelihood is not None:
                    best_censored_nll = float(validation_joint_metrics["censored_nll"])
            if validation_direct_hmhs_metrics is not None:
                best_hmhs_pairwise_concordance = float(
                    validation_direct_hmhs_metrics["pairwise_concordance"]
                )
                best_hmhs_global_average_precision = float(
                    validation_direct_hmhs_metrics["global_average_precision"]
                )
            if validation_pareto_metrics is not None:
                best_pareto_concordance = float(
                    validation_pareto_metrics["mean_daily_pareto_pair_concordance"]
                )
                best_global_pareto_concordance = float(
                    validation_pareto_metrics["global_pareto_pair_concordance"]
                )
            if validation_mse_raw_r is not None:
                best_validation_mse_raw_r = float(validation_mse_raw_r)
                best_validation_mae = float(validation_mae)
            if validation_huber is not None:
                best_validation_huber = float(validation_huber)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        elapsed = time.perf_counter() - started
        history.append({
            "epoch": int(epoch),
            "batch_loss": float(batch_loss),
            **({"joint_training": model._joint_last_epoch} if hasattr(model, "_joint_last_epoch") else {}),
            "inner_train_metrics": train_metrics,
            "inner_validation_metrics": validation_metrics,
            "inner_validation_conditional_mfe_safety_metrics": validation_conditional_metrics,
            "inner_validation_reverse_conditional_mfe_metrics": validation_reverse_conditional_metrics,
            "inner_validation_safety_raw_mfe_metrics": validation_safety_raw_mfe_metrics,
            "inner_validation_hs_conditional_mfe_metrics": validation_hs_conditional_mfe_metrics,
            "inner_validation_hs_priority_mfe_metrics": validation_hs_priority_mfe_metrics,
            "inner_validation_safety_raw_mfe_hmhs_metrics": validation_safety_raw_mfe_hmhs_metrics,
            "inner_validation_safety_raw_mfe_joint_min_metrics": validation_safety_raw_mfe_joint_min_metrics,
            "inner_validation_direct_hmhs_metrics": validation_direct_hmhs_metrics,
            "inner_validation_pareto_metrics": validation_pareto_metrics,
            "inner_validation_joint_quadrant_metrics": validation_joint_metrics,
            **({"inner_validation_distribution_metrics": validation_evaluation["distribution_metrics"]}
               if validation_evaluation.get("distribution_metrics") is not None else {}),
            "validation_metric_detail": (
                "selection_only"
                if validation_used_selection_only_metrics
                else "full_diagnostics"
            ),
            "elapsed_sec": round(float(elapsed), 3),
            "is_best_epoch": bool(improved),
        })
        if not compact_console:
            marker = " ★新最佳" if improved else ""
            if training_policy.censored_likelihood is not None and hasattr(training_policy.censored_likelihood, "diagnostics"):
                print(f"  Epoch {epoch:>3}/{int(args.epochs)} | Train joint NLL {batch_loss:.6f} "
                      f"| Val daily Spearman {float(daily_spearman):.6f} | {elapsed:.1f}s{marker}")
            elif training_policy.censored_likelihood is not None:
                print(f"  Epoch {epoch:>3}/{int(args.epochs)} | Train censored NLL {batch_loss:.6f} "
                      f"| Val NLL {float(validation_joint_metrics['censored_nll']):.6f} "
                      f"| Natural-event CE {float(validation_joint_metrics['cross_entropy']):.6f} "
                      f"| {elapsed:.1f}s{marker}")
            elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train {int(training_policy.categorical_class_count)}-class CE {batch_loss:.6f} "
                    f"| Val CE {float(validation_joint_metrics['cross_entropy']):.6f} "
                    f"| Val Event Brier {float(validation_joint_metrics['joint_event_brier']):.6f} "
                    f"| Val MFE rho {float(daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R:
                if raw_r_loss_name == "huber_raw_r":
                    loss_text = f"Train Huber {batch_loss:.6f} | Val Huber {float(validation_huber):.6f}"
                else:
                    loss_text = f"Train MSE {batch_loss:.6f} | Val MSE {float(validation_mse_raw_r):.6f}"
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | {loss_text} | Val MAE {float(validation_mae):.4f}R "
                    f"| Val Daily Spearman {float(daily_spearman):.4f} | {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val Conditional rho {float(daily_spearman):.4f} "
                    f"| Val MFE rho {float(primary_daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val HM/HS Pair {float(validation_direct_hmhs_metrics['pairwise_concordance']):.4f} "
                    f"| Val PR-AUC {float(validation_direct_hmhs_metrics['global_average_precision']):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN:
                if validation_used_selection_only_metrics:
                    print(
                        f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                        f"| Val Raw-MFE rho {float(daily_spearman):.4f} "
                        f"| PIT selection-only metrics | {elapsed:.1f}s{marker}"
                    )
                else:
                    joint = dict(validation_safety_raw_mfe_joint_min_metrics.get("joint_min") or {})
                    print(
                        f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                        f"| Val Raw-MFE rho {float(daily_spearman):.4f} "
                        f"| Val Safety rho {float(primary_daily_spearman):.4f} "
                        f"| Val Joint-Min rho {float(joint.get('mean_daily_spearman') or 0.0):.4f} "
                        f"| Val Joint-Min Pair {float(joint.get('pairwise_concordance') or 0.0):.4f} "
                        f"| {elapsed:.1f}s{marker}"
                    )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS:
                joint = dict(validation_safety_raw_mfe_hmhs_metrics.get("joint_hmhs") or {})
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val Raw-MFE rho {float(daily_spearman):.4f} "
                    f"| Val Safety rho {float(primary_daily_spearman):.4f} "
                    f"| Val HM/HS Pair {float(joint.get('pairwise_concordance') or 0.0):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE:
                gate = dict(validation_hs_conditional_mfe_metrics.get("lexicographic_model_gate") or {})
                if training_policy.primary_supervision_mode in {
                    CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
                    CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS,
                }:
                    qualification = dict(validation_hs_conditional_mfe_metrics.get("hs_qualification") or {})
                    qualification_text = (
                        f"Val HS-Qual Pair {float(qualification.get('pairwise_concordance') or 0.0):.4f}"
                    )
                else:
                    qualification_text = f"Val Safety rho {float(primary_daily_spearman):.4f}"
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val HS-MFE rho {float(daily_spearman):.4f} "
                    f"| {qualification_text} "
                    f"| Pred-HS TopK HM/HS {float(gate.get('selected_hmhs_pct') or 0.0):.2f}% "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE:
                hs_only = dict(validation_hs_priority_mfe_metrics.get("conditional_mfe_true_hs") or {})
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val HS-Priority rho {float(daily_spearman):.4f} "
                    f"| Val HS-only MFE rho {float(hs_only.get('mean_daily_spearman') or 0.0):.4f} "
                    f"| Val Safety rho {float(primary_daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val Raw-MFE rho {float(daily_spearman):.4f} "
                    f"| Val Safety rho {float(primary_daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val Conditional-MFE rho {float(daily_spearman):.4f} "
                    f"| Val Safety rho {float(primary_daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val Pareto {float(validation_pareto_metrics['mean_daily_pareto_pair_concordance']):.4f} "
                    f"| Val Economic rho {float(daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            elif bool(evaluate_train_metrics):
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} | Train MSE {train_metrics['mse_vs_daily_percentile']:.6f} "
                    f"| Val MSE {validation_mse:.6f} | Val Daily Spearman {float(daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
            else:
                print(
                    f"  Epoch {epoch:>3}/{int(args.epochs)} | Train Loss {batch_loss:.6f} "
                    f"| Val MSE {validation_mse:.6f} | Val Daily Spearman {float(daily_spearman):.4f} "
                    f"| {elapsed:.1f}s{marker}"
                )
        if int(args.early_stopping_patience) > 0 and epochs_without_improvement >= int(args.early_stopping_patience):
            break
    if best_epoch < 1:
        raise ValueError("continuous model無法選出best epoch")
    result = {
        "best_epoch": int(best_epoch),
        **({"best_validation_censored_nll": float(best_censored_nll)}
           if training_policy.censored_likelihood is not None and not hasattr(training_policy.censored_likelihood, "diagnostics") else {}),
        "best_validation_mean_daily_spearman": float(best_daily_spearman),
        "best_validation_conditional_safety_mean_daily_spearman": (
            float(best_daily_spearman)
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY
            else None
        ),
        "best_validation_conditional_mfe_mean_daily_spearman": (
            float(best_daily_spearman)
            if target_builder in {
                CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE,
            }
            else None
        ),
        "best_validation_hs_conditional_mfe_mean_daily_spearman": (
            float(best_daily_spearman)
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE
            else None
        ),
        "best_validation_hs_priority_mfe_mean_daily_spearman": (
            float(best_daily_spearman)
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE
            else None
        ),
        "best_validation_direct_hmhs_pairwise_concordance": (
            float(best_hmhs_pairwise_concordance)
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS
            and math.isfinite(best_hmhs_pairwise_concordance)
            else None
        ),
        "best_validation_direct_hmhs_global_average_precision": (
            float(best_hmhs_global_average_precision)
            if target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS
            and math.isfinite(best_hmhs_global_average_precision)
            else None
        ),
        "best_validation_raw_mfe_mean_daily_spearman": (
            float(best_daily_spearman)
            if target_builder in {
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN,
            }
            else None
        ),
        "best_validation_raw_safety_mean_daily_spearman": (
            float(best_primary_mfe_daily_spearman)
            if target_builder in {
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS,
                CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN,
            }
            and math.isfinite(best_primary_mfe_daily_spearman)
            else None
        ),
        "best_validation_primary_mfe_mean_daily_spearman": (
            None
            if not math.isfinite(best_primary_mfe_daily_spearman)
            else float(best_primary_mfe_daily_spearman)
        ),
        "best_validation_mean_daily_pareto_pair_concordance": (
            None if not math.isfinite(best_pareto_concordance) else float(best_pareto_concordance)
        ),
        "best_validation_global_pareto_pair_concordance": (
            None if not math.isfinite(best_global_pareto_concordance) else float(best_global_pareto_concordance)
        ),
        "best_validation_mse": float(best_validation_mse),
        "best_validation_joint_cross_entropy": (
            None if not math.isfinite(best_joint_ce) else float(best_joint_ce)
        ),
        "best_validation_joint_event_brier": (
            None if not math.isfinite(best_joint_brier) else float(best_joint_brier)
        ),
        "selection_metrics_only": bool(selection_metrics_only),
        "best_validation_huber_raw_r": (
            None if not math.isfinite(best_validation_huber) else float(best_validation_huber)
        ),
        "best_validation_mse_raw_r": (
            None if not math.isfinite(best_validation_mse_raw_r) else float(best_validation_mse_raw_r)
        ),
        "best_validation_mae_raw_r": (
            None if not math.isfinite(best_validation_mae) else float(best_validation_mae)
        ),
        "completed_epochs": int(len(history)),
        "history": history,
    }
    return result


def fit_final(
    torch,
    feature_bank: np.ndarray,
    group_context: np.ndarray,
    raw_target: np.ndarray,
    group_table: pd.DataFrame,
    final_ids: np.ndarray,
    *,
    epochs: int,
    args,
    plan,
    phase_label: str = "完整Selection重訓",
    progress_callback=None,
    epoch_selection: dict | None = None,
    fit_cutoff: str,
):
    profile = get_breakout_quality_experiment_profile(args.experiment_profile)
    research_spec = get_continuous_ranker_research_spec(str(args.experiment_profile))
    execution_recipe = get_continuous_ranker_execution_recipe(str(args.experiment_profile))
    training_policy = execution_recipe.training_policy
    loss_handler = str(training_policy.loss_handler)
    final_supervision = build_phase_supervision(
        group_table, raw_target, source_ids=final_ids, consumer_ids=final_ids,
        cutoff=fit_cutoff, phase="final_refit", target_id=profile.continuous_target_id,
        target_contract=execution_recipe.target_policy.as_target_calculation_payload(),
    )
    training_target = final_supervision.training_target if final_supervision.training_target is not None else _training_target_for_profile(
        profile, final_supervision.raw_target, final_supervision.percentile_target,
        group_table, fit_ids=final_supervision.source_ids,
    )
    adaptive_horizon_target_provider = _adaptive_horizon_target_provider(
        loss_handler=loss_handler,
        profile=profile,
        feature_bank=feature_bank,
        group_table=group_table,
        training_target=training_target,
        fit_ids=final_ids,
    )
    raw_r_loss_name, raw_r_delta = _raw_r_loss_options(profile, training_policy)
    model, optimizer, grad_scaler, _ = _initialize_ranker_fitting_stage(
        torch,
        feature_bank,
        group_context,
        final_ids,
        group_table,
        profile=profile,
        args=args,
        plan=plan,
        stage="full_selection_final_refit",
    )
    if training_policy.censored_likelihood is not None and hasattr(training_policy.censored_likelihood, "prepare_stage"):
        training_policy.censored_likelihood.prepare_stage(torch, model, final_supervision)
    from services.breakout_quality.alternating_tasks import prepare_alternating_stage
    prepare_alternating_stage(
        model, group_table, final_ids, recipe=execution_recipe, cutoff=fit_cutoff,
        seed=int(args.seed), stage="final_refit",
    )
    history: list[dict[str, Any]] = []
    compact_console = compact_console_enabled()
    if not compact_console:
        print(f"\n{str(phase_label)}（{int(epochs)} Epoch）")
    for epoch in range(1, int(epochs) + 1):
        _emit_epoch_progress_marker("refit", epoch, int(epochs))
        if progress_callback is not None:
            progress_callback("refit", int(epoch), int(epochs))
        started = time.perf_counter()
        loss = _train_ranker_fitting_epoch(
            torch,
            model,
            optimizer,
            feature_bank,
            group_context,
            final_ids,
            training_target,
            group_table["date"],
            profile=profile,
            execution_recipe=execution_recipe,
            args=args,
            plan=plan,
            grad_scaler=grad_scaler,
            epoch=epoch,
            raw_r_loss_name=raw_r_loss_name,
            raw_r_delta=raw_r_delta,
            adaptive_horizon_target_provider=adaptive_horizon_target_provider,
        )
        elapsed = time.perf_counter() - started
        history.append({"epoch": int(epoch), "batch_loss": float(loss), "elapsed_sec": round(float(elapsed), 3),
                        **({"joint_training": model._joint_last_epoch} if hasattr(model, "_joint_last_epoch") else {})})
        if not compact_console:
            print(f"  Epoch {epoch:>3}/{int(epochs)} | Batch Loss {loss:.6f} | {elapsed:.1f}s")
    return model.eval(), history


# Legacy private-name compatibility. Production modules must use the public
# ranker training API; these aliases remain only for historical tests/audits.
_training_semantics = training_semantics
_training_output_paths = resolve_training_output_paths
_spearman = calculate_spearman
_daily_rank_metrics = daily_rank_metrics
_daily_top_k_metrics = daily_top_k_metrics
_split_metrics = split_metrics
_predict_scores = predict_scores
_select_epoch = select_epoch
_fit_final = fit_final


def _trade_metric_block(valid: pd.DataFrame) -> dict[str, Any]:
    if valid.empty:
        return {"matched_trade_count": 0}
    ordered_score = valid.sort_values("model_score", kind="mergesort")
    score_count = max(1, int(math.ceil(len(ordered_score) * 0.10)))
    ordered_target = valid.sort_values("target_raw_r", kind="mergesort")
    target_count = max(1, int(math.ceil(len(ordered_target) * 0.10)))
    scores = valid["model_score"].to_numpy(dtype=np.float64)
    targets = valid["target_raw_r"].to_numpy(dtype=np.float64)
    r_values = valid["r_multiple"].to_numpy(dtype=np.float64)
    large = r_values >= 2.0
    median_score = float(np.median(scores))
    median_target = float(np.median(targets))
    return {
        "matched_trade_count": int(len(valid)),
        "spearman_model_score_vs_r_multiple": calculate_spearman(scores, r_values),
        "spearman_model_score_vs_target": calculate_spearman(scores, targets),
        "spearman_target_vs_r_multiple": calculate_spearman(targets, r_values),
        "top_model_score_decile_average_r": float(ordered_score.tail(score_count)["r_multiple"].mean()),
        "bottom_model_score_decile_average_r": float(ordered_score.head(score_count)["r_multiple"].mean()),
        "top_target_decile_average_r": float(ordered_target.tail(target_count)["r_multiple"].mean()),
        "bottom_target_decile_average_r": float(ordered_target.head(target_count)["r_multiple"].mean()),
        "large_winner_count_r_ge_2": int(large.sum()),
        "large_winner_top_half_score_retention": (
            float((scores[large] >= median_score).mean()) if bool(large.any()) else None
        ),
        "large_winner_top_half_target_retention": (
            float((targets[large] >= median_target).mean()) if bool(large.any()) else None
        ),
    }


def _trade_alignment_metrics(score_frame: pd.DataFrame, target_dir: Path) -> dict[str, Any]:
    path = target_dir / TARGET_TRADE_MATCHES_CSV_FILENAME
    if not path.is_file():
        display_path = project_relative_display_path(path, project_root=PROJECT_ROOT)
        return {
            "available": False,
            "reason": f"not found: {display_path}",
            "path": str(path),
        }
    trades = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted({"ticker", "target_date", "r_multiple"} - set(trades.columns))
    if missing:
        return {"available": False, "reason": f"trade matches missing columns: {missing}", "path": str(path)}
    lookup = score_frame[["ticker", "date", "label", "target_raw_r", "model_score"]].copy()
    lookup["ticker"] = lookup["ticker"].astype(str)
    lookup["target_date"] = pd.to_datetime(lookup["date"], errors="raise").dt.strftime("%Y-%m-%d")
    lookup = lookup.drop(columns=["date"])
    matched = trades.copy()
    # 11A trade-match files already contain the original target_raw_r.  The
    # ranker must evaluate the target version selected by its own profile, so
    # remove overlapping research columns before joining the score lookup.
    matched = matched.drop(
        columns=["label", "target_raw_r", "model_score"],
        errors="ignore",
    )
    matched["ticker"] = matched["ticker"].astype(str)
    matched["target_date"] = matched["target_date"].astype(str)
    matched["r_multiple"] = pd.to_numeric(matched["r_multiple"], errors="coerce")
    matched = matched.merge(lookup, how="left", on=["ticker", "target_date"], validate="many_to_one")
    valid = matched[
        np.isfinite(matched["r_multiple"])
        & np.isfinite(matched["model_score"])
        & np.isfinite(matched["target_raw_r"])
        & matched["label"].isin([LABEL_REJECT, LABEL_PASS])
    ].copy()
    result = {
        "available": True,
        "path": str(path),
        "trade_count": int(len(matched)),
        "coverage_rate": float(len(valid) / len(matched)) if len(matched) else None,
        **_trade_metric_block(valid),
        "label_conditional": {},
    }
    for label_name, label_value in (("PASS", LABEL_PASS), ("REJECT", LABEL_REJECT)):
        result["label_conditional"][label_name] = _trade_metric_block(
            valid[valid["label"] == label_value].copy()
        )
    return result


def _render_markdown(payload: dict[str, Any]) -> str:
    def fmt(value, digits=4):
        return "-" if value is None else f"{float(value):.{digits}f}"

    def fmt_pct(value, digits=2):
        return "-" if value is None else f"{float(value) * 100.0:.{digits}f}%"

    phase = payload["phase"]
    scope = payload["training"]["training_label_scope"]
    lines = [
        f"# {payload['experiment']}",
        "",
        f"- Profile：`{payload['experiment_profile']}`",
        f"- Architecture：`{payload['model_architecture']}`",
        f"- Objective：{payload['training']['objective_description']}；score為softmax PASS probability。",
        f"- Training label scope：`{scope}`。",
        "- Runtime：research-only；不得匯出forward-OOS runtime scores。",
        f"- Selected epoch：`{payload['training']['selected_epoch']}`",
        f"- Epoch-selection Validation Mean Daily Spearman：`{fmt((payload['training'].get('epoch_selection') or {}).get('best_validation_mean_daily_spearman'))}`",
        "- 下列 split metrics 均為完整 Selection refit checkpoint 建立後的描述性評估；原 Validation rows 已納入完整 Selection 重訓，不再具有選模 Validation 身分。",
        "",
        f"## 1. 完整 Selection 重訓後 split metrics（{scope}）",
        "",
        "| Split | Groups | MSE | Global Spearman | Mean Daily Spearman | Pair Concordance | Top10 Target | Bottom10 Target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("inner_train", "validation", "selection", "oos"):
        row = payload["split_metrics"][name]
        lines.append(
            f"| {name} | {int(row['group_count']):,} | {fmt(row['mse_vs_daily_percentile'], 6)} "
            f"| {fmt(row['global_spearman_vs_raw_target'])} | {fmt(row['mean_daily_spearman'])} "
            f"| {fmt(row['pairwise_concordance'])} | {fmt(row['top_score_decile_raw_target_mean'])} "
            f"| {fmt(row['bottom_score_decile_raw_target_mean'])} |"
        )

    sample_top_k = dict((payload["split_metrics"].get("oos") or {}).get("top_k_quality") or {})
    top_k = int(sample_top_k.get("top_k") or BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_TOP_K)
    boundary_width = int(
        sample_top_k.get("boundary_width") or BREAKOUT_QUALITY_CONTINUOUS_RANKER_REPORT_BOUNDARY_WIDTH
    )
    lines.extend([
        "",
        f"## 2. Top-K / K-boundary quality（K={top_k}, boundary width={boundary_width}）",
        "",
        "| Split | Competition days | NDCG@K | Top-K Target | Candidate Target | Lift | Oracle overlap | Boundary days | Boundary concordance | Boundary gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in ("inner_train", "validation", "selection", "oos"):
        quality = dict((payload["split_metrics"][name] or {}).get("top_k_quality") or {})
        lines.append(
            f"| {name} | {int(quality.get('top_k_date_count', 0) or 0):,} "
            f"| {fmt(quality.get('ndcg_at_k'))} | {fmt(quality.get('top_k_raw_target_mean'))} "
            f"| {fmt(quality.get('candidate_raw_target_mean'))} | {fmt(quality.get('top_k_raw_target_lift'))} "
            f"| {fmt_pct(quality.get('oracle_top_k_overlap'))} "
            f"| {int(quality.get('boundary_date_count', 0) or 0):,} "
            f"| {fmt_pct(quality.get('boundary_concordance'))} "
            f"| {fmt(quality.get('boundary_raw_target_gap'))} |"
        )
    lines.extend([
        "",
        "- Top-K主指標只統計candidate_count > K的competition days；candidate_count <= K時排序不會改變入選集合，因此排除以避免NDCG／Oracle overlap結構性偏高。",
        "- NDCG@K 使用同日 percentile target 作 relevance；其餘 Top-K／boundary 經濟指標使用 raw strategy-aligned R。",
        "- Top-K 與 K-boundary 採 equal-date weighting；K-boundary 比較 score 排名 K 內側與 K 外側各 boundary width 名。",
    ])

    next_section = 3
    if scope == TRAINING_LABEL_SCOPE_PASS_ONLY:
        lines.extend([
            "",
            f"## {next_section}. All-label diagnostic metrics",
            "",
            "| Split | Groups | Score↔Target | Mean Daily Spearman | Binary PR-AUC | P@50% | P@60% | P@70% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name in ("inner_train", "validation", "selection", "oos"):
            row = payload["all_group_split_metrics"][name]
            lines.append(
                f"| {name} | {int(row['group_count']):,} | {fmt(row['global_spearman_vs_raw_target'])} "
                f"| {fmt(row['mean_daily_spearman'])} | {fmt(row['binary_pr_auc'])} "
                f"| {fmt(row['p_at_50pct'])} | {fmt(row['p_at_60pct'])} | {fmt(row['p_at_70pct'])} |"
            )
        next_section += 1

    lines.extend(["", f"## {next_section}. Actual Round-trip R", ""])
    trade = payload.get("trade_alignment") or {}
    if trade.get("available"):
        coverage_rate = trade.get("coverage_rate")
        coverage_percent = None if coverage_rate is None else float(coverage_rate) * 100.0
        lines.extend([
            f"- 配對：`{trade.get('matched_trade_count')}` / `{trade.get('trade_count')}`；coverage `{fmt(coverage_percent, 2)}%`。",
            f"- Overall Score↔R：`{fmt(trade.get('spearman_model_score_vs_r_multiple'))}`；Score↔Target：`{fmt(trade.get('spearman_model_score_vs_target'))}`；Target↔R：`{fmt(trade.get('spearman_target_vs_r_multiple'))}`。",
            f"- Overall Score top／bottom decile平均R：`{fmt(trade.get('top_model_score_decile_average_r'))}`／`{fmt(trade.get('bottom_model_score_decile_average_r'))}`。",
        ])
        conditional = trade.get("label_conditional") or {}
        lines.extend([
            "",
            "| Label | Rows | Score↔Target | Score↔R | Target↔R | Score Top10 R | Score Bottom10 R |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label_name in ("PASS", "REJECT"):
            row = conditional.get(label_name) or {}
            lines.append(
                f"| {label_name} | {int(row.get('matched_trade_count', 0)):,} "
                f"| {fmt(row.get('spearman_model_score_vs_target'))} "
                f"| {fmt(row.get('spearman_model_score_vs_r_multiple'))} "
                f"| {fmt(row.get('spearman_target_vs_r_multiple'))} "
                f"| {fmt(row.get('top_model_score_decile_average_r'))} "
                f"| {fmt(row.get('bottom_model_score_decile_average_r'))} |"
            )
    else:
        lines.append(f"- 未取得實際R診斷：`{trade.get('reason')}`。")

    next_section += 1
    lines.extend([
        "",
        f"## {next_section}. Boundary",
        "",
        "- Epoch、loss與gradient只使用Selection內Inner Train／Validation及profile指定label scope。",
        "- OOS percentile與推論只在完整Selection重訓、模型checkpoint寫入後建立。",
        "- Top-K／K-boundary只屬checkpoint後評估指標，不參與epoch選擇、loss、gradient或selector。",
        "- 本模型不設threshold、不提供runtime gate、不覆蓋9A正式模型。",
    ])
    if phase == "11G":
        lines.append("- 11G主要判定只看OOS PASS-only排序與actual PASS trades；overall／REJECT只作診斷。")
    return "\n".join(lines) + "\n"


@forward_training_publication
def run(args) -> int:
    validate_args(args)
    started = time.perf_counter()
    profile = get_breakout_quality_experiment_profile(args.experiment_profile)
    execution_recipe = get_continuous_ranker_execution_recipe(profile.name)
    training_policy = execution_recipe.training_policy
    raw_r_loss_name, raw_r_delta = _raw_r_loss_options(profile, training_policy)
    if execution_recipe.trainer_family == CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL:
        raise ValueError(
            "daily-universal ranker必須由services.breakout_quality.ranker_cli dispatch，"
            "event trainer不得直接承載daily orchestration"
        )
    contract = _profile_contract(profile)
    model_spec = get_model_spec(str(args.model_architecture))
    summary, indexed_features, context, labels, events = load_validated_dataset_bundle(
        args.filter_id,
        expected_policy=DEFAULT_LABEL_POLICY.as_manifest_payload(),
        require_current_source=not bool(args.allow_stale_source),
    )
    feature_bank = (
        np.array(indexed_features.feature_bank, dtype=np.float32, copy=True, order="C")
        if bool(args.preload_feature_bank)
        else indexed_features.feature_bank
    )
    event_group_index = np.asarray(indexed_features.event_group_index, dtype=np.int64)
    _validate_group_consistency(events)
    group_table = _group_table(events, event_group_index, labels)
    group_count = int(len(group_table))
    representative_rows = group_table["event_row"].to_numpy(dtype=np.int64)
    # AI: Forward uses the same complete-target maturity evidence as the PIT
    # loader; event grouping must not discard it before phase supervision.
    group_table["label_eval_end_date"] = pd.to_datetime(
        events.iloc[representative_rows]["label_eval_end_date"], errors="raise"
    ).dt.normalize().to_numpy()
    group_context = np.asarray(context[representative_rows], dtype=np.float32)
    if bool(args.preload_feature_bank):
        group_context = np.array(group_context, dtype=np.float32, copy=True, order="C")
    validate_model_sequence_length(model_spec, int(feature_bank.shape[1]))

    target_manifest, raw_target, target_valid = load_validated_continuous_target_arrays(
        PROJECT_ROOT,
        args.filter_id,
        target_id=str(profile.continuous_target_id),
        expected_group_count=group_count,
        expected_dataset_policy=summary.get("policy"),
        expected_dataset_artifacts=summary.get("dataset_artifacts"),
    )
    percentile_target = np.full(raw_target.shape, np.nan, dtype=np.float32)

    outer_policy = resolve_breakout_quality_outer_policy(
        PROJECT_ROOT,
        source_data_end_date=source_data_end(summary, events),
    )
    (
        split_assignments,
        inner_train_rows,
        validation_rows,
        selection_rows,
        oos_rows,
        split_report,
    ) = build_selection_oos_split_assignments(
        events,
        labels,
        outer_policy=outer_policy,
        use_inner_validation=True,
        inner_validation_months=int(args.inner_validation_months),
        early_stopping_enabled=bool(int(args.early_stopping_patience) > 0),
    )
    all_split_ids = {
        "inner_train": _group_ids_from_event_rows(event_group_index, inner_train_rows, target_valid),
        "validation": _group_ids_from_event_rows(event_group_index, validation_rows, target_valid),
        "selection": _group_ids_from_event_rows(event_group_index, selection_rows, target_valid),
        "oos": _group_ids_from_event_rows(event_group_index, oos_rows, target_valid),
    }
    forward_score_ids = resolve_forward_oos_score_group_ids(
        SimpleNamespace(group_table=group_table, outer_policy=outer_policy)
    )
    scoped_split_ids = {
        name: _scope_group_ids(
            ids,
            group_table,
            label_scope=profile.training_label_scope,
        )
        for name, ids in all_split_ids.items()
    }
    for name, ids in all_split_ids.items():
        if len(ids) < 20:
            raise ValueError(f"continuous ranker {name}有效group不足: {len(ids)}")
    for name, ids in scoped_split_ids.items():
        if len(ids) < 20:
            raise ValueError(
                f"continuous ranker {name}在{profile.training_label_scope} scope有效group不足: {len(ids)}"
            )

    selection_target_mask = np.zeros(raw_target.shape, dtype=bool)
    selection_target_mask[scoped_split_ids["selection"]] = True
    selection_percentiles = build_daily_percentile_targets(
        raw_target,
        selection_target_mask,
        group_table["date"],
    )
    percentile_target[scoped_split_ids["selection"]] = selection_percentiles[
        scoped_split_ids["selection"]
    ]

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
    print(
        f"torch=device={plan.device_type}, mixed_precision={plan.mixed_precision_enabled}, "
        f"dtype={plan.autocast_dtype_name}, deterministic={plan.deterministic_algorithms}, tf32={plan.allow_tf32}"
    )
    print(
        f"profile={profile.name} target={profile.continuous_target_id} "
        f"training_label_scope={profile.training_label_scope}"
    )

    epoch_selection = select_epoch(
        torch,
        feature_bank,
        group_context,
        group_table,
        raw_target,
        scoped_split_ids["inner_train"],
        scoped_split_ids["validation"],
        args=args,
        plan=plan,
        inner_cutoff=str(split_report["inner_validation_start_date"]),
        fit_cutoff=str(outer_policy["oos_start_date"]),
    )
    selected_epoch = int(epoch_selection["best_epoch"])
    model, final_history = fit_final(
        torch,
        feature_bank,
        group_context,
        raw_target,
        group_table,
        scoped_split_ids["selection"],
        epochs=selected_epoch,
        args=args,
        plan=plan,
        fit_cutoff=str(outer_policy["oos_start_date"]),
    )

    artifact_paths, output_dir = resolve_training_output_paths(args)
    artifact_paths.model_dir.mkdir(parents=True, exist_ok=True)
    trainable_parameter_count = count_trainable_parameters(model)
    total_parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    canonical_training_semantics = training_semantics(profile)
    checkpoint_payload = {
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "feature_count": int(feature_bank.shape[2]),
            "context_count": int(group_context.shape[1]),
            "sequence_length": int(feature_bank.shape[1]),
            "model_spec": model_spec.as_manifest_payload(),
            "experiment_profile": args.experiment_profile,
            "experiment_settings": profile.as_manifest_payload(),
            "training_objective": profile.training_objective,
            "training_label_scope": profile.training_label_scope,
            "continuous_target_contract": target_manifest.get("target_contract"),
            "training_semantics": canonical_training_semantics,
            "torch_execution": plan.as_manifest_payload(),
            "trainable_parameter_count": int(trainable_parameter_count),
            "total_parameter_count": int(total_parameter_count),
        }
    torch.save(checkpoint_payload, artifact_paths.model_path)
    def validate_checkpoint(path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for field in ("experiment_profile", "experiment_settings", "training_objective",
                      "model_spec", "training_semantics", "sequence_length"):
            if saved.get(field) != checkpoint_payload.get(field):
                raise ValueError(f"Forward checkpoint publication mismatch: {field}")
        actual = saved.get("model_state_dict") or {}
        expected = checkpoint_payload["model_state_dict"]
        if actual.keys() != expected.keys() or any(
            not torch.equal(actual[key], expected[key]) for key in expected
        ):
            raise ValueError("Forward checkpoint publication tensor mismatch")
    commit_forward_fit(checkpoint_validator=validate_checkpoint)
    split_assignments.to_csv(artifact_paths.split_path, index=False, encoding="utf-8-sig")

    # OOS target transformation and model inference occur only after the frozen
    # checkpoint exists; same-date ranks never mix Selection and OOS dates.
    oos_target_mask = np.zeros(raw_target.shape, dtype=bool)
    oos_target_mask[scoped_split_ids["oos"]] = True
    oos_percentiles = build_daily_percentile_targets(
        raw_target,
        oos_target_mask,
        group_table["date"],
    )
    percentile_target[scoped_split_ids["oos"]] = oos_percentiles[
        scoped_split_ids["oos"]
    ]

    score_by_group = np.full((group_count,), np.nan, dtype=np.float32)
    all_group_split_metrics: dict[str, Any] = {}
    split_metrics_by_split: dict[str, Any] = {}
    for name, ids in all_split_ids.items():
        scores = predict_scores(
            torch,
            model,
            feature_bank,
            group_context,
            ids,
            batch_size=int(args.evaluation_batch_size),
            plan=plan,
            training_objective=profile.training_objective,
            group_dates=group_table["date"],
        )
        score_by_group[ids] = scores
        all_group_split_metrics[name] = split_metrics(
            ids,
            group_table,
            raw_target,
            percentile_target,
            scores,
            include_top_k_quality=True,
            raw_r_regression_loss_name=raw_r_loss_name,
            raw_r_huber_delta_r=raw_r_delta,
        )
        scoped_ids = scoped_split_ids[name]
        split_metrics_by_split[name] = split_metrics(
            scoped_ids,
            group_table,
            raw_target,
            percentile_target,
            score_by_group[scoped_ids],
            include_top_k_quality=True,
            raw_r_regression_loss_name=raw_r_loss_name,
            raw_r_huber_delta_r=raw_r_delta,
        )

    # Forward runtime score availability must depend only on prediction-time
    # information.  OOS metrics above intentionally remain restricted to rows
    # whose future target is complete; inference-only tail rows are scored here
    # after the frozen Selection-fit checkpoint exists.
    missing_forward_ids = forward_score_ids[~np.isfinite(score_by_group[forward_score_ids])]
    if len(missing_forward_ids):
        score_by_group[missing_forward_ids] = predict_scores(
            torch,
            model,
            feature_bank,
            group_context,
            missing_forward_ids,
            batch_size=int(args.evaluation_batch_size),
            plan=plan,
            training_objective=profile.training_objective,
            group_dates=group_table["date"],
        )

    role_by_group = np.full((group_count,), "selection_other", dtype=object)
    role_by_group[all_split_ids["inner_train"]] = "inner_train"
    role_by_group[all_split_ids["validation"]] = "validation"
    role_by_group[forward_score_ids] = "oos"
    score_frames: list[pd.DataFrame] = []
    for name in ("selection", "oos"):
        ids = all_split_ids[name] if name == "selection" else forward_score_ids
        frame = group_table.iloc[ids][["ticker", "date", "group_index", "label"]].copy()
        frame["split"] = name
        frame["selection_role"] = role_by_group[ids]
        frame["in_training_label_scope"] = np.isin(ids, scoped_split_ids[name])
        if name == "oos":
            evaluable_mask = np.isin(ids, all_split_ids["oos"])
            frame["target_raw_r"] = np.nan
            frame["target_daily_percentile"] = np.nan
            frame.loc[evaluable_mask, "target_raw_r"] = raw_target[ids[evaluable_mask]]
            frame.loc[evaluable_mask, "target_daily_percentile"] = percentile_target[
                ids[evaluable_mask]
            ]
        else:
            frame["target_raw_r"] = raw_target[ids]
            frame["target_daily_percentile"] = percentile_target[ids]
        frame["model_score"] = score_by_group[ids]
        score_frames.append(frame)
    score_frame = pd.concat(score_frames, ignore_index=True)
    if bool(score_frame["group_index"].duplicated().any()):
        raise ValueError("continuous ranker research scores每個group必須唯一")
    score_frame = score_frame.sort_values(
        ["date", "ticker", "group_index"],
        kind="mergesort",
    ).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / RANKER_SCORE_FILENAME
    report_json_path = output_dir / RANKER_REPORT_JSON_FILENAME
    report_markdown_path = output_dir / RANKER_REPORT_MARKDOWN_FILENAME
    percentile_path = output_dir / RANKER_TARGET_FILENAME
    score_frame.to_csv(score_path, index=False, encoding="utf-8-sig")
    np.save(percentile_path, percentile_target, allow_pickle=False)

    # Round-trip membership was established by the original 11A audit and is
    # independent of which continuous target version the ranker uses.
    trade_source_dir = resolve_continuous_target_dir(
        PROJECT_ROOT,
        args.filter_id,
        target_id=STRATEGY_ALIGNED_TARGET_ID,
    )
    trade_alignment = _trade_alignment_metrics(
        score_frame[score_frame["split"] == "oos"].copy(),
        trade_source_dir,
    )
    information_cutoff = str(
        pd.to_datetime(events.iloc[selection_rows]["label_eval_end_date"], errors="raise").max().date()
    )
    training_group_counts = {
        name: int(len(ids)) for name, ids in scoped_split_ids.items()
    }
    payload = {
        "schema_version": RANKER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": contract["experiment"],
        "phase": contract["phase"],
        "status": "RESULT_AVAILABLE_PENDING_REVIEW",
        "filter_id": args.filter_id,
        "model_architecture": str(args.model_architecture),
        "experiment_profile": args.experiment_profile,
        "experiment_settings": profile.as_manifest_payload(),
        "training": {
            "objective": profile.training_objective,
            "objective_description": contract["objective_description"],
            "loss": profile.loss_name,
            "model_score": (
                "predicted_r_two_logit_margin"
                if training_policy.score_transform == CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R
                else (
                    "same_date_expected_pairwise_win_fraction"
                    if training_policy.score_transform == CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN
                    else "softmax_pass_probability"
                )
            ),
            **canonical_training_semantics,
            "target": contract["target_description"],
            "training_label_scope": profile.training_label_scope,
            "training_group_counts": training_group_counts,
            "selected_epoch": selected_epoch,
            "epoch_selection_metric": profile.epoch_selection_metric,
            "epoch_selection": epoch_selection,
            "final_refit_history": final_history,
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "gradient_clip_norm": float(args.gradient_clip_norm),
            "seed": int(args.seed),
        },
        "split_report": split_report,
        "split_metrics": split_metrics_by_split,
        "all_group_split_metrics": all_group_split_metrics,
        "trade_alignment": trade_alignment,
        "target_manifest": target_manifest,
        "model_information_cutoff": information_cutoff,
        "oos_used_for_training_or_epoch_selection": False,
        "oos_evaluated_after_checkpoint_write": True,
        "score_eligibility_contract": build_score_eligibility_contract(profile),
        "forward_score_coverage": {
            "inference_eligible_groups": int(len(forward_score_ids)),
            "target_evaluable_groups": int(len(all_split_ids["oos"])),
            "future_target_required_for_score": False,
        },
        "runtime_eligibility": {
            "eligible": False,
            "scope": "research_only",
            "reason": f"{contract['phase']} is a research continuous-ranking objective pending controlled strategy deployment validation",
        },
        "artifacts": {
            "model": build_file_manifest(artifact_paths.model_path),
            "split_assignments": build_file_manifest(artifact_paths.split_path),
            "scores": build_file_manifest(score_path),
            "daily_percentile_target": build_file_manifest(percentile_path),
        },
        "torch_execution": plan.as_manifest_payload(),
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }
    write_json(report_json_path, payload)
    report_markdown_path.write_text(_render_markdown(payload), encoding="utf-8")

    manifest = {
        "artifact_contract_version": ARTIFACT_CONTRACT_VERSION,
        "research_schema_version": RANKER_SCHEMA_VERSION,
        "filter_family": FILTER_FAMILY,
        "filter_id": args.filter_id,
        "model_architecture": str(args.model_architecture),
        "experiment_profile": args.experiment_profile,
        "experiment_settings": profile.as_manifest_payload(),
        "model_spec": model_spec.as_manifest_payload(),
        "training_objective": profile.training_objective,
        "training_label_scope": profile.training_label_scope,
        "training_semantics": canonical_training_semantics,
        "continuous_target_id": profile.continuous_target_id,
        "sequence_length": int(feature_bank.shape[1]),
        "feature_columns": list(getattr(feature_bank, "manifest_feature_columns", FEATURE_COLUMNS)),
        "context_columns": list(CONTEXT_COLUMNS),
        "model_filename": DEFAULT_MODEL_FILENAME,
        "manifest_filename": DEFAULT_MANIFEST_FILENAME,
        "split_filename": DEFAULT_SPLIT_FILENAME,
        "model": build_file_manifest(artifact_paths.model_path),
        "split_assignments": build_file_manifest(artifact_paths.split_path),
        "outer_oos_policy": outer_policy,
        "split_report": split_report,
        "training_group_counts": training_group_counts,
        "selected_epoch": selected_epoch,
        "epoch_selection_source": (
            "inner_validation_pass_only_mean_daily_spearman"
            if profile.training_label_scope == TRAINING_LABEL_SCOPE_PASS_ONLY
            else "inner_validation_mean_daily_spearman"
        ),
        "model_information_cutoff": information_cutoff,
        "source_dataset": summary,
        "source_continuous_target": target_manifest,
        "trainable_parameter_count": int(trainable_parameter_count),
        "total_parameter_count": int(total_parameter_count),
        "torch_execution": plan.as_manifest_payload(),
        "oos_predictions_used_during_training": False,
        "runtime_eligibility": payload["runtime_eligibility"],
        "score_eligibility_contract": payload["score_eligibility_contract"],
        "forward_score_coverage": payload["forward_score_coverage"],
        "research_outputs": {
            "scores": build_file_manifest(score_path),
            "daily_percentile_target": build_file_manifest(percentile_path),
            "report_json": build_file_manifest(report_json_path),
            "report_markdown": build_file_manifest(report_markdown_path),
        },
    }
    write_json(artifact_paths.manifest_path, manifest)

    print("\nContinuous ranker完成")
    print(
        f"selected_epoch={selected_epoch} "
        f"epoch_selection_validation_daily_spearman={epoch_selection['best_validation_mean_daily_spearman']:.4f}"
    )
    print("checkpoint後split metrics（原Validation rows已納入完整Selection重訓；以下不再用於選模）")
    for name in ("inner_train", "validation", "selection", "oos"):
        metrics = split_metrics_by_split[name]
        print(
            f"- {name:<11} scope={profile.training_label_scope} groups={metrics['group_count']:,} "
            f"daily_spearman={metrics['mean_daily_spearman']:.4f} "
            f"global_spearman={metrics['global_spearman_vs_raw_target']:.4f}"
        )
    if trade_alignment.get("available") and trade_alignment.get("matched_trade_count", 0):
        pass_trade = (trade_alignment.get("label_conditional") or {}).get("PASS") or {}
        print(
            "- trade R: "
            f"matched={trade_alignment['matched_trade_count']}/{trade_alignment['trade_count']} "
            f"overall_spearman={trade_alignment['spearman_model_score_vs_r_multiple']:.4f} "
            f"pass_spearman={pass_trade.get('spearman_model_score_vs_r_multiple')}"
        )
    else:
        print(f"- trade R: {trade_alignment.get('reason', 'unavailable')}")
    print_artifact_paths(
        (("Continuous ranker model", published_forward_path(artifact_paths.model_path)), ("Markdown", published_forward_path(report_markdown_path))),
        project_root=PROJECT_ROOT,
    )
    return 0


def main(argv=None) -> int:
    """Compatibility event-ranker CLI; formal profile dispatch lives in ranker_cli."""
    return int(run(parse_args(argv)))


__all__ = [
    "RANKER_SCHEMA_VERSION",
    "build_daily_percentile_targets",
    "build_pareto_component_percentile_targets",
    "pareto_pair_concordance_metrics",
    "main",
    "parse_args",
    "run",
    "validate_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
