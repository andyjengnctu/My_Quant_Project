"""Public continuous-ranker training, inference, and metric API.

This module is the stable service boundary shared by event rankers, daily-universal
rankers, point-in-time folds, and multi-seed robustness.  Training implementations
remain single-sourced in ``train_continuous_ranker``; consumers must not depend on
its private helpers or inject the trainer module as an implementation object.
"""

from __future__ import annotations

from services.breakout_quality.binary_tree_training import fit_binary_tree
from services.breakout_quality.fitting_initialization import FittingInitialization

from filters.breakout_quality.safety_primary_target import build_safety_primary_targets
from filters.breakout_quality.joint_mfe_d40 import build_joint_mfe_d40_quadrants, joint_probabilistic_metrics

from services.breakout_quality.train_continuous_ranker import (
    CONDITIONAL_MFE_SAFETY_TRAINING_CONTRACT,
    LISTWISE_TRAINING_CONTRACT,
    PAIRWISE_TRAINING_CONTRACT,
    RANKER_REPORT_JSON_FILENAME,
    RANKER_REPORT_MARKDOWN_FILENAME,
    RANKER_SCHEMA_VERSION,
    RANKER_SCORE_FILENAME,
    RANKER_TARGET_FILENAME,
    build_conditional_targets,
    build_conditional_mfe_opportunity_targets_for_training,
    build_hs_conditional_mfe_targets,
    build_hs_priority_mfe_targets,
    build_daily_percentile_targets,
    build_pareto_component_percentile_targets,
    pareto_pair_concordance_metrics,
    calculate_spearman,
    daily_rank_metrics,
    daily_top_k_metrics,
    direct_hmhs_metrics,
    conditional_mfe_safety_metrics,
    safety_conditional_mfe_metrics,
    hs_conditional_mfe_metrics,
    hs_priority_mfe_metrics,
    safety_mfe_truth_geometry,
    safety_primary_metrics,
    safety_raw_mfe_metrics,
    safety_raw_mfe_hmhs_metrics,
    safety_raw_mfe_joint_min_metrics,
    fit_final,
    predict_conditional_mfe_safety_scores,
    predict_safety_conditional_mfe_scores,
    predict_safety_raw_mfe_scores,
    predict_safety_raw_mfe_hmhs_scores,
    predict_safety_raw_mfe_joint_min_scores,
    predict_scores,
    predict_dual_component_r,
    resolve_training_output_paths,
    select_epoch,
    split_metrics,
    training_semantics,
)

__all__ = [
    "fit_binary_tree",
    "FittingInitialization",
    "CONDITIONAL_MFE_SAFETY_TRAINING_CONTRACT",
    "LISTWISE_TRAINING_CONTRACT",
    "PAIRWISE_TRAINING_CONTRACT",
    "RANKER_REPORT_JSON_FILENAME",
    "RANKER_REPORT_MARKDOWN_FILENAME",
    "RANKER_SCHEMA_VERSION",
    "RANKER_SCORE_FILENAME",
    "RANKER_TARGET_FILENAME",
    "build_safety_primary_targets",
    "build_joint_mfe_d40_quadrants",
    "joint_probabilistic_metrics",
    "build_conditional_targets",
    "build_conditional_mfe_opportunity_targets_for_training",
    "build_hs_conditional_mfe_targets",
    "build_hs_priority_mfe_targets",
    "build_daily_percentile_targets",
    "build_pareto_component_percentile_targets",
    "pareto_pair_concordance_metrics",
    "calculate_spearman",
    "daily_rank_metrics",
    "daily_top_k_metrics",
    "direct_hmhs_metrics",
    "conditional_mfe_safety_metrics",
    "safety_conditional_mfe_metrics",
    "hs_conditional_mfe_metrics",
    "hs_priority_mfe_metrics",
    "safety_mfe_truth_geometry",
    "safety_primary_metrics",
    "safety_raw_mfe_metrics",
    "safety_raw_mfe_hmhs_metrics",
    "safety_raw_mfe_joint_min_metrics",
    "fit_final",
    "predict_conditional_mfe_safety_scores",
    "predict_safety_conditional_mfe_scores",
    "predict_safety_raw_mfe_scores",
    "predict_safety_raw_mfe_hmhs_scores",
    "predict_safety_raw_mfe_joint_min_scores",
    "predict_scores",
    "predict_dual_component_r",
    "resolve_training_output_paths",
    "select_epoch",
    "split_metrics",
    "training_semantics",
]
