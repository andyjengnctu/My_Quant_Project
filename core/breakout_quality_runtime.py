"""Generic continuous-ranker runtime capability contracts.

This module owns execution-only primitives used by breakout-quality consumers.
Scientific/profile declarations live in ``core.breakout_quality_registry`` while
user-adjustable selections remain in ``config.breakout_quality``.  This module is
deliberately dependency-free from both; profile resolution is composed by
``core.breakout_quality_policy`` outside this module.

Do not add MR/profile-specific branches here.  New behavior belongs in reusable
target/training/context/objective capabilities and is selected declaratively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from functools import lru_cache
from typing import Any, Callable
from core.censored_likelihood import GEOMETRIC_COMPETING_RISKS
from core.distributional_survival import LOGNORMAL_ASINH


# Continuous target identity strings are runtime contract values, not Filter implementation.
STRATEGY_ALIGNED_TARGET_ID = "strategy_aligned_opportunity_r_v1"
STRATEGY_ALIGNED_NO_TIME_TARGET_ID = "strategy_aligned_opportunity_no_time_r_v1"
from core.daily_trade_path_capabilities import (
    DAILY_MIN_P18_TRADE_PATH_KIND,
    DAILY_MIN_P18_SOURCE_ID,
    DAILY_MIN_P18_FULLCYCLE_NETPNL_TARGET_ID,
    DAILY_FULL_P20_FULLCYCLE_NETPNL_TARGET_ID,
    DAILY_FULL_P20_TRADE_PATH_KIND,
    DAILY_FULL_P20_SOURCE_ID,
    DAILY_FULL_P20_TEACHER_CONTRACT,
)

DAILY_OPPORTUNITY_NO_TIME_TARGET_ID = "daily_opportunity_no_time_r_v1"
DAILY_FULL_HORIZON_OPPORTUNITY_TARGET_ID = "daily_full_horizon_opportunity_r_v1"
DAILY_FULL_HORIZON_PURE_MFE_TARGET_ID = "daily_full_horizon_pure_mfe_r_v1"
DAILY_20BAR_FULL_HORIZON_PURE_MFE_TARGET_ID = "daily_20bar_full_horizon_pure_mfe_r_v1"
DAILY_FULL_HORIZON_MFE_MINUS_D40_TARGET_ID = "daily_full_horizon_mfe_minus_d40_r_v1"
DAILY_TERMINAL_R40_TARGET_ID = "daily_terminal_r40_v1"
DAILY_TERMINAL_MAE_GATED_T40_TARGET_ID = "daily_terminal_mae_gated_t40_v1"
DAILY_FULL_HORIZON_MAE_GATED_MFE_T40_TARGET_ID = "daily_full_horizon_mae_gated_mfe_t40_v1"
DAILY_COUNTERFACTUAL_MINTRADE40_NETR_TARGET_ID = "daily_universal_counterfactual_mintrade40_netr_v1"
DAILY_FORMAL_MINTRADE40_NETR_TARGET_ID = "daily_formal_mintrade40_netr_per_seed_v1"
DAILY_FORMAL_MINTRADE_FULLCYCLE_NETR_TARGET_ID = "daily_formal_mintrade_fullcycle_netr_per_seed_v1"
DAILY_FORMAL_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID = "daily_formal_mintrade_fullcycle_netpnl_per_seed_v1"
FULLTRADE_FULLCYCLE_NETPNL_TARGET_ID = "daily_formal_fulltrade_fullcycle_netpnl_per_seed_v1"
TRUE_DAILY_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID = "true_daily_universal_mintrade_fulltrade_netpnl_v1"
DAILY_MIN_P19_FULLCYCLE_NETPNL_TARGET_ID = "daily_universal_min_p19_fullcycle_netpnl_seed42_v1"
DAILY_FIRST_RISK_BREACH_PURE_MFE_TARGET_ID = "daily_first_risk_breach_pure_mfe_r_v1"
DAILY_FULL_HORIZON_LOW_ADVERSE_TARGET_ID = "daily_full_horizon_low_adverse_r_v1"
DAILY_FULL_HORIZON_EQUAL_RANK_MFE_LOW_ADVERSE_TARGET_ID = "daily_full_horizon_equal_rank_mfe_low_adverse_v1"

# Stable execution-capability identities live with the runtime policies that consume them.
# ``core.breakout_quality_registry`` imports these names when declaring scientific profiles;
# there must not be a reverse runtime->registry/config edge.
PREDICTED_UPSIDE_CONDITIONAL_LOW_ADVERSE_TARGET_ID = (
    "daily_predicted_upside_conditional_low_adverse_v1"
)
PREDICTED_SAFETY_CONDITIONAL_MFE_TARGET_ID = (
    "daily_predicted_safety_conditional_mfe_v1"
)
PREDICTED_SAFETY_CONTEXT_PURE_MFE_TARGET_ID = (
    "daily_predicted_safety_context_pure_mfe_r_v1"
)

TRAINING_OBJECTIVE_DAILY_PERCENTILE_REGRESSION = "daily_percentile_regression"
TRAINING_OBJECTIVE_DAILY_RAW_R_REGRESSION = "daily_raw_r_regression"
TRAINING_OBJECTIVE_DAILY_DUAL_COMPONENT_R_REGRESSION = "daily_dual_component_r_regression"
TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING = "daily_pairwise_ranking"
TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY = "daily_pairwise_probability_ranking"
TRAINING_OBJECTIVE_DAILY_PARETO_PAIRWISE_RANKING = "daily_pareto_pairwise_ranking"
TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_SAFETY_PAIRWISE_RANKING = (
    "daily_conditional_mfe_safety_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SAFETY_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_safety_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_PAIRWISE_RANKING = (
    "daily_safety_raw_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_WEIGHTED_MFE_PAIRWISE_RANKING = (
    "daily_shared_safety_weighted_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_WEIGHTED_PRIMARY_PAIRWISE_RANKING = (
    "daily_shared_safety_weighted_primary_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_safety_hs_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_CONDITIONAL_MFE_QUANTILE_AUX_RANKING = (
    "daily_shared_safety_hs_conditional_mfe_adverse_quantile_aux_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_ADAPTIVE_HORIZON_SAFETY_HS_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_adaptive_horizon_safety_hs_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_hs_qualification_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_HS_BOUNDARY_WEIGHTED_QUALIFICATION_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_hs_boundary_weighted_qualification_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_DUAL_SUPERVISED_HS_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_dual_supervised_hs_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_TOP_HS_SAFETY_CONDITIONAL_MFE_PAIRWISE_RANKING = (
    "daily_shared_top_hs_safety_conditional_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_MFE_PAIRWISE_RANKING = (
    "daily_shared_safety_hs_priority_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE_PAIRWISE_RANKING = (
    "daily_shared_safety_hs_priority_stratified_mfe_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_HMHS_PAIRWISE_RANKING = (
    "daily_safety_raw_mfe_hmhs_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_JOINT_MIN_PAIRWISE_RANKING = (
    "daily_safety_raw_mfe_joint_min_pairwise_ranking"
)
TRAINING_OBJECTIVE_DAILY_HMHS_PAIRWISE_RANKING = "daily_hmhs_pairwise_ranking"
TRAINING_OBJECTIVE_DAILY_LISTWISE_RANKING = "daily_listwise_ranking"
TRAINING_OBJECTIVE_DAILY_JOINT_MFE_D40_QUADRANT = "daily_joint_mfe_d40_quadrant_cross_entropy"
TRAINING_OBJECTIVE_DAILY_NETPNL_PAYOFF_BINARY = "daily_netpnl_payoff_weighted_binary_cross_entropy"
TRAINING_OBJECTIVE_DAILY_NETPNL_POSITIVE_BINARY = "daily_mintrade_netpnl_positive_binary_cross_entropy"
TRAINING_OBJECTIVE_DAILY_CENSORED_POSITIVE = "daily_mintrade_netpnl_competing_risks_geometric"
TRAINING_OBJECTIVE_DAILY_SCALAR_SIGN_POSITIVE_BINARY = "daily_scalar_sign_positive_binary_cross_entropy"

CONTINUOUS_RANKER_TRAINER_EVENT = "event"
CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL = "daily_universal"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR = "equal_pair_weight"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED = "target_gap_weighted_within_date"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE = "upper_tail_relevance_weighted"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG = "full_list_delta_ndcg_weighted"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_HIGH_SAFETY_MIN_DELTA_NDCG = "full_list_delta_ndcg_times_min_predicted_safety"
CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE = "pareto_dominance_equal_pair"

# Generic runtime capability primitives.  Scientific/research identity must not leak into
# execution consumers; consumers resolve these policies from ContinuousRankerExecutionRecipe.
CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE = "none"
CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE = "predicted_upside"
CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY = "predicted_safety"
CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE = "coverage"
CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT = "model_input"
CONTINUOUS_RANKER_CONTEXT_ROLE_TARGET_TRANSFORM = "target_transform"
CONTINUOUS_RANKER_CONTEXT_ROLE_PAIR_WEIGHT = "pair_weight"
CONTINUOUS_RANKER_SAFETY_SUPERVISION_ADVERSE_TO_PEAK = "adverse_to_peak"
CONTINUOUS_RANKER_SAFETY_SUPERVISION_FULL_HORIZON_MAE = "full_horizon_mae"
SUPPORTED_CONTINUOUS_RANKER_SAFETY_SUPERVISION_SOURCES = frozenset({
    CONTINUOUS_RANKER_SAFETY_SUPERVISION_ADVERSE_TO_PEAK,
    CONTINUOUS_RANKER_SAFETY_SUPERVISION_FULL_HORIZON_MAE,
})

CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE = "none"
CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY = "min_predicted_safety"
CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MFE_WINNER_PREDICTED_SAFETY = "mfe_winner_predicted_safety"
CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY = "product_predicted_safety"
CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_CONFLICT_UNSAFE_WINNER_PREDICTED_SAFETY = "conflict_unsafe_winner_predicted_safety"
CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE = "none"
CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY = "binary_boundary_proximity"
SUPPORTED_CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICIES = {
    CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE,
    CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY,
}
CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL = "all_items"
CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN = "primary_target_min"
CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET = "finite_secondary_target"
CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL = "all"
CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS = "cross"
CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE = "within_positive"
SUPPORTED_CONTINUOUS_RANKER_PAIR_PARTITION_RELATIONS = {
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS,
    CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE,
}
SUPPORTED_CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPES = (
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
    CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET,
)


@dataclass(frozen=True)
class ContinuousRankerPairWeightPolicy:
    """First-class pair-weight plugin consumed by generic training/reporting code."""

    policy_id: str
    context_source: str
    compatible_reductions: tuple[str, ...]
    multiplier: Callable[[Any, Any, Any, Any], Any] | None = None
    contract_pair_safety_weight: str | None = None
    contract_pair_weight_combination: str | None = None
    report_extension_title: str | None = None
    report_first_note: str | None = None
    report_second_note: str | None = None

    @property
    def weighted(self) -> bool:
        return self.multiplier is not None

    def apply(self, torch, target_diff, left_context, right_context):
        if self.multiplier is None:
            raise ValueError(f"pair weight policy不提供multiplier: {self.policy_id!r}")
        return self.multiplier(torch, target_diff, left_context, right_context)


def _minimum_predicted_safety_pair_weight(torch, _target_diff, left_safety, right_safety):
    return torch.minimum(left_safety, right_safety)


def _mfe_winner_predicted_safety_pair_weight(torch, target_diff, left_safety, right_safety):
    return torch.where(target_diff > 0, left_safety, right_safety)


def _product_predicted_safety_pair_weight(torch, _target_diff, left_safety, right_safety):
    return left_safety * right_safety


def _conflict_unsafe_winner_predicted_safety_pair_weight(
    torch, target_diff, left_safety, right_safety
):
    """Discount only MFE/Safety conflict pairs by the unsafe MFE winner's Safety."""

    winner_safety = torch.where(target_diff > 0, left_safety, right_safety)
    safety_diff = left_safety - right_safety
    aligned_or_tied = (target_diff * safety_diff) >= 0
    return torch.where(aligned_or_tied, torch.ones_like(winner_safety), winner_safety)


_CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_REGISTRY: dict[str, ContinuousRankerPairWeightPolicy] = {
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE: ContinuousRankerPairWeightPolicy(
        policy_id=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
        context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE,
        compatible_reductions=(),
    ),
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY: ContinuousRankerPairWeightPolicy(
        policy_id=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY,
        context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        compatible_reductions=(CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,),
        multiplier=_minimum_predicted_safety_pair_weight,
        contract_pair_safety_weight="min(predicted_safety_percentile_i,predicted_safety_percentile_j)",
        contract_pair_weight_combination="delta_ndcg_times_min_predicted_safety",
        report_extension_title="Pure-MFE × High-Safety Pair Weight",
        report_first_note=(
            "- Target/order與MR-13K相同；Predicted Safety不進network，只把MR-13K full-list "
            "ΔNDCG pair weight乘上min(S_i,S_j)。"
        ),
        report_second_note=(
            "- Actual Safety/MFE metrics只作checkpoint寫入後診斷；epoch selection仍固定Pure-MFE "
            "Validation Daily rho，無bucket/cutoff/lambda。"
        ),
    ),
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MFE_WINNER_PREDICTED_SAFETY: ContinuousRankerPairWeightPolicy(
        policy_id=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MFE_WINNER_PREDICTED_SAFETY,
        context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        compatible_reductions=(CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,),
        multiplier=_mfe_winner_predicted_safety_pair_weight,
        contract_pair_safety_weight="predicted_safety_percentile_of_higher_pure_mfe_item",
        contract_pair_weight_combination="delta_ndcg_times_mfe_winner_predicted_safety",
        report_extension_title="Pure-MFE × MFE-Winner Safety Pair Weight",
        report_first_note=(
            "- Target/order與MR-13K相同；Predicted Safety不進network，只把MR-13K full-list "
            "ΔNDCG pair weight乘上較高Pure-MFE item本身的S_winner；pair方向永不因Safety反轉。"
        ),
        report_second_note=(
            "- Actual Safety/MFE metrics只作checkpoint寫入後診斷；epoch selection仍固定Pure-MFE "
            "Validation Daily rho；無額外mean normalization、bucket/cutoff/lambda/temperature。"
        ),
    ),
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY: ContinuousRankerPairWeightPolicy(
        policy_id=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY,
        context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        compatible_reductions=(CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,),
        multiplier=_product_predicted_safety_pair_weight,
        contract_pair_safety_weight="predicted_safety_percentile_i_times_predicted_safety_percentile_j",
        contract_pair_weight_combination="delta_ndcg_times_product_predicted_safety",
        report_extension_title="Pure-MFE × Safety-Product Pair Weight",
        report_first_note=(
            "- Target/order與MR-13K相同；Predicted Safety不進network，只把MR-13K full-list "
            "ΔNDCG pair weight乘上S_i×S_j；pair weighting保持對稱，不依MFE winner方向改變。"
        ),
        report_second_note=(
            "- Actual Safety/MFE metrics只作checkpoint寫入後診斷；epoch selection仍固定Pure-MFE "
            "Validation Daily rho；無bucket/cutoff/lambda/exponent/temperature。"
        ),
    ),
    CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_CONFLICT_UNSAFE_WINNER_PREDICTED_SAFETY: ContinuousRankerPairWeightPolicy(
        policy_id=CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_CONFLICT_UNSAFE_WINNER_PREDICTED_SAFETY,
        context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        compatible_reductions=(CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,),
        multiplier=_conflict_unsafe_winner_predicted_safety_pair_weight,
        contract_pair_safety_weight=(
            "1_if_mfe_and_predicted_safety_order_agree_or_tie_else_"
            "predicted_safety_percentile_of_mfe_winner"
        ),
        contract_pair_weight_combination=(
            "delta_ndcg_times_conflict_only_unsafe_mfe_winner_predicted_safety"
        ),
        report_extension_title="Pure-MFE × Conflict-Only Unsafe-Winner Discount",
        report_first_note=(
            "- Target/order與MR-13K相同；Predicted Safety不進network。MFE與Safety ordering一致或Safety tie時保留完整MR-13K ΔNDCG；"
            "只有MFE winner較不安全的conflict pair才乘該winner的PIT-safe Safety percentile。"
        ),
        report_second_note=(
            "- Pair truth永不因Safety反轉；此cell保留aligned MFE supervision，僅削弱unsafe-winner conflict pressure；"
            "epoch selection仍固定Pure-MFE Validation Daily rho，無bucket/cutoff/lambda/exponent/temperature。"
        ),
    ),
}

SUPPORTED_CONTINUOUS_RANKER_PAIR_WEIGHT_POLICIES = tuple(
    _CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_REGISTRY
)
PREDICTED_SAFETY_CONTINUOUS_RANKER_PAIR_WEIGHT_POLICIES = tuple(
    policy_id
    for policy_id, policy in _CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_REGISTRY.items()
    if policy.context_source == CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY
)


def get_continuous_ranker_pair_weight_policy(
    policy: str | ContinuousRankerPairWeightPolicy | None,
) -> ContinuousRankerPairWeightPolicy:
    if isinstance(policy, ContinuousRankerPairWeightPolicy):
        return policy
    policy_id = CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE if policy is None else str(policy)
    try:
        return _CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_REGISTRY[policy_id]
    except KeyError as exc:
        raise ValueError(f"不支援的continuous-ranker pair weight policy: {policy_id!r}") from exc


def normalize_continuous_ranker_pair_weight_configuration(
    reduction: str | None,
    pair_weight_policy: str | ContinuousRankerPairWeightPolicy | None,
) -> tuple[str | None, ContinuousRankerPairWeightPolicy]:
    """Normalize legacy combined reduction while keeping generic consumers identity-free."""

    declared_policy = get_continuous_ranker_pair_weight_policy(pair_weight_policy)
    base_reduction = reduction
    if reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_HIGH_SAFETY_MIN_DELTA_NDCG:
        if declared_policy.policy_id not in {
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY,
        }:
            raise ValueError("legacy High-Safety min reduction不得宣告不同pair weight policy")
        declared_policy = get_continuous_ranker_pair_weight_policy(
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY
        )
        base_reduction = CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG
    if declared_policy.weighted and base_reduction not in declared_policy.compatible_reductions:
        raise ValueError(
            f"pair weight policy {declared_policy.policy_id!r}不支援reduction {base_reduction!r}"
        )
    return base_reduction, declared_policy
CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR = "scalar"
CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_PARETO_COMPONENTS = "pareto_components"
CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT = "scalar_with_context_weight"

SUPPORTED_CONTINUOUS_RANKER_PAIRWISE_REDUCTIONS = (
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_HIGH_SAFETY_MIN_DELTA_NDCG,
    CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE,
)

@dataclass(frozen=True)
class ContinuousRankerContextPolicy:
    """Execution-only context capability; no MR/profile identity is allowed here."""

    source: str = CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE
    roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        supported_sources = {
            CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE,
            CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE,
            CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        }
        supported_roles = {
            CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE,
            CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT,
            CONTINUOUS_RANKER_CONTEXT_ROLE_TARGET_TRANSFORM,
            CONTINUOUS_RANKER_CONTEXT_ROLE_PAIR_WEIGHT,
        }
        if self.source not in supported_sources:
            raise ValueError(f"不支援的continuous-ranker context source: {self.source!r}")
        unknown_roles = sorted(set(self.roles) - supported_roles)
        if unknown_roles:
            raise ValueError(f"不支援的continuous-ranker context roles: {unknown_roles}")
        if self.source == CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE and self.roles:
            raise ValueError("context source=none時不得宣告context roles")
        if self.source != CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE and CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE not in self.roles:
            raise ValueError("persistent context source必須宣告coverage role")

    def has_role(self, role: str) -> bool:
        return str(role) in self.roles


CONTINUOUS_RANKER_TARGET_MATERIALIZATION_EXTERNAL = "external_continuous_target"
CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT = "daily_component_target"
CONTINUOUS_RANKER_TARGET_MATERIALIZATION_RISK_NORMALIZED = "risk_normalized_target"
CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH = "daily_trade_path_target"
CONTINUOUS_RANKER_TARGET_POSTPROCESS_NONE = "none"
CONTINUOUS_RANKER_TARGET_POSTPROCESS_EQUAL_RANK_MFE_LOW_ADVERSE = "equal_rank_mfe_low_adverse"
CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_NONE = "none"
CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_UPSIDE_LOW_ADVERSE = (
    "predicted_upside_conditional_low_adverse"
)
CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_SAFETY_MFE = (
    "predicted_safety_conditional_mfe"
)
CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PRESERVE_PURE_MFE = "preserve_pure_mfe"

CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED = "shuffled_unique_group_batches"
CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT = "whole_date_pack_no_date_split"
CONTINUOUS_RANKER_TARGET_BUILDER_PERCENTILE = "percentile"
CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE = "scalar_pairwise"
CONTINUOUS_RANKER_TARGET_BUILDER_RAW_R = "raw_r"
CONTINUOUS_RANKER_TARGET_BUILDER_DUAL_COMPONENT_R = "dual_component_r"
CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS = "pareto_components"
CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY = "conditional_mfe_safety"
CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE = "conditional_mfe_single"
CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE = "safety_conditional_mfe"
CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE = "safety_raw_mfe"
CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_PRIMARY = "safety_primary"
CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE = "hs_conditional_mfe"
CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE = "hs_priority_mfe"
CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS = "safety_raw_mfe_hmhs"
CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN = "safety_raw_mfe_joint_min"
CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS = "direct_hmhs"
CONTINUOUS_RANKER_TARGET_BUILDER_JOINT_MFE_D40 = "joint_mfe_d40_quadrants"
CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE = "netpnl_positive_binary"
CONTINUOUS_RANKER_LOSS_HANDLER_PERCENTILE_MSE = "percentile_mse"
CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R = "raw_r_regression"
CONTINUOUS_RANKER_LOSS_HANDLER_DUAL_COMPONENT_R = "dual_component_r_regression"
CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE = "single_pairwise"
CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY = "pairwise_bernoulli_probability"
CONTINUOUS_RANKER_LOSS_HANDLER_CONDITIONAL_DUO_PAIRWISE = "conditional_duo_pairwise"
CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_DUO_PAIRWISE = "safety_mfe_duo_pairwise"
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_WEIGHTED_MFE_DUO_PAIRWISE = (
    "shared_safety_weighted_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE = (
    "shared_safety_scoped_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE = (
    "shared_adaptive_horizon_safety_scoped_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_HS_QUALIFICATION_SCOPED_MFE_DUO_PAIRWISE = (
    "shared_hs_qualification_scoped_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_DUAL_SUPERVISED_HS_SCOPED_MFE_DUO_PAIRWISE = (
    "shared_dual_supervised_hs_scoped_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_TOP_HS_SAFETY_SCOPED_MFE_DUO_PAIRWISE = (
    "shared_top_hs_safety_scoped_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_STRATIFIED_MFE_DUO_PAIRWISE = (
    "shared_safety_stratified_mfe_duo_pairwise"
)
CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_JOINT_TRI_PAIRWISE = "safety_mfe_joint_tri_pairwise"
CONTINUOUS_RANKER_LOSS_HANDLER_LISTWISE = "listwise"
CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE = "categorical_cross_entropy"
CONTINUOUS_RANKER_AUX_TARGET_NONE = "none"
CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY = "conditional_mfe_safety"
CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY = "conditional_mfe_opportunity"
CONTINUOUS_RANKER_SEMANTICS_DEFAULT = "default"
CONTINUOUS_RANKER_SEMANTICS_PAIRWISE = "pairwise"
CONTINUOUS_RANKER_SEMANTICS_LISTWISE = "listwise"
CONTINUOUS_RANKER_SEMANTICS_RAW_R = "raw_r"
CONTINUOUS_RANKER_SEMANTICS_DUAL_COMPONENT_R = "dual_component_r"
CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SAFETY = "conditional_mfe_safety"
CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SINGLE = "conditional_mfe_single"
CONTINUOUS_RANKER_SEMANTICS_SAFETY_CONDITIONAL_MFE = "safety_conditional_mfe"
CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE = "safety_raw_mfe"
CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_WEIGHTED_MFE = "shared_safety_weighted_mfe"
CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_WEIGHTED_PRIMARY = "shared_safety_weighted_primary"
CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_CONDITIONAL_MFE = "shared_safety_hs_conditional_mfe"
CONTINUOUS_RANKER_SEMANTICS_SHARED_ADAPTIVE_HORIZON_SAFETY_HS_CONDITIONAL_MFE = (
    "shared_adaptive_horizon_safety_hs_conditional_mfe"
)
CONTINUOUS_RANKER_SEMANTICS_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE = (
    "shared_hs_qualification_conditional_mfe"
)
CONTINUOUS_RANKER_SEMANTICS_SHARED_DUAL_SUPERVISED_HS_CONDITIONAL_MFE = (
    "shared_dual_supervised_hs_conditional_mfe"
)
CONTINUOUS_RANKER_SEMANTICS_SHARED_TOP_HS_SAFETY_CONDITIONAL_MFE = (
    "shared_top_hs_safety_conditional_mfe"
)
CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_MFE = "shared_safety_hs_priority_mfe"
CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE = (
    "shared_safety_hs_priority_stratified_mfe"
)
CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_HMHS = "safety_raw_mfe_hmhs"
CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_JOINT_MIN = "safety_raw_mfe_joint_min"
CONTINUOUS_RANKER_SEMANTICS_DIRECT_HMHS = "direct_hmhs"
CONTINUOUS_RANKER_SCORE_TRANSFORM_PROBABILITY = "pass_probability"
CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R = "pass_minus_reject_margin"
CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN = "same_date_expected_pairwise_win_fraction"
CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH = "mean_batch"
CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_WEIGHTED = "weighted_supervision"
CONTINUOUS_RANKER_PAIRWISE_KIND_NONE = "none"
CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR = "scalar"
CONTINUOUS_RANKER_PAIRWISE_KIND_PARETO = "pareto"
CONTINUOUS_RANKER_PRIMARY_SUPERVISION_CONTINUOUS = "continuous"
CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS = "binary_hs"
CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS = "dual_hs"
CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS = "top_hs"
CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STANDARD = "standard"
CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED = "stratified"
CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE = "single"
CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED = "equal_mean_required"
CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE = "equal_mean_available"


@dataclass(frozen=True)
class ContinuousRankerTargetPolicy:
    """Daily/external target materialization semantics, independent of experiment identity."""

    materialization_mode: str
    component_target_id: str | None = None
    postprocess: str = CONTINUOUS_RANKER_TARGET_POSTPROCESS_NONE
    context_source: str = CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE
    context_roles: tuple[str, ...] = ()
    context_transform: str = CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_NONE
    contract_kind: str = "external"
    horizon_bars: int | None = None
    sample_universe_horizon_bars: int | None = None
    # AI: Canonical FIT provenance capability; excluded from persisted recipe payloads.
    fit_target_kind: str | None = None
    fit_teacher_contract: str | None = None

    def as_target_calculation_payload(self) -> dict[str, Any]:
        """Stable numerical target identity; FIT evidence is a separate contract."""
        from dataclasses import asdict
        payload = asdict(self)
        payload.pop("fit_target_kind")
        payload.pop("fit_teacher_contract")
        return payload

    def __post_init__(self) -> None:
        if bool(self.fit_target_kind) != bool(self.fit_teacher_contract):
            raise ValueError("Trade-path FIT kind and teacher contract must be declared together")
        if self.fit_target_kind and self.materialization_mode != CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH:
            raise ValueError("Only trade-path targets may declare a FIT teacher")
        if self.horizon_bars is not None and int(self.horizon_bars) < 2:
            raise ValueError("daily target horizon_bars must be >= 2")
        if self.sample_universe_horizon_bars is not None and (
            self.horizon_bars is None
            or int(self.sample_universe_horizon_bars) < int(self.horizon_bars)
        ):
            raise ValueError("sample universe horizon must be >= target horizon")
        if self.materialization_mode not in {
            CONTINUOUS_RANKER_TARGET_MATERIALIZATION_EXTERNAL,
            CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            CONTINUOUS_RANKER_TARGET_MATERIALIZATION_RISK_NORMALIZED,
            CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
        }:
            raise ValueError(f"不支援的continuous-ranker target materialization: {self.materialization_mode!r}")
        if self.postprocess not in {
            CONTINUOUS_RANKER_TARGET_POSTPROCESS_NONE,
            CONTINUOUS_RANKER_TARGET_POSTPROCESS_EQUAL_RANK_MFE_LOW_ADVERSE,
        }:
            raise ValueError(f"不支援的continuous-ranker target postprocess: {self.postprocess!r}")
        if self.context_transform not in {
            CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_NONE,
            CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_UPSIDE_LOW_ADVERSE,
            CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_SAFETY_MFE,
            CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PRESERVE_PURE_MFE,
        }:
            raise ValueError(f"不支援的continuous-ranker target context transform: {self.context_transform!r}")
        ContinuousRankerContextPolicy(
            source=self.context_source,
            roles=self.context_roles,
        )
        if (
            self.materialization_mode == CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT
            and not str(self.component_target_id or "").strip()
        ):
            raise ValueError("daily-component target policy必須指定component_target_id")
        if (
            self.materialization_mode != CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT
            and self.component_target_id is not None
        ):
            raise ValueError("非daily-component target policy不得指定component_target_id")


# The execution-only multi-head adapter is deliberately excluded from persisted
# recipe payloads. Existing fitting/artifact identities remain unchanged.
HEAD_PAIR_WEIGHT_FROM_REQUEST = "from_request"
HEAD_TARGET_DIRECT = "target_column"
HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK = "target_with_detached_primary_safety_rank"


@dataclass(frozen=True)
class ContinuousRankerPairwiseHead:
    """One ordered supervision component of a generic multi-head RankNet loss."""

    target_column: int
    pair_weight_policy: str = HEAD_PAIR_WEIGHT_FROM_REQUEST
    target_transform: str = HEAD_TARGET_DIRECT

    def __post_init__(self) -> None:
        if self.target_column < 0:
            raise ValueError("multi-head target column必須>=0")
        if self.pair_weight_policy not in {
            HEAD_PAIR_WEIGHT_FROM_REQUEST,
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE,
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY,
        }:
            raise ValueError("multi-head pair weight policy不合法")
        if self.target_transform not in {
            HEAD_TARGET_DIRECT,
            HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK,
        }:
            raise ValueError("multi-head target transform不合法")
        if (
            self.target_transform == HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK
            and self.pair_weight_policy != CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY
        ):
            raise ValueError("detached Safety-rank target需搭配predicted-safety pair weight")


@dataclass(frozen=True)
class ContinuousRankerIndependentHeadComposition:
    """Declared model forward, target mapping and ordered pair-loss components.

    This is an execution capability, not a new scientific/profile identity.
    Head order is intentional: it preserves the existing floating-point addition
    and gradient propagation of the historical training objective.
    """

    forward_method: str
    heads: tuple[ContinuousRankerPairwiseHead, ...]
    target_error: str
    architecture_error: str

    def __post_init__(self) -> None:
        if not self.forward_method or self.forward_method.startswith("_"):
            raise ValueError("multi-head forward method不合法")
        if len(self.heads) < 2:
            raise ValueError("independent multi-head composition至少需要兩個head")
        if tuple(head.target_column for head in self.heads) != tuple(range(len(self.heads))):
            raise ValueError("multi-head target columns必須依head次序宣告")
        for index, head in enumerate(self.heads):
            if head.target_transform == HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK and index != 1:
                raise ValueError("detached Safety-rank context只能用於第二個head")


PAIRWISE_CONDITIONAL_DUO_HEADS = ContinuousRankerIndependentHeadComposition(
    forward_method="forward_conditional_heads",
    heads=(
        ContinuousRankerPairwiseHead(0, CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE),
        ContinuousRankerPairwiseHead(1, CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE),
    ),
    target_error="conditional MFE-safety target必須為[N,2]",
    architecture_error="conditional MFE-safety objective需要dual-head model architecture",
)
PAIRWISE_SAFETY_MFE_DUO_HEADS = ContinuousRankerIndependentHeadComposition(
    forward_method="forward_safety_conditional_mfe_heads",
    heads=(ContinuousRankerPairwiseHead(0), ContinuousRankerPairwiseHead(1)),
    target_error="Safety→MFE duo-head target必須為[N,2]",
    architecture_error="Safety→MFE duo-head objective需要duo-head model architecture",
)
PAIRWISE_SAFETY_WEIGHTED_MFE_DUO_HEADS = ContinuousRankerIndependentHeadComposition(
    forward_method="forward_safety_mfe_heads",
    heads=(
        ContinuousRankerPairwiseHead(0, CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE),
        ContinuousRankerPairwiseHead(
            1,
            CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY,
            HEAD_TARGET_WITH_DETACHED_PRIMARY_SAFETY_RANK,
        ),
    ),
    target_error="Shared Safety-weighted duo-head target必須為[N,2]",
    architecture_error="Shared Safety-weighted objective需要independent duo-head model architecture",
)
PAIRWISE_SAFETY_MFE_TRI_HEADS = ContinuousRankerIndependentHeadComposition(
    forward_method="forward_safety_raw_mfe_hmhs_heads",
    heads=tuple(ContinuousRankerPairwiseHead(index) for index in range(3)),
    target_error="Safety/Raw-MFE/Joint tri-head target必須為[N,3]",
    architecture_error="Safety/Raw-MFE/Joint objective需要tri-head model architecture",
)


@dataclass(frozen=True)
class ContinuousRankerQuantileAuxiliary:
    """Reusable conditional-quantile supervision nested inside the Safety loss branch.

    The target is an existing matured future-path column.  This descriptor is
    scientific fitting metadata; only the first two heads remain production scores.
    """

    target_column: str
    quantile_levels: tuple[float, ...]
    target_column_index: int
    weight_within_safety: float

    def __post_init__(self) -> None:
        if not self.target_column or not str(self.target_column).strip():
            raise ValueError("Quantile auxiliary target column不可為空")
        levels = tuple(float(level) for level in self.quantile_levels)
        if not levels or any(not math.isfinite(q) or not 0 < q < 1 for q in levels):
            raise ValueError("Quantile levels必須在(0,1)")
        if levels != tuple(sorted(set(levels))):
            raise ValueError("Quantile levels必須唯一且嚴格遞增")
        if int(self.target_column_index) < 2:
            raise ValueError("Quantile target必須接在既有Safety/MFE columns之後")
        if not math.isfinite(self.weight_within_safety) or not 0 < self.weight_within_safety < 1:
            raise ValueError("Quantile Safety-block weight必須在(0,1)")


@dataclass(frozen=True)
class ContinuousRankerTrainingPolicy:
    """Canonical objective/composition capability, independent of MR/profile identity.

    Profile validation, research-spec legality, trainer supervision geometry and artifact
    semantics all consume this descriptor.  New objectives should register their
    composition here rather than teaching generic consumers another objective-name switch.
    """

    batch_mode: str
    target_builder: str
    loss_handler: str
    profile_loss_metrics: tuple[tuple[str, str], ...] = ()
    pairwise_kind: str = CONTINUOUS_RANKER_PAIRWISE_KIND_NONE
    allows_context_pair_weight: bool = False
    allowed_secondary_pair_scopes: tuple[str, ...] = (
        CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
    )
    primary_supervision_mode: str = CONTINUOUS_RANKER_PRIMARY_SUPERVISION_CONTINUOUS
    secondary_supervision_mode: str = CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STANDARD
    primary_pair_weight_policy: str = CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE
    head_loss_combination: str = CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE
    head_loss_component_count: int = 1
    quantile_auxiliary: ContinuousRankerQuantileAuxiliary | None = None
    # Only non-persisted execution wiring; legacy loss_handler/manifest identity is unchanged.
    independent_head_composition: ContinuousRankerIndependentHeadComposition | None = field(
        default=None, compare=False, repr=False
    )
    auxiliary_target_bundle: str = CONTINUOUS_RANKER_AUX_TARGET_NONE
    semantics_contract_key: str = CONTINUOUS_RANKER_SEMANTICS_DEFAULT
    score_transform: str = CONTINUOUS_RANKER_SCORE_TRANSFORM_PROBABILITY
    epoch_loss_aggregation: str = CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_WEIGHTED
    uses_pairwise_loss: bool = False
    score_output_policy: ContinuousRankerScoreOutputPolicy | None = None
    # Comparison/report evidence is a declarative capability of the training
    # composition, not a workflow/model-ID whitelist.  Consumers discover
    # applicable Model-specific Extensions through these stable family IDs.
    report_evidence_families: tuple[str, ...] = ()
    categorical_class_count: int | None = None
    categorical_primary_class: int | None = None
    categorical_score_columns: tuple[str, ...] = ()
    censored_likelihood: Any | None = None

    @property
    def primary_score_is_signed(self) -> bool:
        """Scalar-domain capability shared by persistence and signal consumers."""
        return self.score_transform in {CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R, "expected_signed_twd"}

    @property
    def is_binary_sign_model(self) -> bool:
        """Supervision/score compatibility comes from this owner, not a CE whitelist."""
        return (self.target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE
                and self.categorical_class_count == 2 and self.categorical_primary_class == 1
                and (self.loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE
                     or (self.censored_likelihood is not None
                         and self.loss_handler == self.censored_likelihood.loss_handler)))

    def __post_init__(self) -> None:
        if self.categorical_class_count is not None:
            count = int(self.categorical_class_count)
            primary = self.categorical_primary_class
            if (count < 2 or primary is None or not 0 <= int(primary) < count
                    or len(self.categorical_score_columns) != count
                    or len(set(self.categorical_score_columns)) != count):
                raise ValueError("invalid categorical class count/primary/score column mapping")
            if self.score_output_policy is not None or (self.loss_handler != CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE
                    and (self.censored_likelihood is None or self.loss_handler != self.censored_likelihood.loss_handler)):
                raise ValueError("categorical probabilities require categorical cross-entropy policy")
        elif self.categorical_primary_class is not None or self.categorical_score_columns:
            raise ValueError("categorical primary/columns require class count")
        if self.batch_mode not in {
            CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED,
            CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
        }:
            raise ValueError(f"不支援的continuous-ranker batch mode: {self.batch_mode!r}")
        if self.auxiliary_target_bundle not in {
            CONTINUOUS_RANKER_AUX_TARGET_NONE,
            CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY,
            CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
        }:
            raise ValueError(f"不支援的continuous-ranker auxiliary target bundle: {self.auxiliary_target_bundle!r}")
        if self.score_transform not in {
            "expected_signed_twd",
            CONTINUOUS_RANKER_SCORE_TRANSFORM_PROBABILITY,
            CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R,
            CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN,
        }:
            raise ValueError(f"不支援的continuous-ranker score transform: {self.score_transform!r}")
        if self.epoch_loss_aggregation not in {
            CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_WEIGHTED,
        }:
            raise ValueError(
                f"不支援的continuous-ranker epoch loss aggregation: {self.epoch_loss_aggregation!r}"
            )
        if self.score_output_policy is not None and not isinstance(
            self.score_output_policy, ContinuousRankerScoreOutputPolicy
        ):
            raise TypeError("score_output_policy必須是ContinuousRankerScoreOutputPolicy")
        evidence_families = tuple(str(value).strip() for value in self.report_evidence_families)
        if any(not value for value in evidence_families) or len(set(evidence_families)) != len(evidence_families):
            raise ValueError("report_evidence_families不得包含空值或重複值")
        loss_names = tuple(str(loss_name) for loss_name, _metric in self.profile_loss_metrics)
        if any(not value for value in loss_names) or len(loss_names) != len(set(loss_names)):
            raise ValueError("profile_loss_metrics loss_name不得為空或重複")
        if any(not str(metric).strip() for _loss_name, metric in self.profile_loss_metrics):
            raise ValueError("profile_loss_metrics epoch metric不得為空")
        if self.pairwise_kind not in {
            CONTINUOUS_RANKER_PAIRWISE_KIND_NONE,
            CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            CONTINUOUS_RANKER_PAIRWISE_KIND_PARETO,
        }:
            raise ValueError(f"不支援的continuous-ranker pairwise kind: {self.pairwise_kind!r}")
        if bool(self.uses_pairwise_loss) != (
            self.pairwise_kind != CONTINUOUS_RANKER_PAIRWISE_KIND_NONE
        ):
            raise ValueError("uses_pairwise_loss與pairwise_kind不一致")
        if self.allows_context_pair_weight and self.pairwise_kind != CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR:
            raise ValueError("context pair weight只允許scalar pairwise composition")
        scopes = tuple(str(scope) for scope in self.allowed_secondary_pair_scopes)
        if not scopes or len(scopes) != len(set(scopes)):
            raise ValueError("allowed_secondary_pair_scopes不得為空或重複")
        if any(scope not in SUPPORTED_CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPES for scope in scopes):
            raise ValueError("allowed_secondary_pair_scopes含不支援值")
        if CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL not in scopes:
            raise ValueError("所有training composition都必須允許all-items secondary scope")
        if self.primary_supervision_mode not in {
            CONTINUOUS_RANKER_PRIMARY_SUPERVISION_CONTINUOUS,
            CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
            CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS,
            CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS,
        }:
            raise ValueError(f"不支援的primary supervision mode: {self.primary_supervision_mode!r}")
        if self.secondary_supervision_mode not in {
            CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STANDARD,
            CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED,
        }:
            raise ValueError(f"不支援的secondary supervision mode: {self.secondary_supervision_mode!r}")
        if self.primary_pair_weight_policy not in SUPPORTED_CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICIES:
            raise ValueError(
                f"不支援的primary pair weight policy: {self.primary_pair_weight_policy!r}"
            )
        if (
            self.primary_pair_weight_policy != CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE
            and self.primary_supervision_mode != CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS
        ):
            raise ValueError("truth-side primary pair weight目前只允許binary-HS supervision")
        if self.head_loss_combination not in {
            CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE,
            CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
        }:
            raise ValueError(f"不支援的head loss combination: {self.head_loss_combination!r}")
        if self.quantile_auxiliary is not None:
            if not isinstance(self.quantile_auxiliary, ContinuousRankerQuantileAuxiliary):
                raise TypeError("quantile_auxiliary必須是ContinuousRankerQuantileAuxiliary")
            if self.target_builder != CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE:
                raise ValueError("Quantile auxiliary目前只支援既有full-list Safety/true-HS MFE target")
            if (
                self.head_loss_combination != CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE
                or self.head_loss_component_count != 2
                or self.independent_head_composition is not None
                or self.pairwise_kind != CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR
            ):
                raise ValueError("Quantile auxiliary需要兩個AO-style scoped ranking heads")
        if self.independent_head_composition is not None:
            if self.pairwise_kind != CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR:
                raise ValueError("independent multi-head composition必須使用scalar pairwise kind")
            if len(self.independent_head_composition.heads) != int(self.head_loss_component_count):
                raise ValueError("independent multi-head composition與loss component count不一致")
        if int(self.head_loss_component_count) < 1:
            raise ValueError("head_loss_component_count必須>=1")
        if (
            self.head_loss_combination == CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE
            and int(self.head_loss_component_count) != 1
        ):
            raise ValueError("single head-loss combination必須宣告component_count=1")
        if (
            self.head_loss_combination != CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE
            and int(self.head_loss_component_count) < 2
        ):
            raise ValueError("multi-head loss combination必須宣告component_count>=2")

    def artifact_head_weighting_semantic(self) -> str | None:
        """Return canonical persisted head-weighting wording for this composition.

        The wording is intentionally historical-contract compatible; the composition
        descriptor, not ranker_training_contract.py, owns which weighting applies.
        """

        if self.head_loss_combination == CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE:
            return None
        if self.quantile_auxiliary is not None:
            q = self.quantile_auxiliary
            return (
                f"mfe_0.5_safety_0.5_nested_pairwise_{1.0 - q.weight_within_safety:g}"
                f"_quantile_{q.weight_within_safety:g}_levels_{'-'.join(f'{v:g}' for v in q.quantile_levels)}"
            )
        if self.primary_supervision_mode == CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS:
            if int(self.head_loss_component_count) != 2:
                raise ValueError("dual-HS composition預期兩個outer head losses")
            return (
                "safety_branch_0.5_conditional_mfe_0.5_with_"
                "safety_branch_split_0.5_0.5"
            )
        if int(self.head_loss_component_count) == 2:
            return "fixed_equal_mean_no_lambda_sweep"
        if int(self.head_loss_component_count) == 3:
            return "fixed_equal_mean_three_heads_no_lambda_sweep"
        raise ValueError(
            "artifact head-weighting尚未定義此multi-head component count: "
            f"{self.head_loss_component_count}"
        )

    @property
    def uses_shared_scoped_head_loss(self) -> bool:
        """Derive executable shared-head capability from canonical composition.

        Do not keep a parallel loss-handler allowlist in the trainer: a newly
        declared equal-available scoped composition must receive the same
        numerical retry and multi-head dispatch semantics automatically.
        """
        return bool(
            self.independent_head_composition is None
            and self.head_loss_combination == CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE
            and int(self.head_loss_component_count) == 2
            and self.pairwise_kind == CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR
        )

    @property
    def epoch_selection_rule(self) -> str:
        """Non-persisted comparator capability for the declared metric family.

        These labels affect only execution dispatch. Historical profile
        ``epoch_selection_metric`` and all scientific identity fields stay as-is.
        """
        if self.censored_likelihood is not None:
            return self.censored_likelihood.epoch_selection_rule
        if self.loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE:
            return "categorical_cross_entropy_then_event_brier"
        if self.loss_handler == CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R:
            return "regression_loss_then_spearman"
        if self.target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS:
            return "hmhs_pair_then_pr_auc"
        if self.target_builder == CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS:
            return "pareto_daily_then_global"
        return "daily_spearman_then_percentile_mse"

    def expected_epoch_metric(self, loss_name: str) -> str:
        mapping = dict(self.profile_loss_metrics)
        if not mapping:
            raise ValueError("continuous-ranker training capability尚未宣告profile loss/epoch metric contract")
        try:
            return str(mapping[str(loss_name)])
        except KeyError as exc:
            raise ValueError(
                "continuous ranker loss與training objective composition不一致: "
                f"expected one of {sorted(mapping)}, actual={loss_name!r}"
            ) from exc

    def validate_profile_loss_metric(
        self,
        *,
        loss_name: str,
        epoch_selection_metric: str,
    ) -> None:
        expected_metric = self.expected_epoch_metric(loss_name)
        if str(epoch_selection_metric) != expected_metric:
            raise ValueError(
                "continuous ranker epoch selection與training objective composition不一致: "
                f"expected={expected_metric}, actual={epoch_selection_metric}"
            )

    def validate_research_spec(
        self,
        *,
        pairwise_reduction: str | None,
        pair_weight_policy: str | None,
        secondary_pair_scope: str,
        secondary_pair_scope_threshold: float | None,
    ) -> None:
        reduction = pairwise_reduction
        if self.pairwise_kind == CONTINUOUS_RANKER_PAIRWISE_KIND_NONE:
            if reduction is not None:
                raise ValueError("非pairwise composition不得指定pairwise reduction")
        else:
            if reduction not in SUPPORTED_CONTINUOUS_RANKER_PAIRWISE_REDUCTIONS:
                raise ValueError("pairwise composition必須指定合法pairwise reduction")
            if self.pairwise_kind == CONTINUOUS_RANKER_PAIRWISE_KIND_PARETO:
                if reduction != CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE:
                    raise ValueError("Pareto pairwise composition必須使用pareto_dominance_equal_pair")
            elif reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE:
                raise ValueError("scalar pairwise composition不得使用Pareto dominance pair scope")

        if pair_weight_policy is not None:
            if not self.allows_context_pair_weight:
                raise ValueError("此training composition不得指定context pair weight policy")
            get_continuous_ranker_pair_weight_policy(pair_weight_policy)
            if pair_weight_policy == CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE:
                raise ValueError("pair_weight_policy=None即可表示未加權；不得顯式宣告none")

        scope = str(secondary_pair_scope)
        if scope not in self.allowed_secondary_pair_scopes:
            raise ValueError(
                f"secondary pair scope不適用於此training composition: {scope!r}"
            )
        if scope == CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL:
            if secondary_pair_scope_threshold is not None:
                raise ValueError("all-items secondary pair scope不得指定threshold")
        else:
            threshold = secondary_pair_scope_threshold
            if threshold is None or not (0.0 < float(threshold) < 1.0):
                raise ValueError("secondary pair scope threshold必須位於(0,1)")


@dataclass(frozen=True)
class PayoffCategoricalTrainingPolicy(ContinuousRankerTrainingPolicy):
    """Optional binary decision capability; legacy policy payloads stay unchanged."""

    categorical_decision_column: str = "positive_trade_allowed"

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.categorical_class_count != 2 or self.categorical_primary_class != 1
                or self.target_builder != CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE
                or not self.categorical_decision_column
                or self.categorical_decision_column in self.categorical_score_columns):
            raise ValueError("Payoff decision requires strict-sign binary supervision")

    def decision_manifest(self) -> dict:
        return {
            "model_score": "positive_payoff_mass_share_not_win_probability",
            "sample_weight": "absolute_mature_net_payoff_divided_by_fit_mean_absolute_payoff",
            "fit_normalization": "explicit_fit_ids_only_recomputed_for_selection_and_refit",
            "validation_weighting": "absolute_net_payoff_over_validation_cohort_only",
            "decision_column": self.categorical_decision_column,
            "decision": "trade_logit_strictly_exceeds_cash_logit_ties_cash",
            "threshold_fitting": "none",
        }


@dataclass(frozen=True)
class ContinuousRankerPairMembershipPolicy:
    """Supervision-only endpoint membership, independent of list geometry."""

    source: str
    relation: str = CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE

    def __post_init__(self) -> None:
        if self.source != "fixed_high_len_breakout_union":
            raise ValueError(f"unsupported pair membership source: {self.source!r}")
        if self.relation not in {
            CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS,
            CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE,
        }:
            raise ValueError(f"unsupported pair membership relation: {self.relation!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "relation": self.relation,
            "source_policy": "canonical_dataset_fixed_high_len_values",
            "information": "current_close_and_past_high_close_only",
            "role": "pair_supervision_only_no_model_input_or_sample_filter",
            "list_geometry": "original_full_day_gains_predicted_ranks_discount_idcg",
            "reduction": "same_mask_in_weighted_numerator_and_denominator",
            "zero_pair_batch": "forward_preserved_no_optimizer_update",
        }


@dataclass(frozen=True)
class ContinuousRankerObjectivePolicy:
    """Executable objective semantics independent of research naming/history."""

    pairwise_reduction: str | None
    pair_weight_policy: str = CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE
    pair_target_schema: str = CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR
    secondary_pair_scope: str = CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL
    secondary_pair_scope_threshold: float | None = None
    safety_supervision_source: str = CONTINUOUS_RANKER_SAFETY_SUPERVISION_ADVERSE_TO_PEAK
    pair_membership: ContinuousRankerPairMembershipPolicy | None = None

    @property
    def true_hs_from_supervised_safety(self) -> bool:
        """Primary-target scoped MFE uses the same Safety truth as its first head.

        Finite-secondary-target instead retains the independent historical
        true-HS cohort. Derived, never a second persisted identity knob.
        """
        return self.secondary_pair_scope == CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN

    def __post_init__(self) -> None:
        if self.safety_supervision_source not in SUPPORTED_CONTINUOUS_RANKER_SAFETY_SUPERVISION_SOURCES:
            raise ValueError(f"unsupported safety supervision source: {self.safety_supervision_source!r}")
        if self.pairwise_reduction is not None and self.pairwise_reduction not in SUPPORTED_CONTINUOUS_RANKER_PAIRWISE_REDUCTIONS:
            raise ValueError(f"不支援的continuous-ranker pairwise reduction: {self.pairwise_reduction!r}")
        get_continuous_ranker_pair_weight_policy(self.pair_weight_policy)
        if self.pair_target_schema not in {
            CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR,
            CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_PARETO_COMPONENTS,
            CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT,
        }:
            raise ValueError(f"不支援的continuous-ranker pair target schema: {self.pair_target_schema!r}")
        weighted = self.pair_weight_policy != CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE
        if self.pair_membership is not None:
            if not isinstance(self.pair_membership, ContinuousRankerPairMembershipPolicy):
                raise ValueError("pair membership requires its canonical policy")
            if self.pair_target_schema != CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR:
                raise ValueError("endpoint membership requires scalar pair targets")
        if weighted != (self.pair_target_schema == CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT):
            raise ValueError("pair weight policy與pair target schema不一致")
        if self.secondary_pair_scope not in SUPPORTED_CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPES:
            raise ValueError(f"不支援的secondary pair scope: {self.secondary_pair_scope!r}")
        if self.secondary_pair_scope == CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL:
            if self.secondary_pair_scope_threshold is not None:
                raise ValueError("all-items secondary pair scope不得指定threshold")
        else:
            threshold = self.secondary_pair_scope_threshold
            if threshold is None or not (0.0 < float(threshold) < 1.0):
                raise ValueError("scoped secondary pair supervision必須指定(0,1) threshold")


@dataclass(frozen=True)
class ContinuousRankerDependencySpec:
    """Persistent upstream requirements expressed as capabilities, not artifact paths."""

    requires_continuous_target_artifact: bool
    context_source: str = CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE

    def __post_init__(self) -> None:
        if self.context_source not in {
            CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE,
            CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE,
            CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
        }:
            raise ValueError(
                f"不支援的continuous-ranker dependency context source: {self.context_source!r}"
            )


@dataclass(frozen=True)
class BreakoutQualityOutputSchema:
    """Canonical model-output width contract shared by inference consumers."""

    head_widths: tuple[tuple[str, int], ...]

    def width_for(self, output_head: str | None) -> int:
        head = str(output_head or "").strip().lower()
        widths = dict(self.head_widths)
        try:
            return int(widths[head])
        except KeyError as exc:
            raise ValueError(f"未知 breakout-quality output_head width contract: {output_head!r}") from exc


BREAKOUT_QUALITY_OUTPUT_SCHEMA = BreakoutQualityOutputSchema(
    head_widths=(
        ("", 2),
        ("primary", 2),
        ("mfe", 2),
        ("primary_mfe", 2),
        ("conditional_safety", 2),
        ("safety", 2),
        ("raw_safety", 2),
        ("safety_condition", 2),
        ("conditional_mfe", 2),
        ("final", 2),
        ("joint_hmhs", 2),
        ("hmhs", 2),
        ("conditional_both", 4),
        ("both", 4),
        ("tri_head", 6),
        ("safety_raw_mfe_hmhs", 6),
        ("all_three", 6),
        ("adverse_quantiles", 3),
    )
)


@dataclass(frozen=True)
class ContinuousRankerScoreOutputPolicy:
    """Canonical multi-head score-output contract consumed by PIT/inference services."""

    output_head: str
    head_names: tuple[str, ...]
    primary_head: str
    persisted_columns: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        names = tuple(str(value).strip() for value in self.head_names)
        if not names or any(not value for value in names):
            raise ValueError("score-output head_names不得為空")
        if len(names) != len(set(names)):
            raise ValueError("score-output head_names不得重複")
        if str(self.primary_head) not in names:
            raise ValueError("score-output primary_head必須存在於head_names")
        expected_width = 2 * len(names)
        actual_width = BREAKOUT_QUALITY_OUTPUT_SCHEMA.width_for(self.output_head)
        if actual_width != expected_width:
            raise ValueError(
                "score-output output_head width與head_names不一致: "
                f"output_head={self.output_head!r}, width={actual_width}, heads={names}"
            )
        columns = tuple((str(head), str(column)) for head, column in self.persisted_columns)
        column_heads = tuple(head for head, _column in columns)
        if len(column_heads) != len(set(column_heads)):
            raise ValueError("score-output persisted head不得重複")
        unknown = sorted(set(column_heads) - set(names))
        if unknown:
            raise ValueError(f"score-output persisted head不存在: {unknown}")
        if any(not column for _head, column in columns):
            raise ValueError("score-output persisted column不得為空")

    def manifest_columns(self) -> dict[str, str]:
        return {"primary": "breakout_quality_score", **dict(self.persisted_columns)}


SCORE_OUTPUT_POLICY_CONDITIONAL_MFE_SAFETY = ContinuousRankerScoreOutputPolicy(
    output_head="conditional_both",
    head_names=("primary_mfe", "conditional_safety"),
    primary_head="primary_mfe",
    persisted_columns=(
        ("primary_mfe", "primary_mfe_score"),
        ("conditional_safety", "conditional_safety_score"),
    ),
)
SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE = ContinuousRankerScoreOutputPolicy(
    output_head="both",
    head_names=("raw_safety", "conditional_mfe"),
    primary_head="conditional_mfe",
    persisted_columns=(
        ("conditional_mfe", "breakout_quality_score"),
        ("raw_safety", "raw_safety_score"),
    ),
)
SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE = ContinuousRankerScoreOutputPolicy(
    output_head="both",
    head_names=("raw_safety", "raw_mfe"),
    primary_head="raw_mfe",
    persisted_columns=(
        ("raw_safety", "raw_safety_score"),
        ("raw_mfe", "raw_mfe_score"),
    ),
)
SCORE_OUTPUT_POLICY_SAFETY_PRIMARY = ContinuousRankerScoreOutputPolicy(
    output_head="both",
    head_names=("raw_safety", "primary_target"),
    primary_head="primary_target",
    persisted_columns=(
        ("raw_safety", "raw_safety_score"),
        ("primary_target", "primary_target_score"),
    ),
)
SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE_JOINT_MIN = ContinuousRankerScoreOutputPolicy(
    output_head="tri_head",
    head_names=("raw_safety", "raw_mfe", "joint_min"),
    primary_head="raw_mfe",
    persisted_columns=(
        ("raw_safety", "raw_safety_score"),
        ("raw_mfe", "raw_mfe_score"),
        ("joint_min", "joint_min_score"),
    ),
)


@dataclass(frozen=True)
class ContinuousRankerExecutionRecipe:
    """Experiment-agnostic execution contract derived from canonical declarations.

    Services consume this recipe for trainer/target/context/dependency/output semantics.
    Research identity (MR id, phase, experiment wording) remains in
    ContinuousRankerResearchSpec for reports/history only.  Compatibility properties keep
    existing consumers stable while Round 2 migrates them to the explicit policy objects.
    """

    profile_name: str
    trainer_family: str
    training_objective: str
    continuous_target_id: str
    loss_name: str
    model_architecture: str | None
    training_label_scope: str
    training_sample_scope: str
    score_semantic_id: str
    objective_policy: ContinuousRankerObjectivePolicy
    target_policy: ContinuousRankerTargetPolicy
    training_policy: ContinuousRankerTrainingPolicy
    context_policy: ContinuousRankerContextPolicy
    dependency_spec: ContinuousRankerDependencySpec
    output_schema: BreakoutQualityOutputSchema
    historical_pit_authorized: bool
    current_time_validation_authorized: bool
    joint_training: Any = None

    @property
    def pairwise_reduction(self) -> str | None:
        return self.objective_policy.pairwise_reduction

    def as_dict(self) -> dict[str, Any]:
        # Preserve the pre-Round-1 payload exactly: this helper may participate in
        # manifests/fingerprints outside this module and architecture refactoring must not
        # silently create a new scientific identity.
        payload = {
            "profile_name": self.profile_name,
            "trainer_family": self.trainer_family,
            "training_objective": self.training_objective,
            "continuous_target_id": self.continuous_target_id,
            "loss_name": self.loss_name,
            "model_architecture": self.model_architecture,
            "training_label_scope": self.training_label_scope,
            "training_sample_scope": self.training_sample_scope,
            "score_semantic_id": self.score_semantic_id,
            "pairwise_reduction": self.pairwise_reduction,
            "historical_pit_authorized": bool(self.historical_pit_authorized),
            "current_time_validation_authorized": bool(
                self.current_time_validation_authorized
            ),
        }
        if self.objective_policy.pair_membership is not None:
            payload["pair_membership"] = self.objective_policy.pair_membership.as_dict()
        if self.joint_training is not None:
            payload["joint_training"] = self.joint_training.as_dict()
        return payload

@lru_cache(maxsize=1)
def _continuous_ranker_target_policies() -> dict[str, ContinuousRankerTargetPolicy]:
    policies = {
        "strategy_aligned_opportunity_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_EXTERNAL,
        ),
        "strategy_aligned_opportunity_no_time_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_EXTERNAL,
        ),
        "daily_opportunity_no_time_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_opportunity_no_time_r_v1",
            contract_kind="daily_opportunity_no_time",
        ),
        "daily_full_horizon_opportunity_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_opportunity_r_v1",
            contract_kind="daily_full_horizon_opportunity",
        ),
        "daily_full_horizon_pure_mfe_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_pure_mfe_r_v1",
            contract_kind="daily_full_horizon_pure_mfe",
        ),
        DAILY_20BAR_FULL_HORIZON_PURE_MFE_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id=DAILY_FULL_HORIZON_PURE_MFE_TARGET_ID,
            contract_kind="daily_full_horizon_pure_mfe",
            horizon_bars=20,
            sample_universe_horizon_bars=40,
        ),
        DAILY_TERMINAL_R40_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id=DAILY_TERMINAL_R40_TARGET_ID,
            contract_kind="daily_terminal_r40",
        ),
        DAILY_TERMINAL_MAE_GATED_T40_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id=DAILY_TERMINAL_MAE_GATED_T40_TARGET_ID,
            contract_kind="daily_terminal_mae_gated_t40",
        ),
        DAILY_FULL_HORIZON_MAE_GATED_MFE_T40_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id=DAILY_FULL_HORIZON_MAE_GATED_MFE_T40_TARGET_ID,
            contract_kind="daily_full_horizon_mae_gated_mfe_t40",
        ),
        DAILY_FULL_HORIZON_MFE_MINUS_D40_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id=DAILY_FULL_HORIZON_MFE_MINUS_D40_TARGET_ID,
            contract_kind="daily_full_horizon_mfe_minus_d40",
        ),
        "daily_first_risk_breach_pure_mfe_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_first_risk_breach_pure_mfe_r_v1",
            contract_kind="daily_first_risk_breach_pure_mfe",
        ),
        "daily_full_horizon_low_adverse_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_low_adverse_r_v1",
            contract_kind="daily_full_horizon_low_adverse",
        ),
        "daily_full_horizon_equal_rank_mfe_low_adverse_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_opportunity_r_v1",
            postprocess=CONTINUOUS_RANKER_TARGET_POSTPROCESS_EQUAL_RANK_MFE_LOW_ADVERSE,
            contract_kind="daily_full_horizon_equal_rank_mfe_low_adverse",
        ),
        PREDICTED_UPSIDE_CONDITIONAL_LOW_ADVERSE_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_low_adverse_r_v1",
            context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE,
            context_roles=(
                CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE,
                CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT,
                CONTINUOUS_RANKER_CONTEXT_ROLE_TARGET_TRANSFORM,
            ),
            context_transform=CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_UPSIDE_LOW_ADVERSE,
            contract_kind="predicted_upside_context",
        ),
        PREDICTED_SAFETY_CONDITIONAL_MFE_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_pure_mfe_r_v1",
            context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
            context_roles=(
                CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE,
                CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT,
                CONTINUOUS_RANKER_CONTEXT_ROLE_TARGET_TRANSFORM,
            ),
            context_transform=CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_SAFETY_MFE,
            contract_kind="predicted_safety_context",
        ),
        PREDICTED_SAFETY_CONTEXT_PURE_MFE_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
            component_target_id="daily_full_horizon_pure_mfe_r_v1",
            context_source=CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
            context_roles=(
                CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE,
                CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT,
            ),
            context_transform=CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PRESERVE_PURE_MFE,
            contract_kind="predicted_safety_pure_mfe",
        ),
        DAILY_FORMAL_MINTRADE40_NETR_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            horizon_bars=40,
            contract_kind="formal_seed_mintrade40_netr",
            fit_target_kind="formal_seed_mintrade40_broker_net_r",
            fit_teacher_contract="formal_mintrade40_seed_historical_plus_p16_v1",
        ),
        DAILY_FORMAL_MINTRADE_FULLCYCLE_NETR_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind="formal_seed_mintrade_fullcycle_netr",
            fit_target_kind="formal_seed_mintrade_fullcycle_broker_net_r",
            fit_teacher_contract="formal_mintrade40_seed_historical_plus_p16_v1",
        ),
        DAILY_FORMAL_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind="formal_seed_mintrade_fullcycle_netpnl",
            fit_target_kind="formal_seed_mintrade_fullcycle_broker_net_pnl",
            fit_teacher_contract="formal_mintrade40_seed_historical_plus_p16_v1",
        ),
        FULLTRADE_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind="formal_seed_fulltrade_fullcycle_netpnl",
            fit_target_kind="formal_seed_fulltrade_fullcycle_broker_net_pnl",
            fit_teacher_contract="formal_fulltrade_seed_historical_plus_p17_v1",
        ),
        DAILY_MIN_P18_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind=DAILY_MIN_P18_TRADE_PATH_KIND,
            fit_target_kind=DAILY_MIN_P18_TRADE_PATH_KIND,
            fit_teacher_contract="daily_min_p18_historical_plus_current_v1",
        ),
        DAILY_MIN_P19_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind="daily_min_p19_seed42_fullcycle_netpnl",
            fit_target_kind="daily_min_p19_seed42_fullcycle_netpnl",
            fit_teacher_contract="daily_min_p19_historical_plus_current_v1",
        ),
        DAILY_FULL_P20_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind=DAILY_FULL_P20_TRADE_PATH_KIND,
            fit_target_kind=DAILY_FULL_P20_TRADE_PATH_KIND,
            fit_teacher_contract=DAILY_FULL_P20_TEACHER_CONTRACT,
        ),
        TRUE_DAILY_MINTRADE_FULLCYCLE_NETPNL_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind="true_daily_seed_mintrade_fullcycle_netpnl",
            fit_target_kind="true_daily_seed_mintrade_fullcycle_broker_net_pnl",
            fit_teacher_contract="formal_mintrade40_seed_historical_plus_p16_v1",
        ),
        DAILY_COUNTERFACTUAL_MINTRADE40_NETR_TARGET_ID: ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            horizon_bars=40,
            contract_kind="daily_counterfactual_mintrade40_netr",
        ),
        "daily_risk_normalized_net_opportunity_r_v1": ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_RISK_NORMALIZED,
            contract_kind="risk_normalized",
        ),
    }

    from core.daily_trade_path_capabilities import supervised_daily_capabilities
    for capability in supervised_daily_capabilities():
        target_id = capability["target_id"]
        if target_id in policies:
            raise ValueError(f"Duplicate Daily target capability: {target_id!r}")
        policies[target_id] = ContinuousRankerTargetPolicy(
            materialization_mode=CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH,
            contract_kind=capability["target_kind"],
            fit_target_kind=capability["target_kind"],
            fit_teacher_contract=capability["teacher_contract"],
        )
    return policies

@lru_cache(maxsize=1)
def _continuous_ranker_training_policies() -> dict[str, ContinuousRankerTrainingPolicy]:
    return {
        TRAINING_OBJECTIVE_DAILY_PERCENTILE_REGRESSION: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_PERCENTILE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_PERCENTILE_MSE,
            profile_loss_metrics=(("mse", "mean_daily_spearman"),),
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_RAW_R_REGRESSION: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_RAW_R,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R,
            profile_loss_metrics=(
                ("huber_raw_r", "validation_huber_raw_r"),
                ("mse_raw_r", "validation_mse_raw_r"),
            ),
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_RAW_R,
            score_transform=CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_DUAL_COMPONENT_R_REGRESSION: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_DUAL_COMPONENT_R,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_DUAL_COMPONENT_R,
            profile_loss_metrics=(("dual_mse_raw_r", "mean_daily_spearman"),),
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_DUAL_COMPONENT_R,
            score_transform=CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
            profile_loss_metrics=(("pairwise_logistic", "mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_PAIRWISE,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY,
            profile_loss_metrics=(("pairwise_bernoulli_probability", "mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_PAIRWISE,
            score_transform=CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_PARETO_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
            profile_loss_metrics=(("pairwise_logistic", "mean_daily_pareto_pair_concordance"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_PARETO,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_PAIRWISE,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_SAFETY_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_CONDITIONAL_DUO_PAIRWISE,
            independent_head_composition=PAIRWISE_CONDITIONAL_DUO_HEADS,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "conditional_safety_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=2,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SAFETY,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_CONDITIONAL_MFE_SAFETY,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
            profile_loss_metrics=(("pairwise_logistic", "mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SINGLE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SAFETY_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_DUO_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_MFE_DUO_HEADS,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=2,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SAFETY_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_DUO_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_MFE_DUO_HEADS,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "raw_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=2,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE,
            report_evidence_families=("multi_head_learnability", "safety_raw_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_WEIGHTED_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_WEIGHTED_MFE_DUO_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_WEIGHTED_MFE_DUO_HEADS,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "raw_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=2,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_WEIGHTED_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE,
            report_evidence_families=("multi_head_learnability", "safety_raw_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_WEIGHTED_PRIMARY_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_PRIMARY,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_WEIGHTED_MFE_DUO_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_WEIGHTED_MFE_DUO_HEADS,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_WEIGHTED_PRIMARY,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_PRIMARY,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "hs_conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            allowed_secondary_pair_scopes=(
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET,
            ),
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_CONDITIONAL_MFE_QUANTILE_AUX_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_plus_adverse_quantile_aux", "hs_conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            allowed_secondary_pair_scopes=(
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
            ),
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            quantile_auxiliary=ContinuousRankerQuantileAuxiliary(
                target_column="target_adverse_r",
                target_column_index=2,
                quantile_levels=(0.2, 0.5, 0.8),
                weight_within_safety=0.25,
            ),
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_ADAPTIVE_HORIZON_SAFETY_HS_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("adaptive_horizon_safety_aux_bce_plus_dual_head_pairwise_logistic", "hs_conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            allowed_secondary_pair_scopes=(
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
            ),
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_ADAPTIVE_HORIZON_SAFETY_HS_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_HS_QUALIFICATION_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "hs_conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allowed_secondary_pair_scopes=(
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
            ),
            primary_supervision_mode=CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_HS_BOUNDARY_WEIGHTED_QUALIFICATION_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_HS_QUALIFICATION_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "hs_conditional_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allowed_secondary_pair_scopes=(
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL,
                CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN,
            ),
            primary_supervision_mode=CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS,
            primary_pair_weight_policy=CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_DUAL_SUPERVISED_HS_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_DUAL_SUPERVISED_HS_SCOPED_MFE_DUO_PAIRWISE,
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            primary_supervision_mode=CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_DUAL_SUPERVISED_HS_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_TOP_HS_SAFETY_CONDITIONAL_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_CONDITIONAL_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_TOP_HS_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            primary_supervision_mode=CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_TOP_HS_SAFETY_CONDITIONAL_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            report_evidence_families=("multi_head_learnability", "hs_conditional_mfe"),
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "hs_priority_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_STRATIFIED_MFE_DUO_PAIRWISE,
            profile_loss_metrics=(("dual_head_pairwise_logistic", "hs_priority_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            secondary_supervision_mode=CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE,
            head_loss_component_count=2,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_HMHS_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_JOINT_TRI_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_MFE_TRI_HEADS,
            profile_loss_metrics=(("tri_head_pairwise_logistic", "raw_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=3,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_HMHS,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_SAFETY_RAW_MFE_JOINT_MIN_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_JOINT_TRI_PAIRWISE,
            independent_head_composition=PAIRWISE_SAFETY_MFE_TRI_HEADS,
            profile_loss_metrics=(("tri_head_pairwise_logistic", "raw_mfe_mean_daily_spearman"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            head_loss_combination=CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED,
            head_loss_component_count=3,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_JOINT_MIN,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
            score_output_policy=SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE_JOINT_MIN,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_HMHS_PAIRWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
            profile_loss_metrics=(("pairwise_logistic", "hmhs_pairwise_concordance"),),
            pairwise_kind=CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR,
            allows_context_pair_weight=True,
            auxiliary_target_bundle=CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY,
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_DIRECT_HMHS,
            uses_pairwise_loss=True,
        ),
        TRAINING_OBJECTIVE_DAILY_NETPNL_PAYOFF_BINARY: PayoffCategoricalTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE,
            profile_loss_metrics=(("netpnl_payoff_cross_entropy", "payoff_validation_cross_entropy"),),
            categorical_class_count=2, categorical_primary_class=1,
            categorical_score_columns=("payoff_mass_nonpositive", "payoff_mass_positive"),
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        "daily_distributional_survival_ranking": ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder="joint_duration_money",
            loss_handler=LOGNORMAL_ASINH.loss_handler,
            profile_loss_metrics=(("lognormal_asinh_joint_nll", "mean_daily_spearman"),),
            censored_likelihood=LOGNORMAL_ASINH,
            score_transform="expected_signed_twd",
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_WEIGHTED,
        ),
        TRAINING_OBJECTIVE_DAILY_CENSORED_POSITIVE: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE,
            loss_handler=GEOMETRIC_COMPETING_RISKS.loss_handler,
            profile_loss_metrics=(("geometric_competing_risks_nll", "censored_validation_nll"),),
            categorical_class_count=2, categorical_primary_class=1,
            categorical_score_columns=("positive_p_nonpositive", "positive_p_positive"),
            censored_likelihood=GEOMETRIC_COMPETING_RISKS,
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_NETPNL_POSITIVE_BINARY: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE,
            profile_loss_metrics=(("netpnl_positive_cross_entropy", "positive_validation_cross_entropy"),),
            categorical_class_count=2,
            categorical_primary_class=1,
            categorical_score_columns=("positive_p_nonpositive", "positive_p_positive"),
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        # AI: Reuse the same strict raw>0 categorical capability for non-NetPnL
        #     scalar Targets (e.g. T40); keep the historic NetPnL key unchanged.
        TRAINING_OBJECTIVE_DAILY_SCALAR_SIGN_POSITIVE_BINARY: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_NETPNL_POSITIVE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE,
            profile_loss_metrics=(("scalar_sign_positive_cross_entropy", "positive_validation_cross_entropy"),),
            categorical_class_count=2,
            categorical_primary_class=1,
            categorical_score_columns=("positive_p_nonpositive", "positive_p_positive"),
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_JOINT_MFE_D40_QUADRANT: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_JOINT_MFE_D40,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_CATEGORICAL_CE,
            profile_loss_metrics=(("joint_quadrant_cross_entropy", "joint_validation_cross_entropy"),),
            categorical_class_count=4,
            categorical_primary_class=3,
            categorical_score_columns=(
                "joint_p_low_mfe_high_mae", "joint_p_low_mfe_low_mae",
                "joint_p_high_mfe_high_mae", "joint_p_high_mfe_low_mae",
            ),
            epoch_loss_aggregation=CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH,
        ),
        TRAINING_OBJECTIVE_DAILY_LISTWISE_RANKING: ContinuousRankerTrainingPolicy(
            batch_mode=CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT,
            target_builder=CONTINUOUS_RANKER_TARGET_BUILDER_PERCENTILE,
            loss_handler=CONTINUOUS_RANKER_LOSS_HANDLER_LISTWISE,
            profile_loss_metrics=(("listnet_top_one_cross_entropy", "mean_daily_spearman"),),
            semantics_contract_key=CONTINUOUS_RANKER_SEMANTICS_LISTWISE,
        ),
    }

def get_continuous_ranker_primary_pair_weight_policy(training_objective: str) -> str:
    """Return truth-side primary supervision weighting from the canonical composition."""

    return str(
        get_continuous_ranker_training_policy(
            training_objective
        ).primary_pair_weight_policy
    )


def get_continuous_ranker_training_policy(
    training_objective: str,
) -> ContinuousRankerTrainingPolicy:
    try:
        return _continuous_ranker_training_policies()[str(training_objective)]
    except KeyError as exc:
        raise ValueError(
            f"continuous ranker objective缺少training capability登記: {training_objective!r}"
        ) from exc


def get_profile_enabled_continuous_ranker_training_objectives() -> tuple[str, ...]:
    """Return objectives with a complete declarative Profile loss/metric contract."""

    return tuple(
        objective
        for objective, policy in _continuous_ranker_training_policies().items()
        if policy.profile_loss_metrics
    )


def get_continuous_ranker_score_output_columns(
    training_objective: str, *, score_calibration: str | None = None,
) -> dict[str, str]:
    """Return the canonical persisted PIT/Forward score-column contract for an objective.

    Score capability is owned by ``ContinuousRankerTrainingPolicy.score_output_policy``.
    Consumers must not maintain objective-specific column maps: a new multi-head composition
    becomes reusable/reportable everywhere as soon as its score-output policy is registered.
    """

    policy = get_continuous_ranker_training_policy(str(training_objective))
    output_policy = policy.score_output_policy
    if policy.categorical_class_count is not None:
        columns = {"primary": "breakout_quality_score", **{
            f"class_{i}": column for i, column in enumerate(policy.categorical_score_columns)
        }}
    else:
        columns = (
            {"primary": "breakout_quality_score"}
            if output_policy is None
            else dict(output_policy.manifest_columns())
        )
    decision_column = getattr(policy, "categorical_decision_column", None)
    if decision_column:
        columns["decision"] = decision_column
    if score_calibration is not None:
        raise ValueError("Single-ranker Positive calibration is retired; no current score-output capability")
    return columns


def get_continuous_ranker_persisted_score_columns() -> tuple[str, ...]:
    """Return the runtime-owned union of optional persisted score sidecar columns."""

    columns: list[str] = []
    for training_policy in _continuous_ranker_training_policies().values():
        decision_column = getattr(training_policy, "categorical_decision_column", None)
        if decision_column and decision_column not in columns:
            columns.append(decision_column)
        for column in training_policy.categorical_score_columns:
            if column not in columns:
                columns.append(str(column))
        output_policy = training_policy.score_output_policy
        if output_policy is None:
            continue
        for _head_name, column in output_policy.persisted_columns:
            normalized = str(column)
            if normalized == "breakout_quality_score" or normalized in columns:
                continue
            columns.append(normalized)
    from core.positive_netpnl_contract import POSITIVE_P_CLASS_COLUMN
    if POSITIVE_P_CLASS_COLUMN not in columns:
        columns.append(POSITIVE_P_CLASS_COLUMN)
    return tuple(columns)


def get_continuous_ranker_report_evidence_families(training_objective: str) -> tuple[str, ...]:
    """Return comparison/report evidence families from the training-composition owner."""

    return tuple(get_continuous_ranker_training_policy(training_objective).report_evidence_families)


def trade_path_fit_capability(contract):
    """Resolve FIT teacher semantics from the target owner, never a model allowlist.

    Older Min manifests may omit target_id; their registered kind remains
    sufficient. A supplied target ID must agree, and unknown teacher-backed
    targets fail closed instead of silently dropping their FIT dependencies.
    """
    for target_id, policy in _continuous_ranker_target_policies().items():
        if policy.fit_target_kind and contract.get("target_kind") == policy.fit_target_kind:
            if contract.get("target_id") not in (None, target_id):
                raise ValueError("Trade-path FIT target identity differs from its capability")
            return policy
    if contract.get("teacher_lineage"):
        raise ValueError("Unregistered trade-path FIT teacher capability")
    return None


def _resolve_continuous_ranker_target_policy(profile: Any) -> ContinuousRankerTargetPolicy:
    return get_continuous_ranker_target_policy(str(profile.continuous_target_id or ""))


def get_continuous_ranker_target_policy(target_id: str) -> ContinuousRankerTargetPolicy:
    """Resolve target semantics for a declared component, without a model identity."""
    try:
        return _continuous_ranker_target_policies()[target_id]
    except KeyError as exc:
        raise ValueError(
            f"continuous ranker target缺少runtime capability登記: {target_id!r}"
        ) from exc


def _resolve_continuous_ranker_context_policy(
    target_policy: ContinuousRankerTargetPolicy,
    objective_policy: ContinuousRankerObjectivePolicy,
) -> ContinuousRankerContextPolicy:
    source = str(target_policy.context_source)
    roles = list(target_policy.context_roles)
    pair_weight_policy = get_continuous_ranker_pair_weight_policy(
        objective_policy.pair_weight_policy
    )
    if pair_weight_policy.weighted:
        if source not in {
            CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE,
            pair_weight_policy.context_source,
        }:
            raise ValueError(
                "pair weighting不能與不同persistent context source併用"
            )
        source = pair_weight_policy.context_source
        for role in (
            CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE,
            CONTINUOUS_RANKER_CONTEXT_ROLE_PAIR_WEIGHT,
        ):
            if role not in roles:
                roles.append(role)
    return ContinuousRankerContextPolicy(source=source, roles=tuple(roles))


def _resolve_continuous_ranker_objective_policy(spec: Any) -> ContinuousRankerObjectivePolicy:
    reduction = spec.pairwise_reduction
    secondary_pair_scope = str(
        getattr(spec, "secondary_pair_scope", CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL)
        or CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL
    )
    secondary_pair_scope_threshold = getattr(spec, "secondary_pair_scope_threshold", None)
    safety_supervision_source = str(getattr(
        spec, "safety_supervision_source", CONTINUOUS_RANKER_SAFETY_SUPERVISION_ADVERSE_TO_PEAK
    ))
    declared_pair_weight_policy = getattr(spec, "pair_weight_policy", None)
    pair_weight_policy = (
        CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE
        if declared_pair_weight_policy is None
        else str(declared_pair_weight_policy)
    )
    _base_reduction, resolved_pair_weight_policy = (
        normalize_continuous_ranker_pair_weight_configuration(
            reduction, pair_weight_policy
        )
    )
    if reduction == CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE:
        if resolved_pair_weight_policy.weighted:
            raise ValueError("Pareto pair scope不得再疊加scalar pair weight policy")
        return ContinuousRankerObjectivePolicy(
            pairwise_reduction=reduction,
            pair_target_schema=CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_PARETO_COMPONENTS,
            secondary_pair_scope=secondary_pair_scope,
            secondary_pair_scope_threshold=secondary_pair_scope_threshold,
            safety_supervision_source=safety_supervision_source,
        )
    if resolved_pair_weight_policy.weighted:
        return ContinuousRankerObjectivePolicy(
            pairwise_reduction=reduction,
            pair_weight_policy=resolved_pair_weight_policy.policy_id,
            pair_target_schema=CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT,
            secondary_pair_scope=secondary_pair_scope,
            secondary_pair_scope_threshold=secondary_pair_scope_threshold,
            safety_supervision_source=safety_supervision_source,
        )
    return ContinuousRankerObjectivePolicy(
        pairwise_reduction=reduction,
        secondary_pair_scope=secondary_pair_scope,
        secondary_pair_scope_threshold=secondary_pair_scope_threshold,
        safety_supervision_source=safety_supervision_source,
        pair_membership=getattr(spec, "pair_membership", None),
    )


def build_continuous_ranker_execution_recipe(
    *,
    profile_name: str,
    profile: Any,
    spec: Any,
    requires_continuous_target_artifact: bool,
) -> ContinuousRankerExecutionRecipe:
    """Build executable semantics from already-resolved declarative inputs.

    This module deliberately does not import the scientific/profile registry or user config.
    Resolution of profile identity belongs to ``core.breakout_quality_policy``; the runtime
    owner only turns resolved declarations into reusable execution capabilities.
    """

    target_policy = _resolve_continuous_ranker_target_policy(profile)
    training_policy = get_continuous_ranker_training_policy(profile.training_objective)
    objective_policy = _resolve_continuous_ranker_objective_policy(spec)
    if getattr(spec, "pair_membership", None) is not None:
        if (objective_policy.pair_membership is None
                or training_policy.loss_handler not in {
                    CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
                    CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY,
                }
                or spec.trainer_family != CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL):
            raise ValueError("endpoint membership requires daily-universal scalar pairwise training")
    context_policy = _resolve_continuous_ranker_context_policy(
        target_policy, objective_policy
    )
    dependency_spec = ContinuousRankerDependencySpec(
        requires_continuous_target_artifact=bool(requires_continuous_target_artifact),
        context_source=context_policy.source,
    )
    return ContinuousRankerExecutionRecipe(
        profile_name=str(profile_name),
        trainer_family=spec.trainer_family,
        training_objective=profile.training_objective,
        continuous_target_id=str(profile.continuous_target_id),
        loss_name=profile.loss_name,
        model_architecture=profile.model_architecture,
        training_label_scope=profile.training_label_scope,
        training_sample_scope=profile.training_sample_scope,
        score_semantic_id=spec.score_semantic_id,
        objective_policy=objective_policy,
        target_policy=target_policy,
        training_policy=training_policy,
        context_policy=context_policy,
        dependency_spec=dependency_spec,
        output_schema=BREAKOUT_QUALITY_OUTPUT_SCHEMA,
        historical_pit_authorized=bool(spec.selection_pit_authorized),
        current_time_validation_authorized=bool(
            spec.current_time_validation_authorized
        ),
        joint_training=getattr(profile, "joint_training", None),
    )


__all__ = (
    "CONTINUOUS_RANKER_SCORE_TRANSFORM_PAIRWISE_WIN",
    "CONTINUOUS_RANKER_LOSS_HANDLER_PAIRWISE_PROBABILITY",
    "TRAINING_OBJECTIVE_DAILY_PAIRWISE_PROBABILITY",
    "CONTINUOUS_RANKER_TRAINER_EVENT",
    "CONTINUOUS_RANKER_TRAINER_DAILY_UNIVERSAL",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_EQUAL_PAIR",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_TARGET_GAP_WEIGHTED",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_UPPER_TAIL_RELEVANCE",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_FULL_LIST_DELTA_NDCG",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_HIGH_SAFETY_MIN_DELTA_NDCG",
    "CONTINUOUS_RANKER_PAIRWISE_REDUCTION_PARETO_DOMINANCE",
    "CONTINUOUS_RANKER_CONTEXT_SOURCE_NONE",
    "CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE",
    "CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY",
    "CONTINUOUS_RANKER_CONTEXT_ROLE_COVERAGE",
    "CONTINUOUS_RANKER_CONTEXT_ROLE_MODEL_INPUT",
    "CONTINUOUS_RANKER_CONTEXT_ROLE_TARGET_TRANSFORM",
    "CONTINUOUS_RANKER_CONTEXT_ROLE_PAIR_WEIGHT",
    "CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_NONE",
    "CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MIN_PREDICTED_SAFETY",
    "CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_MFE_WINNER_PREDICTED_SAFETY",
    "CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_PRODUCT_PREDICTED_SAFETY",
    "CONTINUOUS_RANKER_PAIR_WEIGHT_POLICY_CONFLICT_UNSAFE_WINNER_PREDICTED_SAFETY",
    "CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_NONE",
    "CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICY_BINARY_BOUNDARY_PROXIMITY",
    "SUPPORTED_CONTINUOUS_RANKER_PRIMARY_PAIR_WEIGHT_POLICIES",
    "CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_ALL",
    "CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_PRIMARY_TARGET_MIN",
    "CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPE_FINITE_SECONDARY_TARGET",
    "CONTINUOUS_RANKER_SAFETY_SUPERVISION_ADVERSE_TO_PEAK",
    "CONTINUOUS_RANKER_SAFETY_SUPERVISION_FULL_HORIZON_MAE",
    "SUPPORTED_CONTINUOUS_RANKER_SAFETY_SUPERVISION_SOURCES",
    "SUPPORTED_CONTINUOUS_RANKER_SECONDARY_PAIR_SCOPES",
    "CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_ALL",
    "CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_CROSS",
    "CONTINUOUS_RANKER_PAIR_PARTITION_RELATION_WITHIN_POSITIVE",
    "SUPPORTED_CONTINUOUS_RANKER_PAIR_PARTITION_RELATIONS",
    "SUPPORTED_CONTINUOUS_RANKER_PAIR_WEIGHT_POLICIES",
    "PREDICTED_SAFETY_CONTINUOUS_RANKER_PAIR_WEIGHT_POLICIES",
    "ContinuousRankerPairWeightPolicy",
    "get_continuous_ranker_pair_weight_policy",
    "normalize_continuous_ranker_pair_weight_configuration",
    "CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR",
    "CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_PARETO_COMPONENTS",
    "CONTINUOUS_RANKER_PAIR_TARGET_SCHEMA_SCALAR_WITH_CONTEXT_WEIGHT",
    "SUPPORTED_CONTINUOUS_RANKER_PAIRWISE_REDUCTIONS",
    "ContinuousRankerContextPolicy",
    "CONTINUOUS_RANKER_TARGET_MATERIALIZATION_EXTERNAL",
    "CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT",
    "CONTINUOUS_RANKER_TARGET_MATERIALIZATION_RISK_NORMALIZED",
    "CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_TRADE_PATH",
    "CONTINUOUS_RANKER_TARGET_POSTPROCESS_NONE",
    "CONTINUOUS_RANKER_TARGET_POSTPROCESS_EQUAL_RANK_MFE_LOW_ADVERSE",
    "CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_NONE",
    "CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_UPSIDE_LOW_ADVERSE",
    "CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PREDICTED_SAFETY_MFE",
    "CONTINUOUS_RANKER_TARGET_CONTEXT_TRANSFORM_PRESERVE_PURE_MFE",
    "CONTINUOUS_RANKER_BATCH_MODE_SHUFFLED",
    "CONTINUOUS_RANKER_BATCH_MODE_DATE_COHERENT",
    "CONTINUOUS_RANKER_TARGET_BUILDER_PERCENTILE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_SCALAR_PAIRWISE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_RAW_R",
    "CONTINUOUS_RANKER_TARGET_BUILDER_DUAL_COMPONENT_R",
    "CONTINUOUS_RANKER_TARGET_BUILDER_PARETO_COMPONENTS",
    "CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SAFETY",
    "CONTINUOUS_RANKER_TARGET_BUILDER_CONDITIONAL_MFE_SINGLE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_CONDITIONAL_MFE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_HS_PRIORITY_MFE",
    "CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_HMHS",
    "CONTINUOUS_RANKER_TARGET_BUILDER_SAFETY_RAW_MFE_JOINT_MIN",
    "CONTINUOUS_RANKER_TARGET_BUILDER_DIRECT_HMHS",
    "CONTINUOUS_RANKER_LOSS_HANDLER_PERCENTILE_MSE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_RAW_R",
    "CONTINUOUS_RANKER_LOSS_HANDLER_DUAL_COMPONENT_R",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_CONDITIONAL_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_WEIGHTED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_SCOPED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_ADAPTIVE_HORIZON_SAFETY_SCOPED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_HS_QUALIFICATION_SCOPED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_DUAL_SUPERVISED_HS_SCOPED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_TOP_HS_SAFETY_SCOPED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SHARED_SAFETY_STRATIFIED_MFE_DUO_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_SAFETY_MFE_JOINT_TRI_PAIRWISE",
    "CONTINUOUS_RANKER_LOSS_HANDLER_LISTWISE",
    "CONTINUOUS_RANKER_AUX_TARGET_NONE",
    "CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_SAFETY",
    "CONTINUOUS_RANKER_AUX_TARGET_CONDITIONAL_MFE_OPPORTUNITY",
    "CONTINUOUS_RANKER_SEMANTICS_DEFAULT",
    "CONTINUOUS_RANKER_SEMANTICS_PAIRWISE",
    "CONTINUOUS_RANKER_SEMANTICS_LISTWISE",
    "CONTINUOUS_RANKER_SEMANTICS_RAW_R",
    "CONTINUOUS_RANKER_SEMANTICS_DUAL_COMPONENT_R",
    "CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SAFETY",
    "CONTINUOUS_RANKER_SEMANTICS_CONDITIONAL_MFE_SINGLE",
    "CONTINUOUS_RANKER_SEMANTICS_SAFETY_CONDITIONAL_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_WEIGHTED_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_HS_QUALIFICATION_CONDITIONAL_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_DUAL_SUPERVISED_HS_CONDITIONAL_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_TOP_HS_SAFETY_CONDITIONAL_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SHARED_SAFETY_HS_PRIORITY_STRATIFIED_MFE",
    "CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_HMHS",
    "CONTINUOUS_RANKER_SEMANTICS_SAFETY_RAW_MFE_JOINT_MIN",
    "CONTINUOUS_RANKER_SEMANTICS_DIRECT_HMHS",
    "CONTINUOUS_RANKER_SCORE_TRANSFORM_PROBABILITY",
    "CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R",
    "CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_MEAN_BATCH",
    "CONTINUOUS_RANKER_EPOCH_LOSS_AGGREGATION_WEIGHTED",
    "CONTINUOUS_RANKER_PAIRWISE_KIND_NONE",
    "CONTINUOUS_RANKER_PAIRWISE_KIND_SCALAR",
    "CONTINUOUS_RANKER_PAIRWISE_KIND_PARETO",
    "CONTINUOUS_RANKER_PRIMARY_SUPERVISION_CONTINUOUS",
    "CONTINUOUS_RANKER_PRIMARY_SUPERVISION_BINARY_HS",
    "CONTINUOUS_RANKER_PRIMARY_SUPERVISION_DUAL_HS",
    "CONTINUOUS_RANKER_PRIMARY_SUPERVISION_TOP_HS",
    "CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STANDARD",
    "CONTINUOUS_RANKER_SECONDARY_SUPERVISION_STRATIFIED",
    "CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_SINGLE",
    "CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_REQUIRED",
    "CONTINUOUS_RANKER_HEAD_LOSS_COMBINATION_EQUAL_MEAN_AVAILABLE",
    "ContinuousRankerTargetPolicy",
    "ContinuousRankerTrainingPolicy",
    "ContinuousRankerQuantileAuxiliary",
    "ContinuousRankerScoreOutputPolicy",
    "SCORE_OUTPUT_POLICY_CONDITIONAL_MFE_SAFETY",
    "SCORE_OUTPUT_POLICY_SAFETY_CONDITIONAL_MFE",
    "SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE",
    "SCORE_OUTPUT_POLICY_SAFETY_RAW_MFE_JOINT_MIN",
    "ContinuousRankerObjectivePolicy",
    "ContinuousRankerPairMembershipPolicy",
    "ContinuousRankerDependencySpec",
    "BreakoutQualityOutputSchema",
    "BREAKOUT_QUALITY_OUTPUT_SCHEMA",
    "ContinuousRankerExecutionRecipe",
    "get_continuous_ranker_training_policy",
    "get_profile_enabled_continuous_ranker_training_objectives",
    "get_continuous_ranker_primary_pair_weight_policy",
    "get_continuous_ranker_score_output_columns",
    "get_continuous_ranker_persisted_score_columns",
    "get_continuous_ranker_report_evidence_families",
    "build_continuous_ranker_execution_recipe",
)
