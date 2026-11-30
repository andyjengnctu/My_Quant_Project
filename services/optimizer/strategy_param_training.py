"""Optimizer-owned breakout strategy-parameter training service and legacy 4×2 gate.

The matrix is:
P0 original ROOS with formal rules, P1 original ROOS with all rule-based
filters disabled, P2 Min ROOS parameters trained with DL disabled, and P3 Min
ROOS parameters trained with DL enabled using binary point-in-time scores. Every
parameter set is replayed once with the binary filter off (A) and once on (B).
"""

from __future__ import annotations

from core.file_integrity import load_json_object_or_none as _load_json

import argparse
import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from config.breakout_quality import (
    BREAKOUT_QUALITY_DEFAULT_SCORE_THRESHOLD,
)
from core.breakout_quality_policy import (
    get_breakout_quality_workflow_settings,
)
from config.training_policy import (
    OPTIMIZER_FIXED_TP_PERCENT,
    OPTIMIZER_OUTER_ROLLING_OOS_TRIALS_DEFAULT,
    OPTIMIZER_RANDOM_SEED_DEFAULT,
)
from core.strategy_params import (
    SELECTION_POLICY_PARAM_SPECS,
)
from config.execution_policy import (
    DEFAULT_FIXED_RISK,
    DEFAULT_MAX_POSITION_CAP_PCT,
    DEFAULT_PORTFOLIO_MAX_POSITIONS,
    DEFAULT_PORTFOLIO_ROTATION,
)
from core.file_integrity import atomic_write_json, canonical_json_sha256 as _canonical_hash, load_json_strict
from core.strategy_param_artifacts import normalize_strategy_param_payload_for_persistence
from core.active_param_ensemble import (
    build_active_param_ensemble_schedule,
    get_active_param_ensemble_date_range,
)
from core.dataset_profiles import get_dataset_dir
from core.data_utils import LOAD_DATA_MIN_ROWS
from core.model_paths import resolve_models_dir
from core.runtime_utils import get_taipei_now
from core.strategy_param_scientific_contract import (
    build_strategy_param_runtime_scientific_contract,
)
from filters.breakout_quality.artifacts import compute_file_sha256, load_model_artifact_contract
from filters.breakout_quality.binary_pit_score_store import (
    BINARY_PIT_IN_COVERAGE_MISSING_POLICY,
    BINARY_PIT_POST_COVERAGE_POLICY,
    BINARY_PIT_PRE_COVERAGE_POLICY,
    BINARY_PIT_SCORE_SOURCE,
    load_binary_point_in_time_score_table,
)
from core.console_report import (
    print_artifact_paths,
    project_relative_display_path,
    render_key_values,
    render_section,
    render_table,
    render_title,
)
from filters.breakout_quality.source_inventory import build_source_data_inventory, _build_source_data_inventory
from filters.breakout_quality.trade_path_label import (
    TRADE_PATH_BASE_FILTER_ID,
    TRADE_PATH_HISTORICAL_TEACHER_PARAMS_RELATIVE_PATH,
    TRADE_PATH_HISTORICAL_TEACHER_RELATIVE_DIR,
    TRADE_PATH_SELECTION_BASELINE_FIRST_OOS_DATE,
    TRADE_PATH_SELECTION_BASELINE_LAST_OOS_DATE,
    TRADE_PATH_SELECTION_BASELINE_OOS_MONTHS,
    TRADE_PATH_SELECTION_BASELINE_TRAIN_WINDOW_MONTHS,
)
from filters.breakout_quality.strategy_rule_policies import (
    ALL_OFF_INACTIVE_VALUE_OVERRIDES,
    ALL_RULE_FILTERS_OFF_OVERRIDES,
)
from strategies.breakout.schema import BREAKOUT_PARAM_SPECS
from strategies.breakout.search_space import (
    BREAKOUT_OPTIMIZER_SEARCH_SPACE,
    get_breakout_optimizer_required_min_rows,
)
from services.breakout_quality.binary_point_in_time_scores import (
    build_binary_point_in_time_scores,
)
from filters.breakout_quality.strategy_optimizer_policy import (
    build_outer_rolling_argv,
    build_rolling_base_policy,
)
from filters.breakout_quality.strategy_compare_contracts import COMPARISON_MODE_HARD_FILTER
from filters.breakout_quality.strategy_compare_sources import (
    OPTIONAL_ENTRY_FILTER_FIELDS,
    OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF,
    OPTIONAL_ENTRY_FILTER_POLICY_CURRENT,
    PARAM_POLICIES,
    PARAM_POLICY_SPECS,
    PARAM_POLICY_BASE_FINALIST_BEST,
    _load_param_source,
    _resolve_params_path,
    _validate_requested_param_policy,
)
from services.research.strategy_compare_engine import run_comparison
from services.optimizer.outer_rolling_oos import FOLD_FIXED_STRATEGY_OVERRIDES_KEY, run_outer_rolling_oos
from services.optimizer.raw_cache import load_all_raw_data
from services.optimizer.runtime import create_optimizer_study
from services.optimizer.session_factory import (
    build_optimizer_session,
    configure_optuna_logging,
    ensure_study_effective_policy_compatible,
)
from services.optimizer.execution_settings import temporary_process_environment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 4
EXPERIMENT_STATUS = "FOUR_BY_TWO_COMPLETE"
from services.optimizer.strategy_param_contracts import (
    MIN_ROOS_SEARCH_FIELDS,
    build_min_roos_adaptation_contract as _min_roos_adaptation_contract,
    build_min_roos_schedule_contract,
    resolve_min_roos_search_fields as _min_roos_search_fields,
)
def _full_roos_trainable_fields() -> tuple[str, ...]:
    """Return optimizer fields that can actually vary under the current Full policy."""

    fields: list[str] = []
    for name, raw_spec in BREAKOUT_OPTIMIZER_SEARCH_SPACE.items():
        spec = dict(raw_spec or {})
        enabled_by = spec.get("enabled_by")
        if enabled_by:
            parent = dict(BREAKOUT_OPTIMIZER_SEARCH_SPACE.get(str(enabled_by)) or {})
            parent_choices = list(parent.get("choices") or [])
            if parent.get("kind") == "categorical" and True not in parent_choices:
                continue
        kind = str(spec.get("kind") or "")
        if kind == "categorical":
            if len(set(spec.get("choices") or [])) > 1:
                fields.append(str(name))
            continue
        if kind in {"int", "float"}:
            try:
                if float(spec.get("high")) > float(spec.get("low")):
                    fields.append(str(name))
            except (TypeError, ValueError):
                continue
    return tuple(fields)


FULL_ROOS_SEARCH_FIELDS = _full_roos_trainable_fields()
SELECTION_FULL_ROOS_RELATIVE_DIR = Path(
    "models/research/breakout_quality/strategy_compare/selection_full_roos"
)
EXTENDING_MIN_ROOS_RELATIVE_DIR = Path(
    "models/research/breakout_quality/strategy_compare/extending_min_roos"
)
EXTENDING_FULL_ROOS_RELATIVE_DIR = Path(
    "models/research/breakout_quality/strategy_compare/extending_full_roos"
)


EXPERIMENT_RELATIVE_DIR = Path(
    "models/research/breakout_quality/binary_dl_filter_param_adaptation/risk_only_rolling"
)
BINARY_PIT_RELATIVE_DIR = Path(
    "models/research/breakout_quality/binary_point_in_time_scores"
)


def _parse_args(argv=None):
    settings = get_breakout_quality_workflow_settings()
    parser = argparse.ArgumentParser(
        description="執行4種參數 × Binary DL關／開的8操作點Min ROOS參數適應Gate"
    )
    parser.add_argument("--dataset", choices=("reduced", "full"), default=settings.strategy_dataset)
    parser.add_argument("--filter-id", default=settings.filter_id)
    parser.add_argument("--model-architecture", default=settings.model_architecture)
    parser.add_argument("--experiment-profile", default=settings.experiment_profile)
    parser.add_argument("--param-policy", choices=PARAM_POLICIES, default=PARAM_POLICY_BASE_FINALIST_BEST)
    parser.add_argument("--trials-per-fold", "--trials", dest="trials_per_fold", type=int, default=OPTIMIZER_OUTER_ROLLING_OOS_TRIALS_DEFAULT)
    parser.add_argument("--max-positions", type=int, default=DEFAULT_PORTFOLIO_MAX_POSITIONS)
    parser.add_argument("--rotation", choices=("off", "on"), default=DEFAULT_PORTFOLIO_ROTATION)
    parser.add_argument("--fixed-risk", type=float, default=DEFAULT_FIXED_RISK)
    parser.add_argument("--max-position-cap-pct", type=float, default=DEFAULT_MAX_POSITION_CAP_PCT)
    parser.add_argument(
        "--build-binary-pit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="P3缺少Binary PIT時自動建立；可用--no-build-binary-pit只做前置檢查",
    )
    parser.add_argument(
        "--binary-pit-resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--resume-parameter-training",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否接續既有rolling optimizer studies",
    )
    parser.add_argument("--parameter-set", choices=("p2", "p3", "both"), default="both")
    parser.add_argument(
        "--p3-variant",
        default=None,
        help="P3工件子目錄名稱；留空維持既有canonical P3路徑",
    )
    parser.add_argument("--train-only", action="store_true", help="只建立指定參數工件，不執行4×2 replay")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)



def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload)


def _write_strategy_param_json(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_strategy_param_payload_for_persistence(payload)
    atomic_write_json(path, normalized)
    return normalized


def publish_validated_strategy_params(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Commit the producer's already validated migration/publication explicitly."""
    original = _load_json(path) or {}
    old_seed_policy = dict((original.get("meta") or {}).get("requested_random_seed_ensemble") or {})
    new_seed_policy = dict((payload.get("meta") or {}).get("requested_random_seed_ensemble") or {})
    normalized = _write_strategy_param_json(path, payload)
    if old_seed_policy and old_seed_policy != new_seed_policy:
        print(
            "[Optimizer] 已驗證原始fold及member seeds；"
            "只修正既有rolling工件的seed metadata，不重新訓練或改動策略參數。"
        )
    return normalized


@dataclass(frozen=True)
class StrategyParameterMigration:
    field: str
    reason: str


@dataclass(frozen=True)
class ValidatedStrategyParameters:
    payload: dict[str, Any]
    migrations: tuple[StrategyParameterMigration, ...]


def _parameter_validation_result(original: dict[str, Any], payload: dict[str, Any]) -> ValidatedStrategyParameters:
    normalized = normalize_strategy_param_payload_for_persistence(payload)
    descriptions = {
        "breakout_quality_param_adaptation": "attach canonical training adaptation metadata",
        "meta": "normalize verified producer provenance metadata",
        "random_seed_ensemble": "recover verified single-seed metadata",
    }
    migrations = tuple(
        StrategyParameterMigration(key, descriptions.get(key, "normalize strict JSON persistence"))
        for key in sorted(original.keys() | normalized.keys())
        if key not in original or key not in normalized or original[key] != normalized[key]
    )
    return ValidatedStrategyParameters(normalized, migrations)


def _load_baseline_contract(*, root: Path, args) -> dict[str, Any]:
    if str(getattr(args, "canonical_strategy_param_family", "") or "").strip():
        from core.strategy_param_artifacts import resolve_strategy_param_artifact_path

        params_path = resolve_strategy_param_artifact_path(
            root,
            family="full",
            evaluation_mode="rolling",
            policy=str(args.param_policy),
        )
    else:
        params_path = _resolve_params_path(
            root=root, params_path=None, param_policy=args.param_policy, allow_static_diagnostic=False
        )
    if not params_path.is_file():
        raise FileNotFoundError(f"找不到Baseline rolling active params: {params_path}")
    payload = load_json_strict(params_path)
    source = _load_param_source(params_path)
    policy = _validate_requested_param_policy(source, args.param_policy)
    if str(source.get("kind") or "") != "rolling_active_param_ensemble":
        raise ValueError("4×2 Gate只接受rolling active-param ensemble Baseline")
    if int(policy.get("member_count_min") or 0) != 1 or int(policy.get("member_count_max") or 0) != 1:
        raise ValueError("Min ROOS rolling baseline schedule目前要求每個effective date恰有1個member")
    meta = dict(payload.get("meta") or {})
    required = ("window_mode", "first_oos_date", "last_oos_date", "train_window_months", "oos_horizon_months")
    missing = [key for key in required if meta.get(key) in (None, "")]
    if missing:
        raise ValueError("Baseline rolling params缺少meta欄位: " + ", ".join(missing))
    return {
        "path": params_path,
        "payload": payload,
        "source": source,
        "policy": policy,
        "meta": meta,
        "summary": dict(payload.get("summary") or {}),
        "sha256": compute_file_sha256(params_path),
    }


def validate_selection_historical_baseline_period(
    *, payload: dict[str, Any], meta: dict[str, Any]
) -> tuple[str, ...]:
    """Validate the canonical Selection historical effective-date coverage.

    The historical Min ROOS teacher must match the canonical Selection rolling
    period declared in ``trade_path_label.py``.  The effective-date schedule is
    derived from those config constants rather than hard-coded in the validator.
    """

    first_oos = pd.Timestamp(str(meta.get("first_oos_date"))).normalize()
    last_oos = pd.Timestamp(str(meta.get("last_oos_date"))).normalize()
    canonical_first = pd.Timestamp(
        TRADE_PATH_SELECTION_BASELINE_FIRST_OOS_DATE
    ).normalize()
    canonical_last = pd.Timestamp(
        TRADE_PATH_SELECTION_BASELINE_LAST_OOS_DATE
    ).normalize()
    first_oos_month = first_oos.to_period("M")
    last_oos_month = last_oos.to_period("M")
    canonical_first_month = canonical_first.to_period("M")
    canonical_last_month = canonical_last.to_period("M")
    expected_effective_dates = []
    cursor = canonical_first_month.start_time
    canonical_last_month_start = canonical_last_month.start_time
    while cursor <= canonical_last_month_start:
        expected_effective_dates.append(cursor)
        cursor = (
            cursor + pd.DateOffset(months=TRADE_PATH_SELECTION_BASELINE_OOS_MONTHS)
        ).normalize()
    expected_effective_dates = tuple(expected_effective_dates)
    raw_schedule = dict(payload.get("params_ensemble_by_effective_date") or {})
    try:
        observed_effective_dates = tuple(
            sorted(pd.Timestamp(str(value)).normalize() for value in raw_schedule)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Selection historical Min ROOS生效日不合法") from exc
    if (
        first_oos_month != canonical_first_month
        or last_oos_month != canonical_last_month
        or observed_effective_dates != expected_effective_dates
    ):
        observed_text = ",".join(
            value.strftime("%Y-%m-%d") for value in observed_effective_dates
        ) or "-"
        raise ValueError(
            "Selection historical Min ROOS必須符合canonical rolling period: "
            f"meta={first_oos.date()}~{last_oos.date()}, "
            f"effective_dates={observed_text}"
        )
    return tuple(value.strftime("%Y-%m-%d") for value in observed_effective_dates)


def _rolling_effective_dates(contract: dict[str, Any]) -> tuple[str, ...]:
    meta = dict(contract.get("meta") or {})
    first = pd.Timestamp(str(meta.get("first_oos_date"))).to_period("M").start_time
    last = pd.Timestamp(str(meta.get("last_oos_date"))).to_period("M").start_time
    horizon_months = int(meta.get("oos_horizon_months") or 0)
    if pd.isna(first) or pd.isna(last) or first > last or horizon_months < 1:
        raise ValueError("Min ROOS rolling schedule不合法")
    dates = []
    cursor = first
    while cursor <= last:
        dates.append(cursor.strftime("%Y-%m-%d"))
        cursor = (cursor + pd.DateOffset(months=horizon_months)).normalize()
    if not dates:
        raise ValueError("Min ROOS rolling schedule沒有effective date")
    return tuple(dates)


def _single_member_params_by_effective_date(
    contract: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Read a real rolling param artifact for comparison/reporting only."""

    mapping = dict(contract.get("payload", {}).get("params_ensemble_by_effective_date") or {})
    output: dict[str, dict[str, Any]] = {}
    for effective_date, raw_members in mapping.items():
        members = list(raw_members or [])
        if len(members) != 1:
            raise ValueError(f"effective_date={effective_date} member數必須為1")
        params = dict((members[0] or {}).get("params") or {})
        if not params:
            raise ValueError(f"active param member缺少params: {effective_date}")
        output[pd.Timestamp(effective_date).strftime("%Y-%m-%d")] = params
    if not output:
        raise ValueError("rolling param artifact沒有params_ensemble_by_effective_date")
    return output


def _build_min_roos_fixed_overrides(*, args, training_dl_enabled: bool) -> dict[str, Any]:
    """Freeze every optimizer dimension except the canonical five Min ROOS fields."""

    strategy_id = str(getattr(args, "strategy_id", "breakout"))
    search_fields = _min_roos_search_fields(strategy_id, getattr(args, "daily_search_profile", None))
    fixed: dict[str, Any] = {
        field_name: spec["default"]
        for field_name, spec in BREAKOUT_PARAM_SPECS.items()
        if field_name not in search_fields
    }
    fixed.update(
        {
            field_name: spec["default"]
            for field_name, spec in SELECTION_POLICY_PARAM_SPECS.items()
            if field_name not in search_fields
        }
    )
    fixed.update({field_name: False for field_name in OPTIONAL_ENTRY_FILTER_FIELDS})
    fixed.update(ALL_RULE_FILTERS_OFF_OVERRIDES)
    fixed.update(ALL_OFF_INACTIVE_VALUE_OVERRIDES)
    fixed.update(
        {
            "use_breakout_quality_filter": bool(training_dl_enabled),
            "use_breakout_quality_ranking": False,
            "breakout_quality_filter_id": str(args.filter_id),
            "breakout_quality_score_threshold": float(
                BREAKOUT_QUALITY_DEFAULT_SCORE_THRESHOLD
            ),
            "tp_percent": float(
                BREAKOUT_PARAM_SPECS["tp_percent"]["default"]
                if OPTIMIZER_FIXED_TP_PERCENT is None
                else OPTIMIZER_FIXED_TP_PERCENT
            ),
            "fixed_risk": float(args.fixed_risk),
            "max_position_cap_pct": float(args.max_position_cap_pct),
        }
    )
    if strategy_id == "daily":
        # Daily always uses stock-day eligibility rather than Breakout events.
        fixed["use_breakout_buy"] = False
        fixed["use_breakout_reclaim_reentry"] = False
        from strategies.daily.search_space import resolve_daily_search_profile
        fixed.update(dict(resolve_daily_search_profile(
            getattr(args, "daily_search_profile", None)
        ).get("fixed_switches") or {}))
    for field_name in search_fields:
        fixed.pop(field_name, None)
    return fixed


def build_min_roos_fold_overrides(*, baseline_contract, args, training_dl_enabled: bool):
    fixed = _build_min_roos_fixed_overrides(
        args=args,
        training_dl_enabled=training_dl_enabled,
    )
    return {
        effective_date: dict(fixed)
        for effective_date in _rolling_effective_dates(baseline_contract)
    }


def _binary_pit_paths(root: Path, args) -> tuple[Path, Path]:
    profile_dir = (
        root
        / BINARY_PIT_RELATIVE_DIR
        / str(args.filter_id)
        / str(args.model_architecture)
        / str(args.experiment_profile)
    )
    return profile_dir / "manifest.json", profile_dir / "scores.csv"


def _binary_pit_preflight(*, root: Path, args) -> dict[str, Any]:
    manifest_path, scores_path = _binary_pit_paths(root, args)
    status = "BINARY_PIT_REQUIRED"
    error = ""
    if manifest_path.is_file() and scores_path.is_file():
        try:
            _table, manifest = load_binary_point_in_time_score_table(str(manifest_path), str(scores_path))
            status = "READY"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            manifest = None
    else:
        manifest = None
    return {
        "status": status,
        "ready": status == "READY",
        "manifest_path": project_relative_display_path(manifest_path, project_root=root),
        "scores_path": project_relative_display_path(scores_path, project_root=root),
        "manifest_absolute": str(manifest_path.resolve()),
        "scores_absolute": str(scores_path.resolve()),
        "manifest_sha256": compute_file_sha256(manifest_path) if manifest_path.is_file() else None,
        "scores_sha256": compute_file_sha256(scores_path) if scores_path.is_file() else None,
        "score_period": None if manifest is None else dict(manifest.get("score_period") or {}),
        "error": error,
    }


def _ensure_binary_pit(*, root: Path, args) -> dict[str, Any]:
    preflight = _binary_pit_preflight(root=root, args=args)
    if preflight["ready"] or args.plan_only or not bool(args.build_binary_pit):
        return preflight
    build_args = [
        "--filter-id", str(args.filter_id),
        "--model-architecture", str(args.model_architecture),
        "--experiment-profile", str(args.experiment_profile),
        "--score-start-date", "auto",
        "--score-end-date", "auto",
        "--resume" if bool(args.binary_pit_resume) else "--no-resume",
    ]
    build_binary_point_in_time_scores(project_root=root, argv=build_args)
    preflight = _binary_pit_preflight(root=root, args=args)
    if not preflight["ready"]:
        raise RuntimeError(f"Binary PIT建立後仍不可用: {preflight['error']}")
    return preflight


def _validate_binary_pit_optimizer_coverage(
    *, binary_pit: dict[str, Any], baseline_contract: dict[str, Any]
) -> dict[str, Any]:
    """Validate Binary PIT against the rolling optimizer without demanding impossible history.

    The runtime SSOT already defines three date regions:
    - before PIT coverage: pass-through, which is exactly DL-off;
    - inside PIT coverage: use the PIT score and conservatively reject a missing candidate;
    - after PIT coverage: fail when a candidate appears.

    Therefore an expanding-window model does not need to score dates that precede its
    earliest legal training date.  It must, however, overlap the optimizer Selection
    history and remain current through the latest Selection end.
    """

    if not bool(binary_pit.get("ready")):
        return binary_pit
    meta = dict(baseline_contract.get("meta") or {})
    first_oos = pd.Timestamp(str(meta.get("first_oos_date"))).normalize()
    last_oos = pd.Timestamp(str(meta.get("last_oos_date"))).normalize()
    train_months = int(meta.get("train_window_months") or 0)
    horizon_months = int(meta.get("oos_horizon_months") or 0)
    if train_months < 1 or horizon_months < 1:
        raise ValueError(
            "Baseline缺少合法train_window_months／oos_horizon_months，"
            "無法驗證Binary PIT coverage"
        )
    if first_oos > last_oos:
        raise ValueError("Baseline first_oos_date不可晚於last_oos_date")

    required_start = (first_oos - pd.DateOffset(months=train_months)).normalize()
    required_end = (last_oos - pd.Timedelta(days=1)).normalize()
    period = dict(binary_pit.get("score_period") or {})
    try:
        actual_start = pd.Timestamp(str(period.get("start"))).normalize()
        actual_end = pd.Timestamp(str(period.get("end"))).normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError("Binary PIT score_period不合法") from exc
    if pd.isna(actual_start) or pd.isna(actual_end) or actual_start > actual_end:
        raise ValueError("Binary PIT score_period不合法")
    if actual_end < required_end:
        raise ValueError(
            "Binary PIT尾端未覆蓋optimizer最新歷史Selection："
            f"required_through={required_end.date()}, actual_through={actual_end.date()}"
        )
    if actual_start > required_end:
        raise ValueError(
            "Binary PIT與optimizer歷史Selection完全沒有重疊："
            f"selection={required_start.date()}~{required_end.date()}, "
            f"pit={actual_start.date()}~{actual_end.date()}"
        )

    folds: list[dict[str, Any]] = []
    cursor = first_oos
    while cursor <= last_oos:
        selection_start = (cursor - pd.DateOffset(months=train_months)).normalize()
        selection_end = (cursor - pd.Timedelta(days=1)).normalize()
        total_days = int((selection_end - selection_start).days + 1)
        overlap_start = max(selection_start, actual_start)
        overlap_end = min(selection_end, actual_end)
        scored_days = (
            int((overlap_end - overlap_start).days + 1)
            if overlap_start <= overlap_end
            else 0
        )
        if scored_days == 0:
            coverage_mode = "bootstrap_fallback_only"
            overlap_period = {"start": None, "end": None}
        elif scored_days == total_days:
            coverage_mode = "full_score_history"
            overlap_period = {
                "start": str(overlap_start.date()),
                "end": str(overlap_end.date()),
            }
        else:
            coverage_mode = "partial_score_history"
            overlap_period = {
                "start": str(overlap_start.date()),
                "end": str(overlap_end.date()),
            }
        folds.append(
            {
                "oos_start": str(cursor.date()),
                "selection_start": str(selection_start.date()),
                "selection_end": str(selection_end.date()),
                "pit_overlap": overlap_period,
                "calendar_days": total_days,
                "pit_calendar_days": scored_days,
                "pre_pit_fallback_days": int(total_days - scored_days),
                "calendar_coverage_ratio": float(scored_days / total_days),
                "coverage_mode": coverage_mode,
            }
        )
        cursor = (cursor + pd.DateOffset(months=horizon_months)).normalize()

    total_days = int(sum(int(row["calendar_days"]) for row in folds))
    scored_days = int(sum(int(row["pit_calendar_days"]) for row in folds))
    mode_counts = {
        mode: int(sum(row["coverage_mode"] == mode for row in folds))
        for mode in (
            "bootstrap_fallback_only",
            "partial_score_history",
            "full_score_history",
        )
    }
    coverage = {
        "contract_version": 2,
        "p4_history_required": False,
        "optimizer_selection_period": {
            "start": str(required_start.date()),
            "end": str(required_end.date()),
        },
        "pit_score_period": {
            "start": str(actual_start.date()),
            "end": str(actual_end.date()),
        },
        "pre_coverage_policy": BINARY_PIT_PRE_COVERAGE_POLICY,
        "in_coverage_missing_policy": BINARY_PIT_IN_COVERAGE_MISSING_POLICY,
        "post_coverage_policy": BINARY_PIT_POST_COVERAGE_POLICY,
        "fold_count": int(len(folds)),
        "coverage_mode_counts": mode_counts,
        "weighted_calendar_coverage_ratio": float(scored_days / total_days),
        "folds": folds,
    }
    binary_pit = dict(binary_pit)
    # Keep the historical key for artifact readers, but its meaning is now an
    # audited Selection period rather than a 100% coverage requirement.
    binary_pit["optimizer_required_period"] = dict(
        coverage["optimizer_selection_period"]
    )
    binary_pit["optimizer_coverage"] = coverage
    return binary_pit


def build_min_roos_runtime_contract(*, root, args, baseline_contract, fold_overrides, model_artifact, arm_id, training_dl_enabled, binary_pit, dataset_inventory=None):
    """Resolve signed runtime inputs without publishing a source-content witness."""
    from services.market_data.research_execution_context import research_market_execution_identity as premarket_execution_identity
    reference_path = baseline_contract.get("path")
    payload = {
        "market_execution_inputs": premarket_execution_identity(root),
        "schema_version": SCHEMA_VERSION,
        "mode": "binary_dl_filter_min_roos_param_adaptation",
        "arm_id": str(arm_id),
        "training_dl_enabled": bool(training_dl_enabled),
        "dataset": str(args.dataset),
        "dataset_identity": (_build_source_data_inventory(root, args.dataset) if dataset_inventory is None else dict(dataset_inventory)),
        "parameter_reference": {
            "type": str(
                baseline_contract.get("reference_type")
                or "rolling_baseline_schedule"
            ),
            "path": (
                None
                if reference_path is None
                else project_relative_display_path(reference_path, project_root=root)
            ),
            "sha256": str(baseline_contract["sha256"]),
        },
        "rolling_policy": {key: baseline_contract["meta"][key] for key in ("window_mode", "first_oos_date", "last_oos_date", "train_window_months", "oos_horizon_months")},
        "trials_per_fold": int(args.trials_per_fold),
        "search_fields": list(_min_roos_search_fields(str(getattr(args, "strategy_id", "breakout")), getattr(args, "daily_search_profile", None))),
        "fixed_overrides_by_effective_date": fold_overrides,
        "binary_runtime": (
            None
            if not training_dl_enabled
            else {
                "filter_id": str(args.filter_id),
                "model_architecture": str(args.model_architecture),
                "experiment_profile": str(args.experiment_profile),
                "manifest_sha256": compute_file_sha256(model_artifact.paths.manifest_path),
            }
        ),
        "binary_pit": (
            None
            if not training_dl_enabled
            else {
                "manifest_sha256": binary_pit["manifest_sha256"],
                "scores_sha256": binary_pit["scores_sha256"],
                "score_period": binary_pit["score_period"],
                "optimizer_coverage": dict(binary_pit.get("optimizer_coverage") or {}),
            }
        ),
        "fixed_risk": float(args.fixed_risk),
        "max_position_cap_pct": float(args.max_position_cap_pct),
        "max_positions": int(args.max_positions),
        "rotation": str(args.rotation),
    }
    strategy_id = str(getattr(args, "strategy_id", "breakout"))
    if strategy_id != "breakout":
        payload["entry_strategy"] = strategy_id
    if strategy_id == "daily":
        # Runtime/implementation identity only; do not change the registered
        # scientific P20 fingerprint or invalidate unrelated P18/P19 studies.
        from strategies.daily.search_space import resolve_daily_search_profile
        prep_revision = resolve_daily_search_profile(
            getattr(args, "daily_search_profile", None)
        ).get("optimizer_trial_prep_revision")
        if prep_revision is not None:
            payload["optimizer_trial_prep_revision"] = str(prep_revision)
    optimizer_search_protocol = str(getattr(args, "optimizer_search_protocol", "") or "").strip()
    if optimizer_search_protocol:
        from services.optimizer.validation_budget_refit import resolve_validation_budget_spec

        payload["optimizer_search_protocol"] = optimizer_search_protocol
        payload["validation_budget_refit"] = resolve_validation_budget_spec(
            int(args.trials_per_fold), protocol_id=optimizer_search_protocol
        ).as_dict()
        payload["parameter_set_identity"] = str(
            getattr(args, "parameter_set_identity", "PARAM-P5") or "PARAM-P5"
        )
    payload["runtime_identity_sha256"] = _canonical_hash(payload)
    return payload


def _runtime_contract(*, root, args, baseline_contract, fold_overrides, model_artifact, arm_id, training_dl_enabled, binary_pit, dataset_inventory=None):
    """Producer compatibility adapter; source-witness publication stays explicit here."""
    inventory = build_source_data_inventory(root, args.dataset) if dataset_inventory is None else dataset_inventory
    return build_min_roos_runtime_contract(
        root=root, args=args, baseline_contract=baseline_contract, fold_overrides=fold_overrides,
        model_artifact=model_artifact, arm_id=arm_id, training_dl_enabled=training_dl_enabled,
        binary_pit=binary_pit, dataset_inventory=inventory,
    )


def inspect_min_roos_params(*, path, baseline_contract, fold_overrides, args, training_dl_enabled, arm_id) -> ValidatedStrategyParameters:
    """Read and validate; return a normalized migration candidate without writing."""
    payload = _load_json(path)
    if payload is None:
        raise FileNotFoundError(f"{arm_id} optimizer未產生參數工件: {path}")
    original = copy.deepcopy(payload)
    meta = dict(payload.get("meta") or {})
    for key in ("first_oos_date", "last_oos_date"):
        try:
            actual_month = pd.Timestamp(str(meta.get(key))).to_period("M")
            expected_month = pd.Timestamp(
                str(baseline_contract["meta"].get(key))
            ).to_period("M")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{arm_id}參數fold schedule不合法: {key}") from exc
        if actual_month != expected_month:
            raise ValueError(f"{arm_id}參數fold schedule不一致: {key}")
    for key in ("train_window_months", "oos_horizon_months"):
        if int(meta.get(key, 0) or 0) != int(
            baseline_contract["meta"].get(key, 0) or 0
        ):
            raise ValueError(f"{arm_id}參數fold schedule不一致: {key}")
    if int(meta.get("trials_per_fold", 0) or 0) != int(args.trials_per_fold):
        raise ValueError(f"{arm_id}參數trials／fold與目前要求不一致")
    members_by_date = dict(payload.get("params_ensemble_by_effective_date") or {})
    for effective_date, expected_fixed in fold_overrides.items():
        members = list(members_by_date.get(effective_date) or [])
        if not members:
            raise ValueError(f"{arm_id}參數缺少effective date: {effective_date}")
        for member in members:
            params = dict((member or {}).get("params") or {})
            for field_name, expected in expected_fixed.items():
                actual = params.get(field_name)
                matched = (
                    actual is not None and math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
                    if isinstance(expected, float)
                    else actual == expected
                )
                if not matched:
                    raise ValueError(
                        f"{arm_id}固定契約未落入active params: date={effective_date}, field={field_name}, actual={actual!r}, expected={expected!r}"
                    )
            for field_name in _min_roos_search_fields(str(getattr(args, "strategy_id", "breakout")), getattr(args, "daily_search_profile", None)):
                if field_name not in params:
                    raise ValueError(f"{arm_id}缺少Min ROOS搜尋欄位: {effective_date}/{field_name}")
    seed_ensemble_policy = dict(getattr(args, "seed_ensemble_policy_override", None) or {})
    if seed_ensemble_policy:
        payload = _recover_selection_full_roos_single_seed_metadata(
            path=Path(path),
            payload=payload,
            expected_policy=seed_ensemble_policy,
        )
        requested = dict((payload.get("meta") or {}).get("requested_random_seed_ensemble") or {})
        for key in ("enabled", "seed_count", "min_agree", "seed_mode", "resolved_seeds"):
            expected = seed_ensemble_policy.get(key)
            actual = requested.get(key)
            if key == "resolved_seeds":
                expected = list(expected or [])
                actual = list(actual or [])
            if actual != expected:
                raise ValueError(
                    f"{arm_id} Min ROOS seed ensemble contract不一致: "
                    f"field={key}, expected={expected!r}, actual={actual!r}"
                )
    existing_adaptation = dict(
        payload.get("breakout_quality_param_adaptation") or {}
    )
    expected_adaptation = _min_roos_adaptation_contract(
        arm_id=str(arm_id),
        training_dl_enabled=bool(training_dl_enabled),
        strategy_id=str(getattr(args, "strategy_id", "breakout")),
        daily_search_profile=getattr(args, "daily_search_profile", None),
    )
    if existing_adaptation and existing_adaptation != expected_adaptation:
        raise ValueError(
            f"{arm_id}參數工件仍是舊Min ROOS語意，不得重用: "
            f"adaptation={existing_adaptation!r}"
        )
    payload["breakout_quality_param_adaptation"] = expected_adaptation
    return _parameter_validation_result(original, payload)


def validate_min_roos_params(**kwargs) -> dict[str, Any]:
    """Compatibility payload view of the read-only validation result."""
    return inspect_min_roos_params(**kwargs).payload


_validate_min_roos_params = validate_min_roos_params


def _reuse_existing_min_roos_params_if_compatible(
    *,
    prior_preflight,
    contract,
    params_path,
    baseline_contract,
    fold_overrides,
    args,
    training_dl_enabled,
    arm_id,
):
    """Reuse a completed Min ROOS artifact after post-run validation failure.

    The preflight identity proves the optimizer was launched under the current
    five-field Min ROOS contract.  The parameter payload is then fully validated
    against current fixed overrides, trials and month-bucket rolling schedule.
    This allows recovery from failures that occurred only while stamping or
    validating the completed artifact, without repeating the expensive rolling
    optimization.
    """

    if not isinstance(prior_preflight, dict):
        return None
    if str(prior_preflight.get("runtime_identity_sha256") or "") != str(
        contract.get("runtime_identity_sha256") or ""
    ):
        return None
    if not Path(params_path).is_file():
        return None
    try:
        return _validate_min_roos_params(
            path=params_path,
            baseline_contract=baseline_contract,
            fold_overrides=fold_overrides,
            args=args,
            training_dl_enabled=training_dl_enabled,
            arm_id=arm_id,
        )
    except (FileNotFoundError, ValueError):
        return None


def _temporary_environment(values: dict[str, str]):
    return temporary_process_environment(values)


def _resolve_optimizer_arm_requested_policy_params_path(
    *, root: Path, args, active_param_dir: Path, canonical_family: str | None
) -> Path:
    policy_name = str(getattr(args, "param_policy", "") or "").strip()
    policy_spec = PARAM_POLICY_SPECS.get(policy_name)
    if not isinstance(policy_spec, dict):
        raise ValueError(f"不支援的策略參數policy: {policy_name!r}")
    if canonical_family:
        from core.strategy_param_artifacts import resolve_strategy_param_artifact_path

        return resolve_strategy_param_artifact_path(
            root,
            family=str(canonical_family),
            evaluation_mode="rolling",
            policy=policy_name,
        )
    return active_param_dir / str(policy_spec["filename"])


def _run_optimizer_arm(*, root, args, settings, baseline_contract, model_artifact, output_dir, arm_id, training_dl_enabled, binary_pit):
    canonical_family = str(getattr(args, "canonical_strategy_param_family", "") or "").strip().lower()
    canonical_current = bool(canonical_family) and str(arm_id) == "P2" and not bool(training_dl_enabled)
    if canonical_current:
        from core.strategy_param_artifacts import resolve_strategy_param_dir

        active_param_dir = resolve_strategy_param_dir(
            root, family=canonical_family, evaluation_mode="rolling"
        )
        arm_dir = active_param_dir
        optimizer_output_dir = active_param_dir / "optimizer_runtime"
    else:
        arm_dir = output_dir / ("p3_dl_on_trained" if training_dl_enabled else "p2_dl_off_trained")
        if training_dl_enabled and args.p3_variant not in (None, ""):
            arm_dir = arm_dir / str(args.p3_variant)
        active_param_dir = arm_dir / "active_params"
        optimizer_output_dir = arm_dir / "optimizer_runtime"
    active_param_dir.mkdir(parents=True, exist_ok=True)
    fold_overrides = build_min_roos_fold_overrides(
        baseline_contract=baseline_contract, args=args, training_dl_enabled=training_dl_enabled
    )
    contract = _runtime_contract(
        root=root,
        args=args,
        baseline_contract=baseline_contract,
        fold_overrides=fold_overrides,
        model_artifact=model_artifact,
        arm_id=arm_id,
        training_dl_enabled=training_dl_enabled,
        binary_pit=binary_pit,
    )
    preflight_path = arm_dir / ("optimizer_preflight.json" if canonical_current else "rolling_preflight.json")
    params_path = _resolve_optimizer_arm_requested_policy_params_path(
        root=root,
        args=args,
        active_param_dir=active_param_dir,
        canonical_family=(canonical_family if canonical_current else None),
    )
    prior = _load_json(preflight_path)
    reused_params_payload = _reuse_existing_min_roos_params_if_compatible(
        prior_preflight=prior,
        contract=contract,
        params_path=params_path,
        baseline_contract=baseline_contract,
        fold_overrides=fold_overrides,
        args=args,
        training_dl_enabled=training_dl_enabled,
        arm_id=arm_id,
    )
    reusable = reused_params_payload is not None
    coverage_path = arm_dir / "binary_pit_optimizer_coverage.csv"
    if training_dl_enabled:
        coverage_rows = []
        for raw_row in list(
            dict(binary_pit.get("optimizer_coverage") or {}).get("folds") or []
        ):
            row = dict(raw_row)
            overlap = dict(row.pop("pit_overlap", {}) or {})
            row["pit_overlap_start"] = overlap.get("start")
            row["pit_overlap_end"] = overlap.get("end")
            coverage_rows.append(row)
        pd.DataFrame(coverage_rows).to_csv(
            coverage_path, index=False, encoding="utf-8-sig"
        )
    _write_json(
        preflight_path,
        {
            **contract,
            "status": f"{arm_id}_PREFLIGHT_PASS",
            "binary_pit_optimizer_coverage_path": (
                project_relative_display_path(coverage_path, project_root=root)
                if training_dl_enabled
                else None
            ),
            "created_at": get_taipei_now().isoformat(),
        },
    )
    if not reusable:
        base_policy = build_rolling_base_policy(root=root, baseline_contract=baseline_contract)
        base_policy.update({"adaptation_scope": f"binary_dl_filter_min_roos_{arm_id.lower()}", "evaluation_scope": "rolling_selection_diagnostic"})
        strategy_id = str(getattr(args, "strategy_id", "breakout"))
        filter_profile = canonical_family or "min"
        if strategy_id == "daily" and getattr(args, "daily_search_profile", None) is not None:
            from strategies.daily.search_space import resolve_daily_search_profile
            filter_profile = resolve_daily_search_profile(args.daily_search_profile)["filter_profile"]
        runtime_scientific_contract = build_strategy_param_runtime_scientific_contract(
            root,
            strategy_id=strategy_id,
            filter_profile=filter_profile,
            parameter_policy=str(args.param_policy),
            dataset_profile=str(args.dataset),
            schedule_start_date=str(baseline_contract["meta"]["first_oos_date"]),
            coverage_end_date=str(baseline_contract["meta"]["last_oos_date"]),
            train_window_months=int(baseline_contract["meta"]["train_window_months"]),
            oos_horizon_months=int(baseline_contract["meta"]["oos_horizon_months"]),
            fitting={
                "enabled": False,
                "seed_count": 1,
                "seeds": [int(settings.seed)],
                "generator_seed": int(settings.seed),
                "min_agree": 1,
                "trials_per_seed": int(args.trials_per_fold),
            },
            validation={"enabled": False},
            daily_search_profile=getattr(args, "daily_search_profile", None),
            execution_overrides={
                "max_positions": int(args.max_positions),
                "rotation": str(args.rotation),
                "fixed_risk": float(args.fixed_risk),
                "max_position_cap_pct": float(args.max_position_cap_pct),
            },
            references={
                "parameter_set_identity": str(getattr(args, "parameter_set_identity", arm_id) or arm_id),
                "optimizer_search_protocol": str(getattr(args, "optimizer_search_protocol", "") or ""),
                "legacy_arm_id": str(arm_id),
            },
        )
        session_spec = {
            "output_dir": str((optimizer_output_dir / "sessions").resolve()),
            FOLD_FIXED_STRATEGY_OVERRIDES_KEY: fold_overrides,
            "runtime_cache_identity": contract["runtime_identity_sha256"],
            "strategy_param_scientific_contract": runtime_scientific_contract,
            "optimizer_fixed_tp_percent": OPTIMIZER_FIXED_TP_PERCENT,
            "train_max_positions": int(args.max_positions),
            "train_enable_rotation": str(args.rotation) == "on",
        }
        env_values = {}
        if strategy_id == "daily":
            if training_dl_enabled:
                raise ValueError("Daily Min Optimizer does not train a DL-dependent parameter search")
            session_spec["runtime_context_spec"] = {
                "module": "core.portfolio_entry_policy",
                "callable": "optimizer_unscored_daily_entry_context",
                "kwargs": {},
            }
        if training_dl_enabled:
            session_spec["runtime_context_spec"] = {
                "module": "filters.breakout_quality.runtime",
                "callable": "breakout_quality_filter_source_context",
                "kwargs": {
                    "score_source": BINARY_PIT_SCORE_SOURCE,
                    "manifest_path": binary_pit["manifest_absolute"],
                    "scores_path": binary_pit["scores_absolute"],
                },
            }
            env_values = {
                "BREAKOUT_QUALITY_FILTER_SCORE_SOURCE": BINARY_PIT_SCORE_SOURCE,
                "BREAKOUT_QUALITY_BINARY_PIT_MANIFEST": binary_pit["manifest_absolute"],
                "BREAKOUT_QUALITY_BINARY_PIT_SCORES": binary_pit["scores_absolute"],
            }
        outer_environ = dict(os.environ)
        outer_environ.update(env_values)
        outer_environ["V16_MODELS_DIR"] = resolve_models_dir(str(root))
        outer_environ["OPTIMIZER_OUTER_ROLLING_STUDY_STORAGE"] = "sqlite"
        outer_environ["OPTIMIZER_ROLLING_RESUME_EXISTING_STUDIES"] = (
            "1" if bool(args.resume_parameter_training) else "0"
        )
        with _temporary_environment(env_values):
            exit_code = run_outer_rolling_oos(
                argv=build_outer_rolling_argv(
                    args=args,
                    baseline_contract=baseline_contract,
                    oos_end_cap_date=getattr(args, "oos_end_cap_date", None),
                ),
                environ=outer_environ,
                project_root=str(root),
                output_dir=str(optimizer_output_dir),
                base_policy=base_policy,
                selected_data_dir=get_dataset_dir(str(root), args.dataset),
                dataset_label=str(args.dataset),
                load_all_raw_data=load_all_raw_data,
                optimizer_required_min_rows=(
                    get_breakout_optimizer_required_min_rows()
                    if strategy_id == "breakout" else LOAD_DATA_MIN_ROWS
                ),
                build_optimizer_session=build_optimizer_session,
                create_optimizer_study=create_optimizer_study,
                ensure_study_effective_policy_compatible=ensure_study_effective_policy_compatible,
                configure_optuna_logging=configure_optuna_logging,
                optimizer_seed=int(settings.seed),
                optimizer_session_spec=session_spec,
                default_trials=int(args.trials_per_fold),
                timing_mode=False,
                paramset_models_dir=str(active_param_dir.resolve()),
                canonical_strategy_param_family=(canonical_family if canonical_current else None),
                seed_ensemble_policy_override=(
                    None if getattr(args, "seed_ensemble_policy_override", None) is None
                    else dict(args.seed_ensemble_policy_override)
                ),
                output_files_title=str(
                    getattr(args, "optimizer_output_title", "💾 輸出檔案")
                    or "💾 輸出檔案"
                ),
            )
        if int(exit_code) != 0:
            raise RuntimeError(f"{arm_id} Min ROOS rolling optimizer失敗: {exit_code}")
    params_payload = (
        reused_params_payload
        if reused_params_payload is not None
        else _validate_min_roos_params(
            path=params_path,
            baseline_contract=baseline_contract,
            fold_overrides=fold_overrides,
            args=args,
            training_dl_enabled=training_dl_enabled,
            arm_id=arm_id,
        )
    )
    params_payload = publish_validated_strategy_params(params_path, params_payload)
    summary = {
        "parameter_set": arm_id,
        "training_dl_enabled": bool(training_dl_enabled),
        "status": "COMPLETED",
        "search_fields": list(_min_roos_search_fields(str(getattr(args, "strategy_id", "breakout")), getattr(args, "daily_search_profile", None))),
        "folds": int(dict(params_payload.get("summary") or {}).get("folds", 0) or 0),
        "trials_per_fold": int(args.trials_per_fold),
        "optimizer_search_reused": bool(reusable),
        "runtime_identity_sha256": contract["runtime_identity_sha256"],
        "binary_pit_optimizer_coverage": (
            None
            if not training_dl_enabled
            else dict(binary_pit.get("optimizer_coverage") or {})
        ),
    }
    _write_json(arm_dir / "rolling_optimizer_summary.json", summary)
    return {"params_path": params_path, "summary": summary, "contract": contract}


def restore_selection_historical_p2_from_completed_strategy_compare(
    *,
    project_root=PROJECT_ROOT,
    output_root: str,
    output_roots: tuple[str, ...] | None = None,
    dataset: str,
    param_policy: str,
    start_date: str,
    end_date: str,
    max_positions: int,
    rotation: str,
    quiet: bool = False,
) -> dict[str, Any] | None:
    """Restore byte-identical historical P2 params from a completed formal pair.

    A completed Strategy Compare pair stores the full no-filter rolling parameter
    payload together with the SHA256 of the source parameter file.  Recovery is
    accepted only when current immutable comparison settings match and serializing
    that payload with the canonical P2 writer reproduces the recorded SHA exactly.
    No historical model or optimizer artifact is inferred from report text.
    """

    root = Path(project_root).resolve()
    raw_output_roots = tuple(output_roots or (str(output_root),))
    runs_roots: list[Path] = []
    for raw_output_root in raw_output_roots:
        output_base = Path(str(raw_output_root))
        if output_base.is_absolute() or ".." in output_base.parts:
            raise ValueError("Strategy Compare output_root必須是專案root相對路徑")
        runs_root = root / output_base / "runs"
        if runs_root.is_dir() and runs_root not in runs_roots:
            runs_roots.append(runs_root)
    target_path = root / TRADE_PATH_HISTORICAL_TEACHER_PARAMS_RELATIVE_PATH
    if target_path.is_file() or not runs_roots:
        return None

    expected_period = {"start": str(start_date), "end": str(end_date)}
    expected_contract = {
        "mode": "min_roos_training",
        "parameter_set": "P2_HISTORY",
        "search_fields": list(MIN_ROOS_SEARCH_FIELDS),
        "fixed_rule_contract": "all_rule_filters_off",
        "training_dl_enabled": False,
    }
    run_dirs = sorted(
        (
            path
            for runs_root in runs_roots
            for path in runs_root.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    for run_dir in run_dirs:
        run_payload = _load_json(run_dir / "strategy_comparison.json")
        if not isinstance(run_payload, dict) or str(run_payload.get("status") or "") != "COMPLETED":
            continue
        settings_payload = dict(run_payload.get("settings") or {})
        if (
            str(settings_payload.get("dataset") or "") != str(dataset)
            or str(settings_payload.get("param_policy") or "") != str(param_policy)
            or int(settings_payload.get("max_positions") or 0) != int(max_positions)
            or str(settings_payload.get("rotation") or "") != str(rotation)
            or dict(run_payload.get("comparison_period") or {}) != expected_period
        ):
            continue
        stored_param_sources = dict(settings_payload.get("parameter_sources") or {})
        stored_selection = dict(stored_param_sources.get("selection_min_roos") or {})
        if not stored_selection:
            continue
        pairs = dict(run_payload.get("pairs") or {})
        for pair_payload in pairs.values():
            if not isinstance(pair_payload, dict):
                continue
            metadata = dict(pair_payload.get("metadata") or {})
            # New Strategy Compare metadata stores runtime-scientific identity in
            # ``params_file_sha256`` and exact publication bytes separately. Historical
            # P2 restoration is a byte-preserving recovery path, so prefer the raw
            # source-file SHA while retaining compatibility with older reports.
            source_sha = str(
                metadata.get("params_source_file_sha256")
                or metadata.get("params_file_sha256")
                or ""
            ).strip().lower()
            candidate = metadata.get("no_filter_params")
            if not source_sha or not isinstance(candidate, dict):
                continue
            adaptation = dict(candidate.get("breakout_quality_param_adaptation") or {})
            if any(adaptation.get(key) != value for key, value in expected_contract.items()):
                continue
            candidate_text = (
                json.dumps(
                    candidate,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                    default=str,
                )
                + "\n"
            )
            candidate_sha = hashlib.sha256(candidate_text.encode("utf-8")).hexdigest()
            if candidate_sha != source_sha:
                continue
            try:
                validate_selection_historical_baseline_period(
                    payload=candidate, meta=dict(candidate.get("meta") or {})
                )
                policy = _validate_requested_param_policy(
                    {"kind": "rolling_active_param_ensemble", "payload": candidate},
                    str(param_policy),
                )
            except (ValueError, KeyError, TypeError):
                continue
            if int(policy.get("member_count_min") or 0) != 1 or int(policy.get("member_count_max") or 0) != 1:
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(candidate_text, encoding="utf-8")
            if compute_file_sha256(target_path) != source_sha:
                target_path.unlink(missing_ok=True)
                continue
            if not quiet:
                print(
                    "Selection historical P2已由completed Strategy Compare pair原樣恢復 "
                    f"| source={project_relative_display_path(run_dir, project_root=root)} "
                    f"| sha256={source_sha[:12]}"
                )
            return {
                "params_path": target_path,
                "params_sha256": source_sha,
                "source_run_dir": run_dir,
                "recovery_mode": "completed_strategy_pair_exact_sha",
            }
    return None


def _build_min_roos_schedule_contract(
    *,
    first_oos_date: str,
    last_oos_date: str,
    train_window_months: int,
    oos_months: int,
) -> dict[str, Any]:
    """Build an in-memory rolling schedule reference for canonical Min ROOS.

    Min ROOS does not need a separately optimized full-strategy baseline.  The
    only trainable dimensions are ``MIN_ROOS_SEARCH_FIELDS``; every other
    optimizer dimension is frozen from canonical config/schema defaults by
    ``build_min_roos_fold_overrides``.
    """

    return build_min_roos_schedule_contract(
        first_oos_date=first_oos_date, last_oos_date=last_oos_date,
        train_window_months=train_window_months, oos_months=oos_months,
    )


def _resolve_selection_historical_oos_period(
    first_oos_date: str | None,
    last_oos_date: str | None,
) -> tuple[str, str]:
    """Resolve a Selection historical parameter source's own canonical coverage.

    Strategy Compare profiles may leave their runtime comparison period on auto.
    That must not be serialized as the literal string ``"None"`` or used to
    redefine the historical parameter-training schedule.  When both values are
    absent, the source retains the canonical Selection 2014-2020 coverage; an
    actual runtime comparison subset is resolved later from ready DL artifacts.
    """

    if first_oos_date in (None, "") and last_oos_date in (None, ""):
        return (
            TRADE_PATH_SELECTION_BASELINE_FIRST_OOS_DATE,
            TRADE_PATH_SELECTION_BASELINE_LAST_OOS_DATE,
        )
    if first_oos_date in (None, "") or last_oos_date in (None, ""):
        raise ValueError("Selection historical參數期間起訖必須同時設定或同時留空")
    return str(first_oos_date), str(last_oos_date)


def prepare_selection_historical_p2_params(
    *,
    project_root=PROJECT_ROOT,
    dataset: str,
    param_policy: str,
    trials_per_fold: int,
    max_positions: int,
    rotation: str,
    fixed_risk: float,
    max_position_cap_pct: float,
    optimizer_seed: int,
    resume_parameter_training: bool = True,
    quiet: bool = False,
    comparison_output_root: str = "outputs/strategy_compare",
    comparison_output_roots: tuple[str, ...] | None = None,
    recover_completed_strategy_compare: bool = True,
    first_oos_date: str | None = TRADE_PATH_SELECTION_BASELINE_FIRST_OOS_DATE,
    last_oos_date: str | None = TRADE_PATH_SELECTION_BASELINE_LAST_OOS_DATE,
    train_window_months: int = TRADE_PATH_SELECTION_BASELINE_TRAIN_WINDOW_MONTHS,
    oos_months: int = TRADE_PATH_SELECTION_BASELINE_OOS_MONTHS,
    output_relative_dir: str | Path | None = None,
    build_context_label: str = "Selection",
    optimizer_output_title: str = "💾 輸出檔案",
    parameter_set_identity: str | None = None,
    seed_ensemble_policy_override: dict | None = None,
    oos_end_cap_date: str | None = None,
    strategy_id: str = "breakout",
    daily_search_profile: str | None = None,
):
    """Build/reuse Selection Min ROOS with one canonical rolling optimization.

    No full-strategy historical baseline is trained first.  The rolling search
    directly optimizes ``high_len`` plus the four ATR fields while every other
    optimizer dimension is frozen from canonical config/schema defaults.

    ``recover_completed_strategy_compare`` is a historical-compatibility policy,
    not a path convention.  Current canonical/benchmark producers disable it
    explicitly so Optimizer work directories are never smuggled through the
    Strategy Compare relative ``output_root`` contract as fake recovery roots.
    """

    root = Path(project_root).resolve()
    search_fields = _min_roos_search_fields(str(strategy_id), daily_search_profile)
    if strategy_id == "daily" and recover_completed_strategy_compare:
        raise ValueError("Daily Min cannot recover Breakout-only completed Strategy Compare artifacts")
    if not isinstance(recover_completed_strategy_compare, bool):
        raise ValueError("recover_completed_strategy_compare必須是bool")
    resolved_first_oos_date, resolved_last_oos_date = _resolve_selection_historical_oos_period(
        first_oos_date, last_oos_date
    )
    if bool(recover_completed_strategy_compare):
        recovered = restore_selection_historical_p2_from_completed_strategy_compare(
            project_root=root,
            output_root=str(comparison_output_root),
            output_roots=tuple(comparison_output_roots or (str(comparison_output_root),)),
            dataset=str(dataset),
            param_policy=str(param_policy),
            start_date=resolved_first_oos_date,
            end_date=resolved_last_oos_date,
            max_positions=int(max_positions),
            rotation=str(rotation),
            quiet=bool(quiet),
        )
        if recovered is not None:
            return {
                "params_path": Path(recovered["params_path"]),
                "summary": {
                    "parameter_set": "P2_HISTORY",
                    "status": "RECOVERED_FROM_COMPLETED_STRATEGY_PAIR",
                    "recovery_mode": recovered["recovery_mode"],
                    "params_sha256": recovered["params_sha256"],
                },
                "contract": {
                    "status": "RECOVERED_FROM_COMPLETED_STRATEGY_PAIR",
                    "source_run_dir": project_relative_display_path(
                        Path(recovered["source_run_dir"]), project_root=root
                    ),
                },
            }

    schedule_contract = build_min_roos_schedule_contract(
        first_oos_date=resolved_first_oos_date,
        last_oos_date=resolved_last_oos_date,
        train_window_months=int(train_window_months),
        oos_months=int(oos_months),
        strategy_id=strategy_id,
        daily_search_profile=daily_search_profile,
    )
    args = SimpleNamespace(
        dataset=str(dataset),
        filter_id=TRADE_PATH_BASE_FILTER_ID,
        model_architecture="inception_time_v1",
        experiment_profile="selection_historical_p2",
        param_policy=str(param_policy),
        trials_per_fold=int(trials_per_fold),
        max_positions=int(max_positions),
        rotation=str(rotation),
        fixed_risk=float(fixed_risk),
        max_position_cap_pct=float(max_position_cap_pct),
        p3_variant=None,
        resume_parameter_training=bool(resume_parameter_training),
        quiet=bool(quiet),
        optimizer_output_title=str(optimizer_output_title),
        parameter_set_identity=str(parameter_set_identity or "P2_HISTORY"),
        oos_end_cap_date=oos_end_cap_date,
        seed_ensemble_policy_override=(
            None if seed_ensemble_policy_override is None else dict(seed_ensemble_policy_override)
        ),
        strategy_id=str(strategy_id),
        daily_search_profile=daily_search_profile,
    )
    settings = SimpleNamespace(seed=int(optimizer_seed))
    if not quiet:
        print(
            f"{str(build_context_label)} Min策略參數缺少／過期；自動建立／接續rolling schedule "
            f"| period={schedule_contract['meta']['first_oos_date']}~"
            f"{schedule_contract['meta']['last_oos_date']} "
            f"| train={int(train_window_months)}m "
            f"| oos={int(oos_months)}m "
            f"| trials={int(trials_per_fold)}/fold "
            f"| strategy={strategy_id} | search={','.join(search_fields)}"
        )
    resolved_output_dir = (
        root / TRADE_PATH_HISTORICAL_TEACHER_RELATIVE_DIR
        if output_relative_dir in (None, "")
        else (Path(output_relative_dir) if Path(output_relative_dir).is_absolute() else root / Path(output_relative_dir))
    )
    return _run_optimizer_arm(
        root=root,
        args=args,
        settings=settings,
        baseline_contract=schedule_contract,
        model_artifact=None,
        output_dir=resolved_output_dir,
        arm_id=(str(parameter_set_identity) if parameter_set_identity else "P2_HISTORY"),
        training_dl_enabled=False,
        binary_pit=None,
    )


def _prepare_extending_roos_params(
    *,
    project_root,
    param_policy: str,
    historical_params_path: str,
    current_params_path: str,
    output_relative_dir: str | Path,
    display_name: str,
    builder_type: str,
    parameter_set: str,
    search_fields: tuple[str, ...],
    output_adaptation: dict[str, Any],
    required_fixed_rule_contract: str | None,
    quiet: bool,
):
    """Stitch two existing PIT-safe rolling parameter schedules without re-optimizing."""

    root = Path(project_root).resolve()
    policy_spec = PARAM_POLICY_SPECS.get(str(param_policy))
    if policy_spec is None:
        raise ValueError(f"Extending {display_name}不支援param_policy: {param_policy}")
    param_filename = str(policy_spec["filename"])

    def resolve(raw: str) -> Path:
        rendered = str(raw).format(param_filename=param_filename)
        path = Path(rendered)
        return path if path.is_absolute() else root / path

    historical_path = resolve(historical_params_path)
    current_path = resolve(current_params_path)
    if not historical_path.is_file() or not current_path.is_file():
        missing = [
            project_relative_display_path(path, project_root=root)
            for path in (historical_path, current_path)
            if not path.is_file()
        ]
        raise FileNotFoundError(
            f"Extending {display_name} stitch缺少既有source: " + ", ".join(missing)
        )

    historical_payload = _load_json(historical_path)
    current_payload = _load_json(current_path)
    if not isinstance(historical_payload, dict) or not isinstance(current_payload, dict):
        raise ValueError(f"Extending {display_name} source必須是合法JSON object")
    historical_source = _load_param_source(historical_path)
    current_source = _load_param_source(current_path)
    historical_policy = _validate_requested_param_policy(historical_source, str(param_policy))
    current_policy = _validate_requested_param_policy(current_source, str(param_policy))
    for label, policy in (("historical", historical_policy), ("current", current_policy)):
        if int(policy.get("member_count_min") or 0) != 1 or int(policy.get("member_count_max") or 0) != 1:
            raise ValueError(
                f"Extending {display_name} {label} source每個effective date必須恰有1個member"
            )

    historical_meta = dict(historical_payload.get("meta") or {})
    current_meta = dict(current_payload.get("meta") or {})
    for field in ("train_window_months", "oos_horizon_months"):
        if int(historical_meta.get(field) or 0) != int(current_meta.get(field) or 0):
            raise ValueError(
                f"Extending {display_name}兩段rolling contract不一致: "
                f"{field}={historical_meta.get(field)!r}/{current_meta.get(field)!r}"
            )
    if str(historical_meta.get("window_mode") or "fixed") != str(current_meta.get("window_mode") or "fixed"):
        raise ValueError(f"Extending {display_name}兩段window_mode不一致")

    def validate_adaptation(label: str, payload: dict[str, Any]) -> None:
        adaptation = dict(payload.get("breakout_quality_param_adaptation") or {})
        if not adaptation:
            return
        actual_fields = list(adaptation.get("search_fields") or [])
        if actual_fields and actual_fields != list(search_fields):
            raise ValueError(f"Extending {display_name} {label} search_fields不一致")
        if bool(adaptation.get("training_dl_enabled")):
            raise ValueError(f"Extending {display_name} {label}不得以DL訓練參數")
        if required_fixed_rule_contract is not None:
            actual_rule_contract = str(adaptation.get("fixed_rule_contract") or "")
            if actual_rule_contract and actual_rule_contract != required_fixed_rule_contract:
                raise ValueError(f"Extending {display_name} {label} rule contract不一致")
        if display_name == "Full ROOS":
            actual_search_hash = str(adaptation.get("search_space_sha256") or "")
            expected_search_hash = _canonical_hash(BREAKOUT_OPTIMIZER_SEARCH_SPACE)
            if actual_search_hash and actual_search_hash != expected_search_hash:
                raise ValueError(f"Extending Full ROOS {label} search-space identity不一致")

    validate_adaptation("historical", historical_payload)
    validate_adaptation("current", current_payload)

    historical_mapping = dict(historical_payload.get("params_ensemble_by_effective_date") or {})
    current_mapping = dict(current_payload.get("params_ensemble_by_effective_date") or {})
    if not historical_mapping or not current_mapping:
        raise ValueError(f"Extending {display_name} source缺少params_ensemble_by_effective_date")

    historical_coverage_start, historical_coverage_end = get_active_param_ensemble_date_range(
        historical_payload
    )
    current_coverage_start, current_coverage_end = get_active_param_ensemble_date_range(
        current_payload
    )
    historical_end = pd.Timestamp(historical_coverage_end).normalize()
    current_start = pd.Timestamp(current_coverage_start).normalize()
    current_end = pd.Timestamp(current_coverage_end).normalize()
    if (
        pd.isna(historical_end)
        or pd.isna(current_start)
        or pd.isna(current_end)
        or current_end <= historical_end
    ):
        raise ValueError(f"Extending {display_name} source period不合法")
    transition = (historical_end.to_period("M").start_time + pd.DateOffset(months=1)).normalize()
    if current_start > transition:
        raise ValueError(
            f"Extending {display_name}兩段coverage有缺口: "
            f"historical_end={historical_coverage_end}, current_start={current_coverage_start}"
        )

    combined: dict[str, Any] = {}
    for date_text, members in historical_mapping.items():
        date = pd.Timestamp(str(date_text)).normalize()
        if date < transition:
            combined[date.strftime("%Y-%m-%d")] = copy.deepcopy(members)
    for date_text, members in current_mapping.items():
        date = pd.Timestamp(str(date_text)).normalize()
        if date >= transition:
            combined[date.strftime("%Y-%m-%d")] = copy.deepcopy(members)
    if not combined:
        raise ValueError(f"Extending {display_name} stitch沒有可用effective dates")

    horizon = int(historical_meta.get("oos_horizon_months") or 0)
    if horizon < 1:
        raise ValueError(f"Extending {display_name} oos_horizon_months必須>=1")
    observed = tuple(sorted(pd.Timestamp(value).normalize() for value in combined))
    expected = []
    cursor = observed[0]
    while cursor <= observed[-1]:
        expected.append(cursor)
        cursor = (cursor + pd.DateOffset(months=horizon)).normalize()
    if tuple(expected) != observed:
        raise ValueError(
            f"Extending {display_name} stitch effective-date chain有缺口: "
            f"observed={[x.strftime('%Y-%m-%d') for x in observed]}"
        )

    output_dir = Path(output_relative_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    params_path = output_dir / "active_params" / param_filename
    manifest_path = output_dir / "extending_stitch_manifest.json"
    historical_sha = compute_file_sha256(historical_path)
    current_sha = compute_file_sha256(current_path)

    payload = copy.deepcopy(historical_payload)
    payload["params_ensemble_by_effective_date"] = {
        key: combined[key] for key in sorted(combined)
    }

    def stitch_optional_mapping(field_name: str) -> None:
        historical_values = historical_payload.get(field_name)
        current_values = current_payload.get(field_name)
        if not isinstance(historical_values, dict) and not isinstance(current_values, dict):
            return
        merged: dict[str, Any] = {}
        for raw_key, raw_value in dict(historical_values or {}).items():
            try:
                key_date = pd.Timestamp(str(raw_key)).normalize()
            except (TypeError, ValueError):
                continue
            if key_date < transition:
                merged[str(raw_key)] = copy.deepcopy(raw_value)
        for raw_key, raw_value in dict(current_values or {}).items():
            try:
                key_date = pd.Timestamp(str(raw_key)).normalize()
            except (TypeError, ValueError):
                continue
            if key_date >= transition:
                merged[str(raw_key)] = copy.deepcopy(raw_value)
        if merged:
            payload[field_name] = merged

    stitch_optional_mapping("params_by_effective_date")

    historical_by_year = historical_payload.get("params_by_oos_year")
    current_by_year = current_payload.get("params_by_oos_year")
    if isinstance(historical_by_year, dict) or isinstance(current_by_year, dict):
        stitched_by_year: dict[str, Any] = {}
        for raw_year, raw_value in dict(historical_by_year or {}).items():
            try:
                year = int(str(raw_year)[:4])
            except (TypeError, ValueError):
                continue
            if year < int(transition.year):
                stitched_by_year[str(raw_year)] = copy.deepcopy(raw_value)
        for raw_year, raw_value in dict(current_by_year or {}).items():
            try:
                year = int(str(raw_year)[:4])
            except (TypeError, ValueError):
                continue
            if year >= int(transition.year):
                stitched_by_year[str(raw_year)] = copy.deepcopy(raw_value)
        if stitched_by_year:
            payload["params_by_oos_year"] = stitched_by_year

    historical_folds = [
        copy.deepcopy(item) for item in list(historical_payload.get("folds") or [])
        if isinstance(item, dict)
    ]
    current_folds = [
        copy.deepcopy(item) for item in list(current_payload.get("folds") or [])
        if isinstance(item, dict)
    ]
    if historical_folds or current_folds:
        stitched_folds: list[dict[str, Any]] = []
        for item in historical_folds:
            raw_start = item.get("effective_start") or item.get("oos_start_date")
            if raw_start and pd.Timestamp(str(raw_start)).normalize() < transition:
                stitched_folds.append(item)
        for item in current_folds:
            raw_start = item.get("effective_start") or item.get("oos_start_date")
            if raw_start and pd.Timestamp(str(raw_start)).normalize() >= transition:
                stitched_folds.append(item)
        stitched_folds.sort(
            key=lambda item: pd.Timestamp(
                str(item.get("effective_start") or item.get("oos_start_date"))
            ).normalize()
        )
        payload["folds"] = stitched_folds

    meta = dict(payload.get("meta") or {})
    meta.update(
        {
            "window_mode": str(historical_meta.get("window_mode") or "fixed"),
            "first_oos_date": str(
                historical_meta.get("first_oos_date")
                or observed[0].strftime("%Y-%m-%d")
            ),
            "last_oos_date": str(current_meta.get("last_oos_date") or current_coverage_end),
            "train_window_months": int(historical_meta.get("train_window_months") or 0),
            "oos_horizon_months": horizon,
            "extending_stitch_transition": transition.strftime("%Y-%m-%d"),
        }
    )
    payload["meta"] = meta
    payload["breakout_quality_param_adaptation"] = copy.deepcopy(output_adaptation)
    summary = dict(payload.get("summary") or {})
    summary.update(
        {
            "folds": len(combined),
            "oos_period": f"{historical_coverage_start}~{current_coverage_end}",
            "oos_start_date": historical_coverage_start,
            "oos_end_date": current_coverage_end,
            "extending_stitch": True,
        }
    )
    payload["summary"] = summary
    stitched_coverage_start, stitched_coverage_end = get_active_param_ensemble_date_range(payload)
    if (
        stitched_coverage_start != historical_coverage_start
        or stitched_coverage_end != current_coverage_end
    ):
        raise RuntimeError(
            f"Extending {display_name} stitch輸出coverage與source contract不一致: "
            f"stitched={stitched_coverage_start}~{stitched_coverage_end}, "
            f"expected={historical_coverage_start}~{current_coverage_end}"
        )
    payload = _write_strategy_param_json(params_path, payload)

    manifest = {
        "schema_version": 1,
        "status": "READY",
        "builder_type": str(builder_type),
        "arm_id": str(parameter_set),
        "training_dl_enabled": False,
        "search_fields": list(search_fields),
        "param_policy": str(param_policy),
        "transition_date": transition.strftime("%Y-%m-%d"),
        "coverage_start": stitched_coverage_start,
        "coverage_end": stitched_coverage_end,
        "source_artifacts": {
            "historical": {
                "path": project_relative_display_path(historical_path, project_root=root),
                "sha256": historical_sha,
            },
            "current": {
                "path": project_relative_display_path(current_path, project_root=root),
                "sha256": current_sha,
            },
        },
        "output_params": {
            "path": project_relative_display_path(params_path, project_root=root),
            "sha256": compute_file_sha256(params_path),
        },
    }
    _write_json(manifest_path, manifest)
    if not quiet:
        print(
            f"Extending {display_name} schedule已合法stitch "
            f"| {manifest['coverage_start']}~{manifest['coverage_end']} "
            f"| transition={manifest['transition_date']} | folds={len(combined)}"
        )
    return {"params_path": params_path, "manifest_path": manifest_path, "summary": manifest}



def prepare_oos_frozen_roos_params(
    *,
    project_root=PROJECT_ROOT,
    param_policy: str,
    source_params_path: str | Path,
    output_relative_dir: str | Path,
    freeze_effective_date: str = "2021-01-01",
    freeze_cutoff_date: str = "2020-12-31",
    display_name: str = "ROOS",
    quiet: bool = False,
):
    """Freeze one PIT-safe rolling parameter member for the whole OOS score block.

    OOS Test is a single fixed-information-cutoff experiment.  The source rolling
    schedule is used only to locate the parameter ensemble that was legally
    effective at ``freeze_effective_date``; no later fitted member may enter the
    output.  The resulting artifact remains a rolling active-param ensemble only
    so the existing portfolio runtime can cover the full 2021→latest interval.
    """

    root = Path(project_root).resolve()
    filename = str(PARAM_POLICY_SPECS[str(param_policy)]["filename"])
    rendered = str(source_params_path).format(param_filename=filename)
    source_path = Path(rendered)
    if not source_path.is_absolute():
        source_path = (root / source_path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"OOS {display_name} freeze source不存在: {source_path}")

    source = _load_param_source(source_path)
    if str(source.get("kind") or "") != "rolling_active_param_ensemble":
        raise ValueError(f"OOS {display_name} freeze只接受rolling active-param ensemble")
    _validate_requested_param_policy(source, str(param_policy))
    source_payload = dict(source["payload"])
    source_start, source_end = get_active_param_ensemble_date_range(source_payload)
    freeze_date = pd.Timestamp(str(freeze_effective_date)).normalize()
    cutoff_date = pd.Timestamp(str(freeze_cutoff_date)).normalize()
    if freeze_date != cutoff_date + pd.Timedelta(days=1):
        raise ValueError(
            f"OOS freeze effective/cutoff必須相鄰: cutoff={cutoff_date.date()}, "
            f"effective={freeze_date.date()}"
        )
    if not (pd.Timestamp(source_start).normalize() <= freeze_date <= pd.Timestamp(source_end).normalize()):
        raise ValueError(
            f"OOS {display_name} freeze date超出source coverage: "
            f"freeze={freeze_date.date()}, source={source_start}~{source_end}"
        )

    schedule = build_active_param_ensemble_schedule(source_payload)
    eligible = [item for item in schedule if pd.Timestamp(item["effective_date"]).normalize() <= freeze_date]
    if not eligible:
        raise ValueError(f"OOS {display_name} source在{freeze_date.date()}前沒有合法參數")
    selected = eligible[-1]
    selected_date = pd.Timestamp(selected["effective_date"]).normalize()
    if selected_date != freeze_date:
        raise ValueError(
            f"OOS {display_name} freeze要求source具有精確{freeze_date.date()} effective member，"
            f"實際latest={selected_date.date()}"
        )

    raw_mapping = dict(source_payload.get("params_ensemble_by_effective_date") or {})
    selected_key = selected_date.strftime("%Y-%m-%d")
    selected_members = raw_mapping.get(selected_key)
    if not isinstance(selected_members, list) or not selected_members:
        raise ValueError(f"OOS {display_name} freeze member缺失: {selected_key}")

    payload = copy.deepcopy(source_payload)
    payload["params_ensemble_by_effective_date"] = {
        freeze_date.strftime("%Y-%m-%d"): copy.deepcopy(selected_members)
    }
    # Remove legacy parallel schedules so no downstream consumer can accidentally
    # select a post-cutoff fitted parameter through a different field.
    payload.pop("params_by_effective_date", None)
    payload.pop("params_by_oos_year", None)
    payload["folds"] = [{
        "effective_start": freeze_date.strftime("%Y-%m-%d"),
        "effective_end": str(source_end),
        "oos_start_date": freeze_date.strftime("%Y-%m-%d"),
        "oos_end_date": str(source_end),
        "source_effective_date": selected_key,
        "freeze_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "oos_frozen_parameter_reuse": True,
    }]
    meta = dict(payload.get("meta") or {})
    meta.update({
        "first_oos_date": freeze_date.strftime("%Y-%m-%d"),
        "last_oos_date": str(source_end),
        "oos_parameter_mode": "fixed_information_cutoff",
        "freeze_effective_date": freeze_date.strftime("%Y-%m-%d"),
        "freeze_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "source_effective_date": selected_key,
    })
    payload["meta"] = meta
    summary = dict(payload.get("summary") or {})
    summary.update({
        "folds": 1,
        "oos_period": f"{freeze_date.strftime('%Y-%m-%d')}~{source_end}",
        "oos_start_date": freeze_date.strftime("%Y-%m-%d"),
        "oos_end_date": str(source_end),
        "oos_parameter_mode": "fixed_information_cutoff",
        "freeze_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "source_effective_date": selected_key,
    })
    payload["summary"] = summary
    payload["breakout_quality_param_adaptation"] = {
        "mode": "oos_param_freeze",
        "training_dl_enabled": False,
        "freeze_effective_date": freeze_date.strftime("%Y-%m-%d"),
        "freeze_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "source_effective_date": selected_key,
    }

    output_dir = Path(output_relative_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    params_path = output_dir / "active_params" / filename
    manifest_path = output_dir / "oos_freeze_manifest.json"
    frozen_start, frozen_end = get_active_param_ensemble_date_range(payload)
    expected_start = freeze_date.strftime("%Y-%m-%d")
    if frozen_start != expected_start or frozen_end != str(source_end):
        raise RuntimeError(
            f"OOS {display_name} frozen coverage錯誤: "
            f"actual={frozen_start}~{frozen_end}, expected={expected_start}~{source_end}"
        )
    payload = _write_strategy_param_json(params_path, payload)
    manifest = {
        "schema_version": 1,
        "status": "READY",
        "builder_type": "oos_param_freeze",
        "training_dl_enabled": False,
        "param_policy": str(param_policy),
        "display_name": str(display_name),
        "freeze_effective_date": expected_start,
        "freeze_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "source_effective_date": selected_key,
        "coverage_start": frozen_start,
        "coverage_end": frozen_end,
        "source_artifact": {
            "path": project_relative_display_path(source_path, project_root=root),
            "sha256": compute_file_sha256(source_path),
        },
        "output_params": {
            "path": project_relative_display_path(params_path, project_root=root),
            "sha256": compute_file_sha256(params_path),
        },
    }
    _write_json(manifest_path, manifest)
    if not quiet:
        print(
            f"OOS {display_name} params已凍結 | cutoff={manifest['freeze_cutoff_date']} "
            f"| source_effective={selected_key} | coverage={frozen_start}~{frozen_end}"
        )
    return {"params_path": params_path, "manifest_path": manifest_path, "summary": manifest}

def prepare_extending_min_roos_params(
    *,
    project_root=PROJECT_ROOT,
    param_policy: str,
    historical_params_path: str,
    current_params_path: str,
    output_relative_dir: str | Path = EXTENDING_MIN_ROOS_RELATIVE_DIR,
    quiet: bool = False,
):
    """Stitch existing PIT-safe Min ROOS schedules into one Extending-Window chain."""

    return _prepare_extending_roos_params(
        project_root=project_root,
        param_policy=param_policy,
        historical_params_path=historical_params_path,
        current_params_path=current_params_path,
        output_relative_dir=output_relative_dir,
        display_name="Min ROOS",
        builder_type="extending_min_roos_stitch",
        parameter_set="P2_EXTENDING",
        search_fields=MIN_ROOS_SEARCH_FIELDS,
        output_adaptation=_min_roos_adaptation_contract(
            arm_id="P2_EXTENDING", training_dl_enabled=False
        ),
        required_fixed_rule_contract="all_rule_filters_off",
        quiet=quiet,
    )


def prepare_extending_full_roos_params(
    *,
    project_root=PROJECT_ROOT,
    param_policy: str,
    historical_params_path: str,
    current_params_path: str,
    output_relative_dir: str | Path = EXTENDING_FULL_ROOS_RELATIVE_DIR,
    quiet: bool = False,
):
    """Stitch historical/current Full ROOS schedules for current Extending comparison."""

    return _prepare_extending_roos_params(
        project_root=project_root,
        param_policy=param_policy,
        historical_params_path=historical_params_path,
        current_params_path=current_params_path,
        output_relative_dir=output_relative_dir,
        display_name="Full ROOS",
        builder_type="extending_full_roos_stitch",
        parameter_set="P4_EXTENDING",
        search_fields=FULL_ROOS_SEARCH_FIELDS,
        output_adaptation={
            "mode": "extending_full_roos_stitch",
            "parameter_set": "P4_EXTENDING",
            "training_dl_enabled": False,
            "search_fields": list(FULL_ROOS_SEARCH_FIELDS),
            "search_space_sha256": _canonical_hash(BREAKOUT_OPTIMIZER_SEARCH_SPACE),
        },
        required_fixed_rule_contract=None,
        quiet=quiet,
    )


def build_selection_full_roos_schedule_contract(
    *,
    first_oos_date: str,
    last_oos_date: str,
    train_window_months: int,
    oos_months: int,
) -> dict[str, Any]:
    first = pd.Timestamp(str(first_oos_date)).normalize()
    last = pd.Timestamp(str(last_oos_date)).normalize()
    if pd.isna(first) or pd.isna(last) or last < first:
        raise ValueError("Selection Full ROOS期間不合法")
    if int(train_window_months) < 1 or int(oos_months) < 1:
        raise ValueError("Selection Full ROOS rolling months必須>=1")
    meta = {
        "window_mode": "fixed",
        "first_oos_date": first.strftime("%Y-%m-%d"),
        "last_oos_date": last.strftime("%Y-%m-%d"),
        "train_window_months": int(train_window_months),
        "oos_horizon_months": int(oos_months),
    }
    reference_payload = {
        "reference_type": "canonical_full_roos_optimizer_search_space",
        "rolling_policy": meta,
        "search_space": BREAKOUT_OPTIMIZER_SEARCH_SPACE,
        "optimizer_fixed_tp_percent": OPTIMIZER_FIXED_TP_PERCENT,
    }
    return {
        "path": None,
        "payload": {},
        "meta": meta,
        "sha256": _canonical_hash(reference_payload),
        "reference_type": "canonical_full_roos_optimizer_search_space",
        "reference_payload": reference_payload,
    }


_build_selection_full_roos_schedule_contract = build_selection_full_roos_schedule_contract


def build_selection_full_roos_runtime_contract(
    *,
    root: Path,
    args,
    schedule_contract,
    dataset_identity_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve Full runtime inputs using only observed source data and settings."""
    from services.market_data.research_execution_context import research_market_execution_identity as premarket_execution_identity
    payload = {
        "market_execution_inputs": premarket_execution_identity(root),
        "schema_version": SCHEMA_VERSION,
        "mode": "selection_full_roos_parameter_training",
        "arm_id": "P4_HISTORY",
        "training_dl_enabled": False,
        "dataset": str(args.dataset),
        "dataset_identity": (
            dict(dataset_identity_override)
            if isinstance(dataset_identity_override, dict)
            else _build_source_data_inventory(root, args.dataset)
        ),
        "parameter_reference": {
            "type": str(schedule_contract["reference_type"]),
            "path": None,
            "sha256": str(schedule_contract["sha256"]),
        },
        "rolling_policy": dict(schedule_contract["meta"]),
        "trials_per_fold": int(args.trials_per_fold),
        "search_fields": list(FULL_ROOS_SEARCH_FIELDS),
        "search_space_sha256": _canonical_hash(BREAKOUT_OPTIMIZER_SEARCH_SPACE),
        "fixed_risk": float(args.fixed_risk),
        "max_position_cap_pct": float(args.max_position_cap_pct),
        "max_positions": int(args.max_positions),
        "rotation": str(args.rotation),
    }
    seed_ensemble_policy = dict(
        getattr(args, "seed_ensemble_policy_override", None) or {}
    )
    if seed_ensemble_policy:
        payload["seed_ensemble_policy"] = seed_ensemble_policy
    score_policy_overrides = dict(
        getattr(args, "score_policy_overrides", None) or {}
    )
    if score_policy_overrides:
        payload["score_policy_overrides"] = score_policy_overrides
        # Engineering replay fidelity is part of the published work-artifact identity
        # for treatments that override score policy. It intentionally is NOT part of
        # the per-fold Optuna cache identity below, so corrected validation can replay
        # existing training trials instead of restarting scientific search.
        from services.optimizer.validation_budget_refit import (
            VALIDATION_REPLAY_IMPLEMENTATION_CONTRACT,
        )

        payload["validation_replay_implementation_contract"] = (
            VALIDATION_REPLAY_IMPLEMENTATION_CONTRACT
        )
    payload["runtime_identity_sha256"] = _canonical_hash(payload)
    return payload


def _selection_full_roos_runtime_contract(
    *, root: Path, args, schedule_contract, dataset_identity_override=None,
) -> dict[str, Any]:
    """Producer compatibility adapter; inspections use the public read-only builder."""
    inventory = (
        dataset_identity_override if isinstance(dataset_identity_override, dict)
        else build_source_data_inventory(root, args.dataset)
    )
    return build_selection_full_roos_runtime_contract(
        root=root, args=args, schedule_contract=schedule_contract,
        dataset_identity_override=inventory,
    )


def selection_full_roos_optimizer_runtime_cache_identity(
    contract: dict[str, Any],
    *,
    optimizer_search_protocol: str | None,
) -> str:
    """Return a fold-search cache identity stable across schedule-prefix extension.

    ``last_oos_date`` controls how many annual folds the producer is asked to publish;
    it does not change the scientific search contract of an already-existing fold.
    Validation-budget schedules therefore keep the same per-fold SQLite identity when
    Forward OOS first builds a prefix and Rolling later extends the same physical truth.
    """

    protocol = str(optimizer_search_protocol or "").strip()
    if not protocol:
        return str(contract["runtime_identity_sha256"])
    payload = {key: value for key, value in dict(contract).items() if key != "runtime_identity_sha256"}
    # Validation replay implementation is execution evidence, not the identity of
    # already-computed training trials. Preserve the existing SQLite study identity.
    payload.pop("validation_replay_implementation_contract", None)
    rolling_policy = dict(payload.get("rolling_policy") or {})
    rolling_policy.pop("last_oos_date", None)
    payload["rolling_policy"] = rolling_policy
    parameter_reference = dict(payload.get("parameter_reference") or {})
    # This digest includes the requested schedule end; search-space identity is already
    # carried separately by ``search_space_sha256`` and the reference type.
    parameter_reference.pop("sha256", None)
    payload["parameter_reference"] = parameter_reference
    payload["schedule_extension_cache_contract"] = "fold_local_v1"
    return _canonical_hash(payload)


_selection_full_roos_optimizer_runtime_cache_identity = selection_full_roos_optimizer_runtime_cache_identity


def _recover_selection_full_roos_single_seed_metadata(
    *,
    path: Path,
    payload: dict[str, Any],
    expected_policy: dict[str, Any],
) -> dict[str, Any]:
    """Recover only the old global-N metadata bug, never a conflicting fitting.

    A matching preflight identity is checked by the caller before reusing an
    existing work artifact. Independent persisted fold and member seed evidence
    must also establish single-seed fitting; no OOS scores or params are changed.
    """
    from core.seed_ensemble_policy import build_seed_ensemble_policy_snapshot
    from services.optimizer.outer_rolling_artifacts import (
        _build_effective_seed_ensemble_policy_payload,
    )

    meta = dict(payload.get("meta") or {})
    recorded = dict(meta.get("requested_random_seed_ensemble") or {})
    if recorded == expected_policy:
        return payload
    expected_seeds = list(expected_policy.get("resolved_seeds") or [])
    if (bool(expected_policy.get("enabled"))
        or int(expected_policy.get("seed_count", 0) or 0) != 1
        or len(expected_seeds) != 1
        or int(expected_policy.get("generator_seed", 0) or 0) != int(expected_seeds[0])
    ):
        return payload
    if (not recorded or bool(recorded.get("enabled", True))
        or int(recorded.get("seed_count", 0) or 0) <= 1
    ):
        return payload
    # The previous serializer took its metadata from the legacy global
    # random-ensemble capacity, even though the resolved producer used one seed.
    try:
        legacy_snapshot = build_seed_ensemble_policy_snapshot(
            enabled=False,
            seed_count=recorded.get("seed_count"),
            min_agree=recorded.get("min_agree_requested"),
        )
    except (TypeError, ValueError):
        return payload
    if recorded != legacy_snapshot:
        return payload
    expected_seed = int(expected_seeds[0])
    members_by_date = dict(payload.get("params_ensemble_by_effective_date") or {})
    folds = list(payload.get("folds") or [])
    if not folds or len(folds) != len(members_by_date):
        return payload
    for fold in folds:
        effective_start = str((fold or {}).get("effective_start") or "")
        members = list(members_by_date.get(effective_start) or [])
        if (not effective_start
            or len(members) != 1
            or int((fold or {}).get("optimizer_seed") or 0) != expected_seed
            or int((members[0] or {}).get("seed") or 0) != expected_seed
            or int((members[0] or {}).get("optimizer_seed", expected_seed) or 0) != expected_seed
            or (fold or {}).get("member_count") not in (None, 1)
        ):
            return payload
    policy_name = str(payload.get("selector") or "")
    effective = _build_effective_seed_ensemble_policy_payload(
        members_by_date,
        policy_name=policy_name,
        requested_policy=expected_policy,
    )
    repaired = dict(payload)
    meta["requested_random_seed_ensemble"] = dict(expected_policy)
    meta["random_seed_ensemble"] = effective
    repaired["meta"] = meta
    repaired["random_seed_ensemble"] = effective
    return normalize_strategy_param_payload_for_persistence(repaired)


def inspect_selection_full_roos_params(*, path: Path, schedule_contract, args) -> ValidatedStrategyParameters:
    """Validate a Full schedule without committing seed/adaptation migrations."""
    payload = _load_json(path)
    if payload is None:
        raise FileNotFoundError(f"Selection Full ROOS optimizer未產生參數工件: {path}")
    original = copy.deepcopy(payload)
    meta = dict(payload.get("meta") or {})
    for key in ("first_oos_date", "last_oos_date"):
        try:
            actual_month = pd.Timestamp(str(meta.get(key))).to_period("M")
            expected_month = pd.Timestamp(str(schedule_contract["meta"].get(key))).to_period("M")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Selection Full ROOS參數fold schedule不合法: {key}") from exc
        if actual_month != expected_month:
            raise ValueError(f"Selection Full ROOS參數fold schedule不一致: {key}")
    for key in ("train_window_months", "oos_horizon_months"):
        if int(meta.get(key, 0) or 0) != int(schedule_contract["meta"].get(key, 0) or 0):
            raise ValueError(f"Selection Full ROOS參數fold schedule不一致: {key}")
    if int(meta.get("trials_per_fold", 0) or 0) != int(args.trials_per_fold):
        raise ValueError("Selection Full ROOS參數trials／fold與目前要求不一致")
    first_month = pd.Timestamp(str(schedule_contract["meta"]["first_oos_date"])).to_period("M")
    last_month = pd.Timestamp(str(schedule_contract["meta"]["last_oos_date"])).to_period("M")
    cursor = first_month.start_time
    expected_dates: list[str] = []
    while cursor <= last_month.start_time:
        expected_dates.append(cursor.strftime("%Y-%m-%d"))
        cursor = (cursor + pd.DateOffset(months=int(schedule_contract["meta"]["oos_horizon_months"]))).normalize()
    members_by_date = dict(payload.get("params_ensemble_by_effective_date") or {})
    if tuple(sorted(members_by_date)) != tuple(expected_dates):
        raise ValueError(
            "Selection Full ROOS effective-date schedule不一致: "
            f"expected={expected_dates}, actual={sorted(members_by_date)}"
        )
    for effective_date, members in members_by_date.items():
        for member in list(members or []):
            params = dict((member or {}).get("params") or {})
            if bool(params.get("use_breakout_quality_filter", False)):
                raise ValueError(f"Selection Full ROOS不得在參數訓練啟用DL hard filter: {effective_date}")
            if bool(params.get("use_breakout_quality_ranking", False)):
                raise ValueError(f"Selection Full ROOS不得在參數訓練啟用DL ranking: {effective_date}")
            if bool(params.get("use_history_threshold", False)):
                raise ValueError(f"Selection Full ROOS目前History threshold必須維持optimizer固定OFF: {effective_date}")
            tp = float(params.get("tp_percent", 0.0) or 0.0)
            if not math.isclose(tp, float(OPTIMIZER_FIXED_TP_PERCENT), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"Selection Full ROOS tp_percent未遵守training_policy固定值: {effective_date}")
    parameter_set_identity = str(
        getattr(args, "parameter_set_identity", "P4_HISTORY") or "P4_HISTORY"
    )
    optimizer_search_protocol = str(
        getattr(args, "optimizer_search_protocol", "") or ""
    ).strip()
    if optimizer_search_protocol:
        from services.optimizer.validation_budget_refit import (
            resolve_validation_budget_spec,
            validation_budget_protocol_enabled,
        )

        if validation_budget_protocol_enabled(
            {"optimizer_search_protocol": optimizer_search_protocol}
        ):
            spec = resolve_validation_budget_spec(
                int(args.trials_per_fold), protocol_id=optimizer_search_protocol
            )
            folds = list(payload.get("folds") or [])
            if not folds:
                raise ValueError("validation-budget Full ROOS參數缺少fold evidence")
            for fold in folds:
                protocol = dict((fold or {}).get("training_protocol") or {})
                if str(protocol.get("protocol") or "") != str(spec.protocol):
                    raise ValueError("validation-budget Full ROOS fold缺少正確training protocol")
                selected_trials = int(protocol.get("selected_trials", 0) or 0)
                if spec.mode == "fixed_checkpoints":
                    if selected_trials not in set(spec.checkpoints):
                        raise ValueError(
                            "validation-budget Full ROOS selected trials不在預先固定checkpoint: "
                            f"{selected_trials}"
                        )
                else:
                    stop_trial = int(protocol.get("stop_trial", 0) or 0)
                    observation_start = int(
                        spec.observation_start_trial
                        if spec.observation_start_trial is not None
                        else (spec.warmup_trials or 0)
                    )
                    min_stop = int(
                        spec.min_trials_before_stop
                        if spec.min_trials_before_stop is not None
                        else (spec.warmup_trials or 0)
                    )
                    if not (
                        observation_start
                        <= selected_trials
                        <= stop_trial
                        <= int(args.trials_per_fold)
                    ):
                        raise ValueError(
                            "adaptive validation Full ROOS selected/stop trial不合法: "
                            f"selected={selected_trials}, observation_start={observation_start}, stop={stop_trial}"
                        )
                    stop_reason = str(protocol.get("stop_reason") or "")
                    if stop_reason not in {"validation_plateau", "max_trials"}:
                        raise ValueError("adaptive validation Full ROOS缺少合法stop_reason")
                    if stop_reason == "validation_plateau" and stop_trial < min_stop:
                        raise ValueError(
                            "adaptive validation Full ROOS早於minimum stop trial停止: "
                            f"stop={stop_trial}, min_stop={min_stop}"
                        )
                    observation_count = int(protocol.get("observation_count", 0) or 0)
                    if observation_count < 1:
                        raise ValueError("adaptive validation Full ROOS缺少observation evidence")
                    interval = int(spec.observation_interval or 1)
                    expected_observations = ((stop_trial - observation_start) // interval) + 1
                    if observation_count != expected_observations:
                        raise ValueError(
                            "adaptive validation Full ROOS observation count與protocol不一致: "
                            f"expected={expected_observations}, actual={observation_count}"
                        )
                if bool(protocol.get("oos_feedback_used", True)):
                    raise ValueError("validation-budget Full ROOS禁止OOS feedback進入budget selection")
    seed_ensemble_policy = dict(
        getattr(args, "seed_ensemble_policy_override", None) or {}
    )
    if seed_ensemble_policy:
        payload = _recover_selection_full_roos_single_seed_metadata(
            path=path,
            payload=payload,
            expected_policy=seed_ensemble_policy,
        )
        meta = dict(payload.get("meta") or {})
        requested = dict(meta.get("requested_random_seed_ensemble") or {})
        for key in ("enabled", "seed_count", "min_agree", "seed_mode", "resolved_seeds"):
            expected = seed_ensemble_policy.get(key)
            actual = requested.get(key)
            if key == "resolved_seeds":
                expected = [int(value) for value in list(expected or [])]
                actual = [int(value) for value in list(actual or [])]
            if actual != expected:
                raise ValueError(
                    "Selection Full ROOS seed ensemble contract不一致: "
                    f"field={key}, expected={expected!r}, actual={actual!r}"
                )
    payload["breakout_quality_param_adaptation"] = {
        "mode": "selection_full_roos_training",
        "parameter_set": parameter_set_identity,
        "training_dl_enabled": False,
        "search_fields": list(FULL_ROOS_SEARCH_FIELDS),
        "search_space_sha256": _canonical_hash(BREAKOUT_OPTIMIZER_SEARCH_SPACE),
        **(
            {"optimizer_search_protocol": optimizer_search_protocol}
            if optimizer_search_protocol
            else {}
        ),
        **(
            {"seed_ensemble_policy": dict(seed_ensemble_policy)}
            if seed_ensemble_policy
            else {}
        ),
    }
    return _parameter_validation_result(original, payload)


def validate_selection_full_roos_params(**kwargs) -> dict[str, Any]:
    """Compatibility payload view of the read-only validation result."""
    return inspect_selection_full_roos_params(**kwargs).payload


_validate_selection_full_roos_params = validate_selection_full_roos_params


def prepare_selection_historical_full_roos_params(
    *,
    project_root=PROJECT_ROOT,
    dataset: str,
    param_policy: str,
    trials_per_fold: int,
    max_positions: int,
    rotation: str,
    fixed_risk: float,
    max_position_cap_pct: float,
    optimizer_seed: int,
    resume_parameter_training: bool = True,
    quiet: bool = False,
    first_oos_date: str | None = TRADE_PATH_SELECTION_BASELINE_FIRST_OOS_DATE,
    last_oos_date: str | None = TRADE_PATH_SELECTION_BASELINE_LAST_OOS_DATE,
    train_window_months: int = TRADE_PATH_SELECTION_BASELINE_TRAIN_WINDOW_MONTHS,
    oos_months: int = TRADE_PATH_SELECTION_BASELINE_OOS_MONTHS,
    output_relative_dir: str | Path | None = None,
    build_context_label: str = "Selection",
    optimizer_output_title: str = "💾 輸出檔案",
    selected_data_dir_override: str | Path | None = None,
    raw_data_loader=None,
    latest_data_date_override: str | None = None,
    models_dir_override: str | Path | None = None,
    dataset_identity_override: dict[str, Any] | None = None,
    environ_override=None,
    optimizer_search_protocol: str | None = None,
    parameter_set_identity: str = "P4_HISTORY",
    seed_ensemble_policy_override: dict | None = None,
    score_policy_overrides: dict[str, Any] | None = None,
    oos_end_cap_date: str | None = None,
    timing_mode: bool = False,
):
    """Build/reuse Full rolling params using the canonical full search space.

    ``output_relative_dir`` is an Optimizer-owned isolation hook used by the
    reproducible robustness benchmark. Production callers keep the historical
    default path.
    """

    # Old registered Research PARAM identities carry different economic fees.
    # Never rebuild them with the new broker-cash defaults and mislabel output.
    from core.strategy_param_policy import assert_broker_cash_research_build_identity

    assert_broker_cash_research_build_identity(parameter_set_identity)
    root = Path(project_root).resolve()
    resolved_first_oos_date, resolved_last_oos_date = _resolve_selection_historical_oos_period(
        first_oos_date, last_oos_date
    )
    schedule_contract = _build_selection_full_roos_schedule_contract(
        first_oos_date=resolved_first_oos_date,
        last_oos_date=resolved_last_oos_date,
        train_window_months=int(train_window_months),
        oos_months=int(oos_months),
    )
    args = SimpleNamespace(
        dataset=str(dataset),
        param_policy=str(param_policy),
        trials_per_fold=int(trials_per_fold),
        max_positions=int(max_positions),
        rotation=str(rotation),
        fixed_risk=float(fixed_risk),
        max_position_cap_pct=float(max_position_cap_pct),
        resume_parameter_training=bool(resume_parameter_training),
        quiet=bool(quiet),
        optimizer_search_protocol=str(optimizer_search_protocol or "").strip(),
        parameter_set_identity=str(parameter_set_identity),
        seed_ensemble_policy_override=(
            None
            if not isinstance(seed_ensemble_policy_override, dict)
            else dict(seed_ensemble_policy_override)
        ),
        score_policy_overrides=(
            None
            if not isinstance(score_policy_overrides, dict)
            else dict(score_policy_overrides)
        ),
    )
    output_dir = (
        root / SELECTION_FULL_ROOS_RELATIVE_DIR
        if output_relative_dir in (None, "")
        else (Path(output_relative_dir) if Path(output_relative_dir).is_absolute() else root / Path(output_relative_dir))
    )
    active_param_dir = output_dir / "active_params"
    optimizer_output_dir = output_dir / "optimizer_runtime"
    preflight_path = output_dir / "rolling_preflight.json"
    params_path = active_param_dir / str(PARAM_POLICY_SPECS[str(param_policy)]["filename"])
    active_param_dir.mkdir(parents=True, exist_ok=True)
    contract = _selection_full_roos_runtime_contract(
        root=root,
        args=args,
        schedule_contract=schedule_contract,
        dataset_identity_override=dataset_identity_override,
    )
    runtime_seed_policy = (
        dict(seed_ensemble_policy_override)
        if isinstance(seed_ensemble_policy_override, dict)
        else {
            "enabled": False,
            "seed_count": 1,
            "min_agree": 1,
            "min_agree_requested": 1,
            "min_agree_max": 1,
            "min_agree_rule": "clamp_1_to_seed_count",
            "seed_mode": "fixed_single_seed",
            "params_storage": "same_json",
            "generator_seed": int(optimizer_seed),
            "resolved_seeds": [int(optimizer_seed)],
        }
    )
    runtime_fitting_contract = {
        **runtime_seed_policy,
        "trials_per_seed": int(trials_per_fold),
    }
    runtime_scientific_contract = build_strategy_param_runtime_scientific_contract(
        root,
        strategy_id="breakout",
        filter_profile="full",
        parameter_policy=str(param_policy),
        dataset_profile=str(dataset),
        schedule_start_date=str(resolved_first_oos_date),
        coverage_end_date=str(resolved_last_oos_date),
        train_window_months=int(train_window_months),
        oos_horizon_months=int(oos_months),
        fitting=runtime_fitting_contract,
        validation={"enabled": False},
        score_policy_overrides=(
            dict(score_policy_overrides)
            if isinstance(score_policy_overrides, dict)
            else None
        ),
        execution_overrides={
            "max_positions": int(max_positions),
            "rotation": str(rotation),
            "fixed_risk": float(fixed_risk),
            "max_position_cap_pct": float(max_position_cap_pct),
        },
        dataset_generation_identity_override=dataset_identity_override,
        references={
            "parameter_set_identity": str(parameter_set_identity),
            "optimizer_search_protocol": str(optimizer_search_protocol or "").strip() or None,
        },
    )
    prior = _load_json(preflight_path)
    reusable = bool(
        not bool(timing_mode)
        and isinstance(prior, dict)
        and str(prior.get("runtime_identity_sha256") or "")
        == str(contract["runtime_identity_sha256"])
        and params_path.is_file()
    )
    if reusable:
        try:
            payload = _validate_selection_full_roos_params(
                path=params_path,
                schedule_contract=schedule_contract,
                args=args,
            )
        except (FileNotFoundError, ValueError):
            reusable = False
            payload = None
    else:
        payload = None
    _write_json(
        preflight_path,
        {
            **contract,
            "status": (
                "STRATEGY_PARAM_TIMING_PREFLIGHT_PASS"
                if bool(timing_mode)
                else "P4_HISTORY_PREFLIGHT_PASS"
            ),
            "created_at": get_taipei_now().isoformat(),
        },
    )
    if not reusable:
        if not quiet:
            print(
                f"{str(build_context_label)} Full策略參數缺少／過期；自動建立／接續rolling schedule "
                f"| period={schedule_contract['meta']['first_oos_date']}~{schedule_contract['meta']['last_oos_date']} "
                f"| train={int(train_window_months)}m | oos={int(oos_months)}m "
                f"| trials={int(trials_per_fold)}/fold"
                + (
                    f" | protocol={str(optimizer_search_protocol)}"
                    if str(optimizer_search_protocol or "").strip()
                    else ""
                )
            )
        base_policy = build_rolling_base_policy(root=root, baseline_contract=schedule_contract)
        base_policy.update(
            {
                "adaptation_scope": "selection_full_roos_historical_validation",
                "evaluation_scope": "rolling_selection_diagnostic",
            }
        )
        if str(optimizer_search_protocol or "").strip():
            base_policy["optimizer_search_protocol"] = str(optimizer_search_protocol).strip()
            base_policy["parameter_set_identity"] = str(parameter_set_identity)
        session_spec = {
            "output_dir": str((optimizer_output_dir / "sessions").resolve()),
            "runtime_cache_identity": _selection_full_roos_optimizer_runtime_cache_identity(
                contract, optimizer_search_protocol=optimizer_search_protocol
            ),
            "strategy_param_scientific_contract": runtime_scientific_contract,
            "optimizer_fixed_tp_percent": OPTIMIZER_FIXED_TP_PERCENT,
            "train_max_positions": int(max_positions),
            "train_enable_rotation": str(rotation) == "on",
        }
        outer_environ = dict(os.environ if environ_override is None else environ_override)
        resolved_models_dir = (
            Path(models_dir_override).resolve()
            if models_dir_override not in (None, "")
            else Path(resolve_models_dir(str(root))).resolve()
        )
        outer_environ["V16_MODELS_DIR"] = str(resolved_models_dir)
        outer_environ["OPTIMIZER_OUTER_ROLLING_STUDY_STORAGE"] = "sqlite"
        outer_environ["OPTIMIZER_ROLLING_RESUME_EXISTING_STUDIES"] = (
            "1" if bool(resume_parameter_training) else "0"
        )
        exit_code = run_outer_rolling_oos(
            argv=build_outer_rolling_argv(
                args=args,
                baseline_contract=schedule_contract,
                oos_end_cap_date=oos_end_cap_date,
            ),
            environ=outer_environ,
            project_root=str(root),
            output_dir=str(optimizer_output_dir),
            base_policy=base_policy,
            selected_data_dir=str(
                Path(selected_data_dir_override).resolve()
                if selected_data_dir_override not in (None, "")
                else Path(get_dataset_dir(str(root), str(dataset))).resolve()
            ),
            dataset_label=str(dataset),
            load_all_raw_data=raw_data_loader or load_all_raw_data,
            optimizer_required_min_rows=get_breakout_optimizer_required_min_rows(),
            build_optimizer_session=build_optimizer_session,
            create_optimizer_study=create_optimizer_study,
            ensure_study_effective_policy_compatible=ensure_study_effective_policy_compatible,
            configure_optuna_logging=configure_optuna_logging,
            optimizer_seed=int(optimizer_seed),
            optimizer_session_spec=session_spec,
            default_trials=int(trials_per_fold),
            timing_mode=bool(timing_mode),
            paramset_models_dir=str(active_param_dir.resolve()),
            latest_data_date_override=latest_data_date_override,
            output_files_title=str(optimizer_output_title or "💾 輸出檔案"),
            seed_ensemble_policy_override=(
                None
                if not isinstance(seed_ensemble_policy_override, dict)
                else dict(seed_ensemble_policy_override)
            ),
        )
        if int(exit_code) != 0:
            raise RuntimeError(f"Selection Full ROOS rolling optimizer失敗: {exit_code}")
        if bool(timing_mode):
            timing_root = optimizer_output_dir / "outer_rolling_oos"
            timing_jsons = sorted(
                timing_root.glob("outer_rolling_oos_timing_*.json"),
                key=lambda path: path.stat().st_mtime_ns,
            )
            if not timing_jsons:
                raise RuntimeError("Strategy Parameter timing完成但找不到timing JSON")
            timing_json = timing_jsons[-1]
            timing_payload = _load_json(timing_json)
            if not isinstance(timing_payload, dict):
                raise RuntimeError("Strategy Parameter timing JSON不合法")
            timing_csv = timing_json.with_suffix(".csv")
            resource_csv = timing_root / timing_json.name.replace(
                "outer_rolling_oos_timing_", "outer_rolling_oos_resource_"
            ).replace(".json", ".csv")
            return {
                "params_path": None,
                "summary": {
                    "parameter_set": str(parameter_set_identity),
                    "status": "TIMING_COMPLETED",
                    "folds": int(dict(timing_payload.get("meta") or {}).get("fold_count", 0) or 0),
                    "trials_per_fold": int(trials_per_fold),
                    "optimizer_search_reused": False,
                },
                "contract": contract,
                "timing": {
                    "json_path": timing_json,
                    "csv_path": timing_csv if timing_csv.is_file() else None,
                    "resource_csv_path": resource_csv if resource_csv.is_file() else None,
                    "payload": timing_payload,
                },
            }
        payload = _validate_selection_full_roos_params(
            path=params_path,
            schedule_contract=schedule_contract,
            args=args,
        )
    payload = publish_validated_strategy_params(params_path, payload)
    return {
        "params_path": params_path,
        "summary": {
            "parameter_set": str(parameter_set_identity),
            "status": "COMPLETED",
            "folds": int(dict(payload.get("summary") or {}).get("folds", 0) or 0),
            "trials_per_fold": int(trials_per_fold),
            "optimizer_search_reused": bool(reusable),
        },
        "contract": contract,
    }

def _run_pair(
    *, root, args, params_path, policy_name, output_dir,
    binary_pit, comparison_start_date, comparison_end_date,
):
    all_off = policy_name == "all_off"
    return run_comparison(
        project_root=root,
        dataset=args.dataset,
        params_path=str(params_path),
        param_policy=args.param_policy,
        max_positions=int(args.max_positions),
        enable_rotation=str(args.rotation) == "on",
        fixed_risk=float(args.fixed_risk),
        max_position_cap_pct=float(args.max_position_cap_pct),
        comparison_mode=COMPARISON_MODE_HARD_FILTER,
        optional_entry_filter_policy=(OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF if all_off else OPTIONAL_ENTRY_FILTER_POLICY_CURRENT),
        filter_id=str(args.filter_id),
        model_architecture=str(args.model_architecture),
        experiment_profile=str(args.experiment_profile),
        output_dir_override=output_dir,
        comparison_start_date=str(comparison_start_date),
        comparison_end_date=str(comparison_end_date),
        quiet=bool(args.quiet),
        shared_param_overrides=(ALL_RULE_FILTERS_OFF_OVERRIDES if all_off else None),
        hard_filter_source={
            "score_source": BINARY_PIT_SCORE_SOURCE,
            "manifest_path": str(binary_pit["manifest_absolute"]),
            "scores_path": str(binary_pit["scores_absolute"]),
        },
    )


def _arm_metric(pair: dict, dl_enabled: bool, key: str):
    return dict(pair.get("quality_filter" if dl_enabled else "no_filter") or {}).get(key)


def _delta_value(left, right):
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _fmt(value, unit="", digits=2):
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}{unit}"


def _operation_rows(matrix):
    rows = []
    for index, info in enumerate(matrix):
        pair = info["result"]
        for prefix, dl in (("A", False), ("B", True)):
            rows.append(
                (
                    f"{prefix}{index}",
                    info["parameter_label"],
                    info["rule_label"],
                    "開" if dl else "關",
                    _fmt(_arm_metric(pair, dl, "total_return_pct"), "%"),
                    _fmt(_arm_metric(pair, dl, "max_drawdown_pct"), "%"),
                    _fmt(_arm_metric(pair, dl, "return_over_max_drawdown")),
                    _fmt(_arm_metric(pair, dl, "expected_value_r"), " R"),
                    _fmt(_arm_metric(pair, dl, "avg_exposure_pct"), "%"),
                    str(int(_arm_metric(pair, dl, "trade_count") or 0)),
                )
            )
    return rows


def _dl_increment_rows(matrix):
    rows = []
    for index, info in enumerate(matrix):
        pair = info["result"]
        rows.append(
            (
                f"B{index}−A{index}",
                info["parameter_label"],
                _fmt(_delta_value(_arm_metric(pair, True, "total_return_pct"), _arm_metric(pair, False, "total_return_pct")), "pp"),
                _fmt(_delta_value(_arm_metric(pair, True, "max_drawdown_pct"), _arm_metric(pair, False, "max_drawdown_pct")), "pp"),
                _fmt(_delta_value(_arm_metric(pair, True, "return_over_max_drawdown"), _arm_metric(pair, False, "return_over_max_drawdown"))),
                _fmt(_delta_value(_arm_metric(pair, True, "expected_value_r"), _arm_metric(pair, False, "expected_value_r")), " R"),
                _fmt(_delta_value(_arm_metric(pair, True, "avg_exposure_pct"), _arm_metric(pair, False, "avg_exposure_pct")), "pp"),
            )
        )
    return rows


def _comparison_row(matrix, label, left_index, left_dl, right_index, right_dl):
    left = matrix[left_index]["result"]
    right = matrix[right_index]["result"]
    return (
        label,
        _fmt(_delta_value(_arm_metric(left, left_dl, "total_return_pct"), _arm_metric(right, right_dl, "total_return_pct")), "pp"),
        _fmt(_delta_value(_arm_metric(left, left_dl, "max_drawdown_pct"), _arm_metric(right, right_dl, "max_drawdown_pct")), "pp"),
        _fmt(_delta_value(_arm_metric(left, left_dl, "return_over_max_drawdown"), _arm_metric(right, right_dl, "return_over_max_drawdown"))),
        _fmt(_delta_value(_arm_metric(left, left_dl, "expected_value_r"), _arm_metric(right, right_dl, "expected_value_r")), " R"),
        _fmt(_delta_value(_arm_metric(left, left_dl, "avg_exposure_pct"), _arm_metric(right, right_dl, "avg_exposure_pct")), "pp"),
    )


def _adaptation_rows(matrix):
    rows = [
        _comparison_row(matrix, "A1−A0：原ROOS關閉rules", 1, False, 0, False),
        _comparison_row(matrix, "A2−A1：DL-off-trained對No-DL", 2, False, 1, False),
        _comparison_row(matrix, "B2−B1：DL-off-trained對DL", 2, True, 1, True),
        _comparison_row(matrix, "A3−A1：DL-on-trained拿掉DL", 3, False, 1, False),
        _comparison_row(matrix, "B3−B1：DL-on-trained對DL", 3, True, 1, True),
        _comparison_row(matrix, "B3−A2：最終公平比較", 3, True, 2, False),
    ]
    dl2 = _delta_value(_arm_metric(matrix[2]["result"], True, "total_return_pct"), _arm_metric(matrix[2]["result"], False, "total_return_pct"))
    dl3 = _delta_value(_arm_metric(matrix[3]["result"], True, "total_return_pct"), _arm_metric(matrix[3]["result"], False, "total_return_pct"))
    rows.append(("Interaction：(B3−A3)−(B2−A2)", _fmt(_delta_value(dl3, dl2), "pp"), "-", "-", "-", "-"))
    return rows


def _min_roos_param_rows(*, baseline_contract, p2_path, p3_path):
    baseline = _single_member_params_by_effective_date(baseline_contract)
    def _load(path):
        payload = _load_json(path) or {}
        out = {}
        for date_text, members in dict(payload.get("params_ensemble_by_effective_date") or {}).items():
            members = list(members or [])
            if members:
                out[str(date_text)] = dict((members[0] or {}).get("params") or {})
        return out
    p2 = _load(p2_path)
    p3 = _load(p3_path)
    rows = []
    dates = sorted(baseline)
    for field in MIN_ROOS_SEARCH_FIELDS:
        rows.append((field, ", ".join(str(baseline[d].get(field)) for d in dates), ", ".join(str(p2.get(d, {}).get(field)) for d in dates), ", ".join(str(p3.get(d, {}).get(field)) for d in dates)))
    return rows



def _binary_pit_coverage_rows(binary_pit: dict[str, Any]) -> list[tuple[Any, ...]]:
    coverage = dict(binary_pit.get("optimizer_coverage") or {})
    rows = []
    for row in list(coverage.get("folds") or []):
        overlap = dict(row.get("pit_overlap") or {})
        overlap_text = (
            "-"
            if overlap.get("start") in (None, "")
            else f"{overlap.get('start')}～{overlap.get('end')}"
        )
        rows.append(
            (
                str(row.get("oos_start") or ""),
                f"{row.get('selection_start')}～{row.get('selection_end')}",
                overlap_text,
                f"{float(row.get('calendar_coverage_ratio', 0.0)):.1%}",
                str(row.get("coverage_mode") or ""),
            )
        )
    return rows


def _render_binary_pit_coverage(
    binary_pit: dict[str, Any], *, section_title: str = "Binary PIT optimizer coverage"
) -> str:
    coverage = dict(binary_pit.get("optimizer_coverage") or {})
    if not coverage:
        return render_section(section_title) + "\n尚無coverage契約。"
    counts = dict(coverage.get("coverage_mode_counts") or {})
    selection_period = dict(coverage.get("optimizer_selection_period") or {})
    pit_period = dict(coverage.get("pit_score_period") or {})
    selection_text = (
        "-"
        if not selection_period
        else f"{selection_period.get('start')}～{selection_period.get('end')}"
    )
    pit_text = (
        "-" if not pit_period else f"{pit_period.get('start')}～{pit_period.get('end')}"
    )
    return "\n".join(
        (
            render_section(section_title),
            render_key_values(
                (
                    ("Optimizer Selection", selection_text),
                    ("PIT Score period", pit_text),
                    ("Weighted coverage", f"{float(coverage.get('weighted_calendar_coverage_ratio', 0.0)):.1%}"),
                    ("Bootstrap folds", int(counts.get("bootstrap_fallback_only", 0))),
                    ("Partial folds", int(counts.get("partial_score_history", 0))),
                    ("Full folds", int(counts.get("full_score_history", 0))),
                    ("PIT開始日前", "DL-off pass-through"),
                    ("PIT期間內缺分", "conservative REJECT"),
                    ("PIT尾端過期", "candidate出現即fail-fast"),
                )
            ),
            render_table(
                ("OOS起點", "Selection", "PIT重疊", "Coverage", "模式"),
                _binary_pit_coverage_rows(binary_pit),
            ),
        )
    )

def _render_report(*, args, matrix, p2_arm, p3_arm, binary_pit, baseline_contract, plan_only):
    lines = [
        render_title("Binary DL Filter 4 Parameters × 2 DL States Gate"),
        render_key_values(
            (
                ("參數基準", args.param_policy),
                ("搜尋參數", " / ".join(MIN_ROOS_SEARCH_FIELDS)),
                ("P2訓練", "rules全關／DL關"),
                ("P3訓練", "rules全關／DL開／Binary PIT"),
                ("Binary PIT", binary_pit["status"]),
                (
                    "DL replay source",
                    (
                        "未執行（train-only參數建立）"
                        if args.train_only
                        else "binary_point_in_time（八操作點一致；process workers已傳遞）"
                    ),
                ),
                ("固定 Buy sort", "原 position-aware buy-sort"),
            )
        ),
        render_section("1. 八個操作點"),
        render_table(
            ("組別", "參數", "規則", "DL", "報酬", "MDD", "RoMD", "EV", "曝險", "交易"),
            [] if matrix is None else _operation_rows(matrix),
        ),
    ]
    if matrix is not None:
        lines.extend(
            (
                render_section("2. 各參數下DL增量"),
                render_table(("比較", "參數", "Δ報酬", "ΔMDD", "ΔRoMD", "ΔEV", "Δ曝險"), _dl_increment_rows(matrix)),
                render_section("3. 規則與參數適應"),
                render_table(("比較", "Δ報酬", "ΔMDD", "ΔRoMD", "ΔEV", "Δ曝險"), _adaptation_rows(matrix)),
                "主判定：B3−A2；Interaction只判斷DL-aware參數是否改善DL增量，不能取代絕對績效。",
            )
        )
    if p2_arm is not None and p3_arm is not None:
        lines.extend(
            (
                render_section("4. Min ROOS搜尋參數"),
                render_table(("參數", "P0/P1 原ROOS", "P2 DL-off-trained", "P3 DL-on-trained"), _min_roos_param_rows(baseline_contract=baseline_contract, p2_path=p2_arm["params_path"], p3_path=p3_arm["params_path"])),
            )
        )
    lines.extend(
        (
            _render_binary_pit_coverage(
                binary_pit, section_title="5. Binary PIT training coverage"
            ),
            render_section("6. 無前視契約"),
            render_key_values(
                (
                    ("PIT Manifest", binary_pit["manifest_path"]),
                    ("PIT Scores", binary_pit["scores_path"]),
                    ("PIT period", binary_pit.get("score_period") or "-"),
                    ("禁止", "final forward-OOS／research／Selection in-sample scores回灌optimizer"),
                )
            ),
        )
    )
    if plan_only:
        lines.append("目前為PLAN ONLY；不訓練P2/P3，也不執行八操作點replay。")
    return "\n\n".join(lines)


def run_param_adaptation_gate(*, project_root=PROJECT_ROOT, argv=None, canonical_strategy_param_family: str | None = None):
    args = _parse_args(argv)
    args.canonical_strategy_param_family = (
        None if canonical_strategy_param_family in (None, "")
        else str(canonical_strategy_param_family).strip().lower()
    )
    if args.canonical_strategy_param_family not in (None, "min"):
        raise ValueError("Min strategy parameter trainer目前canonical family只接受min")
    root = Path(project_root).resolve()
    settings = SimpleNamespace(seed=int(OPTIMIZER_RANDOM_SEED_DEFAULT))
    if args.param_policy != PARAM_POLICY_BASE_FINALIST_BEST:
        raise ValueError("4×2 Gate固定使用base-finalist-best")
    if int(args.trials_per_fold) < 1 or int(args.max_positions) < 1:
        raise ValueError("trials-per-fold與max-positions必須>=1")
    if args.p3_variant not in (None, ""):
        variant = Path(str(args.p3_variant))
        if variant.is_absolute() or len(variant.parts) != 1 or variant.parts[0] in {".", ".."}:
            raise ValueError("p3-variant只允許單一安全資料夾名稱")
    requires_binary_pit = str(args.parameter_set) in {"p3", "both"}
    model_artifact = (
        load_model_artifact_contract(
            str(root),
            str(args.filter_id),
            str(args.model_architecture),
            str(args.experiment_profile),
        )
        if requires_binary_pit
        else None
    )
    baseline_contract = _load_baseline_contract(root=root, args=args)
    if requires_binary_pit:
        binary_pit = _ensure_binary_pit(root=root, args=args)
        if binary_pit["ready"]:
            binary_pit = _validate_binary_pit_optimizer_coverage(
                binary_pit=binary_pit, baseline_contract=baseline_contract
            )
        if not args.plan_only and not binary_pit["ready"]:
            raise FileNotFoundError(
                "P3需要Binary PIT scores；請保留預設--build-binary-pit，或先執行build-binary-point-in-time-scores"
            )
    else:
        binary_pit = _binary_pit_preflight(root=root, args=args)
        binary_pit = {**binary_pit, "status": "NOT_REQUIRED_FOR_P2"}
    output_dir = root / EXPERIMENT_RELATIVE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_dir
    if str(args.parameter_set) == "p3" and args.p3_variant not in (None, ""):
        metadata_dir = output_dir / "p3_dl_on_trained" / str(args.p3_variant)
        metadata_dir.mkdir(parents=True, exist_ok=True)
    plan_path = metadata_dir / "strategy_dl_filter_param_adapt_plan.json"
    plan = {
        "schema_version": SCHEMA_VERSION,
        "status": "PLAN_ONLY" if args.plan_only else "TRAINING" if args.train_only else "RUNNING",
        "parameter_set": str(args.parameter_set),
        "p3_variant": None if args.p3_variant in (None, "") else str(args.p3_variant),
        "train_only": bool(args.train_only),
        "matrix": [
            {"index": 0, "parameter_set": "P0", "params": "original_roos", "rules": "formal"},
            {"index": 1, "parameter_set": "P1", "params": "original_roos", "rules": "all_off"},
            {"index": 2, "parameter_set": "P2", "params": "dl_off_trained", "rules": "all_off"},
            {"index": 3, "parameter_set": "P3", "params": "dl_on_trained", "rules": "all_off"},
        ],
        "binary_pit": binary_pit,
        "created_at": get_taipei_now().isoformat(),
    }
    _write_json(plan_path, plan)
    if binary_pit.get("ready"):
        print("\n" + _render_binary_pit_coverage(binary_pit))
    p2_arm = p3_arm = matrix = None
    if not args.plan_only:
        configure_optuna_logging()
        if args.parameter_set in {"p2", "both"}:
            p2_arm = _run_optimizer_arm(
                root=root, args=args, settings=settings, baseline_contract=baseline_contract,
                model_artifact=model_artifact, output_dir=output_dir, arm_id="P2",
                training_dl_enabled=False, binary_pit=binary_pit,
            )
        if args.parameter_set in {"p3", "both"}:
            p3_arm = _run_optimizer_arm(
                root=root, args=args, settings=settings, baseline_contract=baseline_contract,
                model_artifact=model_artifact, output_dir=output_dir, arm_id="P3",
                training_dl_enabled=True, binary_pit=binary_pit,
            )
        if args.train_only:
            comparison_start_date = None
            comparison_end_date = None
        else:
            if p2_arm is None or p3_arm is None:
                raise ValueError("4×2 replay需要parameter-set=both；單獨建立P2/P3時請使用--train-only")
            comparison_start_date = str(baseline_contract["meta"]["first_oos_date"])
            comparison_end_date = str((binary_pit.get("score_period") or {}).get("end") or "")
            if not comparison_end_date:
                raise ValueError("Binary PIT缺少score period end，無法建立4×2 replay")
            pairs = [
                _run_pair(
                    root=root, args=args, params_path=baseline_contract["path"],
                    policy_name="formal", output_dir=output_dir / "replay" / "p0_original_roos_formal",
                    binary_pit=binary_pit, comparison_start_date=comparison_start_date,
                    comparison_end_date=comparison_end_date,
                ),
                _run_pair(
                    root=root, args=args, params_path=baseline_contract["path"],
                    policy_name="all_off", output_dir=output_dir / "replay" / "p1_original_roos_all_off",
                    binary_pit=binary_pit, comparison_start_date=comparison_start_date,
                    comparison_end_date=comparison_end_date,
                ),
                _run_pair(
                    root=root, args=args, params_path=p2_arm["params_path"],
                    policy_name="all_off", output_dir=output_dir / "replay" / "p2_dl_off_trained_all_off",
                    binary_pit=binary_pit, comparison_start_date=comparison_start_date,
                    comparison_end_date=comparison_end_date,
                ),
                _run_pair(
                    root=root, args=args, params_path=p3_arm["params_path"],
                    policy_name="all_off", output_dir=output_dir / "replay" / "p3_dl_on_trained_all_off",
                    binary_pit=binary_pit, comparison_start_date=comparison_start_date,
                    comparison_end_date=comparison_end_date,
                ),
            ]
            labels = [
                ("P0 原ROOS", "原正式設定"),
                ("P1 原ROOS", "Rule-based filters全關"),
                ("P2 DL-off-trained", "Rule-based filters全關"),
                ("P3 DL-on-trained", "Rule-based filters全關"),
            ]
            matrix = [
                {"parameter_label": labels[i][0], "rule_label": labels[i][1], "result": pairs[i]}
                for i in range(4)
            ]
    report = _render_report(args=args, matrix=matrix, p2_arm=p2_arm, p3_arm=p3_arm, binary_pit=binary_pit, baseline_contract=baseline_contract, plan_only=bool(args.plan_only))
    print("\n" + report)
    markdown_path = metadata_dir / "strategy_dl_filter_param_adapt_gate.md"
    json_path = metadata_dir / "strategy_dl_filter_param_adapt_gate.json"
    markdown_path.write_text(report + "\n", encoding="utf-8")
    result = {
        **plan,
        "status": (
            "PLAN_ONLY" if args.plan_only else "PARAMETER_TRAINING_COMPLETE"
            if args.train_only else EXPERIMENT_STATUS
        ),
        "p2_optimizer": None if p2_arm is None else {"params_path": project_relative_display_path(p2_arm["params_path"], project_root=root), "summary": p2_arm["summary"]},
        "p3_optimizer": None if p3_arm is None else {"params_path": project_relative_display_path(p3_arm["params_path"], project_root=root), "summary": p3_arm["summary"]},
        "matrix": matrix,
    }
    _write_json(json_path, result)
    print_artifact_paths((("4×2計畫", plan_path), ("4×2報表", markdown_path), ("4×2 JSON", json_path)), project_root=root)
    return result


def prepare_strategy_parameter_source(
    *,
    project_root=PROJECT_ROOT,
    dataset: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    param_policy: str,
    parameter_set: str,
    trials_per_fold: int,
    max_positions: int,
    rotation: str,
    fixed_risk: float,
    max_position_cap_pct: float,
    p3_variant: str | None = None,
    build_binary_pit: bool = True,
    binary_pit_resume: bool = True,
    resume_parameter_training: bool = True,
    quiet: bool = False,
    canonical_strategy_param_family: str | None = None,
):
    """Build one configured Min rolling parameter source without replay.

    Current Optimizer-owned production passes ``canonical_strategy_param_family="min"``
    so every first-class policy is written to ``models/strategy_params/canonical/``.
    Historical callers may omit it and retain their legacy artifact path.
    """

    argv = [
        "--dataset", str(dataset),
        "--filter-id", str(filter_id),
        "--model-architecture", str(model_architecture),
        "--experiment-profile", str(experiment_profile),
        "--param-policy", str(param_policy),
        "--parameter-set", str(parameter_set),
        "--trials-per-fold", str(int(trials_per_fold)),
        "--max-positions", str(int(max_positions)),
        "--rotation", str(rotation),
        "--fixed-risk", str(float(fixed_risk)),
        "--max-position-cap-pct", str(float(max_position_cap_pct)),
        "--build-binary-pit" if build_binary_pit else "--no-build-binary-pit",
        "--binary-pit-resume" if binary_pit_resume else "--no-binary-pit-resume",
        "--resume-parameter-training" if resume_parameter_training else "--no-resume-parameter-training",
        "--train-only",
    ]
    if p3_variant not in (None, ""):
        argv.extend(("--p3-variant", str(p3_variant)))
    if quiet:
        argv.append("--quiet")
    return run_param_adaptation_gate(
        project_root=project_root,
        argv=argv,
        canonical_strategy_param_family=canonical_strategy_param_family,
    )


def main(argv=None):
    run_param_adaptation_gate(argv=argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
