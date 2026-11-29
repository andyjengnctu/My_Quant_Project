"""Strategy-level multiple-seed robustness for configured continuous DL arms.

The user-facing entry lives under Strategy Compare, while model fitting is still
performed by the canonical continuous-ranker trainer in an isolated subprocess.
Strategy-local replay/score workspaces are transient by default. Authorized
Rolling Model Robustness seeds instead publish to the canonical Model Research
FIT/SCORE/Audit owner, where [3] and [5] can independently verify/reuse them.
"""

from __future__ import annotations

import argparse
import gzip
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from multiprocessing import get_context
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from threading import Lock
import time
from typing import Any, Callable
from core.artifact_inspection import ArtifactInspection, InspectionStatus
from services.breakout_quality.fitted_model_artifacts import current_default_fitting_settings

import numpy as np
import pandas as pd

from config.breakout_quality import (
    BREAKOUT_QUALITY_ALLOW_TF32,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_TRAIN_PREFETCH_BATCHES,
    BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS,
    BREAKOUT_QUALITY_DETERMINISTIC_ALGORITHMS,
    BREAKOUT_QUALITY_EVALUATION_BATCH_SIZE,
    BREAKOUT_QUALITY_FINAL_REFIT_MODE,
    BREAKOUT_QUALITY_MIXED_PRECISION_DTYPE,
    BREAKOUT_QUALITY_PRELOAD_FEATURE_BANK,
    BREAKOUT_QUALITY_TORCH_DEVICE,
    BREAKOUT_QUALITY_USE_MIXED_PRECISION,
)
from core.breakout_quality_registry import (
    get_breakout_quality_experiment_profile,
)
from core.research_report_contract import require_approved_report_contract, persistent_report_contract_fingerprint
from services.research.strategy_compare_benchmark import (
    resolve_strategy_compare_benchmark_yearly,
    resolve_strategy_robustness_report_benchmark_yearly,
)
from core.breakout_quality_policy import (
    get_breakout_quality_workflow_settings,
)
from core.strategy_param_policy import (
    get_strategy_param_fitting_seed_protocol,
    get_strategy_param_training_profile,
    resolve_validation_budget_builder_identity,
)
from core.strategy_compare_policy import (
    get_strategy_comparison_settings,
    get_strategy_multi_seed_robustness_settings,
    resolve_strategy_robustness_result_search_roots,
)
from config.execution_policy import (
    DEFAULT_FIXED_RISK,
    DEFAULT_MAX_POSITION_CAP_PCT,
)
from core.file_integrity import (
    atomic_replace_with_retry,
    atomic_write_text,
    canonical_json_sha256,
    file_change_signature,
    exclusive_file_lock,
    sibling_publication_lock_path,
    load_json_object_or_none,
    load_json_strict,
    read_only_file_observation_scope,
)
from core.training_progress import (
    read_trainer_epoch_progress,
    read_trainer_pit_progress,
    render_training_unit_progress,
)
from core.training_scheduler import pop_next_seed_diverse_unit
from core.console_report import (
    console_color_enabled,
    paint,
    project_relative_display_path,
    render_title,
)
from core.display_common import FixedProgressBlock, InlineProgress, format_elapsed
from core.report_metrics import (
    CORE_STRATEGY_RESULT_METRICS,
    EXECUTION_STRATEGY_RESULT_METRICS,
    R_MODEL_PREDICTION_METRICS,
    R_SELECTION_TRANSLATION_METRICS,
    TRADE_RESULT_METRICS,
)
from core.strategy_param_artifacts import (
    resolve_strategy_param_benchmark_artifact_path,
    resolve_strategy_param_benchmark_manifest_path,
)
from core.strategy_comparison import (
    StrategyComparisonArm,
    resolve_strategy_comparison_arm_param_policy,
    resolve_strategy_parameter_required_schedule_end_for_mode,
    strategy_comparison_param_artifact_key,
    strategy_comparison_param_binding_key,
)
from filters.breakout_quality.artifacts import build_file_manifest, compute_file_sha256
from core.strategy_param_artifacts import (
    STRATEGY_PARAM_SCIENTIFIC_IDENTITY_SCHEMA,
    compute_strategy_param_scientific_sha256,
)
from filters.breakout_quality.point_in_time_schedule import (
    build_point_in_time_fold_periods,
)
from filters.breakout_quality.paths import (
    SELECTION_POINT_IN_TIME_COVERAGE_FILENAME,
    SELECTION_POINT_IN_TIME_MANIFEST_FILENAME,
    SELECTION_POINT_IN_TIME_SCORE_FILENAME,
)
from filters.breakout_quality.ranking_score_store import (
    SCORE_SOURCE_SELECTION_POINT_IN_TIME,
)
from filters.breakout_quality.strategy_compare_sources import (
    OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF,
    OPTIONAL_ENTRY_FILTER_POLICY_CURRENT,
    resolve_strategy_param_evaluation_identity_sha256,
)
from filters.breakout_quality.strategy_result_state import (
    RESULT_ACTION_REBUILD_CONTEXT,
    RESULT_ACTION_REUSE,
    RESULT_ACTION_RUN,
    resolve_strategy_result_state,
)
from filters.breakout_quality.strategy_compare_contracts import COMPARISON_MODE_SCORE_RANKING
from filters.breakout_quality.strategy_compare_pit_contract import (
    StrategyComparePITPeriodMismatch,
)
from services.research.strategy_compare_replay import (
    _load_reusable_no_filter_baseline,
)
from services.research.strategy_compare_execution import (
    run_strategy_compare_active_arm,
    run_strategy_compare_baseline_arm,
)
from filters.breakout_quality.strategy_compare_dl_artifacts import (
    resolve_arm_runtime_dl_source_ids,
)
from filters.breakout_quality.strategy_rule_policies import ALL_RULE_FILTERS_OFF_OVERRIDES
from services.research.strategy_compare_training import (
    inspect_reusable_model_research_rolling_score,
    resolve_shared_model_rolling_robustness_dirs,
    run_strategy_compare_training_unit,
    validate_strategy_compare_training_artifacts,
)
from services.research.training_process import (
    terminate_registered_training_processes,
)
from services.research.raw_price_strategy_param import (
    ensure_raw_price_robustness_strategy_parameter_artifact,
    inspect_raw_price_robustness_strategy_parameter_artifact,
    raw_price_robustness_strategy_param_artifact_path,
    raw_price_robustness_strategy_param_manifest_path,
)

from services.optimizer.strategy_param_service import (
    ensure_fixed_multiseed_robustness_strategy_parameter_artifact,
    ensure_robustness_benchmark_strategy_parameter_artifact,
    ensure_validation_budget_robustness_strategy_parameter_artifact,
    resolve_fixed_multiseed_robustness_strategy_parameter_artifact,
    inspect_robustness_benchmark_strategy_parameter_artifact,
    inspect_validation_budget_robustness_strategy_parameter_artifact,
    fixed_multiseed_robustness_strategy_param_artifact_path,
    fixed_multiseed_robustness_strategy_param_manifest_path,
    validation_budget_robustness_strategy_param_artifact_path,
    validation_budget_robustness_strategy_param_manifest_path,
)
from core.report_style import (
    signal_for_delta,
    styled_workflow_status,
    terminal_signal,
    finite_number as _finite_or_none,
)
from filters.breakout_quality.source_inventory import build_source_data_inventory, source_data_inventory_read_scope
from services.research.strategy_comparison import (
    _load_direct_selection_r,
    collect_artifact_status,
    render_strategy_execution_plan_surface,
)
from services.research.strategy_multi_seed_reporting import (
    _report_settings_for_contract,
    render_multi_seed_robustness_report,
)
from services.research.strategy_compare_reuse import (
    _find_reusable_baseline_source,
)
from filters.breakout_quality.strategy_compare_runtime import _arm_runtime_spec
from filters.breakout_quality.strategy_compare_reporting import capacity_summary
from filters.breakout_quality.trade_attribution import reconstruct_round_trips
from services.research.strategy_compare_preparation_status import (
    collect_preparation_status,
)
from services.research.strategy_robustness_units import (
    RobustnessWorkPlan, ScientificUnitStore,
    scientific_unit_signature as _strategy_only_unit_scientific_signature_from_contract,
    model_source_signature, model_observation_provenance_matches,
    pin_files, require_pinned_files,
)
from services.research.strategy_compare_preparation import (
    prepare_strategy_parameter_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_FILENAME = "robustness_report.md"
SUMMARY_FILENAME = "robustness_summary.json"
SEED_RESULTS_FILENAME = "seed_results.csv"
SEED_YEARLY_RESULTS_FILENAME = "seed_yearly_returns.csv"
MANIFEST_FILENAME = "manifest.json"
SCIENTIFIC_OBSERVATIONS_MANIFEST_FILENAME = "scientific_observations_manifest.json"
LATEST_FILENAME = "latest.json"
ATTRIBUTION_SOURCE_DIRNAME = "attribution_source"
ATTRIBUTION_SOURCE_SCHEMA_VERSION = 2
_ATTRIBUTION_ROLES = ("trades", "equity", "daily_capacity", "selected_buys", "execution")
SCIENTIFIC_OBSERVATIONS_SCHEMA_VERSION = 1
DURABLE_RESULT_FILENAMES = {
    "seed_results": SEED_RESULTS_FILENAME,
    "seed_yearly_results": SEED_YEARLY_RESULTS_FILENAME,
    "summary": SUMMARY_FILENAME,
    "report": REPORT_FILENAME,
}
SCIENTIFIC_DURABLE_RESULT_KEYS = ("seed_results", "seed_yearly_results")
ROBUSTNESS_SCHEMA_VERSION = 13
ROBUSTNESS_SCIENTIFIC_CONTRACT_VERSION = 6
ROBUSTNESS_MODEL_ARTIFACT_CONTRACT_VERSION = 2

MEAN_METRICS: tuple[tuple[str, str, str], ...] = (
    ("報酬", "total_return_pct", "%"),
    ("MDD", "max_drawdown_pct", "%"),
    ("RoMD", "return_over_max_drawdown", ""),
    ("年化", "annual_return_pct", "%"),
    ("EV", "expected_value_r", " R"),
    ("Payoff", "payoff_ratio", ""),
    ("曝險", "avg_exposure_pct", "%"),
    ("交易", "trade_count", ""),
    ("勝率", "win_rate_pct", "%"),
    ("月勝率", "monthly_win_rate_pct", "%"),
    ("Log R²", "log_r_squared", ""),
    ("DL選擇R", "direct_selection_r", " R"),
)

# ``MEAN_METRICS`` is the v8 scientific-observation compatibility set.  Keep it
# stable so completed runs remain reusable; the human report below is sourced from
# the canonical Strategy Compare metric registry instead of this legacy list.
COMMON_STRATEGY_REPORT_METRIC_KEYS = tuple(dict.fromkeys(
    metric.key
    for metric in (
        *CORE_STRATEGY_RESULT_METRICS,
        *TRADE_RESULT_METRICS,
        *EXECUTION_STRATEGY_RESULT_METRICS,
    )
))
MODEL_PREDICTION_METRIC_KEYS = tuple(metric.key for metric in R_MODEL_PREDICTION_METRICS)
SELECTION_TRANSLATION_METRIC_KEYS = tuple(metric.key for metric in R_SELECTION_TRANSLATION_METRICS)
ROBUSTNESS_OPTIONAL_SEED_METRIC_KEYS = tuple(dict.fromkeys((
    *COMMON_STRATEGY_REPORT_METRIC_KEYS,
    *MODEL_PREDICTION_METRIC_KEYS,
    *SELECTION_TRANSLATION_METRIC_KEYS,
    "continuous_target_id",
)))


def _read_json(path: Path) -> dict[str, Any]:
    payload = load_json_object_or_none(path, encoding="utf-8-sig")
    if payload is None:
        raise ValueError(f"JSON根節點必須是object或檔案無法讀取: {path}")
    return payload

def _write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _atomic_write_csv(
    path: Path, frame: pd.DataFrame, *, sort_columns: tuple[str, ...]
) -> None:
    """Atomically publish one resumable CSV checkpoint."""

    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values(list(sort_columns), kind="mergesort")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        ordered.to_csv(temp, index=False, encoding="utf-8-sig")
        atomic_replace_with_retry(temp, path)
    except BaseException as exc:
        if temp.exists():
            try:
                temp.unlink()
            except OSError as cleanup_exc:
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(
                        "atomic temp cleanup failed: "
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
        raise


def _mean_metric(frame: pd.DataFrame, key: str) -> float | None:
    if key not in frame.columns:
        return None
    values = pd.to_numeric(frame[key], errors="coerce").dropna()
    return None if values.empty else float(values.mean())




def _read_attribution_csv(unit_manifest: dict[str, Any], role: str) -> pd.DataFrame:
    item = dict(dict(unit_manifest.get("files") or {}).get(role) or {})
    relative = str(item.get("path") or "").strip()
    if not relative:
        return pd.DataFrame()
    path = (PROJECT_ROOT / relative).resolve()
    try:
        path.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("robustness attribution source path必須位於專案root內") from exc
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", compression="gzip")


def _backfill_seed_common_metrics_from_attribution(
    frame: pd.DataFrame,
    *,
    seed_yearly_frame: pd.DataFrame,
    run_root: Path | None,
    contract: dict[str, Any],
) -> pd.DataFrame:
    out = pd.DataFrame(frame).copy()
    if out.empty:
        return out
    for key in ROBUSTNESS_OPTIONAL_SEED_METRIC_KEYS:
        if key not in out.columns:
            out[key] = np.nan if key != "continuous_target_id" else ""

    for index, row in out.iterrows():
        arm_id = str(row["arm_id"])
        seed = int(row["seed"])
        yearly = seed_yearly_frame[
            (seed_yearly_frame.get("arm_id", pd.Series(dtype=str)).astype(str) == arm_id)
            & (pd.to_numeric(seed_yearly_frame.get("seed", pd.Series(dtype=float)), errors="coerce") == seed)
        ] if not seed_yearly_frame.empty else pd.DataFrame()
        if _finite_or_none(out.at[index, "min_full_year_return_pct"]) is None and not yearly.empty:
            complete = yearly.loc[yearly.get("is_complete_year", True).astype(bool)] if "is_complete_year" in yearly.columns else yearly
            values = pd.to_numeric(complete.get("return_pct"), errors="coerce").dropna()
            if not values.empty:
                out.at[index, "min_full_year_return_pct"] = float(values.min())

        if run_root is None:
            continue
        manifest = _read_attribution_unit_manifest(
            run_root,
            arm_id=arm_id,
            seed=seed,
            expected_fingerprint=str(contract["fingerprint"]),
        )
        if manifest is None:
            continue

        need_trade_r = any(
            _finite_or_none(out.at[index, key]) is None
            for key in ("portfolio_avg_r", "portfolio_median_r")
        )
        if need_trade_r:
            trades = _read_attribution_csv(manifest, "trades")
            if not trades.empty:
                closed = reconstruct_round_trips(trades, scenario=arm_id)
                r_values = pd.to_numeric(closed.get("r_multiple"), errors="coerce").dropna()
                if not r_values.empty:
                    if _finite_or_none(out.at[index, "portfolio_avg_r"]) is None:
                        out.at[index, "portfolio_avg_r"] = float(r_values.mean())
                    if _finite_or_none(out.at[index, "portfolio_median_r"]) is None:
                        out.at[index, "portfolio_median_r"] = float(r_values.median())

        capacity_keys = tuple(metric.key for metric in EXECUTION_STRATEGY_RESULT_METRICS if metric.key != "reserved_buy_fill_rate_pct")
        if any(_finite_or_none(out.at[index, key]) is None for key in capacity_keys):
            capacity = _read_attribution_csv(manifest, "daily_capacity")
            if not capacity.empty:
                summary = capacity_summary({"portfolio_capacity_rows": capacity.to_dict("records")})
                for key in capacity_keys:
                    if _finite_or_none(out.at[index, key]) is None and key in summary:
                        out.at[index, key] = summary[key]

        if _finite_or_none(out.at[index, "reserved_buy_fill_rate_pct"]) is None:
            execution = _read_attribution_csv(manifest, "execution")
            if not execution.empty and "entry_filled" in execution.columns:
                filled = execution["entry_filled"].astype(str).str.strip().str.lower().map(
                    {"true": True, "false": False, "1": True, "0": False}
                )
                valid = filled.dropna()
                if not valid.empty:
                    out.at[index, "reserved_buy_fill_rate_pct"] = float(valid.astype(bool).mean() * 100.0)
    return out


def _model_prediction_metrics_from_training_artifacts(artifacts: dict[str, Any]) -> dict[str, Any]:
    report_path = str(artifacts.get("report") or "").strip()
    if not report_path:
        return {}
    path = Path(report_path).resolve()
    if not path.is_file():
        return {}
    report = _read_json(path)
    split = dict((report.get("split_metrics") or {}).get("oos") or {})
    top = _finite_or_none(split.get("top_score_decile_raw_target_mean"))
    bottom = _finite_or_none(split.get("bottom_score_decile_raw_target_mean"))
    return {
        "continuous_target_id": str(report.get("continuous_target_id") or ""),
        "mean_daily_spearman": _finite_or_none(split.get("mean_daily_spearman")),
        "global_spearman": _finite_or_none(split.get("global_spearman_vs_raw_target")),
        "pairwise_concordance": _finite_or_none(split.get("pairwise_concordance")),
        "top_target_r": top,
        "bottom_target_r": bottom,
        "top_bottom_target_spread_r": None if top is None or bottom is None else float(top - bottom),
    }



def _reusable_fixed_scenario_metrics(settings, arm: StrategyComparisonArm) -> dict[str, Any]:
    status = collect_artifact_status(project_root=PROJECT_ROOT, settings=settings)
    reusable_dir = _find_reusable_baseline_source(
        root=PROJECT_ROOT, settings=settings, status=status, off_arm=arm
    )
    if reusable_dir is None:
        return {}
    payload = _read_json(reusable_dir / "strategy_comparison.json")
    return dict(payload.get("no_filter") or {})


def _build_common_report_payload(
    *,
    summary: dict[str, Any],
    seed_frame: pd.DataFrame,
    seed_yearly_frame: pd.DataFrame,
    run_root: Path | None,
) -> dict[str, Any]:
    contract = dict(summary.get("contract") or {})
    settings = get_strategy_comparison_settings(str(contract["profile_id"]))
    report_settings = _report_settings_for_contract(contract, settings)
    stochastic_ids = {
        str(dict(item or {}).get("arm_id") or "") for item in contract.get("stochastic_arms") or ()
    }
    enriched = _backfill_seed_common_metrics_from_attribution(
        seed_frame,
        seed_yearly_frame=seed_yearly_frame,
        run_root=run_root,
        contract=contract,
    )
    legacy_mean_by_id = {
        str(row.get("arm_id") or ""): dict(row)
        for row in summary.get("mean_strategy_metrics") or ()
    }
    yearly_stats = list(summary.get("yearly_statistics") or ())
    scenarios: dict[str, dict[str, Any]] = {}
    r_rows: list[dict[str, Any]] = []
    yearly_by_id: dict[str, dict[int, float | None]] = {}

    for arm in report_settings.enabled_arms:
        if arm.arm_id in stochastic_ids:
            rows = enriched[enriched["arm_id"].astype(str) == arm.arm_id]
            scenario = {key: _mean_metric(rows, key) for key in COMMON_STRATEGY_REPORT_METRIC_KEYS}
            direct_selection = _mean_metric(rows, "direct_selection_r")
            target_ids = [
                str(value).strip() for value in rows.get("continuous_target_id", pd.Series(dtype=str)).tolist()
                if str(value).strip() and str(value).lower() != "nan"
            ]
            target_id = target_ids[0] if target_ids and len(set(target_ids)) == 1 else ""
            r_row = {
                "arm_id": arm.arm_id,
                "name": arm.name,
                "continuous_target_id": target_id,
                "portfolio_avg_r": scenario.get("portfolio_avg_r"),
                "portfolio_median_r": scenario.get("portfolio_median_r"),
                "direct_selection_delta_r": direct_selection,
            }
            for key in (*MODEL_PREDICTION_METRIC_KEYS, *SELECTION_TRANSLATION_METRIC_KEYS):
                r_row[key] = _mean_metric(rows, key)
        else:
            scenario = dict(legacy_mean_by_id.get(arm.arm_id) or {})
            missing_common = [
                key for key in COMMON_STRATEGY_REPORT_METRIC_KEYS
                if _finite_or_none(scenario.get(key)) is None
            ]
            if missing_common:
                try:
                    reusable_metrics = _reusable_fixed_scenario_metrics(report_settings, arm)
                except (FileNotFoundError, ValueError, RuntimeError, OSError):
                    reusable_metrics = {}
                for key in missing_common:
                    if key in reusable_metrics:
                        scenario[key] = reusable_metrics.get(key)
            fixed_years = [row for row in yearly_stats if str(row.get("arm_id") or "") == arm.arm_id]
            complete_values = [
                _finite_or_none(row.get("mean")) for row in fixed_years if bool(row.get("is_complete_year", True))
            ]
            complete_values = [value for value in complete_values if value is not None]
            if _finite_or_none(scenario.get("min_full_year_return_pct")) is None and complete_values:
                scenario["min_full_year_return_pct"] = min(complete_values)
            r_row = {
                "arm_id": arm.arm_id,
                "name": arm.name,
                "continuous_target_id": "",
                "portfolio_avg_r": scenario.get("portfolio_avg_r"),
                "portfolio_median_r": scenario.get("portfolio_median_r"),
                "direct_selection_delta_r": None,
                **{key: None for key in (*MODEL_PREDICTION_METRIC_KEYS, *SELECTION_TRANSLATION_METRIC_KEYS)},
            }
        scenarios[arm.arm_id] = scenario
        r_rows.append(r_row)

        values: dict[int, float | None] = {}
        if arm.arm_id in stochastic_ids and not seed_yearly_frame.empty:
            arm_yearly = seed_yearly_frame[seed_yearly_frame["arm_id"].astype(str) == arm.arm_id]
            for year, group in arm_yearly.groupby("year", sort=True):
                values[int(year)] = _mean_metric(group, "return_pct")
        else:
            for row in yearly_stats:
                if str(row.get("arm_id") or "") == arm.arm_id:
                    values[int(row["year"])] = _finite_or_none(row.get("mean"))
        yearly_by_id[arm.arm_id] = values

    complete_by_year = {}
    for yearly_row in yearly_stats:
        year = int(yearly_row["year"])
        complete = bool(yearly_row.get("is_complete_year", False))
        if year in complete_by_year and complete_by_year[year] != complete:
            raise ValueError(f"Strategy SOP v2 conflicting complete-year evidence: {year}")
        complete_by_year[year] = complete
    return {
        "scenarios": scenarios,
        "r_analysis": r_rows,
        "yearly_by_id": yearly_by_id,
        "year_is_complete": complete_by_year,
        "seed_common_metric_coverage": {
            key: int(pd.to_numeric(enriched.get(key), errors="coerce").notna().sum())
            for key in COMMON_STRATEGY_REPORT_METRIC_KEYS
            if key in enriched.columns
        },
    }


def _robustness_arms(
    settings, robustness=None,
) -> tuple[tuple[StrategyComparisonArm, ...], tuple[StrategyComparisonArm, ...]]:
    if robustness is None:
        robustness = get_strategy_multi_seed_robustness_settings(settings.profile_id)
    enabled_by_id = {arm.arm_id: arm for arm in settings.enabled_arms}
    try:
        fixed = tuple(enabled_by_id[arm_id] for arm_id in robustness.fixed_arm_ids)
        stochastic = tuple(enabled_by_id[arm_id] for arm_id in robustness.stochastic_arm_ids)
    except KeyError as exc:
        raise ValueError(f"multi-seed robustness引用未啟用或不存在的arm: {exc.args[0]}") from exc
    if not stochastic:
        raise ValueError("multi-seed robustness至少需要一個per-seed arm")
    if robustness.benchmark_id is None and not fixed:
        raise ValueError("legacy multi-seed robustness需要fixed baseline")
    return fixed, stochastic


def _robustness_seed_pairing_semantics(settings, robustness) -> str:
    if robustness.benchmark_id is None:
        return "legacy_model_seed_only"
    for arm_id in tuple(robustness.benchmark_strategy_arm_ids):
        arm = settings.arms[str(arm_id)]
        if (
            _robustness_arm_seed_pairing_semantics(
                settings=settings, robustness=robustness, arm=arm
            )
            == "outer_replication_seed_with_arm_specific_fitting_seed_bundle"
        ):
            return "outer_replication_seed_with_arm_specific_fitting_seed_bundle"
    return "same_seed_strategy_optimizer_and_all_dl_sources"


def _robustness_arm_seed_pairing_semantics(
    *, settings, robustness, arm: StrategyComparisonArm
) -> str:
    """Return the fitting-seed semantics for one concrete robustness arm.

    ``seed_pairing`` used to be projected from the whole suite.  Once a fixed
    multi-seed arm (for example C85/P6) shared a suite with canonical single-seed
    arms (for example C58/C61), that container-level label incorrectly changed the
    per-unit historical reuse identity of the single-seed arms.  Pairing semantics
    are a property of the arm's canonical parameter producer, not of neighboring
    arms in the comparison suite.
    """

    if robustness.benchmark_id is None:
        return "legacy_model_seed_only"
    source = settings.parameter_sources[str(arm.param_source)]
    builder_type = (
        "" if source.builder is None else str(source.builder.builder_type or "").strip()
    )
    if builder_type == "optimizer_fixed_multiseed_strategy_params":
        options = {} if source.builder is None else dict(source.builder.options or {})
        training_profile_id = str(options.get("training_profile_id") or "").strip()
        if not training_profile_id:
            raise ValueError(
                f"registered benchmark source缺少training_profile_id: {arm.arm_id}/{arm.param_source}"
            )
        profile = get_strategy_param_training_profile(training_profile_id)
        protocol = get_strategy_param_fitting_seed_protocol(profile.fitting_seed_protocol)
        if protocol.enabled:
            return "outer_replication_seed_with_arm_specific_fitting_seed_bundle"
    if builder_type == "optimizer_raw_price_strategy_params":
        options = {} if source.builder is None else dict(source.builder.options or {})
        training_profile_id = str(options.get("training_profile_id") or "").strip()
        if not training_profile_id:
            raise ValueError(
                f"raw-price robustness source缺少training_profile_id: {arm.arm_id}/{arm.param_source}"
            )
        training_profile = get_strategy_param_training_profile(training_profile_id)
        fitting_seed_protocol = get_strategy_param_fitting_seed_protocol(
            training_profile.fitting_seed_protocol
        )
        if fitting_seed_protocol.enabled:
            return "outer_replication_seed_with_arm_specific_fitting_seed_bundle"
    return "same_seed_strategy_optimizer_and_all_dl_sources"


def _model_seed_sensitive_arms(
    settings, robustness, benchmark_arms: tuple[StrategyComparisonArm, ...]
) -> tuple[StrategyComparisonArm, ...]:
    enabled = {arm.arm_id: arm for arm in benchmark_arms}
    try:
        return tuple(enabled[arm_id] for arm_id in robustness.model_seed_sensitive_arm_ids)
    except KeyError as exc:
        raise ValueError(
            f"robustness model-seed arm不在benchmark strategy arms: {exc.args[0]}"
        ) from exc


def _benchmark_param_binding(
    *, settings, robustness, arm: StrategyComparisonArm, seed: int, project_root: Path | None = None,
) -> dict[str, Any]:
    project_root = PROJECT_ROOT if project_root is None else Path(project_root)
    if robustness.benchmark_id is None:
        raise ValueError("historical robustness沒有benchmark parameter binding")
    source = settings.parameter_sources[str(arm.param_source)]
    policy = resolve_strategy_comparison_arm_param_policy(settings, arm)
    builder_type = (
        None if source.builder is None else str(source.builder.builder_type or "").strip()
    )
    if builder_type == "optimizer_raw_price_strategy_params":
        family = "full"
        mode = str(source.consumption_evaluation_mode or "rolling").strip()
        options = {} if source.builder is None else dict(source.builder.options or {})
        training_profile_id = str(options.get("training_profile_id") or "").strip()
        if not training_profile_id:
            raise ValueError(
                f"raw-price benchmark source缺少training_profile_id: {arm.arm_id}/{arm.param_source}"
            )
        training_profile = get_strategy_param_training_profile(training_profile_id)
        fitting_seed_protocol = get_strategy_param_fitting_seed_protocol(
            training_profile.fitting_seed_protocol
        )
        path = raw_price_robustness_strategy_param_artifact_path(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            training_profile_id=training_profile_id,
        )
        manifest_path = raw_price_robustness_strategy_param_manifest_path(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            training_profile_id=training_profile_id,
        )
        producer_variant = "raw_price_isolated_v1"
        fitting_seed_count = int(fitting_seed_protocol.seed_count)
        fitting_trials_per_seed = int(fitting_seed_protocol.trials_per_seed)
    elif builder_type == "optimizer_validation_budget_refit_strategy_params":
        family = "full"
        mode = str(source.consumption_evaluation_mode or "rolling").strip()
        parameter_set_identity, validation_protocol_id = resolve_validation_budget_builder_identity(
            None if source.builder is None else source.builder.options
        )
        path = validation_budget_robustness_strategy_param_artifact_path(
            project_root, benchmark_id=str(robustness.benchmark_id),
            seed=int(seed), policy=policy,
            parameter_set_identity=parameter_set_identity,
            validation_protocol_id=validation_protocol_id,
        )
        manifest_path = validation_budget_robustness_strategy_param_manifest_path(
            project_root, benchmark_id=str(robustness.benchmark_id), seed=int(seed),
            parameter_set_identity=parameter_set_identity,
            validation_protocol_id=validation_protocol_id,
        )
        producer_variant = "validation_budget_refit_v1"
        training_profile_id = None
        fitting_seed_count = 1
        fitting_trials_per_seed = 0
    elif builder_type == "optimizer_fixed_multiseed_strategy_params":
        family = "full"  # Resolved below from the registered training profile.
        mode = str(source.consumption_evaluation_mode or "rolling").strip()
        options = {} if source.builder is None else dict(source.builder.options or {})
        training_profile_id = str(options.get("training_profile_id") or "").strip()
        if not training_profile_id:
            raise ValueError(
                f"fixed multi-seed benchmark source缺少training_profile_id: {arm.arm_id}/{arm.param_source}"
            )
        path = fixed_multiseed_robustness_strategy_param_artifact_path(
            project_root,
            training_profile_id=training_profile_id,
            benchmark_id=str(robustness.benchmark_id),
            replication_seed=int(seed),
            policy=policy,
        )
        manifest_path = fixed_multiseed_robustness_strategy_param_manifest_path(
            project_root,
            training_profile_id=training_profile_id,
            benchmark_id=str(robustness.benchmark_id),
            replication_seed=int(seed),
        )
        training_profile = get_strategy_param_training_profile(training_profile_id)
        fitting_seed_protocol = get_strategy_param_fitting_seed_protocol(
            training_profile.fitting_seed_protocol
        )
        family = str(training_profile.filter_profile)
        producer_variant = (
            "fixed_multiseed_v1" if fitting_seed_protocol.enabled else "fixed_single_seed_v1"
        )
        fitting_seed_count = int(fitting_seed_protocol.seed_count)
        fitting_trials_per_seed = int(fitting_seed_protocol.trials_per_seed)
    else:
        family = str(source.canonical_family or "").strip()
        mode = str(source.canonical_evaluation_mode or "").strip()
        if not family or not mode:
            raise ValueError(
                f"benchmark arm缺少可重現的strategy-parameter producer contract: "
                f"{arm.arm_id}/{arm.param_source}"
            )
        path = resolve_strategy_param_benchmark_artifact_path(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            family=family,
            evaluation_mode=mode,
            policy=policy,
        )
        manifest_path = resolve_strategy_param_benchmark_manifest_path(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            family=family,
            evaluation_mode=mode,
        )
        producer_variant = "canonical_schedule_v1"
        training_profile_id = None
        fitting_seed_count = 1
        fitting_trials_per_seed = 0
    binding = {
        "arm_id": arm.arm_id,
        "seed": int(seed),
        "family": family,
        "evaluation_mode": mode,
        "param_policy": policy,
        "producer_variant": producer_variant,
        "training_profile_id": training_profile_id,
        "fitting_seed_count": int(fitting_seed_count),
        "fitting_trials_per_seed": int(fitting_trials_per_seed),
        "path": path,
        "manifest_path": manifest_path,
    }
    if builder_type == "optimizer_validation_budget_refit_strategy_params":
        binding.update({
            "parameter_set_identity": parameter_set_identity,
            "validation_protocol_id": validation_protocol_id,
        })
    return binding


def _inspect_benchmark_strategy_parameter_binding(
    *, settings, robustness, binding: dict[str, Any], seed: int,
    comparison_start: str | None, comparison_end: str | None,
    project_root: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve the canonical read-only parameter state for one benchmark binding.

    Result-level scientific reuse must be decided before parameter production, but
    it must not trust a stale parameter file merely because it exists.  This helper
    is therefore the single planner-side dispatcher used both by the visible plan
    and by cross-profile result discovery.
    """

    project_root = PROJECT_ROOT if project_root is None else Path(project_root)
    required_schedule_end = resolve_strategy_parameter_required_schedule_end_for_mode(
        str(binding["evaluation_mode"]),
        comparison_start=comparison_start,
        comparison_end=comparison_end,
    )
    if required_schedule_end in (None, ""):
        return None
    if str(binding["producer_variant"]) == "raw_price_isolated_v1":
        return inspect_raw_price_robustness_strategy_parameter_artifact(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            comparison_end_date=str(required_schedule_end),
            training_profile_id=str(binding["training_profile_id"]),
        )
    if str(binding["producer_variant"]) == "validation_budget_refit_v1":
        return inspect_validation_budget_robustness_strategy_parameter_artifact(
            project_root,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            policy=str(binding["param_policy"]),
            comparison_end_date=str(required_schedule_end),
            dataset=str(settings.dataset),
            max_positions=int(settings.max_positions),
            rotation=str(settings.rotation),
            fixed_risk=float(DEFAULT_FIXED_RISK),
            max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
            parameter_set_identity=str(binding["parameter_set_identity"]),
            validation_protocol_id=str(binding["validation_protocol_id"]),
        )
    if str(binding["producer_variant"]) in {"fixed_multiseed_v1", "fixed_single_seed_v1"}:
        return resolve_fixed_multiseed_robustness_strategy_parameter_artifact(
            project_root,
            training_profile_id=str(binding["training_profile_id"]),
            benchmark_id=str(robustness.benchmark_id),
            replication_seed=int(seed),
            policy=str(binding["param_policy"]),
            comparison_end_date=str(required_schedule_end),
            dataset=str(settings.dataset),
            max_positions=int(settings.max_positions),
            rotation=str(settings.rotation),
            fixed_risk=float(DEFAULT_FIXED_RISK),
            max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
        )
    return inspect_robustness_benchmark_strategy_parameter_artifact(
        project_root,
        benchmark_id=str(robustness.benchmark_id),
        seed=int(seed),
        family=str(binding["family"]),
        evaluation_mode=str(binding["evaluation_mode"]),
        policy=str(binding["param_policy"]),
        comparison_end_date=str(required_schedule_end),
        dataset=str(settings.dataset),
        max_positions=int(settings.max_positions),
        rotation=str(settings.rotation),
        fixed_risk=float(DEFAULT_FIXED_RISK),
        max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
    )


def _benchmark_parameter_build_detail(binding: dict[str, Any]) -> str:
    variant = str(binding.get("producer_variant") or "")
    if variant == "fixed_multiseed_v1":
        return (
            "由canonical Optimizer以robustness replicate identity建立固定fitting-seed bundle；"
            "不得把outer replicate seed當成單一optimizer seed"
        )
    if variant == "raw_price_isolated_v1":
        return (
            "由raw-price isolated Optimizer依arm profile建立非還原價參數；"
            "single-seed沿用benchmark seed，multi-seed由outer replicate seed決定固定fitting bundle；"
            "ticker/date/Volume控制母體不變，禁止fallback到adjusted參數"
        )
    return (
        "由canonical Optimizer以相同benchmark seed與統一trials/fold自動建立；"
        "不得fallback到production Seed42策略參數"
    )


def _benchmark_physical_unit(binding: dict[str, Any], seed: int) -> tuple:
    """Isolate fitted Optimizer truth by benchmark seed and source identity."""
    variant = str(binding["producer_variant"])
    return (
        int(seed),
        variant,
        str(binding["training_profile_id"] or ""),
        str(binding["family"]),
        str(binding["evaluation_mode"]),
        str(binding["param_policy"]),
        str(binding.get("parameter_set_identity") or ""),
        str(binding.get("validation_protocol_id") or ""),
    )


def _benchmark_parameter_plan_rows(
    *, settings, robustness, benchmark_arms: tuple[StrategyComparisonArm, ...],
    comparison_start: str | None, comparison_end: str | None,
    reusable_observations: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[list[tuple[str, str, str]], list[str], dict[tuple[str, int], dict[str, Any]]]:
    if robustness.benchmark_id is None:
        return [], [], {}
    rows: list[tuple[str, str, str]] = []
    blockers: list[str] = []
    bindings: dict[tuple[str, int], dict[str, Any]] = {}
    reusable_units = set(dict(reusable_observations or {}).keys())
    # Several strategy arms may consume the same physical optimizer truth for
    # one replicate. Plan/build it only once and propagate its verified action
    # to each consuming arm; arm-level scientific results remain independent.
    seen_units: dict[tuple[str | int, ...], dict[str, Any]] = {}
    # AI: A parameter source with the same resolved policy and benchmark seed
    # has exactly one binding contract regardless of how many strategy arms use
    # it. Resolve its paths/profile once per plan; retain per-arm binding copies
    # so the consumer cannot accidentally mutate another arm's plan status.
    source_binding_templates: dict[tuple[int, str, str], dict[str, Any]] = {}
    for seed in robustness.resolved_seeds:
        for arm in benchmark_arms:
            source_key = (
                int(seed),
                str(arm.param_source),
                str(resolve_strategy_comparison_arm_param_policy(settings, arm)),
            )
            template = source_binding_templates.get(source_key)
            if template is None:
                template = _benchmark_param_binding(
                    settings=settings, robustness=robustness, arm=arm, seed=int(seed)
                )
                source_binding_templates[source_key] = template
            binding = {**template, "arm_id": arm.arm_id}
            unit_key = (arm.arm_id, int(seed))
            bindings[unit_key] = binding
            if unit_key in reusable_units:
                binding["plan_action"] = "RESULT_REUSE"
                rows.append((
                    "REUSE",
                    f"result:{arm.arm_id}:seed={int(seed)}",
                    "registered sibling robustness scientific observation identity一致；"
                    "不需重建benchmark params或strategy replay",
                ))
                continue
            unit = _benchmark_physical_unit(binding, seed)
            if unit in seen_units:
                canonical = seen_units[unit]
                if (
                    Path(binding["path"]) != Path(canonical["path"])
                    or Path(binding["manifest_path"]) != Path(canonical["manifest_path"])
                ):
                    raise ValueError(
                        "相同benchmark strategy-parameter fitting identity不得對應不同physical truth: "
                        f"seed={seed}, arm={arm.arm_id}, unit={unit}"
                    )
                binding["plan_action"] = canonical.get("plan_action")
                binding["plan_status"] = canonical.get("plan_status", "")
                continue
            seen_units[unit] = binding
            path = Path(binding["path"])
            manifest_path = Path(binding["manifest_path"])
            variant_suffix = (
                "" if str(binding["producer_variant"]) == "canonical_schedule_v1"
                else f":{binding['producer_variant']}"
            )
            budget_suffix = (
                f":budget={int(binding['fitting_seed_count'])}x{int(binding['fitting_trials_per_seed'])}"
                if (
                    str(binding["producer_variant"]) == "fixed_multiseed_v1"
                    and int(binding.get("fitting_seed_count") or 0) > 0
                    and int(binding.get("fitting_trials_per_seed") or 0) > 0
                )
                else ""
            )
            profile_suffix = (
                f":profile={binding['training_profile_id']}"
                if str(binding["training_profile_id"] or "")
                else ""
            )
            variant = str(binding["producer_variant"])
            seed_role = "replicate" if variant == "fixed_multiseed_v1" else "seed"
            seed_value = str(seed)
            # Keep the approved P5 plan labels unchanged; distinguish other
            # validation protocols when historical sources share a seed/policy.
            validation_identity_suffix = ""
            if (
                str(binding["producer_variant"]) == "validation_budget_refit_v1"
                and (
                    str(binding["parameter_set_identity"]) != "PARAM-P5"
                    or str(binding["validation_protocol_id"]) != "validation_budget_refit_v1"
                )
            ):
                validation_identity_suffix = (
                    f":parameter_set={binding['parameter_set_identity']}"
                    f":protocol={binding['validation_protocol_id']}"
                )
            label = (
                f"param-benchmark:{robustness.benchmark_id}:{seed_role}={seed_value}:"
                f"{binding['family']}:{binding['evaluation_mode']}:{binding['param_policy']}"
                f"{variant_suffix}{budget_suffix}{profile_suffix}{validation_identity_suffix}"
            )
            state = _inspect_benchmark_strategy_parameter_binding(
                settings=settings,
                robustness=robustness,
                binding=binding,
                seed=int(seed),
                comparison_start=comparison_start,
                comparison_end=comparison_end,
            )
            if state is None:
                # The evaluation period is not yet bound, so a file's presence
                # cannot establish scientific reuse.  Still expose the actual
                # work action (including to all arms sharing this fitting unit).
                binding["plan_action"] = (
                    "CHECK" if path.is_file() or manifest_path.is_file() else "BUILD"
                )
                binding["plan_status"] = "PERIOD_PENDING"
                if binding["plan_action"] == "CHECK":
                    rows.append((
                        "CHECK", label,
                        "共同策略期間解析後由canonical Optimizer service驗證manifest／coverage／build contract；"
                        "不得因檔案存在直接視為REUSE",
                    ))
                else:
                    rows.append((
                        "BUILD", label,
                        _benchmark_parameter_build_detail(binding),
                    ))
                continue
            action = str(state["action"])
            binding["plan_action"] = action
            binding["plan_status"] = str(state.get("status") or "")
            if action == "REUSE":
                detail = project_relative_display_path(path, project_root=PROJECT_ROOT)
            elif action == "REPAIR":
                detail = (
                    "策略參數payload與Optimizer fitting contract相同；只快速修復benchmark publication manifest，"
                    "不重新執行fold optimizer"
                )
            elif action == "REBUILD":
                detail = (
                    "既有benchmark策略參數缺少／過期／scientific identity不符；由canonical Optimizer service自動REBUILD／RESUME"
                )
            else:
                detail = _benchmark_parameter_build_detail(binding)
            rows.append((action, label, detail))
    return rows, blockers, bindings



def _validate_strategy_parameter_producer_result(
    result: dict[str, Any], *, arm_id: str, seed: int
) -> tuple[Path, Path, str, str]:
    """Validate the shared producer -> robustness binding artifact contract.

    Every registered Strategy Parameter producer must publish the same durable
    artifact identity fields. The robustness consumer verifies those declared
    hashes against the actual payload before binding so a malformed producer
    fails at the contract boundary with a precise error instead of a late KeyError.
    """

    required = ("path", "manifest_path", "sha256", "scientific_sha256", "action")
    missing = tuple(key for key in required if result.get(key) in (None, ""))
    if missing:
        raise RuntimeError(
            "Strategy Parameter producer回傳contract不完整: "
            f"arm={arm_id}, seed={int(seed)}, missing={','.join(missing)}"
        )
    result_path = Path(result["path"])
    manifest_path = Path(result["manifest_path"])
    if not result_path.is_file():
        raise FileNotFoundError(
            "Strategy Parameter producer回傳的artifact不存在: "
            f"arm={arm_id}, seed={int(seed)}, path={result_path}"
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Strategy Parameter producer回傳的manifest不存在: "
            f"arm={arm_id}, seed={int(seed)}, path={manifest_path}"
        )
    actual_file_sha = compute_file_sha256(result_path)
    actual_scientific_sha = compute_strategy_param_scientific_sha256(result_path)
    if str(result["sha256"]) != str(actual_file_sha):
        raise RuntimeError(
            "Strategy Parameter producer file SHA與artifact不一致: "
            f"arm={arm_id}, seed={int(seed)}"
        )
    if str(result["scientific_sha256"]) != str(actual_scientific_sha):
        raise RuntimeError(
            "Strategy Parameter producer scientific SHA與artifact不一致: "
            f"arm={arm_id}, seed={int(seed)}"
        )
    return result_path, manifest_path, str(actual_file_sha), str(actual_scientific_sha)


def _ensure_benchmark_strategy_parameter_binding(
    *, settings, robustness, binding: dict[str, Any], seed: int,
    comparison_start: str, comparison_end: str,
) -> dict[str, Any]:
    """Materialize exactly one benchmark parameter binding via its canonical owner."""

    if robustness.benchmark_id is None:
        raise ValueError("historical robustness沒有benchmark parameter binding")
    workflow = get_breakout_quality_workflow_settings()
    required_schedule_end = resolve_strategy_parameter_required_schedule_end_for_mode(
        str(binding["evaluation_mode"]),
        comparison_start=str(comparison_start),
        comparison_end=str(comparison_end),
    )
    if required_schedule_end in (None, ""):
        raise RuntimeError(
            "robustness benchmark param缺少可解析required schedule end: "
            f"{binding['arm_id']}/seed={seed}"
        )
    if str(binding["producer_variant"]) == "raw_price_isolated_v1":
        result = ensure_raw_price_robustness_strategy_parameter_artifact(
            PROJECT_ROOT,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            comparison_end_date=str(required_schedule_end),
            training_profile_id=str(binding["training_profile_id"]),
        )
    elif str(binding["producer_variant"]) == "validation_budget_refit_v1":
        result = ensure_validation_budget_robustness_strategy_parameter_artifact(
            PROJECT_ROOT,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            policy=str(binding["param_policy"]),
            comparison_end_date=str(required_schedule_end),
            dataset=str(settings.dataset),
            max_positions=int(settings.max_positions),
            rotation=str(settings.rotation),
            fixed_risk=float(DEFAULT_FIXED_RISK),
            max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
            resume_parameter_training=True,
            quiet=False,
            parameter_set_identity=str(binding["parameter_set_identity"]),
            validation_protocol_id=str(binding["validation_protocol_id"]),
        )
    elif str(binding["producer_variant"]) in {"fixed_multiseed_v1", "fixed_single_seed_v1"}:
        result = ensure_fixed_multiseed_robustness_strategy_parameter_artifact(
            PROJECT_ROOT,
            training_profile_id=str(binding["training_profile_id"]),
            benchmark_id=str(robustness.benchmark_id),
            replication_seed=int(seed),
            policy=str(binding["param_policy"]),
            comparison_end_date=str(required_schedule_end),
            dataset=str(settings.dataset),
            max_positions=int(settings.max_positions),
            rotation=str(settings.rotation),
            fixed_risk=float(DEFAULT_FIXED_RISK),
            max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
            resume_parameter_training=True,
            quiet=False,
        )
    else:
        result = ensure_robustness_benchmark_strategy_parameter_artifact(
            PROJECT_ROOT,
            benchmark_id=str(robustness.benchmark_id),
            seed=int(seed),
            family=str(binding["family"]),
            evaluation_mode=str(binding["evaluation_mode"]),
            policy=str(binding["param_policy"]),
            comparison_end_date=str(required_schedule_end),
            dataset=str(settings.dataset),
            filter_id=str(workflow.filter_id),
            model_architecture=str(workflow.model_architecture),
            experiment_profile=str(workflow.experiment_profile),
            max_positions=int(settings.max_positions),
            rotation=str(settings.rotation),
            fixed_risk=float(DEFAULT_FIXED_RISK),
            max_position_cap_pct=float(DEFAULT_MAX_POSITION_CAP_PCT),
            resume_parameter_training=True,
            quiet=False,
        )
    result_path, manifest_path, file_sha256, scientific_sha256 = (
        _validate_strategy_parameter_producer_result(
            result, arm_id=str(binding["arm_id"]), seed=int(seed)
        )
    )
    return {
        **binding,
        "path": result_path,
        "manifest_path": manifest_path,
        "sha256": scientific_sha256,
        "evaluation_sha256": resolve_strategy_param_evaluation_identity_sha256(
            result_path,
            evaluation_mode=str(binding["evaluation_mode"]),
            start_date=str(comparison_start),
            end_date=str(comparison_end),
        ),
        "file_sha256": file_sha256,
        "manifest_sha256": compute_file_sha256(manifest_path),
        "parameter_payload_ready": True,
        "result_reuse_only": False,
        "producer_action": str(result["action"]),
    }


def _prepare_benchmark_strategy_parameter_artifacts(
    *, settings, robustness, benchmark_arms: tuple[StrategyComparisonArm, ...],
    comparison_start: str, comparison_end: str,
    reusable_observations: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    if robustness.benchmark_id is None:
        return {}
    built_by_unit: dict[tuple[str, ...], dict[str, Any]] = {}
    bindings: dict[tuple[str, int], dict[str, Any]] = {}
    reusable = dict(reusable_observations or {})
    for seed in robustness.resolved_seeds:
        for arm in benchmark_arms:
            binding = _benchmark_param_binding(
                settings=settings, robustness=robustness, arm=arm, seed=int(seed)
            )
            unit_key = (arm.arm_id, int(seed))
            reusable_item = reusable.get(unit_key)
            if reusable_item is not None:
                bindings[unit_key] = _binding_from_reusable_scientific_observation(
                    binding=binding,
                    reusable_item=reusable_item,
                    arm_id=arm.arm_id,
                    seed=int(seed),
                    comparison_start=str(comparison_start),
                    comparison_end=str(comparison_end),
                )
                continue
            unit = _benchmark_physical_unit(binding, seed)
            result = built_by_unit.get(unit)
            if result is not None and (
                Path(binding["path"]) != Path(result["path"])
                or Path(binding["manifest_path"]) != Path(result["manifest_path"])
            ):
                # AI: Match the read-only plan's one-physical-truth invariant.
                # Never silently route a distinct arm's fitting identity to the
                # first arm's artifact simply because their dedup keys match.
                raise ValueError(
                    "相同benchmark strategy-parameter fitting identity不得對應不同physical truth: "
                    f"seed={seed}, arm={arm.arm_id}, unit={unit}"
                )
            if result is None:
                result = _ensure_benchmark_strategy_parameter_binding(
                    settings=settings,
                    robustness=robustness,
                    binding=binding,
                    seed=int(seed),
                    comparison_start=str(comparison_start),
                    comparison_end=str(comparison_end),
                )
                built_by_unit[unit] = result
                print(
                    "[" + styled_workflow_status(str(result["producer_action"])) + "]"
                    + f" seed={seed} "
                    + f"{binding['family']}/{binding['evaluation_mode']} "
                    + f"{binding['param_policy']}"
                    + (
                        "" if str(binding["producer_variant"]) == "canonical_schedule_v1"
                        else f" [{binding['producer_variant']}]"
                    )
                )
            # AI: Reuse one verified physical result, not the same mutable arm
            # binding; every replay and output row retains its owning arm ID.
            bindings[(arm.arm_id, int(seed))] = {
                **result, "arm_id": arm.arm_id, "seed": int(seed),
            }
    return bindings


def _binding_from_reusable_scientific_observation(
    *, binding: dict[str, Any], reusable_item: dict[str, Any], arm_id: str, seed: int,
    comparison_start: str, comparison_end: str,
) -> dict[str, Any]:
    """Bind a durable reused result without forcing its parameter prerequisite.

    The source observation already commits the replay-affecting parameter SHA.  A
    current parameter payload is only considered usable when discovery explicitly
    pinned the same SHA from a canonical REUSE/REPAIR state.  BUILD/REBUILD targets
    are intentionally ignored here: result reuse is upstream of parameter repair.
    """

    source_row = dict(reusable_item.get("row") or {})
    source_signature = dict(reusable_item.get("signature") or {})
    signature_param_sha = _normalized_hash_value(
        dict(source_signature.get("benchmark_parameter") or {}).get("sha256")
    )
    scientific_sha = _normalized_hash_value(source_row.get("strategy_param_sha256"))
    if not scientific_sha or not signature_param_sha:
        raise ValueError(
            "registered robustness result缺少strategy param scientific identity: "
            f"{arm_id}/seed={seed}"
        )
    if scientific_sha != signature_param_sha:
        raise ValueError(
            "registered robustness result row/contract strategy param identity不一致: "
            f"{arm_id}/seed={seed}"
        )
    trusted_current_sha = _normalized_hash_value(
        reusable_item.get("current_parameter_sha256")
    )
    if trusted_current_sha and trusted_current_sha != scientific_sha:
        raise ValueError(
            "registered robustness result與current trusted benchmark param scientific identity不一致: "
            f"{arm_id}/seed={seed}"
        )

    result_path = Path(binding["path"])
    manifest_path = Path(binding["manifest_path"])
    payload_ready = bool(trusted_current_sha and result_path.is_file())
    if payload_ready:
        current_scientific_sha = _normalized_hash_value(
            compute_strategy_param_scientific_sha256(result_path)
        )
        if current_scientific_sha != scientific_sha:
            raise ValueError(
                "registered robustness result與current benchmark param payload不一致: "
                f"{arm_id}/seed={seed}"
            )
        evaluation_sha256 = resolve_strategy_param_evaluation_identity_sha256(
            result_path,
            evaluation_mode=str(binding["evaluation_mode"]),
            start_date=str(comparison_start),
            end_date=str(comparison_end),
        )
        file_sha256 = compute_file_sha256(result_path)
    else:
        evaluation_sha256 = None
        file_sha256 = None

    return {
        **binding,
        "path": result_path,
        "manifest_path": manifest_path,
        "sha256": scientific_sha,
        "evaluation_sha256": evaluation_sha256,
        "file_sha256": file_sha256,
        "manifest_sha256": (
            compute_file_sha256(manifest_path)
            if payload_ready and manifest_path.is_file()
            else str(source_row.get("strategy_param_manifest_sha256") or "")
        ),
        "parameter_payload_ready": payload_ready,
        "result_reuse_only": not payload_ready,
    }


def _benchmark_identity_payload(
    bindings: dict[tuple[str, int], dict[str, Any]]
) -> dict[str, Any]:
    """Return parameter scientific identity plus non-scientific publication hashes.

    ``sha256`` is the stable runtime-effective schedule identity.  ``file_sha256``
    and ``manifest_sha256`` remain available only for provenance / exact-byte legacy
    migration; contract construction removes them before computing the scientific
    fingerprint.
    """

    return {
        f"{arm_id}:seed={seed}": {
            "identity_schema": STRATEGY_PARAM_SCIENTIFIC_IDENTITY_SCHEMA,
            "family": item["family"],
            "evaluation_mode": item["evaluation_mode"],
            "param_policy": item["param_policy"],
            "sha256": item["sha256"],
            "file_sha256": item.get("file_sha256"),
            "manifest_sha256": item.get("manifest_sha256"),
        }
        for (arm_id, seed), item in sorted(bindings.items())
    }


def _scientific_benchmark_parameter_identities(
    identities: dict[str, Any],
) -> dict[str, Any]:
    """Strip byte-level publication provenance from robustness scientific identity."""

    result: dict[str, Any] = {}
    for key, raw in dict(identities or {}).items():
        item = dict(raw or {})
        result[str(key)] = {
            field: item.get(field)
            for field in (
                "identity_schema", "family", "evaluation_mode", "param_policy", "sha256"
            )
            if item.get(field) not in (None, "")
        }
    return result


def _benchmark_parameter_publication_identities(
    identities: dict[str, Any],
) -> dict[str, Any]:
    """Return exact-byte provenance excluded from scientific fingerprinting."""

    result: dict[str, Any] = {}
    for key, raw in dict(identities or {}).items():
        item = dict(raw or {})
        publication = {
            field: item.get(field)
            for field in ("file_sha256", "manifest_sha256")
            if item.get(field) not in (None, "")
        }
        if publication:
            result[str(key)] = publication
    return result


def _strategy_only_benchmark_arms(
    benchmark_arms: tuple[StrategyComparisonArm, ...], model_arms: tuple[StrategyComparisonArm, ...]
) -> tuple[StrategyComparisonArm, ...]:
    model_ids = {arm.arm_id for arm in model_arms}
    return tuple(arm for arm in benchmark_arms if arm.arm_id not in model_ids)


def _resolve_same_seed_baseline_arm(
    *, settings, strategy_only_arms: tuple[StrategyComparisonArm, ...], model_arm: StrategyComparisonArm
) -> StrategyComparisonArm:
    model_policy = resolve_strategy_comparison_arm_param_policy(settings, model_arm)
    matches = [
        candidate for candidate in strategy_only_arms
        if candidate.param_source == model_arm.param_source
        and resolve_strategy_comparison_arm_param_policy(settings, candidate) == model_policy
        and candidate.rule_policy == model_arm.rule_policy
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "model benchmark arm無法唯一解析same-seed DL-off baseline: "
            f"arm={model_arm.arm_id}, matches={[item.arm_id for item in matches]}"
        )
    return matches[0]


def _strategy_only_baseline_context_available(
    *, output_dir: Path, settings, arm: StrategyComparisonArm, binding: dict[str, Any],
    comparison_start: str, comparison_end: str,
) -> bool:
    """Validate transient DL-off replay context before spending GPU time.

    Missing/corrupt retained context is a normal cache-miss signal.  The shared
    comparison loader wraps JSON/file read failures in ``RuntimeError`` for
    user-facing diagnostics, so unwrap only those known I/O/schema causes here;
    unexpected RuntimeError still propagates instead of being silently hidden.
    """

    if not bool(binding.get("parameter_payload_ready", True)):
        return False

    all_off = arm.rule_policy == "all_off"
    try:
        _load_reusable_no_filter_baseline(
            output_dir,
            comparison_mode=COMPARISON_MODE_SCORE_RANKING,
            expected_dataset=str(settings.dataset),
            expected_params_sha256=str(binding["evaluation_sha256"]),
            expected_param_policy=resolve_strategy_comparison_arm_param_policy(settings, arm),
            expected_param_evaluation_mode=str(binding["evaluation_mode"]),
            expected_optional_entry_filter_policy=(
                OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF
                if all_off else OPTIONAL_ENTRY_FILTER_POLICY_CURRENT
            ),
            expected_shared_param_overrides=(
                dict(ALL_RULE_FILTERS_OFF_OVERRIDES) if all_off else {}
            ),
            expected_max_positions=int(settings.max_positions),
            expected_enable_rotation=settings.rotation == "on",
            expected_start_date=str(comparison_start),
            expected_end_date=str(comparison_end),
        )
        return True
    except (
        OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError,
        TypeError, ValueError, pd.errors.ParserError,
    ):
        return False
    except RuntimeError as exc:
        if isinstance(exc.__cause__, (OSError, UnicodeDecodeError, json.JSONDecodeError)):
            return False
        raise


def _strategy_only_baseline_action(
    *, scientific_result_exists: bool, baseline_context_required: bool, baseline_context_available: bool
) -> str:
    """Choose whether a strategy-only benchmark unit needs replay work.

    Scientific seed results are durable.  The baseline replay directory is only a
    transient dependency for a model-arm replay, so a completed unit must not be
    rerun merely because normal retention cleanup removed that directory.
    """

    state = resolve_strategy_result_state(
        verified_evidence={} if scientific_result_exists else None,
        context_required=baseline_context_required,
        context_ready=baseline_context_available,
    )
    return {
        RESULT_ACTION_RUN: "RUN_SCIENTIFIC",
        RESULT_ACTION_REBUILD_CONTEXT: "REBUILD_CONTEXT",
        RESULT_ACTION_REUSE: "REUSE",
    }[state.action]


def _run_strategy_only_benchmark_unit(
    *, settings, arm: StrategyComparisonArm, seed: int, seed_order: int, arm_order: int,
    params_path: Path, comparison_start: str, comparison_end: str, output_dir: Path,
    strategy_param_sha256: str, strategy_param_manifest_sha256: str,
    param_evaluation_mode: str,
) -> dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    started = time.perf_counter()
    payload = run_strategy_compare_baseline_arm(
        settings=settings,
        arm=arm,
        project_root=PROJECT_ROOT,
        params_path=str(params_path),
        output_dir=output_dir,
        comparison_start=str(comparison_start),
        comparison_end=str(comparison_end),
        quiet=True,
        param_evaluation_mode=str(param_evaluation_mode),
    )
    metrics = dict(payload.get("no_filter") or {})
    return {
        "arm_id": arm.arm_id,
        "name": arm.name,
        "seed": int(seed),
        "arm_order": int(arm_order),
        "seed_order": int(seed_order),
        "selected_epoch": 0,
        "fold_count": None,
        "training_elapsed_sec": 0.0,
        "replay_elapsed_sec": round(time.perf_counter() - started, 3),
        "model_sha256": None,
        "score_sha256": None,
        "runtime_source_identity_sha256": None,
        "strategy_param_sha256": str(strategy_param_sha256),
        "strategy_param_manifest_sha256": str(strategy_param_manifest_sha256),
        **{key: metrics.get(key) for _label, key, _unit in MEAN_METRICS},
        **{key: metrics.get(key) for key in COMMON_STRATEGY_REPORT_METRIC_KEYS},
        **{key: None for key in (*MODEL_PREDICTION_METRIC_KEYS, "continuous_target_id")},
        "yearly": _normalize_yearly_rows(
            payload.get("yearly"), arm_id=arm.arm_id, name=arm.name, seed=int(seed),
            seed_order=int(seed_order), arm_order=int(arm_order), result_side="no_filter",
        ),
        "baseline_dir": str(output_dir.resolve()),
    }


def _run_strategy_only_baseline_job(job: dict[str, Any]) -> dict[str, Any]:
    """Replay an independent seed/arm baseline in a Windows-spawned worker.

    Only the parent resolves and, if needed, builds canonical strategy params.
    Each worker consumes its verified binding in a distinct work directory;
    aggregate scientific evidence is committed by the parent, never by workers.
    """
    settings = get_strategy_comparison_settings(str(job["profile_id"]))
    return _run_strategy_only_benchmark_unit(
        settings=settings,
        arm=settings.arms[str(job["arm_id"])],
        seed=int(job["seed"]),
        seed_order=int(job["seed_order"]),
        arm_order=int(job["arm_order"]),
        params_path=Path(str(job["params_path"])),
        comparison_start=str(job["comparison_start"]),
        comparison_end=str(job["comparison_end"]),
        output_dir=Path(str(job["output_dir"])),
        strategy_param_sha256=str(job["strategy_param_sha256"]),
        strategy_param_manifest_sha256=str(job["strategy_param_manifest_sha256"]),
        param_evaluation_mode=str(job["param_evaluation_mode"]),
    )

def _required_parameter_sources(
    fixed_arms: tuple[StrategyComparisonArm, ...],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
) -> tuple[str, ...]:
    return tuple(sorted({arm.param_source for arm in (*fixed_arms, *stochastic_arms)}))


def _training_source_groups(
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    *,
    settings,
) -> tuple[tuple[str, tuple[tuple[int, StrategyComparisonArm], ...]], ...]:
    groups: dict[str, list[tuple[int, StrategyComparisonArm]]] = {}
    order: list[str] = []
    for arm_order, arm in enumerate(stochastic_arms, start=1):
        if not arm.dl_enabled or not str(arm.dl_id or "").strip():
            continue
        for dl_id in resolve_arm_runtime_dl_source_ids(settings, arm):
            if dl_id not in groups:
                groups[dl_id] = []
                order.append(dl_id)
            groups[dl_id].append((arm_order, arm))
    return tuple((dl_id, tuple(groups[dl_id])) for dl_id in order)


def _contract_stochastic_arms(
    contract: dict[str, Any], settings,
) -> tuple[StrategyComparisonArm, ...]:
    arms: list[StrategyComparisonArm] = []
    for item in contract.get("stochastic_arms") or ():
        raw = dict(item or {})
        arm_id = str(raw.get("arm_id") or "").strip()
        if not arm_id or any(arm.arm_id == arm_id for arm in arms):
            raise ValueError("robustness contract stochastic arm identity is empty/duplicated")
        arm = settings.arms.get(arm_id)
        if arm is None:
            # Historical evidence is validated under its own published roster.
            # Retiring an unrelated arm must not erase other completed units.
            # This object only describes retained evidence; current reuse is
            # separately authorized by robustness_arm_contract_matches_current.
            arm = StrategyComparisonArm(
                arm_id=arm_id, enabled=False, name=arm_id, description="Retained observation",
                param_source=str(raw["param_source"]), param_policy=raw.get("param_policy"),
                rule_policy=str(raw["rule_policy"]), dl_enabled=bool(raw.get("dl_id")),
                dl_id=raw.get("dl_id"), dl_runtime_mode=raw.get("dl_runtime_mode"),
                dl_runtime_options=raw.get("dl_runtime_options"),
                replay_contract_version=int(raw.get("replay_contract_version", 1)),
                entry_strategy=str(raw.get("entry_strategy") or "Breakout"),
            )
        arms.append(arm)
    return tuple(arms)


def _contract_paired_contrasts(
    contract: dict[str, Any], settings, stochastic_arms: tuple[StrategyComparisonArm, ...],
) -> tuple[dict[str, Any], ...]:
    stochastic_by_id = {arm.arm_id: arm for arm in stochastic_arms}
    raw_specs = tuple(contract.get("paired_contrasts") or ())
    if not raw_specs and len(stochastic_arms) == 2:
        left, right = stochastic_arms
        raw_specs = ({
            "contrast_id": "legacy_default",
            "left": left.arm_id,
            "right": right.arm_id,
            "description": "歷史兩arm robustness預設同seed比較",
        },)
    resolved: list[dict[str, Any]] = []
    for raw in raw_specs:
        spec = dict(raw or {})
        left_id = str(spec.get("left") or "").strip()
        right_id = str(spec.get("right") or "").strip()
        left = stochastic_by_id.get(left_id)
        right = stochastic_by_id.get(right_id)
        if left is None or right is None:
            raise ValueError(
                "robustness contract paired contrast不屬於其stochastic arms: "
                f"left={left_id}, right={right_id}"
            )
        resolved.append({
            "contrast_id": str(spec.get("contrast_id") or f"{left_id}_vs_{right_id}"),
            "description": str(spec.get("description") or ""),
            "left": left,
            "right": right,
        })
    return tuple(resolved)


def _model_upstream_rows(status: dict[str, Any]) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Render upstream work directly from the shared Strategy preparation plan."""

    plan = status.get("preparation_plan")
    if plan is None:
        raise RuntimeError("Strategy Compare status缺少preparation_plan")
    rows: list[tuple[str, str, str]] = []
    blockers: list[str] = []
    for item in plan.actions:
        if not str(item.artifact_key).startswith("model-upstream:"):
            continue
        rows.append((item.action, item.artifact_key, item.description))
        if item.action == "BLOCKED":
            blockers.append(f"{item.artifact_key}: {item.description}")
    return rows, blockers


# Seed-sensitive Target teachers are *not* shared Dataset artifacts.  Resolve
# their dependencies from the canonical Target capability rather than assuming
# that a seed-42 or first-replicate preparation covers every robustness seed.
_trade_path_teacher_preparation_lock = Lock()


def _trade_path_teacher_requirements(experiment_profile: str):
    from services.breakout_quality.trade_path_target_source import (
        registered_trade_path_source,
    )

    source = registered_trade_path_source(str(experiment_profile))
    return () if source is None else tuple(sorted(source.dependencies, key=lambda item: item.priority))


def _trade_path_seed_plan(
    *, cfg, settings, model_arms, robustness_unit_states, model_source_reuse,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Read-only, seed-scoped canonical Optimizer dependencies for pending models.

    This is an addition to (not a substitute for) the shared Dataset plan.
    The exact strategy result and a verified Research model score are checked
    *before* inspecting the teacher, so neither forces an Optimizer rebuild.
    """
    from core.research_policy import get_research_artifact_preparation_policy

    auto_prepare = bool(
        get_research_artifact_preparation_policy().auto_prepare
        and settings.preparation.auto_prepare
    )
    rows: list[tuple[str, str, str]] = []
    blockers: list[str] = []
    visited: set[tuple[int, str]] = set()
    for dl_id, arms in _training_source_groups(tuple(model_arms), settings=settings):
        model = settings.dl_sources[str(dl_id)]
        requirements = _trade_path_teacher_requirements(str(model.experiment_profile))
        if not requirements:
            continue
        for raw_seed in cfg.resolved_seeds:
            seed = int(raw_seed)
            if all(
                robustness_unit_states.get((arm.arm_id, seed), {}).get("action")
                == RESULT_ACTION_REUSE
                for _arm_order, arm in arms
            ) or bool(model_source_reuse.get((str(dl_id), seed))):
                continue
            for requirement in requirements:
                identity = (seed, str(requirement.builder_type))
                if identity in visited:
                    continue
                visited.add(identity)
                key = f"model-teacher:{requirement.name}:seed={seed}"
                try:
                    state = requirement.inspect(project_root=PROJECT_ROOT, seed=seed)
                    action = str(state.get("action") or "BLOCKED").upper()
                    detail = str(state.get("reason") or "")
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    action = "BLOCKED"
                    detail = f"{type(exc).__name__}: {exc}"
                if action not in {"REUSE", "BUILD", "RESUME", "REBUILD"}:
                    action = "BLOCKED"
                if action != "REUSE" and not auto_prepare:
                    action = "BLOCKED"
                    detail = f"Canonical Optimizer automatic preparation disabled: {detail}"
                rows.append((action, key, detail))
                if action == "BLOCKED":
                    blockers.append(f"{key}: {detail}")
    return rows, blockers


def _prepare_trade_path_teacher_for_model(
    *, experiment_profile: str, seed: int, authorized: bool,
) -> None:
    """Authorized robustness training delegates missing teachers to the Optimizer.

    Perform the fresh read/produce/read sequence under one coordinator lock,
    so CN and CO (and any concurrent model workers) cannot publish the same
    seed-specific historical parameter truth concurrently.  No model/Target
    source is inferred or synthesized here.
    """
    from core.research_policy import get_research_artifact_preparation_policy

    requirements = _trade_path_teacher_requirements(experiment_profile)
    if not requirements:
        return
    with _trade_path_teacher_preparation_lock:
        for requirement in requirements:
            state = requirement.inspect(project_root=PROJECT_ROOT, seed=int(seed))
            action = str(state.get("action") or "BLOCKED").upper()
            if action == "REUSE":
                continue
            reason = str(state.get("reason") or "")
            if (action not in {"BUILD", "RESUME", "REBUILD"}
                    or not authorized
                    or not get_research_artifact_preparation_policy().auto_prepare):
                raise RuntimeError(
                    f"Robustness canonical Target teacher BLOCKED: "
                    f"{requirement.name}/seed={seed}: {reason}"
                )
            print(
                styled_workflow_status(f"[TEACHER {action}]")
                + f" seed={seed} | {requirement.name} | canonical Optimizer"
            )
            requirement.execute(project_root=PROJECT_ROOT, seed=int(seed))
            verified = requirement.inspect(project_root=PROJECT_ROOT, seed=int(seed))
            if str(verified.get("action") or "").upper() != "REUSE":
                raise RuntimeError(
                    "Robustness canonical Optimizer dependency still unverified: "
                    f"{requirement.name}/seed={seed}: {verified.get('reason')}"
                )


def _comparison_period_from_status(status: dict[str, Any]) -> tuple[str, str]:
    """Read the period resolved by the shared Strategy preparation owner."""

    period = dict(status.get("comparison_period") or {})
    start = str(period.get("start") or "").strip()
    end = str(period.get("end") or "").strip()
    if not start or not end:
        raise RuntimeError(
            "Multiple-seed robustness尚無法由共用Strategy preparation解析共同策略期間"
        )
    return start, end

def _parameter_plan_rows(
    *, settings, status: dict[str, Any], required_sources: tuple[str, ...]
) -> tuple[list[tuple[str, str, str]], list[str]]:
    action_by_key = {
        item.artifact_key: item for item in status["preparation_plan"].actions
    }
    rows: list[tuple[str, str, str]] = []
    blockers: list[str] = []
    for source_id in required_sources:
        key = f"param:{source_id}"
        item = action_by_key.get(key)
        if item is None:
            blockers.append(f"前置計畫缺少{key}")
            rows.append(("BLOCKED", key, "正式前置計畫缺少此參數工件"))
            continue
        rows.append((item.action, item.artifact_key, item.description))
        if item.action == "BLOCKED":
            blockers.append(f"{item.artifact_key}: {item.description}")
    return rows, blockers


def _robustness_plan_file_pins(*, contract, bindings, reused, model_artifacts):
    paths = set()
    for item in bindings.values():
        for key in ("path", "manifest_path"):
            if item.get(key) and Path(item[key]).is_file():
                paths.add(Path(item[key]))
    roots = {_run_root(contract)}
    for item in reused.values():
        roots.add(Path(item["source_run_root"]))
        if item.get("source_unit_receipt"):
            paths.add(Path(item["source_unit_receipt"]))
        for data in dict(dict(item.get("source_attribution") or {}).get("files") or {}).values():
            if dict(data or {}).get("path"):
                paths.add((PROJECT_ROOT / str(data["path"])).resolve())
    for root in roots:
        for name in (MANIFEST_FILENAME, SCIENTIFIC_OBSERVATIONS_MANIFEST_FILENAME,
                     SEED_RESULTS_FILENAME, SEED_YEARLY_RESULTS_FILENAME):
            path = root / name
            if path.is_file():
                paths.add(path)
    for item in model_artifacts.values():
        for key in ("score", "manifest", "audit", "model", "report"):
            if item.get(key):
                paths.add(Path(item[key]))
    return pin_files(paths)


def _render_robustness_execution_plan(
    *, cfg, settings, status: dict[str, Any], fixed_arms, stochastic_arms
) -> tuple[str, dict[str, Any]]:
    # Current end-to-end benchmark repeats the complete Compare Suite per outer
    # robustness replicate. Canonical production params are not a prerequisite.
    # Single-seed arms bind the outer seed directly; fixed-multiseed arms deterministically
    # expand that outer replicate identity into an inner fitting-seed bundle.
    if cfg.benchmark_id is not None:
        model_arms = _model_seed_sensitive_arms(settings, cfg, tuple(stochastic_arms))
        required_sources = ()
    else:
        model_arms = tuple(stochastic_arms)
        required_sources = _required_parameter_sources(tuple(fixed_arms), tuple(stochastic_arms))
    param_rows, param_blockers = _parameter_plan_rows(
        settings=settings, status=status, required_sources=required_sources
    )
    upstream_rows, upstream_blockers = _model_upstream_rows(status)
    blockers = [*param_blockers, *upstream_blockers]
    upstream_pending = any(row[0] in {"BUILD", "REBUILD", "RESUME"} for row in upstream_rows)
    # A missing optimizer Target teacher cannot erase an independently known
    # comparison period.  The shared Strategy preparation owner has already
    # resolved that period from verified PIT scores or canonical Dataset truth.
    # Keep the preparable upstream action, but inspect historic arm/seed results
    # by their own scientific identities before requesting any new optimizer.
    try:
        start, end = _comparison_period_from_status(status)
        period_text = f"{start} ～ {end}"
        period_error = None
    except (FileNotFoundError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        start = end = None
        if upstream_pending and not upstream_blockers:
            period_text = "待自動補建canonical Dataset／Target後解析"
            period_error = None
        else:
            period_text = f"BLOCKED: {type(exc).__name__}: {exc}"
            period_error = str(exc)
            blockers.append(str(exc))

    registered_scientific_reuse: dict[tuple[str, int], dict[str, Any]] = {}
    if (
        start is not None
        and end is not None
        and cfg.benchmark_id is not None
        and bool(cfg.reuse_completed)
    ):
        registered_scientific_reuse = _discover_registered_strategy_only_scientific_reuse(
            settings=settings,
            robustness=cfg,
            stochastic_arms=tuple(stochastic_arms),
            comparison_start=str(start),
            comparison_end=str(end),
        )

    benchmark_rows, benchmark_blockers, benchmark_bindings = _benchmark_parameter_plan_rows(
        settings=settings, robustness=cfg, benchmark_arms=tuple(stochastic_arms),
        comparison_start=start, comparison_end=end,
        reusable_observations=registered_scientific_reuse,
    )
    blockers.extend(benchmark_blockers)
    pending_work = any(
        row[0] in {"BUILD", "REBUILD", "RESUME", "CHECK", "REPAIR"}
        for row in (*param_rows, *benchmark_rows, *upstream_rows)
    )
    overall = "BLOCKED" if blockers else "PREPARABLE" if pending_work else "READY"
    rows = [*upstream_rows, *param_rows, *benchmark_rows]
    robustness_unit_states: dict[tuple[str, int], dict[str, Any]] = {
        unit: resolve_strategy_result_state(
            verified_evidence={
                "arm_id": unit[0],
                "seed": int(unit[1]),
                "source_run_root": project_relative_display_path(
                    Path(item["source_run_root"]), project_root=PROJECT_ROOT
                ),
            }
        ).as_dict()
        for unit, item in registered_scientific_reuse.items()
    }
    robustness_contract: dict[str, Any] | None = None
    resolved_bindings: dict[tuple[str, int], dict[str, Any]] = {}
    # The signed scientific observations are scoped per arm/seed. A new P19
    # teacher may be pending while all *older* benchmark parameters and Dataset
    # evidence are verified. In that case compute a read-only result contract
    # for discovering unaffected observations; never start replay or declare
    # the complete workflow READY until the teacher producer finishes.
    # Missing Dataset truth blocks model-sensitive inspection. Pending arm/seed
    # parameter bindings are excluded individually from the read-only view.
    dataset_ready = not any(
        action != "REUSE" and str(key).endswith(":dataset_core")
        for action, key, _description in upstream_rows
    )
    # Do not let an *unbuilt new arm* suppress signed old arm/seed evidence.
    # Project only certified current parameter bindings onto the read-only
    # contract. An absent SHA makes scientific_unit_signature return None,
    # so an unbuilt P19 arm is never misreported as a reusable result.
    reusable_benchmark_bindings = {
        unit: item for unit, item in benchmark_bindings.items()
        if str(item.get("plan_action") or "") in {"REUSE", "RESULT_REUSE"}
    }
    # Historical non-benchmark robustness has no per-seed parameter bindings;
    # retain its original READY-only path. Benchmark mode must never create an
    # executable READY plan with a partial signed arm/seed inventory.
    if cfg.benchmark_id is not None and overall == "READY":
        expected_units = {
            (arm.arm_id, int(seed)) for arm in stochastic_arms
            for seed in cfg.resolved_seeds
        }
        if set(reusable_benchmark_bindings) != expected_units:
            blockers.append("Benchmark robustness READY state缺少完整且合格的arm×seed參數身分")
            overall = "BLOCKED"
    can_inspect_benchmark_results = (
        (overall == "READY") if cfg.benchmark_id is None
        else bool(reusable_benchmark_bindings)
    )
    if (
        start is not None and end is not None and not blockers
        and dataset_ready and can_inspect_benchmark_results
    ):
        try:
            resolved_bindings: dict[tuple[str, int], dict[str, Any]] = {}
            # Multiple arms can consume one physical parameter truth. Derive its
            # hashes/evaluation view only once per planning call; never persist
            # this memo beyond the call or merge the independent arm-seed rows.
            physical_views: dict[
                tuple[Path, Path, str, str, str],
                tuple[dict[str, Any], tuple[tuple, tuple]],
            ] = {}
            for unit, item in reusable_benchmark_bindings.items():
                path = Path(item["path"])
                manifest_path = Path(item["manifest_path"])
                reused = registered_scientific_reuse.get(unit)
                if reused is not None:
                    resolved_bindings[unit] = _binding_from_reusable_scientific_observation(
                        binding=item,
                        reusable_item=reused,
                        arm_id=str(unit[0]),
                        seed=int(unit[1]),
                        comparison_start=str(start),
                        comparison_end=str(end),
                    )
                    continue
                view_key = (
                    path, manifest_path, str(item["evaluation_mode"]),
                    str(start), str(end),
                )
                cached = physical_views.get(view_key)
                if cached is None:
                    if not path.is_file():
                        raise FileNotFoundError(f"benchmark parameter artifact missing: {unit}")
                    if not manifest_path.is_file():
                        raise FileNotFoundError(f"benchmark parameter manifest missing: {unit}")
                    before = (file_change_signature(path), file_change_signature(manifest_path))
                    physical_identity = {
                        "sha256": compute_strategy_param_scientific_sha256(path),
                        "evaluation_sha256": resolve_strategy_param_evaluation_identity_sha256(
                            path,
                            evaluation_mode=str(item["evaluation_mode"]),
                            start_date=str(start),
                            end_date=str(end),
                        ),
                        "file_sha256": compute_file_sha256(path),
                        "manifest_sha256": compute_file_sha256(manifest_path),
                    }
                    after = (file_change_signature(path), file_change_signature(manifest_path))
                    if before != after:
                        raise RuntimeError(f"benchmark parameter changed during planning: {unit}")
                    physical_views[view_key] = (physical_identity, after)
                else:
                    physical_identity, after = cached
                    if (file_change_signature(path), file_change_signature(manifest_path)) != after:
                        raise RuntimeError(f"benchmark parameter changed during planning: {unit}")
                resolved_bindings[unit] = {
                    **item, **physical_identity,
                    "parameter_payload_ready": True,
                    "result_reuse_only": False,
                }
            # A normal atomic re-publication between arm observations is not a
            # valid multi-arm scientific snapshot. Let the existing planner mark
            # this run BLOCKED instead of binding mixed source revisions.
            for (path, manifest_path, _mode, _start, _end), (_identity, signature) in physical_views.items():
                if (file_change_signature(path), file_change_signature(manifest_path)) != signature:
                    raise RuntimeError("benchmark parameter changed during planning")
            robustness_contract = build_multi_seed_robustness_contract(
                robustness_id=cfg.robustness_id,
                comparison_period={"start": start, "end": end},
                artifact_identities=dict(status.get("artifact_identities") or {}),
                benchmark_parameter_identities=_benchmark_identity_payload(resolved_bindings),
            )
            registered_scientific_reuse.update(
                _discover_registered_model_scientific_reuse(
                    settings=settings, robustness=cfg,
                    current_contract=robustness_contract,
                    stochastic_arms=tuple(stochastic_arms),
                )
            )
            for unit, item in registered_scientific_reuse.items():
                if unit not in robustness_unit_states:
                    robustness_unit_states[unit] = resolve_strategy_result_state(
                        verified_evidence={
                            "arm_id": unit[0], "seed": int(unit[1]),
                            "source_run_root": project_relative_display_path(
                                Path(item["source_run_root"]), project_root=PROJECT_ROOT
                            ),
                        }
                    ).as_dict()
            _existing, _existing_yearly, exact_unit_states = (
                _resolve_existing_scientific_unit_states(
                    run_root=_run_root(robustness_contract),
                    contract=robustness_contract,
                    stochastic_arms=tuple(stochastic_arms),
                    reuse_completed=bool(cfg.reuse_completed),
                )
            )
            for unit, state in exact_unit_states.items():
                if str(state.get("action") or "") == RESULT_ACTION_REUSE or unit not in robustness_unit_states:
                    robustness_unit_states[unit] = state
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            blockers.append(f"既有Robustness result state無法驗證: {type(exc).__name__}: {exc}")
            overall = "BLOCKED"
            robustness_unit_states = {}
            robustness_contract = None
    # Research [1] model Rolling Robustness is a separate canonical producer.
    # Validate its score and fitted evidence before declaring a *model* REUSE;
    # this never means the new strategy replay itself is already completed.
    model_source_reuse: dict[tuple[str, int], bool] = {}
    model_source_artifacts: dict[tuple[str, int], dict[str, Any]] = {}
    if bool(cfg.reuse_completed) and start is not None and end is not None:
        for dl_id, arm_entries in _training_source_groups(tuple(model_arms), settings=settings):
            source = settings.dl_sources[str(dl_id)]
            workflow = get_breakout_quality_workflow_settings(
                experiment_profile=str(source.experiment_profile)
            )
            for seed in cfg.resolved_seeds:
                if all(
                    robustness_unit_states.get((arm.arm_id, int(seed)), {}).get("action") == RESULT_ACTION_REUSE
                    for _order, arm in arm_entries
                ):
                    continue
                evidence, _reason = inspect_reusable_model_research_rolling_score(
                    project_root=PROJECT_ROOT, source=source, workflow=workflow,
                    seed=int(seed), comparison_start=str(start), comparison_end=str(end),
                )
                model_source_reuse[(str(dl_id), int(seed))] = evidence is not None
                if evidence is not None:
                    model_source_artifacts[(str(dl_id), int(seed))] = dict(evidence)

    # The shared Dataset/parameter plan must be resolved first.  A missing
    # Dataset cannot be used to attest a seed's Optimizer runtime fingerprint.
    teacher_rows, teacher_blockers = (
        _trade_path_seed_plan(
            cfg=cfg, settings=settings, model_arms=model_arms,
            robustness_unit_states=robustness_unit_states,
            model_source_reuse=model_source_reuse,
        )
        if start is not None and end is not None else ([], [])
    )
    rows.extend(teacher_rows)
    blockers.extend(teacher_blockers)
    if teacher_blockers:
        overall = "BLOCKED"

    training_sources = _training_source_groups(tuple(model_arms), settings=settings)
    model_source_units = tuple(
        (str(dl_id), int(seed), entries)
        for dl_id, entries in training_sources
        for seed in cfg.resolved_seeds
    )
    model_source_strategy_reused_count = sum(
        all(
            robustness_unit_states.get((arm.arm_id, seed), {}).get("action") == RESULT_ACTION_REUSE
            for _order, arm in entries
        )
        for _dl_id, seed, entries in model_source_units
    )
    model_source_reuse_count = sum(bool(value) for value in model_source_reuse.values())
    model_source_pending_count = (
        len(model_source_units) - model_source_strategy_reused_count - model_source_reuse_count
    )
    pending_optimizer_search_groups: set[tuple[int, str, str, str, str, str]] = set()
    if cfg.benchmark_id is not None:
        for seed in cfg.resolved_seeds:
            for arm in stochastic_arms:
                binding = benchmark_bindings.get((arm.arm_id, int(seed)))
                if binding is None:
                    continue
                # Count only units whose canonical parameter producer actually needs
                # optimizer work.  Result REUSE, parameter REUSE and manifest-only
                # REPAIR are not pending searches.
                if str(binding.get("plan_action") or "") not in {"BUILD", "REBUILD"}:
                    continue
                pending_optimizer_search_groups.add((
                    int(seed),
                    str(binding["producer_variant"]),
                    str(binding.get("training_profile_id") or ""),
                    str(binding["family"]),
                    str(binding["evaluation_mode"]),
                    str(binding["param_policy"]),
                ))
    pit_workload_rows: list[tuple[str, str]] = []
    pit_training_sources = tuple(
        (dl_id, arm_entries)
        for dl_id, arm_entries in training_sources
        if settings.dl_sources[str(dl_id)].score_source == SCORE_SOURCE_SELECTION_POINT_IN_TIME
    )
    if pit_training_sources and start is not None and end is not None:
        fold_counts = []
        for dl_id, _arm_entries in pit_training_sources:
            fold_counts.append(
                1
                if _source_point_in_time_single_score_block(settings=settings, dl_id=str(dl_id))
                else len(
                    build_point_in_time_fold_periods(
                        start,
                        end,
                        fold_months=_source_point_in_time_fold_months(
                            settings=settings, dl_id=str(dl_id)
                        ),
                        fold_anchor=_source_point_in_time_fold_anchor_date(
                            settings=settings, dl_id=str(dl_id)
                        ),
                        single_score_block=False,
                    )
                )
            )
        if fold_counts:
            unique_fold_counts = sorted(set(fold_counts))
            fold_text = str(unique_fold_counts[0]) if len(unique_fold_counts) == 1 else "/".join(map(str, unique_fold_counts))
            pit_workload_rows += [
                ("PIT folds", f"{fold_text} folds / DL source / seed"),
                (
                    "PIT fold工作量",
                    f"{cfg.seed_count * sum(fold_counts)} slots（實際新訓練會扣除REUSE／rescore／跨mode checkpoint重用）",
                ),
            ]
    multiseed_fitting_budgets = {
        (
            str(item.get("training_profile_id") or ""),
            int(item.get("fitting_seed_count") or 0),
            int(item.get("fitting_trials_per_seed") or 0),
        )
        for item in benchmark_bindings.values()
        if int(item.get("fitting_seed_count") or 0) > 1
        and int(item.get("fitting_trials_per_seed") or 0) > 0
    }
    fitting_bundle_rows = ()
    if multiseed_fitting_budgets:
        budget_text = " / ".join(
            f"{seed_count} seeds x {trials_per_seed} trials"
            for _profile_id, seed_count, trials_per_seed
            in sorted(multiseed_fitting_budgets, key=lambda item: (item[1], item[2], item[0]))
        )
        fitting_bundle_rows = (("Strategy fitting budgets", budget_text),)

    metadata_rows = (
        ("整體狀態", overall),
        ("設定檔", "config/strategy_compare.py"),
        ("比較階段", settings.profile_label),
        ("共同策略期間", period_text),
        ("Seed數量", cfg.seed_count),
        (
            "Seed generator",
            f"deterministic benchmark / generator_seed={cfg.seed_generator_seed}",
        ),
        ("GPU training", f"workers={cfg.gpu_train_workers}"),
        ("CPU strategy replay", f"workers={cfg.cpu_replay_workers}"),
        ("Benchmark ID", cfg.benchmark_id or "-"),
        ("Benchmark seeds", ",".join(str(v) for v in cfg.resolved_seeds)),
        *fitting_bundle_rows,
        (
            "Strategy trials/fold",
            cfg.strategy_trials_per_fold if cfg.strategy_trials_per_fold is not None else "-",
        ),
        (
            "策略Benchmark單元",
            f"{cfg.seed_count * len(stochastic_arms)}（{len(stochastic_arms)} strategy arms × {cfg.seed_count} robustness replicates）",
        ),
        *(
            ((
                "策略Optimizer搜尋",
                (
                    f"{len(pending_optimizer_search_groups)} pending search units"
                    f"（scientific result REUSE={sum(state.get('action') == RESULT_ACTION_REUSE for state in robustness_unit_states.values())}/{cfg.seed_count * len(stochastic_arms)} arm×replicate）"
                ),
            ),)
            if cfg.benchmark_id is not None else ()
        ),
        (
            "模型訓練單元",
            (
                f"{model_source_pending_count} 待PIT／checkpoint確認"
                f"（Research模型score REUSE={model_source_reuse_count}，"
                f"策略結果REUSE略過={model_source_strategy_reused_count}，"
                f"來源總數={len(model_source_units)}）"
            ),
        ),
        *tuple(pit_workload_rows),
    )
    # AI: Only proven scientific-result states can display REUSE. An absent
    # state stays pending while prerequisites are unresolved, even if a model
    # score is reusable. The display does not inspect or modify any artifact.
    seed_rows = []
    for arm in stochastic_arms:
        actions = []
        for seed in cfg.resolved_seeds:
            state = robustness_unit_states.get((arm.arm_id, int(seed)))
            if state is not None:
                action = str(state["action"])
            elif overall == "BLOCKED":
                action = "BLOCKED"
            else:
                action = resolve_strategy_result_state(
                    verified_evidence=None, upstream_dependency_pending=overall != "READY",
                ).action
            actions.append(action)
        seed_rows.append((arm.arm_id, tuple(actions)))
    rendered_plan = render_strategy_execution_plan_surface(
        title=f"{cfg.label} 本次執行計畫",
        metadata_rows=metadata_rows,
        action_rows=rows,
        strategy_rows=[("RUN/REUSE", arm.arm_id, "Legacy fixed reference") for arm in fixed_arms],
        seeds=cfg.resolved_seeds,
        seed_rows=seed_rows,
    )
    work_plan = None
    evidence_pins = ()
    if robustness_contract is not None and overall == "READY":
        work_plan = RobustnessWorkPlan.build(
            fingerprint=str(robustness_contract["fingerprint"]),
            units=((arm.arm_id, int(seed)) for arm in stochastic_arms for seed in cfg.resolved_seeds),
            reuse_units=(unit for unit, state in robustness_unit_states.items()
                         if state.get("action") == RESULT_ACTION_REUSE),
            dependencies={arm.arm_id: resolve_arm_runtime_dl_source_ids(settings, arm)
                          if arm.dl_enabled else () for arm in stochastic_arms},
        )
        source_evidence = []
        for arm_id, seed in work_plan.reuse_units:
            item = registered_scientific_reuse.get((arm_id, seed))
            if item is not None:
                attribution = item.get("source_attribution")
            elif any(unit[1] == seed for unit in work_plan.source_units):
                attribution = _read_attribution_unit_manifest(
                    _run_root(robustness_contract), arm_id=arm_id, seed=seed,
                    expected_fingerprint=str(robustness_contract["fingerprint"]),
                )
            else:
                attribution = None
            for dl_id, identity in dict((attribution or {}).get("runtime_training_identities") or {}).items():
                source_evidence.append(((str(dl_id), seed), dict(identity)))
        work_plan = work_plan.bind_sources(source_evidence)
        for unit, artifacts in model_source_artifacts.items():
            work_plan.require_source_identity(unit, _runtime_replay_source_identities(
                {unit[0]: artifacts})[unit[0]])
        evidence_pins = _robustness_plan_file_pins(
            contract=robustness_contract, bindings=resolved_bindings,
            reused=registered_scientific_reuse, model_artifacts=model_source_artifacts,
        )
    return rendered_plan, {
        "overall_status": overall,
        "blockers": blockers,
        "required_param_sources": required_sources,
        "benchmark_param_bindings": benchmark_bindings,
        "robustness_unit_states": robustness_unit_states,
        "robustness_contract": robustness_contract,
        "resolved_benchmark_bindings": resolved_bindings,
        "registered_scientific_reuse": registered_scientific_reuse,
        "model_source_artifacts": model_source_artifacts,
        "work_plan": work_plan,
        "evidence_pins": evidence_pins,
        "registered_scientific_reuse_units": tuple(sorted(registered_scientific_reuse)),
        "comparison_period": None if start is None else {"start": start, "end": end},
        "period_error": period_error,
        "model_upstream_prepare_required": bool(upstream_pending),
    }


def _dataset_identity_snapshot(dataset: str, *, project_root: Path | None = None) -> dict[str, Any]:
    try:
        return build_source_data_inventory(PROJECT_ROOT if project_root is None else project_root, dataset)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        return {
            "status": "SOURCE_DATA_UNAVAILABLE",
            "dataset": str(dataset),
            "detail": str(exc),
        }


def _source_point_in_time_score_start_date(*, settings, dl_id: str) -> str | None:
    value = settings.dl_sources[str(dl_id)].point_in_time_score_start_date
    return None if value in (None, "") else str(value)


def _source_point_in_time_score_end_date(*, settings, dl_id: str) -> str | None:
    value = settings.dl_sources[str(dl_id)].point_in_time_score_end_date
    return None if value in (None, "") else str(value)


def _source_point_in_time_single_score_block(*, settings, dl_id: str) -> bool:
    return bool(settings.dl_sources[str(dl_id)].point_in_time_single_score_block)


def _source_point_in_time_fold_months(*, settings, dl_id: str) -> int:
    source = settings.dl_sources[str(dl_id)]
    if source.point_in_time_fold_months is not None:
        return int(source.point_in_time_fold_months)
    workflow = get_breakout_quality_workflow_settings(
        experiment_profile=str(source.experiment_profile)
    )
    return int(workflow.point_in_time_fold_months)


def _source_point_in_time_fold_anchor_date(*, settings, dl_id: str) -> str | None:
    source = settings.dl_sources[str(dl_id)]
    value = source.point_in_time_fold_anchor_date
    return None if value in (None, "") else str(value)


def _point_in_time_training_policy_snapshot(
    *, experiment_profile: str, fold_months: int | None = None, fold_anchor_date: str | None = None,
    single_score_block: bool = False, score_start_date: str | None = None, score_end_date: str | None = None
) -> dict[str, Any]:
    workflow = get_breakout_quality_workflow_settings(experiment_profile=str(experiment_profile))
    return {
        "fold_months": int(
            workflow.point_in_time_fold_months if fold_months is None else fold_months
        ),
        "fold_anchor_date": (None if fold_anchor_date in (None, "") else str(fold_anchor_date)),
        "single_score_block": bool(single_score_block),
        "score_start_date": None if score_start_date in (None, "") else str(score_start_date),
        "score_end_date": None if score_end_date in (None, "") else str(score_end_date),
        "inner_validation_months": int(workflow.point_in_time_inner_validation_months),
        "min_train_groups": int(workflow.point_in_time_min_train_groups),
        "min_validation_groups": int(workflow.point_in_time_min_validation_groups),
        "min_score_groups": int(workflow.point_in_time_min_score_groups),
        "resume": bool(workflow.point_in_time_resume),
    }


def _continuous_training_defaults_snapshot() -> dict[str, Any]:
    # AI: FIT owns the scientific settings; this envelope retains its published keys.
    fitting = current_default_fitting_settings()
    return {
        "epochs": fitting["max_epochs"],
        **{key: value for key, value in fitting.items() if key != "max_epochs"},
        "evaluation_batch_size": int(BREAKOUT_QUALITY_EVALUATION_BATCH_SIZE),
        "train_prefetch_batches": int(BREAKOUT_QUALITY_CONTINUOUS_RANKER_TRAIN_PREFETCH_BATCHES),
        "train_prefetch_workers": int(BREAKOUT_QUALITY_CONTINUOUS_RANKER_PREFETCH_WORKERS),
        "final_refit_mode": str(BREAKOUT_QUALITY_FINAL_REFIT_MODE),
        "device": str(BREAKOUT_QUALITY_TORCH_DEVICE),
        "mixed_precision": bool(BREAKOUT_QUALITY_USE_MIXED_PRECISION),
        "mixed_precision_dtype": str(BREAKOUT_QUALITY_MIXED_PRECISION_DTYPE),
        "deterministic_algorithms": bool(BREAKOUT_QUALITY_DETERMINISTIC_ALGORITHMS),
        "allow_tf32": bool(BREAKOUT_QUALITY_ALLOW_TF32),
        "preload_feature_bank": bool(BREAKOUT_QUALITY_PRELOAD_FEATURE_BANK),
    }


def _robustness_source_contract(settings, dl_id: str) -> dict[str, Any]:
    source = settings.dl_sources[str(dl_id)]
    return {
        "dl_id": source.dl_id,
        "filter_id": source.filter_id,
        "model_architecture": source.model_architecture,
        "experiment_profile": source.experiment_profile,
        "threshold": source.threshold,
        "score_source": source.score_source,
        "experiment_profile_manifest": get_breakout_quality_experiment_profile(
            source.experiment_profile
        ).as_manifest_payload(),
        "point_in_time_training_policy": (
            _point_in_time_training_policy_snapshot(
                experiment_profile=source.experiment_profile,
                fold_months=_source_point_in_time_fold_months(settings=settings, dl_id=str(dl_id)),
                fold_anchor_date=_source_point_in_time_fold_anchor_date(settings=settings, dl_id=str(dl_id)),
                single_score_block=_source_point_in_time_single_score_block(settings=settings, dl_id=str(dl_id)),
                score_start_date=_source_point_in_time_score_start_date(settings=settings, dl_id=str(dl_id)),
                score_end_date=_source_point_in_time_score_end_date(settings=settings, dl_id=str(dl_id)),
            ) if str(source.score_source) == "selection_point_in_time" else None
        ),
    }


def _robustness_benchmark_arm_contract(settings, robustness, arm: StrategyComparisonArm) -> dict[str, Any]:
    """The published Robustness schema, shared by its writer and read-only users."""
    payload = {
        "arm_id": arm.arm_id,
        "param_source": arm.param_source,
        "param_policy": resolve_strategy_comparison_arm_param_policy(settings, arm),
        "rule_policy": arm.rule_policy,
        "seed_pairing": _robustness_arm_seed_pairing_semantics(
            settings=settings, robustness=robustness, arm=arm
        ),
        "strategy_seed_sensitive": arm.arm_id in set(robustness.benchmark_strategy_arm_ids),
        "model_seed_sensitive": arm.arm_id in set(robustness.model_seed_sensitive_arm_ids),
    }
    for key in ("entry_strategy", "replay_contract_version"):
        if key in arm.as_dict():
            payload[key] = arm.as_dict()[key]
    if arm.dl_enabled and arm.dl_id:
        payload.update({
            "dl_id": arm.dl_id, "dl_runtime_mode": arm.dl_runtime_mode,
            "dl_runtime_options": dict(arm.dl_runtime_options or {}),
            "runtime_dl_sources": [
                _robustness_source_contract(settings, dl_id)
                for dl_id in resolve_arm_runtime_dl_source_ids(settings, arm)
            ],
        })
    return payload


def robustness_arm_contract_matches_current(*, settings, robustness, arm_id: str, pinned: dict[str, Any]) -> bool:
    """Parse the Robustness envelope before comparing its scientific inputs.

    Robustness publishes effective param_policy and infers DL enablement from
    dl_id. It is not the ordinary StrategyComparisonArm serialization.
    """
    from services.research.strategy_compare_reuse import replay_arm_contract_matches

    arm = settings.arms.get(arm_id)
    if arm is None or not isinstance(pinned, dict):
        return False
    expected = _robustness_benchmark_arm_contract(settings, robustness, arm)
    if not replay_arm_contract_matches(
        dict(expected, dl_enabled=bool(expected.get("dl_id"))),
        dict(pinned, dl_enabled=bool(pinned.get("dl_id"))),
    ):
        return False
    fields = ("arm_id", "seed_pairing", "strategy_seed_sensitive", "model_seed_sensitive")
    if any(pinned.get(key) != expected.get(key) for key in fields):
        return False
    published_sources = pinned.get("runtime_dl_sources") or []
    expected_sources = expected.get("runtime_dl_sources") or []
    if (not isinstance(published_sources, list)
            or any(not isinstance(source, dict) for source in published_sources)):
        return False
    published_by_id = {str(source.get("dl_id") or ""): source for source in published_sources}
    return bool(
        len(published_by_id) == len(published_sources)
        and published_by_id == {str(source["dl_id"]): source for source in expected_sources}
    )


def build_multi_seed_robustness_contract(
    *,
    robustness_id: str | None = None,
    comparison_period: dict[str, Any] | None = None,
    artifact_identities: dict[str, Any] | None = None,
    benchmark_parameter_identities: dict[str, Any] | None = None,
) -> dict[str, Any]:
    robustness = get_strategy_multi_seed_robustness_settings(robustness_id)
    settings = get_strategy_comparison_settings(robustness.profile_id)
    fixed, stochastic = _robustness_arms(settings, robustness)
    seeds = tuple(int(value) for value in robustness.resolved_seeds)
    resolved_period = dict(comparison_period or {})
    if not resolved_period:
        resolved_period = {"start": settings.start_date, "end": settings.end_date}
    identities = dict(artifact_identities or {})
    raw_benchmark_parameter_identities = dict(benchmark_parameter_identities or {})
    scientific_benchmark_parameter_identities = _scientific_benchmark_parameter_identities(
        raw_benchmark_parameter_identities
    )
    benchmark_parameter_publication_identities = _benchmark_parameter_publication_identities(
        raw_benchmark_parameter_identities
    )
    parameter_identities = {}
    for arm in (*fixed, *stochastic):
        param_policy = resolve_strategy_comparison_arm_param_policy(settings, arm)
        binding_key = strategy_comparison_param_binding_key(arm.param_source, param_policy)
        raw_identity = identities.get(
            strategy_comparison_param_artifact_key(arm.param_source, param_policy)
        )
        if isinstance(raw_identity, dict):
            parameter_identities[binding_key] = {
                key: raw_identity.get(key)
                for key in ("sha256", "coverage_start", "coverage_end", "param_policy")
            }
    reference_baselines: dict[str, dict[str, Any]] = {}
    for reference_key, spec in robustness.romd_reference_baselines.items():
        expected_param_policy = str(spec.get("param_policy") or settings.param_policy).strip()
        reference_pool = stochastic if robustness.benchmark_id is not None else fixed
        matches = [
            arm for arm in reference_pool
            if arm.param_source == spec["param_source"]
            and resolve_strategy_comparison_arm_param_policy(settings, arm) == expected_param_policy
            and arm.rule_policy == spec["rule_policy"]
            and not arm.dl_enabled
        ]
        if len(matches) != 1:
            raise ValueError(
                "multi-seed RoMD reference無法唯一解析same-seed benchmark baseline: "
                f"reference={reference_key}, matches={len(matches)}"
            )
        matched = matches[0]
        reference_baselines[str(reference_key)] = {
            "arm_id": matched.arm_id, "name": matched.name,
            "param_source": matched.param_source,
            "param_policy": resolve_strategy_comparison_arm_param_policy(settings, matched),
            "rule_policy": matched.rule_policy,
        }
    scientific_reference_baselines = {
        key: {
            field: value
            for field, value in spec.items()
            if field != "name"
        }
        for key, spec in reference_baselines.items()
    }
    scientific = {
        "scientific_contract_version": ROBUSTNESS_SCIENTIFIC_CONTRACT_VERSION,
        "robustness_id": robustness.robustness_id,
        "profile_id": settings.profile_id,
        "suite_id": settings.suite_id,
        "dataset": settings.dataset,
        "dataset_identity": _dataset_identity_snapshot(settings.dataset),
        "param_policy": "per-arm",
        "arm_param_policies": {
            arm.arm_id: resolve_strategy_comparison_arm_param_policy(settings, arm)
            for arm in (*fixed, *stochastic)
        },
        "max_positions": int(settings.max_positions),
        "rotation": settings.rotation,
        "comparison_period": resolved_period,
        "parameter_artifact_identities": parameter_identities,
        "benchmark_id": robustness.benchmark_id,
        "benchmark_parameter_artifact_identities": scientific_benchmark_parameter_identities,
        "seed_count": int(robustness.seed_count),
        "seed_generator_seed": int(robustness.seed_generator_seed),
        "resolved_seeds": list(seeds),
        "strategy_trials_per_fold": robustness.strategy_trials_per_fold,
        "seed_pairing": _robustness_seed_pairing_semantics(settings, robustness),
        "benchmark_strategy_arm_ids": list(robustness.benchmark_strategy_arm_ids),
        "model_seed_sensitive_arm_ids": list(robustness.model_seed_sensitive_arm_ids),
        "consensus_reference_arm_ids": list(robustness.consensus_reference_arm_ids),
        "training_defaults": _continuous_training_defaults_snapshot(),
        "romd_reference_baselines": scientific_reference_baselines,
        "fixed_arms": [
            {
                "arm_id": arm.arm_id,
                "param_source": arm.param_source,
                "param_policy": resolve_strategy_comparison_arm_param_policy(settings, arm),
                "rule_policy": arm.rule_policy,
                **{key: arm.as_dict()[key]
                   for key in ("entry_strategy", "replay_contract_version")
                   if key in arm.as_dict()},
            }
            for arm in fixed
        ],
        "stochastic_arms": [
            _robustness_benchmark_arm_contract(settings, robustness, arm) for arm in stochastic
        ],
    }
    model_artifact_identity = _model_artifact_identity_payload(scientific)
    contract = {
        **scientific,
        "benchmark_parameter_publication_identities": benchmark_parameter_publication_identities,
        "model_artifact_fingerprint": canonical_json_sha256(
            model_artifact_identity, length=16
        ),
        "romd_reference_baselines": reference_baselines,
        "paired_contrasts": [dict(item) for item in robustness.paired_contrasts],
        "report_schema_version": ROBUSTNESS_SCHEMA_VERSION,
        "label": robustness.label,
        "execution_options": {
            "gpu_train_workers": int(robustness.gpu_train_workers),
            "cpu_replay_workers": int(robustness.cpu_replay_workers),
            "console_mode": robustness.console_mode,
            "progress_interval_seconds": float(robustness.progress_interval_seconds),
            "yearly_report": bool(robustness.yearly_report),
            "checkpoint_cache_root": robustness.checkpoint_cache_root,
        },
        "retention": {
            "keep_checkpoints": bool(robustness.keep_checkpoints),
            "keep_scores": bool(robustness.keep_scores),
            "keep_replay_details": bool(robustness.keep_replay_details),
            "keep_attribution_source": bool(robustness.keep_attribution_source),
        },
    }
    # 只有scientific identity改變才換fingerprint；console/report/parallelism/retention不觸發重訓。
    contract["fingerprint"] = canonical_json_sha256(scientific, length=16)
    return contract


def _model_artifact_identity_payload(scientific: dict[str, Any]) -> dict[str, Any]:
    """Return the DL fitting/score identity without strategy-parameter bindings.

    Strategy params affect C59/C60 replay results, not E/K/M model fitting.  Keep
    model work reusable across parameter-only robustness fingerprints whenever
    retention has preserved the required model/score artifacts.
    """

    model_sources: dict[str, dict[str, Any]] = {}
    for raw_arm in tuple(scientific.get("stochastic_arms") or ()):
        arm = dict(raw_arm or {})
        if not bool(arm.get("model_seed_sensitive")):
            continue
        for raw_source in tuple(arm.get("runtime_dl_sources") or ()):
            source = dict(raw_source or {})
            dl_id = str(source.get("dl_id") or "").strip()
            if dl_id:
                model_sources[dl_id] = source
    return {
        "model_artifact_contract_version": ROBUSTNESS_MODEL_ARTIFACT_CONTRACT_VERSION,
        "robustness_id": scientific.get("robustness_id"),
        "profile_id": scientific.get("profile_id"),
        "dataset": scientific.get("dataset"),
        "dataset_identity": scientific.get("dataset_identity"),
        "comparison_period": scientific.get("comparison_period"),
        "benchmark_id": scientific.get("benchmark_id"),
        # Seed membership belongs to the robustness result contract, not to the
        # model-artifact namespace. Each model child directory is already keyed
        # by the concrete seed, so expanding N=2 -> N=4 must not invalidate the
        # already fitted artifacts for seeds 1-2.
        "training_defaults": scientific.get("training_defaults"),
        "model_sources": [model_sources[key] for key in sorted(model_sources)],
    }


def _run_root(contract: dict[str, Any]) -> Path:
    cfg = get_strategy_multi_seed_robustness_settings(str(contract["robustness_id"]))
    return (PROJECT_ROOT / cfg.output_root / str(contract["fingerprint"])).resolve()


def _model_work_root(contract: dict[str, Any]) -> Path:
    cfg = get_strategy_multi_seed_robustness_settings(str(contract["robustness_id"]))
    model_fingerprint = str(
        contract.get("model_artifact_fingerprint") or contract["fingerprint"]
    )
    return (PROJECT_ROOT / cfg.model_work_root / model_fingerprint).resolve()


@contextmanager
def _exclusive_robustness_run(contract: dict[str, Any]):
    """Own both result publication and shared model workspace for one run.

    The locks are stable sibling files (never under the cleanup/movable trees).
    Acquire in a deterministic order to prevent opposite-order deadlocks when
    two result fingerprints share a model-work fingerprint.  The OS releases
    locks after process termination, allowing the next invocation to RESUME.
    """
    lock_paths = sorted({
        sibling_publication_lock_path(_run_root(contract)),
        sibling_publication_lock_path(_model_work_root(contract)),
    }, key=lambda path: str(path).casefold())
    with ExitStack() as stack:
        for lock_path in lock_paths:
            stack.enter_context(exclusive_file_lock(
                lock_path,
                conflict_message=(
                    "Robustness結果或共用模型暫存正在由另一程序執行；"
                    "本次停止以保留現有RESUME工件，請稍後從原入口重新執行"
                ),
            ))
        yield


def _check_resumable_robustness_manifest(
    run_root: Path, *, contract: dict[str, Any]
) -> None:
    """Do not overwrite invalid COMPLETED evidence or foreign RUNNING state.

    An interrupted RUNNING/FAILED run with the same fingerprint retains its
    partial seed/yearly observations, verified later by the canonical resolver.
    """
    path = Path(run_root) / MANIFEST_FILENAME
    if not path.is_file():
        return
    try:
        previous = _read_json(path)
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError("既有Robustness manifest無法驗證；保留原始證據，不覆寫") from exc
    previous_fingerprint = str(dict(previous.get("contract") or {}).get("fingerprint") or "")
    current_fingerprint = str(contract.get("fingerprint") or "")
    if previous_fingerprint != current_fingerprint:
        raise RuntimeError("既有Robustness結果與目前contract fingerprint衝突；禁止覆寫")
    if str(previous.get("status") or "") == "COMPLETED":
        raise RuntimeError(
            "既有Robustness結果標記COMPLETED但未通過完整SHA／報表契約驗證；"
            "禁止改寫歷史證據或將其視為RESUME"
        )
    if str(previous.get("status") or "") not in {"RUNNING", "FAILED"}:
        raise RuntimeError("既有Robustness結果狀態未知；禁止直接覆寫")


def _unit_key(arm_id: str, seed: int) -> str:
    return f"{arm_id}__seed_{int(seed)}"



def _attribution_source_root(run_root: Path) -> Path:
    return Path(run_root).resolve() / ATTRIBUTION_SOURCE_DIRNAME


def _attribution_unit_dir(run_root: Path, arm_id: str, seed: int) -> Path:
    return _attribution_source_root(run_root) / _unit_key(arm_id, seed)


def _gzip_copy_deterministic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            shutil.copyfileobj(src, gz)


def _csv_row_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _write_compact_attribution_source(
    *,
    pair_dir: Path,
    destination_dir: Path,
    job: dict[str, Any],
    arm: StrategyComparisonArm,
    dl,
    runtime_spec: dict[str, str],
) -> dict[str, Any]:
    prefix = str(runtime_spec["active_key"])
    source_files = {
        "trades": pair_dir / f"{prefix}_trades.csv",
        "equity": pair_dir / f"{prefix}_equity.csv",
        "daily_capacity": pair_dir / f"{prefix}_daily_capacity.csv",
        "selected_buys": pair_dir / f"{prefix}_selected_buys.csv",
        "execution": pair_dir / f"{prefix}_execution.csv",
    }
    missing = [path.name for path in source_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "compact attribution source缺少replay工件: " + ", ".join(missing)
        )
    destination_dir = Path(destination_dir).resolve()
    try:
        destination_dir.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("compact attribution destination必須位於專案root內") from exc
    shutil.rmtree(destination_dir, ignore_errors=True)
    destination_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for role, source in source_files.items():
        destination = destination_dir / f"{role}{source.suffix}.gz"
        _gzip_copy_deterministic(source, destination)
        files[role] = {
            "path": project_relative_display_path(destination, project_root=PROJECT_ROOT),
            "source_filename": source.name,
            "source_sha256": compute_file_sha256(source),
            "sha256": compute_file_sha256(destination),
            "row_count": _csv_row_count(source),
        }
    payload = {
        "schema_version": ATTRIBUTION_SOURCE_SCHEMA_VERSION,
        "scientific_fingerprint": str(job["scientific_fingerprint"]),
        "robustness_id": str(job["robustness_id"]),
        "profile_id": str(job["profile_id"]),
        "arm_id": arm.arm_id,
        "arm_name": arm.name,
        "arm_order": int(job["arm_order"]),
        "seed": int(job["seed"]),
        "seed_order": int(job["seed_order"]),
        "comparison_period": {
            "start": str(job["comparison_start"]),
            "end": str(job["comparison_end"]),
        },
        "param_source": arm.param_source,
        "rule_policy": arm.rule_policy,
        "dl_runtime_mode": arm.dl_runtime_mode,
        "dl_runtime_options": dict(arm.dl_runtime_options or {}),
        "dl_source": {
            "dl_id": dl.dl_id,
            "filter_id": dl.filter_id,
            "model_architecture": dl.model_architecture,
            "experiment_profile": dl.experiment_profile,
            "score_source": dl.score_source,
            "threshold": dl.threshold,
        },
        "training_identity": {
            "selected_epoch": int(job.get("selected_epoch", 0) or 0),
            "fold_count": job.get("fold_count"),
            "model_sha256": str(job.get("model_sha256") or "") or None,
            "score_sha256": str(job.get("score_sha256") or "") or None,
            "runtime_source_identity_sha256": str(job.get("runtime_source_identity_sha256") or "") or None,
        },
        "runtime_training_identities": dict(job.get("runtime_source_identities") or {}),
        "scientific_observation_validation": {
            "status": "PENDING",
            "verified_at_utc": None,
            "source": None,
        },
        "files": files,
    }
    _write_json(destination_dir / MANIFEST_FILENAME, payload)
    return payload


def _read_attribution_unit_manifest(
    run_root: Path,
    *,
    arm_id: str,
    seed: int,
    expected_fingerprint: str,
    require_verified: bool = True,
) -> dict[str, Any] | None:
    unit_dir = _attribution_unit_dir(run_root, arm_id, seed)
    path = unit_dir / MANIFEST_FILENAME
    if not path.is_file():
        return None
    try:
        payload = _read_json(path)
        if int(payload.get("schema_version") or 0) != ATTRIBUTION_SOURCE_SCHEMA_VERSION:
            return None
        if str(payload.get("scientific_fingerprint") or "") != str(expected_fingerprint):
            return None
        if str(payload.get("arm_id") or "") != str(arm_id) or int(payload.get("seed", -1)) != int(seed):
            return None
        validation = dict(payload.get("scientific_observation_validation") or {})
        if require_verified and str(validation.get("status") or "") != "VERIFIED":
            return None
        files = dict(payload.get("files") or {})
        for role in _ATTRIBUTION_ROLES:
            item = dict(files.get(role) or {})
            relative = str(item.get("path") or "")
            if not relative:
                return None
            file_path = (PROJECT_ROOT / relative).resolve()
            try:
                file_path.relative_to(PROJECT_ROOT)
            except ValueError:
                return None
            if not file_path.is_file():
                return None
            expected_sha = str(item.get("sha256") or "").strip().lower()
            if expected_sha and compute_file_sha256(file_path).lower() != expected_sha:
                return None
        return payload
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError):
        return None


def _mark_attribution_unit_verified(
    run_root: Path,
    *,
    arm_id: str,
    seed: int,
    expected_fingerprint: str,
    source: str,
) -> None:
    payload = _read_attribution_unit_manifest(
        run_root,
        arm_id=arm_id,
        seed=seed,
        expected_fingerprint=expected_fingerprint,
        require_verified=False,
    )
    if payload is None:
        raise RuntimeError(f"compact attribution source無法在驗證後標記READY: {arm_id}/seed={seed}")
    payload["scientific_observation_validation"] = {
        "status": "VERIFIED",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
    }
    _write_json(_attribution_unit_dir(run_root, arm_id, seed) / MANIFEST_FILENAME, payload)


def _attribution_ready_units(
    run_root: Path,
    *,
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    seeds: tuple[int, ...],
    fingerprint: str,
) -> set[tuple[str, int]]:
    ready: set[tuple[str, int]] = set()
    for arm in stochastic_arms:
        for seed in seeds:
            if _read_attribution_unit_manifest(
                run_root,
                arm_id=arm.arm_id,
                seed=int(seed),
                expected_fingerprint=fingerprint,
            ) is not None:
                ready.add((arm.arm_id, int(seed)))
    return ready



def _write_attribution_index_manifest(
    run_root: Path,
    *,
    contract: dict[str, Any],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    seeds: tuple[int, ...],
) -> Path:
    root = _attribution_source_root(run_root)
    units: list[dict[str, Any]] = []
    for arm in stochastic_arms:
        for seed in seeds:
            payload = _read_attribution_unit_manifest(
                run_root,
                arm_id=arm.arm_id,
                seed=int(seed),
                expected_fingerprint=str(contract["fingerprint"]),
            )
            if payload is None:
                raise RuntimeError(
                    f"compact attribution source不完整: {_unit_key(arm.arm_id, int(seed))}"
                )
            units.append({
                "arm_id": arm.arm_id,
                "arm_name": arm.name,
                "seed": int(seed),
                "seed_order": int(payload["seed_order"]),
                "manifest_path": project_relative_display_path(
                    _attribution_unit_dir(run_root, arm.arm_id, int(seed)) / MANIFEST_FILENAME,
                    project_root=PROJECT_ROOT,
                ),
            })
    index = {
        "schema_version": ATTRIBUTION_SOURCE_SCHEMA_VERSION,
        "scientific_fingerprint": str(contract["fingerprint"]),
        "robustness_id": str(contract["robustness_id"]),
        "profile_id": str(contract["profile_id"]),
        "comparison_period": dict(contract.get("comparison_period") or {}),
        "unit_count": len(units),
        "units": sorted(units, key=lambda item: (int(item["seed_order"]), str(item["arm_id"]))),
        "read_only_audit_source": True,
    }
    path = root / MANIFEST_FILENAME
    _write_json(path, index)
    return path


def _validate_rebuilt_observation(
    *,
    existing_row: dict[str, Any],
    rebuilt: dict[str, Any],
    existing_yearly: pd.DataFrame,
    tolerance: float = 1e-6,
) -> None:
    for _label, key, _unit in MEAN_METRICS:
        left = pd.to_numeric(pd.Series([existing_row.get(key)]), errors="coerce").iloc[0]
        right = pd.to_numeric(pd.Series([rebuilt.get(key)]), errors="coerce").iloc[0]
        if pd.isna(left) and pd.isna(right):
            continue
        if pd.isna(left) or pd.isna(right) or not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tolerance):
            raise RuntimeError(
                f"attribution rebuild scientific observation漂移: metric={key}, existing={left}, rebuilt={right}"
            )

    def optional_int(value: Any) -> int | None:
        parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return None if pd.isna(parsed) else int(parsed)

    for key in ("selected_epoch", "fold_count"):
        left = optional_int(existing_row.get(key))
        right = optional_int(rebuilt.get(key))
        if left != right:
            raise RuntimeError(
                f"attribution rebuild training identity漂移: field={key}, existing={left}, rebuilt={right}"
            )
    def optional_hash(value: Any) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value).strip().lower()

    for key in ("model_sha256", "score_sha256", "runtime_source_identity_sha256"):
        left = optional_hash(existing_row.get(key))
        right = optional_hash(rebuilt.get(key))
        if left and left != right:
            raise RuntimeError(
                f"attribution rebuild artifact identity漂移: field={key}, existing={left}, rebuilt={right}"
            )

    rebuilt_yearly = pd.DataFrame(rebuilt.get("yearly") or [])
    expected = existing_yearly.copy()
    if not expected.empty:
        expected = expected[["year", "return_pct", "is_complete_year"]].sort_values("year").reset_index(drop=True)
    if not rebuilt_yearly.empty:
        rebuilt_yearly = rebuilt_yearly[["year", "return_pct", "is_complete_year"]].sort_values("year").reset_index(drop=True)
    if len(expected) != len(rebuilt_yearly):
        raise RuntimeError("attribution rebuild年度observation列數漂移")
    for left, right in zip(expected.to_dict("records"), rebuilt_yearly.to_dict("records")):
        if int(left["year"]) != int(right["year"]) or bool(left["is_complete_year"]) != bool(right["is_complete_year"]):
            raise RuntimeError("attribution rebuild年度observation identity漂移")
        if not math.isclose(float(left["return_pct"]), float(right["return_pct"]), rel_tol=0.0, abs_tol=tolerance):
            raise RuntimeError("attribution rebuild年度報酬漂移")

def _load_seed_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        return frame
    frame["arm_id"] = frame["arm_id"].astype(str)
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    return frame


def _validate_seed_results_frame(
    frame: pd.DataFrame,
    *,
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    seeds: tuple[int, ...],
) -> None:
    if frame.empty:
        return
    required_columns = {
        "arm_id", "seed", "arm_order", "seed_order",
        *(key for _label, key, _unit in MEAN_METRICS),
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "multi-seed seed_results缺少欄位: " + ", ".join(missing_columns)
        )
    keys = [
        (str(row.arm_id), int(row.seed)) for row in frame.itertuples(index=False)
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("multi-seed seed_results存在重複arm/seed observation")
    expected = {
        (arm.arm_id, int(seed)) for arm in stochastic_arms for seed in seeds
    }
    unexpected = sorted(set(keys) - expected)
    if unexpected:
        preview = ", ".join(_unit_key(arm_id, seed) for arm_id, seed in unexpected[:4])
        raise ValueError(f"multi-seed seed_results含非本contract observation: {preview}")
    arm_order = {arm.arm_id: index for index, arm in enumerate(stochastic_arms, start=1)}
    seed_order = {int(seed): index for index, seed in enumerate(seeds, start=1)}
    for row in frame.itertuples(index=False):
        if int(row.arm_order) != arm_order[str(row.arm_id)]:
            raise ValueError(f"multi-seed seed_results arm_order不一致: {row.arm_id}")
        if int(row.seed_order) != seed_order[int(row.seed)]:
            raise ValueError(f"multi-seed seed_results seed_order不一致: {row.seed}")


def _write_seed_results(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_csv(path, frame, sort_columns=("arm_order", "seed_order"))


def _normalized_hash_value(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return ""
    return str(value).strip().lower()


def _validate_seed_result_scientific_identities(
    frame: pd.DataFrame, *, contract: dict[str, Any]
) -> None:
    """Reject stale/cross-run rows even when their arm/seed keys look valid."""

    if frame.empty or contract.get("benchmark_id") in (None, ""):
        return
    required = {"strategy_param_sha256", "strategy_param_manifest_sha256"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "multi-seed seed_results缺少strategy parameter identity欄位: "
            + ", ".join(missing)
        )
    identities = dict(contract.get("benchmark_parameter_artifact_identities") or {})
    model_ids = {str(value) for value in tuple(contract.get("model_seed_sensitive_arm_ids") or ())}
    for row in frame.to_dict("records"):
        arm_id = str(row.get("arm_id") or "")
        seed = int(row.get("seed"))
        expected = dict(identities.get(f"{arm_id}:seed={seed}") or {})
        if not expected:
            raise ValueError(
                f"multi-seed seed_results缺少contract parameter identity: {arm_id}/seed={seed}"
            )
        actual_param = _normalized_hash_value(row.get("strategy_param_sha256"))
        actual_manifest = _normalized_hash_value(row.get("strategy_param_manifest_sha256"))
        if actual_param != _normalized_hash_value(expected.get("sha256")):
            raise ValueError(
                f"multi-seed seed_results strategy param SHA stale: {arm_id}/seed={seed}"
            )
        if not actual_manifest:
            raise ValueError(
                f"multi-seed seed_results缺少strategy param manifest provenance: {arm_id}/seed={seed}"
            )
        if arm_id in model_ids:
            arm_contract = next(
                (
                    dict(item or {})
                    for item in tuple(contract.get("stochastic_arms") or ())
                    if str(dict(item or {}).get("arm_id") or "") == arm_id
                ),
                {},
            )
            runtime_sources = tuple(arm_contract.get("runtime_dl_sources") or ())
            score_sources = {
                str(dict(item or {}).get("score_source") or "").strip()
                for item in runtime_sources
                if str(dict(item or {}).get("score_source") or "").strip()
            }
            required_model_keys = ["score_sha256", "runtime_source_identity_sha256"]
            if score_sources != {"selection_point_in_time"}:
                required_model_keys.insert(0, "model_sha256")
            else:
                fold_count = pd.to_numeric(
                    pd.Series([row.get("fold_count")]), errors="coerce"
                ).iloc[0]
                if pd.isna(fold_count) or int(fold_count) < 1:
                    raise ValueError(
                        "multi-seed PIT model observation缺少合法fold_count: "
                        f"{arm_id}/seed={seed}"
                    )
            for key in required_model_keys:
                if not _normalized_hash_value(row.get(key)):
                    raise ValueError(
                        f"multi-seed model observation缺少{key}: {arm_id}/seed={seed}"
                    )


def _comparison_years(comparison_start: str, comparison_end: str) -> tuple[int, ...]:
    start_year = int(pd.Timestamp(comparison_start).year)
    end_year = int(pd.Timestamp(comparison_end).year)
    if end_year < start_year:
        raise ValueError(
            f"multi-seed comparison period年份顛倒: {comparison_start}~{comparison_end}"
        )
    return tuple(range(start_year, end_year + 1))


def _validate_seed_yearly_results_frame(
    frame: pd.DataFrame,
    *,
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    seeds: tuple[int, ...],
    expected_years: tuple[int, ...],
    require_complete_units: bool,
) -> None:
    if frame.empty:
        if require_complete_units:
            raise ValueError("multi-seed seed_yearly_results為空")
        return
    required = {
        "arm_id", "seed", "arm_order", "seed_order", "year",
        "return_pct", "is_complete_year",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "multi-seed seed_yearly_results缺少欄位: " + ", ".join(missing)
        )
    keys = [
        (str(row.arm_id), int(row.seed), int(row.year))
        for row in frame.itertuples(index=False)
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("multi-seed seed_yearly_results存在重複arm/seed/year observation")
    expected_units = {
        (arm.arm_id, int(seed)) for arm in stochastic_arms for seed in seeds
    }
    expected_year_set = {int(year) for year in expected_years}
    expected_keys = {
        (arm_id, seed, year)
        for arm_id, seed in expected_units
        for year in expected_year_set
    }
    actual_units = {(arm_id, seed) for arm_id, seed, _year in keys}
    unexpected_units = sorted(actual_units - expected_units)
    if unexpected_units:
        raise ValueError(
            "multi-seed seed_yearly_results含非本contract observation: "
            + ", ".join(_unit_key(arm_id, seed) for arm_id, seed in unexpected_units[:4])
        )
    unexpected_years = sorted({year for _arm_id, _seed, year in keys} - expected_year_set)
    if unexpected_years:
        raise ValueError(
            "multi-seed seed_yearly_results含comparison period外年度: "
            + ", ".join(str(year) for year in unexpected_years[:6])
        )
    if require_complete_units and set(keys) != expected_keys:
        missing_count = len(expected_keys - set(keys))
        raise ValueError(
            "multi-seed seed_yearly_results年度單元不完整: "
            f"expected={len(expected_keys)}, actual={len(keys)}, missing={missing_count}"
        )
    arm_order = {arm.arm_id: index for index, arm in enumerate(stochastic_arms, start=1)}
    seed_order = {int(seed): index for index, seed in enumerate(seeds, start=1)}
    for row in frame.itertuples(index=False):
        if int(row.arm_order) != arm_order[str(row.arm_id)]:
            raise ValueError(f"multi-seed seed_yearly_results arm_order不一致: {row.arm_id}")
        if int(row.seed_order) != seed_order[int(row.seed)]:
            raise ValueError(f"multi-seed seed_yearly_results seed_order不一致: {row.seed}")


def _validate_summary_seed_aggregates(
    summary: dict[str, Any], *, seed_frame: pd.DataFrame, contract: dict[str, Any]
) -> None:
    rows = {
        str(row.get("arm_id") or ""): dict(row)
        for row in tuple(summary.get("mean_strategy_metrics") or ())
        if str(row.get("type") or "") == "Multi-seed"
    }
    settings = get_strategy_comparison_settings(str(contract["profile_id"]))
    stochastic = _contract_stochastic_arms(contract, settings)
    for arm in stochastic:
        group = seed_frame[seed_frame["arm_id"].astype(str) == arm.arm_id]
        rendered = rows.get(arm.arm_id)
        if rendered is None or int(rendered.get("n") or -1) != len(group):
            raise ValueError(f"robustness summary seed aggregate缺少／N不一致: {arm.arm_id}")
        for _label, key, _unit in MEAN_METRICS:
            expected = _mean_or_none(group[key]) if key in group.columns else None
            actual_raw = rendered.get(key)
            actual = _finite_or_none(actual_raw)
            if expected is None and actual is None:
                continue
            if expected is None or actual is None or not math.isclose(
                float(expected), float(actual), rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(
                    f"robustness summary與seed_results不一致: arm={arm.arm_id}, metric={key}"
                )


def _build_durable_result_artifacts(run_root: Path) -> dict[str, dict[str, Any]]:
    artifacts: dict[str, dict[str, Any]] = {}
    for key, filename in DURABLE_RESULT_FILENAMES.items():
        path = run_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"robustness durable result缺少: {path}")
        artifacts[key] = {
            "path": project_relative_display_path(path, project_root=PROJECT_ROOT),
            **build_file_manifest(path),
        }
    return artifacts


def _validate_durable_result_artifacts(
    run_root: Path, artifacts: dict[str, Any], *, keys: tuple[str, ...] | None = None
) -> bool:
    """Validate durable artifacts at the requested evidence layer.

    ``seed_results`` and ``seed_yearly_results`` are scientific observations.
    ``summary`` and ``report`` are derived presentation artifacts that may be
    regenerated after renderer/schema maintenance without invalidating the
    expensive stochastic observations behind them.
    """

    if not artifacts:
        return False
    selected_keys = tuple(keys or DURABLE_RESULT_FILENAMES.keys())
    for key in selected_keys:
        filename = DURABLE_RESULT_FILENAMES.get(str(key))
        if filename is None:
            raise KeyError(f"未知robustness durable artifact key: {key}")
        item = dict(artifacts.get(key) or {})
        path = run_root / filename
        if not path.is_file() or Path(str(item.get("filename") or "")).name != filename:
            return False
        if int(item.get("size_bytes") or -1) != int(path.stat().st_size):
            return False
        expected_sha = _normalized_hash_value(item.get("sha256"))
        if not expected_sha or compute_file_sha256(path).lower() != expected_sha:
            return False
    return True


def _scientific_observation_manifest_path(run_root: Path) -> Path:
    return Path(run_root) / SCIENTIFIC_OBSERVATIONS_MANIFEST_FILENAME


def _build_scientific_observation_artifacts(
    run_root: Path, *, attribution_index_path: Path | None
) -> dict[str, dict[str, Any]]:
    artifacts: dict[str, dict[str, Any]] = {}
    for key in SCIENTIFIC_DURABLE_RESULT_KEYS:
        filename = DURABLE_RESULT_FILENAMES[key]
        path = Path(run_root) / filename
        if not path.is_file():
            raise FileNotFoundError(f"robustness scientific observation缺少: {path}")
        artifacts[key] = {
            "path": project_relative_display_path(path, project_root=PROJECT_ROOT),
            **build_file_manifest(path),
        }
    if attribution_index_path is not None:
        index_path = Path(attribution_index_path)
        if not index_path.is_file():
            raise FileNotFoundError(f"robustness attribution index缺少: {index_path}")
        artifacts["attribution_index"] = {
            "path": project_relative_display_path(index_path, project_root=PROJECT_ROOT),
            **build_file_manifest(index_path),
        }
    return artifacts


def _write_scientific_observation_manifest(
    run_root: Path,
    *,
    contract: dict[str, Any],
    seed_frame: pd.DataFrame,
    seed_yearly_frame: pd.DataFrame,
    attribution_index_path: Path | None,
) -> dict[str, Any]:
    """Commit expensive robustness observations independently from run/report status.

    This READY manifest is the commit marker for stochastic evidence within the
    exact scientific fingerprint. It intentionally excludes summary/report
    presentation so renderer refreshes or lifecycle retries do not alter evidence
    integrity. Cross-profile strategy-only unit reuse may consume this evidence only
    after this exact source commit validates and the arm×seed scientific signature
    matches the current desired unit.
    """

    payload = {
        "schema_version": SCIENTIFIC_OBSERVATIONS_SCHEMA_VERSION,
        "status": "READY",
        "committed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_fingerprint": str(contract["fingerprint"]),
        "contract": contract,
        "seed_strategy_observations": int(len(seed_frame)),
        "seed_yearly_observations": int(len(seed_yearly_frame)),
        "artifacts": _build_scientific_observation_artifacts(
            run_root, attribution_index_path=attribution_index_path
        ),
    }
    _write_json(_scientific_observation_manifest_path(run_root), payload)
    return payload


def _load_validated_scientific_observations(
    run_root: Path,
    *,
    contract: dict[str, Any],
    scientific_artifacts: dict[str, Any] | None,
) -> dict[str, Any]:
    """Load and validate the one canonical stochastic-observation evidence set."""

    fingerprint = str(contract.get("fingerprint") or "")
    settings = get_strategy_comparison_settings(str(contract["profile_id"]))
    stochastic = _contract_stochastic_arms(contract, settings)
    seeds = tuple(int(value) for value in tuple(contract.get("resolved_seeds") or ()))
    if not seeds:
        raise ValueError("robustness scientific observation缺少resolved seeds")

    seed_frame = _load_seed_results(Path(run_root) / SEED_RESULTS_FILENAME)
    _validate_seed_results_frame(seed_frame, stochastic_arms=stochastic, seeds=seeds)
    _validate_seed_result_scientific_identities(seed_frame, contract=contract)
    expected_units = {(arm.arm_id, int(seed)) for arm in stochastic for seed in seeds}
    actual_units = {
        (str(row.arm_id), int(row.seed)) for row in seed_frame.itertuples(index=False)
    }
    if actual_units != expected_units:
        raise ValueError("robustness scientific seed observation單元不完整")

    yearly_frame = _load_seed_yearly_results(Path(run_root) / SEED_YEARLY_RESULTS_FILENAME)
    comparison_period = dict(contract.get("comparison_period") or {})
    _validate_seed_yearly_results_frame(
        yearly_frame,
        stochastic_arms=stochastic,
        seeds=seeds,
        expected_years=_comparison_years(
            str(comparison_period.get("start") or ""),
            str(comparison_period.get("end") or ""),
        ),
        require_complete_units=True,
    )

    if scientific_artifacts is not None and not _validate_durable_result_artifacts(
        run_root,
        scientific_artifacts,
        keys=SCIENTIFIC_DURABLE_RESULT_KEYS,
    ):
        raise ValueError("robustness scientific seed artifact SHA/size不一致")

    model_ids = {
        str(value) for value in tuple(contract.get("model_seed_sensitive_arm_ids") or ())
    }
    if bool(dict(contract.get("retention") or {}).get("keep_attribution_source")):
        if scientific_artifacts is not None:
            attribution_item = dict(scientific_artifacts.get("attribution_index") or {})
            attribution_path = _attribution_source_root(run_root) / MANIFEST_FILENAME
            expected_sha = _normalized_hash_value(attribution_item.get("sha256"))
            if (
                not attribution_path.is_file()
                or Path(str(attribution_item.get("filename") or "")).name != MANIFEST_FILENAME
                or int(attribution_item.get("size_bytes") or -1) != int(attribution_path.stat().st_size)
                or not expected_sha
                or compute_file_sha256(attribution_path).lower() != expected_sha
            ):
                raise ValueError("robustness attribution index SHA/size不一致")
        model_arms = tuple(arm for arm in stochastic if arm.arm_id in model_ids)
        ready = _attribution_ready_units(
            run_root,
            stochastic_arms=model_arms,
            seeds=seeds,
            fingerprint=fingerprint,
        )
        if len(ready) != len(model_arms) * len(seeds):
            raise ValueError("robustness compact attribution source不完整")

    return {
        "stochastic_arms": stochastic,
        "seeds": seeds,
        "seed_frame": seed_frame,
        "seed_yearly_frame": yearly_frame,
    }


def inspect_robustness_scientific_observations(
    run_root: Path,
) -> ArtifactInspection[dict[str, Any]]:
    """Validate exact-fingerprint scientific evidence.

    This validator authenticates one source run under its exact fingerprint.
    Cross-profile reuse, when allowed, happens only afterwards at arm×seed granularity
    through a separate unit-identity resolver; the source evidence itself is never
    reinterpreted without its READY exact-fingerprint commit marker.
    """

    evidence_path = _scientific_observation_manifest_path(run_root)
    if not evidence_path.is_file():
        return ArtifactInspection(InspectionStatus.MISSING, "scientific observation manifest is missing")
    try:
        evidence = load_json_strict(evidence_path)
        if not isinstance(evidence, dict):
            raise ValueError("scientific observation manifest must be an object")
        if int(evidence.get("schema_version") or 0) != SCIENTIFIC_OBSERVATIONS_SCHEMA_VERSION:
            return ArtifactInspection(InspectionStatus.INCOMPATIBLE, "scientific observation schema version is unsupported")
        if str(evidence.get("status") or "") != "READY":
            return ArtifactInspection(InspectionStatus.INCOMPATIBLE, "scientific observation status is not READY")
        contract = dict(evidence.get("contract") or {})
        fingerprint = str(contract.get("fingerprint") or "")
        if not fingerprint or fingerprint != str(evidence.get("scientific_fingerprint") or ""):
            return ArtifactInspection(InspectionStatus.INVALID, "scientific observation fingerprint is inconsistent")
        if fingerprint != Path(run_root).name:
            return ArtifactInspection(InspectionStatus.INVALID, "scientific observation fingerprint does not match run directory")
        validated = _load_validated_scientific_observations(
            run_root,
            contract=contract,
            scientific_artifacts=dict(evidence.get("artifacts") or {}),
        )
        return ArtifactInspection(InspectionStatus.READY, "", {
            "evidence": evidence,
            "contract": contract,
            **validated,
        })
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return ArtifactInspection(InspectionStatus.INVALID, f"{type(exc).__name__}: {exc}")


def _validate_scientific_observation_manifest(run_root: Path) -> dict[str, Any] | None:
    result = inspect_robustness_scientific_observations(run_root)
    return result.value if result.ready else None



def _current_strategy_only_unit_scientific_signature(
    *, settings, robustness, arm: StrategyComparisonArm, seed: int,
    binding: dict[str, Any], comparison_start: str, comparison_end: str,
    trusted_parameter_sha256: str | None = None,
) -> dict[str, Any] | None:
    if arm.arm_id in set(robustness.model_seed_sensitive_arm_ids):
        return None
    parameter_identity = {
        "identity_schema": STRATEGY_PARAM_SCIENTIFIC_IDENTITY_SCHEMA,
        "family": str(binding["family"]),
        "evaluation_mode": str(binding["evaluation_mode"]),
        "param_policy": str(binding["param_policy"]),
    }
    normalized_sha = _normalized_hash_value(trusted_parameter_sha256)
    if normalized_sha:
        parameter_identity["sha256"] = normalized_sha
    arm_contract = {
        "arm_id": arm.arm_id,
        "param_source": arm.param_source,
        "param_policy": resolve_strategy_comparison_arm_param_policy(settings, arm),
        "rule_policy": arm.rule_policy,
        "strategy_seed_sensitive": arm.arm_id in set(robustness.benchmark_strategy_arm_ids),
        "model_seed_sensitive": False,
        **{key: arm.as_dict()[key]
           for key in ("entry_strategy", "replay_contract_version")
           if key in arm.as_dict()},
    }
    return {
        "unit_result_identity_schema": "robustness_strategy_seed_result_v1",
        "scientific_contract_version": ROBUSTNESS_SCIENTIFIC_CONTRACT_VERSION,
        "dataset": str(settings.dataset),
        "dataset_identity": _dataset_identity_snapshot(str(settings.dataset)),
        "max_positions": int(settings.max_positions),
        "rotation": str(settings.rotation),
        "comparison_period": {
            "start": str(comparison_start), "end": str(comparison_end)
        },
        "benchmark_id": str(robustness.benchmark_id or ""),
        "seed": int(seed),
        "strategy_trials_per_fold": robustness.strategy_trials_per_fold,
        "seed_pairing": _robustness_arm_seed_pairing_semantics(
            settings=settings, robustness=robustness, arm=arm
        ),
        "arm": arm_contract,
        "benchmark_parameter": parameter_identity,
    }


def _strategy_only_unit_signature_without_parameter_sha(
    signature: dict[str, Any],
) -> dict[str, Any]:
    """Project one unit signature onto inputs known before parameter production."""

    result = dict(signature or {})
    parameter = dict(result.get("benchmark_parameter") or {})
    parameter.pop("sha256", None)
    result["benchmark_parameter"] = parameter
    return result


def _iter_registered_robustness_scientific_runs(robustness):
    for raw_root in resolve_strategy_robustness_result_search_roots(robustness):
        base = (PROJECT_ROOT / str(raw_root)).resolve()
        if not base.is_dir():
            continue
        for run_root in sorted(
            (item for item in base.iterdir() if item.is_dir()),
            key=lambda item: item.name,
        ):
            validated = _validate_scientific_observation_manifest(run_root)
            if validated is not None:
                yield run_root, validated


def _discover_registered_strategy_only_scientific_reuse(
    *, settings, robustness, stochastic_arms: tuple[StrategyComparisonArm, ...],
    comparison_start: str, comparison_end: str,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Discover reusable DL-off arm×seed observations across registered run roots."""

    if not bool(robustness.reuse_completed) or robustness.benchmark_id is None:
        return {}
    desired: dict[tuple[str, int], dict[str, Any]] = {}
    for seed in robustness.resolved_seeds:
        for arm in stochastic_arms:
            if arm.arm_id in set(robustness.model_seed_sensitive_arm_ids):
                continue
            binding = _benchmark_param_binding(
                settings=settings, robustness=robustness, arm=arm, seed=int(seed)
            )
            state = _inspect_benchmark_strategy_parameter_binding(
                settings=settings,
                robustness=robustness,
                binding=binding,
                seed=int(seed),
                comparison_start=str(comparison_start),
                comparison_end=str(comparison_end),
            )
            # A registered-source drift is an authorization/identity blocker, not
            # permission to reinterpret old scientific evidence as current truth.
            if state is not None and str(state.get("action") or "") == "BLOCKED":
                continue
            trusted_parameter_sha = ""
            if state is not None and str(state.get("action") or "") in {"REUSE", "REPAIR"}:
                current_path = Path(binding["path"])
                if current_path.is_file():
                    trusted_parameter_sha = compute_strategy_param_scientific_sha256(
                        current_path
                    )
            signature = _current_strategy_only_unit_scientific_signature(
                settings=settings,
                robustness=robustness,
                arm=arm,
                seed=int(seed),
                binding=binding,
                comparison_start=str(comparison_start),
                comparison_end=str(comparison_end),
                trusted_parameter_sha256=trusted_parameter_sha,
            )
            if signature is not None:
                desired[(arm.arm_id, int(seed))] = signature
    if not desired:
        return {}

    found: dict[tuple[str, int], dict[str, Any]] = {}
    store = _unit_observation_store(robustness) if getattr(robustness, "output_root", None) else None
    if store is not None:
        for unit, signature in desired.items():
            if not dict(signature["benchmark_parameter"]).get("sha256"):
                continue
            observation = store.load(signature)
            if observation is not None:
                candidate = _stored_observation_candidate(observation, signature)
                candidate["source_unit_receipt"] = store.path(signature)
                found[unit] = candidate
    desired = {unit: signature for unit, signature in desired.items() if unit not in found}
    if not desired:
        return found
    for source_root, validated in _iter_registered_robustness_scientific_runs(robustness):
        contract = dict(validated["contract"])
        seed_frame = validated["seed_frame"]
        yearly_frame = validated["seed_yearly_frame"]
        for unit, expected_signature in desired.items():
            arm_id, seed = unit
            candidate_signature = _strategy_only_unit_scientific_signature_from_contract(
                contract=contract, arm_id=arm_id, seed=int(seed)
            )
            if candidate_signature is None:
                continue
            expected_static = _strategy_only_unit_signature_without_parameter_sha(
                expected_signature
            )
            candidate_static = _strategy_only_unit_signature_without_parameter_sha(
                candidate_signature
            )
            if candidate_static != expected_static:
                continue
            expected_param_sha = _normalized_hash_value(
                dict(expected_signature.get("benchmark_parameter") or {}).get("sha256")
            )
            candidate_param_sha = _normalized_hash_value(
                dict(candidate_signature.get("benchmark_parameter") or {}).get("sha256")
            )
            if not candidate_param_sha:
                continue
            if expected_param_sha and candidate_param_sha != expected_param_sha:
                continue
            rows = seed_frame[
                (seed_frame["arm_id"].astype(str) == str(arm_id))
                & (seed_frame["seed"].astype(int) == int(seed))
            ]
            if len(rows) != 1:
                continue
            yearly = yearly_frame[
                (yearly_frame["arm_id"].astype(str) == str(arm_id))
                & (yearly_frame["seed"].astype(int) == int(seed))
            ].copy()
            candidate = {
                "row": dict(rows.iloc[0].to_dict()),
                "yearly": yearly,
                "source_run_root": source_root,
                "signature": candidate_signature,
                "current_parameter_sha256": expected_param_sha or None,
            }
            previous = found.get(unit)
            if previous is not None:
                previous_param_sha = _normalized_hash_value(
                    dict(previous.get("signature") or {}).get("benchmark_parameter", {}).get(
                        "sha256"
                    )
                )
                if previous_param_sha != candidate_param_sha:
                    raise ValueError(
                        "registered robustness scientific observations對同一current unit"
                        "存在不同strategy-param scientific SHA: "
                        f"{arm_id}/seed={seed}: {previous_param_sha} != {candidate_param_sha}"
                    )
                rebuilt = dict(candidate["row"])
                rebuilt["yearly"] = candidate["yearly"].to_dict("records")
                _validate_rebuilt_observation(
                    existing_row=dict(previous["row"]),
                    rebuilt=rebuilt,
                    existing_yearly=previous["yearly"],
                )
                continue
            found[unit] = candidate
    return found


def _runtime_replay_source_identities(
    source_artifacts: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """One identity projection for the Replay worker and registered REUSE checks."""

    return {
        dl_id: {
            "selected_epoch": int(artifacts.get("selected_epoch", 0) or 0),
            "fold_count": artifacts.get("fold_count"),
            "model_sha256": str(artifacts.get("model_sha256") or "") or None,
            "score_sha256": str(artifacts.get("score_sha256") or "") or None,
            "score_available_from": str(artifacts.get("score_available_from") or "") or None,
            "score_available_through": str(artifacts.get("score_available_through") or "") or None,
        }
        for dl_id, artifacts in source_artifacts.items()
    }


def _unit_observation_store(robustness) -> ScientificUnitStore:
    return ScientificUnitStore(PROJECT_ROOT / str(robustness.output_root))


def _stored_observation_candidate(observation: dict[str, Any], signature: dict[str, Any]):
    candidate = dict(observation)
    candidate["row"] = dict(candidate["row"])
    candidate["yearly"] = pd.DataFrame(candidate["yearly"])
    source_root = (PROJECT_ROOT / str(candidate["source_run_root"])).resolve()
    source_root.relative_to(PROJECT_ROOT)
    candidate["source_run_root"] = source_root
    candidate["signature"] = signature
    return candidate


def _observation_equivalence(previous: dict[str, Any], current: dict[str, Any]) -> None:
    left, right = dict(previous["row"]), dict(current["row"])
    for key in ("score_sha256", "runtime_source_identity_sha256", "strategy_param_sha256"):
        if _normalized_hash_value(left.get(key)) != _normalized_hash_value(right.get(key)):
            raise ValueError(f"Conflicting committed scientific-unit provenance: {key}")
    _validate_rebuilt_observation(
        existing_row=left, rebuilt={**right, "yearly": list(current["yearly"])},
        existing_yearly=pd.DataFrame(previous["yearly"]),
    )


def _publish_unit_observation(*, cfg, contract, run_root, row, yearly, attribution=None):
    arm_id, seed = str(row["arm_id"]), int(row["seed"])
    signature = _strategy_only_unit_scientific_signature_from_contract(
        contract=contract, arm_id=arm_id, seed=seed,
    )
    if signature is None:
        return  # legacy non-benchmark contracts use their existing exact-run owner
    if bool(dict(signature["arm"]).get("model_seed_sensitive")):
        if attribution is None and not bool(getattr(cfg, "keep_attribution_source", True)):
            return  # Respect retention policy; no cross-view proof can be fabricated.
        if attribution is None or not model_observation_provenance_matches(signature, row, attribution):
            raise ValueError(f"Cannot commit incomplete model provenance: {arm_id}/seed={seed}")
    observation = {
        "row": dict(row), "yearly": list(yearly),
        "source_run_root": project_relative_display_path(Path(run_root), project_root=PROJECT_ROOT),
        "source_fingerprint": str(contract["fingerprint"]),
        "source_attribution": attribution,
        "current_parameter_sha256": signature["benchmark_parameter"]["sha256"],
    }
    _unit_observation_store(cfg).publish(
        signature=signature, observation=observation, validate_equivalent=_observation_equivalence,
    )


def _historical_model_score_choice(
    *, settings, arm: StrategyComparisonArm, seed: int,
    comparison_start: str, comparison_end: str,
    cache: dict[tuple[str, int], dict[str, Any] | None],
) -> tuple[str, str] | None:
    """Pin an ambiguous legacy result to the canonical *verified* source scores.

    Historical scores from distinct producer revisions must never be compared as
    if they were two results of one observation.  Read Research scores only
    when multiple fully signed historical provenances make selection ambiguous;
    never FIT or silently choose the newest directory.
    """
    dl_ids = resolve_arm_runtime_dl_source_ids(settings, arm)
    if not dl_ids:
        return None
    source_artifacts: dict[str, dict[str, Any]] = {}
    for dl_id in dl_ids:
        key = (str(dl_id), int(seed))
        if key not in cache:
            source = settings.dl_sources[str(dl_id)]
            workflow = get_breakout_quality_workflow_settings(
                experiment_profile=str(source.experiment_profile)
            )
            evidence, _reason = inspect_reusable_model_research_rolling_score(
                project_root=PROJECT_ROOT, source=source, workflow=workflow,
                seed=int(seed), comparison_start=comparison_start,
                comparison_end=comparison_end,
            )
            cache[key] = None if evidence is None else dict(evidence)
        evidence = cache[key]
        if evidence is None or not _normalized_hash_value(evidence.get("score_sha256")):
            return None
        source_artifacts[str(dl_id)] = evidence
    runtime_sources = _runtime_replay_source_identities(source_artifacts)
    return (
        _normalized_hash_value(source_artifacts[str(dl_ids[0])]["score_sha256"]),
        _normalized_hash_value(canonical_json_sha256(runtime_sources)),
    )


def _discover_registered_model_scientific_reuse(
    *, settings, robustness, current_contract: dict[str, Any],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Select one signed arm/seed observation, never mix model score revisions.

    A single fully verified original observation remains independent of the
    mutable Latest model pointer.  When different historical score revisions
    exist, use canonical verified Research scores to disambiguate.  Only two
    observations with *identical* score provenance may be compared for drift.
    """
    if not bool(robustness.reuse_completed) or robustness.benchmark_id is None:
        return {}
    model_ids = set(robustness.model_seed_sensitive_arm_ids)
    model_arms = {str(arm.arm_id): arm for arm in stochastic_arms if arm.arm_id in model_ids}
    desired: dict[tuple[str, int], dict[str, Any]] = {}
    for arm_id in model_arms:
        for seed in robustness.resolved_seeds:
            signature = _strategy_only_unit_scientific_signature_from_contract(
                contract=current_contract, arm_id=arm_id, seed=int(seed),
            )
            if signature is not None:
                desired[(arm_id, int(seed))] = signature
    found: dict[tuple[str, int], dict[str, Any]] = {}
    store = _unit_observation_store(robustness) if getattr(robustness, "output_root", None) else None
    if store is not None:
        for unit, signature in desired.items():
            observation = store.load(signature)
            if observation is None:
                continue
            candidate = _stored_observation_candidate(observation, signature)
            attribution = _read_attribution_unit_manifest(
                candidate["source_run_root"], arm_id=unit[0], seed=unit[1],
                expected_fingerprint=str(observation["source_fingerprint"]),
            )
            original_attribution = dict(observation.get("source_attribution") or {})
            if (attribution is None
                or dict(attribution.get("files") or {}) != dict(original_attribution.get("files") or {})
                or not model_observation_provenance_matches(signature, candidate["row"], attribution)):
                raise ValueError(f"Committed scientific-unit evidence corrupted: {unit}")
            candidate["source_attribution"] = attribution
            candidate["source_unit_receipt"] = store.path(signature)
            found[unit] = candidate
    missing = {unit: sig for unit, sig in desired.items() if unit not in found}
    if not missing:
        return found

    # Read-only import of previously signed full-run scientific observations.
    # Group by consumed PIT-score provenance before comparing economic results.
    # A different score fingerprint describes a *different* original observation.
    alternatives: dict[tuple[str, int], dict[tuple[str, str], dict[str, Any]]] = {}
    for source_root, validated in _iter_registered_robustness_scientific_runs(robustness):
        source_contract = dict(validated["contract"])
        source_rows = validated["seed_frame"]
        source_yearly = validated["seed_yearly_frame"]
        for unit, signature in missing.items():
            arm_id, seed = unit
            old_signature = _strategy_only_unit_scientific_signature_from_contract(
                contract=source_contract, arm_id=arm_id, seed=seed,
            )
            if old_signature != signature:
                continue
            matches = source_rows[(source_rows["arm_id"].astype(str) == arm_id)
                                  & (source_rows["seed"].astype(int) == seed)]
            if len(matches) != 1:
                continue
            row = dict(matches.iloc[0].to_dict())
            attribution = _read_attribution_unit_manifest(
                source_root, arm_id=arm_id, seed=seed,
                expected_fingerprint=str(source_contract["fingerprint"]),
            )
            if attribution is None or not model_observation_provenance_matches(signature, row, attribution):
                continue
            yearly = source_yearly[(source_yearly["arm_id"].astype(str) == arm_id)
                                    & (source_yearly["seed"].astype(int) == seed)].copy()
            candidate = {
                "row": row, "yearly": yearly, "source_run_root": source_root,
                "source_fingerprint": str(source_contract["fingerprint"]),
                "signature": signature,
                "current_parameter_sha256": signature["benchmark_parameter"]["sha256"],
                "source_attribution": attribution,
                "source_scientific_artifacts": dict(dict(validated.get("evidence") or {}).get("artifacts") or {}),
            }
            provenance = (
                _normalized_hash_value(row.get("score_sha256")),
                _normalized_hash_value(row.get("runtime_source_identity_sha256")),
            )
            variants = alternatives.setdefault(unit, {})
            previous = variants.get(provenance)
            if previous is not None:
                # Same inputs but differing returns/trades is a genuine contradiction.
                _observation_equivalence(
                    {"row": previous["row"], "yearly": previous["yearly"].to_dict("records")},
                    {"row": row, "yearly": yearly.to_dict("records")},
                )
            else:
                variants[provenance] = candidate

    period = dict(current_contract.get("comparison_period") or {})
    verified_score_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
    for unit, variants in alternatives.items():
        if len(variants) == 1:
            found[unit] = next(iter(variants.values()))
            continue
        arm_id, seed = unit
        verified = _historical_model_score_choice(
            settings=settings, arm=model_arms[arm_id], seed=seed,
            comparison_start=str(period.get("start") or ""),
            comparison_end=str(period.get("end") or ""),
            cache=verified_score_cache,
        )
        if verified is None or verified not in variants:
            raise ValueError(
                f"Ambiguous historical model score provenance for {arm_id}/seed={seed}; "
                "distinct signed score revisions exist but no canonical matching "
                "PIT score is verified; original observations remain unchanged"
            )
        found[unit] = variants[verified]
    return found


def _reference_registered_model_attribution(
    *, source_item: dict[str, Any], destination_root: Path,
    contract: dict[str, Any], arm_id: str, seed: int,
    arm_order: int, seed_order: int, arm_name: str,
) -> None:
    """Publish a small view manifest; the original verified trade bytes stay put."""
    source_run_root = Path(source_item["source_run_root"])
    source_manifest = dict(source_item["source_attribution"])
    original_fingerprint = str(source_manifest.get("scientific_fingerprint") or "")
    if not original_fingerprint or source_run_root.name != original_fingerprint:
        raise ValueError("cross-run model attribution source identity inconsistent")
    source_files = dict(source_manifest.get("files") or {})
    destination = _attribution_unit_dir(destination_root, arm_id, seed)
    if destination.exists():
        existing = _read_attribution_unit_manifest(
            destination_root, arm_id=arm_id, seed=seed,
            expected_fingerprint=str(contract["fingerprint"]),
        )
        if existing is not None and all(
            dict(existing.get(key) or {}) == dict(source_manifest.get(key) or {})
            for key in ("training_identity", "runtime_training_identities")
        ) and {
            role: _normalized_hash_value(dict(data or {}).get("sha256"))
            for role, data in dict(existing.get("files") or {}).items()
        } == {
            role: _normalized_hash_value(dict(data or {}).get("sha256"))
            for role, data in source_files.items()
        }:
            return
        raise RuntimeError("cross-run attribution destination has different or unverified evidence")
    for role in _ATTRIBUTION_ROLES:
        item = dict(source_files.get(role) or {})
        source_file = (PROJECT_ROOT / str(item.get("path") or "")).resolve()
        source_file.relative_to(PROJECT_ROOT)
        if not source_file.is_file() or compute_file_sha256(source_file).lower() != _normalized_hash_value(item.get("sha256")):
            raise ValueError("cross-run attribution changed during scientific reuse")
    new_manifest = {
        **source_manifest,
        "scientific_fingerprint": str(contract["fingerprint"]),
        "robustness_id": str(contract["robustness_id"]),
        "profile_id": str(contract["profile_id"]),
        "arm_name": str(arm_name), "arm_order": int(arm_order), "seed_order": int(seed_order),
        "source_attribution_manifest": project_relative_display_path(
            _attribution_unit_dir(source_run_root, arm_id, seed) / MANIFEST_FILENAME,
            project_root=PROJECT_ROOT,
        ),
        "scientific_observation_validation": {
            "status": "VERIFIED", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "verified_cross_run_scientific_observation_reference",
        },
    }
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination / MANIFEST_FILENAME, new_manifest)


def _materialize_registered_strategy_only_scientific_reuse(
    *, run_root: Path, contract: dict[str, Any],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    reusable: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Seed a new run namespace with validated observations from sibling profiles."""

    if not reusable:
        return []
    store = ScientificUnitStore(Path(run_root).parent)
    seeds = tuple(int(value) for value in contract["resolved_seeds"])
    arm_order = {arm.arm_id: i for i, arm in enumerate(stochastic_arms, start=1)}
    seed_order = {int(seed): i for i, seed in enumerate(seeds, start=1)}
    names = {arm.arm_id: arm.name for arm in stochastic_arms}
    seed_path = Path(run_root) / SEED_RESULTS_FILENAME
    yearly_path = Path(run_root) / SEED_YEARLY_RESULTS_FILENAME
    current = _load_seed_results(seed_path)
    current_yearly = _load_seed_yearly_results(yearly_path)
    existing_units = {
        (str(row.arm_id), int(row.seed)) for row in current.itertuples(index=False)
    } if not current.empty else set()
    new_rows: list[dict[str, Any]] = []
    new_yearly_rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    verified_source_artifacts: set[Path] = set()
    for unit, item in sorted(reusable.items()):
        arm_id, seed = unit
        if unit in existing_units:
            existing_row = current[(current["arm_id"].astype(str) == arm_id)
                                   & (current["seed"].astype(int) == seed)]
            if len(existing_row) != 1:
                raise ValueError("Duplicate scientific observation while restoring result view")
            existing_years = current_yearly[
                (current_yearly["arm_id"].astype(str) == arm_id)
                & (current_yearly["seed"].astype(int) == seed)
            ] if not current_yearly.empty else pd.DataFrame()
            known_years = set(existing_years.get("year", pd.Series(dtype=int)).astype(int))
            source_years = item["yearly"][item["yearly"]["year"].astype(int).isin(known_years)]
            _observation_equivalence(
                {"row": existing_row.iloc[0].to_dict(), "yearly": existing_years.to_dict("records")},
                {"row": dict(item["row"]), "yearly": source_years.to_dict("records")},
            )
            # Restore the view, not the old producer's evidence. Existing complete
            # economic values were checked above and remain identical.
            current = current[~((current["arm_id"].astype(str) == arm_id)
                                & (current["seed"].astype(int) == seed))]
            if not current_yearly.empty:
                current_yearly = current_yearly[~((current_yearly["arm_id"].astype(str) == arm_id)
                                                & (current_yearly["seed"].astype(int) == seed))]
        if item.get("source_attribution") is not None and bool(
            dict(contract.get("retention") or {}).get("keep_attribution_source")
        ):
            source_root = Path(item["source_run_root"])
            source_artifacts = dict(item.get("source_scientific_artifacts") or {})
            if source_artifacts and source_root not in verified_source_artifacts:
                if not _validate_durable_result_artifacts(
                    source_root, source_artifacts, keys=SCIENTIFIC_DURABLE_RESULT_KEYS
                ):
                    raise RuntimeError("cross-run signed scientific result changed during reuse")
                verified_source_artifacts.add(source_root)
            _reference_registered_model_attribution(
                source_item=item, destination_root=run_root, contract=contract,
                arm_id=arm_id, seed=seed,
                arm_order=arm_order[arm_id], seed_order=seed_order[seed],
                arm_name=names[arm_id],
            )
        row = dict(item["row"])
        row.update({
            "arm_id": arm_id,
            "name": names[arm_id],
            "seed": int(seed),
            "arm_order": int(arm_order[arm_id]),
            "seed_order": int(seed_order[int(seed)]),
        })
        new_rows.append(row)
        for raw in item["yearly"].to_dict("records"):
            yearly_row = dict(raw)
            yearly_row.update({
                "arm_id": arm_id,
                "name": names[arm_id],
                "seed": int(seed),
                "arm_order": int(arm_order[arm_id]),
                "seed_order": int(seed_order[int(seed)]),
            })
            new_yearly_rows.append(yearly_row)
        observation = {
            "row": dict(item["row"]), "yearly": item["yearly"].to_dict("records"),
            "source_run_root": project_relative_display_path(Path(item["source_run_root"]), project_root=PROJECT_ROOT),
            "source_fingerprint": str(item.get("source_fingerprint") or Path(item["source_run_root"]).name),
            "source_attribution": item.get("source_attribution"),
            "current_parameter_sha256": item.get("current_parameter_sha256"),
        }
        store.publish(signature=item["signature"], observation=observation,
                      validate_equivalent=_observation_equivalence)
        provenance.append({
            "arm_id": arm_id,
            "seed": int(seed),
            "source_run_root": project_relative_display_path(
                Path(item["source_run_root"]), project_root=PROJECT_ROOT
            ),
        })
    if new_rows:
        merged = pd.concat([current, pd.DataFrame(new_rows)], ignore_index=True)
        _write_seed_results(seed_path, merged)
    if new_yearly_rows:
        merged_yearly = pd.concat(
            [current_yearly, pd.DataFrame(new_yearly_rows)], ignore_index=True
        )
        _write_seed_yearly_results(yearly_path, merged_yearly)
    return provenance

def inspect_completed_robustness_run(
    run_root: Path,
    *,
    expected_contract: dict[str, Any] | None = None,
) -> ArtifactInspection[dict[str, Any]]:
    """Inspect exact-fingerprint evidence without repairs, publication or training."""

    manifest_path = run_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return ArtifactInspection(InspectionStatus.MISSING, "manifest.json is missing")
    try:
        manifest = load_json_strict(manifest_path)
        if not isinstance(manifest, dict):
            raise ValueError("completed manifest must be an object")
        if str(manifest.get("status") or "") != "COMPLETED":
            return ArtifactInspection(InspectionStatus.INCOMPATIBLE, "manifest status is not COMPLETED")
        contract = dict(manifest.get("contract") or {})
        fingerprint = str(contract.get("fingerprint") or "")
        if not fingerprint or fingerprint != run_root.name:
            return ArtifactInspection(InspectionStatus.INVALID, "manifest fingerprint does not match run directory")
        if expected_contract is not None and fingerprint != str(expected_contract.get("fingerprint") or ""):
            return ArtifactInspection(InspectionStatus.INCOMPATIBLE, "requested fingerprint does not match completed run")
        validated = _load_validated_scientific_observations(
            run_root,
            contract=contract,
            scientific_artifacts=None,
        )
        stochastic = tuple(validated["stochastic_arms"])
        seeds = tuple(int(value) for value in validated["seeds"])
        seed_frame = validated["seed_frame"]
        yearly_frame = validated["seed_yearly_frame"]
        summary = _read_json(run_root / SUMMARY_FILENAME)
        summary_contract = dict(summary.get("contract") or {})
        if str(summary_contract.get("fingerprint") or "") != fingerprint:
            return ArtifactInspection(InspectionStatus.INVALID, "summary fingerprint does not match manifest")
        _validate_summary_seed_aggregates(summary, seed_frame=seed_frame, contract=contract)
        if not (run_root / REPORT_FILENAME).is_file():
            return ArtifactInspection(InspectionStatus.MISSING, "robustness_report.md is missing")
        durable = dict(manifest.get("durable_artifacts") or {})
        if durable:
            if not _validate_durable_result_artifacts(
                run_root, durable, keys=tuple(DURABLE_RESULT_FILENAMES.keys())
            ):
                return ArtifactInspection(InspectionStatus.INVALID, "durable artifact SHA/size does not match manifest")
        return ArtifactInspection(InspectionStatus.READY, "", {
            "manifest": manifest,
            "contract": contract,
            "stochastic_arms": stochastic,
            "seeds": seeds,
            "seed_frame": seed_frame,
            "seed_yearly_frame": yearly_frame,
            "summary": summary,
        })
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return ArtifactInspection(InspectionStatus.INVALID, f"{type(exc).__name__}: {exc}")


def _validate_completed_run(
    run_root: Path, *, expected_contract: dict[str, Any] | None = None,
    backfill_integrity: bool = False,
) -> dict[str, Any] | None:
    """Compatibility projection; validation is always read-only.

    The legacy flag is accepted for existing callers. The producer now commits
    integrity backfills explicitly after successful inspection under its lock.
    """
    result = inspect_completed_robustness_run(run_root, expected_contract=expected_contract)
    return result.value if result.ready else None


@read_only_file_observation_scope()
@source_data_inventory_read_scope()
def load_verified_robustness_arm_observations(
    run_root: Path, *, settings, robustness, project_root: Path | None = None,
) -> dict[str, Any] | None:
    """Read current arm×seed observations from an authenticated historical run.

    Whole-run integrity is checked against its own published inventory. Current
    applicability is then checked per arm, so an unrelated retired/added arm
    cannot invalidate a completed observation. Retained observations do not
    require transient training checkpoints or replay work directories.
    """
    candidate = load_json_object_or_none(run_root / MANIFEST_FILENAME)
    candidate_contract = (candidate or {}).get("contract") if isinstance(candidate, dict) else None
    if isinstance(candidate_contract, dict) and isinstance(candidate_contract.get("stochastic_arms"), list):
        arms = candidate_contract["stochastic_arms"]
        if arms and all(isinstance(raw, dict) and not robustness_arm_contract_matches_current(
            settings=settings, robustness=robustness,
            arm_id=str(raw.get("arm_id") or ""), pinned=raw,
        ) for raw in arms):
            # Necessary-condition rejection only. A matching version still
            # requires every original signed observation and integrity gate.
            return None
    inspected = inspect_completed_robustness_run(run_root)
    if not inspected.ready:
        return None
    evidence = inspected.value
    if evidence["summary"].get("status") != "RESULT_AVAILABLE":
        return None
    contract = dict(evidence["contract"])
    root = PROJECT_ROOT if project_root is None else Path(project_root)
    if (contract.get("profile_id") != settings.profile_id
            or contract.get("benchmark_id") != robustness.benchmark_id
            or tuple(contract.get("resolved_seeds") or ()) != tuple(robustness.resolved_seeds)
            or contract.get("seed_count") != len(robustness.resolved_seeds)):
        return None
    current_core = {
        "dataset": settings.dataset,
        "dataset_identity": _dataset_identity_snapshot(settings.dataset, project_root=root),
        "max_positions": int(settings.max_positions),
        "rotation": settings.rotation,
        "strategy_trials_per_fold": robustness.strategy_trials_per_fold,
    }
    if any(contract.get(key) != value for key, value in current_core.items()):
        return None
    period = dict(contract.get("comparison_period") or {})
    if any(expected is not None and period.get(key) != expected
           for key, expected in (("start", settings.start_date), ("end", settings.end_date))):
        return None
    frame = evidence["seed_frame"]
    result = {}
    for raw in contract.get("stochastic_arms") or ():
        pinned = dict(raw or {})
        arm_id = str(pinned.get("arm_id") or "")
        if not robustness_arm_contract_matches_current(
            settings=settings, robustness=robustness, arm_id=arm_id, pinned=pinned,
        ):
            continue
        if (bool(pinned.get("model_seed_sensitive"))
                and contract.get("training_defaults") != _continuous_training_defaults_snapshot()):
            continue
        arm = settings.arms[arm_id]
        expected_contract = {
            **contract, **current_core,
            "scientific_contract_version": ROBUSTNESS_SCIENTIFIC_CONTRACT_VERSION,
            "stochastic_arms": [_robustness_benchmark_arm_contract(settings, robustness, arm)],
            "benchmark_parameter_artifact_identities": {},
        }
        units_current = True
        for seed in robustness.resolved_seeds:
            key = f"{arm_id}:seed={int(seed)}"
            published_parameter = dict(dict(contract.get("benchmark_parameter_artifact_identities") or {}).get(key) or {})
            binding = _benchmark_param_binding(
                settings=settings, robustness=robustness, arm=arm, seed=int(seed), project_root=root,
            )
            expected_parameter = {
                "identity_schema": STRATEGY_PARAM_SCIENTIFIC_IDENTITY_SCHEMA,
                "family": str(binding["family"]), "evaluation_mode": str(binding["evaluation_mode"]),
                "param_policy": str(binding["param_policy"]), "sha256": published_parameter.get("sha256"),
            }
            if Path(binding["path"]).is_file():
                state = _inspect_benchmark_strategy_parameter_binding(
                    settings=settings, robustness=robustness, binding=binding, seed=int(seed),
                    comparison_start=period.get("start"), comparison_end=period.get("end"), project_root=root,
                )
                if state is None or str(state.get("action") or "") not in {"REUSE", "REPAIR"}:
                    units_current = False
                    break
                expected_parameter["sha256"] = compute_strategy_param_scientific_sha256(Path(binding["path"]))
            expected_contract["benchmark_parameter_artifact_identities"][key] = expected_parameter
            actual_unit = _strategy_only_unit_scientific_signature_from_contract(
                contract=contract, arm_id=arm_id, seed=int(seed),
            )
            expected_unit = _strategy_only_unit_scientific_signature_from_contract(
                contract=expected_contract, arm_id=arm_id, seed=int(seed),
            )
            if actual_unit is None or actual_unit != expected_unit:
                units_current = False
                break
        if not units_current:
            continue
        group = frame[frame["arm_id"].astype(str) == arm_id]
        values = pd.to_numeric(group["return_over_max_drawdown"], errors="coerce")
        if len(values) != len(robustness.resolved_seeds) or not np.isfinite(values).all():
            continue
        result[arm_id] = {
            "mean": float(values.mean()), "n": len(values),
            "seeds": tuple(int(seed) for seed in robustness.resolved_seeds),
            "benchmark_id": str(robustness.benchmark_id),
        }
    return {"observations": result, "summary": evidence["summary"], "contract": contract}


def _publish_completed_integrity_backfill(run_root: Path, completed: dict[str, Any]) -> None:
    manifest = completed["manifest"]
    if not manifest.get("durable_artifacts"):
        manifest["durable_artifacts"] = _build_durable_result_artifacts(run_root)
        manifest["integrity_backfilled_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(run_root / MANIFEST_FILENAME, manifest)


def _resolve_existing_scientific_unit_states(
    *,
    run_root: Path,
    contract: dict[str, Any],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    reuse_completed: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], dict[str, Any]]]:
    """Resolve durable per-seed scientific result states through one owner.

    Both the robustness execution plan and executor call this function.  A seed CSV row
    alone is insufficient: exact current contract identities and the complete expected
    yearly observation set are required before a unit becomes REUSE.
    """

    seeds = tuple(int(value) for value in contract["resolved_seeds"])
    seed_path = run_root / SEED_RESULTS_FILENAME
    yearly_path = run_root / SEED_YEARLY_RESULTS_FILENAME
    existing = _load_seed_results(seed_path)
    _validate_seed_results_frame(existing, stochastic_arms=stochastic_arms, seeds=seeds)
    _validate_seed_result_scientific_identities(existing, contract=contract)
    existing_yearly = _load_seed_yearly_results(yearly_path)
    expected_years = _comparison_years(
        str(contract["comparison_period"]["start"]),
        str(contract["comparison_period"]["end"]),
    )
    _validate_seed_yearly_results_frame(
        existing_yearly,
        stochastic_arms=stochastic_arms,
        seeds=seeds,
        expected_years=expected_years,
        require_complete_units=False,
    )
    completed_rows = (
        {(str(row.arm_id), int(row.seed)) for row in existing.itertuples(index=False)}
        if reuse_completed and not existing.empty
        else set()
    )
    if completed_rows:
        expected_year_set = set(expected_years)
        yearly_by_unit: dict[tuple[str, int], set[int]] = {}
        for row in existing_yearly.itertuples(index=False):
            unit = (str(row.arm_id), int(row.seed))
            yearly_by_unit.setdefault(unit, set()).add(int(row.year))
        completed_rows &= {
            unit for unit, years in yearly_by_unit.items()
            if years == expected_year_set
        }
    if completed_rows and bool(dict(contract.get("retention") or {}).get("keep_attribution_source")):
        model_ids = set(contract.get("model_seed_sensitive_arm_ids") or ())
        for arm_id, seed in tuple(completed_rows):
            if arm_id in model_ids and _read_attribution_unit_manifest(
                run_root, arm_id=arm_id, seed=seed,
                expected_fingerprint=str(contract["fingerprint"]),
            ) is None:
                completed_rows.remove((arm_id, seed))
    unit_states: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in stochastic_arms:
        for seed in seeds:
            unit = (arm.arm_id, int(seed))
            unit_states[unit] = resolve_strategy_result_state(
                verified_evidence={"arm_id": arm.arm_id, "seed": int(seed)}
                if unit in completed_rows
                else None,
                missing_reason=f"{arm.arm_id}/seed={seed}尚無完整identity一致結果",
            ).as_dict()
    return existing, existing_yearly, unit_states


def _resolved_period(settings, status: dict[str, Any]) -> tuple[str, str]:
    period = dict(status.get("comparison_period") or {})
    start = str(period.get("start") or settings.start_date or "").strip()
    end = str(period.get("end") or settings.end_date or "").strip()
    if not start or not end:
        raise RuntimeError("multi-seed robustness無法解析共同策略比較期間")
    return start, end



def _train_one_unit(job: dict[str, Any]) -> dict[str, Any]:
    """Train/reuse a seed, sharing only identical Rolling robustness scores.

    A strategy with a different explicit evaluation interval uses its isolated
    SCORE/Audit publication, while the PIT owner still imports matching FIT.
    """

    settings = job["settings"]
    seed = int(job["seed"])
    dl_id = str(job["dl_id"])
    dl = settings.dl_sources[dl_id]
    workflow = get_breakout_quality_workflow_settings(
        experiment_profile=str(dl.experiment_profile)
    )
    is_selection_pit = str(dl.score_source) == SCORE_SOURCE_SELECTION_POINT_IN_TIME
    checkpoint_cache_root = (
        None
        if job.get("checkpoint_cache_root") in (None, "")
        else Path(str(job["checkpoint_cache_root"])).resolve()
    )
    canonical = bool(job.get("canonical_model_rolling_robustness"))
    model_dir = Path(job["model_dir"]).resolve()
    research_dir = Path(job["research_dir"]).resolve()
    local_model_dir = Path(str(job.get("transient_model_dir") or model_dir)).resolve()
    local_research_dir = Path(str(job.get("transient_research_dir") or research_dir)).resolve()
    legacy_model = job.get("legacy_model_dir")
    started = time.perf_counter()

    def isolated_score_namespace() -> None:
        nonlocal canonical, model_dir, research_dir
        if not canonical:
            return
        if model_dir == local_model_dir:
            raise RuntimeError("Robustness evaluation period differs but isolated score namespace is absent")
        canonical = False
        model_dir = local_model_dir
        research_dir = local_research_dir

    # The FIT version owner must decide whether an existing publication can be
    # consumed. Explicit upgrades are rebuilt by the producer, never treated
    # as a completed reusable score; same-version corruption remains BLOCKED.
    if is_selection_pit:
        from services.breakout_quality.fitted_model_artifacts import (
            published_fit_contract_version_state,
        )
        version_state, version_reason = published_fit_contract_version_state(
            experiment_profile=str(dl.experiment_profile),
            publication_dir=model_dir, rolling=True,
        )
        if version_state == "BLOCKED":
            raise RuntimeError(
                f"Existing model source failed FIT version contract: {dl_id}/seed={seed}: "
                f"{version_reason}"
            )
    else:
        version_state = "CURRENT"

    artifacts = None
    canonical_period_mismatch = False
    candidate_dirs = [(model_dir, research_dir)]
    if legacy_model and not canonical and Path(legacy_model).resolve() != model_dir:
        candidate_dirs.append((Path(legacy_model).resolve(), research_dir))
    for candidate_model, candidate_research in candidate_dirs:
        if (not bool(job.get("reuse_completed")) or version_state == "UPGRADE_REQUIRED"
                or not candidate_model.is_dir()):
            continue
        if not is_selection_pit and not candidate_research.is_dir():
            continue
        try:
            artifacts = validate_strategy_compare_training_artifacts(
                dataset=str(settings.dataset),
                project_root=PROJECT_ROOT, source=dl, workflow=workflow, seed=seed,
                model_dir=candidate_model, research_dir=candidate_research,
                comparison_start=str(job["comparison_start"]),
                comparison_end=str(job["comparison_end"]),
                point_in_time_dir_override=(candidate_model if is_selection_pit else None),
            )
        except StrategyComparePITPeriodMismatch as exc:
            if not canonical:
                raise RuntimeError(
                    f"Existing isolated model SCORE period differs: {dl_id}/seed={seed}"
                ) from exc
            # Research [3] scores are valid for their own interval. Do not
            # overwrite/crop them for this Strategy Compare interval.
            job["model_reuse_miss_reason"] = str(exc)
            canonical_period_mismatch = True
            isolated_score_namespace()
            break
        except FileNotFoundError as exc:
            # Missing score or SOP is resumable by the same canonical owner.
            job["model_reuse_miss_reason"] = str(exc)
            continue
        except ValueError as exc:
            raise RuntimeError(
                f"Existing model source failed identity/integrity validation: {dl_id}/seed={seed}; "
                "no artifact was deleted and no replacement FIT was started"
            ) from exc
        break

    if (artifacts is None and bool(job.get("reuse_completed")) and is_selection_pit
            and version_state != "UPGRADE_REQUIRED" and not canonical_period_mismatch):
        artifacts, reuse_reason = inspect_reusable_model_research_rolling_score(
            project_root=PROJECT_ROOT, source=dl, workflow=workflow, seed=seed,
            comparison_start=str(job["comparison_start"]),
            comparison_end=str(job["comparison_end"]),
        )
        if artifacts is None:
            job["model_reuse_miss_reason"] = reuse_reason

    # A differently bounded canonical Research score cannot be consumed as
    # Strategy score, but an already completed *isolated* Strategy score can.
    if (artifacts is None and canonical_period_mismatch
            and bool(job.get("reuse_completed")) and local_model_dir.is_dir()):
        local_version, local_reason = published_fit_contract_version_state(
            experiment_profile=str(dl.experiment_profile),
            publication_dir=local_model_dir, rolling=True,
        )
        if local_version == "BLOCKED":
            raise RuntimeError(
                f"Existing isolated SCORE FIT version contract failed: {local_reason}"
            )
        if local_version == "CURRENT":
            try:
                artifacts = validate_strategy_compare_training_artifacts(
                    dataset=str(settings.dataset),
                    project_root=PROJECT_ROOT, source=dl, workflow=workflow, seed=seed,
                    model_dir=local_model_dir, research_dir=local_research_dir,
                    comparison_start=str(job["comparison_start"]),
                    comparison_end=str(job["comparison_end"]),
                    point_in_time_dir_override=local_model_dir,
                )
            except FileNotFoundError as exc:
                job["model_reuse_miss_reason"] = str(exc)
            except ValueError as exc:
                raise RuntimeError(
                    f"Existing isolated SCORE failed identity/integrity validation: "
                    f"{dl_id}/seed={seed}"
                ) from exc
    if artifacts is not None:
        artifacts["current_training_elapsed_sec"] = 0.0
        artifacts["model_prediction_metrics"] = (
            _model_prediction_metrics_from_training_artifacts(artifacts)
        )
        return {
            "artifacts": artifacts,
            "reused": True,
            "wall_elapsed_sec": round(time.perf_counter() - started, 3),
        }

    # Dataset is shared, but MinTrade/FullTrade targets require the verified
    # historical per-seed Optimizer teacher before any new PIT score builds.
    _prepare_trade_path_teacher_for_model(
        experiment_profile=str(dl.experiment_profile), seed=seed,
        authorized=bool(settings.preparation.auto_prepare),
    )

    def produce_in_current_namespace() -> dict[str, Any]:
        model_dir.mkdir(parents=True, exist_ok=True)
        research_dir.mkdir(parents=True, exist_ok=True)
        return run_strategy_compare_training_unit(
            dataset=str(settings.dataset),
            project_root=PROJECT_ROOT,
            source=dl,
            workflow=workflow,
            seed=seed,
            model_dir=model_dir,
            research_dir=research_dir,
            log_path=research_dir / "train.log",
            comparison_start=str(job["comparison_start"]),
            comparison_end=str(job["comparison_end"]),
            point_in_time_dir_override=(model_dir if is_selection_pit else None),
            checkpoint_cache_root=checkpoint_cache_root,
            model_output_dir=(model_dir if not is_selection_pit else None),
            research_output_dir=(research_dir if not is_selection_pit else None),
            registry=job["trainer_registry"],
            registry_lock=job["trainer_registry_lock"],
            registry_key=str(job["trainer_key"]),
            failure_prefix=(
                f"multi-seed模型訓練失敗: dl_id={dl_id}, seed_index={job['seed_order']}"
            ),
            resume=True,
            canonical_model_rolling_robustness=canonical,
            fit_source_pit_dirs=(
                (Path(str(legacy_model)).resolve(),)
                if canonical and legacy_model else ()
            ),
        )

    try:
        trained = produce_in_current_namespace()
    except StrategyComparePITPeriodMismatch:
        if not canonical:
            raise
        # Auto-resolved canonical score is complete, but its period differs
        # from the strategy's explicit interval. Keep it for [3] and produce
        # the separate [5] score using only the shared fitting cache.
        isolated_score_namespace()
        trained = produce_in_current_namespace()

    artifacts = dict(trained["artifacts"])
    artifacts["current_training_elapsed_sec"] = float(trained.get("elapsed_sec", 0.0) or 0.0)
    artifacts["model_prediction_metrics"] = (
        _model_prediction_metrics_from_training_artifacts(artifacts)
    )
    return {
        "artifacts": artifacts,
        "reused": False,
        "wall_elapsed_sec": round(time.perf_counter() - started, 3),
    }


def _model_source_work_root(contract: dict[str, Any], dl_id: str) -> Path:
    return _model_work_root(contract).parent / "sources" / canonical_json_sha256(
        model_source_signature(contract, str(dl_id)), length=16,
    )


def _training_units(
    *,
    seeds: tuple[int, ...],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    settings,
    completed: set[tuple[str, int]],
    model_root: Path,
    run_root: Path,
    comparison_start: str,
    comparison_end: str,
    reuse_completed: bool,
    benchmark_id: str | None = None,
    checkpoint_cache_root: str | None = None,
    contract: dict[str, Any] | None = None,
) -> deque[dict[str, Any]]:
    units: deque[dict[str, Any]] = deque()
    source_groups = _training_source_groups(stochastic_arms, settings=settings)
    for seed_order, seed in enumerate(seeds, start=1):
        for source_order, (dl_id, arm_entries) in enumerate(source_groups, start=1):
            replay_entries = tuple(
                (arm_order, arm)
                for arm_order, arm in arm_entries
                if (arm.arm_id, int(seed)) not in completed
            )
            if not replay_entries:
                continue
            representative_arm = arm_entries[0][1]
            source_unit = _unit_key(dl_id, int(seed))
            # Model Research [1] publishes fitted checkpoints into this *exact*
            # canonical root, indexed there by the fold fitting-identity SHA.
            # Appending benchmark/model/seed here makes the shared cache invisible.
            checkpoint_cache_dir = (
                None
                if checkpoint_cache_root in (None, "")
                else (PROJECT_ROOT / str(checkpoint_cache_root)).resolve()
            )
            source_root = model_root
            if contract is not None:
                source_root = _model_source_work_root(contract, str(dl_id))
            local_model_dir = source_root / source_unit / "model"
            local_research_dir = run_root / "work" / "training" / source_unit
            shared_dirs = resolve_shared_model_rolling_robustness_dirs(
                project_root=PROJECT_ROOT, source=settings.dl_sources[str(dl_id)],
                workflow=get_breakout_quality_workflow_settings(
                    experiment_profile=str(settings.dl_sources[str(dl_id)].experiment_profile),
                ), seed=int(seed), benchmark_id=benchmark_id,
                comparison_start=str(comparison_start),
            )
            model_dir, research_dir = (
                shared_dirs if shared_dirs is not None
                else (local_model_dir, local_research_dir)
            )
            units.append({
                "arm": representative_arm,
                "replay_arms": replay_entries,
                "dl_id": dl_id,
                "source_order": int(source_order),
                "source_count": int(len(source_groups)),
                "settings": settings,
                "seed": int(seed),
                "seed_order": int(seed_order),
                "model_dir": str(model_dir),
                "legacy_model_dir": str(local_model_dir if shared_dirs is not None
                                        else model_root / source_unit / "model"),
                "research_dir": str(research_dir),
                "transient_model_dir": str(local_model_dir),
                "transient_research_dir": str(local_research_dir),
                "canonical_model_rolling_robustness": shared_dirs is not None,
                "comparison_start": str(comparison_start),
                "comparison_end": str(comparison_end),
                "reuse_completed": bool(reuse_completed),
                "benchmark_id": benchmark_id,
                "checkpoint_cache_root": (
                    None
                    if checkpoint_cache_dir is None
                    else str(checkpoint_cache_dir)
                ),
            })
    return units


def _pop_next_training_unit(
    pending_trainings: deque[dict[str, Any]],
    training_futures: dict[Future, dict[str, Any]],
) -> dict[str, Any]:
    return pop_next_seed_diverse_unit(
        pending_trainings,
        training_futures.values(),
    )


def _normalize_yearly_rows(
    yearly: Any, *, arm_id: str, name: str, seed: int | None, seed_order: int | None, arm_order: int,
    result_side: str = "score_ranking",
) -> list[dict[str, Any]]:
    side = str(result_side).strip()
    if side not in {"score_ranking", "no_filter"}:
        raise ValueError(f"不支援的年度報酬side: {side!r}")
    primary_column = "score_ranking_return_pct" if side == "score_ranking" else "no_filter_return_pct"
    rows: list[dict[str, Any]] = []
    for raw in list(yearly or []):
        item = dict(raw or {})
        value = item.get(primary_column)
        if value is None:
            raise ValueError(
                f"年度報酬缺少{side} canonical欄位: year={item.get('year')!r}, column={primary_column}"
            )
        rows.append({
            "arm_id": str(arm_id), "name": str(name),
            "seed": None if seed is None else int(seed),
            "seed_order": None if seed_order is None else int(seed_order),
            "arm_order": int(arm_order),
            "year": int(item.get("year")),
            "return_pct": float(value),
            "is_complete_year": bool(item.get("is_full_year", item.get("is_complete_year", item.get("complete_year", False)))),
        })
    return rows


def _coerce_bool_series(series: pd.Series, *, field_name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "yes": True, "是": True, "false": False, "0": False, "no": False, "否": False}
    invalid = sorted(set(normalized[~normalized.isin(mapping)].tolist()))
    if invalid:
        raise ValueError(f"{field_name}包含無法解析的布林值: {invalid[:5]}")
    return normalized.map(mapping).astype(bool)


def _load_seed_yearly_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        return frame
    frame["arm_id"] = frame["arm_id"].astype(str)
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    if "is_complete_year" in frame.columns:
        frame["is_complete_year"] = _coerce_bool_series(
            frame["is_complete_year"], field_name="seed_yearly_results.is_complete_year"
        )
    return frame


def _write_seed_yearly_results(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_csv(
        path, frame, sort_columns=("arm_order", "seed_order", "year")
    )


def _baseline_work_dir(run_root: Path, arm: StrategyComparisonArm) -> Path:
    return run_root / "work" / "baselines" / arm.arm_id


def _load_local_fixed_baseline_if_compatible(
    *, candidate: Path, settings, status: dict[str, Any], arm: StrategyComparisonArm,
    comparison_start: str, comparison_end: str,
) -> dict[str, Any] | None:
    """Reuse a fixed baseline left by an interrupted robustness run."""

    payload_path = candidate / "strategy_comparison.json"
    required_names = (
        "strategy_comparison.json", "yearly_returns_comparison.csv",
        "no_filter_equity.csv", "no_filter_trades.csv",
        "no_filter_daily_capacity.csv", "no_filter_orderable_candidates.csv",
    )
    if not all((candidate / name).is_file() for name in required_names):
        return None
    try:
        payload = _read_json(payload_path)
        metadata = dict(payload.get("metadata") or {})
        identity = dict(
            (status.get("artifact_identities") or {}).get(
                strategy_comparison_param_artifact_key(
                    arm.param_source,
                    resolve_strategy_comparison_arm_param_policy(settings, arm),
                )
            )
            or {}
        )
        expected_param_sha = str(identity.get("sha256") or "").strip().lower()
        if not expected_param_sha:
            return None
        all_off = arm.rule_policy == "all_off"
        param_evaluation_mode = str(
            settings.parameter_sources[arm.param_source].canonical_evaluation_mode or "rolling"
        )
        expected = {
            "dataset": str(settings.dataset),
            "params_file_sha256": expected_param_sha,
            "requested_param_policy": resolve_strategy_comparison_arm_param_policy(settings, arm),
            "param_evaluation_mode": param_evaluation_mode,
            "optional_entry_filter_policy": (
                OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF
                if all_off else OPTIONAL_ENTRY_FILTER_POLICY_CURRENT
            ),
            "shared_param_overrides": dict(ALL_RULE_FILTERS_OFF_OVERRIDES) if all_off else {},
            "max_positions": int(settings.max_positions),
            "enable_rotation": settings.rotation == "on",
            "comparison_period": {
                "start": str(comparison_start), "end": str(comparison_end),
            },
        }
        actual = {
            "dataset": str(metadata.get("dataset") or ""),
            "params_file_sha256": str(metadata.get("params_file_sha256") or "").strip().lower(),
            "requested_param_policy": str(metadata.get("requested_param_policy") or ""),
            "param_evaluation_mode": str(metadata.get("param_evaluation_mode") or ""),
            "optional_entry_filter_policy": str(metadata.get("optional_entry_filter_policy") or ""),
            "shared_param_overrides": dict(metadata.get("shared_param_overrides") or {}),
            "max_positions": int(metadata.get("max_positions") or 0),
            "enable_rotation": bool(metadata.get("enable_rotation")),
            "comparison_period": dict(metadata.get("comparison_period") or {}),
        }
        if actual != expected or not dict(payload.get("no_filter") or {}):
            return None
        return payload
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None



def _run_fixed_baselines(
    *, settings, status, run_root: Path, fixed_arms, allow_replay: bool = True,
) -> dict[str, dict[str, Any]]:
    start, end = _resolved_period(settings, status)
    results: dict[str, dict[str, Any]] = {}
    for arm in fixed_arms:
        path_text = str((status.get("resolved_arm_parameter_paths") or {}).get(arm.arm_id) or "")
        if not path_text:
            raise RuntimeError(f"robustness baseline缺少arm param binding: {arm.arm_id}")
        arm_param_policy = resolve_strategy_comparison_arm_param_policy(settings, arm)
        output_dir = _baseline_work_dir(run_root, arm)
        payload = _load_local_fixed_baseline_if_compatible(
            candidate=output_dir, settings=settings, status=status, arm=arm,
            comparison_start=start, comparison_end=end,
        )
        reusable_dir = output_dir if payload is not None else _find_reusable_baseline_source(
            root=PROJECT_ROOT, settings=settings, status=status, off_arm=arm
        )
        if reusable_dir is not None:
            if payload is None:
                payload = _read_json(reusable_dir / "strategy_comparison.json")
            # Restore only optional v2 reporting evidence from the same adjusted
            # benchmark truth. The completed baseline source stays immutable.
            benchmark_yearly = resolve_strategy_compare_benchmark_yearly(
                pair_payload=payload,
                pair_dir=reusable_dir,
                project_root=PROJECT_ROOT,
                dataset=settings.dataset,
                comparison_start=start,
                comparison_end=end,
            )
            results[arm.arm_id] = {
                "arm_id": arm.arm_id,
                "name": arm.name,
                "metrics": dict(payload.get("no_filter") or {}),
                "benchmark_yearly": benchmark_yearly,
                "yearly": _normalize_yearly_rows(
                    payload.get("yearly"), arm_id=arm.arm_id, name=arm.name,
                    seed=None, seed_order=None, arm_order=list(fixed_arms).index(arm) + 1,
                    result_side="no_filter",
                ),
                "baseline_dir": str(reusable_dir.resolve()),
                "source": "REUSE",
            }
            color_enabled = console_color_enabled()
            print(
                styled_workflow_status("[BASELINE REUSE]")
                + f" {arm.name} | {project_relative_display_path(reusable_dir, project_root=PROJECT_ROOT)}"
            )
            continue
        if not allow_replay:
            raise ValueError(
                "Strategy SOP v2 INCOMPLETE: missing verified reusable 0050 baseline; "
                "report-only refresh may not execute strategy replay"
            )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        param_evaluation_mode = str(
            settings.parameter_sources[arm.param_source].canonical_evaluation_mode or "rolling"
        )
        payload = run_strategy_compare_baseline_arm(
            settings=settings,
            arm=arm,
            project_root=PROJECT_ROOT,
            params_path=path_text,
            output_dir=output_dir,
            comparison_start=start,
            comparison_end=end,
            quiet=True,
            param_evaluation_mode=param_evaluation_mode,
        )
        results[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "name": arm.name,
            "metrics": dict(payload.get("no_filter") or {}),
            "benchmark_yearly": list(payload.get("benchmark_yearly") or []),
            "yearly": _normalize_yearly_rows(
                payload.get("yearly"), arm_id=arm.arm_id, name=arm.name,
                seed=None, seed_order=None, arm_order=list(fixed_arms).index(arm) + 1,
                result_side="no_filter",
            ),
            "baseline_dir": str(output_dir.resolve()),
            "source": "RUN",
        }
    return results


def _replay_one_unit(job: dict[str, Any]) -> dict[str, Any]:
    settings = get_strategy_comparison_settings(str(job["profile_id"]))
    arm = settings.arms[str(job["arm_id"])]
    dl = settings.dl_sources[str(arm.dl_id)]
    start = str(job["comparison_start"]); end = str(job["comparison_end"])
    pair_dir = Path(str(job["pair_dir"])).resolve()
    baseline_dir = None if job.get("replay_active_only") else Path(str(job["baseline_dir"])).resolve()
    if pair_dir.exists(): shutil.rmtree(pair_dir)
    started = time.perf_counter()
    runtime_spec = _arm_runtime_spec(arm)
    score_overrides = {
        str(key): dict(value or {})
        for key, value in dict(job.get("score_overrides") or {}).items()
    }
    payload = run_strategy_compare_active_arm(
        settings=settings,
        arm=arm,
        project_root=PROJECT_ROOT,
        params_path=str(job["params_path"]),
        output_dir=pair_dir,
        comparison_start=start,
        comparison_end=end,
        param_evaluation_mode=str(job.get("param_evaluation_mode") or "rolling"),
        score_overrides=score_overrides,
        expected_seed_override=int(job["seed"]),
        baseline_reuse_dir=baseline_dir,
        replay_active_only=bool(job.get("replay_active_only")),
        quiet=True,
        capture_execution_diagnostics=bool(job.get("keep_attribution_source")),
        # Multi-seed robustness只需要策略績效、trade-set與compact attribution。
        # Selection future-target join是post-replay離線診斷；daily-universal profile
        # 會重建完整daily stock-day target universe，不能在每個seed replay重做。
        capture_selection_target_diagnostics=False,
    )
    metrics = dict(payload.get("score_ranking") or {})
    # Active-only deliberately does not publish no_filter_trades.csv under the
    # model pair. Use the same-seed, same-param, verified baseline context once
    # for all model arms. Never replace missing evidence with 0 or a wrong seed.
    baseline_trades_path = None
    if bool(job.get("replay_active_only")):
        baseline_path_text = str(job.get("baseline_trade_path") or "")
        baseline_sha = str(job.get("baseline_trade_sha256") or "").strip().lower()
        if not baseline_path_text or not baseline_sha:
            raise RuntimeError("Active-only robustness缺少已驗證same-seed baseline交易證據")
        baseline_trades_path = Path(baseline_path_text).resolve()
        baseline_trades_path.relative_to(PROJECT_ROOT)
        if (not baseline_trades_path.is_file()
                or compute_file_sha256(baseline_trades_path).lower() != baseline_sha):
            raise RuntimeError("Active-only robustness baseline trades SHA不一致；拒絕錯誤的DL選擇R")
    baseline_count = None
    if baseline_trades_path is not None:
        baseline_evidence = _read_json(
            baseline_trades_path.parent / "strategy_comparison.json"
        )
        baseline_count = dict(baseline_evidence.get("no_filter") or {}).get("trade_count")
    metrics["direct_selection_r"] = _load_direct_selection_r(
        pair_dir, root=PROJECT_ROOT,
        active_trades_filename=runtime_spec["active_trades_filename"],
        baseline_trades_path=baseline_trades_path,
        baseline_trade_count=baseline_count,
        active_trade_count=metrics.get("trade_count"),
    )
    model_prediction = dict(job.get("model_prediction_metrics") or {})
    result = {
        "arm_id": arm.arm_id, "name": arm.name, "seed": int(job["seed"]),
        "arm_order": int(job["arm_order"]), "seed_order": int(job["seed_order"]),
        "selected_epoch": int(job.get("selected_epoch", 0) or 0),
        "fold_count": job.get("fold_count"),
        "training_elapsed_sec": float(job.get("training_elapsed_sec", 0.0) or 0.0),
        "replay_elapsed_sec": round(time.perf_counter() - started, 3),
        "model_sha256": str(job.get("model_sha256") or "") or None,
        "score_sha256": str(job.get("score_sha256") or "") or None,
        "runtime_source_identity_sha256": str(job.get("runtime_source_identity_sha256") or "") or None,
        "strategy_param_sha256": str(job.get("strategy_param_sha256") or "") or None,
        "strategy_param_manifest_sha256": str(job.get("strategy_param_manifest_sha256") or "") or None,
        **{key: metrics.get(key) for _label, key, _unit in MEAN_METRICS},
        **{key: metrics.get(key) for key in COMMON_STRATEGY_REPORT_METRIC_KEYS},
        **{key: model_prediction.get(key) for key in (*MODEL_PREDICTION_METRIC_KEYS, "continuous_target_id")},
        "yearly": _normalize_yearly_rows(
            payload.get("yearly"), arm_id=arm.arm_id, name=arm.name, seed=int(job["seed"]),
            seed_order=int(job["seed_order"]), arm_order=int(job["arm_order"]),
        ),
    }
    if bool(job.get("keep_attribution_source")):
        _write_compact_attribution_source(
            pair_dir=pair_dir,
            destination_dir=Path(str(job["attribution_dir"])).resolve(),
            job=job,
            arm=arm,
            dl=dl,
            runtime_spec=runtime_spec,
        )
    result_path = Path(str(job["result_path"])).resolve(); _write_json(result_path, result)
    if not bool(job.get("keep_replay_details")): shutil.rmtree(pair_dir, ignore_errors=True)
    return result


def _result_row(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "yearly"}


def _mean_or_none(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.mean())


def _distribution_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {key: None for key in ("mean", "median", "std", "min", "p25", "p75", "max")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0),
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }



def _same_seed_metric_comparison(
    *,
    seed_frame: pd.DataFrame,
    left: StrategyComparisonArm,
    right: StrategyComparisonArm,
    metric_key: str,
    require_same_parameter_runtime_universe: bool = False,
) -> dict[str, Any] | None:
    if metric_key not in seed_frame.columns:
        return None
    if require_same_parameter_runtime_universe and (
        left.param_source != right.param_source
        or left.rule_policy != right.rule_policy
    ):
        return None
    paired = seed_frame.loc[
        seed_frame["arm_id"].isin((left.arm_id, right.arm_id)),
        ["arm_id", "seed", metric_key],
    ].copy()
    paired[metric_key] = pd.to_numeric(paired[metric_key], errors="coerce")
    pivot = paired.dropna().pivot(index="seed", columns="arm_id", values=metric_key)
    if left.arm_id not in pivot.columns or right.arm_id not in pivot.columns:
        return None
    pivot = pivot[[left.arm_id, right.arm_id]].dropna()
    if pivot.empty:
        return None
    delta = pivot[right.arm_id].to_numpy(dtype=float) - pivot[left.arm_id].to_numpy(dtype=float)
    stats = _distribution_stats(delta)
    tie = np.isclose(delta, 0.0, rtol=0.0, atol=1e-12)
    return {
        "metric_key": metric_key,
        "left_arm_id": left.arm_id,
        "right_arm_id": right.arm_id,
        "left": left.name,
        "right": right.name,
        "n": int(len(delta)),
        "left_gt_right_count": int(np.sum((delta < 0.0) & ~tie)),
        "right_gt_left_count": int(np.sum((delta > 0.0) & ~tie)),
        "tie_count": int(np.sum(tie)),
        **{f"right_minus_left_{key}": value for key, value in stats.items()},
    }


def _pairwise_distribution_comparison(
    *, seed_frame: pd.DataFrame, left: StrategyComparisonArm, right: StrategyComparisonArm,
) -> dict[str, Any] | None:
    left_values = pd.to_numeric(
        seed_frame.loc[seed_frame["arm_id"] == left.arm_id, "return_over_max_drawdown"],
        errors="coerce",
    ).dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(
        seed_frame.loc[seed_frame["arm_id"] == right.arm_id, "return_over_max_drawdown"],
        errors="coerce",
    ).dropna().to_numpy(dtype=float)
    if not len(left_values) or not len(right_values):
        return None
    return {
        "left_arm_id": left.arm_id,
        "right_arm_id": right.arm_id,
        "left": left.name,
        "right": right.name,
        "pairwise_left_gt_right_probability": float(
            np.mean(left_values[:, None] > right_values[None, :])
        ),
        "left_n": int(len(left_values)),
        "right_n": int(len(right_values)),
        "pair_count": int(len(left_values) * len(right_values)),
    }


def _paired_seed_translation_diagnostic(
    *,
    settings: StrategyComparisonSettings,
    seed_frame: pd.DataFrame,
    left: StrategyComparisonArm,
    right: StrategyComparisonArm,
    resolved_seeds: tuple[int, ...] = (),
) -> dict[str, Any] | None:
    """Describe whether same-seed selection-R improvements translate to strategy gains."""
    if (
        left.param_source != right.param_source
        or resolve_strategy_comparison_arm_param_policy(settings, left)
        != resolve_strategy_comparison_arm_param_policy(settings, right)
        or left.rule_policy != right.rule_policy
    ):
        return None

    required_metrics = (
        "direct_selection_r",
        "total_return_pct",
        "max_drawdown_pct",
        "return_over_max_drawdown",
        "expected_value_r",
    )
    required_columns = {"arm_id", "seed", *required_metrics}
    if not required_columns.issubset(seed_frame.columns):
        return None

    subset = seed_frame.loc[
        seed_frame["arm_id"].isin((left.arm_id, right.arm_id)),
        ["arm_id", "seed", *required_metrics],
    ].copy()
    for key in required_metrics:
        subset[key] = pd.to_numeric(subset[key], errors="coerce")
    left_rows = subset[subset["arm_id"] == left.arm_id].set_index("seed")
    right_rows = subset[subset["arm_id"] == right.arm_id].set_index("seed")
    common_seeds = left_rows.index.intersection(right_rows.index)
    if common_seeds.empty:
        return None

    seed_order = {int(seed): index for index, seed in enumerate(resolved_seeds, start=1)}
    ordered_seeds = sorted(
        (int(seed) for seed in common_seeds),
        key=lambda seed: (seed_order.get(seed, len(seed_order) + 1), seed),
    )
    rows: list[dict[str, Any]] = []
    for fallback_index, seed in enumerate(ordered_seeds, start=1):
        left_row = left_rows.loc[seed]
        right_row = right_rows.loc[seed]
        if isinstance(left_row, pd.DataFrame) or isinstance(right_row, pd.DataFrame):
            raise ValueError(f"multi-seed aggregate同一arm/seed不得重複: seed={seed}")
        values = {
            key: (float(right_row[key]) - float(left_row[key]))
            for key in required_metrics
        }
        if not all(math.isfinite(value) for value in values.values()):
            continue
        selection_delta = values["direct_selection_r"]
        romd_delta = values["return_over_max_drawdown"]
        selection_sign = 1 if selection_delta > 0 else -1 if selection_delta < 0 else 0
        romd_sign = 1 if romd_delta > 0 else -1 if romd_delta < 0 else 0
        rows.append({
            "seed_index": int(seed_order.get(seed, fallback_index)),
            "right_minus_left_direct_selection_r": selection_delta,
            "right_minus_left_total_return_pct": values["total_return_pct"],
            "right_minus_left_max_drawdown_pct": values["max_drawdown_pct"],
            "right_minus_left_return_over_max_drawdown": romd_delta,
            "right_minus_left_expected_value_r": values["expected_value_r"],
            "selection_r_sign": selection_sign,
            "romd_sign": romd_sign,
        })
    if not rows:
        return None
    rows.sort(key=lambda row: int(row["seed_index"]))

    def _rank_corr(x_key: str, y_key: str) -> float | None:
        frame = pd.DataFrame({
            "x": [row[x_key] for row in rows],
            "y": [row[y_key] for row in rows],
        }).dropna()
        if len(frame) < 2 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
            return None
        value = frame["x"].corr(frame["y"], method="spearman")
        return None if pd.isna(value) else float(value)

    non_tie_rows = [
        row for row in rows
        if int(row["selection_r_sign"]) != 0 and int(row["romd_sign"]) != 0
    ]
    selection_up = [row for row in rows if int(row["selection_r_sign"]) > 0]
    selection_up_romd_up = [row for row in selection_up if int(row["romd_sign"]) > 0]
    return {
        "left_arm_id": left.arm_id,
        "right_arm_id": right.arm_id,
        "left": left.name,
        "right": right.name,
        "n": int(len(rows)),
        "selection_r_positive_count": int(len(selection_up)),
        "selection_r_positive_romd_positive_count": int(len(selection_up_romd_up)),
        "selection_r_positive_romd_nonpositive_count": int(len(selection_up) - len(selection_up_romd_up)),
        "sign_concordant_count": int(sum(
            int(row["selection_r_sign"]) == int(row["romd_sign"])
            for row in non_tie_rows
        )),
        "sign_discordant_count": int(sum(
            int(row["selection_r_sign"]) != int(row["romd_sign"])
            for row in non_tie_rows
        )),
        "sign_non_tie_n": int(len(non_tie_rows)),
        "selection_r_delta_vs_romd_spearman": _rank_corr(
            "right_minus_left_direct_selection_r",
            "right_minus_left_return_over_max_drawdown",
        ),
        "selection_r_delta_vs_return_spearman": _rank_corr(
            "right_minus_left_direct_selection_r",
            "right_minus_left_total_return_pct",
        ),
        "seed_rows": rows,
    }


def _yearly_same_seed_comparison(
    *, seed_yearly_frame: pd.DataFrame, left: StrategyComparisonArm, right: StrategyComparisonArm,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if seed_yearly_frame.empty:
        return rows
    paired = seed_yearly_frame[
        seed_yearly_frame["arm_id"].isin((left.arm_id, right.arm_id))
    ].copy()
    for year, group in paired.groupby("year", sort=True):
        pivot = group.pivot(index="seed", columns="arm_id", values="return_pct")
        if left.arm_id not in pivot.columns or right.arm_id not in pivot.columns:
            continue
        pivot = pivot[[left.arm_id, right.arm_id]].dropna()
        if pivot.empty:
            continue
        delta = pivot[right.arm_id].to_numpy(dtype=float) - pivot[left.arm_id].to_numpy(dtype=float)
        stats = _distribution_stats(delta)
        tie = np.isclose(delta, 0.0, rtol=0.0, atol=1e-12)
        rows.append({
            "year": int(year),
            "left_arm_id": left.arm_id,
            "right_arm_id": right.arm_id,
            "left": left.name,
            "right": right.name,
            "n": int(len(delta)),
            "left_gt_right_count": int(np.sum((delta < 0) & ~tie)),
            "right_gt_left_count": int(np.sum((delta > 0) & ~tie)),
            "tie_count": int(np.sum(tie)),
            **{f"right_minus_left_{key}": value for key, value in stats.items()},
        })
    return rows


def _paired_comparison_summaries(
    *, contract: dict[str, Any], settings, seed_frame: pd.DataFrame, seed_yearly_frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    stochastic = _contract_stochastic_arms(contract, settings)
    resolved_seeds = tuple(int(value) for value in contract.get("resolved_seeds") or ())
    summaries: list[dict[str, Any]] = []
    for spec in _contract_paired_contrasts(contract, settings, stochastic):
        left = spec["left"]
        right = spec["right"]
        summaries.append({
            "contrast_id": spec["contrast_id"],
            "description": spec["description"],
            "left_arm_id": left.arm_id,
            "right_arm_id": right.arm_id,
            "left": left.name,
            "right": right.name,
            "romd_same_seed": _same_seed_metric_comparison(
                seed_frame=seed_frame, left=left, right=right,
                metric_key="return_over_max_drawdown",
            ),
            "direct_selection_r_same_seed": _same_seed_metric_comparison(
                seed_frame=seed_frame, left=left, right=right,
                metric_key="direct_selection_r",
                require_same_parameter_runtime_universe=True,
            ),
            "selection_r_to_strategy": _paired_seed_translation_diagnostic(
                settings=settings, seed_frame=seed_frame, left=left, right=right,
                resolved_seeds=resolved_seeds,
            ),
            "romd_distribution": _pairwise_distribution_comparison(
                seed_frame=seed_frame, left=left, right=right,
            ),
            "yearly_same_seed": _yearly_same_seed_comparison(
                seed_yearly_frame=seed_yearly_frame, left=left, right=right,
            ),
        })
    return summaries


def _upgrade_derived_report_summary(
    summary: dict[str, Any],
    *,
    seed_frame: pd.DataFrame,
    seed_yearly_frame: pd.DataFrame | None = None,
    run_root: Path | None = None,
) -> dict[str, Any]:
    contract = dict(summary.get("contract") or {})
    profile_id = str(contract.get("profile_id") or "").strip()
    if not profile_id:
        return summary
    settings = get_strategy_comparison_settings(profile_id)
    stochastic = _contract_stochastic_arms(contract, settings)
    resolved_seeds = tuple(int(value) for value in contract.get("resolved_seeds") or ())
    if resolved_seeds:
        _validate_seed_results_frame(seed_frame, stochastic_arms=stochastic, seeds=resolved_seeds)
    upgraded = dict(summary)
    contract["report_schema_version"] = ROBUSTNESS_SCHEMA_VERSION
    upgraded["contract"] = contract
    # Historical summaries may not have persisted the yearly frame here; preserve their existing annual section.
    paired = _paired_comparison_summaries(
        contract=contract,
        settings=settings,
        seed_frame=seed_frame,
        seed_yearly_frame=(pd.DataFrame() if seed_yearly_frame is None else seed_yearly_frame),
    )
    upgraded["paired_comparisons"] = paired
    legacy = paired[0] if len(paired) == 1 else None
    upgraded["romd_distribution_comparison"] = None if legacy is None else legacy.get("romd_distribution")
    upgraded["romd_same_seed_comparison"] = None if legacy is None else legacy.get("romd_same_seed")
    upgraded["direct_selection_r_same_seed_comparison"] = None if legacy is None else legacy.get("direct_selection_r_same_seed")
    upgraded["selection_r_to_strategy_same_seed_translation"] = None if legacy is None else legacy.get("selection_r_to_strategy")
    upgraded["schema_version"] = ROBUSTNESS_SCHEMA_VERSION
    upgraded["common_strategy_report"] = _build_common_report_payload(
        summary=upgraded,
        seed_frame=seed_frame,
        seed_yearly_frame=(pd.DataFrame() if seed_yearly_frame is None else seed_yearly_frame),
        run_root=run_root,
    )
    upgraded["report_refreshed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return upgraded


def _robustness_summary(
    *, contract: dict[str, Any], fixed_results: dict[str, dict[str, Any]],
    seed_frame: pd.DataFrame, seed_yearly_frame: pd.DataFrame,
    run_root: Path | None = None,
) -> dict[str, Any]:
    settings = get_strategy_comparison_settings(str(contract["profile_id"]))
    current_robustness = get_strategy_multi_seed_robustness_settings(str(contract.get("robustness_id") or contract["profile_id"]))
    fixed, current_stochastic = _robustness_arms(settings, current_robustness)
    stochastic = _contract_stochastic_arms(contract, settings)
    # Current execution uses current roles; historical report refresh uses contract-pinned arms.
    if {arm.arm_id for arm in current_stochastic} != {arm.arm_id for arm in stochastic}:
        fixed = tuple(
            settings.arms[str(dict(item).get("arm_id"))]
            for item in contract.get("fixed_arms") or ()
        )
    mean_rows: list[dict[str, Any]] = []
    for arm in fixed:
        metrics = dict(fixed_results[arm.arm_id]["metrics"])
        metrics.setdefault("direct_selection_r", 0.0)
        mean_rows.append({
            "arm_id": arm.arm_id, "name": arm.name, "type": "Fixed", "n": 1,
            **{key: metrics.get(key) for _label, key, _unit in MEAN_METRICS},
            **{key: metrics.get(key) for key in COMMON_STRATEGY_REPORT_METRIC_KEYS},
        })
    for arm in stochastic:
        rows = seed_frame[seed_frame["arm_id"] == arm.arm_id].copy()
        enriched_rows = _backfill_seed_common_metrics_from_attribution(
            rows, seed_yearly_frame=seed_yearly_frame, run_root=run_root, contract=contract
        )
        mean_rows.append({
            "arm_id": arm.arm_id, "name": arm.name, "type": "Multi-seed", "n": int(len(rows)),
            **{key: _mean_or_none(rows[key]) for _label, key, _unit in MEAN_METRICS},
            **{key: _mean_metric(enriched_rows, key) for key in COMMON_STRATEGY_REPORT_METRIC_KEYS},
        })

    by_arm_id = {row["arm_id"]: row for row in mean_rows}
    references = dict(contract.get("romd_reference_baselines") or {})
    min_ref_id = str(dict(references.get("min") or {}).get("arm_id") or "")
    full_ref_id = str(dict(references.get("full") or {}).get("arm_id") or "")
    min_baseline = by_arm_id.get(min_ref_id)
    full_baseline = by_arm_id.get(full_ref_id)
    if min_baseline is None:
        raise ValueError("multi-seed summary缺少config指定的Min benchmark baseline")
    if "full" in references and full_baseline is None:
        raise ValueError("multi-seed summary缺少config指定的Full benchmark baseline")

    def same_seed_beats_count(arm_id: str, reference_arm_id: str) -> int | None:
        if not reference_arm_id:
            return None
        left = seed_frame.loc[
            seed_frame["arm_id"].astype(str) == str(arm_id), ["seed", "return_over_max_drawdown"]
        ].rename(columns={"return_over_max_drawdown": "left"})
        right = seed_frame.loc[
            seed_frame["arm_id"].astype(str) == str(reference_arm_id), ["seed", "return_over_max_drawdown"]
        ].rename(columns={"return_over_max_drawdown": "right"})
        if left.empty or right.empty:
            return None
        paired = left.merge(right, on="seed", how="inner")
        if paired.empty:
            return None
        return int(np.sum(pd.to_numeric(paired["left"], errors="coerce") > pd.to_numeric(paired["right"], errors="coerce")))

    romd_rows: list[dict[str, Any]] = []
    for row in mean_rows:
        if row["type"] == "Fixed":
            value = float(row["return_over_max_drawdown"])
            romd_rows.append({
                "arm_id": row["arm_id"], "name": row["name"], "n": 1,
                "mean": value, "median": value, "std": None, "cv": None,
                "min": value, "p25": None, "p75": None, "max": value,
                "beats_min_count": None, "beats_full_count": None,
            })
            continue
        values = pd.to_numeric(
            seed_frame.loc[seed_frame["arm_id"] == row["arm_id"], "return_over_max_drawdown"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        stats = _distribution_stats(values)
        mean = float(stats["mean"])
        romd_rows.append({
            "arm_id": row["arm_id"], "name": row["name"], "n": int(len(values)),
            **stats,
            "cv": (None if math.isclose(mean, 0.0, abs_tol=1e-12) else float(float(stats["std"]) / abs(mean))),
            "beats_min_count": same_seed_beats_count(row["arm_id"], min_ref_id),
            "beats_full_count": (
                None if full_baseline is None else same_seed_beats_count(row["arm_id"], full_ref_id)
            ),
        })

    yearly_statistics: list[dict[str, Any]] = []
    if bool(dict(contract.get("execution_options") or {}).get("yearly_report", True)):
        for arm in fixed:
            for item in fixed_results[arm.arm_id].get("yearly", []):
                yearly_statistics.append({
                    "arm_id": arm.arm_id, "name": arm.name, "type": "Fixed", "n": 1,
                    "year": int(item["year"]), "is_complete_year": bool(item["is_complete_year"]),
                    "mean": float(item["return_pct"]), "median": float(item["return_pct"]),
                    "std": None, "min": float(item["return_pct"]), "p25": None, "p75": None, "max": float(item["return_pct"]),
                })
        for arm in stochastic:
            arm_yearly = seed_yearly_frame[seed_yearly_frame["arm_id"] == arm.arm_id].copy()
            for year, group in arm_yearly.groupby("year", sort=True):
                values = pd.to_numeric(group["return_pct"], errors="coerce").dropna().to_numpy(dtype=float)
                stats = _distribution_stats(values)
                yearly_statistics.append({
                    "arm_id": arm.arm_id, "name": arm.name, "type": "Multi-seed", "n": int(len(values)),
                    "year": int(year), "is_complete_year": bool(group["is_complete_year"].astype(bool).all()),
                    **stats,
                })

    paired = _paired_comparison_summaries(
        contract=contract,
        settings=settings,
        seed_frame=seed_frame,
        seed_yearly_frame=seed_yearly_frame,
    )
    legacy = paired[0] if len(paired) == 1 else None
    flattened_yearly = [
        {"contrast_id": item["contrast_id"], **row}
        for item in paired for row in item.get("yearly_same_seed") or []
    ]
    payload = {
        "schema_version": ROBUSTNESS_SCHEMA_VERSION,
        "report_id": "strategy.standard_sop",
        "report_version": int(require_approved_report_contract("strategy.standard_sop").version),
        "report_contract_fingerprint": persistent_report_contract_fingerprint("strategy.standard_sop"),
        "status": "RESULT_AVAILABLE", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract": contract, "mean_strategy_metrics": mean_rows,
        "romd_statistics": romd_rows,
        "paired_comparisons": paired,
        "romd_distribution_comparison": None if legacy is None else legacy.get("romd_distribution"),
        "romd_same_seed_comparison": None if legacy is None else legacy.get("romd_same_seed"),
        "direct_selection_r_same_seed_comparison": None if legacy is None else legacy.get("direct_selection_r_same_seed"),
        "selection_r_to_strategy_same_seed_translation": None if legacy is None else legacy.get("selection_r_to_strategy"),
        "yearly_statistics": yearly_statistics,
        "yearly_same_seed_comparison": flattened_yearly,
    }
    payload["benchmark_yearly"] = resolve_strategy_robustness_report_benchmark_yearly(
        project_root=PROJECT_ROOT, contract=contract, fixed_results=fixed_results,
        seed_yearly_frame=seed_yearly_frame,
    )
    payload["common_strategy_report"] = _build_common_report_payload(
        summary=payload,
        seed_frame=seed_frame,
        seed_yearly_frame=seed_yearly_frame,
        run_root=run_root,
    )
    return payload





















def _print_report_tables(summary: dict[str, Any]) -> None:
    print("\n" + render_multi_seed_robustness_report(summary, target="console").rstrip())



def show_multi_seed_robustness_status(*, robustness_id: str | None = None) -> None:
    cfg = get_strategy_multi_seed_robustness_settings(robustness_id)
    settings = get_strategy_comparison_settings(cfg.profile_id)
    status = collect_artifact_status(settings=settings, include_seed_dependencies=cfg.benchmark_id is None)
    fixed, stochastic = _robustness_arms(settings, cfg)
    model_arms = (
        _model_seed_sensitive_arms(settings, cfg, tuple(stochastic))
        if cfg.benchmark_id is not None else tuple(stochastic)
    )
    plan_text, plan = _render_robustness_execution_plan(
        cfg=cfg, settings=settings, status=status, fixed_arms=fixed, stochastic_arms=stochastic
    )
    print("\n" + plan_text)
    if plan["comparison_period"] is None or plan["overall_status"] != "READY":
        print("Fingerprint       ：前置完成後依正式param identity與共同期間解析")
        return
    benchmark_bindings = dict(plan.get("benchmark_param_bindings") or {})
    resolved_benchmark_bindings: dict[tuple[str, int], dict[str, Any]] = {}
    for unit, item in benchmark_bindings.items():
        path = Path(item["path"])
        manifest_path = Path(item["manifest_path"])
        if not path.is_file() or not manifest_path.is_file():
            print("Fingerprint       ：benchmark strategy param前置完成後解析")
            return
        resolved_benchmark_bindings[unit] = {
            **item,
            "sha256": compute_strategy_param_scientific_sha256(path),
            "evaluation_sha256": resolve_strategy_param_evaluation_identity_sha256(
                path,
                evaluation_mode=str(item["evaluation_mode"]),
                start_date=str(plan["comparison_period"]["start"]),
                end_date=str(plan["comparison_period"]["end"]),
            ),
            "file_sha256": compute_file_sha256(path),
            "manifest_sha256": compute_file_sha256(manifest_path),
        }
    contract = build_multi_seed_robustness_contract(
        robustness_id=cfg.robustness_id, comparison_period=dict(plan["comparison_period"]),
        artifact_identities=dict(status.get("artifact_identities") or {}),
        benchmark_parameter_identities=_benchmark_identity_payload(resolved_benchmark_bindings),
    )
    run_root = _run_root(contract)
    # Read a consistent seed/attribution snapshot while the exact-result writer
    # is inactive. A missing result has nothing to read or lock yet.
    reader_guard = (
        exclusive_file_lock(
            sibling_publication_lock_path(run_root),
            conflict_message="Robustness結果正在發布；請稍後重試狀態查詢",
        ) if run_root.is_dir() else nullcontext()
    )
    with reader_guard:
        existing, _existing_yearly, unit_states = _resolve_existing_scientific_unit_states(
            run_root=run_root,
            contract=contract,
            stochastic_arms=tuple(stochastic),
            reuse_completed=bool(cfg.reuse_completed),
        )
        seeds = tuple(int(value) for value in contract["resolved_seeds"])
        scientific_reuse_count = sum(
            1 for state in unit_states.values()
            if state.get("action") == RESULT_ACTION_REUSE
        )
        ready_attribution = _attribution_ready_units(
            run_root, stochastic_arms=tuple(model_arms), seeds=seeds,
            fingerprint=str(contract["fingerprint"]),
        ) if cfg.keep_attribution_source else set()
    print(f"Fingerprint       ：{contract['fingerprint']}")
    print(f"已完成seed結果    ：{scientific_reuse_count}/{len(stochastic) * cfg.seed_count}")
    if cfg.keep_attribution_source:
        print(f"Attribution工件   ：{len(ready_attribution)}/{len(model_arms) * cfg.seed_count}")
    print("永久輸出：")
    print(f"- {project_relative_display_path(run_root / MANIFEST_FILENAME, project_root=PROJECT_ROOT)}")
    print(f"- {project_relative_display_path(run_root / SEED_RESULTS_FILENAME, project_root=PROJECT_ROOT)}")
    print(f"- {project_relative_display_path(run_root / SEED_YEARLY_RESULTS_FILENAME, project_root=PROJECT_ROOT)}")
    print(f"- {project_relative_display_path(run_root / SUMMARY_FILENAME, project_root=PROJECT_ROOT)}")
    print(f"- {project_relative_display_path(run_root / REPORT_FILENAME, project_root=PROJECT_ROOT)}")
    if cfg.keep_attribution_source:
        print(f"- {project_relative_display_path(_attribution_source_root(run_root), project_root=PROJECT_ROOT)}")


def show_latest_multi_seed_robustness_report(*, robustness_id: str | None = None) -> None:
    """Display a committed robustness result without mutating durable evidence.

    Report upgrades are presentation-only when viewing historical results.  The
    canonical, locked REUSE execution owns any persistent report/manifest refresh.
    """
    cfg = get_strategy_multi_seed_robustness_settings(robustness_id)
    output_root = (PROJECT_ROOT / cfg.output_root).resolve()
    latest = output_root / LATEST_FILENAME
    if not latest.is_file():
        raise FileNotFoundError("尚無Multiple-seed robustness最新結果")
    pointer = _read_json(latest)
    fingerprint = str(pointer.get("fingerprint") or "").strip()
    run_root = (output_root / fingerprint).resolve()
    report = (PROJECT_ROOT / str(pointer.get("report_path") or "")).resolve()
    summary_path = (PROJECT_ROOT / str(pointer.get("summary_path") or "")).resolve()
    if (
        not fingerprint or run_root.parent != output_root or run_root.name != fingerprint
        or summary_path != run_root / SUMMARY_FILENAME
        or report != run_root / REPORT_FILENAME
    ):
        raise ValueError("Robustness latest指標與正式結果目錄不一致")

    # Share the exact-run writer's stable lock (not the shared model-work lock).
    # Readers never inspect partially refreshed completed reports.
    with exclusive_file_lock(
        sibling_publication_lock_path(run_root),
        conflict_message="Robustness結果正在更新；無法讀取未提交的混合版本",
    ):
        # Latest is a presentation pointer, not an alternative artifact authority.
        # Prevent an interrupted or corrupt result from being displayed as COMPLETED.
        manifest = _read_json(run_root / MANIFEST_FILENAME)
        if (
            str(manifest.get("status") or "") != "COMPLETED"
            or str(dict(manifest.get("contract") or {}).get("fingerprint") or "") != fingerprint
        ):
            raise RuntimeError("Robustness最新結果尚未完成或身分不一致")
        durable = dict(manifest.get("durable_artifacts") or {})
        if durable and not _validate_durable_result_artifacts(run_root, durable):
            raise RuntimeError("Robustness最新結果完整性驗證失敗；禁止顯示混版報表")

        # The output-root latest pointer is atomic but shared by distinct run
        # fingerprints. It may have advanced while we acquired this run's lock.
        # Never present a stale selection as if it were the latest result.
        if _read_json(latest) != pointer:
            raise RuntimeError("Robustness Latest已由另一程序更新；請重新查看")
        if not summary_path.is_file():
            raise FileNotFoundError(f"最新robustness摘要不存在: {summary_path}")
        summary = _read_json(summary_path)
        if str(dict(summary.get("contract") or {}).get("fingerprint") or "") != fingerprint:
            raise RuntimeError("Robustness最新摘要與已完成結果身分不一致")
        needs_upgrade = (
            int(summary.get("schema_version") or 0) < ROBUSTNESS_SCHEMA_VERSION
            or "paired_comparisons" not in summary
            or "direct_selection_r_same_seed_comparison" not in summary
            or "selection_r_to_strategy_same_seed_translation" not in summary
            or "common_strategy_report" not in summary
        )
        if needs_upgrade:
            seed_frame = _load_seed_results(run_root / SEED_RESULTS_FILENAME)
            seed_yearly_frame = _load_seed_yearly_results(run_root / SEED_YEARLY_RESULTS_FILENAME)
            if not seed_frame.empty and "direct_selection_r" in seed_frame.columns:
                summary = _upgrade_derived_report_summary(
                    summary,
                    seed_frame=seed_frame,
                    seed_yearly_frame=seed_yearly_frame,
                    run_root=run_root,
                )
        # Read-only: never write the summary, report or completed manifest here.
    _print_report_tables(summary)


def _publish_completed_robustness_latest(
    *, run_root: Path, latest_path: Path, contract: dict[str, Any],
    attribution_index_path: Path | None,
) -> None:
    """Update a presentation pointer only after the durable run has committed.

    A pointer failure must never demote a committed COMPLETED scientific run.
    Keep this call *outside* the finalization exception handler.
    """
    manifest = _read_json(run_root / MANIFEST_FILENAME)
    if (
        str(manifest.get("status") or "") != "COMPLETED"
        or str(dict(manifest.get("contract") or {}).get("fingerprint") or "")
        != str(contract["fingerprint"])
    ):
        raise RuntimeError("Robustness尚未提交COMPLETED，不可更新Latest")
    _write_json(latest_path, {
        "fingerprint": contract["fingerprint"],
        "report_path": project_relative_display_path(
            run_root / REPORT_FILENAME, project_root=PROJECT_ROOT,
        ),
        "summary_path": project_relative_display_path(
            run_root / SUMMARY_FILENAME, project_root=PROJECT_ROOT,
        ),
        "attribution_source_manifest_path": (
            None if attribution_index_path is None else project_relative_display_path(
                attribution_index_path, project_root=PROJECT_ROOT,
            )
        ),
    })


def _cleanup_unit_artifacts(
    *, model_dir: Path, research_dir: Path, keep_checkpoints: bool, keep_scores: bool,
    score_source: str,
) -> None:
    if str(score_source) != "selection_point_in_time":
        if not keep_checkpoints:
            shutil.rmtree(model_dir, ignore_errors=True)
        if not keep_scores:
            shutil.rmtree(research_dir, ignore_errors=True)
        return

    # Selection PIT把fold checkpoints與aggregate scores放在同一個isolated root。
    # retention knobs仍維持獨立語意：scores可只留top-level aggregate；
    # checkpoints可只留fold tree，不因目錄共置而互相綁定。
    if not keep_checkpoints:
        shutil.rmtree(model_dir / "folds", ignore_errors=True)
    if not keep_scores:
        for filename in (
            SELECTION_POINT_IN_TIME_SCORE_FILENAME,
            SELECTION_POINT_IN_TIME_COVERAGE_FILENAME,
        ):
            try:
                (model_dir / filename).unlink()
            except FileNotFoundError:
                pass
    if not keep_checkpoints and not keep_scores:
        shutil.rmtree(model_dir, ignore_errors=True)
    if not keep_scores:
        shutil.rmtree(research_dir, ignore_errors=True)


def _manifest_progress_payload(
    *,
    manifest: dict[str, Any],
    completed: set[tuple[str, int]],
    total_units: int,
    current_training: dict[str, Any] | None,
    futures: dict[Future, dict[str, Any]] | None = None,
    training_futures: dict[Future, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload = dict(manifest)
    payload["status"] = "RUNNING"
    payload["completed_units"] = int(len(completed))
    payload["total_units"] = int(total_units)
    payload["completed_unit_keys"] = sorted(
        _unit_key(arm_id, seed) for arm_id, seed in completed
    )
    payload["current_training"] = current_training
    active_trainings = []
    for meta in (training_futures or {}).values():
        item = {
            "dl_id": str(meta["dl_id"]),
            "name": str(meta["arm"].name),
            "seed": int(meta["seed"]),
            "seed_order": int(meta["seed_order"]),
            "source_order": int(meta["source_order"]),
            "source_count": int(meta["source_count"]),
            "replay_arm_ids": [arm.arm_id for _arm_order, arm in meta["replay_arms"]],
        }
        pit_progress = read_trainer_pit_progress(
            Path(str(meta["research_dir"])).resolve() / "train.log"
        )
        if pit_progress is not None:
            item["pit_saved_folds"] = int(pit_progress[0])
            item["pit_expected_folds"] = int(pit_progress[1])
        active_trainings.append(item)
    payload["active_trainings"] = active_trainings
    payload["active_replays"] = [
        {
            "arm_id": str(meta["arm_id"]),
            "name": str(meta["name"]),
            "seed": int(meta["seed"]),
            "seed_order": int(meta["seed_order"]),
            "arm_order": int(meta["arm_order"]),
        }
        for meta in (futures or {}).values()
    ]
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    return payload


def run_multi_seed_robustness(
    *,
    robustness_id: str | None = None,
    confirm: bool = True,
    model_upstream_preparer: Callable[[], int] | None = None,
    _show_plan: bool = True,
) -> dict[str, Any]:
    cfg = get_strategy_multi_seed_robustness_settings(robustness_id)
    if not cfg.enabled:
        raise RuntimeError("Multiple-seed robustness目前由config關閉")
    # Reuse the same approved Standard SOP used by single-seed comparisons.
    # Check before preparing parameters, fitting models or replaying portfolios.
    require_approved_report_contract("strategy.standard_sop")
    settings = get_strategy_comparison_settings(cfg.profile_id)
    # Current robustness authorization is owned by the shared Compare Suite plus
    # the parameter-source builder capability contract.  Runtime entrypoints must
    # never add arm/data-source/profile-specific allowlists here; doing so creates
    # a second scientific matrix that can drift from the menu/plan resolver.
    fixed_arms, stochastic_arms = _robustness_arms(settings, cfg)
    model_arms = (
        _model_seed_sensitive_arms(settings, cfg, tuple(stochastic_arms))
        if cfg.benchmark_id is not None else tuple(stochastic_arms)
    )
    strategy_only_arms = _strategy_only_benchmark_arms(tuple(stochastic_arms), tuple(model_arms))
    if _show_plan:
        print("\n[Robustness] 正在核對來源、各 Seed 與既有結果…", flush=True)
    with read_only_file_observation_scope(), source_data_inventory_read_scope():
        status = collect_artifact_status(settings=settings, include_seed_dependencies=cfg.benchmark_id is None)
        plan_text, plan = _render_robustness_execution_plan(
            cfg=cfg, settings=settings, status=status, fixed_arms=fixed_arms, stochastic_arms=stochastic_arms
        )
    if _show_plan:
        print("\n" + plan_text)
    if plan["overall_status"] == "BLOCKED":
        reasons = tuple(str(reason) for reason in (plan.get("blockers") or ()))
        raise RuntimeError(
            "Multiple-seed robustness前置BLOCKED: "
            + (reasons[0] if reasons else "無法由正式builder確定性補建的依賴")
        )
    if confirm:
        try:
            raw = input("👉 按 Enter 執行以上計畫（含全部前置、訓練與回放）；輸入 0 返回：").strip().lower()
        except EOFError:
            return {}
        if raw not in {"", "1"}:
            return {}
        return run_multi_seed_robustness(
            robustness_id=robustness_id, confirm=False,
            model_upstream_preparer=model_upstream_preparer, _show_plan=False,
        )
    if plan.get("work_plan") is not None:
        return _execute_resolved_robustness_plan(
            cfg=cfg, settings=settings, status=status, plan=plan,
            fixed_arms=fixed_arms, stochastic_arms=stochastic_arms,
            model_arms=model_arms, strategy_only_arms=strategy_only_arms,
        )

    if bool(plan.get("model_upstream_prepare_required")):
        if model_upstream_preparer is None:
            raise RuntimeError(
                "Multiple-seed robustness需要canonical model-training provider補建Dataset／Target，"
                "但目前呼叫端未提供upstream preparer；請由apps/research.py正式入口執行。"
            )
        upstream_code = int(model_upstream_preparer() or 0)
        if upstream_code != 0:
            raise RuntimeError(
                "Multiple-seed robustness canonical model upstream自動補建失敗: "
                f"returncode={upstream_code}"
            )

    status = collect_artifact_status(settings=settings, include_seed_dependencies=cfg.benchmark_id is None)
    post_upstream_rows, post_upstream_blockers = _model_upstream_rows(status)
    post_upstream_pending = [
        row for row in post_upstream_rows if row[0] in {"BUILD", "REBUILD", "RESUME"}
    ]
    if post_upstream_blockers or post_upstream_pending:
        detail = [*post_upstream_blockers, *(row[2] for row in post_upstream_pending)]
        raise RuntimeError(
            "Multiple-seed robustness模型上游工件在自動補建後仍未就緒: "
            + "；".join(detail)
        )

    # Re-read the same shared Strategy preparation owner after upstream production.
    # It alone resolves the current/planned comparison period for both single- and
    # multi-seed flows; robustness must not maintain a second period resolver.
    status = collect_preparation_status(
        project_root=PROJECT_ROOT,
        settings=settings,
        include_seed_dependencies=cfg.benchmark_id is None,
    )
    comparison_start, comparison_end = _comparison_period_from_status(status)
    status = prepare_strategy_parameter_artifacts(
        project_root=PROJECT_ROOT,
        settings=settings,
        status=status,
        required_source_ids=tuple(plan["required_param_sources"]),
        status_refresher=lambda: collect_preparation_status(
            project_root=PROJECT_ROOT,
            settings=settings,
            include_seed_dependencies=cfg.benchmark_id is None,
        ),
    )
    resolved_params = dict(status.get("resolved_arm_parameter_paths") or {})
    missing_params = sorted(
        arm.arm_id for arm in fixed_arms
        if not resolved_params.get(arm.arm_id) or not Path(resolved_params[arm.arm_id]).is_file()
    )
    if missing_params:
        raise RuntimeError(
            "Multiple-seed robustness策略參數前置完成後仍缺arm binding: "
            + ", ".join(missing_params)
        )
    registered_scientific_reuse = _discover_registered_strategy_only_scientific_reuse(
        settings=settings,
        robustness=cfg,
        stochastic_arms=tuple(stochastic_arms),
        comparison_start=str(comparison_start),
        comparison_end=str(comparison_end),
    )
    benchmark_bindings = _prepare_benchmark_strategy_parameter_artifacts(
        settings=settings, robustness=cfg, benchmark_arms=tuple(stochastic_arms),
        comparison_start=str(comparison_start), comparison_end=str(comparison_end),
        reusable_observations=registered_scientific_reuse,
    )
    status = dict(status)
    status["comparison_period"] = {"start": comparison_start, "end": comparison_end}
    final_text, final_plan = _render_robustness_execution_plan(
        cfg=cfg, settings=settings, status=status,
        fixed_arms=fixed_arms, stochastic_arms=stochastic_arms,
    )
    if final_plan.get("work_plan") is None:
        raise RuntimeError("Canonical prerequisites did not produce a READY execution plan")
    initial_reuse = {unit for unit, state in plan.get("robustness_unit_states", {}).items()
                     if state.get("action") == RESULT_ACTION_REUSE}
    if not initial_reuse <= final_plan["work_plan"].reuse_units:
        raise RuntimeError("Previously reusable results changed during preparation; no replay was started")
    print("\n" + final_text)
    return _execute_resolved_robustness_plan(
        cfg=cfg, settings=settings, status=status, plan=final_plan,
        fixed_arms=fixed_arms, stochastic_arms=stochastic_arms,
        model_arms=model_arms, strategy_only_arms=strategy_only_arms,
    )


def _execute_resolved_robustness_plan(
    *, cfg, settings, status, plan, fixed_arms, stochastic_arms,
    model_arms, strategy_only_arms,
):
    contract = plan["robustness_contract"]
    with _exclusive_robustness_run(contract), ExitStack() as source_leases:
        require_pinned_files(plan["evidence_pins"])
        missing_sources = set(plan["work_plan"].source_units) - set(plan["model_source_artifacts"])
        for dl_id, seed in sorted(missing_sources):
            source_root = _model_source_work_root(contract, dl_id) / _unit_key(dl_id, seed)
            source_leases.enter_context(exclusive_file_lock(
                sibling_publication_lock_path(source_root),
                conflict_message="This model source/seed is already in use; no duplicate FIT was started",
            ))
        return _execute_robustness_under_lock(
            cfg=cfg, settings=settings, status=status, contract=contract,
            fixed_arms=fixed_arms, stochastic_arms=stochastic_arms,
            model_arms=model_arms, strategy_only_arms=strategy_only_arms,
            registered_scientific_reuse=plan["registered_scientific_reuse"],
            benchmark_bindings=plan["resolved_benchmark_bindings"],
            comparison_start=str(plan["comparison_period"]["start"]),
            comparison_end=str(plan["comparison_period"]["end"]),
            work_plan=plan["work_plan"],
            planned_model_artifacts=plan["model_source_artifacts"],
        )


def _reuse_completed_robustness_run(
    *, cfg: Any, settings: Any, run_root: Path, contract: dict[str, Any],
    status: dict[str, Any], fixed_arms: tuple[StrategyComparisonArm, ...],
) -> dict[str, Any] | None:
    """Validate/reuse an existing scientific run; upgrade presentation only."""
    if cfg.reuse_completed:
        completed_run = _validate_completed_run(
            run_root, expected_contract=contract
        )
        if completed_run is not None:
            _publish_completed_integrity_backfill(run_root, completed_run)
            summary = dict(completed_run["summary"])
            seed_frame = completed_run["seed_frame"]
            seed_yearly_frame = completed_run["seed_yearly_frame"]
            needs_upgrade = (
                int(summary.get("schema_version") or 0) < ROBUSTNESS_SCHEMA_VERSION
                or "paired_comparisons" not in summary
                or "common_strategy_report" not in summary
                or not summary.get("benchmark_yearly")
            )
            if needs_upgrade:
                if not summary.get("benchmark_yearly"):
                    # Old completed robustness scientific runs can lack only
                    # the v2 0050 presentation sidecar. Reuse their canonical
                    # fixed baseline artifacts; do not replay seeds or arms.
                    fixed_evidence = (
                        _run_fixed_baselines(
                            settings=settings, status=status, run_root=run_root,
                            fixed_arms=fixed_arms, allow_replay=False,
                        ) if fixed_arms else {}
                    )
                    summary["benchmark_yearly"] = resolve_strategy_robustness_report_benchmark_yearly(
                        project_root=PROJECT_ROOT, contract=contract, fixed_results=fixed_evidence,
                        seed_yearly_frame=seed_yearly_frame,
                    )
                summary = _upgrade_derived_report_summary(
                    summary, seed_frame=seed_frame,
                    seed_yearly_frame=seed_yearly_frame, run_root=run_root,
                )
                _write_json(run_root / SUMMARY_FILENAME, summary)
                atomic_write_text(
                    run_root / REPORT_FILENAME,
                    render_multi_seed_robustness_report(summary, target="markdown"),
                )
                manifest_payload = dict(completed_run["manifest"])
                manifest_payload["durable_artifacts"] = _build_durable_result_artifacts(run_root)
                manifest_payload["report_refreshed_at_utc"] = datetime.now(timezone.utc).isoformat()
                _write_json(run_root / MANIFEST_FILENAME, manifest_payload)
            print(
                styled_workflow_status("[ROBUSTNESS REUSE]")
                + f" fingerprint={contract['fingerprint']} | completed scientific result"
            )
            _print_report_tables(summary)
            return summary
    return None


def _build_robustness_replay_job(
    *, cfg: Any, settings: Any, contract: dict[str, Any], run_root: Path,
    arm: StrategyComparisonArm, arm_order: int, seed: int, seed_order: int,
    param_binding: dict[str, Any], baseline_dir: str | None,
    source_artifacts: dict[str, dict[str, Any]],
    comparison_start: str, comparison_end: str,
) -> dict[str, Any]:
    """Project one validated model/parameter binding into the replay worker payload."""
    primary = source_artifacts[str(arm.dl_id)]
    runtime_source_identities = _runtime_replay_source_identities(source_artifacts)
    score_overrides = {
        dl_id: {
            "score_path": str(artifacts["score"]),
            "manifest_path": (
                None if not artifacts.get("manifest") else str(artifacts["manifest"])
            ),
            "execution_start": str(artifacts.get("score_execution_start") or ""),
        }
        for dl_id, artifacts in source_artifacts.items()
    }
    unit = _unit_key(arm.arm_id, int(seed))
    pair_dir = run_root / "work" / "replay" / unit
    result_path = run_root / "work" / "results" / f"{unit}.json"
    replay_job = {
        "profile_id": settings.profile_id,
        "arm_id": arm.arm_id,
        "arm_order": int(arm_order),
        "seed": int(seed),
        "seed_order": int(seed_order),
        "params_path": str(param_binding["path"]),
        "strategy_param_sha256": str(param_binding["sha256"]),
        "strategy_param_manifest_sha256": str(param_binding["manifest_sha256"]),
        "param_evaluation_mode": str(param_binding["evaluation_mode"]),
        "comparison_start": comparison_start,
        "comparison_end": comparison_end,
        # The validated trade-only baseline is a metric dependency, not a
        # request to run the paired baseline again in this model worker.
        "baseline_dir": None,
        "baseline_trade_path": str(Path(baseline_dir).resolve() / "no_filter_trades.csv") if baseline_dir else None,
        "baseline_trade_sha256": (
            compute_file_sha256(Path(baseline_dir) / "no_filter_trades.csv")
            if baseline_dir else None
        ),
        "replay_active_only": True,
        "score_path": primary["score"],
        "score_manifest_path": primary.get("manifest"),
        "score_execution_start": primary["score_execution_start"],
        "score_overrides": score_overrides,
        "selected_epoch": primary["selected_epoch"],
        "fold_count": primary.get("fold_count"),
        "training_elapsed_sec": float(sum(
            float(artifacts.get("current_training_elapsed_sec", artifacts.get("training_elapsed_sec", 0.0)) or 0.0)
            for artifacts in source_artifacts.values()
        )),
        "model_sha256": primary.get("model_sha256"),
        "score_sha256": primary.get("score_sha256"),
        "runtime_source_identities": runtime_source_identities,
        "runtime_source_identity_sha256": canonical_json_sha256(runtime_source_identities),
        "model_prediction_metrics": dict(primary.get("model_prediction_metrics") or {}),
        "pair_dir": str(pair_dir),
        "result_path": str(result_path),
        "scientific_fingerprint": str(contract["fingerprint"]),
        "robustness_id": cfg.robustness_id,
        "keep_replay_details": cfg.keep_replay_details,
        "keep_attribution_source": cfg.keep_attribution_source,
        "attribution_dir": str(_attribution_unit_dir(run_root, arm.arm_id, int(seed))),
    }
    return replay_job


def _commit_robustness_scientific_result(
    *, cfg: Any, run_root: Path, contract: dict[str, Any],
    manifest: dict[str, Any], manifest_path: Path,
    seed_results_path: Path, seed_yearly_results_path: Path,
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    model_arms: tuple[StrategyComparisonArm, ...], seeds: tuple[int, ...],
    fixed_results: dict[str, Any], comparison_start: str, comparison_end: str,
    started_total: float,
) -> dict[str, Any]:
    """Validate seed evidence, commit COMPLETED, then publish its view pointer.

    A display-only Latest failure must never demote the committed science.
    """
    try:
        seed_frame = _load_seed_results(seed_results_path)
        _validate_seed_results_frame(
            seed_frame, stochastic_arms=stochastic_arms, seeds=seeds
        )
        _validate_seed_result_scientific_identities(seed_frame, contract=contract)
        expected = len(stochastic_arms) * len(seeds)
        if len(seed_frame) != expected:
            raise RuntimeError(
                f"multi-seed robustness結果不完整: expected={expected}, actual={len(seed_frame)}"
            )
        seed_yearly_frame = _load_seed_yearly_results(seed_yearly_results_path)
        _validate_seed_yearly_results_frame(
            seed_yearly_frame, stochastic_arms=stochastic_arms, seeds=seeds,
            expected_years=_comparison_years(comparison_start, comparison_end),
            require_complete_units=True,
        )
        attribution_index_path = None
        if cfg.keep_attribution_source:
            expected_attribution = len(model_arms) * len(seeds)
            ready_attribution = _attribution_ready_units(
                run_root,
                stochastic_arms=tuple(model_arms),
                seeds=seeds,
                fingerprint=str(contract["fingerprint"]),
            )
            if len(ready_attribution) != expected_attribution:
                raise RuntimeError(
                    f"compact attribution source不完整: expected={expected_attribution}, actual={len(ready_attribution)}"
                )
            attribution_index_path = _write_attribution_index_manifest(
                run_root,
                contract=contract,
                stochastic_arms=tuple(model_arms),
                seeds=seeds,
            )
        _write_scientific_observation_manifest(
            run_root,
            contract=contract,
            seed_frame=seed_frame,
            seed_yearly_frame=seed_yearly_frame,
            attribution_index_path=attribution_index_path,
        )
        summary = _robustness_summary(
            contract=contract, fixed_results=fixed_results, seed_frame=seed_frame,
            seed_yearly_frame=seed_yearly_frame, run_root=run_root,
        )
        summary["elapsed_sec"] = round(time.perf_counter() - started_total, 3)
        _write_json(run_root / SUMMARY_FILENAME, summary)
        report_text = render_multi_seed_robustness_report(summary, target="markdown")
        atomic_write_text(run_root / REPORT_FILENAME, report_text)
        manifest.update({
            "status": "COMPLETED",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": summary["elapsed_sec"],
            "durable_artifacts": _build_durable_result_artifacts(run_root),
            "completed_seed_strategy_observations": int(len(seed_frame)),
            "attribution_source_units": (len(model_arms) * len(seeds) if cfg.keep_attribution_source else 0),
            "attribution_source_manifest_path": (
                None if attribution_index_path is None else project_relative_display_path(attribution_index_path, project_root=PROJECT_ROOT)
            ),
            "summary_path": project_relative_display_path(run_root / SUMMARY_FILENAME, project_root=PROJECT_ROOT),
            "report_path": project_relative_display_path(run_root / REPORT_FILENAME, project_root=PROJECT_ROOT),
        })
        _write_json(manifest_path, manifest)
    except BaseException as exc:
        manifest.update({
            "status": "FAILED",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "failed_stage": "summary_or_report_finalization",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "resumable": True,
        })
        _write_json(manifest_path, manifest)
        print(
            styled_workflow_status("[FAILED]")
            + " Multiple-seed robustness彙總階段失敗；seed結果已保留，可由同一入口接續。"
            + f" manifest={project_relative_display_path(manifest_path, project_root=PROJECT_ROOT)}"
        )
        raise
    # COMPLETED was committed above. Publishing latest.json is presentation-only;
    # if it fails, leave the committed manifest intact and make the failure clear.
    try:
        _publish_completed_robustness_latest(
            run_root=run_root,
            latest_path=(PROJECT_ROOT / cfg.output_root / LATEST_FILENAME).resolve(),
            contract=contract,
            attribution_index_path=attribution_index_path,
        )
    except Exception as exc:
        raise RuntimeError(
            "Robustness科學結果已COMPLETED，但Latest指標更新失敗；"
            "保留既有結果；Latest指標仍需由正式發布流程處理"
        ) from exc
    return summary


def _prepare_strategy_only_baseline_units(
    *, cfg: Any, settings: Any, run_root: Path,
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    model_arms: tuple[StrategyComparisonArm, ...],
    strategy_only_arms: tuple[StrategyComparisonArm, ...],
    seeds: tuple[int, ...],
    benchmark_bindings: dict[tuple[str, int], dict[str, Any]],
    comparison_start: str, comparison_end: str,
    scientific_completed: set[tuple[str, int]],
    completed: set[tuple[str, int]],
    rows: list[dict[str, Any]], yearly_rows: list[dict[str, Any]],
    work_plan: RobustnessWorkPlan | None = None, contract: dict[str, Any] | None = None,
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int], str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Produce only missing scientific baselines; active-arm replay needs no pair context.

    The caller owns the scientific identity and mutable completed-unit sets.
    """
    seed_results_path = run_root / SEED_RESULTS_FILENAME
    seed_yearly_results_path = run_root / SEED_YEARLY_RESULTS_FILENAME
    # Durable per-seed scientific baselines are independent observations.
    # Missing disposable pair directories never authorize replay of old results.
    benchmark_baseline_dirs: dict[tuple[str, int], str] = {}
    stochastic_order = {arm.arm_id: index for index, arm in enumerate(stochastic_arms, start=1)}
    # Active-only does not replay DL-off for every model arm, but the canonical
    # exclusive-selection R metric needs one same-seed baseline trade set per
    # parameter/rule group. Reconstruct only MISSING transient contexts, never
    # invalidate an already-signed baseline scientific observation.
    pending_model_units = (
        set(work_plan.replay_units)
        if work_plan is not None
        else {(arm.arm_id, seed) for arm in model_arms for seed in seeds}
    )
    required_baseline_units = {
        (
            _resolve_same_seed_baseline_arm(
                settings=settings, strategy_only_arms=strategy_only_arms,
                model_arm=arm,
            ).arm_id,
            int(seed),
        )
        for arm in model_arms for seed in seeds
        if (arm.arm_id, int(seed)) in pending_model_units
    }

    strategy_only_actions: dict[tuple[str, int], str] = {}
    strategy_results_changed = False
    # Plan every independent replay first. The only possible upstream mutation
    # (canonical parameter publication) remains serial, before workers start.
    baseline_jobs: list[tuple[tuple[str, int], str, dict[str, Any]]] = []
    for seed_order, seed in enumerate(seeds, start=1):
        for arm in strategy_only_arms:
            unit_identity = (arm.arm_id, int(seed))
            binding = benchmark_bindings[unit_identity]
            output_dir = run_root / "work" / "benchmark_baselines" / _unit_key(arm.arm_id, int(seed))
            baseline_context_required = unit_identity in required_baseline_units
            baseline_context_available = (
                _strategy_only_baseline_context_available(
                    output_dir=output_dir, settings=settings, arm=arm, binding=binding,
                    comparison_start=comparison_start, comparison_end=comparison_end,
                )
                if baseline_context_required
                else False
            )
            action = _strategy_only_baseline_action(
                scientific_result_exists=unit_identity in scientific_completed,
                baseline_context_required=baseline_context_required,
                baseline_context_available=baseline_context_available,
            )
            strategy_only_actions[unit_identity] = action
            if action == "REUSE":
                if baseline_context_available and unit_identity in required_baseline_units:
                    benchmark_baseline_dirs[unit_identity] = str(output_dir.resolve())
                continue

            if not bool(binding.get("parameter_payload_ready", True)):
                refreshed = _ensure_benchmark_strategy_parameter_binding(
                    settings=settings,
                    robustness=cfg,
                    binding=_benchmark_param_binding(
                        settings=settings,
                        robustness=cfg,
                        arm=arm,
                        seed=int(seed),
                    ),
                    seed=int(seed),
                    comparison_start=str(comparison_start),
                    comparison_end=str(comparison_end),
                )
                if _normalized_hash_value(refreshed.get("sha256")) != _normalized_hash_value(
                    binding.get("sha256")
                ):
                    raise RuntimeError(
                        "registered robustness result的strategy-param scientific identity"
                        "與current canonical producer重建結果不一致；請重新執行plan以建立新scientific run: "
                        f"{arm.arm_id}/seed={seed}"
                    )
                benchmark_bindings[unit_identity] = refreshed
                binding = refreshed

            # Rebuilding transient trades for an already-signed baseline is
            # not permission to re-execute or overwrite that scientific result.
            if work_plan is not None and action == "RUN_SCIENTIFIC":
                work_plan.require_replay(unit_identity)
            baseline_jobs.append((unit_identity, action, {
                "profile_id": str(settings.profile_id),
                "arm_id": str(arm.arm_id),
                "seed": int(seed),
                "seed_order": int(seed_order),
                "arm_order": int(stochastic_order[arm.arm_id]),
                "params_path": str(binding["path"]),
                "comparison_start": str(comparison_start),
                "comparison_end": str(comparison_end),
                "output_dir": str(output_dir.resolve()),
                "strategy_param_sha256": str(binding["sha256"]),
                "strategy_param_manifest_sha256": str(binding["manifest_sha256"]),
                "param_evaluation_mode": str(binding["evaluation_mode"]),
            }))

    workers = max(1, int(cfg.cpu_replay_workers))
    pool = (
        ProcessPoolExecutor(max_workers=min(workers, len(baseline_jobs)), mp_context=get_context("spawn"))
        if workers > 1 and len(baseline_jobs) > 1 else None
    )
    try:
        if pool is not None:
            print(
                styled_workflow_status("[BASELINE REPLAY PARALLEL]")
                + f" workers={min(workers, len(baseline_jobs))} | units={len(baseline_jobs)}"
            )
            future_units = {
                pool.submit(_run_strategy_only_baseline_job, job): unit_identity
                for unit_identity, _action, job in baseline_jobs
            }
            completed_results: dict[tuple[str, int], dict[str, Any]] = {}
            for future in as_completed(future_units):
                completed_results[future_units[future]] = future.result()
            results = (completed_results[unit_identity] for unit_identity, _, _ in baseline_jobs)
        else:
            # Preserve the established direct-call behavior for single-worker
            # runs and tests that inject a validated settings snapshot.
            results = (
                _run_strategy_only_benchmark_unit(
                    settings=settings, arm=settings.arms[str(job["arm_id"])],
                    seed=int(job["seed"]), seed_order=int(job["seed_order"]),
                    arm_order=int(job["arm_order"]),
                    params_path=Path(str(job["params_path"])),
                    comparison_start=str(job["comparison_start"]),
                    comparison_end=str(job["comparison_end"]),
                    output_dir=Path(str(job["output_dir"])),
                    strategy_param_sha256=str(job["strategy_param_sha256"]),
                    strategy_param_manifest_sha256=str(job["strategy_param_manifest_sha256"]),
                    param_evaluation_mode=str(job["param_evaluation_mode"]),
                )
                for _, _, job in baseline_jobs
            )
        # Preserve original seed/arm ordering and single-writer scientific
        # checkpoints regardless of the order in which child processes finish.
        for (unit_identity, action, job), result in zip(baseline_jobs, results, strict=True):
            benchmark_baseline_dirs[unit_identity] = str(Path(job["output_dir"]).resolve())
            if action == "REBUILD_CONTEXT":
                # Verified old seed results remain authoritative. A re-created
                # baseline must agree with them before its trades can be used
                # to calculate any model's selection R.
                signed_rows = [row for row in rows if (
                    str(row.get("arm_id")), int(row.get("seed"))
                ) == unit_identity]
                if len(signed_rows) != 1:
                    raise RuntimeError("baseline context缺少唯一的已簽章same-seed scientific result")
                signed_yearly = pd.DataFrame([
                    row for row in yearly_rows if (
                        str(row.get("arm_id")), int(row.get("seed"))
                    ) == unit_identity
                ])
                _validate_rebuilt_observation(
                    existing_row=signed_rows[0], rebuilt=result,
                    existing_yearly=signed_yearly,
                )
                continue
            rows = [
                row for row in rows
                if (str(row.get("arm_id")), int(row.get("seed"))) != unit_identity
            ]
            rows.append(_result_row(result))
            yearly_rows = [
                row for row in yearly_rows
                if (str(row.get("arm_id")), int(row.get("seed"))) != unit_identity
            ]
            yearly_rows.extend(result["yearly"])
            if contract is not None:
                _publish_unit_observation(
                    cfg=cfg, contract=contract, run_root=run_root,
                    row=_result_row(result), yearly=list(result["yearly"]),
                )
            scientific_completed.add(unit_identity)
            completed.add(unit_identity)
            strategy_results_changed = True
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if strategy_results_changed:
        seed_frame_checkpoint = pd.DataFrame(rows)
        yearly_frame_checkpoint = pd.DataFrame(yearly_rows)
        if not seed_frame_checkpoint.empty:
            _write_seed_results(seed_results_path, seed_frame_checkpoint)
        if not yearly_frame_checkpoint.empty:
            _write_seed_yearly_results(seed_yearly_results_path, yearly_frame_checkpoint)

    return benchmark_baseline_dirs, strategy_only_actions, rows, yearly_rows


def _transient_work_scopes(*, keep_scores: bool, keep_replay_details: bool,
                           selection_score_tree: bool) -> set[str]:
    """Single retention policy for producer cleanup and the standalone cleaner."""
    scopes = {"results", "baselines"}
    if not keep_replay_details:
        scopes.add("replay")
    if selection_score_tree or not keep_scores:
        scopes.add("training")
        if not keep_replay_details:
            scopes.add("benchmark_baselines")
    return scopes


def completed_robustness_cleanup_scopes(run_root: Path) -> set[str]:
    """Read-only deletion proof; preserve dependencies of historical REUSE."""
    result = _validate_completed_run(run_root, backfill_integrity=False)
    if result is None:
        return set()
    contract = result["contract"]
    retention = dict(contract.get("retention") or {})
    model_ids = set(contract.get("model_seed_sensitive_arm_ids") or ())
    selection_score_tree = False
    for arm in contract.get("stochastic_arms") or ():
        if arm.get("arm_id") not in model_ids:
            continue
        for source in arm.get("runtime_dl_sources") or ():
            if not isinstance(source, dict):
                raise ValueError("Robustness 模型來源紀錄格式不完整，保留工作檔")
            if source.get("dl_id") == arm.get("dl_id") and source.get("score_source") == "selection_point_in_time":
                selection_score_tree = True
    scopes = _transient_work_scopes(
        keep_scores=retention.get("keep_scores") is not False,
        keep_replay_details=retention.get("keep_replay_details") is not False,
        selection_score_tree=selection_score_tree,
    )
    # Exact-run REUSE can upgrade old reports from the fixed baseline without
    # replaying strategies. COMPLETED alone does not make that source disposable.
    if not result["summary"].get("benchmark_yearly"):
        scopes.discard("baselines")
    # Historical provenance may reference a work file. Keep its entire scope;
    # do not erase a currently valid receipt's backing bytes based on its name.
    attribution = _attribution_source_root(run_root)
    if attribution.exists():
        for marker in attribution.rglob(MANIFEST_FILENAME):
            payload = _read_json(marker)
            records = payload.get("files", {})
            if not isinstance(records, dict):
                raise ValueError("Robustness 來源證據格式不完整，保留工作檔")
            for record in records.values():
                if not isinstance(record, dict) or not isinstance(record.get("path"), str) or not record["path"]:
                    raise ValueError("Robustness 來源路徑不完整，保留工作檔")
                source = (PROJECT_ROOT / record["path"]).resolve()
                if source.is_relative_to(run_root / "work"):
                    scopes.discard(source.relative_to(run_root / "work").parts[0])
    return scopes


def _cleanup_completed_robustness_transients(
    *, cfg: Any, settings: Any, run_root: Path, model_root: Path,
    model_arms: tuple[StrategyComparisonArm, ...],
    training_cleanup_targets: list[dict[str, Any]],
) -> None:
    """Remove only transient training/replay products after all replay work is committed."""
    # 同一DL source/seed可fan-out多個selector replay；必須等所有replay完成後才清除
    # 共用的isolated model/score，避免第一個arm完成就刪掉第二個arm仍需讀取的工件。
    for target in training_cleanup_targets:
        _cleanup_unit_artifacts(
            model_dir=target["model_dir"],
            research_dir=target["research_dir"],
            keep_checkpoints=cfg.keep_checkpoints,
            keep_scores=cfg.keep_scores,
            score_source=target["score_source"],
        )

    selection_score_tree = any(
        str(settings.dl_sources[str(arm.dl_id)].score_source) == "selection_point_in_time"
        for arm in model_arms
    )
    for scope in _transient_work_scopes(
        keep_scores=cfg.keep_scores, keep_replay_details=cfg.keep_replay_details,
        selection_score_tree=selection_score_tree,
    ):
        shutil.rmtree(run_root / "work" / scope, ignore_errors=True)
    if not cfg.keep_checkpoints and (not selection_score_tree or not cfg.keep_scores):
        shutil.rmtree(model_root, ignore_errors=True)
    if not cfg.keep_replay_details and (selection_score_tree or not cfg.keep_scores):
        shutil.rmtree(run_root / "work", ignore_errors=True)


def _display_completed_robustness_result(
    *, cfg: Any, summary: dict[str, Any], run_root: Path,
    progress: InlineProgress,
) -> None:
    """Show the committed canonical report and durable evidence paths."""
    if progress.inline:
        progress.finish()
    _print_report_tables(summary)
    print(f"\n總耗時：{format_elapsed(summary['elapsed_sec'])}")
    cleanup_tag = styled_workflow_status("暫存清理")
    print(
        f"{cleanup_tag}：checkpoints={'保留' if cfg.keep_checkpoints else '已清除'}｜"
        f"scores={'保留' if cfg.keep_scores else '已清除'}｜"
        f"replay details={'保留' if cfg.keep_replay_details else '已清除'}"
        + ("｜fitting-identity checkpoint cache=保留" if cfg.checkpoint_cache_root else "")
    )
    print("永久工件：")
    permanent_paths = [
        run_root / MANIFEST_FILENAME,
        _scientific_observation_manifest_path(run_root),
        run_root / SEED_RESULTS_FILENAME,
        run_root / SEED_YEARLY_RESULTS_FILENAME,
    ]
    if cfg.keep_attribution_source:
        permanent_paths.append(_attribution_source_root(run_root) / MANIFEST_FILENAME)
    permanent_paths.extend([run_root / SUMMARY_FILENAME, run_root / REPORT_FILENAME])
    for path in permanent_paths:
        print("- " + project_relative_display_path(path, project_root=PROJECT_ROOT))


def _execute_robustness_under_lock(
    *, cfg, settings, status: dict[str, Any], contract: dict[str, Any],
    fixed_arms: tuple[StrategyComparisonArm, ...],
    stochastic_arms: tuple[StrategyComparisonArm, ...],
    model_arms: tuple[StrategyComparisonArm, ...],
    strategy_only_arms: tuple[StrategyComparisonArm, ...],
    registered_scientific_reuse: dict[tuple[str, int], dict[str, Any]],
    benchmark_bindings: dict[tuple[str, int], dict[str, Any]],
    comparison_start: str, comparison_end: str,
    work_plan: RobustnessWorkPlan | None = None,
    planned_model_artifacts: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mutate one exact robustness run only while the caller holds both locks."""
    run_root = _run_root(contract)
    model_root = _model_work_root(contract)
    run_root.mkdir(parents=True, exist_ok=True)
    completed_summary = _reuse_completed_robustness_run(
        cfg=cfg, settings=settings, run_root=run_root, contract=contract,
        status=status, fixed_arms=fixed_arms,
    )
    if completed_summary is not None:
        return completed_summary
    # Even with REUSE disabled, the same scientific fingerprint cannot overwrite
    # an existing COMPLETED result or a foreign/malformed historical manifest.
    # Disabling REUSE is not authorization to rewrite durable science.
    _check_resumable_robustness_manifest(run_root, contract=contract)
    model_root.mkdir(parents=True, exist_ok=True)
    manifest_path = run_root / MANIFEST_FILENAME
    seed_results_path = run_root / SEED_RESULTS_FILENAME
    seed_yearly_results_path = run_root / SEED_YEARLY_RESULTS_FILENAME
    registered_reuse_provenance = _materialize_registered_strategy_only_scientific_reuse(
        run_root=run_root,
        contract=contract,
        stochastic_arms=tuple(stochastic_arms),
        reusable=registered_scientific_reuse,
    )
    manifest = {
        "schema_version": ROBUSTNESS_SCHEMA_VERSION,
        "status": "RUNNING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract": contract,
        "comparison_period": {"start": comparison_start, "end": comparison_end},
        "seed_results_path": project_relative_display_path(seed_results_path, project_root=PROJECT_ROOT),
        "seed_yearly_results_path": project_relative_display_path(
            seed_yearly_results_path, project_root=PROJECT_ROOT
        ),
        "registered_scientific_reuse": registered_reuse_provenance,
    }
    _write_json(manifest_path, manifest)

    started_total = time.perf_counter()
    seeds = tuple(int(value) for value in contract["resolved_seeds"])
    try:
        existing, existing_yearly, scientific_unit_states = (
            _resolve_existing_scientific_unit_states(
                run_root=run_root,
                contract=contract,
                stochastic_arms=tuple(stochastic_arms),
                reuse_completed=bool(cfg.reuse_completed),
            )
        )
        fixed_results = _run_fixed_baselines(
            settings=settings, status=status, run_root=run_root, fixed_arms=fixed_arms
        )
    except BaseException as exc:
        manifest.update({
            "status": "FAILED",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "failed_stage": "resume_preflight_or_fixed_baseline",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "resumable": True,
        })
        _write_json(manifest_path, manifest)
        print(
            styled_workflow_status("[FAILED]")
            + " Multiple-seed robustness前置回放階段已停止；可由同一入口接續。"
            + f" manifest={project_relative_display_path(manifest_path, project_root=PROJECT_ROOT)}"
        )
        raise
    scientific_completed = {
        unit
        for unit, state in scientific_unit_states.items()
        if str(state.get("action") or "") == RESULT_ACTION_REUSE
    }
    if work_plan is None:
        work_plan = RobustnessWorkPlan.build(
            fingerprint=str(contract["fingerprint"]),
            units=((arm.arm_id, seed) for arm in stochastic_arms for seed in seeds),
            reuse_units=scientific_completed,
            dependencies={arm.arm_id: resolve_arm_runtime_dl_source_ids(settings, arm)
                          if arm.dl_enabled else () for arm in stochastic_arms},
        )
    work_plan.verify_completed(scientific_completed)
    model_arm_ids = {arm.arm_id for arm in model_arms}
    strategy_only_completed = {unit for unit in scientific_completed if unit[0] not in model_arm_ids}
    attribution_ready = (
        _attribution_ready_units(
            run_root,
            stochastic_arms=tuple(model_arms),
            seeds=seeds,
            fingerprint=str(contract["fingerprint"]),
        )
        if cfg.keep_attribution_source
        else {unit for unit in scientific_completed if unit[0] in model_arm_ids}
    )
    completed = set(strategy_only_completed | (scientific_completed & attribution_ready))
    work_plan.verify_completed(completed)
    rows = (
        [row for row in existing.to_dict("records") if (str(row.get("arm_id")), int(row.get("seed"))) in scientific_completed]
        if not existing.empty and cfg.reuse_completed else []
    )
    yearly_rows = (
        [row for row in existing_yearly.to_dict("records") if (str(row.get("arm_id")), int(row.get("seed"))) in scientific_completed]
        if cfg.reuse_completed and not existing_yearly.empty else []
    )
    existing_by_unit = {
        (str(row.get("arm_id")), int(row.get("seed"))): dict(row)
        for row in rows
    }

    benchmark_baseline_dirs, strategy_only_actions, rows, yearly_rows = (
        _prepare_strategy_only_baseline_units(
            cfg=cfg, settings=settings, run_root=run_root,
            stochastic_arms=stochastic_arms, model_arms=model_arms,
            strategy_only_arms=strategy_only_arms, seeds=seeds,
            benchmark_bindings=benchmark_bindings,
            comparison_start=comparison_start, comparison_end=comparison_end,
            scientific_completed=scientific_completed, completed=completed,
            rows=rows, yearly_rows=yearly_rows, work_plan=work_plan, contract=contract,
        )
    )

    total_units = len(stochastic_arms) * len(seeds)
    training_sources = _training_source_groups(stochastic_arms, settings=settings)
    training_unit_count = len(training_sources) * len(seeds)
    done_units = len(completed)
    print("\n" + render_title("Multiple-seed robustness 執行"))
    print(
        f"Seeds={len(seeds)} | stochastic arms={len(stochastic_arms)} | replay units={total_units} | "
        f"unique DL sources={len(training_sources)} | model source units={training_unit_count}"
    )
    print(f"GPU train workers={cfg.gpu_train_workers} | CPU replay workers={cfg.cpu_replay_workers}")
    if cfg.keep_attribution_source:
        expected_model_units = {
            (arm.arm_id, int(seed)) for arm in model_arms for seed in seeds
        }
        completed_model_units = scientific_completed & expected_model_units
        pending_observations = expected_model_units - scientific_completed
        missing_attr = completed_model_units - attribution_ready
        print(
            f"Compact attribution source={len(attribution_ready)}/{len(expected_model_units)} ready"
            + (f" | scientific observation pending={len(pending_observations)}" if pending_observations else "")
            + (f" | attribution rebuild={len(missing_attr)}" if missing_attr else "")
        )
    color_enabled = console_color_enabled()
    progress = InlineProgress()
    training_progress = FixedProgressBlock()
    min_ref_arm = str(dict(dict(contract.get("romd_reference_baselines") or {}).get("min") or {}).get("arm_id") or "")

    def print_event(text: str) -> None:
        training_progress.clear()
        progress.print_line(text)

    def progress_update(text: str) -> None:
        if training_futures:
            print_event(text)
            return
        training_progress.clear()
        if cfg.console_mode == "verbose":
            progress.print_line(text)
            return
        progress.update(text)

    current_training: dict[str, Any] | None = None
    active_trainers: dict[str, subprocess.Popen] = {}
    active_trainers_lock = Lock()
    # CPU-heavy portfolio Replay must use independent processes: Python threads
    # otherwise serialize the Python hot path under the GIL. Each job writes to
    # its already isolated arm/seed work directory; the coordinator alone commits
    # aggregate rows, manifests and reports. Windows spawn is required explicitly.
    replay_executor = (
        ProcessPoolExecutor(
            max_workers=int(cfg.cpu_replay_workers),
            mp_context=get_context("spawn"),
        )
        if int(cfg.cpu_replay_workers) > 1
        else ThreadPoolExecutor(max_workers=1, thread_name_prefix="strategy-replay")
    )
    training_executor = ThreadPoolExecutor(
        max_workers=int(cfg.gpu_train_workers),
        thread_name_prefix="strategy-gpu-train",
    )
    replay_futures: dict[Future, dict[str, Any]] = {}
    training_futures: dict[Future, dict[str, Any]] = {}
    ready_replays: deque[tuple[dict[str, Any], dict[str, Any]]] = deque()
    pending_trainings = _training_units(
        seeds=seeds,
        stochastic_arms=stochastic_arms,
        settings=settings,
        completed=completed,
        model_root=model_root,
        run_root=run_root,
        comparison_start=comparison_start,
        comparison_end=comparison_end,
        reuse_completed=cfg.reuse_completed,
        benchmark_id=cfg.benchmark_id,
        checkpoint_cache_root=cfg.checkpoint_cache_root,
        contract=contract,
    )
    training_cleanup_targets = []
    trained_artifacts: dict[tuple[str, int], dict[str, Any]] = {}
    remaining_trainings = deque()
    for meta in pending_trainings:
        source_unit = (str(meta["dl_id"]), int(meta["seed"]))
        work_plan.require_source(source_unit)
        artifacts = dict((planned_model_artifacts or {}).get(source_unit) or {})
        if not artifacts:
            meta["trainer_registry"] = active_trainers
            meta["trainer_registry_lock"] = active_trainers_lock
            meta["trainer_key"] = _unit_key(str(meta["dl_id"]), int(meta["seed"]))
            remaining_trainings.append(meta)
            # Retention belongs to the canonical Model Robustness owner. Only
            # the Strategy-specific transient namespace is governed by [5]'s
            # keep_scores/keep_checkpoints cleanup flags.
            training_cleanup_targets.append({
                "model_dir": Path(str(meta.get("transient_model_dir") or meta["model_dir"])),
                "research_dir": Path(str(meta.get("transient_research_dir") or meta["research_dir"])),
                "score_source": str(settings.dl_sources[str(meta["dl_id"])].score_source),
            })
            continue
        work_plan.require_source_identity(source_unit, _runtime_replay_source_identities(
            {source_unit[0]: artifacts})[source_unit[0]])
        artifacts["current_training_elapsed_sec"] = 0.0
        artifacts["model_prediction_metrics"] = _model_prediction_metrics_from_training_artifacts(artifacts)
        trained_artifacts[source_unit] = artifacts
    pending_trainings = remaining_trainings
    queued_replay_units: set[tuple[str, int]] = set()

    displayed_done_units = 0
    for seed_order, seed in enumerate(seeds, start=1):
        for arm_order, arm in enumerate(stochastic_arms, start=1):
            unit_key = (arm.arm_id, int(seed))
            strategy_action = strategy_only_actions.get(unit_key)
            if unit_key in completed:
                displayed_done_units += 1
            if strategy_action == "RUN_SCIENTIFIC":
                print_event(
                    "[" + styled_workflow_status("DONE") + f" {displayed_done_units}/{total_units}]"
                    + f" seed {seed_order}/{len(seeds)} | 對象 {arm_order}/{len(stochastic_arms)} {arm.name}"
                )
            elif strategy_action == "REBUILD_CONTEXT":
                print_event(
                    styled_workflow_status("[BASELINE CONTEXT REBUILD]")
                    + f" seed {seed_order}/{len(seeds)} | 對象 {arm_order}/{len(stochastic_arms)} {arm.name} | scientific result reuse"
                )
            elif unit_key in completed:
                print_event(
                    "[" + styled_workflow_status("REUSE") + f" {displayed_done_units}/{total_units}]"
                    + f" seed {seed_order}/{len(seeds)} | 對象 {arm_order}/{len(stochastic_arms)} {arm.name}"
                )
            elif unit_key in scientific_completed:
                print_event(
                    styled_workflow_status("[REBUILD ATTRIBUTION]")
                    + f" seed {seed_order}/{len(seeds)} | 對象 {arm_order}/{len(stochastic_arms)} {arm.name} | scientific result reuse"
                )

    def current_training_snapshot() -> dict[str, Any] | None:
        if not training_futures:
            return None
        meta = next(iter(training_futures.values()))
        return {
            "dl_id": str(meta["dl_id"]),
            "name": meta["arm"].name,
            "seed": int(meta["seed"]),
            "seed_order": int(meta["seed_order"]),
            "source_order": int(meta["source_order"]),
            "source_count": int(meta["source_count"]),
            "replay_arm_ids": [arm.arm_id for _arm_order, arm in meta["replay_arms"]],
            "state": "TRAINING",
        }

    def write_progress_manifest() -> None:
        nonlocal manifest, current_training
        current_training = current_training_snapshot()
        manifest = _manifest_progress_payload(
            manifest=manifest,
            completed=completed,
            total_units=total_units,
            current_training=current_training,
            futures=replay_futures,
            training_futures=training_futures,
        )
        _write_json(manifest_path, manifest)

    write_progress_manifest()

    def harvest_replays() -> None:
        nonlocal done_units, rows, yearly_rows
        finished = [future for future in replay_futures if future.done()]
        for future in finished:
            meta = replay_futures.pop(future)
            result = future.result()
            unit_identity = (str(result["arm_id"]), int(result["seed"]))
            if unit_identity in scientific_completed:
                existing_row = existing_by_unit.get(unit_identity)
                if existing_row is None:
                    raise RuntimeError("attribution rebuild找不到既有scientific observation")
                unit_yearly = existing_yearly[
                    (existing_yearly["arm_id"].astype(str) == unit_identity[0])
                    & (existing_yearly["seed"].astype(int) == unit_identity[1])
                ] if not existing_yearly.empty else pd.DataFrame()
                _validate_rebuilt_observation(
                    existing_row=existing_row,
                    rebuilt=result,
                    existing_yearly=unit_yearly,
                )
                if cfg.keep_attribution_source:
                    _mark_attribution_unit_verified(
                        run_root,
                        arm_id=unit_identity[0],
                        seed=unit_identity[1],
                        expected_fingerprint=str(contract["fingerprint"]),
                        source="existing_scientific_observation_rebuild",
                    )
            else:
                rows = [
                    row for row in rows
                    if not (
                        str(row.get("arm_id")) == str(result["arm_id"])
                        and int(row.get("seed")) == int(result["seed"])
                    )
                ]
                rows.append(_result_row(result))
                _write_seed_results(seed_results_path, pd.DataFrame(rows))
                yearly_rows = [
                    row for row in yearly_rows
                    if not (
                        str(row.get("arm_id")) == str(result["arm_id"])
                        and int(row.get("seed")) == int(result["seed"])
                    )
                ]
                yearly_rows.extend(list(result.get("yearly") or []))
                _write_seed_yearly_results(seed_yearly_results_path, pd.DataFrame(yearly_rows))
                scientific_completed.add(unit_identity)
                existing_by_unit[unit_identity] = _result_row(result)
                if cfg.keep_attribution_source:
                    _mark_attribution_unit_verified(
                        run_root,
                        arm_id=unit_identity[0],
                        seed=unit_identity[1],
                        expected_fingerprint=str(contract["fingerprint"]),
                        source="new_scientific_observation",
                    )
            _publish_unit_observation(
                cfg=cfg, contract=contract, run_root=run_root,
                row=_result_row(result), yearly=list(result.get("yearly") or []),
                attribution=(
                    _read_attribution_unit_manifest(run_root, arm_id=unit_identity[0], seed=unit_identity[1],
                                                    expected_fingerprint=str(contract["fingerprint"]))
                    if cfg.keep_attribution_source else None
                ),
            )
            completed.add(unit_identity)
            done_units = len(completed)
            romd = float(result.get("return_over_max_drawdown"))
            min_row = next((
                row for row in rows
                if str(row.get("arm_id")) == min_ref_arm and int(row.get("seed")) == int(result["seed"])
            ), None)
            delta_min = None if min_row is None else romd - float(min_row.get("return_over_max_drawdown"))
            done_tag = "[" + styled_workflow_status("DONE") + f" {done_units}/{total_units}]"
            delta_text = (
                "ΔMin=N/A"
                if delta_min is None else terminal_signal(
                    f"ΔMin={delta_min:+.2f}",
                    signal_for_delta(delta_min, preference="higher"),
                    enabled=color_enabled,
                )
            )
            print_event(
                f"{done_tag} seed {meta['seed_order']}/{len(seeds)} | "
                f"對象 {meta['arm_order']}/{len(stochastic_arms)} {meta['name']} | "
                f"RoMD={romd:.2f} | {delta_text} | "
                f"train={format_elapsed(result.get('training_elapsed_sec', 0))} | "
                f"replay={format_elapsed(result.get('replay_elapsed_sec', 0))} | "
                f"total={format_elapsed(time.perf_counter()-started_total)}"
            )
        if finished:
            write_progress_manifest()

    def submit_ready_replays() -> None:
        while ready_replays and len(replay_futures) < int(cfg.cpu_replay_workers):
            replay_job, meta = ready_replays.popleft()
            meta["submitted_at"] = time.perf_counter()
            work_plan.require_replay((str(replay_job["arm_id"]), int(replay_job["seed"])))
            future = replay_executor.submit(_replay_one_unit, replay_job)
            replay_futures[future] = meta
            progress_update(
                paint("[REPLAY QUEUED]", "cyan", enabled=color_enabled, bold=True)
                + f" seed {meta['seed_order']}/{len(seeds)} | "
                f"對象 {meta['arm_order']}/{len(stochastic_arms)} {meta['name']} "
                + f"| CPU running={len(replay_futures)}/{cfg.cpu_replay_workers}"
            )
        if ready_replays or replay_futures:
            write_progress_manifest()

    def queue_replay_if_ready(
        *,
        arm_order: int,
        arm: StrategyComparisonArm,
        seed: int,
        seed_order: int,
    ) -> None:
        unit_identity = (arm.arm_id, int(seed))
        if unit_identity in completed or unit_identity in queued_replay_units:
            return
        required_dl_ids = resolve_arm_runtime_dl_source_ids(settings, arm)
        source_keys = tuple((dl_id, int(seed)) for dl_id in required_dl_ids)
        if any(key not in trained_artifacts for key in source_keys):
            return
        work_plan.require_replay(unit_identity)
        baseline_arm = _resolve_same_seed_baseline_arm(
            settings=settings, strategy_only_arms=strategy_only_arms,
            model_arm=arm,
        )
        baseline_dir = benchmark_baseline_dirs.get((baseline_arm.arm_id, int(seed)))
        if not baseline_dir:
            raise RuntimeError(
                f"Robustness缺少same-seed baseline context: {arm.arm_id}/seed={seed}"
            )
        source_artifacts = {
            dl_id: dict(trained_artifacts[(dl_id, int(seed))])
            for dl_id in required_dl_ids
        }
        replay_job = _build_robustness_replay_job(
            cfg=cfg, settings=settings, contract=contract, run_root=run_root,
            arm=arm, arm_order=arm_order, seed=seed, seed_order=seed_order,
            param_binding=benchmark_bindings[unit_identity],
            baseline_dir=baseline_dir, source_artifacts=source_artifacts,
            comparison_start=comparison_start, comparison_end=comparison_end,
        )
        ready_replays.append((
            replay_job,
            {
                "arm_id": arm.arm_id,
                "name": arm.name,
                "seed": int(seed),
                "seed_order": int(seed_order),
                "arm_order": int(arm_order),
            },
        ))
        queued_replay_units.add(unit_identity)

    def harvest_trainings() -> None:
        finished = [future for future in training_futures if future.done()]
        for future in finished:
            meta = training_futures.pop(future)
            trained = future.result()
            artifacts = dict(trained["artifacts"])
            source_unit = (str(meta["dl_id"]), int(meta["seed"]))
            work_plan.require_source_identity(source_unit, _runtime_replay_source_identities(
                {source_unit[0]: artifacts})[source_unit[0]])
            trained_artifacts[source_unit] = artifacts
            fold_reuse = dict(artifacts.get("fold_reuse_summary") or {})
            built_folds = int(fold_reuse.get("built", 0) or 0)
            if trained["reused"]:
                tag = (
                    "[MODEL ROBUSTNESS REUSE]"
                    if artifacts.get("model_artifact_origin") == "model_research_rolling_robustness"
                    else "[TRAIN ARTIFACT REUSE]"
                )
            elif fold_reuse and built_folds == 0:
                tag = "[PIT RECOVER]"
            else:
                tag = "[TRAIN DONE]"
            fold_note = ""
            if fold_reuse and not trained["reused"]:
                fold_note = (
                    " | folds="
                    f"reuse:{int(fold_reuse.get('exact_reuse', 0) or 0)}"
                    f"/rescore:{int(fold_reuse.get('local_checkpoint_rescore', 0) or 0)}"
                    f"/fitting-cache:{int(fold_reuse.get('fitting_identity_checkpoint_reuse', 0) or 0)}"
                    f"/migrate:{int(fold_reuse.get('legacy_migration', 0) or 0)}"
                    f"/built:{built_folds}"
                )
            print_event(
                styled_workflow_status(tag)
                + f" seed {meta['seed_order']}/{len(seeds)} | "
                f"模型來源 {meta['source_order']}/{meta['source_count']} {meta['dl_id']} "
                + f"| replay targets={len(meta['replay_arms'])} "
                + f"| epoch={artifacts['selected_epoch']} "
                + f"| elapsed={format_elapsed(trained['wall_elapsed_sec'])}"
                + fold_note
                            )
            for arm_order, arm in meta["replay_arms"]:
                queue_replay_if_ready(
                    arm_order=int(arm_order),
                    arm=arm,
                    seed=int(meta["seed"]),
                    seed_order=int(meta["seed_order"]),
                )
        if finished:
            write_progress_manifest()

    def render_training_progress(now: float) -> None:
        if not training_futures:
            training_progress.clear()
            return
        active_metas = sorted(
            training_futures.values(),
            key=lambda item: (int(item["seed_order"]), int(item["source_order"])),
        )
        lines: list[str] = []
        for worker_index, meta in enumerate(active_metas, start=1):
            log_path = Path(str(meta["research_dir"])).resolve() / "train.log"
            unit_text = render_training_unit_progress(
                unit_id=str(meta["dl_id"]),
                source_index=int(meta["source_order"]),
                source_count=int(meta["source_count"]),
                elapsed_seconds=now - float(meta["submitted_at"]),
                pit_progress=read_trainer_pit_progress(log_path),
                epoch_progress=read_trainer_epoch_progress(log_path),
            )
            action = str(meta.get("display_action_tag") or "[TRAIN]")
            lines.append(
                paint(action, "cyan", enabled=color_enabled, bold=True)
                + f" worker {worker_index}/{cfg.gpu_train_workers}"
                + f" | seed {int(meta['seed_order'])}/{len(seeds)} ({int(meta['seed'])})"
                + " | "
                + unit_text
            )
        training_progress.update(lines)

    def submit_trainings() -> None:
        while pending_trainings and len(training_futures) < int(cfg.gpu_train_workers):
            meta = _pop_next_training_unit(pending_trainings, training_futures)
            meta["submitted_at"] = time.perf_counter()
            future = training_executor.submit(_train_one_unit, meta)
            training_futures[future] = meta
            # Fold state is owned by the canonical trainer log and parsed by
            # core.training_progress for both single- and multi-seed callers.
            meta["display_action_tag"] = "[TRAIN]"
        if training_futures:
            write_progress_manifest()
            render_training_progress(time.perf_counter())

    for seed_order, seed in enumerate(seeds, start=1):
        for arm_order, arm in enumerate(stochastic_arms, start=1):
            if arm.dl_enabled and (arm.arm_id, seed) in work_plan.replay_units:
                queue_replay_if_ready(arm_order=arm_order, arm=arm, seed=seed, seed_order=seed_order)
    if trained_artifacts:
        print_event(styled_workflow_status("[MODEL SCORE REUSE]")
                    + f" sources={len(trained_artifacts)} | current FIT=0 | pending replay only")

    next_print = time.perf_counter() + float(cfg.progress_interval_seconds)
    try:
        submit_trainings()
        while pending_trainings or training_futures or ready_replays or replay_futures:
            harvest_replays()
            harvest_trainings()
            submit_ready_replays()
            submit_trainings()
            now = time.perf_counter()
            if now >= next_print and (training_futures or replay_futures or ready_replays):
                if training_futures:
                    render_training_progress(now)
                else:
                    progress_update(
                        paint("[REPLAY PROGRESS]", "cyan", enabled=color_enabled, bold=True)
                        + f" CPU replay={len(replay_futures)}/{cfg.cpu_replay_workers}"
                        + f" | queued={len(ready_replays)}"
                        + f" | completed={done_units}/{total_units}"
                        + f" | total={format_elapsed(now-started_total)}"
                    )
                next_print = now + float(cfg.progress_interval_seconds)
            if pending_trainings or training_futures or ready_replays or replay_futures:
                # Wake promptly on a finished unit instead of waiting for the
                # full polling interval after every short replay.  The timeout
                # still bounds progress refresh latency for long-running FITs.
                outstanding = tuple(training_futures) + tuple(replay_futures)
                if outstanding:
                    wait(outstanding, timeout=0.25, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(0.01)
        harvest_replays()
        training_progress.clear()
    except BaseException as exc:
        terminate_registered_training_processes(active_trainers, active_trainers_lock)
        write_progress_manifest()
        manifest.update({
            "status": "FAILED",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "failed_stage": "isolated_training_or_strategy_replay",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "resumable": True,
        })
        _write_json(manifest_path, manifest)
        print_event(
            styled_workflow_status("[FAILED]")
            + " Multiple-seed robustness已停止；可修正後由同一入口接續。"
            + f" manifest={project_relative_display_path(manifest_path, project_root=PROJECT_ROOT)}"
        )
        raise
    finally:
        training_executor.shutdown(wait=True, cancel_futures=True)
        replay_executor.shutdown(wait=True, cancel_futures=False)

    # Preserve durable evidence before deleting any transient model/replay state.
    # A failed scientific commit must leave those work products available for RESUME.
    summary = _commit_robustness_scientific_result(
        cfg=cfg, run_root=run_root, contract=contract,
        manifest=manifest, manifest_path=manifest_path,
        seed_results_path=seed_results_path,
        seed_yearly_results_path=seed_yearly_results_path,
        stochastic_arms=stochastic_arms, model_arms=model_arms, seeds=seeds,
        fixed_results=fixed_results, comparison_start=comparison_start,
        comparison_end=comparison_end, started_total=started_total,
    )
    _cleanup_completed_robustness_transients(
        cfg=cfg, settings=settings, run_root=run_root,
        model_root=model_root, model_arms=model_arms,
        training_cleanup_targets=training_cleanup_targets,
    )
    _display_completed_robustness_result(
        cfg=cfg, summary=summary, run_root=run_root,
        progress=progress,
    )
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--replay-worker", default=None)
    args, _unknown = parser.parse_known_args(argv)
    if args.replay_worker:
        job = _read_json(Path(args.replay_worker).resolve())
        _replay_one_unit(job)
        return 0
    raise RuntimeError("此module只供apps/research.py或內部worker呼叫")


if __name__ == "__main__":
    raise SystemExit(main())
