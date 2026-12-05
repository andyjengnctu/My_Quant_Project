"""Validated score-source contracts used by breakout-quality candidate ranking.

Canonical forward-OOS runtime scores remain owned by ``score_store.py``.  This module
adds read-only research score sources whose lookup semantics are explicitly scoped to
strategy replay and never alter scanner/filter runtime behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from core.breakout_quality_registry import (
    CONTINUOUS_RANKER_TRAINING_OBJECTIVES,
    TRAINING_SAMPLE_SCOPE_BREAKOUT_EVENT_GROUPS,
    TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS,
    get_breakout_quality_experiment_profile,
)
from core.breakout_quality_runtime import (
    CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R,
    get_continuous_ranker_persisted_score_columns,
    get_continuous_ranker_score_output_columns,
    get_continuous_ranker_training_policy,
)

from filters.breakout_quality.continuous_ranker_data import build_same_date_percentile_targets
from core.file_integrity import compute_observed_file_sha256 as compute_file_sha256
from core.file_integrity import compute_file_sha256 as compute_strict_file_sha256
from filters.breakout_quality.pit_fold_provenance import (
    pit_fold_file_signatures, validate_pit_fold_evidence,
)
from core.file_integrity import file_content_signature
from filters.breakout_quality.pit_group_selection import validate_standard_validation_score_scope
from filters.breakout_quality.ranker_sample_contract import build_score_eligibility_contract
from filters.breakout_quality.ranker_training_contract import (
    stored_training_semantics_mismatches,
)
from filters.breakout_quality.continuous_target import (
    TARGET_MANIFEST_FILENAME,
    resolve_continuous_target_dir,
)
from filters.breakout_quality.csv_io import read_breakout_quality_csv
from filters.breakout_quality.paths import (
    SELECTION_POINT_IN_TIME_AUDIT_JSON_FILENAME,
    SELECTION_POINT_IN_TIME_COVERAGE_FILENAME,
    SELECTION_POINT_IN_TIME_MANIFEST_FILENAME,
    SELECTION_POINT_IN_TIME_SCORE_FILENAME,
    resolve_filter_artifact_paths,
    build_filter_artifact_paths_from_dir,
    resolve_filter_model_output_dir,
    resolve_selection_point_in_time_audit_json_path,
    resolve_selection_point_in_time_coverage_path,
    resolve_selection_point_in_time_manifest_path,
    resolve_selection_point_in_time_score_path,
)

from core.breakout_quality_ranking_context import (
    SCORE_SOURCE_CANONICAL_RUNTIME,
    SCORE_SOURCE_SELECTION_POINT_IN_TIME,
    SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
    SUPPORTED_RANKING_SCORE_SOURCES,
)

CONTINUOUS_RANKER_SCORE_FILENAME = "continuous_ranker_scores.csv"
CONTINUOUS_RANKER_REPORT_FILENAME = "continuous_ranker_report.json"
DAILY_RANKER_OOS_SCORE_FILENAME = "daily_ranker_oos_scores.csv.gz"


def normalize_portfolio_score_scale(
    frame: pd.DataFrame, *, experiment_profile: str, score_column: str,
) -> pd.DataFrame:
    """Apply the model's declared selector scale after immutable score validation.

    Same-date percentile normalization is computed across all scored daily
    stocks; never just today's orderable Min events or future target survivors.
    Historical experiment profiles default to untouched raw scores.
    """
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    if profile.portfolio_score_scale == "raw":
        return frame
    if profile.portfolio_score_scale != "daily_percentile":
        raise ValueError("Unsupported portfolio score scale")
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Cannot scale duplicate stock-day scores")
    values = pd.to_numeric(frame[score_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Cannot percentile-normalize missing or nonfinite model scores")
    # Reuse the existing canonical daily percentile primitive; the invariant
    # below compares its output with Oracle's average_zero_based contract.
    scaled = build_same_date_percentile_targets(
        values, np.ones(len(frame), dtype=bool), frame["date"],
    )
    normalized = frame.copy()
    normalized[score_column] = scaled.astype(float)
    return normalized


def resolve_continuous_ranker_oos_score_path(
    project_root: str | Path,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
) -> Path:
    """Return the canonical Forward-OOS score artifact for the configured profile."""

    root = Path(project_root).resolve()
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    filename = (
        DAILY_RANKER_OOS_SCORE_FILENAME
        if profile.training_sample_scope
        == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
        else CONTINUOUS_RANKER_SCORE_FILENAME
    )
    return (
        resolve_filter_model_output_dir(
            root, filter_id, model_architecture, experiment_profile
        )
        / filename
    ).resolve()

PIT_REQUIRED_SCORE_COLUMNS = (
    "ticker",
    "date",
    "group_index",
    "breakout_quality_score",
    "fold_id",
    "model_information_cutoff",
)
PIT_OPTIONAL_SCORE_COLUMNS = get_continuous_ranker_persisted_score_columns()

# Aggregate PIT Score publication and all of its consumers share these four
# decision-time assertions. Fold FIT lookahead conditions are a separate contract.
_SELECTION_PIT_LOOKAHEAD_REQUIREMENTS = (
    ("every_score_uses_model_not_trained_on_scored_event", True),
    ("training_requires_label_eval_end_before_score_start", True),
    ("oos_rows_or_target_statistics_used_for_training_or_epoch_selection", False),
    ("future_target_in_score_table", False),
)


def selection_pit_lookahead_contract() -> dict[str, bool]:
    """Return the producer's PIT aggregate manifest declaration."""
    return dict(_SELECTION_PIT_LOOKAHEAD_REQUIREMENTS)


def validate_selection_pit_lookahead_contract(manifest: dict[str, Any]) -> None:
    """Fail closed on missing or non-boolean PIT decision-time declarations.

    ``bool(value)`` would accept strings such as "false" and integer 1.  A
    persisted manifest must instead contain the producer's exact JSON booleans.
    Other lookahead fields, if present, belong to their own contracts.
    """
    lookahead = manifest.get("lookahead_contract")
    if not isinstance(lookahead, dict):
        raise ValueError("Selection PIT lookahead contract缺少或格式不正確")
    invalid = [
        field for field, expected in _SELECTION_PIT_LOOKAHEAD_REQUIREMENTS
        if lookahead.get(field) is not expected
    ]
    if invalid:
        raise ValueError(
            "Selection PIT lookahead contract無效（缺欄、型別或安全宣告不符）: "
            + ", ".join(invalid)
        )


def validate_continuous_ranker_score_values(
    values,
    *,
    experiment_profile: str | None,
    column: str,
    label: str,
) -> None:
    """Check the model-score domain declared by the canonical training policy.

    The primary score can be a signed R-unit regression margin. All auxiliary
    outputs and probability-primary models remain bounded in [0,1]. Without a
    profile/manifest the conservative probability bound is retained.
    """

    scores = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"{label}含非有限值")
    is_signed_primary = False
    if str(column) in {"model_score", "breakout_quality_score"} and experiment_profile:
        profile = get_breakout_quality_experiment_profile(str(experiment_profile))
        training_policy = get_continuous_ranker_training_policy(
            str(profile.training_objective)
        )
        is_signed_primary = (
            training_policy.score_transform in {CONTINUOUS_RANKER_SCORE_TRANSFORM_MARGIN_R, "expected_signed_twd"}
        )
    if not is_signed_primary and bool(((scores < 0.0) | (scores > 1.0)).any()):
        raise ValueError(f"{label}超出[0,1]")


def _load_current_validated_model_source(
    *, project_root: Path, filter_id: str, model_architecture: str,
    experiment_profile: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One upstream-readiness owner shared by Forward and Rolling score readers."""

    from filters.breakout_quality.artifact_dependency_registry import (
        ARTIFACT_DATASET_CORE,
        ARTIFACT_CONTINUOUS_TARGET,
        collect_model_upstream_readiness,
    )
    from filters.breakout_quality.dataset_store import resolve_dataset_paths
    from filters.breakout_quality.paths import resolve_filter_output_dir

    root = Path(project_root).resolve()
    summary_path = resolve_dataset_paths(resolve_filter_output_dir(root, filter_id)).summary
    current_summary = _read_json_object(
        summary_path, label="Current Dataset summary", project_root=root
    )
    coverage = current_summary.get("source_selection")
    if not isinstance(coverage, dict):
        raise ValueError("current Dataset source_selection缺失；不可重用model score")
    try:
        max_tickers = int(coverage["requested_max_tickers"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("current Dataset ticker selection不可驗證") from exc
    upstream = collect_model_upstream_readiness(
        root, filter_id=filter_id, model_architecture=model_architecture,
        experiment_profile=experiment_profile,
        dataset=str(current_summary.get("dataset") or ""), max_tickers=max_tickers,
    )
    if not upstream or any(not item.ready for item in upstream):
        stale = [item.description for item in upstream if not item.ready]
        raise ValueError("Model score upstream not READY: " + "; ".join(stale[:8]))
    dataset_nodes = [item for item in upstream if item.artifact_type == ARTIFACT_DATASET_CORE]
    target_nodes = [item for item in upstream if item.artifact_type == ARTIFACT_CONTINUOUS_TARGET]
    if len(dataset_nodes) != 1 or len(target_nodes) > 1:
        raise ValueError("Model score canonical upstream identity ambiguous")
    target_manifest = None
    if target_nodes:
        target_manifest = _read_json_object(
            Path(target_nodes[0].path), label="Current Continuous Target", project_root=root
        )
    from filters.breakout_quality.models.architectures import get_architecture_descriptor
    current_summary["requires_input_price_source"] = get_architecture_descriptor(
        model_architecture
    ).has_capability("raw_unadjusted_price_input")
    return current_summary, target_manifest


def _validate_current_forward_score_source_lineage(
    *, project_root: Path, filter_id: str, model_architecture: str,
    experiment_profile: str, manifest: dict[str, Any], report: dict[str, Any]
) -> None:
    """Reject a Forward score read if upstream source data no longer matches."""
    from filters.breakout_quality.model_source_provenance import (
        forward_published_source_provenance_issues,
    )

    current_summary, target_manifest = _load_current_validated_model_source(
        project_root=project_root, filter_id=filter_id,
        model_architecture=model_architecture,
        experiment_profile=experiment_profile,
    )
    issues = forward_published_source_provenance_issues(
        model_manifest=manifest, report=report,
        dataset_summary=current_summary, target_manifest=target_manifest,
        project_root=project_root,
    )
    if issues:
        raise ValueError("Forward score Dataset/Target provenance stale: " + "; ".join(issues[:8]))


def validate_current_pit_score_source_lineage(
    *, project_root: Path, filter_id: str, model_architecture: str,
    experiment_profile: str, manifest: dict[str, Any]
) -> None:
    """Prevent current PIT score/report reuse across changed source data."""
    from filters.breakout_quality.model_source_provenance import (
        pit_published_source_provenance_issues,
    )

    current_summary, target_manifest = _load_current_validated_model_source(
        project_root=project_root, filter_id=filter_id,
        model_architecture=model_architecture,
        experiment_profile=experiment_profile,
    )
    issues = pit_published_source_provenance_issues(
        pit_manifest=manifest,
        dataset_summary=current_summary,
        target_manifest=target_manifest,
        project_root=project_root,
    )
    if issues:
        raise ValueError("PIT score Dataset/Target provenance stale: " + "; ".join(issues[:8]))


@dataclass(frozen=True)
class SelectionPointInTimeScoreSourceContract:
    """Validated PIT score lineage independent of downstream model Audit.

    Not a model-validation PASS gate: strategy consumers must still use the
    complete SelectionPointInTimeRankingContract with its Audit gate.
    """
    score_path: Path
    manifest_path: Path
    coverage_path: Path
    audit_path: Path
    manifest: dict[str, Any]
    filter_id: str
    model_architecture: str
    experiment_profile: str
    continuous_target_id: str
    seed: int
    available_from: str
    available_through: str


@dataclass(frozen=True)
class SelectionPointInTimeRankingContract:
    score_path: Path
    manifest_path: Path
    audit_path: Path
    manifest: dict[str, Any]
    audit: dict[str, Any]
    filter_id: str
    model_architecture: str
    experiment_profile: str
    continuous_target_id: str
    seed: int
    available_from: str
    available_through: str
    model_validation_gate: dict[str, Any]


def _display_path(path: Path, *, project_root: Path) -> str:
    resolved = Path(path).resolve()
    root = Path(project_root).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.name


def _read_json_object(
    path: Path,
    *,
    label: str,
    project_root: Path,
) -> dict[str, Any]:
    display_path = _display_path(path, project_root=project_root)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"無法讀取{label}: {display_path}; {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}根節點必須是object: {display_path}")
    return payload


def _finite_number(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}必須是有限數值: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field}必須是有限數值: {value!r}")
    return number


def _validate_audit_source_artifact(
    record: Any,
    *,
    expected_path: Path,
    label: str,
    project_root: Path,
) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Selection PIT audit缺少{label}雜湊綁定，請重新執行模型audit")
    recorded_path = Path(str(record.get("path") or "")).resolve()
    if recorded_path != expected_path.resolve():
        raise ValueError(
            f"Selection PIT audit {label}路徑不一致: "
            f"expected={_display_path(expected_path, project_root=project_root)}, "
            f"actual={_display_path(recorded_path, project_root=project_root)}"
        )
    if str(record.get("filename") or "") != expected_path.name:
        raise ValueError(f"Selection PIT audit {label} filename不一致")
    expected_hash = str(record.get("sha256") or "").lower()
    # A persisted Audit-to-source binding is a content boundary. Windows can
    # give two rapid same-size writes the same metadata revision hint; that
    # hint cannot certify that the bytes still match this signed record.
    actual_hash = compute_strict_file_sha256(expected_path).lower()
    if not expected_hash or expected_hash != actual_hash:
        raise ValueError(
            f"Selection PIT audit {label} SHA256不一致: "
            f"expected={expected_hash or '<missing>'}, actual={actual_hash}"
        )
    if int(record.get("size_bytes", -1)) != int(expected_path.stat().st_size):
        raise ValueError(f"Selection PIT audit {label} size不一致")


def _validate_embedded_target_source_artifact(
    record: Any,
    *,
    manifest: dict[str, Any],
    target_id: str,
) -> None:
    if not isinstance(record, dict):
        raise ValueError(
            "Selection PIT audit缺少daily Continuous Target內嵌來源，請重新執行模型audit"
        )
    if str(record.get("source") or "") != "embedded_in_point_in_time_manifest":
        raise ValueError("Selection PIT audit daily Continuous Target source語意不一致")
    if str(record.get("target_id") or "") != str(target_id):
        raise ValueError("Selection PIT audit daily Continuous Target identity不一致")
    manifest_target = dict(manifest.get("source_continuous_target") or {})
    expected_contract = manifest_target.get("target_contract")
    if expected_contract in (None, {}):
        raise ValueError("Selection PIT manifest缺少daily Continuous Target contract")
    if record.get("target_contract") != expected_contract:
        raise ValueError("Selection PIT audit daily Continuous Target contract與manifest不一致")


def _validate_score_eligibility_contract(
    manifest: dict[str, Any], *, profile
) -> None:
    """Validate only prediction-time row eligibility.

    Eligibility answers whether a stock-day may receive a PIT score using information
    available at that decision time.  It is intentionally orthogonal to how many model
    output columns/heads are persisted.  Keeping these contracts separate prevents a
    new multi-head output capability from redefining the no-lookahead row universe.
    """

    if (
        str(profile.training_sample_scope)
        != TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
    ):
        return
    expected = build_score_eligibility_contract(profile)
    actual = manifest.get("score_eligibility_contract")
    if actual != expected:
        raise ValueError(
            "Selection PIT daily score eligibility contract過舊或不一致；"
            "策略使用前請重新建立PIT Scores並重新執行PIT audit"
        )


def _validate_score_output_capability_contract(
    manifest: dict[str, Any], *, profile
) -> None:
    """Validate persisted model-output columns independently from row eligibility."""

    if (
        str(profile.training_sample_scope)
        != TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
    ):
        return
    expected_score_columns = get_continuous_ranker_score_output_columns(
        str(profile.training_objective), score_calibration=profile.score_calibration,
    )
    actual_score_columns = dict(manifest.get("score_columns") or {})
    if actual_score_columns != expected_score_columns:
        raise ValueError(
            "Selection PIT score-output capability過舊或不一致；"
            "請以目前producer從既有compatible fold checkpoint重建PIT scores與audit"
        )


def derive_point_in_time_model_validation_gate(audit: dict[str, Any]) -> dict[str, Any]:
    """Apply the predeclared model-layer gate without using strategy outcomes."""

    decision = dict(audit.get("decision_contract") or {})
    primary_scope = str(decision.get("primary_metric_scope") or "pass_only_target")
    primary_label = str(decision.get("primary_metric_label") or "PASS-only")
    metrics = dict((audit.get("metrics") or {}).get(primary_scope) or {})
    direction = dict(audit.get("direction_summary") or {})
    global_spearman = _finite_number(
        metrics.get("global_spearman"),
        field=f"PIT audit {primary_label} global_spearman",
    )
    daily_spearman = _finite_number(
        metrics.get("mean_daily_spearman"),
        field=f"PIT audit {primary_label} mean_daily_spearman",
    )
    valid_years = int(direction.get("valid_year_count", 0) or 0)
    positive_spearman_years = int(direction.get("positive_spearman_year_count", 0) or 0)
    positive_spread_years = int(direction.get("positive_spread_year_count", 0) or 0)
    if valid_years < 1:
        raise ValueError("PIT audit沒有可用年度穩定性資料")

    prefix = "pass_only" if primary_scope == "pass_only_target" else "primary"
    checks = {
        f"{prefix}_global_spearman_positive": bool(global_spearman > 0.0),
        f"{prefix}_mean_daily_spearman_positive": bool(daily_spearman > 0.0),
        "majority_years_positive_spearman": bool(positive_spearman_years * 2 > valid_years),
        "majority_years_positive_top_bottom_spread": bool(positive_spread_years * 2 > valid_years),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "primary_metric_scope": primary_scope,
        "primary_metric_label": primary_label,
        "primary_global_spearman": global_spearman,
        "primary_mean_daily_spearman": daily_spearman,
        "valid_year_count": valid_years,
        "positive_spearman_year_count": positive_spearman_years,
        "positive_spread_year_count": positive_spread_years,
        "strategy_metrics_used": False,
        "future_target_used_for_runtime_sort": False,
    }
    if primary_scope == "pass_only_target":
        result["pass_only_global_spearman"] = global_spearman
        result["pass_only_mean_daily_spearman"] = daily_spearman
    return result


def _selection_pit_artifact_paths(
    project_root: Path,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    point_in_time_dir_override: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """One path owner for validated PIT reads and publication-version checks."""
    root = Path(project_root).resolve()
    override = None if point_in_time_dir_override in (None, "") else Path(point_in_time_dir_override)
    if override is not None:
        base = (override if override.is_absolute() else root / override).resolve()
        canonical = resolve_selection_point_in_time_score_path(
            root, filter_id, model_architecture, experiment_profile,
        ).resolve().parent
        # An explicit spelling of the canonical FIT directory is no override:
        # its Audit remains in outputs/, while true isolated publications keep
        # their colocated Audit. Both forms must resolve the same full proof.
        if base != canonical:
            return (
                (base / SELECTION_POINT_IN_TIME_SCORE_FILENAME).resolve(),
                (base / SELECTION_POINT_IN_TIME_MANIFEST_FILENAME).resolve(),
                (base / SELECTION_POINT_IN_TIME_COVERAGE_FILENAME).resolve(),
                (base / SELECTION_POINT_IN_TIME_AUDIT_JSON_FILENAME).resolve(),
            )
    return (
        resolve_selection_point_in_time_score_path(root, filter_id, model_architecture, experiment_profile).resolve(),
        resolve_selection_point_in_time_manifest_path(root, filter_id, model_architecture, experiment_profile).resolve(),
        resolve_selection_point_in_time_coverage_path(root, filter_id, model_architecture, experiment_profile).resolve(),
        resolve_selection_point_in_time_audit_json_path(root, filter_id, model_architecture, experiment_profile).resolve(),
    )


@lru_cache(maxsize=32)
def _pit_signature_manifest(manifest_path: str, file_signature: tuple) -> dict[str, Any]:
    """Only parse the aggregate manifest after its observed content changes."""
    del file_signature  # Stable cache identity; no semantic role in parsed JSON.
    manifest = Path(manifest_path)
    return _read_json_object(
        manifest, label="Selection PIT manifest", project_root=manifest.parent,
    )


def _selection_pit_contract_file_signature(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    point_in_time_dir_override: str | None,
) -> tuple:
    """Observe PIT and upstream bytes before reusing a validated contract."""
    paths = _selection_pit_artifact_paths(
        Path(project_root), filter_id, model_architecture, experiment_profile,
        point_in_time_dir_override,
    )
    from filters.breakout_quality.artifact_dependency_registry import (
        model_upstream_publication_signature,
    )

    manifest_path = paths[1]
    aggregate_signature = tuple(file_content_signature(path) for path in paths)
    fold_signatures = ()
    # A SCORE-only publication legitimately has no Audit; do not require Fold
    # evidence just to report that downstream Audit is absent.
    if manifest_path.is_file() and paths[3].is_file():
        manifest = _pit_signature_manifest(str(manifest_path), aggregate_signature[1])
        fold_signatures = pit_fold_file_signatures(
            project_root, filter_id=filter_id,
            model_architecture=model_architecture,
            experiment_profile=experiment_profile, manifest=manifest,
            point_in_time_dir_override=point_in_time_dir_override,
        )
    return (
        aggregate_signature,
        fold_signatures,
        model_upstream_publication_signature(
            project_root, filter_id=filter_id,
            model_architecture=model_architecture,
            experiment_profile=experiment_profile,
        ),
    )


def load_selection_point_in_time_score_source_contract(
    project_root: str | Path,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    *,
    point_in_time_dir_override: str | Path | None = None,
    expected_seed: int | None = None,
    allow_stale_source: bool = False,
) -> SelectionPointInTimeScoreSourceContract:
    """Canonical SCORE owner: verify persisted PIT score without reading Audit.

    Verify manifest, physical score hash, PIT source lineage and output schema.
    Evaluation/Audit can be rebuilt from this score source without fitting.
    This deliberately does not grant the downstream strategy validation gate.
    """
    root = Path(project_root).resolve()
    score_path, manifest_path, coverage_path, audit_path = _selection_pit_artifact_paths(
        root, filter_id, model_architecture, experiment_profile,
        point_in_time_dir_override,
    )
    for label, path in (
        ("Selection PIT score", score_path),
        ("Selection PIT manifest", manifest_path),
        ("Selection PIT coverage", coverage_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {label}: {_display_path(path, project_root=root)}"
            )
    manifest = _read_json_object(
        manifest_path, label="Selection PIT manifest", project_root=root,
    )
    for field, expected in (
        ("filter_id", filter_id),
        ("model_architecture", model_architecture),
        ("experiment_profile", experiment_profile),
    ):
        if str(manifest.get(field) or "") != str(expected):
            raise ValueError(f"Selection PIT manifest identity mismatch: {field}")
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    sample_scope = str(
        manifest.get("training_sample_scope") or TRAINING_SAMPLE_SCOPE_BREAKOUT_EVENT_GROUPS
    )
    if sample_scope != str(profile.training_sample_scope):
        raise ValueError("Selection PIT manifest sample scope mismatch")
    if str(manifest.get("status") or "") != "BUILT":
        raise ValueError("Selection PIT manifest not BUILT")
    # A legacy real-path publication can have perfectly hashed OOS scores but
    # target-gated Validation sidecars. It is SCORE-incomplete for the approved
    # common-price Model SOP: do not mark it READY or run another Audit-only
    # refresh. The producer repairs only score sidecars from unchanged FIT.
    validate_standard_validation_score_scope(
        manifest, experiment_profile=str(experiment_profile),
    )
    validate_selection_pit_lookahead_contract(manifest)
    if expected_seed is not None and int(manifest.get("seed", -1)) != int(expected_seed):
        raise ValueError("Selection PIT manifest seed mismatch")
    score_record = dict((manifest.get("artifacts") or {}).get("scores") or {})
    if str(score_record.get("filename") or "") != score_path.name:
        raise ValueError("Selection PIT score filename mismatch")
    expected_hash = str(score_record.get("sha256") or "").lower()
    actual_hash = compute_file_sha256(score_path).lower()
    if not expected_hash or expected_hash != actual_hash:
        raise ValueError("Selection PIT score SHA256 mismatch")
    if int(score_record.get("size_bytes", -1)) != int(score_path.stat().st_size):
        raise ValueError("Selection PIT score size mismatch")
    coverage_record = (manifest.get("artifacts") or {}).get("coverage")
    # The canonical producer always publishes a coverage manifest record.
    # An existing CSV without this binding is not provenance-verified evidence.
    if not isinstance(coverage_record, dict):
        raise ValueError("Selection PIT coverage record missing or malformed")
    if str(coverage_record.get("filename") or "") != coverage_path.name:
        raise ValueError("Selection PIT coverage filename mismatch")
    if str(coverage_record.get("sha256") or "").lower() != compute_file_sha256(coverage_path).lower():
        raise ValueError("Selection PIT coverage SHA256 mismatch")
    if int(coverage_record.get("size_bytes", -1)) != int(coverage_path.stat().st_size):
        raise ValueError("Selection PIT coverage size mismatch")
    if sample_scope == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS:
        _validate_score_eligibility_contract(manifest, profile=profile)
        _validate_score_output_capability_contract(manifest, profile=profile)
        if not dict(manifest.get("source_continuous_target") or {}).get("target_contract"):
            raise ValueError("Selection PIT embedded target contract missing")
    period = dict(manifest.get("score_period") or {})
    score_start = pd.Timestamp(period.get("start"))
    score_end = pd.Timestamp(period.get("end"))
    if pd.isna(score_start) or pd.isna(score_end) or score_start > score_end:
        raise ValueError("Selection PIT score period invalid")
    available_from = score_start.strftime("%Y-%m-%d")
    available_through = score_end.strftime("%Y-%m-%d")
    # The opt-in offline Audit debug mode already permits stale source data.
    # Preserve that diagnostic contract while keeping ordinary SCORE consumers
    # fail-closed on current upstream publication lineage.
    if not allow_stale_source:
        validate_current_pit_score_source_lineage(
            project_root=root, filter_id=str(filter_id),
            model_architecture=str(model_architecture),
            experiment_profile=str(experiment_profile), manifest=manifest,
        )
    return SelectionPointInTimeScoreSourceContract(
        score_path=score_path, manifest_path=manifest_path,
        coverage_path=coverage_path, audit_path=audit_path,
        manifest=manifest, filter_id=str(filter_id),
        model_architecture=str(model_architecture),
        experiment_profile=str(experiment_profile),
        continuous_target_id=str(manifest.get("continuous_target_id") or ""),
        seed=int(manifest.get("seed")),
        available_from=available_from, available_through=available_through,
    )


def _load_selection_point_in_time_ranking_contract_uncached(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    *,
    require_model_validation_pass: bool = True,
    point_in_time_dir_override: str | Path | None = None,
) -> SelectionPointInTimeRankingContract:
    """Validate the PIT bundle; optionally allow inspection of a completed FAIL gate."""

    root = Path(project_root).resolve()
    score_source = load_selection_point_in_time_score_source_contract(
        root, filter_id, model_architecture, experiment_profile,
        point_in_time_dir_override=point_in_time_dir_override,
    )
    score_path, manifest_path = score_source.score_path, score_source.manifest_path
    coverage_path, audit_path = score_source.coverage_path, score_source.audit_path
    manifest = score_source.manifest
    if not audit_path.is_file():
        raise FileNotFoundError(
            f"Missing Selection PIT audit: {_display_path(audit_path, project_root=root)}"
        )
    # The aggregate SCORE and Audit SHA alone cannot prove their Fold fitting
    # sources are still intact after FIT repair or an external replacement.
    # Reuse the same canonical Fold provenance gate as Audit publication.
    validate_pit_fold_evidence(
        root, filter_id=filter_id, model_architecture=model_architecture,
        experiment_profile=experiment_profile, manifest=manifest,
        point_in_time_dir_override=point_in_time_dir_override,
    )
    audit = _read_json_object(
        audit_path, label="Selection PIT audit", project_root=root,
    )
    for field, expected in (
        ("filter_id", filter_id),
        ("model_architecture", model_architecture),
        ("experiment_profile", experiment_profile),
    ):
        if str(audit.get(field) or "") != str(expected):
            raise ValueError(f"Selection PIT audit identity mismatch: {field}")
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    manifest_sample_scope = str(profile.training_sample_scope)
    audit_workflow = dict(audit.get("workflow") or {})
    audit_sample_scope = str(
        audit_workflow.get("training_sample_scope")
        or TRAINING_SAMPLE_SCOPE_BREAKOUT_EVENT_GROUPS
    )
    if audit_sample_scope != manifest_sample_scope:
        raise ValueError(
            "Selection PIT audit sample scope與manifest不一致: "
            f"audit={audit_sample_scope}, manifest={manifest_sample_scope}"
        )
    if int(audit.get("schema_version", 0) or 0) < 3:
        raise ValueError("Selection PIT audit版本未綁定來源雜湊，請重新執行模型audit")
    if str(audit.get("status") or "") not in {
        "RESULT_AVAILABLE_PENDING_REVIEW",
        "RESULT_AVAILABLE",
        "MODEL_VALIDATION_PASS",
    }:
        raise ValueError(f"Selection PIT audit尚無可用結果: status={audit.get('status')!r}")

    score_period = dict(manifest.get("score_period") or {})
    manifest_target = score_source.continuous_target_id
    available_from, available_through = score_source.available_from, score_source.available_through
    audit_sources = dict(audit.get("source_artifacts") or {})
    for key, path, label in (
        ("point_in_time_manifest", manifest_path, "PIT manifest"),
        ("point_in_time_scores", score_path, "PIT Scores"),
        (
            "point_in_time_coverage",
            coverage_path,
            "PIT coverage",
        ),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"找不到{label}: {path}")
        _validate_audit_source_artifact(
            audit_sources.get(key),
            expected_path=path,
            label=label,
            project_root=root,
        )

    if manifest_sample_scope == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS:
        # Eligibility and output capability were checked by the SCORE owner.
        # Ranking adds only the Audit-to-Target source binding here.
        _validate_embedded_target_source_artifact(
            audit_sources.get("continuous_target_manifest"),
            manifest=manifest,
            target_id=manifest_target,
        )
    else:
        target_manifest_path = (
            resolve_continuous_target_dir(root, filter_id, target_id=manifest_target)
            / TARGET_MANIFEST_FILENAME
        ).resolve()
        if not target_manifest_path.is_file():
            raise FileNotFoundError(
                "找不到Continuous Target manifest: "
                f"{_display_path(target_manifest_path, project_root=root)}"
            )
        _validate_audit_source_artifact(
            audit_sources.get("continuous_target_manifest"),
            expected_path=target_manifest_path,
            label="Continuous Target manifest",
            project_root=root,
        )
    if str(audit.get("continuous_target_id") or "") != manifest_target:
        raise ValueError("Selection PIT audit continuous target與manifest不一致")
    audit_period = dict(audit.get("score_period") or {})
    if audit_period != score_period:
        raise ValueError("Selection PIT audit score period與manifest不一致")
    if int(audit.get("score_group_count", -1)) != int(
        (manifest.get("coverage") or {}).get("scored_group_count", -2)
    ):
        raise ValueError("Selection PIT audit score group count與manifest coverage不一致")


    gate = derive_point_in_time_model_validation_gate(audit)
    if require_model_validation_pass and gate["status"] != "PASS":
        failed = [name for name, passed in gate["checks"].items() if not passed]
        raise ValueError(
            "Selection PIT模型驗證未通過，不得進入策略排序: " + ", ".join(failed)
        )

    return SelectionPointInTimeRankingContract(
        score_path=score_path,
        manifest_path=manifest_path,
        audit_path=audit_path,
        manifest=manifest,
        audit=audit,
        filter_id=str(filter_id),
        model_architecture=str(model_architecture),
        experiment_profile=str(experiment_profile),
        continuous_target_id=manifest_target,
        seed=int(manifest.get("seed")),
        available_from=available_from,
        available_through=available_through,
        model_validation_gate=gate,
    )


@lru_cache(maxsize=32)
def _load_selection_point_in_time_ranking_contract_cached(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    require_model_validation_pass: bool,
    point_in_time_dir_override: str | None,
    file_signature: tuple,
) -> SelectionPointInTimeRankingContract:
    contract = _load_selection_point_in_time_ranking_contract_uncached(
        project_root, filter_id, model_architecture, experiment_profile,
        require_model_validation_pass=require_model_validation_pass,
        point_in_time_dir_override=point_in_time_dir_override,
    )
    if file_signature != _selection_pit_contract_file_signature(
        project_root, filter_id, model_architecture, experiment_profile,
        point_in_time_dir_override,
    ):
        raise RuntimeError("Selection PIT Contract 在驗證期間更新；請重新載入")
    return contract


def load_selection_point_in_time_ranking_contract(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    *,
    require_model_validation_pass: bool = True,
    point_in_time_dir_override: str | Path | None = None,
) -> SelectionPointInTimeRankingContract:
    """Return a validated Ranking/Audit contract for the current PIT revision.

    Another process may republish PIT or its upstream Dataset/Target/context
    without invoking this process's cache-clear callback. Observe source bytes
    before every cache lookup; semantic gates rerun when those bytes change.
    """
    root = str(Path(project_root).resolve())
    override = None
    if point_in_time_dir_override not in (None, ""):
        candidate = Path(point_in_time_dir_override)
        override = str((candidate if candidate.is_absolute() else Path(root) / candidate).resolve())
    return _load_selection_point_in_time_ranking_contract_cached(
        root, str(filter_id), str(model_architecture), str(experiment_profile),
        bool(require_model_validation_pass), override,
        _selection_pit_contract_file_signature(
            root, str(filter_id), str(model_architecture), str(experiment_profile),
            override,
        ),
    )


load_selection_point_in_time_ranking_contract.cache_clear = _load_selection_point_in_time_ranking_contract_cached.cache_clear
load_selection_point_in_time_ranking_contract.cache_info = _load_selection_point_in_time_ranking_contract_cached.cache_info


# Read-only PIT projection consumers register their invalidators with the score
# owner. This keeps publication-time invalidation centralized without importing
# a downstream Strategy Compare consumer back into the score-store module.
_selection_pit_dependent_cache_invalidators: list[Callable[[], None]] = []


def register_selection_pit_cache_invalidator(invalidate: Callable[[], None]) -> None:
    """Register a dependent PIT-score cache for canonical publication invalidation."""
    if not callable(invalidate):
        raise TypeError("PIT score cache invalidator must be callable")
    if invalidate not in _selection_pit_dependent_cache_invalidators:
        _selection_pit_dependent_cache_invalidators.append(invalidate)


def clear_selection_point_in_time_ranking_contract_cache() -> None:
    """Invalidate PIT contracts, tables, and registered consumer projections.

    The producer and Research subprocess consumer both use this single owner.
    Clearing only the contract permits independently cached scores to outlive
    a publication, even when its artifact path is unchanged.
    """
    load_selection_point_in_time_ranking_contract.cache_clear()
    _pit_signature_manifest.cache_clear()
    load_selection_point_in_time_score_table.cache_clear()
    for invalidate in tuple(_selection_pit_dependent_cache_invalidators):
        invalidate()


def _selection_pit_file_cache_signature(path: Path) -> tuple:
    """Observe bytes as well as metadata before reusing a parsed score table."""
    return file_content_signature(path)


class _ReplayPITScoreSnapshot:
    """Owned score values, with fresh source checks before replay can return.

    Mutable file loaders keep their per-read content checks. Only scalar replay
    lookups consume these private copies; they never claim to observe a current
    file. A changed input rejects the scenario before its caller can publish it.
    """

    def __init__(self):
        self.lookups: dict[tuple, tuple] = {}
        self.witnesses: dict[tuple, tuple] = {}

    def observe(self, descriptor: tuple, signature: tuple) -> None:
        if descriptor in self.witnesses and self.witnesses[descriptor] != signature:
            raise RuntimeError("Selection PIT replay input changed during snapshot")
        self.witnesses[descriptor] = signature

    def verify(self) -> None:
        for descriptor, expected in self.witnesses.items():
            if descriptor[0] == "files":
                current = tuple(_selection_pit_file_cache_signature(Path(path))
                                for path in descriptor[1:])
            else:
                current = _selection_pit_contract_file_signature(*descriptor[1:])
            if current != expected:
                raise RuntimeError("Selection PIT replay input changed during snapshot")


_REPLAY_PIT_SCORE_SNAPSHOT: ContextVar[_ReplayPITScoreSnapshot | None] = ContextVar(
    "selection_pit_replay_score_snapshot", default=None,
)


@contextmanager
def selection_pit_score_replay_snapshot():
    """Bind coherent, owned score values for one unpublished replay scenario."""
    snapshot = _ReplayPITScoreSnapshot()
    token = _REPLAY_PIT_SCORE_SNAPSHOT.set(snapshot)
    try:
        yield
        snapshot.verify()
    finally:
        _REPLAY_PIT_SCORE_SNAPSHOT.reset(token)


def _normalized_score_dates(values: pd.Series) -> pd.Series:
    """Preserve pandas parsing while formatting each distinct timestamp once."""
    parsed = pd.to_datetime(values, errors="raise")
    unique = parsed.drop_duplicates()
    formatted = unique.dt.strftime("%Y-%m-%d")
    return parsed.map(dict(zip(unique, formatted, strict=True))).astype(formatted.dtype)


@lru_cache(maxsize=4)
def _load_selection_point_in_time_score_table_from_path_cached(
    score_path: str,
    manifest_path: str | None,
    score_signature: tuple,
    manifest_signature: tuple | None,
    experiment_profile: str | None = None,
    expected_score_sha256: str | None = None,
) -> pd.DataFrame:
    # Capture the physical revision before reading so the final check can reject
    # an in-flight producer write instead of caching a mixed artifact.
    original_score_signature = score_signature
    original_manifest_signature = manifest_signature
    path = Path(score_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到Selection PIT score: {path}")
    manifest = None
    available_from = ""
    available_through = ""
    expected_count = None
    if manifest_path not in (None, ""):
        manifest_file = Path(str(manifest_path)).resolve()
        if not manifest_file.is_file():
            raise FileNotFoundError(f"找不到Selection PIT manifest: {manifest_file}")
        manifest = _read_json_object(
            manifest_file, label="Selection PIT manifest", project_root=manifest_file.parent
        )
        manifest_profile = str(manifest.get("experiment_profile") or "")
        if experiment_profile and manifest_profile and manifest_profile != str(experiment_profile):
            raise ValueError("Selection PIT score table與指定實驗profile不一致")
        period = dict(manifest.get("score_period") or {})
        available_from = pd.Timestamp(period.get("start")).strftime("%Y-%m-%d")
        available_through = pd.Timestamp(period.get("end")).strftime("%Y-%m-%d")
        expected_count = int((manifest.get("coverage") or {}).get("scored_group_count", -1))
    table = read_breakout_quality_csv(path).copy()
    if expected_score_sha256 is not None and compute_file_sha256(path).lower() != expected_score_sha256:
        raise ValueError("Selection PIT score在讀取時來源 SHA256 已變更")
    required = set(PIT_REQUIRED_SCORE_COLUMNS)
    resolved_profile = experiment_profile or (manifest or {}).get("experiment_profile")
    if resolved_profile:
        profile = get_breakout_quality_experiment_profile(str(resolved_profile))
        required.update(get_continuous_ranker_score_output_columns(
            profile.training_objective, score_calibration=profile.score_calibration,
        ).values())
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Selection PIT score table缺少欄位: {missing}")
    retained_columns = list(PIT_REQUIRED_SCORE_COLUMNS) + [
        column for column in PIT_OPTIONAL_SCORE_COLUMNS if column in table.columns
    ]
    table = table[retained_columns].copy()
    table["ticker"] = table["ticker"].fillna("").astype(str).str.strip()
    table["date"] = _normalized_score_dates(table["date"])
    table["group_index"] = pd.to_numeric(table["group_index"], errors="raise").astype(np.int64)
    table["breakout_quality_score"] = pd.to_numeric(
        table["breakout_quality_score"], errors="raise"
    ).astype(float)
    table["fold_id"] = table["fold_id"].fillna("").astype(str).str.strip()
    table["model_information_cutoff"] = _normalized_score_dates(table["model_information_cutoff"])
    if bool((table["ticker"] == "").any()) or bool((table["fold_id"] == "").any()):
        raise ValueError("Selection PIT score table含空白ticker或fold_id")
    values = table["breakout_quality_score"].to_numpy(dtype=np.float64, copy=False)
    validate_continuous_ranker_score_values(
        values,
        experiment_profile=(experiment_profile if experiment_profile else
                            None if manifest is None else manifest.get("experiment_profile")),
        column="breakout_quality_score", label="Selection PIT score",
    )
    for score_column in PIT_OPTIONAL_SCORE_COLUMNS:
        if score_column not in table.columns:
            continue
        table[score_column] = pd.to_numeric(table[score_column], errors="raise").astype(float)
        optional_values = table[score_column].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(optional_values).all() or bool(
            ((optional_values < 0.0) | (optional_values > 1.0)).any()
        ):
            raise ValueError(f"Selection PIT {score_column}必須全部為0到1的有限值")
    if table.duplicated(["ticker", "date"]).any():
        raise ValueError("Selection PIT score table同一ticker/date出現重複Score")
    if table.duplicated(["group_index"]).any():
        raise ValueError("Selection PIT score table同一group_index出現重複Score")
    if available_from and (str(table["date"].min()) < available_from or str(table["date"].max()) > available_through):
        raise ValueError("Selection PIT score實際日期超出manifest score period")
    if expected_count is not None and expected_count >= 0 and len(table) != expected_count:
        raise ValueError(
            f"Selection PIT score row count與manifest不一致: expected={expected_count}, actual={len(table)}"
        )
    if experiment_profile:
        table = normalize_portfolio_score_scale(
            table, experiment_profile=str(experiment_profile),
            score_column="breakout_quality_score",
        )
    indexed = table.set_index(["ticker", "date"]).sort_index()
    indexed.attrs["available_from"] = available_from or str(table["date"].min())
    indexed.attrs["available_through"] = available_through or str(table["date"].max())
    # A publication raced the read. Do not cache a DataFrame with uncertain provenance.
    if (file_content_signature(path) != original_score_signature
            or (manifest_path not in (None, "")
                and file_content_signature(manifest_file) != original_manifest_signature)):
        raise RuntimeError("Selection PIT 工件在讀取期間更新；請重新載入")
    return indexed


def load_selection_point_in_time_score_table_from_path(
    score_path: str,
    *,
    manifest_path: str | None = None,
    experiment_profile: str | None = None,
    expected_score_sha256: str | None = None,
) -> pd.DataFrame:
    """Load one PIT score table once per immutable file revision.

    Isolated multi-seed replay supplies a score-path override and may perform
    thousands of candidate lookups against the same table.  Keying the cache by
    path and observed content preserves parsed-table reuse while invalidating
    in-place rewrites, including metadata collisions during resume/recovery.
    """

    score = Path(score_path).resolve()
    if not score.is_file():
        raise FileNotFoundError(f"找不到Selection PIT score: {score}")
    manifest = None if manifest_path in (None, "") else Path(str(manifest_path)).resolve()
    if manifest is not None and not manifest.is_file():
        raise FileNotFoundError(f"找不到Selection PIT manifest: {manifest}")
    score_signature = _selection_pit_file_cache_signature(score)
    manifest_signature = None if manifest is None else _selection_pit_file_cache_signature(manifest)
    table = _load_selection_point_in_time_score_table_from_path_cached(
        str(score),
        None if manifest is None else str(manifest),
        score_signature,
        manifest_signature,
        experiment_profile,
        expected_score_sha256,
    )
    snapshot = _REPLAY_PIT_SCORE_SNAPSHOT.get()
    if snapshot is not None:
        paths = (str(score),) if manifest is None else (str(score), str(manifest))
        signatures = (score_signature,) if manifest is None else (score_signature, manifest_signature)
        snapshot.observe(("files", *paths), signatures)
    return table


def load_selection_point_in_time_score_table(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
) -> pd.DataFrame:
    contract = load_selection_point_in_time_ranking_contract(
        project_root, filter_id, model_architecture, experiment_profile
    )
    return load_selection_point_in_time_score_table_from_path(
        str(contract.score_path), manifest_path=str(contract.manifest_path),
        experiment_profile=str(experiment_profile),
        expected_score_sha256=str(
            (contract.manifest.get("artifacts") or {}).get("scores", {}).get("sha256") or ""
        ).lower(),
    )


# Canonical Score table has no independent, non-versioned cache. Explicit-path
# loading and canonical loading share one table cache and its invalidation API.
load_selection_point_in_time_score_table.cache_clear = _load_selection_point_in_time_score_table_from_path_cached.cache_clear
load_selection_point_in_time_score_table.cache_info = _load_selection_point_in_time_score_table_from_path_cached.cache_info


@dataclass(frozen=True)
class ContinuousRankerOOSContract:
    score_path: Path
    manifest_path: Path
    report_path: Path
    manifest: dict[str, Any]
    report: dict[str, Any]
    filter_id: str
    model_architecture: str
    experiment_profile: str
    continuous_target_id: str
    seed: int
    model_information_cutoff: str
    execution_start: str
    available_from: str
    available_through: str


def _validate_file_record_simple(record: Any, *, path: Path, label: str) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{label}缺少檔案identity")
    if str(record.get("filename") or "") != path.name:
        raise ValueError(f"{label} filename不一致")
    expected_hash = str(record.get("sha256") or "").lower()
    actual_hash = compute_file_sha256(path).lower()
    if not expected_hash or expected_hash != actual_hash:
        raise ValueError(
            f"{label} SHA256不一致: expected={expected_hash or '<missing>'}, actual={actual_hash}"
        )
    if int(record.get("size_bytes", -1)) != int(path.stat().st_size):
        raise ValueError(f"{label} size不一致")


def _load_continuous_ranker_oos_contract_uncached(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    require_scores: bool = True,
    *,
    model_dir_override: Path | None = None,
    research_output_dir_override: Path | None = None,
) -> ContinuousRankerOOSContract:
    """Validate one explicit physical Forward source with unchanged scientific gates."""
    root = Path(project_root).resolve()
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    isolated = model_dir_override is not None or research_output_dir_override is not None
    if isolated and (model_dir_override is None or research_output_dir_override is None):
        raise ValueError("Forward isolated model and report directories must be supplied together")
    artifacts = (
        build_filter_artifact_paths_from_dir(
            filter_id=filter_id, model_architecture=model_architecture,
            experiment_profile=experiment_profile, model_dir=model_dir_override,
        )
        if isolated else resolve_filter_artifact_paths(
            root, filter_id, model_architecture, experiment_profile
        )
    )
    output_dir = (
        Path(research_output_dir_override).resolve()
        if isolated else resolve_filter_model_output_dir(
            root, filter_id, model_architecture, experiment_profile
        )
    )
    canonical_score_path = resolve_continuous_ranker_oos_score_path(
        root, filter_id, model_architecture, experiment_profile
    )
    score_path = (
        (output_dir / canonical_score_path.name).resolve()
        if isolated else canonical_score_path
    )
    report_path = (output_dir / CONTINUOUS_RANKER_REPORT_FILENAME).resolve()
    manifest_path = artifacts.manifest_path.resolve()
    model_path = artifacts.model_path.resolve()
    required_paths = [
        ("Continuous ranker model", model_path),
        ("Continuous ranker manifest", manifest_path),
        ("Continuous ranker report", report_path),
    ]
    if bool(require_scores):
        required_paths.append(("Continuous ranker OOS scores", score_path))
    for label, path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到{label}: {_display_path(path, project_root=root)}"
            )

    manifest = _read_json_object(
        manifest_path,
        label="Continuous ranker manifest",
        project_root=root,
    )
    report = _read_json_object(
        report_path,
        label="Continuous ranker report",
        project_root=root,
    )
    expected_identity = {
        "filter_id": str(filter_id),
        "model_architecture": str(model_architecture),
        "experiment_profile": str(experiment_profile),
    }
    for field, expected in expected_identity.items():
        if str(manifest.get(field) or "") != expected:
            raise ValueError(
                f"Continuous ranker manifest identity不一致: field={field}, "
                f"expected={expected}, actual={manifest.get(field)!r}"
            )
        if str(report.get(field) or "") != expected:
            raise ValueError(
                f"Continuous ranker report identity不一致: field={field}, "
                f"expected={expected}, actual={report.get(field)!r}"
            )
    if profile.training_objective not in CONTINUOUS_RANKER_TRAINING_OBJECTIVES:
        raise ValueError("Continuous ranker OOS source只接受continuous ranking profile")

    manifest_objective = str(manifest.get("training_objective") or "")
    if manifest_objective != profile.training_objective:
        raise ValueError(
            "Continuous ranker manifest training_objective與profile不一致: "
            f"expected={profile.training_objective}, actual={manifest_objective!r}"
        )
    is_daily = (
        profile.training_sample_scope
        == TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS
    )
    manifest_sample_scope = str(
        manifest.get("training_sample_scope")
        or TRAINING_SAMPLE_SCOPE_BREAKOUT_EVENT_GROUPS
    )
    if manifest_sample_scope != str(profile.training_sample_scope):
        raise ValueError(
            "Continuous ranker manifest sample scope與profile不一致: "
            f"expected={profile.training_sample_scope}, actual={manifest_sample_scope!r}"
        )
    manifest_label_scope = str(manifest.get("training_label_scope") or "")
    if is_daily:
        # MR-13A trainer predates the top-level training_label_scope field; its
        # profile identity still fixes the scope and the report remains canonical.
        if manifest_label_scope and manifest_label_scope != profile.training_label_scope:
            raise ValueError(
                "Continuous ranker manifest training_label_scope與profile不一致: "
                f"expected={profile.training_label_scope}, actual={manifest_label_scope!r}"
            )
    elif manifest_label_scope != profile.training_label_scope:
        raise ValueError(
            "Continuous ranker manifest training_label_scope與profile不一致: "
            f"expected={profile.training_label_scope}, actual={manifest_label_scope!r}"
        )

    report_training = dict(report.get("training") or {})
    report_objective = str(report_training.get("objective") or "")
    if report_objective != profile.training_objective:
        raise ValueError(
            "Continuous ranker report training objective與profile不一致: "
            f"expected={profile.training_objective}, actual={report_objective!r}"
        )
    report_loss = str(report_training.get("loss") or "")
    if report_loss != profile.loss_name:
        raise ValueError(
            "Continuous ranker report loss與profile不一致: "
            f"expected={profile.loss_name}, actual={report_loss!r}"
        )
    if is_daily:
        report_sample_scope = str(report_training.get("sample_scope") or "")
        if report_sample_scope != str(profile.training_sample_scope):
            raise ValueError(
                "Continuous ranker report sample scope與profile不一致: "
                f"expected={profile.training_sample_scope}, actual={report_sample_scope!r}"
            )

    # Manifest and human-readable report are two views of the *same* frozen
    # training recipe.  The canonical contract owns every objective-specific
    # head/loss/weight/batching key, including newly registered compositions.
    semantic_mismatches = stored_training_semantics_mismatches(
        profile, manifest=manifest, report_training=report_training
    )
    if semantic_mismatches:
        raise ValueError(
            "Continuous ranker stored training semantics不一致: "
            + "; ".join(semantic_mismatches)
        )
    target_id = str(manifest.get("continuous_target_id") or "")
    if not target_id:
        raise ValueError("Continuous ranker manifest缺少continuous_target_id")
    if target_id != str(profile.continuous_target_id or ""):
        raise ValueError(
            "Continuous ranker manifest continuous_target_id與profile不一致: "
            f"expected={profile.continuous_target_id}, actual={target_id!r}"
        )
    report_settings = dict(report.get("experiment_settings") or {})
    report_target = str(report_settings.get("continuous_target_id") or "")
    if report_target and report_target != target_id:
        raise ValueError("Continuous ranker report／manifest continuous_target_id不一致")
    if is_daily:
        expected_settings = profile.as_manifest_payload()
        if report_settings != expected_settings:
            raise ValueError("Daily continuous ranker report experiment settings與profile不一致")
    report_label_scope = str(report_training.get("training_label_scope") or "")
    if report_label_scope:
        expected_label_scope = manifest_label_scope or str(profile.training_label_scope)
        if report_label_scope != expected_label_scope:
            raise ValueError("Continuous ranker report／manifest training_label_scope不一致")
    expected_score_eligibility = build_score_eligibility_contract(profile)
    if manifest.get("score_eligibility_contract") != expected_score_eligibility:
        raise ValueError(
            "Continuous ranker Forward-OOS score eligibility contract過舊或不一致；"
            "請由模型工作類型以既有frozen checkpoint重建Forward scores"
        )
    if report.get("score_eligibility_contract") != expected_score_eligibility:
        raise ValueError(
            "Continuous ranker Forward-OOS report score eligibility contract過舊或不一致"
        )
    manifest_coverage = dict(manifest.get("forward_score_coverage") or {})
    report_coverage = dict(report.get("forward_score_coverage") or {})
    if not manifest_coverage or manifest_coverage != report_coverage:
        raise ValueError("Continuous ranker Forward-OOS score coverage contract缺少或不一致")
    if manifest_coverage.get("future_target_required_for_score") is not False:
        raise ValueError("Continuous ranker Forward-OOS score不得要求future target")
    inference_groups = int(manifest_coverage.get("inference_eligible_groups", 0) or 0)
    target_evaluable_groups = int(manifest_coverage.get("target_evaluable_groups", 0) or 0)
    if inference_groups < 1 or target_evaluable_groups < 1:
        raise ValueError("Continuous ranker Forward-OOS score coverage count必須為正")
    if target_evaluable_groups > inference_groups:
        raise ValueError("Continuous ranker target-evaluable groups不可多於inference-eligible groups")
    if str(report.get("status") or "") not in {
        "RESULT_AVAILABLE_PENDING_REVIEW",
        "RESULT_AVAILABLE",
    }:
        raise ValueError(f"Continuous ranker report尚無可用結果: status={report.get('status')!r}")

    _validate_file_record_simple(
        manifest.get("model"), path=model_path, label="Continuous ranker model"
    )
    if bool(require_scores):
        _validate_current_forward_score_source_lineage(
            project_root=root, filter_id=str(filter_id),
            model_architecture=str(model_architecture),
            experiment_profile=str(experiment_profile),
            manifest=manifest, report=report,
        )
        research_outputs = dict(manifest.get("research_outputs") or {})
        report_artifacts = dict(report.get("artifacts") or {})
        score_record_key = "oos_scores_gzip" if is_daily else "scores"
        _validate_file_record_simple(
            research_outputs.get(score_record_key),
            path=score_path,
            label="Continuous ranker scores",
        )
        _validate_file_record_simple(
            report_artifacts.get(score_record_key),
            path=score_path,
            label="Continuous ranker report scores",
        )
        if profile.score_calibration is not None:
            _validate_forward_score_columns(
                profile, pd.read_csv(score_path, encoding="utf-8-sig", nrows=0).columns,
            )

    outer = dict(manifest.get("outer_oos_policy") or {})
    execution_start = pd.Timestamp(str(outer.get("oos_start_date") or "")).strftime("%Y-%m-%d")
    configured_end = str(
        outer.get("configured_oos_end_date")
        or outer.get("effective_oos_end_date")
        or ""
    ).strip()
    information_cutoff = pd.Timestamp(
        str(manifest.get("model_information_cutoff") or "")
    ).strftime("%Y-%m-%d")
    if information_cutoff >= execution_start:
        raise ValueError(
            "Continuous ranker model_information_cutoff必須早於OOS execution_start: "
            f"cutoff={information_cutoff}, start={execution_start}"
        )
    seed = int(report_training.get("seed", -1))
    if seed < 0:
        raise ValueError("Continuous ranker report缺少合法training seed")

    available_from = ""
    available_through = ""
    if bool(require_scores):
        table = load_continuous_ranker_oos_score_table_from_path(
            str(score_path), str(experiment_profile)
        )
        if table.empty:
            raise ValueError("Continuous ranker OOS score table不可為空")
        available_from = str(table.attrs.get("available_from") or "")
        available_through = str(table.attrs.get("available_through") or "")
        if not available_from or not available_through:
            raise ValueError(
                "Continuous ranker OOS score table缺少預先計算的日期範圍metadata"
            )
        if available_from < execution_start:
            raise ValueError(
                "Continuous ranker OOS scores包含execution_start之前事件: "
                f"available_from={available_from}, execution_start={execution_start}"
            )
        if len(table) != inference_groups:
            raise ValueError(
                "Continuous ranker Forward-OOS score row count與inference eligibility contract不一致: "
                f"table={len(table)}, expected={inference_groups}"
            )
        if configured_end and pd.Timestamp(available_through) > pd.Timestamp(configured_end):
            raise ValueError("Continuous ranker OOS scores超出outer OOS configured end")
    return ContinuousRankerOOSContract(
        score_path=score_path,
        manifest_path=manifest_path,
        report_path=report_path,
        manifest=manifest,
        report=report,
        filter_id=str(filter_id),
        model_architecture=str(model_architecture),
        experiment_profile=str(experiment_profile),
        continuous_target_id=target_id,
        seed=seed,
        model_information_cutoff=information_cutoff,
        execution_start=execution_start,
        available_from=available_from,
        available_through=available_through,
    )


def _continuous_ranker_oos_contract_file_signature(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    *,
    require_scores: bool,
) -> tuple:
    """Observe publication bytes; semantic validation stays with the contract owner."""
    root = Path(project_root).resolve()
    artifacts = resolve_filter_artifact_paths(root, filter_id, model_architecture, experiment_profile)
    output_dir = resolve_filter_model_output_dir(root, filter_id, model_architecture, experiment_profile)
    files = [
        artifacts.manifest_path, artifacts.model_path,
        output_dir / CONTINUOUS_RANKER_REPORT_FILENAME,
    ]
    if require_scores:
        files.append(resolve_continuous_ranker_oos_score_path(
            root, filter_id, model_architecture, experiment_profile,
        ))
    return tuple(file_content_signature(path) for path in files)


@lru_cache(maxsize=16)
def _load_continuous_ranker_oos_contract_cached(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    require_scores: bool,
    file_signature: tuple,
) -> ContinuousRankerOOSContract:
    contract = _load_continuous_ranker_oos_contract_uncached(
        project_root, filter_id, model_architecture, experiment_profile,
        require_scores=require_scores,
    )
    if file_signature != _continuous_ranker_oos_contract_file_signature(
        project_root, filter_id, model_architecture, experiment_profile,
        require_scores=require_scores,
    ):
        raise RuntimeError("Continuous ranker OOS 工件在驗證期間更新；請重新載入")
    return contract


def load_continuous_ranker_oos_contract(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    require_scores: bool = True,
) -> ContinuousRankerOOSContract:
    """Revalidate the canonical score SHA after a local publication changes."""
    signature = _continuous_ranker_oos_contract_file_signature(
        project_root, filter_id, model_architecture, experiment_profile,
        require_scores=require_scores,
    )
    return _load_continuous_ranker_oos_contract_cached(
        project_root, filter_id, model_architecture, experiment_profile,
        require_scores, signature,
    )


load_continuous_ranker_oos_contract.cache_clear = _load_continuous_ranker_oos_contract_cached.cache_clear
load_continuous_ranker_oos_contract.cache_info = _load_continuous_ranker_oos_contract_cached.cache_info


def load_continuous_ranker_oos_contract_at_paths(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    *,
    model_dir: Path,
    research_output_dir: Path,
    require_scores: bool = False,
) -> ContinuousRankerOOSContract:
    """Revalidate seed-isolated model/report bytes without canonical cache reuse.

    Robustness consumes this same complete Forward contract, never a partial
    existence-based manifest/report check. The model producer remains responsible
    for OOS SCORE creation; SOP-only reuse does not require its score CSV.
    """
    return _load_continuous_ranker_oos_contract_uncached(
        project_root, filter_id, model_architecture, experiment_profile,
        require_scores=bool(require_scores),
        model_dir_override=Path(model_dir),
        research_output_dir_override=Path(research_output_dir),
    )


def clear_continuous_ranker_oos_score_caches() -> None:
    """Invalidate every Forward contract/score cache after publisher/subprocess writes."""
    load_continuous_ranker_oos_contract.cache_clear()
    load_continuous_ranker_oos_score_table.cache_clear()
    load_continuous_ranker_oos_score_table_from_path.cache_clear()


def _validate_forward_score_columns(profile, columns) -> None:
    required = {"ticker", "date", "group_index", "model_score"}
    # The independently trained Positive binary classifier persists both
    # probabilities; missing sidecars must never silently disable admission.
    required.update(column for column in get_continuous_ranker_score_output_columns(
        profile.training_objective, score_calibration=profile.score_calibration,
    ).values() if column not in {"breakout_quality_score", "model_score"})
    if profile.training_sample_scope != TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS:
        required.add("split")
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"Continuous ranker scores缺少欄位: {missing}")


@lru_cache(maxsize=32)
def _load_continuous_ranker_oos_score_table_from_path_cached(
    score_path: str,
    experiment_profile: str,
    file_signature: tuple,
) -> pd.DataFrame:
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    path = Path(score_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到Continuous ranker scores: {path.name}")
    frame = read_breakout_quality_csv(path).copy()
    _validate_forward_score_columns(profile, frame.columns)
    if profile.training_sample_scope != TRAINING_SAMPLE_SCOPE_DAILY_ELIGIBLE_STOCK_DAYS:
        frame = frame[frame["split"].astype(str) == "oos"].copy()
        if frame.empty:
            raise ValueError("Continuous ranker scores沒有OOS rows")
    elif frame.empty:
        raise ValueError("Daily continuous ranker OOS scores不可為空")
    frame["ticker"] = frame["ticker"].astype(str)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
    frame["group_index"] = pd.to_numeric(frame["group_index"], errors="raise").astype(int)
    frame["model_score"] = pd.to_numeric(frame["model_score"], errors="raise").astype(float)
    scores = frame["model_score"].to_numpy(dtype=np.float64, copy=False)
    validate_continuous_ranker_score_values(
        scores, experiment_profile=str(experiment_profile),
        column="model_score", label="Continuous ranker OOS model_score",
    )
    for score_column in PIT_OPTIONAL_SCORE_COLUMNS:
        if score_column not in frame.columns:
            continue
        frame[score_column] = pd.to_numeric(frame[score_column], errors="raise").astype(float)
        optional_scores = frame[score_column].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(optional_scores).all() or ((optional_scores < 0.0) | (optional_scores > 1.0)).any():
            raise ValueError(
                f"Continuous ranker OOS {score_column}必須為0~1有限數值"
            )
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Continuous ranker OOS score同ticker/date必須唯一")
    available_from = str(frame["date"].min())
    available_through = str(frame["date"].max())
    frame = normalize_portfolio_score_scale(
        frame, experiment_profile=str(experiment_profile), score_column="model_score",
    )
    indexed = frame.set_index(["ticker", "date"]).sort_index()
    indexed.attrs["available_from"] = available_from
    indexed.attrs["available_through"] = available_through
    if file_signature != file_content_signature(path):
        raise RuntimeError("Continuous ranker OOS Score 在讀取期間更新；請重新載入")
    return indexed


def load_continuous_ranker_oos_score_table_from_path(
    score_path: str,
    experiment_profile: str,
) -> pd.DataFrame:
    """Read a path override with the same version-aware cache as canonical scores."""
    path = Path(score_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到Continuous ranker scores: {path.name}")
    return _load_continuous_ranker_oos_score_table_from_path_cached(
        str(path), str(experiment_profile), file_content_signature(path),
    )


load_continuous_ranker_oos_score_table_from_path.cache_clear = _load_continuous_ranker_oos_score_table_from_path_cached.cache_clear
load_continuous_ranker_oos_score_table_from_path.cache_info = _load_continuous_ranker_oos_score_table_from_path_cached.cache_info


def load_continuous_ranker_oos_score_table(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
) -> pd.DataFrame:
    root = Path(project_root).resolve()
    path = resolve_continuous_ranker_oos_score_path(
        root, filter_id, model_architecture, experiment_profile
    )
    return load_continuous_ranker_oos_score_table_from_path(
        str(path), str(experiment_profile)
    )


# The canonical accessor has no independent cache; path revisions have one owner.
load_continuous_ranker_oos_score_table.cache_clear = load_continuous_ranker_oos_score_table_from_path.cache_clear
load_continuous_ranker_oos_score_table.cache_info = load_continuous_ranker_oos_score_table_from_path.cache_info


@dataclass(frozen=True)
class VerifiedForwardScoreBinding:
    """Runtime admission evidence, issued after the service's full READY gate."""

    contract: ContinuousRankerOOSContract
    file_pins: tuple

    def verify(self, *, score_path, filter_id, model_architecture, experiment_profile):
        from core.file_integrity import file_content_signature
        expected = (str(filter_id), str(model_architecture), str(experiment_profile))
        actual = (self.contract.filter_id, self.contract.model_architecture,
                  self.contract.experiment_profile)
        if actual != expected or Path(score_path).resolve() != self.contract.score_path.resolve():
            raise ValueError("Forward score binding identity/path mismatch")
        if not self.file_pins or any(file_content_signature(Path(path)) != signature
                                     for path, signature in self.file_pins):
            raise ValueError("Forward score binding changed after READY validation")
        return self.contract


def lookup_continuous_ranker_oos_candidate_score(
    *,
    project_root: str,
    ticker: str,
    signal_date,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    score_path_override: str | None = None,
    score_column: str | None = None,
    score_binding: VerifiedForwardScoreBinding | None = None,
) -> dict[str, Any]:
    if not isinstance(score_binding, VerifiedForwardScoreBinding):
        raise ValueError("Forward score lookup requires a verified READY binding")
    score_path = (Path(score_path_override) if score_path_override is not None else
                  resolve_continuous_ranker_oos_score_path(
                      project_root, filter_id, model_architecture, experiment_profile))
    contract = score_binding.verify(
        score_path=score_path, filter_id=filter_id,
        model_architecture=model_architecture, experiment_profile=experiment_profile,
    )
    table = load_continuous_ranker_oos_score_table_from_path(
        str(score_path), str(experiment_profile)
    )
    # Catch replacement while loading too, rather than reading a newly published
    # table under the previous admission's seed/FIT contract.
    score_binding.verify(score_path=score_path, filter_id=filter_id,
                         model_architecture=model_architecture, experiment_profile=experiment_profile)
    ticker_text = str(ticker or "").strip()
    if not ticker_text:
        raise ValueError("Continuous ranker OOS lookup必須提供ticker")
    date_text = pd.Timestamp(signal_date).strftime("%Y-%m-%d")
    if contract is not None:
        available_from = str(contract.available_from)
        available_through = str(contract.available_through)
    else:
        available_from = str(table.attrs.get("available_from") or "")
        available_through = str(table.attrs.get("available_through") or "")
        if not available_from or not available_through:
            raise ValueError(
                "Continuous ranker OOS score table缺少預先計算的日期範圍metadata"
            )
    reason = ""
    score: float | None = None
    group_index: int | None = None
    if date_text < available_from or date_text > available_through:
        reason = "outside_score_period"
    else:
        key = (ticker_text, date_text)
        try:
            row = table.loc[key]
        except KeyError:
            reason = "missing_ticker_date_score"
        else:
            if isinstance(row, pd.DataFrame):
                raise ValueError(
                    f"Continuous ranker OOS lookup非唯一: ticker={ticker_text}, date={date_text}"
                )
            resolved_score_column = str(score_column or "model_score").strip()
            if resolved_score_column not in row.index:
                raise ValueError(
                    f"Continuous ranker OOS score缺少指定欄位: {resolved_score_column}"
                )
            score = float(row[resolved_score_column])
            validate_continuous_ranker_score_values(
                [score], experiment_profile=str(experiment_profile),
                column=resolved_score_column,
                label=f"Continuous ranker OOS {resolved_score_column}",
            )
            group_index = int(row["group_index"])
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    return {
        "score": score,
        "available": not bool(reason),
        "unavailable_reason": reason,
        "score_date": date_text,
        "shared_group_score": True,
        "filter_id": str(filter_id),
        "score_source": SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
        "model_architecture": str(model_architecture),
        "experiment_profile": str(experiment_profile),
        "continuous_target_id": (
            contract.continuous_target_id if contract is not None else str(profile.continuous_target_id or "")
        ),
        "model_information_cutoff": (
            contract.model_information_cutoff if contract is not None else None
        ),
        "group_index": group_index,
    }


def lookup_selection_point_in_time_candidate_score(
    *,
    project_root: str,
    ticker: str,
    signal_date,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    score_path_override: str | None = None,
    manifest_path_override: str | None = None,
    score_column: str | None = None,
) -> dict[str, Any]:
    snapshot = _REPLAY_PIT_SCORE_SNAPSHOT.get()
    lookup_key = (
        str(Path(project_root).resolve()), str(filter_id), str(model_architecture), str(experiment_profile),
        None if score_path_override is None else str(Path(score_path_override).resolve()),
        None if manifest_path_override is None else str(Path(manifest_path_override).resolve()),
    )
    if snapshot is not None and lookup_key in snapshot.lookups:
        table, available_from, available_through = snapshot.lookups[lookup_key]
        return _lookup_selection_pit_score_row(
            table=table, available_from=available_from, available_through=available_through,
            ticker=ticker, signal_date=signal_date, filter_id=filter_id,
            model_architecture=model_architecture, experiment_profile=experiment_profile,
            score_column=score_column,
        )
    contract_descriptor = ("contract", *lookup_key[:4], None)
    contract_signature = None
    if snapshot is not None and score_path_override is None:
        contract_signature = _selection_pit_contract_file_signature(*contract_descriptor[1:])
        snapshot.observe(contract_descriptor, contract_signature)
    contract = (
        None
        if score_path_override is not None
        else load_selection_point_in_time_ranking_contract(
            project_root, filter_id, model_architecture, experiment_profile
        )
    )
    table = (
        load_selection_point_in_time_score_table_from_path(
            str(score_path_override), manifest_path=manifest_path_override,
            experiment_profile=str(experiment_profile),
        )
        if score_path_override is not None
        else load_selection_point_in_time_score_table(
            project_root, filter_id, model_architecture, experiment_profile
        )
    )
    available_from = contract.available_from if contract is not None else str(table.attrs.get("available_from") or "")
    available_through = contract.available_through if contract is not None else str(table.attrs.get("available_through") or "")
    if snapshot is not None:
        if contract_signature is not None:
            snapshot.observe(contract_descriptor, _selection_pit_contract_file_signature(*contract_descriptor[1:]))
        table = table.copy(deep=True)
        snapshot.lookups[lookup_key] = (table, available_from, available_through)
    return _lookup_selection_pit_score_row(
        table=table, available_from=available_from, available_through=available_through,
        ticker=ticker, signal_date=signal_date, filter_id=filter_id,
        model_architecture=model_architecture, experiment_profile=experiment_profile,
        score_column=score_column,
    )


def _lookup_selection_pit_score_row(
    *, table, available_from, available_through, ticker, signal_date,
    filter_id, model_architecture, experiment_profile, score_column,
) -> dict[str, Any]:
    ticker_text = str(ticker or "").strip()
    if not ticker_text:
        raise ValueError("Selection PIT ranking lookup必須提供ticker")
    date_text = pd.Timestamp(signal_date).strftime("%Y-%m-%d")
    reason = ""
    score: float | None = None
    fold_id = ""
    information_cutoff = ""
    group_index: int | None = None
    if date_text < available_from or date_text > available_through:
        reason = "outside_score_period"
    else:
        key = (ticker_text, date_text)
        if key not in table.index:
            reason = "missing_ticker_date_score"
        else:
            row = table.loc[key]
            if isinstance(row, pd.DataFrame):
                raise ValueError(f"Selection PIT score lookup非唯一: ticker={ticker_text}, date={date_text}")
            resolved_score_column = str(score_column or "breakout_quality_score").strip()
            if resolved_score_column not in row.index:
                raise ValueError(
                    f"Selection PIT score缺少指定欄位: {resolved_score_column}"
                )
            score = float(row[resolved_score_column])
            validate_continuous_ranker_score_values(
                [score], experiment_profile=str(experiment_profile),
                column=resolved_score_column,
                label=f"Selection PIT {resolved_score_column}",
            )
            fold_id = str(row["fold_id"])
            information_cutoff = str(row["model_information_cutoff"])
            group_index = int(row["group_index"])
    return {
        "score": score,
        "available": not bool(reason),
        "unavailable_reason": reason,
        "score_date": date_text,
        "shared_group_score": True,
        "filter_id": str(filter_id),
        "score_source": SCORE_SOURCE_SELECTION_POINT_IN_TIME,
        "model_architecture": str(model_architecture),
        "experiment_profile": str(experiment_profile),
        "fold_id": fold_id,
        "model_information_cutoff": information_cutoff,
        "group_index": group_index,
    }


__all__ = [
    "SCORE_SOURCE_CANONICAL_RUNTIME",
    "SCORE_SOURCE_SELECTION_POINT_IN_TIME",
    "SCORE_SOURCE_CONTINUOUS_RANKER_OOS",
    "SUPPORTED_RANKING_SCORE_SOURCES",
    "ContinuousRankerOOSContract",
    "resolve_continuous_ranker_oos_score_path",
    "load_continuous_ranker_oos_contract",
    "load_continuous_ranker_oos_score_table",
    "clear_continuous_ranker_oos_score_caches",
    "clear_selection_point_in_time_ranking_contract_cache",
    "register_selection_pit_cache_invalidator",
    "lookup_continuous_ranker_oos_candidate_score",
    "SelectionPointInTimeRankingContract",
    "derive_point_in_time_model_validation_gate",
    "load_selection_point_in_time_ranking_contract",
    "validate_current_pit_score_source_lineage",
    "load_selection_point_in_time_score_table",
    "load_selection_point_in_time_score_table_from_path",
    "lookup_selection_point_in_time_candidate_score",
    "selection_pit_score_replay_snapshot",
]
