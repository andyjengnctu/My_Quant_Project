"""Completed-pair cache, archived provenance, and frozen-score reuse owner."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from core.compare_csv_storage import DETAIL_NAMES, detail_exists
from core.compare_csv_reader import read_detail_csv
from core.research_orchestration import ResearchArtifactAction, ResearchArtifactPlan

from core.file_integrity import (
    canonical_json_sha256,
    compute_file_sha256,
    file_content_signature,
    load_json_object_or_none as _load_report_json,
)

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.console_report import project_relative_display_path
from core.research_orchestration import RESEARCH_ARTIFACT_BUILD_ACTIONS
from core.strategy_compare_policy import resolve_strategy_comparison_result_search_roots
from core.strategy_comparison import (
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXPECTED_PNL_FEASIBLE_ASCENT,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_FEASIBLE_ASCENT,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_NO_R0_FEASIBLE_ASCENT,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_CONSTRAINED_OPTIMAL,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_CONSTRAINED_OPTIMAL,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_SAFETY_CONSTRAINED_OPTIMAL,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_RESIDUAL_SAFETY_CONSTRAINED_OPTIMAL,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_NO_K_NO_R0_RAW_SAFETY_GATE,
    STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_NO_K_NO_R0_SAFETY_MFE_PRODUCT,
    StrategyComparisonArm,
    StrategyComparisonSettings,
    resolve_strategy_comparison_arm_param_policy,
    resolve_strategy_parameter_consumption_mode,
    strategy_comparison_param_artifact_key,
    strategy_comparison_fingerprint,
)
from filters.breakout_quality.ranking_score_store import (
    SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
    SCORE_SOURCE_SELECTION_POINT_IN_TIME,
    load_continuous_ranker_oos_score_table_from_path,
    load_selection_point_in_time_score_table_from_path,
)
from filters.breakout_quality.strategy_compare_contracts import (
    COMPARISON_MODE_SCORE_RANKING,
    STRATEGY_COMPARE_SCHEMA_VERSION as STRATEGY_COMPARE_ENGINE_SCHEMA_VERSION,
)
from filters.breakout_quality.strategy_compare_plan import ResolvedContinuousScoreBinding
from filters.breakout_quality.strategy_compare_dl_artifacts import resolve_arm_runtime_dl_source_ids
from filters.breakout_quality.strategy_score_projection import (
    primary_score_column_for_source,
    runtime_score_projection_requirements,
)
from filters.breakout_quality.strategy_result_state import resolve_strategy_result_state
from services.research.strategy_compare_pair_integrity import completed_pair_file_integrity_matches
from services.research.strategy_compare_preparation import resolve_comparison_period
from filters.breakout_quality.strategy_compare_runtime import (
    _arm_runtime_spec,
    _execution_pairs,
)
from filters.breakout_quality.strategy_compare_sources import (
    OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF,
    OPTIONAL_ENTRY_FILTER_POLICY_CURRENT,
    resolve_project_relative_path as _resolve_relative_path,
)
from filters.breakout_quality.strategy_rule_policies import ALL_RULE_FILTERS_OFF_OVERRIDES

PAIR_CACHE_LEGACY_SCHEMA_VERSION = 1
PAIR_CACHE_SCHEMA_VERSION = 2
_REPORT_READ_SCOPE = ContextVar("comparison_report_read_scope", default=None)


@contextmanager
def comparison_report_read_scope():
    """Read each historical report once for a plan, then recheck its revision.

    The private reuse readers treat these JSON objects as read-only. Neither
    parsed reports nor reuse decisions survive this operation or user input.
    Missing reports are observed too, so publication during a scan rejects it.
    """
    if _REPORT_READ_SCOPE.get() is not None:
        yield
        return
    observed = {}
    token = _REPORT_READ_SCOPE.set(observed)
    try:
        yield
    finally:
        _REPORT_READ_SCOPE.reset(token)
    for path, (revision, _payload) in observed.items():
        if file_content_signature(path) != revision:
            raise RuntimeError("Strategy comparison report changed during inspection")


def _read_json(path):
    observed = _REPORT_READ_SCOPE.get()
    if observed is None:
        return _load_report_json(path)
    path = Path(path).absolute()
    if path not in observed:
        before = file_content_signature(path)
        payload = _load_report_json(path)
        if file_content_signature(path) != before:
            raise RuntimeError("Strategy comparison report changed while reading")
        observed[path] = (before, payload)
    return observed[path][1]

def _pair_group_id(
    *,
    param_source: str,
    rule_policy: str,
    dl_id: str,
    dl_runtime_mode: str,
    arm_id: str | None = None,
) -> str:
    base = (
        f"{param_source}__{rule_policy}__{dl_id}__"
        f"{str(dl_runtime_mode).replace('-', '_')}"
    )
    canonical_arm_id = str(arm_id or "").strip()
    return base if not canonical_arm_id else f"{base}__{canonical_arm_id}"


def _pair_group_id_candidates(
    *,
    param_source: str,
    rule_policy: str,
    dl_id: str,
    dl_runtime_mode: str,
    arm_id: str,
) -> tuple[str, ...]:
    current = _pair_group_id(
        param_source=param_source,
        rule_policy=rule_policy,
        dl_id=dl_id,
        dl_runtime_mode=dl_runtime_mode,
        arm_id=arm_id,
    )
    legacy = _pair_group_id(
        param_source=param_source,
        rule_policy=rule_policy,
        dl_id=dl_id,
        dl_runtime_mode=dl_runtime_mode,
    )
    return (current, legacy) if current != legacy else (current,)


def _stored_pair_group_id(
    *,
    pairs: dict[str, Any],
    param_source: str,
    rule_policy: str,
    dl_id: str,
    dl_runtime_mode: str,
    arm_id: str,
) -> str | None:
    for candidate in _pair_group_id_candidates(
        param_source=param_source,
        rule_policy=rule_policy,
        dl_id=dl_id,
        dl_runtime_mode=dl_runtime_mode,
        arm_id=arm_id,
    ):
        if isinstance(pairs.get(candidate), dict):
            return candidate
    return None

def _replay_arm_contract(raw: dict[str, Any]) -> dict[str, Any]:
    contract = {
        "param_source": str(raw.get("param_source") or ""),
        "param_policy": raw.get("param_policy"),
        "rule_policy": str(raw.get("rule_policy") or ""),
        "dl_enabled": bool(raw.get("dl_enabled")),
        "dl_id": raw.get("dl_id"),
        "dl_runtime_mode": raw.get("dl_runtime_mode"),
    }
    # Reuse the arm owner's normal v1/Breakout defaults.  The two fields
    # affect economic execution and must not disappear from pair identity.
    entry = str(raw.get("entry_strategy") or "Breakout")
    version = int(raw.get("replay_contract_version", 1))
    if entry not in {"Breakout", "Daily"} or version < 1:
        raise ValueError("Invalid replay entry policy/version")
    if entry != "Breakout":
        contract["entry_strategy"] = entry
    if version != 1:
        contract["replay_contract_version"] = version
    runtime_options = dict(raw.get("dl_runtime_options") or {})
    if runtime_options:
        # 歷史arm沒有runtime options時維持既有pair fingerprint；
        # 只有真正新增的runtime option才進入cache identity。
        contract["dl_runtime_options"] = runtime_options
    return contract


def replay_arm_contract_matches(current: dict[str, Any], published: Any) -> bool:
    """Compare every replay input using the pair-cache identity owner."""
    if not isinstance(published, dict):
        return False
    try:
        return _replay_arm_contract(current) == _replay_arm_contract(published)
    except (TypeError, ValueError):
        return False


def _baseline_pair_group_id(*, param_source: str, param_policy: str, rule_policy: str) -> str:
    return f"{param_source}__{param_policy.replace('-', '_')}__{rule_policy}__dl_off_baseline"


def completed_pair_baseline_contract_matches(
    *, settings: StrategyComparisonSettings, off_arm: StrategyComparisonArm,
    run_payload: dict[str, Any], pair_id: str,
) -> bool:
    """Resolve the one executed baseline of this pair before checking its identity.

    Published settings contain disabled arms too. They cannot prove which
    baseline produced a completed pair. Resolve its execution owner, then the
    unique enabled baseline in that owner's effective parameter/rule group.
    """
    stored_settings = run_payload.get("settings") or {}
    pairs = run_payload.get("pairs") or {}
    if not isinstance(stored_settings, dict) or not isinstance(pairs, dict):
        return False
    pair = pairs.get(pair_id)
    if not isinstance(pair, dict):
        return False
    metadata = pair.get("metadata") or {}
    if not isinstance(metadata, dict) or str(
        metadata.get("baseline_entry_strategy") or metadata.get("entry_strategy") or "Breakout"
    ) != off_arm.entry_strategy:
        return False
    stored_arms = stored_settings.get("arms") or {}
    if not isinstance(stored_arms, dict):
        return False
    if not stored_arms:
        # Historical metadata-only baselines retain their approved implicit-v1
        # compatibility; no such record can prove a later execution version.
        return off_arm.replay_contract_version == 1

    enabled = {
        str(arm_id): raw for arm_id, raw in stored_arms.items()
        if isinstance(raw, dict) and raw.get("enabled") is True
    }

    def group(raw):
        return (
            str(raw.get("param_source") or ""),
            str(raw.get("param_policy") or stored_settings.get("param_policy") or "").strip(),
            str(raw.get("rule_policy") or ""),
        )

    executions = run_payload.get("pair_execution") or {}
    if not isinstance(executions, dict):
        return False
    owners = []
    for arm_id, raw in enabled.items():
        execution = executions.get(arm_id)
        if isinstance(execution, dict):
            path = Path(str(execution.get("current_pair_dir") or ""))
            if path.name == pair_id and path.parent.name == "pairs":
                if execution.get("action") not in {"RUN", "REUSE"}:
                    return False
                owners.append(raw)
    if not owners:
        # Older completed results identify the executed pair through the same
        # canonical group names used by the producer, before execution ledgers.
        for arm_id, raw in enabled.items():
            source, policy, rules = group(raw)
            candidates = (
                _pair_group_id_candidates(
                    param_source=source, rule_policy=rules,
                    dl_id=str(raw.get("dl_id") or ""),
                    dl_runtime_mode=str(raw.get("dl_runtime_mode") or ""), arm_id=arm_id,
                ) if raw.get("dl_enabled") else (
                    _baseline_pair_group_id(param_source=source, param_policy=policy, rule_policy=rules),
                )
            )
            if pair_id in candidates:
                owners.append(raw)
    if len(owners) != 1:
        return False
    owner_group = group(owners[0])
    if owner_group != (
        off_arm.param_source, resolve_strategy_comparison_arm_param_policy(settings, off_arm),
        off_arm.rule_policy,
    ):
        return False
    baselines = [raw for raw in enabled.values() if not raw.get("dl_enabled") and group(raw) == owner_group]
    return len(baselines) == 1 and replay_arm_contract_matches(off_arm.as_dict(), baselines[0])



def _selection_pit_projection_artifacts(
    *,
    settings_payload: dict[str, Any],
    artifact_identities: dict[str, Any],
    on_arm_payload: dict[str, Any],
) -> dict[str, Any] | None:
    requirements = runtime_score_projection_requirements(
        settings_payload=settings_payload,
        on_arm_payload=on_arm_payload,
    )
    if not requirements:
        return None
    dl_sources = dict(settings_payload.get("dl_sources") or {})
    projected: dict[str, Any] = {}
    for source_id, columns in requirements.items():
        source = dict(dl_sources.get(source_id) or {})
        if str(source.get("score_source") or "") != SCORE_SOURCE_SELECTION_POINT_IN_TIME:
            return None
        identity = dict(artifact_identities.get(f"dl:{source_id}:forward_scores") or {})
        projection_map = dict(identity.get("score_projection_sha256") or {})
        if not all(str(projection_map.get(column) or "").strip() for column in columns):
            return None
        projected[f"dl:{source_id}:forward_scores_projection"] = {
            "score_source": SCORE_SOURCE_SELECTION_POINT_IN_TIME,
            "columns": {
                column: str(projection_map[column]).strip().lower()
                for column in columns
            },
        }
    return projected


def _selection_pit_runtime_source_ids(
    *, settings_payload: dict[str, Any], on_arm_payload: dict[str, Any]
) -> set[str]:
    dl_sources = dict(settings_payload.get("dl_sources") or {})
    return {
        source_id
        for source_id in runtime_score_projection_requirements(
            settings_payload=settings_payload, on_arm_payload=on_arm_payload
        )
        if str(dict(dl_sources.get(source_id) or {}).get("score_source") or "")
        == SCORE_SOURCE_SELECTION_POINT_IN_TIME
    }


def _pair_cache_fingerprint_from_payload(
    *,
    settings_payload: dict[str, Any],
    artifact_identities: dict[str, Any],
    comparison_period: dict[str, Any],
    off_arm_payload: dict[str, Any],
    on_arm_payload: dict[str, Any],
    engine_schema_version: int,
    parameter_evaluation_sha256: str | None = None,
    dataset_generation_identity: dict[str, Any] | None = None,
    market_execution_inputs: dict[str, Any] | None = None,
) -> str:
    param_source = str(on_arm_payload.get("param_source") or "")
    dl_id = str(on_arm_payload.get("dl_id") or "")
    parameter_sources = dict(settings_payload.get("parameter_sources") or {})
    dl_sources = dict(settings_payload.get("dl_sources") or {})
    param_payload = dict(parameter_sources.get(param_source) or {})
    dl_payload = dict(dl_sources.get(dl_id) or {})

    arm_param_policy = str(
        on_arm_payload.get("param_policy") or settings_payload.get("param_policy") or ""
    ).strip()
    param_artifact_key = strategy_comparison_param_artifact_key(param_source, arm_param_policy)
    artifact_keys: list[str] = []
    trained_with = str(param_payload.get("trained_with_dl_id") or "")
    if trained_with:
        artifact_keys.extend(
            f"dl:{trained_with}:{name}"
            for name in ("model", "manifest", "forward_scores")
        )
    if str(on_arm_payload.get("dl_runtime_mode") or "") == STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXPECTED_PNL_FEASIBLE_ASCENT:
        arm_id = str(on_arm_payload.get("arm_id") or "")
        if arm_id:
            artifact_keys.append(f"runtime:{arm_id}:expected_r_calibration")
    if str(on_arm_payload.get("dl_runtime_mode") or "") in {
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_FEASIBLE_ASCENT,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_NO_R0_FEASIBLE_ASCENT,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_EXCESS_ALPHA_CONSTRAINED_OPTIMAL,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_CONSTRAINED_OPTIMAL,
    }:
        arm_id = str(on_arm_payload.get("arm_id") or "")
        if arm_id:
            artifact_keys.append(f"runtime:{arm_id}:expected_excess_r_calibration")
    if dl_id:
        dl_artifact_names = (
            ("manifest", "audit", "forward_scores")
            if str(dl_payload.get("score_source") or "") == "selection_point_in_time"
            else ("model", "manifest", "forward_scores")
        )
        artifact_keys.extend(
            f"dl:{dl_id}:{name}" for name in dl_artifact_names
        )
    safety_dl_id = ""
    safety_dl_payload = {}
    if str(on_arm_payload.get("dl_runtime_mode") or "") in {
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_SAFETY_CONSTRAINED_OPTIMAL,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_RESIDUAL_SAFETY_CONSTRAINED_OPTIMAL,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_NO_K_NO_R0_RAW_SAFETY_GATE,
        STRATEGY_DL_RUNTIME_MODE_RESOURCE_AWARE_CONTINUOUS_SCORE_NO_K_NO_R0_SAFETY_MFE_PRODUCT,
    }:
        safety_dl_id = str(
            dict(on_arm_payload.get("dl_runtime_options") or {}).get("safety_dl_id") or ""
        ).strip()
        safety_dl_payload = dict(dl_sources.get(safety_dl_id) or {})
        if safety_dl_id:
            safety_artifact_names = (
                ("manifest", "audit", "forward_scores")
                if str(safety_dl_payload.get("score_source") or "") == "selection_point_in_time"
                else ("model", "manifest", "forward_scores")
            )
            artifact_keys.extend(
                f"dl:{safety_dl_id}:{name}" for name in safety_artifact_names
            )
    positive_dl_id = str(dict(on_arm_payload.get("dl_runtime_options") or {}).get("positive_dl_id") or "").strip()
    positive_dl_payload = dict(dl_sources.get(positive_dl_id) or {})
    if positive_dl_id:
        if not positive_dl_payload or positive_dl_id == dl_id:
            raise ValueError("Invalid two-stage Positive DL source in replay fingerprint")
        names = (
            ("manifest", "audit", "forward_scores")
            if positive_dl_payload.get("score_source") == "selection_point_in_time"
            else ("model", "manifest", "forward_scores")
        )
        artifact_keys.extend(f"dl:{positive_dl_id}:{name}" for name in names)
    # A versioned FIT is an input even when the replay only consumes one PIT
    # score column. Do not let identical scores resurrect pre-upgrade trades.
    for source_id in _selection_pit_runtime_source_ids(
        settings_payload=settings_payload, on_arm_payload=on_arm_payload,
    ):
        lineage_key = f"dl:{source_id}:fit_contract"
        if lineage_key in artifact_identities:
            artifact_keys.append(lineage_key)
    projected_score_artifacts = _selection_pit_projection_artifacts(
        settings_payload=settings_payload,
        artifact_identities=artifact_identities,
        on_arm_payload=on_arm_payload,
    )
    if projected_score_artifacts is None:
        cache_schema_version = PAIR_CACHE_LEGACY_SCHEMA_VERSION
        selected_artifacts = {
            key: artifact_identities.get(key)
            for key in sorted(set(artifact_keys))
        }
    else:
        cache_schema_version = PAIR_CACHE_SCHEMA_VERSION
        runtime_selection_pit_ids = _selection_pit_runtime_source_ids(
            settings_payload=settings_payload, on_arm_payload=on_arm_payload
        )
        selected_artifacts = {
            key: artifact_identities.get(key)
            for key in sorted(set(artifact_keys))
            if not any(
                key in {
                    f"dl:{source_id}:manifest",
                    f"dl:{source_id}:audit",
                    f"dl:{source_id}:forward_scores",
                }
                for source_id in runtime_selection_pit_ids
            )
        }
        selected_artifacts.update(projected_score_artifacts)
    evaluation_param_sha = str(parameter_evaluation_sha256 or "").strip().lower()
    if not evaluation_param_sha:
        evaluation_param_sha = _artifact_identity_sha(artifact_identities.get(param_artifact_key))

    payload = {
        "cache_schema_version": cache_schema_version,
        "engine_schema_version": int(engine_schema_version),
        "dataset": settings_payload.get("dataset"),
        "comparison_period": dict(comparison_period or {}),
        "param_policy": arm_param_policy,
        "max_positions": settings_payload.get("max_positions"),
        "rotation": settings_payload.get("rotation"),
        "parameter_source": {
            "source_id": param_source,
            "path_template": param_payload.get("path_template"),
            "identity_manifest_path": param_payload.get("identity_manifest_path"),
            "trained_with_dl_id": param_payload.get("trained_with_dl_id"),
            # Result reuse is bound to the replay-effective evaluation view.
            # Physical publication lineage remains in preparation artifact identities.
            "evaluation_sha256": evaluation_param_sha,
        },
        "dl_source": {
            "dl_id": dl_id,
            "filter_id": dl_payload.get("filter_id"),
            "model_architecture": dl_payload.get("model_architecture"),
            "experiment_profile": dl_payload.get("experiment_profile"),
            "threshold": dl_payload.get("threshold"),
            "score_source": dl_payload.get("score_source"),
        },
        "positive_dl_source": (
            {
                "dl_id": positive_dl_id,
                "filter_id": positive_dl_payload.get("filter_id"),
                "model_architecture": positive_dl_payload.get("model_architecture"),
                "experiment_profile": positive_dl_payload.get("experiment_profile"),
                "threshold": positive_dl_payload.get("threshold"),
                "score_source": positive_dl_payload.get("score_source"),
            } if positive_dl_id else None
        ),
        "safety_dl_source": (
            {
                "dl_id": safety_dl_id,
                "filter_id": safety_dl_payload.get("filter_id"),
                "model_architecture": safety_dl_payload.get("model_architecture"),
                "experiment_profile": safety_dl_payload.get("experiment_profile"),
                "threshold": safety_dl_payload.get("threshold"),
                "score_source": safety_dl_payload.get("score_source"),
            }
            if safety_dl_id else None
        ),
        "off_arm": _replay_arm_contract(off_arm_payload),
        "on_arm": _replay_arm_contract(on_arm_payload),
        "artifact_identities": selected_artifacts,
    }
    if isinstance(dataset_generation_identity, dict) and dataset_generation_identity:
        payload["research_dataset_generation_identity"] = dict(dataset_generation_identity)
    if market_execution_inputs:
        payload["market_execution_inputs"] = dict(market_execution_inputs)
    return canonical_json_sha256(payload, length=16)

def _arm_parameter_evaluation_sha256(
    status: dict[str, Any], arm_id: str
) -> str:
    identity = dict(
        (status.get("resolved_arm_parameter_identities") or {}).get(str(arm_id)) or {}
    )
    return _artifact_identity_sha(identity)


def _current_pair_cache_fingerprint(
    *,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    off_arm: StrategyComparisonArm,
    on_arm: StrategyComparisonArm,
) -> str:
    return _pair_cache_fingerprint_from_payload(
        settings_payload=settings.as_dict(),
        artifact_identities=dict(status.get("artifact_identities") or {}),
        comparison_period=dict(status.get("comparison_period") or {}),
        off_arm_payload=off_arm.as_dict(),
        on_arm_payload=on_arm.as_dict(),
        engine_schema_version=STRATEGY_COMPARE_ENGINE_SCHEMA_VERSION,
        parameter_evaluation_sha256=_arm_parameter_evaluation_sha256(
            status, on_arm.arm_id
        ),
        dataset_generation_identity=(
            dict(status.get("research_dataset_generation_identity") or {}) or None
        ),
        market_execution_inputs=dict(status.get("market_execution_inputs") or {}),
    )

def _pair_cache_required_files(
    pair_dir: Path,
    *,
    on_arm: StrategyComparisonArm,
) -> tuple[Path, ...]:
    runtime_spec = _arm_runtime_spec(on_arm)
    required = [
        pair_dir / "strategy_comparison.json",
        pair_dir / "strategy_comparison.md",
        pair_dir / "yearly_returns_comparison.csv",
        pair_dir / "no_filter_equity.csv",
        pair_dir / "no_filter_trades.csv",
        pair_dir / runtime_spec["active_trades_filename"],
    ]
    if runtime_spec["comparison_mode"] == COMPARISON_MODE_SCORE_RANKING:
        required.extend([
            pair_dir / "score_ranking_equity.csv",
            pair_dir / "no_filter_daily_capacity.csv",
            pair_dir / "score_ranking_daily_capacity.csv",
            pair_dir / "no_filter_orderable_candidates.csv",
            pair_dir / "score_ranking_orderable_candidates.csv",
            pair_dir / "no_filter_selected_buys.csv",
            pair_dir / "score_ranking_selected_buys.csv",
            pair_dir / "score_ranking_execution.csv",
            pair_dir / "score_ranking_selector_trace.csv",
            pair_dir / "score_ranking_repair_search_certificate.csv",
        ])
    return tuple(required)


def _required_pair_files_present(
    pair_dir: Path, required_paths: tuple[Path, ...]
) -> bool:
    """Check required direct-child files in one fresh directory read.

    This is only a presence preflight, not integrity/reuse authorization.
    SHA256 and the complete pair file inventory are still checked later by
    ``completed_pair_file_integrity_matches``.  Directory entries retain the
    ``Path.is_file()`` follow-symlink behavior used by the old preflight.
    """
    if any(path.parent != pair_dir for path in required_paths):
        # Keep the original semantics for any future non-direct-child paths.
        return all(detail_exists(path) for path in required_paths)

    remaining = {path.name for path in required_paths}
    if not remaining:
        return True
    try:
        with os.scandir(pair_dir) as entries:
            for entry in entries:
                if entry.name not in remaining:
                    continue
                if not entry.is_file():
                    return False
                remaining.remove(entry.name)
                if not remaining:
                    return True
    except OSError:
        # Missing/unreadable pair folder cannot authorize any completed pair.
        return False
    # Only physically absent CSVs need provenance lookup. Already listed files
    # retain the single-scandir fast path, including rejection of non-files.
    return all(name in DETAIL_NAMES and detail_exists(pair_dir / name) for name in remaining)


def _pair_json_matches_recorded_result(
    pair_dir: Path, recorded_pair: dict[str, Any]
) -> bool:
    """Check the actual pair JSON against its completed-run result before REUSE.

    The run-level pair payload is the canonical published result.  Merely finding
    the pair's required filenames is insufficient: its JSON may be corrupted or
    edited independently.  Semantic JSON equality tolerates whitespace/key-order
    changes without introducing a new persisted schema or fingerprint.
    """
    actual_pair = _read_json(pair_dir / "strategy_comparison.json")
    return (
        isinstance(recorded_pair, dict)
        and isinstance(actual_pair, dict)
        and actual_pair == recorded_pair
    )


def _artifact_identity_sha(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("sha256") or "").strip().lower()

def _settings_core_matches_archived_pair(
    *,
    settings: StrategyComparisonSettings,
    stored_settings: dict[str, Any],
    on_arm: StrategyComparisonArm,
) -> bool:
    """Validate immutable replay semantics before using an archived comparator pair."""

    for field in ("dataset", "param_policy", "max_positions", "rotation"):
        if stored_settings.get(field) != settings.as_dict().get(field):
            return False

    stored_params = dict(stored_settings.get("parameter_sources") or {})
    stored_dl_sources = dict(stored_settings.get("dl_sources") or {})
    current_param = settings.parameter_sources[on_arm.param_source].as_dict()
    stored_param = dict(stored_params.get(on_arm.param_source) or {})
    if not stored_param:
        return False
    for field in ("path_template", "identity_manifest_path", "trained_with_dl_id"):
        if stored_param.get(field) != current_param.get(field):
            return False

    dl_id = str(on_arm.dl_id or "")
    if not dl_id or dl_id not in settings.dl_sources:
        return False
    current_dl = settings.dl_sources[dl_id].as_dict()
    stored_dl = dict(stored_dl_sources.get(dl_id) or {})
    if not stored_dl:
        return False
    for field in (
        "filter_id",
        "model_architecture",
        "experiment_profile",
        "threshold",
        "score_source",
    ):
        if stored_dl.get(field) != current_dl.get(field):
            return False
    return True

def _archived_pair_source_is_self_contained(
    *,
    run_artifact_identities: dict[str, Any],
    dl_id: str,
    score_source: str,
) -> bool:
    """Require immutable source provenance before reusing an archived completed pair."""

    required_names = (
        ("manifest", "audit", "forward_scores")
        if score_source == SCORE_SOURCE_SELECTION_POINT_IN_TIME
        else ("forward_scores",)
        if score_source == SCORE_SOURCE_CONTINUOUS_RANKER_OOS
        else ()
    )
    return bool(required_names) and all(
        bool(_artifact_identity_sha(run_artifact_identities.get(f"dl:{dl_id}:{name}")))
        for name in required_names
    )

def _comparison_runs_roots(*, root: Path, settings: StrategyComparisonSettings, existing_only: bool = False) -> tuple[Path, ...]:
    """Return registry-derived completed-result cache roots.

    A profile owns only its write namespace. Completed-result discovery is global
    across declaratively registered Strategy Compare namespaces and is filtered by
    the canonical result identity before reuse. Explicit ``reuse_output_roots`` are
    retained solely for legacy namespaces that are not represented by a current
    registered profile.
    """

    # AI: Registry discovery includes namespaces without physical run folders.
    # Runtime searchers consume existing folders only.  Callers that construct
    # prospective publication paths retain the complete registered list.
    # Preserve canonical resolution for present sources and probe afresh on each
    # invocation: no prior result is allowed to authorize REUSE.
    # A registered suite can expose dozens of cache namespaces, most of which
    # do not exist in a fresh workspace.  Probe shared ancestors once *within
    # this read-only discovery call* instead of stat-ing every absent descendant.
    # Deliberately do not cache across calls: a producer may publish a new run
    # between two independent cache/reuse decisions.
    observed_dirs: dict[Path, bool] = {}

    def is_observed_dir(directory: Path) -> bool:
        cached = observed_dirs.get(directory)
        if cached is not None:
            return cached
        parent = directory.parent
        parent_exists = (
            True if parent == root else is_observed_dir(parent)
        )
        exists = parent_exists and directory.is_dir()
        observed_dirs[directory] = exists
        return exists

    runs_roots: list[Path] = []
    for raw in resolve_strategy_comparison_result_search_roots(settings):
        relative = Path(str(raw))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"設定路徑必須是專案root相對路徑: {raw}")
        candidate = root / relative / "runs"
        if is_observed_dir(candidate):
            runs_roots.append(_resolve_relative_path(root, raw) / "runs")
        elif not existing_only:
            runs_roots.append(candidate)
    return tuple(runs_roots)

def _completed_reuse_run_dirs(*, root: Path, settings: StrategyComparisonSettings) -> tuple[Path, ...]:
    """Snapshot directory *candidates* for one comparison-planning decision.

    This is not a REUSE cache: no payload, manifest, hash or validity is memoized.
    Each new plan independently enumerates run folders; all candidate artifacts
    are validated against the current source bytes when consumed.
    """
    return tuple(sorted(
        (
            path
            for runs_root in _comparison_runs_roots(root=root, settings=settings, existing_only=True)
            if runs_root.is_dir()
            for path in runs_root.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name,
        reverse=True,
    ))


def _research_dataset_generation_identity_matches_current(
    *, status: dict[str, Any], run_payload: dict[str, Any] | None
) -> bool:
    """Require exact Research dataset-generation identity for completed-result reuse.

    Historical Research V1/reduced Strategy Compare results predate the explicit
    generation field, so missing-on-both-sides remains legacy-compatible.  Once a
    generation-scoped identity is present (currently promoted Research V2), a missing
    or different identity must fail closed; no score/provenance fallback may bridge it.
    """

    current_identity = dict(
        status.get("research_dataset_generation_identity") or {}
    )
    stored_identity = dict(
        (run_payload or {}).get("research_dataset_generation_identity") or {}
    )
    if not current_identity and not stored_identity:
        return True
    if not current_identity or not stored_identity:
        return False
    return stored_identity == current_identity

def _market_execution_inputs_match(*, status, run_payload):
    """AI註: economic reuse requires the same approved execution evidence.

    This gate is deliberately separate from FIT and frozen-score reuse.
    """
    current = status.get("market_execution_inputs")
    stored = (run_payload or {}).get("market_execution_inputs")
    return bool(current) and isinstance(stored, dict) and current == stored


def _versioned_replay_sources_pending(
    *, settings: StrategyComparisonSettings, status: dict[str, Any],
    on_arm: StrategyComparisonArm,
) -> tuple[str, ...]:
    """Only a verified current FIT can authorize a v2+ completed-pair REUSE.

    The legacy v1 pair-pinned-score capability remains unchanged. Primary,
    safety and Positive sources use the same runtime-dependency resolver.
    """
    artifacts = dict(status.get("artifact_identities") or {})
    rows = dict(status.get("dl_sources") or {})
    return tuple(
        source_id for source_id in resolve_arm_runtime_dl_source_ids(settings, on_arm)
        if f"dl:{source_id}:fit_contract" in artifacts
        and not bool(dict(rows.get(source_id) or {}).get("ready"))
    )


def _pair_fit_lineages_match(
    *, settings: StrategyComparisonSettings, on_arm: StrategyComparisonArm,
    current: dict[str, Any], published: dict[str, Any],
) -> bool:
    """Prevent every legacy fallback bypassing entry FIT changes."""
    return all(
        current.get(f"dl:{source_id}:fit_contract")
        == published.get(f"dl:{source_id}:fit_contract")
        for source_id in resolve_arm_runtime_dl_source_ids(settings, on_arm)
    )


def _find_reusable_pair_with_archived_source(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    off_arm: StrategyComparisonArm,
    on_arm: StrategyComparisonArm,
    run_dirs: tuple[Path, ...] | None = None,
) -> dict[str, Any] | None:
    """Reuse a completed pair when its old PIT source no longer exists locally.

    This path is intentionally narrower than normal cache reuse.  It is allowed only when
    the current parameter artifact is present and byte-identical to the completed run, the
    replay/config contracts still match, the historical run recorded complete PIT source
    identities, and every required pair output is still present.  No missing model/audit
    artifact is reconstructed or treated as READY.
    """

    if not settings.preparation.reuse_completed_results:
        return None
    if _versioned_replay_sources_pending(settings=settings, status=status, on_arm=on_arm):
        return None
    dl_id = str(on_arm.dl_id or "")
    if not dl_id or dl_id not in settings.dl_sources:
        return None
    score_source = settings.dl_sources[dl_id].score_source
    if score_source not in {
        SCORE_SOURCE_SELECTION_POINT_IN_TIME,
        SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
    }:
        return None
    dl_status = dict((status.get("dl_sources") or {}).get(dl_id) or {})
    if bool(dl_status.get("ready")):
        return None
    current_param_sha = _arm_parameter_evaluation_sha256(status, on_arm.arm_id)
    if not current_param_sha:
        return None

    comparison_period = dict(status.get("comparison_period") or {})
    if not comparison_period:
        return None
    if run_dirs is None:
        run_dirs = _completed_reuse_run_dirs(root=root, settings=settings)
    if not run_dirs:
        return None
    current_group_id = _pair_group_id(
        param_source=on_arm.param_source,
        rule_policy=on_arm.rule_policy,
        dl_id=dl_id,
        dl_runtime_mode=str(on_arm.dl_runtime_mode or ""),
        arm_id=on_arm.arm_id,
    )
    expected_off = _replay_arm_contract(off_arm.as_dict())
    expected_on = _replay_arm_contract(on_arm.as_dict())

    for run_dir in run_dirs:
        run_payload = _read_json(run_dir / "strategy_comparison.json")
        if not isinstance(run_payload, dict) or str(run_payload.get("status") or "") != "COMPLETED":
            continue
        if not _market_execution_inputs_match(status=status, run_payload=run_payload):
            continue
        if not _research_dataset_generation_identity_matches_current(
            status=status, run_payload=run_payload
        ):
            continue
        stored_settings = dict(run_payload.get("settings") or {})
        if not _settings_core_matches_archived_pair(
            settings=settings,
            stored_settings=stored_settings,
            on_arm=on_arm,
        ):
            continue
        if dict(run_payload.get("comparison_period") or {}) != comparison_period:
            continue
        stored_arms = dict(stored_settings.get("arms") or {})
        stored_off = dict(stored_arms.get(off_arm.arm_id) or {})
        stored_on = dict(stored_arms.get(on_arm.arm_id) or {})
        if not stored_off or not stored_on:
            continue
        if _replay_arm_contract(stored_off) != expected_off or _replay_arm_contract(stored_on) != expected_on:
            continue

        run_artifacts = dict(run_payload.get("artifact_identities") or {})
        if not _pair_fit_lineages_match(
            settings=settings, on_arm=on_arm,
            current=dict(status.get("artifact_identities") or {}), published=run_artifacts,
        ):
            continue
        if not _archived_pair_source_is_self_contained(
            run_artifact_identities=run_artifacts,
            dl_id=dl_id,
            score_source=score_source,
        ):
            continue

        # Archived fallback is only a substitute for artifacts that are no longer
        # available locally.  It must never override a current artifact identity
        # that explicitly proves different bytes; otherwise a changed frozen score
        # could miss the normal cache and then be incorrectly resurrected here.
        current_artifacts = dict(status.get("artifact_identities") or {})
        source_identity_names = (
            ("manifest", "audit", "forward_scores")
            if score_source == SCORE_SOURCE_SELECTION_POINT_IN_TIME
            else ("forward_scores",)
        )
        current_identity_conflict = any(
            (current_sha := _artifact_identity_sha(
                current_artifacts.get(f"dl:{dl_id}:{name}")
            ))
            and current_sha
            != _artifact_identity_sha(run_artifacts.get(f"dl:{dl_id}:{name}"))
            for name in source_identity_names
        )
        if current_identity_conflict:
            continue

        pairs = dict(run_payload.get("pairs") or {})
        stored_group_id = _stored_pair_group_id(
            pairs=pairs,
            param_source=str(stored_on.get("param_source") or ""),
            rule_policy=str(stored_on.get("rule_policy") or ""),
            dl_id=str(stored_on.get("dl_id") or ""),
            dl_runtime_mode=str(stored_on.get("dl_runtime_mode") or ""),
            arm_id=on_arm.arm_id,
        )
        if stored_group_id is None:
            continue
        pair_payload = pairs.get(stored_group_id)
        if not isinstance(pair_payload, dict):
            continue
        metadata = dict(pair_payload.get("metadata") or {})
        if int(metadata.get("schema_version") or 0) != int(STRATEGY_COMPARE_ENGINE_SCHEMA_VERSION):
            continue
        stored_param_sha = str(metadata.get("params_file_sha256") or "").strip().lower()
        if stored_param_sha != current_param_sha:
            continue
        pair_dir = run_dir / "pairs" / stored_group_id
        required_paths = _pair_cache_required_files(pair_dir, on_arm=on_arm)
        if not _required_pair_files_present(pair_dir, required_paths):
            continue
        if not _pair_json_matches_recorded_result(pair_dir, pair_payload):
            continue
        if not completed_pair_file_integrity_matches(
            run_dir=run_dir, run_payload=run_payload,
            pair_id=stored_group_id, pair_dir=pair_dir,
            required_paths=required_paths,
        ):
            continue
        try:
            stored_fingerprint = _pair_cache_fingerprint_from_payload(
                settings_payload=stored_settings,
                artifact_identities=run_artifacts,
                comparison_period=comparison_period,
                off_arm_payload=stored_off,
                on_arm_payload=stored_on,
                engine_schema_version=STRATEGY_COMPARE_ENGINE_SCHEMA_VERSION,
                parameter_evaluation_sha256=stored_param_sha,
                dataset_generation_identity=(
                    dict(run_payload.get("research_dataset_generation_identity") or {}) or None
                ),
                market_execution_inputs=dict(run_payload.get("market_execution_inputs") or {}),
            )
        except (TypeError, ValueError):
            continue
        return {
            "fingerprint": stored_fingerprint,
            "source_run_dir": run_dir,
            "source_pair_dir": pair_dir,
            "source_group_id": stored_group_id,
            "current_group_id": current_group_id,
            "source_artifact_mode": "archived_completed_pair",
            "archived_dl_id": dl_id,
        }
    return None

def _bool_values(series: pd.Series, *, fallback_non_null: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool, copy=False)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    known = normalized.isin({"true", "false", "1", "0"})
    parsed = normalized.isin({"true", "1"})
    return np.where(known.to_numpy(), parsed.to_numpy(), fallback_non_null.to_numpy())


def _legacy_pair_score_projection_matches_current(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    run_payload: dict[str, Any],
    pair_dir: Path,
    off_arm: StrategyComparisonArm,
    on_arm: StrategyComparisonArm,
    stored_settings: dict[str, Any],
    stored_off: dict[str, Any],
    stored_on: dict[str, Any],
    pair_metadata: dict[str, Any],
) -> bool:
    """Migrate a legacy whole-file PIT cache only after replay-consumed scores match.

    Old completed pairs predate per-column projection hashes.  A newly added auxiliary
    PIT column may therefore change manifest/audit/file SHA while leaving an existing
    arm's actual inputs untouched.  Reuse is permitted only when the immutable replay
    contract still matches and every score/availability value recorded in the pair's
    active orderable sidecar is identical to the current PIT source for the columns the
    arm consumes.
    """

    if not _research_dataset_generation_identity_matches_current(
        status=status, run_payload=run_payload
    ):
        return False
    if not _pair_fit_lineages_match(
        settings=settings, on_arm=on_arm,
        current=dict(status.get("artifact_identities") or {}),
        published=dict(run_payload.get("artifact_identities") or {}),
    ):
        return False
    if not _settings_core_matches_archived_pair(
        settings=settings, stored_settings=stored_settings, on_arm=on_arm
    ):
        return False
    if dict(run_payload.get("comparison_period") or {}) != dict(
        status.get("comparison_period") or {}
    ):
        return False
    if _replay_arm_contract(stored_off) != _replay_arm_contract(off_arm.as_dict()):
        return False
    if _replay_arm_contract(stored_on) != _replay_arm_contract(on_arm.as_dict()):
        return False
    current_param_sha = _arm_parameter_evaluation_sha256(status, on_arm.arm_id)
    stored_param_sha = str(pair_metadata.get("params_file_sha256") or "").strip().lower()
    if not current_param_sha or stored_param_sha != current_param_sha:
        return False

    requirements = runtime_score_projection_requirements(
        settings_payload=settings.as_dict(), on_arm_payload=on_arm.as_dict()
    )
    if not requirements:
        return False
    current_dl_sources = settings.dl_sources
    stored_dl_sources = dict(stored_settings.get("dl_sources") or {})
    source_fields = (
        "filter_id",
        "model_architecture",
        "experiment_profile",
        "threshold",
        "score_source",
    )
    for source_id in requirements:
        current_source = current_dl_sources.get(source_id)
        stored_source = dict(stored_dl_sources.get(source_id) or {})
        if current_source is None or not stored_source:
            return False
        current_source_payload = current_source.as_dict()
        if any(
            stored_source.get(field) != current_source_payload.get(field)
            for field in source_fields
        ):
            return False
        if current_source.score_source != SCORE_SOURCE_SELECTION_POINT_IN_TIME:
            return False

    sidecar_path = pair_dir / "score_ranking_orderable_candidates.csv"
    if not detail_exists(sidecar_path):
        return False
    try:
        sidecar = read_detail_csv(sidecar_path, encoding="utf-8-sig")
    except (OSError, ValueError, pd.errors.ParserError):
        return False
    if sidecar.empty or "ticker" not in sidecar.columns:
        return False
    sidecar = sidecar.copy()
    sidecar["ticker"] = sidecar["ticker"].fillna("").astype(str).str.strip()
    if bool((sidecar["ticker"] == "").any()):
        return False

    current_artifacts = dict(status.get("artifact_identities") or {})
    primary_dl_id = str(on_arm.dl_id or "").strip()
    for source_id, columns in requirements.items():
        artifact_identity = dict(
            current_artifacts.get(f"dl:{source_id}:forward_scores") or {}
        )
        raw_path = str(artifact_identity.get("path") or "").strip()
        if not raw_path:
            return False
        try:
            score_path = _resolve_relative_path(root, raw_path)
            table = load_selection_point_in_time_score_table_from_path(str(score_path))
        except (OSError, ValueError, KeyError, TypeError):
            return False

        source_payload = current_dl_sources[source_id].as_dict()
        primary_column = primary_score_column_for_source(
            str(source_payload.get("score_source") or "")
        )
        current_frame = table.reset_index()
        for score_column in columns:
            if score_column not in current_frame.columns:
                return False
            if source_id == primary_dl_id and score_column == primary_column:
                side_score_column = "breakout_quality_score"
                side_date_column = "breakout_quality_score_date"
                side_available_column = "breakout_quality_score_available"
            else:
                side_score_column = "breakout_quality_safety_score"
                side_date_column = "breakout_quality_safety_score_date"
                side_available_column = "breakout_quality_safety_score_available"
            if side_score_column not in sidecar.columns:
                return False
            date_values = (
                sidecar[side_date_column].fillna("").astype(str).str.strip()
                if side_date_column in sidecar.columns
                else pd.Series("", index=sidecar.index, dtype=object)
            )
            if "signal_date" in sidecar.columns:
                fallback_dates = sidecar["signal_date"].fillna("").astype(str).str.strip()
                date_values = date_values.mask(date_values == "", fallback_dates)
            if bool((date_values == "").any()):
                return False

            stored_scores = pd.to_numeric(sidecar[side_score_column], errors="coerce")
            stored_non_null = stored_scores.notna()
            if side_available_column in sidecar.columns:
                stored_available = _bool_values(
                    sidecar[side_available_column], fallback_non_null=stored_non_null
                )
            else:
                stored_available = stored_non_null.to_numpy(dtype=bool, copy=False)

            left = pd.DataFrame(
                {
                    "_row_id": np.arange(len(sidecar), dtype=np.int64),
                    "ticker": sidecar["ticker"].to_numpy(),
                    "date": date_values.to_numpy(),
                    "_stored_score": stored_scores.to_numpy(dtype=np.float64, copy=False),
                    "_stored_available": stored_available,
                }
            )
            right = current_frame[["ticker", "date", score_column]].rename(
                columns={score_column: "_current_score"}
            )
            merged = left.merge(
                right, on=["ticker", "date"], how="left", validate="many_to_one"
            ).sort_values("_row_id", kind="mergesort")
            current_available = merged["_current_score"].notna().to_numpy(dtype=bool)
            if not np.array_equal(
                merged["_stored_available"].to_numpy(dtype=bool), current_available
            ):
                return False
            mask = merged["_stored_available"].to_numpy(dtype=bool)
            if bool(mask.any()):
                stored_values = merged.loc[mask, "_stored_score"].to_numpy(dtype=np.float64)
                current_values = merged.loc[mask, "_current_score"].to_numpy(dtype=np.float64)
                if not np.array_equal(stored_values, current_values):
                    return False
    return True


def _find_reusable_pair(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    off_arm: StrategyComparisonArm,
    on_arm: StrategyComparisonArm,
    run_dirs: tuple[Path, ...] | None = None,
) -> dict[str, Any] | None:
    if not settings.preparation.reuse_completed_results:
        return None
    if _versioned_replay_sources_pending(settings=settings, status=status, on_arm=on_arm):
        return None
    if run_dirs is None:
        run_dirs = _completed_reuse_run_dirs(root=root, settings=settings)
    if not run_dirs:
        return None
    expected = _current_pair_cache_fingerprint(
        settings=settings,
        status=status,
        off_arm=off_arm,
        on_arm=on_arm,
    )
    current_group_id = _pair_group_id(
        param_source=on_arm.param_source,
        rule_policy=on_arm.rule_policy,
        dl_id=str(on_arm.dl_id or ""),
        dl_runtime_mode=str(on_arm.dl_runtime_mode or ""),
        arm_id=on_arm.arm_id,
    )
    for run_dir in run_dirs:
        run_payload = _read_json(run_dir / "strategy_comparison.json")
        if not isinstance(run_payload, dict):
            continue
        if str(run_payload.get("status") or "") != "COMPLETED":
            continue
        if not _market_execution_inputs_match(status=status, run_payload=run_payload):
            continue
        if not _research_dataset_generation_identity_matches_current(
            status=status, run_payload=run_payload
        ):
            continue
        stored_settings = dict(run_payload.get("settings") or {})
        stored_arms = dict(stored_settings.get("arms") or {})
        stored_off = dict(stored_arms.get(off_arm.arm_id) or {})
        stored_on = dict(stored_arms.get(on_arm.arm_id) or {})
        if not stored_off or not stored_on:
            continue
        # Both exact fingerprints and the legacy projection fallback require
        # these same arm contracts. Reject an impossible candidate before
        # walking its potentially long archived detail lineage.
        if (not replay_arm_contract_matches(off_arm.as_dict(), stored_off)
                or not replay_arm_contract_matches(on_arm.as_dict(), stored_on)):
            continue
        if dict(run_payload.get("comparison_period") or {}) != dict(status.get("comparison_period") or {}):
            continue
        if not _pair_fit_lineages_match(
            settings=settings, on_arm=on_arm,
            current=dict(status.get("artifact_identities") or {}),
            published=dict(run_payload.get("artifact_identities") or {}),
        ):
            continue
        pairs = dict(run_payload.get("pairs") or {})
        stored_group_id = _stored_pair_group_id(
            pairs=pairs,
            param_source=str(stored_on.get("param_source") or ""),
            rule_policy=str(stored_on.get("rule_policy") or ""),
            dl_id=str(stored_on.get("dl_id") or ""),
            dl_runtime_mode=str(stored_on.get("dl_runtime_mode") or ""),
            arm_id=on_arm.arm_id,
        )
        if stored_group_id is None:
            continue
        pair_payload = pairs.get(stored_group_id)
        if not isinstance(pair_payload, dict):
            continue
        metadata = dict(pair_payload.get("metadata") or {})
        pair_dir = run_dir / "pairs" / stored_group_id
        try:
            actual = _pair_cache_fingerprint_from_payload(
                settings_payload=stored_settings,
                artifact_identities=dict(run_payload.get("artifact_identities") or {}),
                comparison_period=dict(run_payload.get("comparison_period") or {}),
                off_arm_payload=stored_off,
                on_arm_payload=stored_on,
                engine_schema_version=int(
                    metadata.get("schema_version")
                    or STRATEGY_COMPARE_ENGINE_SCHEMA_VERSION
                ),
                parameter_evaluation_sha256=str(
                    metadata.get("params_file_sha256") or ""
                ),
                dataset_generation_identity=(
                    dict(run_payload.get("research_dataset_generation_identity") or {}) or None
                ),
                market_execution_inputs=dict(run_payload.get("market_execution_inputs") or {}),
            )
        except (TypeError, ValueError):
            continue
        if actual != expected and not _settings_core_matches_archived_pair(
            settings=settings, stored_settings=stored_settings, on_arm=on_arm,
        ):
            # Only the existing projection fallback can bridge a different
            # fingerprint, and it requires these exact source/core settings.
            continue
        required_paths = _pair_cache_required_files(pair_dir, on_arm=on_arm)
        if not _required_pair_files_present(pair_dir, required_paths):
            continue
        source_artifact_mode = "projection_identity"
        if actual != expected:
            if not _legacy_pair_score_projection_matches_current(
                root=root,
                settings=settings,
                status=status,
                run_payload=run_payload,
                pair_dir=pair_dir,
                off_arm=off_arm,
                on_arm=on_arm,
                stored_settings=stored_settings,
                stored_off=stored_off,
                stored_on=stored_on,
                pair_metadata=metadata,
            ):
                continue
            source_artifact_mode = "legacy_pair_runtime_score_projection_verified"
        if not _pair_json_matches_recorded_result(pair_dir, pair_payload):
            continue
        if not completed_pair_file_integrity_matches(
            run_dir=run_dir, run_payload=run_payload,
            pair_id=stored_group_id, pair_dir=pair_dir,
            required_paths=required_paths,
        ):
            continue
        return {
            "fingerprint": expected,
            "source_run_dir": run_dir,
            "source_pair_dir": pair_dir,
            "source_group_id": stored_group_id,
            "current_group_id": current_group_id,
            "source_artifact_mode": source_artifact_mode,
        }
    return _find_reusable_pair_with_archived_source(
        root=root,
        settings=settings,
        status=status,
        off_arm=off_arm,
        on_arm=on_arm,
        run_dirs=run_dirs,
    )

def _collect_replay_cache_status(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
) -> dict[str, Any]:
    pairs: dict[str, Any] = {}
    baseline_groups: dict[str, Any] = {}
    if status.get("comparison_period"):
        # One snapshot per planning call, not a process-wide cache.  Source
        # contract, pair files, hashes and manifest are still checked per arm.
        run_dirs = (
            _completed_reuse_run_dirs(root=root, settings=settings)
            if settings.preparation.reuse_completed_results
            else ()
        )
        for param_source, rule_policy, off_arm, on_arm in _execution_pairs(settings):
            entry = _find_reusable_pair(
                root=root,
                settings=settings,
                status=status,
                off_arm=off_arm,
                on_arm=on_arm,
                run_dirs=run_dirs,
            )
            pairs[on_arm.arm_id] = entry
            if entry is not None:
                baseline_groups.setdefault(
                    f"{param_source}::{resolve_strategy_comparison_arm_param_policy(settings, off_arm)}::{rule_policy}",
                    {
                        "off_arm_id": off_arm.arm_id,
                        "source_pair_dir": entry["source_pair_dir"],
                    },
                )
        # A DL-off arm can be both a displayed scientific result and the
        # baseline context of one or more DL-on arms.  Pair-cache misses must
        # never hide an already completed DL-off observation (e.g. C96 after
        # adding a new DL conversion suite).  Search every enabled DL-off arm;
        # the canonical baseline finder still validates full evaluation identity
        # and completed-run file integrity before returning evidence.
        for off_arm in (arm for arm in settings.enabled_arms if not arm.dl_enabled):
            source_pair_dir = _find_reusable_baseline_source(
                root=root, settings=settings, status=status, off_arm=off_arm,
                run_dirs=run_dirs,
            )
            if source_pair_dir is not None:
                baseline_groups.setdefault(
                    f"{off_arm.param_source}::{resolve_strategy_comparison_arm_param_policy(settings, off_arm)}::{off_arm.rule_policy}",
                    {
                        "off_arm_id": off_arm.arm_id,
                        "source_pair_dir": source_pair_dir,
                    },
                )
    plan = status.get("preparation_plan")
    action_by_key = (
        plan.action_by_key
        if isinstance(plan, ResearchArtifactPlan)
        else {}
    )
    arm_states: dict[str, Any] = {}
    for arm in settings.enabled_arms:
        pending_dl_sources = (
            _versioned_replay_sources_pending(settings=settings, status=status, on_arm=arm)
            if arm.dl_enabled else ()
        )
        parameter_dependency = action_by_key.get(f"param:{arm.param_source}")
        parameter_dependency_pending = (
            isinstance(parameter_dependency, ResearchArtifactAction)
            and parameter_dependency.action in RESEARCH_ARTIFACT_BUILD_ACTIONS
        )
        if arm.dl_enabled:
            evidence = pairs.get(arm.arm_id)
            source_dir = (
                evidence.get("source_pair_dir")
                if isinstance(evidence, dict)
                else None
            )
        else:
            group_key = (
                f"{arm.param_source}::"
                f"{resolve_strategy_comparison_arm_param_policy(settings, arm)}::"
                f"{arm.rule_policy}"
            )
            evidence = baseline_groups.get(group_key)
            source_dir = (
                evidence.get("source_pair_dir")
                if isinstance(evidence, dict)
                else None
            )
        arm_states[arm.arm_id] = resolve_strategy_result_state(
            verified_evidence=evidence if isinstance(evidence, dict) else None,
            source_dir=source_dir,
            missing_reason=f"{arm.arm_id}尚無identity一致的completed result",
            upstream_dependency_pending=parameter_dependency_pending or bool(pending_dl_sources),
            upstream_dependency_reason=(
                "等待上游DL FIT版本完成驗證／重建後重新解析: "
                + ", ".join(pending_dl_sources)
                if pending_dl_sources else
                (
                    "既有completed result僅為候選；"
                    if isinstance(evidence, dict)
                    else ""
                )
                + f"等待上游Params完成{parameter_dependency.action}後重新解析，屆時才決定REUSE/RUN"
                if parameter_dependency_pending
                else "upstream scientific dependency pending re-resolution"
            ),
        ).as_dict()
    return {
        "pairs": pairs,
        "baseline_groups": baseline_groups,
        "arm_states": arm_states,
    }

def _apply_completed_pair_dependency_waivers(
    *,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    replay_cache: dict[str, Any],
) -> dict[str, Any]:
    """Do not require DL source artifacts when every dependent arm reuses a completed pair."""

    pairs = dict(replay_cache.get("pairs") or {})
    plan: ResearchArtifactPlan = status["preparation_plan"]
    pending_param_dependencies = {
        dependency
        for action in plan.actions
        if action.artifact_key.startswith("param:")
        and action.action in RESEARCH_ARTIFACT_BUILD_ACTIONS
        for dependency in action.dependencies
        if dependency.startswith("dl:")
    }
    waived_dl_ids: set[str] = set()
    for dl_id, source_row in dict(status.get("dl_sources") or {}).items():
        if bool(source_row.get("ready")):
            continue
        dependent_arms = tuple(
            arm
            for arm in settings.enabled_arms
            if arm.dl_enabled and str(arm.dl_id or "") == str(dl_id)
        )
        if not dependent_arms:
            continue
        if any(
            dependency.startswith(f"dl:{dl_id}:")
            for dependency in pending_param_dependencies
        ):
            continue
        if all(isinstance(pairs.get(arm.arm_id), dict) for arm in dependent_arms):
            waived_dl_ids.add(str(dl_id))
    if not waived_dl_ids:
        status["replay_cache"] = replay_cache
        return status

    rewritten_actions: list[ResearchArtifactAction] = []
    for item in plan.actions:
        parts = item.artifact_key.split(":")
        dl_id = parts[1] if len(parts) >= 2 and parts[0] == "dl" else None
        if dl_id in waived_dl_ids:
            rewritten_actions.append(
                ResearchArtifactAction(
                    action_id=item.action_id,
                    artifact_key=item.artifact_key,
                    action="REUSE",
                    builder_type=None,
                    description=(
                        "本次使用此DL的arms全部重用identity一致的completed pair；"
                        "目前執行不需要模型／manifest／report／score source"
                    ),
                    path=item.path,
                    dependencies=item.dependencies,
                    producer_work_type="existing_artifact",
                    execution_priority=item.execution_priority,
                )
            )
        else:
            rewritten_actions.append(item)

    rewritten_plan = ResearchArtifactPlan.from_actions(rewritten_actions)
    status = dict(status)
    status["preparation_plan"] = rewritten_plan
    status["overall_status"] = rewritten_plan.overall_status
    status["comparison_ready"] = rewritten_plan.overall_status == "READY"
    status["replay_cache"] = replay_cache
    status["completed_pair_dependency_waivers"] = sorted(waived_dl_ids)
    for dl_id in waived_dl_ids:
        row = dict(status["dl_sources"][dl_id])
        row["status"] = "COMPLETED_PAIR_REUSE"
        row["required_for_current_execution"] = False
        files = {}
        for key, file_row in dict(row.get("files") or {}).items():
            updated = dict(file_row)
            updated["action"] = "REUSE"
            updated["required_for_current_execution"] = False
            files[key] = updated
        row["files"] = files
        status["dl_sources"][dl_id] = row
    return status

def _file_sha256(path: Path) -> str:
    """Retain the existing score-reuse test seam; hash bytes via the Core SSOT."""
    return compute_file_sha256(path)

def _resolve_pair_pinned_score_path(
    *,
    root: Path,
    raw_path: Any,
) -> Path | None:
    """Resolve an archived/current score path only when it remains inside project root."""

    text = str(raw_path or "").strip()
    if not text:
        return None
    candidate = Path(text)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved

def _historical_continuous_score_provenance_entries(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    dl_id: str,
) -> tuple[dict[str, Any], ...]:
    """Find completed pairs that can prove one historical continuous-score artifact.

    Source provenance is independent of current profile membership.  A retired
    compatibility arm may therefore prove the exact frozen score used by a current
    arm, provided the DL identity and recorded score SHA remain identical.
    """

    source = settings.dl_sources.get(str(dl_id))
    if source is None or source.score_source != SCORE_SOURCE_CONTINUOUS_RANKER_OOS:
        return ()
    current_identity = source.as_dict()
    output: list[dict[str, Any]] = []
    seen: set[tuple[Path, str]] = set()
    run_dirs = sorted(
        (
            path
            for runs_root in _comparison_runs_roots(root=root, settings=settings, existing_only=True)
            if runs_root.is_dir()
            for path in runs_root.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name,
        reverse=True,
    )
    for run_dir in run_dirs:
        payload = _read_json(run_dir / "strategy_comparison.json")
        if not isinstance(payload, dict) or str(payload.get("status") or "") != "COMPLETED":
            continue
        stored_settings = dict(payload.get("settings") or {})
        stored_source = dict((stored_settings.get("dl_sources") or {}).get(str(dl_id)) or {})
        if not stored_source:
            continue
        if any(
            stored_source.get(field) != current_identity.get(field)
            for field in (
                "filter_id",
                "model_architecture",
                "experiment_profile",
                "threshold",
                "score_source",
            )
        ):
            continue
        archived_identity = dict(
            (payload.get("artifact_identities") or {}).get(
                f"dl:{dl_id}:forward_scores"
            )
            or {}
        )
        if not _artifact_identity_sha(archived_identity):
            continue

        stored_arms = dict(stored_settings.get("arms") or {})
        pairs = dict(payload.get("pairs") or {})
        for arm_id, raw_arm in stored_arms.items():
            arm = dict(raw_arm or {})
            if not bool(arm.get("dl_enabled")) or str(arm.get("dl_id") or "") != str(dl_id):
                continue
            source_group_id = _stored_pair_group_id(
                pairs=pairs,
                param_source=str(arm.get("param_source") or ""),
                rule_policy=str(arm.get("rule_policy") or ""),
                dl_id=str(dl_id),
                dl_runtime_mode=str(arm.get("dl_runtime_mode") or ""),
                arm_id=str(arm_id),
            )
            if source_group_id is None:
                continue
            pair_payload = pairs.get(source_group_id)
            if not isinstance(pair_payload, dict):
                continue
            key = (run_dir, source_group_id)
            if key in seen:
                continue
            seen.add(key)
            output.append(
                {
                    "source_run_dir": run_dir,
                    "source_pair_dir": run_dir / "pairs" / source_group_id,
                    "source_group_id": source_group_id,
                    "provenance_arm_id": str(arm_id),
                    "source_artifact_mode": "historical_completed_pair_provenance",
                }
            )
    return tuple(output)

def _continuous_score_provenance_entries(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    replay_cache: dict[str, Any],
    dl_id: str,
) -> tuple[dict[str, Any], ...]:
    """Return completed-pair provenance independently of active-arm membership.

    Current profile membership determines artifact demand, not artifact existence.
    Any formally completed pair can prove the same frozen DL source when its archived
    identity and score SHA pass the resolver checks below.
    """

    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in dict(replay_cache.get("pairs") or {}).values():
        if not isinstance(raw, dict):
            continue
        key = (
            str(raw.get("source_run_dir") or ""),
            str(raw.get("source_group_id") or ""),
        )
        if not all(key) or key in seen:
            continue
        seen.add(key)
        output.append(raw)
    for raw in _historical_continuous_score_provenance_entries(
        root=root,
        settings=settings,
        dl_id=str(dl_id),
    ):
        key = (
            str(raw.get("source_run_dir") or ""),
            str(raw.get("source_group_id") or ""),
        )
        if not all(key) or key in seen:
            continue
        seen.add(key)
        output.append(raw)
    return tuple(output)

def _resolve_completed_pair_continuous_score_binding(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    replay_cache: dict[str, Any],
    dl_id: str,
    diagnostics: list[str] | None = None,
) -> ResolvedContinuousScoreBinding | None:
    """Resolve one frozen OOS score file pinned by a reusable completed pair.

    This is deliberately score-only.  It never rebuilds a model and never derives a
    score universe from replay candidate/trade outputs.  The score CSV must still exist
    byte-for-byte and its SHA must match the completed pair provenance.

    Recovery checks the archived artifact-identity path first, then the current
    canonical path.  This keeps a completed pair reusable when a later config/path
    migration changes where the canonical loader looks, without weakening provenance.
    """

    def note(message: str) -> None:
        if diagnostics is not None:
            diagnostics.append(str(message))

    source = settings.dl_sources.get(str(dl_id))
    if source is None or source.score_source != SCORE_SOURCE_CONTINUOUS_RANKER_OOS:
        note("SOURCE_NOT_CONTINUOUS_OOS")
        return None
    provenance_entries = _continuous_score_provenance_entries(
        root=root,
        settings=settings,
        replay_cache=replay_cache,
        dl_id=str(dl_id),
    )
    if not provenance_entries:
        note("NO_COMPLETED_PAIR_PROVENANCE")
        return None

    source_row = dict((status.get("dl_sources") or {}).get(str(dl_id)) or {})
    score_row = dict((source_row.get("files") or {}).get("forward_scores") or {})
    current_score_display_path = str(score_row.get("path") or "").strip()

    current_identity = source.as_dict()
    current_period = dict(status.get("comparison_period") or {})
    current_start = str(current_period.get("start") or "")
    current_end = str(current_period.get("end") or "")

    for entry in provenance_entries:
        run_dir = Path(str(entry.get("source_run_dir") or "")).resolve()
        payload = _read_json(run_dir / "strategy_comparison.json")
        if not isinstance(payload, dict) or str(payload.get("status") or "") != "COMPLETED":
            note("COMPLETED_PAIR_REPORT_INVALID")
            continue
        if not _research_dataset_generation_identity_matches_current(
            status=status, run_payload=payload
        ):
            note("COMPLETED_PAIR_DATASET_GENERATION_MISMATCH")
            continue
        stored_settings = dict(payload.get("settings") or {})
        stored_source = dict((stored_settings.get("dl_sources") or {}).get(str(dl_id)) or {})
        if not stored_source:
            note("COMPLETED_PAIR_DL_SOURCE_MISSING")
            continue
        if any(
            stored_source.get(field) != current_identity.get(field)
            for field in (
                "filter_id",
                "model_architecture",
                "experiment_profile",
                "threshold",
                "score_source",
            )
        ):
            note("COMPLETED_PAIR_DL_IDENTITY_MISMATCH")
            continue

        archived_identity = dict(
            (payload.get("artifact_identities") or {}).get(
                f"dl:{dl_id}:forward_scores"
            )
            or {}
        )
        archived_sha = _artifact_identity_sha(archived_identity)
        if not archived_sha:
            note("COMPLETED_PAIR_SCORE_SHA_MISSING")
            continue

        candidate_specs = (
            ("archived_artifact_identity", archived_identity.get("path")),
            ("current_canonical_path", current_score_display_path),
        )
        candidate_paths: list[tuple[str, Path]] = []
        seen_paths: set[Path] = set()
        for path_source, raw_path in candidate_specs:
            score_path = _resolve_pair_pinned_score_path(
                root=root,
                raw_path=raw_path,
            )
            if score_path is None or score_path in seen_paths:
                continue
            seen_paths.add(score_path)
            candidate_paths.append((path_source, score_path))
        if not candidate_paths:
            note("NO_PROJECT_SCOPED_SCORE_PATH")
            continue

        stored_period = dict(payload.get("comparison_period") or {})
        stored_start = str(stored_period.get("start") or "")
        stored_end = str(stored_period.get("end") or "")
        if not stored_start or not stored_end:
            note("COMPLETED_PAIR_PERIOD_MISSING")
            continue

        source_group_id = str(entry.get("source_group_id") or "").strip()
        pair_payload = dict((payload.get("pairs") or {}).get(source_group_id) or {})
        pair_metadata = dict(pair_payload.get("metadata") or {})
        pair_period = dict(pair_metadata.get("comparison_period") or {})
        archived_coverage = dict(pair_metadata.get("score_signal_coverage") or {})
        archived_required_start = str(archived_coverage.get("required_start") or "").strip()
        archived_first_scored_event = str(archived_coverage.get("first_scored_event") or "").strip()
        archived_available_through = str(archived_coverage.get("available_through") or "").strip()
        if not (
            source_group_id
            and pair_payload
            and archived_required_start
            and archived_first_scored_event
            and archived_available_through
        ):
            note("COMPLETED_PAIR_SCORE_COVERAGE_MISSING")
            continue
        if not (
            archived_required_start <= archived_first_scored_event <= archived_available_through
        ):
            note("COMPLETED_PAIR_SCORE_COVERAGE_INVALID")
            continue
        if pair_period and (
            str(pair_period.get("start") or "") != archived_required_start
            or str(pair_period.get("end") or "") != archived_available_through
        ):
            note("COMPLETED_PAIR_SCORE_COVERAGE_PERIOD_MISMATCH")
            continue
        if stored_start != archived_required_start or stored_end != archived_available_through:
            note("COMPLETED_RUN_SCORE_COVERAGE_PERIOD_MISMATCH")
            continue
        if current_start and current_start != archived_required_start:
            note("CURRENT_PERIOD_START_DIFFERS_FROM_COMPLETED_PAIR")
            continue
        if current_end and current_end != archived_available_through:
            note("CURRENT_PERIOD_END_DIFFERS_FROM_COMPLETED_PAIR")
            continue

        for path_source, score_path in candidate_paths:
            if not score_path.is_file():
                note(f"SCORE_FILE_MISSING:{path_source}")
                continue
            actual_sha = _file_sha256(score_path)
            if actual_sha != archived_sha:
                note(f"SCORE_SHA_MISMATCH:{path_source}")
                continue
            try:
                table = load_continuous_ranker_oos_score_table_from_path(
                    str(score_path),
                    str(source.experiment_profile),
                )
            except (OSError, ValueError, KeyError, TypeError):
                note(f"SCORE_TABLE_INVALID:{path_source}")
                continue
            available_from = str(table.attrs.get("available_from") or "")
            available_through = str(table.attrs.get("available_through") or "")
            if not available_from or not available_through:
                note(f"SCORE_PERIOD_METADATA_MISSING:{path_source}")
                continue
            if (
                available_from != archived_first_scored_event
                or available_through != archived_available_through
            ):
                note(f"SCORE_SIGNAL_COVERAGE_MISMATCH:{path_source}")
                continue
            note(f"REUSE_OK:{path_source}")
            return ResolvedContinuousScoreBinding(
                score_path=score_path,
                sha256=actual_sha,
                available_from=available_from,
                available_through=available_through,
                execution_start=archived_required_start,
                provenance_run_dir=run_dir,
                provenance_pair_dir=Path(
                    str(entry.get("source_pair_dir") or "")
                ).resolve(),
                path_source=path_source,
                archived_path=str(archived_identity.get("path") or ""),
                current_canonical_path=current_score_display_path,
            )
    return None

def _completed_pair_pinned_continuous_score(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    replay_cache: dict[str, Any],
    dl_id: str,
    diagnostics: list[str] | None = None,
) -> dict[str, Any] | None:
    """Compatibility projection of the typed frozen-score artifact resolver."""

    binding = _resolve_completed_pair_continuous_score_binding(
        root=root,
        settings=settings,
        status=status,
        replay_cache=replay_cache,
        dl_id=dl_id,
        diagnostics=diagnostics,
    )
    return None if binding is None else binding.as_dict()

def _apply_completed_pair_frozen_score_reuse(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    replay_cache: dict[str, Any],
) -> dict[str, Any]:
    """Allow a new continuous-score arm to reuse pair-pinned frozen scores.

    A completed comparison can prove the exact SHA of the frozen score artifact even
    when the historical model/report files have since been retired.  This waiver is
    valid only when at least one arm with the same DL source is cached, at least one
    arm still needs to RUN, and either the archived artifact-identity path or current
    canonical score path still exists byte-identically.
    """

    pairs = dict(replay_cache.get("pairs") or {})
    overrides: dict[str, Any] = {}
    reuse_diagnostics: dict[str, list[str]] = {}
    for dl_id, source_row in dict(status.get("dl_sources") or {}).items():
        if bool(source_row.get("ready")):
            continue
        source = settings.dl_sources.get(str(dl_id))
        if source is None or source.score_source != SCORE_SOURCE_CONTINUOUS_RANKER_OOS:
            continue
        dependent_arms = tuple(
            arm
            for arm in settings.enabled_arms
            if arm.dl_enabled and str(arm.dl_id or "") == str(dl_id)
        )
        if not dependent_arms:
            continue
        if all(isinstance(pairs.get(arm.arm_id), dict) for arm in dependent_arms):
            continue
        diagnostics: list[str] = []
        binding = _resolve_completed_pair_continuous_score_binding(
            root=root,
            settings=settings,
            status=status,
            replay_cache=replay_cache,
            dl_id=str(dl_id),
            diagnostics=diagnostics,
        )
        reuse_diagnostics[str(dl_id)] = diagnostics
        if binding is not None:
            overrides[str(dl_id)] = binding.as_dict()

    if not overrides and not reuse_diagnostics:
        return status

    plan: ResearchArtifactPlan = status["preparation_plan"]
    rewritten_actions: list[ResearchArtifactAction] = []
    for item in plan.actions:
        parts = item.artifact_key.split(":")
        dl_id = parts[1] if len(parts) >= 3 and parts[0] == "dl" else None
        artifact_name = parts[2] if len(parts) >= 3 and parts[0] == "dl" else None
        if dl_id in overrides and artifact_name in {"model", "manifest", "report"}:
            rewritten_actions.append(
                ResearchArtifactAction(
                    action_id=item.action_id,
                    artifact_key=item.artifact_key,
                    action="NOT_REQUIRED",
                    builder_type=None,
                    description=(
                        "新arm直接重用completed pair以SHA釘住的frozen Forward score；"
                        "目前策略執行不需要歷史模型／manifest／report"
                    ),
                    path=item.path,
                    dependencies=item.dependencies,
                    producer_work_type="existing_artifact",
                    execution_priority=item.execution_priority,
                )
            )
        elif dl_id in overrides and artifact_name == "forward_scores":
            source_info = overrides[dl_id]
            rewritten_actions.append(
                ResearchArtifactAction(
                    action_id=item.action_id,
                    artifact_key=item.artifact_key,
                    action="REUSE",
                    builder_type=None,
                    description=(
                        "重用既有completed pair以artifact identity path + SHA驗證的"
                        f"frozen OOS continuous scores（{source_info['path_source']}）"
                    ),
                    path=project_relative_display_path(
                        Path(source_info["score_path"]), project_root=root
                    ),
                    dependencies=(),
                    producer_work_type="existing_artifact",
                    execution_priority=item.execution_priority,
                )
            )
        elif dl_id in reuse_diagnostics and item.action == "BLOCKED":
            unique_codes = tuple(dict.fromkeys(reuse_diagnostics[dl_id]))
            diagnostic_text = ",".join(unique_codes[:6]) or "UNKNOWN"
            rewritten_actions.append(
                ResearchArtifactAction(
                    action_id=item.action_id,
                    artifact_key=item.artifact_key,
                    action=item.action,
                    builder_type=item.builder_type,
                    description=(
                        "completed pair存在，但frozen-score provenance recovery未通過："
                        f"{diagnostic_text}；"
                        "Strategy Compare不重訓；若archived/current score皆不可驗證，"
                        "請由模型訓練工作類型恢復正式frozen score"
                    ),
                    path=item.path,
                    dependencies=item.dependencies,
                    producer_work_type=item.producer_work_type,
                    execution_priority=item.execution_priority,
                )
            )
        else:
            rewritten_actions.append(item)

    rewritten_plan = ResearchArtifactPlan.from_actions(rewritten_actions)
    updated = dict(status)
    updated["preparation_plan"] = rewritten_plan
    updated["overall_status"] = rewritten_plan.overall_status
    updated["comparison_ready"] = rewritten_plan.overall_status == "READY"
    updated["continuous_score_reuse_diagnostics"] = {
        dl_id: list(values) for dl_id, values in reuse_diagnostics.items()
    }
    if not overrides:
        return updated

    updated["continuous_score_overrides"] = {
        dl_id: {
            "score_path": str(value["score_path"]),
            "sha256": value["sha256"],
            "available_from": value["available_from"],
            "available_through": value["available_through"],
            "execution_start": value["execution_start"],
            "provenance_run_dir": str(value["provenance_run_dir"]),
            "provenance_pair_dir": str(value["provenance_pair_dir"]),
            "path_source": value["path_source"],
            "archived_path": value["archived_path"],
            "current_canonical_path": value["current_canonical_path"],
        }
        for dl_id, value in overrides.items()
    }
    artifact_identities = dict(updated.get("artifact_identities") or {})
    for dl_id, value in overrides.items():
        row = dict(updated["dl_sources"][dl_id])
        row["ready"] = True
        row["status"] = "COMPLETED_PAIR_PINNED_FROZEN_SCORE"
        row["required_for_current_execution"] = True
        files = {}
        display_score_path = project_relative_display_path(
            Path(value["score_path"]), project_root=root
        )
        for key, file_row in dict(row.get("files") or {}).items():
            file_updated = dict(file_row)
            if key == "forward_scores":
                file_updated.update({
                    "ready": True,
                    "status": "READY_BY_COMPLETED_PAIR_SHA",
                    "action": "REUSE",
                    "sha256": value["sha256"],
                    "path": display_score_path,
                    "required_for_current_execution": True,
                    "path_source": value["path_source"],
                })
            else:
                file_updated.update({
                    "action": "NOT_REQUIRED",
                    "required_for_current_execution": False,
                })
            files[key] = file_updated
        row["files"] = files
        updated["dl_sources"][dl_id] = row
        artifact_identities[f"dl:{dl_id}:forward_scores"] = {
            "path": display_score_path,
            "sha256": value["sha256"],
            "status": "READY_BY_COMPLETED_PAIR_SHA",
            "path_source": value["path_source"],
        }
    updated["artifact_identities"] = artifact_identities

    # Preparation resolves the common period before completed-pair score recovery.
    # When every required continuous source is historical-only, that first pass has
    # no runtime period and legitimately returns ``None``.  Recovery has now restored
    # the exact execution coverage, so resolve the period again through the same SSOT
    # used by preparation instead of maintaining a second date-intersection rule here.
    if not dict(updated.get("comparison_period") or {}):
        recovered_runtime_periods = {
            str(dl_id): (
                str(value["execution_start"]),
                str(value["available_through"]),
            )
            for dl_id, value in overrides.items()
        }
        comparison_start, comparison_end, comparison_period_source = (
            resolve_comparison_period(
                settings=settings,
                runtime_periods=recovered_runtime_periods,
            )
        )
        if comparison_start is not None and comparison_end is not None:
            updated["comparison_period"] = {
                "start": comparison_start,
                "end": comparison_end,
            }
            updated["comparison_period_source"] = comparison_period_source

    updated["config_fingerprint"] = strategy_comparison_fingerprint(
        settings,
        artifact_identities=artifact_identities,
    )
    return updated

def _find_reusable_baseline_source(
    *,
    root: Path,
    settings: StrategyComparisonSettings,
    status: dict[str, Any],
    off_arm: StrategyComparisonArm,
    run_dirs: tuple[Path, ...] | None = None,
) -> Path | None:
    if not settings.preparation.reuse_completed_results:
        return None
    comparison_period = dict(status.get("comparison_period") or {})
    if not comparison_period:
        return None
    expected_param_sha = _arm_parameter_evaluation_sha256(status, off_arm.arm_id)
    if not expected_param_sha:
        return None
    all_off = off_arm.rule_policy == "all_off"
    expected = {
        "dataset": settings.dataset,
        "params_file_sha256": expected_param_sha,
        "requested_param_policy": resolve_strategy_comparison_arm_param_policy(settings, off_arm),
        "param_evaluation_mode": resolve_strategy_parameter_consumption_mode(
            settings.parameter_sources[off_arm.param_source]
        ),
        "optional_entry_filter_policy": (
            OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF
            if all_off
            else OPTIONAL_ENTRY_FILTER_POLICY_CURRENT
        ),
        "shared_param_overrides": (
            dict(ALL_RULE_FILTERS_OFF_OVERRIDES) if all_off else {}
        ),
        "max_positions": int(settings.max_positions),
        "enable_rotation": settings.rotation == "on",
        "comparison_period": comparison_period,
    }
    if run_dirs is None:
        run_dirs = _completed_reuse_run_dirs(root=root, settings=settings)
    required_names = (
        "strategy_comparison.json",
        "strategy_comparison.md",
        "yearly_returns_comparison.csv",
        "no_filter_equity.csv",
        "no_filter_trades.csv",
        "no_filter_daily_capacity.csv",
        "no_filter_orderable_candidates.csv",
    )
    for run_dir in run_dirs:
        run_payload = _read_json(run_dir / "strategy_comparison.json")
        # Archived roots may contain interrupted runs with pair-local files but
        # no completed run-level publication.  Never treat those as reusable.
        if not isinstance(run_payload, dict) or str(run_payload.get("status") or "") != "COMPLETED":
            continue
        if not _market_execution_inputs_match(status=status, run_payload=run_payload):
            continue
        if not _research_dataset_generation_identity_matches_current(
            status=status,
            run_payload=run_payload,
        ):
            continue
        pairs_root = run_dir / "pairs"
        if not pairs_root.is_dir():
            continue
        for pair_dir in sorted(
            (path for path in pairs_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        ):
            payload = _read_json(pair_dir / "strategy_comparison.json")
            if not isinstance(payload, dict) or not dict(payload.get("no_filter") or {}):
                continue
            recorded_pairs = run_payload.get("pairs")
            if not isinstance(recorded_pairs, dict) or not _pair_json_matches_recorded_result(
                pair_dir, recorded_pairs.get(pair_dir.name)
            ):
                continue
            if not completed_pair_baseline_contract_matches(
                settings=settings, off_arm=off_arm, run_payload=run_payload, pair_id=pair_dir.name,
            ):
                continue
            metadata = dict(payload.get("metadata") or {})
            actual = {
                "dataset": str(metadata.get("dataset") or ""),
                "params_file_sha256": str(metadata.get("params_file_sha256") or ""),
                "requested_param_policy": str(metadata.get("requested_param_policy") or ""),
                "param_evaluation_mode": str(metadata.get("param_evaluation_mode") or ""),
                "optional_entry_filter_policy": str(
                    metadata.get("optional_entry_filter_policy") or ""
                ),
                "shared_param_overrides": dict(metadata.get("shared_param_overrides") or {}),
                "max_positions": int(metadata.get("max_positions") or 0),
                "enable_rotation": bool(metadata.get("enable_rotation")),
                "comparison_period": dict(metadata.get("comparison_period") or {}),
            }
            if actual != expected:
                continue
            required_paths = tuple(pair_dir / name for name in required_names)
            if all(detail_exists(path) for path in required_paths) and completed_pair_file_integrity_matches(
                run_dir=run_dir, run_payload=run_payload,
                pair_id=pair_dir.name, pair_dir=pair_dir,
                required_paths=required_paths,
            ):
                return pair_dir
    return None
