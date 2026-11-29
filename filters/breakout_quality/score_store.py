"""Canonical score table loading and runtime lookup for breakout quality filter."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import RLock

from core.file_integrity import file_content_signature

import numpy as np
import pandas as pd

from filters.breakout_quality.artifacts import (
    load_model_artifact_contract,
    load_runtime_artifact_contract,
    validate_required_high_len,
)
from filters.breakout_quality.contract import (
    DEFAULT_FILTER_ID,
    DEFAULT_UNAVAILABLE_SCORE_FILENAME,
    SCORE_COLUMN,
    SCORE_TABLE_REQUIRED_COLUMNS,
)
from filters.breakout_quality.csv_io import read_breakout_quality_csv
from filters.breakout_quality.paths import resolve_existing_filter_artifact_paths


# Non-scientific observation table: each source version still validates via the
# existing canonical manifest/SHA owner when a cache is first populated.
_runtime_score_versions: dict[tuple, tuple] = {}
_runtime_score_version_lock = RLock()
_MAX_TRACKED_RUNTIME_SCORE_SOURCES = 128  # Bound observations across transient research roots.


def _invalidate_runtime_score_cache_stack() -> None:
    load_model_artifact_contract.cache_clear()
    load_runtime_artifact_contract.cache_clear()
    _load_score_table_cached.cache_clear()
    _load_shared_group_score_table_cached.cache_clear()
    _load_unavailable_score_table_cached.cache_clear()
    _lookup_breakout_quality_candidate_score_cached.cache_clear()


def _ensure_runtime_score_cache_fresh(
    project_root: str,
    filter_id: str,
    model_architecture: str | None,
    experiment_profile: str | None,
) -> None:
    paths = resolve_existing_filter_artifact_paths(
        str(project_root), str(filter_id), model_architecture, experiment_profile,
    )
    version = (str(paths.manifest_path),) + tuple(
        file_content_signature(path) for path in (
            paths.manifest_path, paths.model_path, paths.split_path,
            paths.score_path, paths.score_path.with_name(DEFAULT_UNAVAILABLE_SCORE_FILENAME),
        )
    )
    key = (str(project_root), str(filter_id), model_architecture, experiment_profile)
    with _runtime_score_version_lock:
        previous = _runtime_score_versions.get(key)
        if previous is not None and previous != version:
            # One invalidation boundary for contracts, tables and individual
            # candidate lookups. Never keep old derived tables after publication.
            _invalidate_runtime_score_cache_stack()
        if previous is None and len(_runtime_score_versions) >= _MAX_TRACKED_RUNTIME_SCORE_SOURCES:
            # Dropping observations also evicts their dependent cached values;
            # otherwise an evicted source could return a stale table on revisit.
            _invalidate_runtime_score_cache_stack()
            _runtime_score_versions.clear()
        _runtime_score_versions[key] = version



def resolve_score_table_path(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> Path:
    contract = load_runtime_artifact_contract(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    path = contract.paths.score_path
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 breakout quality 正式 score table: {path}。"
            "正式 runtime 只接受 models/filters/breakout_quality/<filter_id>/[research_generations/<generation>/]<model_architecture>/<experiment_profile>/scores.csv 單一路徑。"
        )
    return path.resolve()


@lru_cache(maxsize=16)
def _load_score_table_cached(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    path = resolve_score_table_path(
        project_root,
        filter_id=filter_id,
        model_architecture=model_architecture,
        experiment_profile=experiment_profile,
    )
    source_paths = resolve_existing_filter_artifact_paths(
        project_root, filter_id, model_architecture, experiment_profile,
    )
    source_files = (
        source_paths.manifest_path, source_paths.score_path,
        source_paths.score_path.with_name(DEFAULT_UNAVAILABLE_SCORE_FILENAME),
    )
    before_publication = tuple(file_content_signature(source) for source in source_files)
    table = read_breakout_quality_csv(path)
    missing = sorted(set(SCORE_TABLE_REQUIRED_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"breakout quality score table 缺少欄位: {missing}; path={path}")
    table = table.copy()
    contract = load_runtime_artifact_contract(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    score_metadata = contract.manifest["score_table"]
    expected_columns = list(score_metadata["columns"])
    if list(table.columns) != expected_columns:
        raise ValueError(
            f"breakout quality score table columns 與 manifest 不一致: "
            f"manifest={expected_columns}, actual={list(table.columns)}, path={path}"
        )
    table["ticker"] = table["ticker"].astype(str)
    table["date"] = pd.to_datetime(table["date"], errors="raise").dt.strftime("%Y-%m-%d")
    table["high_len"] = table["high_len"].astype(int)
    table[SCORE_COLUMN] = pd.to_numeric(table[SCORE_COLUMN], errors="raise").astype(float)
    scores = table[SCORE_COLUMN].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError(f"breakout quality score table 含非有限分數; path={path}")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError(f"breakout quality score 必須介於 0 與 1; path={path}")
    if table.duplicated(["ticker", "date", "high_len"]).any():
        dup_count = int(table.duplicated(["ticker", "date", "high_len"]).sum())
        raise ValueError(f"breakout quality score table 有重複 key: {dup_count}; path={path}")
    observed_start = str(table["date"].min())
    observed_end = str(table["date"].max())
    expected_date_range = score_metadata["event_date_range"]
    if observed_start != str(expected_date_range["start"]) or observed_end != str(expected_date_range["end"]):
        raise ValueError(
            f"breakout quality score table 日期範圍與 manifest 不一致: "
            f"manifest={expected_date_range}, actual={{'start': {observed_start!r}, 'end': {observed_end!r}}}"
        )
    if pd.Timestamp(observed_start).date() < contract.available_from or pd.Timestamp(observed_end).date() > contract.available_through:
        raise ValueError("breakout quality score table 實際日期超出 runtime_eligibility 有效期間")

    indexed = table.set_index(["ticker", "date", "high_len"]).sort_index()
    expected_row_count = int(score_metadata["row_count"])
    if expected_row_count != len(indexed):
        raise ValueError(
            f"breakout quality score table row_count 與 manifest 不一致: "
            f"manifest={expected_row_count}, actual={len(indexed)}"
        )

    unavailable_record = contract.manifest.get("conservative_unscorable_events")
    if unavailable_record is not None:
        unavailable_path = path.with_name(DEFAULT_UNAVAILABLE_SCORE_FILENAME)
        unavailable = read_breakout_quality_csv(unavailable_path)
        expected_unavailable_columns = ["ticker", "date", "high_len", "reason"]
        if list(unavailable.columns) != expected_unavailable_columns:
            raise ValueError(
                "breakout quality unavailable score columns 與 manifest 不一致: "
                f"expected={expected_unavailable_columns}, actual={list(unavailable.columns)}"
            )
        unavailable = unavailable.copy()
        unavailable["ticker"] = unavailable["ticker"].astype(str)
        unavailable["date"] = pd.to_datetime(unavailable["date"], errors="raise").dt.strftime("%Y-%m-%d")
        unavailable["high_len"] = pd.to_numeric(unavailable["high_len"], errors="raise").astype(int)
        unavailable["reason"] = unavailable["reason"].astype(str).str.strip()
        if bool((unavailable["reason"] == "").any()):
            raise ValueError("breakout quality unavailable score reason 不可為空")
        if len(unavailable) != int(unavailable_record["row_count"]):
            raise ValueError("breakout quality unavailable score row_count 與 manifest 不一致")
        if unavailable.duplicated(["ticker", "date", "high_len"]).any():
            raise ValueError("breakout quality unavailable score table 有重複 key")
        actual_reason_counts = {
            str(key): int(value)
            for key, value in unavailable["reason"].value_counts().sort_index().items()
        }
        expected_reason_counts = {
            str(key): int(value)
            for key, value in dict(unavailable_record.get("reason_counts") or {}).items()
        }
        if actual_reason_counts != expected_reason_counts:
            raise ValueError("breakout quality unavailable score reason_counts 與 manifest 不一致")
        if not unavailable.empty:
            unavailable_index = pd.MultiIndex.from_frame(
                unavailable[["ticker", "date", "high_len"]]
            )
            fallback_scores = indexed.reindex(unavailable_index)[SCORE_COLUMN].to_numpy(
                dtype=np.float64, copy=False
            )
            if not np.isfinite(fallback_scores).all() or not bool(np.all(fallback_scores == 0.0)):
                raise ValueError(
                    "breakout quality unavailable event 必須存在於正式 score table 且保守分數為 0.0"
                )

    observed_high_lens = set(int(value) for value in indexed.index.get_level_values("high_len").unique())
    if not observed_high_lens.issubset(set(contract.high_len_values)):
        raise ValueError("breakout quality score table 含 manifest 未宣告的 high_len")
    if before_publication != tuple(file_content_signature(source) for source in source_files):
        raise RuntimeError("breakout quality score 工件在讀取期間更新；請重新載入")
    return indexed


@lru_cache(maxsize=16)
def _load_shared_group_score_table_cached(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    """Return the canonical ticker/date score table for sequence-only runtime models."""

    contract = load_runtime_artifact_contract(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    if not contract.shared_group_score_broadcast:
        raise ValueError(
            "breakout quality artifact 未宣告 shared_group_score_broadcast，"
            "不可改用 ticker/date lookup"
        )

    event_table = load_score_table(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    ).reset_index()
    score_counts = event_table.groupby(["ticker", "date"], sort=False)[SCORE_COLUMN].nunique(
        dropna=False
    )
    inconsistent = score_counts[score_counts != 1]
    if not inconsistent.empty:
        sample_keys = [
            f"{ticker}/{event_date}"
            for ticker, event_date in list(inconsistent.index[:5])
        ]
        raise ValueError(
            "breakout quality shared group score 同一 ticker/date 出現不一致分數: "
            f"group_count={len(inconsistent)}, sample={sample_keys}"
        )

    shared = (
        event_table.drop_duplicates(["ticker", "date"], keep="first")
        .set_index(["ticker", "date"])[[SCORE_COLUMN]]
        .sort_index()
    )
    return shared



@lru_cache(maxsize=16)
def _load_unavailable_score_table_cached(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    """Return validated unscorable runtime events indexed by ticker/date/high_len."""

    contract = load_runtime_artifact_contract(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    load_score_table(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    unavailable_record = contract.manifest.get("conservative_unscorable_events")
    if unavailable_record is None:
        return pd.DataFrame(columns=["reason"], index=pd.MultiIndex.from_arrays([[], [], []], names=["ticker", "date", "high_len"]))
    path = contract.paths.score_path.with_name(DEFAULT_UNAVAILABLE_SCORE_FILENAME)
    unavailable = read_breakout_quality_csv(path).copy()
    unavailable["ticker"] = unavailable["ticker"].astype(str)
    unavailable["date"] = pd.to_datetime(unavailable["date"], errors="raise").dt.strftime("%Y-%m-%d")
    unavailable["high_len"] = pd.to_numeric(unavailable["high_len"], errors="raise").astype(int)
    return unavailable.set_index(["ticker", "date", "high_len"])[["reason"]].sort_index()


def load_score_table(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    _ensure_runtime_score_cache_fresh(project_root, filter_id, model_architecture, experiment_profile)
    return _load_score_table_cached(project_root, filter_id, model_architecture, experiment_profile)


def load_shared_group_score_table(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    _ensure_runtime_score_cache_fresh(project_root, filter_id, model_architecture, experiment_profile)
    return _load_shared_group_score_table_cached(project_root, filter_id, model_architecture, experiment_profile)


def load_unavailable_score_table(
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> pd.DataFrame:
    _ensure_runtime_score_cache_fresh(project_root, filter_id, model_architecture, experiment_profile)
    return _load_unavailable_score_table_cached(project_root, filter_id, model_architecture, experiment_profile)


# Preserve the existing explicit eviction hooks used by validators/clients.
for _public, _cached in (
    (load_score_table, _load_score_table_cached),
    (load_shared_group_score_table, _load_shared_group_score_table_cached),
    (load_unavailable_score_table, _load_unavailable_score_table_cached),
):
    _public.cache_clear = _cached.cache_clear
    _public.cache_info = _cached.cache_info


def lookup_breakout_quality_candidate_score(
    *,
    project_root: str,
    ticker: str,
    signal_date,
    high_len: int,
    filter_id: str = DEFAULT_FILTER_ID,
    model_architecture: str | None = None,
    experiment_profile: str | None = None,
) -> dict:
    """Resolve one candidate score and distinguish model-scored from conservative-unscorable events."""

    ticker_text = str(ticker or "").strip()
    if not ticker_text:
        raise ValueError("breakout quality ranking lookup 必須提供 ticker")
    date_text = pd.Timestamp(signal_date).strftime("%Y-%m-%d")
    _ensure_runtime_score_cache_fresh(project_root, filter_id, model_architecture, experiment_profile)
    return dict(_lookup_breakout_quality_candidate_score_cached(
        str(project_root),
        str(filter_id),
        None if model_architecture is None else str(model_architecture),
        None if experiment_profile is None else str(experiment_profile),
        ticker_text,
        date_text,
        int(high_len),
    ))


@lru_cache(maxsize=262144)
def _lookup_breakout_quality_candidate_score_cached(
    project_root: str,
    filter_id: str,
    model_architecture: str | None,
    experiment_profile: str | None,
    ticker_text: str,
    date_text: str,
    high_len: int,
) -> dict:
    # (AI註: continuation／re-entry 會反覆查同一原始 breakout event；快取可避免重複 DataFrame lookup。)
    contract = load_runtime_artifact_contract(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    validate_required_high_len(contract, int(high_len))
    event_date = pd.Timestamp(date_text).date()
    if event_date < contract.available_from or event_date > contract.available_through:
        raise ValueError(
            "breakout quality ranking 候選日期超出正式 signal score coverage: "
            f"ticker={ticker_text}, date={date_text}, "
            f"signal_coverage={contract.available_from}~{contract.available_through}, "
            f"required_signal_start={contract.required_signal_start}, "
            f"execution_start={contract.execution_start}"
        )

    score_table = (
        load_shared_group_score_table(
            str(project_root), str(filter_id), model_architecture, experiment_profile
        )
        if contract.shared_group_score_broadcast
        else load_score_table(
            str(project_root), str(filter_id), model_architecture, experiment_profile
        )
    )
    lookup_key = (ticker_text, date_text) if contract.shared_group_score_broadcast else (ticker_text, date_text, int(high_len))
    try:
        score = float(score_table.loc[lookup_key, SCORE_COLUMN])
    except KeyError as exc:
        raise ValueError(
            "breakout quality ranking score table 缺少正式候選事件: "
            f"ticker={ticker_text}, date={date_text}, high_len={int(high_len)}"
        ) from exc
    if not np.isfinite(score):
        raise ValueError(
            "breakout quality ranking score 非有限值: "
            f"ticker={ticker_text}, date={date_text}, high_len={int(high_len)}"
        )

    unavailable = load_unavailable_score_table(
        str(project_root), str(filter_id), model_architecture, experiment_profile
    )
    unavailable_key = (ticker_text, date_text, int(high_len))
    reason = ""
    if unavailable_key in unavailable.index:
        reason_value = unavailable.loc[unavailable_key, "reason"]
        reason = str(reason_value.iloc[0] if hasattr(reason_value, "iloc") else reason_value)
    return {
        "score": score,
        "available": not bool(reason),
        "unavailable_reason": reason,
        "score_date": date_text,
        "shared_group_score": bool(contract.shared_group_score_broadcast),
        "filter_id": str(filter_id),
        "model_architecture": contract.manifest.get("model_architecture"),
        "experiment_profile": contract.manifest.get("experiment_profile"),
    }


def build_pass_condition_from_score_table(
    df: pd.DataFrame,
    *,
    ticker: str,
    high_len: int,
    score_threshold: float,
    candidate_condition: np.ndarray,
    project_root: str,
    filter_id: str = DEFAULT_FILTER_ID,
) -> np.ndarray:
    if ticker is None or str(ticker).strip() == "":
        raise ValueError("啟用 breakout quality filter 時必須提供 ticker")
    threshold = float(score_threshold)
    if not np.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError(f"breakout_quality_score_threshold 必須介於 0 與 1，收到 {score_threshold!r}")

    out = np.ones(len(df), dtype=bool)
    candidate_mask = np.asarray(candidate_condition, dtype=bool)
    if candidate_mask.shape != (len(df),):
        raise ValueError(
            f"breakout quality candidate_condition shape 不一致: expected={(len(df),)}, actual={candidate_mask.shape}"
        )
    if len(df) == 0:
        return out

    _ensure_runtime_score_cache_fresh(project_root, filter_id, None, None)
    contract = load_runtime_artifact_contract(str(project_root), str(filter_id))
    validate_required_high_len(contract, int(high_len))
    score_table = (
        load_shared_group_score_table(str(project_root), filter_id=str(filter_id))
        if contract.shared_group_score_broadcast
        else load_score_table(str(project_root), filter_id=str(filter_id))
    )
    timestamps = pd.to_datetime(df.index, errors="raise")
    after_coverage_mask = np.asarray(
        [timestamp.date() > contract.available_through for timestamp in timestamps],
        dtype=bool,
    )
    uncovered_candidate_mask = after_coverage_mask & candidate_mask
    if uncovered_candidate_mask.any():
        uncovered_dates = list(timestamps[uncovered_candidate_mask].strftime("%Y-%m-%d")[:5])
        raise ValueError(
            f"breakout quality score table 已過期且出現未覆蓋候選事件: "
            f"available_through={contract.available_through}, filter_id={filter_id}, "
            f"missing_count={int(uncovered_candidate_mask.sum())}, sample_dates={uncovered_dates}"
        )

    active_mask = np.asarray(
        [contract.available_from <= timestamp.date() <= contract.available_through for timestamp in timestamps],
        dtype=bool,
    )
    active_candidate_mask = active_mask & candidate_mask
    if not active_candidate_mask.any():
        return out

    active_dates = timestamps[active_candidate_mask].strftime("%Y-%m-%d")
    if contract.shared_group_score_broadcast:
        keys = pd.MultiIndex.from_arrays(
            [[str(ticker)] * len(active_dates), active_dates],
            names=["ticker", "date"],
        )
    else:
        keys = pd.MultiIndex.from_arrays(
            [[str(ticker)] * len(active_dates), active_dates, [int(high_len)] * len(active_dates)],
            names=["ticker", "date", "high_len"],
        )
    matched = score_table.reindex(keys)
    values = matched[SCORE_COLUMN].to_numpy(dtype=np.float64, copy=False)
    missing_mask = ~np.isfinite(values)
    if missing_mask.any():
        missing_dates = list(active_dates[missing_mask][:5])
        lookup_key = (
            "ticker/date shared group"
            if contract.shared_group_score_broadcast
            else "ticker/date/high_len event"
        )
        raise ValueError(
            f"breakout quality score table 缺少正式候選事件: ticker={ticker}, high_len={high_len}, "
            f"lookup_key={lookup_key}, missing_count={int(missing_mask.sum())}, "
            f"sample_dates={missing_dates}"
        )
    out[active_candidate_mask] = values >= threshold
    return out


__all__ = [
    "build_pass_condition_from_score_table",
    "load_score_table",
    "load_shared_group_score_table",
    "load_unavailable_score_table",
    "lookup_breakout_quality_candidate_score",
    "resolve_score_table_path",
]
