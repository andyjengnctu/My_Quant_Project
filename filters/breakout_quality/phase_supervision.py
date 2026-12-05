"""Canonical point-in-time source boundary for continuous-ranker supervision.

The dataset's ``label_eval_end_date`` is the publication date of the complete
target contract, including every required component and the sample-universe
horizon.  In particular, a shorter component horizon does not shorten that
publication date.  Each fitting/validation phase owns its own source cohort.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from filters.breakout_quality.continuous_ranker_data import build_same_date_percentile_targets


def supervision_source_mask(raw_target: np.ndarray, source_ids: np.ndarray) -> np.ndarray:
    """Validate an explicit cohort and return its finite-target membership."""

    raw = np.asarray(raw_target, dtype=np.float32)
    ids = np.asarray(source_ids, dtype=np.int64)
    if raw.ndim != 1 or ids.ndim != 1:
        raise ValueError("supervision source/raw target must be one-dimensional")
    if np.any(ids < 0) or np.any(ids >= len(raw)) or len(np.unique(ids)) != len(ids):
        raise ValueError("supervision source IDs must be unique valid group positions")
    mask = np.zeros(len(raw), dtype=bool)
    mask[ids] = True
    return mask & np.isfinite(raw)


@dataclass(frozen=True)
class PhaseSupervision:
    phase: str
    target_id: str
    target_contract: dict[str, Any]
    cutoff: pd.Timestamp
    source_ids: np.ndarray
    consumer_ids: np.ndarray
    source_mask: np.ndarray
    raw_target: np.ndarray
    percentile_target: np.ndarray
    training_target: np.ndarray | None = None


def phase_source(group_table):
    """Optional typed as-of supervision owner; no consumer infers model IDs."""
    return group_table.attrs.get("canonical_phase_supervision_source")


def build_phase_supervision(
    group_table: pd.DataFrame,
    raw_target: np.ndarray,
    *,
    source_ids: np.ndarray,
    consumer_ids: np.ndarray,
    cutoff: str | pd.Timestamp,
    phase: str,
    target_id: str,
    target_contract: Mapping[str, Any],
) -> PhaseSupervision:
    """Isolate legal sources before any percentile/component target transform.

    Source candidates at or beyond the cutoff, including equality, cannot
    contribute.  Consumers must already be a legal subset: this boundary cannot
    silently change the producer's training membership or optimizer schedule.
    Arrays outside the phase are NaN so downstream adapters cannot reconstruct
    a full-period finite cohort accidentally.
    """

    owner = phase_source(group_table)
    if owner is not None:
        return owner.supervision(source_ids=source_ids, consumer_ids=consumer_ids,
                                 cutoff=cutoff, phase=phase, target_id=target_id,
                                 target_contract=target_contract)
    if not str(phase).strip() or not str(target_id).strip():
        raise ValueError("phase supervision requires phase and target identities")
    if not isinstance(target_contract, Mapping) or not target_contract:
        raise ValueError("phase supervision requires the canonical target/component contract")
    if cutoff is None or pd.isna(cutoff):
        raise ValueError("phase supervision requires an explicit exclusive cutoff")
    boundary = pd.Timestamp(cutoff).normalize()
    required = {"date", "label_eval_end_date"}
    if not required.issubset(group_table.columns):
        raise ValueError("phase supervision requires information and complete-target maturity dates")
    raw = np.asarray(raw_target, dtype=np.float32)
    if len(raw) != len(group_table):
        raise ValueError("phase supervision group/raw target lengths differ")
    source = supervision_source_mask(raw, source_ids)
    consumers = np.asarray(consumer_ids, dtype=np.int64)
    supervision_source_mask(raw, consumers)
    # AI: Parse only candidate source dates. Unavailable rows cannot poison a
    # legal phase through malformed future metadata, any more than through values.
    candidates = np.flatnonzero(source)
    dates = pd.to_datetime(group_table.iloc[candidates]["date"], errors="raise").dt.normalize()
    maturity = pd.to_datetime(
        group_table.iloc[candidates]["label_eval_end_date"], errors="raise"
    ).dt.normalize()
    legal = (dates < boundary) & (maturity < boundary) & (maturity >= dates)
    source[candidates] = np.asarray(legal, dtype=bool)
    if not len(consumers) or not bool(np.all(source[consumers])):
        raise ValueError(f"{phase} consumers are outside the legal pre-cutoff supervision source")
    scoped_raw = np.full(raw.shape, np.nan, dtype=np.float32)
    scoped_raw[source] = raw[source]
    # Only source rows reach the percentile owner, including their dates. This
    # also keeps unavailable information-date metadata out of phase computation.
    percentiles = np.full(raw.shape, np.nan, dtype=np.float32)
    legal_ids = np.flatnonzero(source).astype(np.int64)
    percentiles[legal_ids] = build_same_date_percentile_targets(
        scoped_raw[legal_ids], np.ones(len(legal_ids), dtype=bool),
        group_table.iloc[legal_ids]["date"].to_numpy(),
    )
    return PhaseSupervision(
        phase=str(phase), target_id=str(target_id),
        target_contract=dict(target_contract), cutoff=boundary,
        source_ids=legal_ids, consumer_ids=consumers.copy(), source_mask=source,
        raw_target=scoped_raw, percentile_target=percentiles,
    )
