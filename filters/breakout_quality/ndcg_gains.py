"""Construct loss gains from an already isolated, legal supervision phase."""
from __future__ import annotations

import numpy as np

from core.breakout_quality_runtime import ContinuousRankerNDCGGainPolicy


def build_ndcg_gains(policy: ContinuousRankerNDCGGainPolicy | None, raw_target, source_ids):
    """Preserve NaN outside this phase and reject invalid truth without repair.

    Float64 addition/geometry preserves raw float32 target gaps near -1R and
    remains finite for extreme legal float32 gains. No statistic is estimated.
    """
    if policy is None:
        return None
    if not isinstance(policy, ContinuousRankerNDCGGainPolicy):
        raise ValueError("NDCG gains require their canonical policy")
    raw = np.asarray(raw_target, dtype=np.float64)
    ids = np.asarray(source_ids, dtype=np.int64)
    if (raw.ndim != 1 or ids.ndim != 1 or not len(ids)
            or np.any(ids < 0) or np.any(ids >= len(raw)) or len(np.unique(ids)) != len(ids)):
        raise ValueError("NDCG gains require explicit unique phase source IDs")
    source = np.zeros(len(raw), dtype=bool)
    source[ids] = True
    if not np.isnan(raw[~source]).all():
        raise ValueError("NDCG gain truth must be isolated to the legal supervision phase")
    values = raw[ids]
    if not np.isfinite(values).all():
        raise FloatingPointError("NDCG gain source must be finite")
    if (values < -1.0).any():
        raise ValueError("NDCG raw-R gain source violates the proven -1R lower bound")
    gains = np.full(raw.shape, np.nan, dtype=np.float64)
    gains[ids] = 1.0 + values
    if not np.isfinite(gains[ids]).all():
        raise FloatingPointError("NDCG gains must be finite")
    return gains
