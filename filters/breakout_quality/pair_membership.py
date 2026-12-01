"""Canonical price-only membership adapter for endpoint-supervised pairs.

The lazy daily bank retains the same sanitized price frames and policy signed
by the Dataset/FIT contract. No labels, scores, optimizer parameters, candidate
cache, or portfolio state are accepted by this adapter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.breakout_quality_runtime import ContinuousRankerPairMembershipPolicy
from filters.breakout_quality.features import build_candidate_event_positions


def build_pair_membership(policy: ContinuousRankerPairMembershipPolicy | None, feature_bank):
    """Return bank-aligned membership without changing any sample or date order."""
    if policy is None:
        return None
    if not isinstance(policy, ContinuousRankerPairMembershipPolicy):
        raise ValueError("pair membership requires its canonical policy")
    required = ("_frame_arrays", "_frame_dates", "_ticker_ids", "_source_positions", "_policy")
    if any(not hasattr(feature_bank, field) for field in required):
        raise ValueError("pair membership requires canonical daily price-bank provenance")
    ticker_ids = np.asarray(feature_bank._ticker_ids)
    positions = np.asarray(feature_bank._source_positions)
    if ticker_ids.ndim != 1 or positions.shape != ticker_ids.shape:
        raise ValueError("pair membership price-bank group alignment is invalid")
    high_lens = feature_bank._policy.high_lens()
    membership = np.zeros(len(ticker_ids), dtype=bool)
    for ticker_id, (array, dates) in enumerate(zip(
        feature_bank._frame_arrays, feature_bank._frame_dates, strict=True
    )):
        frame = pd.DataFrame(array, columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex(dates))
        events = build_candidate_event_positions(frame, high_lens)
        event_positions = np.asarray(sorted({int(event["pos"]) for event in events}), dtype=np.int64)
        groups = np.flatnonzero(ticker_ids == ticker_id)
        if np.any(positions[groups] < 0) or np.any(positions[groups] >= len(frame)):
            raise ValueError("pair membership source position is outside the canonical frame")
        membership[groups] = np.isin(positions[groups], event_positions)
    if np.any(ticker_ids < 0) or np.any(ticker_ids >= len(feature_bank._frame_arrays)):
        raise ValueError("pair membership has unknown ticker provenance")
    return membership
