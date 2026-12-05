"""Independent daily-component supervision and exclusive-cutoff task cohorts."""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd


def attach_daily_auxiliary(group_table, frames, *, composition, sample_end,
                           target_builder, target_contract_builder):
    # Reuse the canonical target and maturity owners; no P16 state enters this task.
    from core.breakout_quality_runtime import (
        get_continuous_ranker_target_policy, CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT,
    )
    from filters.breakout_quality.contract import DEFAULT_LABEL_POLICY
    from filters.breakout_quality.continuous_target import StrategyAlignedContinuousTargetSpec
    policy = get_continuous_ranker_target_policy(composition.auxiliary_target_id)
    if policy.materialization_mode != CONTINUOUS_RANKER_TARGET_MATERIALIZATION_DAILY_COMPONENT:
        raise ValueError("auxiliary task requires a strategy-agnostic daily component")
    spec = StrategyAlignedContinuousTargetSpec.from_label_policy(DEFAULT_LABEL_POLICY)
    horizon = int(spec.horizon_bars)
    raw = np.full(len(group_table), np.nan, dtype=np.float32)
    maturity = np.full(len(group_table), np.datetime64("NaT"), dtype="datetime64[ns]")
    for ticker_id, rows in group_table.groupby("ticker_id", sort=False, observed=True):
        frame = frames[int(ticker_id)]
        ids = rows.index.to_numpy(dtype=np.int64)
        positions = rows["source_pos"].to_numpy(dtype=np.int64)
        complete = positions + horizon < len(frame)
        selected = np.flatnonzero(complete)
        if not len(selected):
            continue
        batch = target_builder(
            frame, positions[selected], spec=spec, target_id=str(policy.component_target_id),
        )
        ends = pd.DatetimeIndex(frame.index).to_numpy()[positions[selected] + horizon]
        legal = batch.valid_mask & (ends <= np.datetime64(pd.Timestamp(sample_end)))
        raw[ids[selected[legal]]] = batch.target_raw_r[legal]
        maturity[ids[selected[legal]]] = ends[legal]
    group_table["joint_auxiliary_raw_target"] = raw
    group_table["joint_auxiliary_maturity"] = maturity
    return {
        "composition": composition.as_dict(),
        "target_contract": target_contract_builder(
            policy.contract_kind, spec=spec, risk_param_policy=None,
        ),
        "universe": "all_primary_feature_eligible_daily_stock_days_independent_of_primary_label",
    }


def legal_auxiliary_pool(group_table, *, cutoff, history_start=None):
    """Return only complete independent auxiliary outcomes before the phase boundary."""
    columns = {"joint_auxiliary_raw_target", "joint_auxiliary_maturity", "date"}
    if not columns.issubset(group_table):
        raise ValueError("joint FIT has no canonical auxiliary supervision")
    boundary = pd.Timestamp(cutoff).normalize()
    if pd.isna(boundary):
        raise ValueError("joint FIT requires an explicit exclusive cutoff")
    # Select candidate information dates before reading their labels/maturity.
    dates = pd.to_datetime(group_table["date"])
    mask = dates < boundary
    if history_start is not None:
        mask &= dates >= pd.Timestamp(history_start)
    candidates = np.flatnonzero(mask.to_numpy())
    selected = group_table.iloc[candidates]
    raw = selected["joint_auxiliary_raw_target"].to_numpy(dtype=np.float32)
    maturity = pd.to_datetime(selected["joint_auxiliary_maturity"])
    legal = np.isfinite(raw) & (maturity < boundary) & (maturity >= dates.iloc[candidates])
    ids = candidates[np.asarray(legal)].astype(np.int64)
    if not len(ids):
        raise ValueError("joint FIT has zero legally mature auxiliary supervision")
    # Chronological key order makes the Daily pool independent of the primary
    # target-valid/inference-only physical layout.
    order = group_table.iloc[ids].assign(_id=ids).sort_values(
        ["date", "ticker"], kind="mergesort"
    )["_id"].to_numpy(dtype=np.int64)
    return order


def auxiliary_pool_evidence(group_table, ids, *, cutoff):
    rows = group_table.iloc[np.asarray(ids, dtype=np.int64)]
    digest = hashlib.sha256()
    for ticker, date, end, raw in zip(
        rows["ticker"].astype(str), rows["date"], rows["joint_auxiliary_maturity"],
        rows["joint_auxiliary_raw_target"].to_numpy(dtype=np.float32),
    ):
        digest.update(f"{ticker}|{pd.Timestamp(date).date()}|{pd.Timestamp(end).date()}|".encode())
        digest.update(np.float32(raw).tobytes())
    return {
        "exclusive_cutoff": str(pd.Timestamp(cutoff).date()),
        "pool_rows": len(ids), "ordered_legal_rows_sha256": digest.hexdigest(),
        "information_start": str(pd.Timestamp(rows.date.min()).date()),
        "information_end": str(pd.Timestamp(rows.date.max()).date()),
        "maturity_end": str(pd.Timestamp(rows.joint_auxiliary_maturity.max()).date()),
    }


def model_information_cutoff(group_table, *, primary_cutoff, exclusive_cutoff, composition):
    """A multi-task model must disclose the latest information used by either task.

    Primary teacher lineage keeps its own original maturity cutoff. This combined
    model timestamp is metadata, never a new supervision or epoch-selection boundary.
    """
    from filters.breakout_quality.phase_supervision import phase_source
    owner = phase_source(group_table)
    if owner is not None:
        return pd.Timestamp(owner.phase(exclusive_cutoff).evidence["observed_as_of"])
    primary = pd.Timestamp(primary_cutoff).normalize()
    if composition is None:
        return primary
    ids = legal_auxiliary_pool(group_table, cutoff=exclusive_cutoff)
    auxiliary = pd.Timestamp(group_table.iloc[ids].joint_auxiliary_maturity.max()).normalize()
    return max(primary, auxiliary)
