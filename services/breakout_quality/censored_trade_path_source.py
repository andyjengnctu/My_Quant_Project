"""As-of observed risk periods from the canonical broker-path/teacher owners.

No future completed-trade mask selects these records. Every phase truncates
prices AND teacher periods first, then observes confirmed fills and natural
exits from the original single-stock simulator. This is not an Oracle source.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from core.file_integrity import atomic_replace_with_retry, atomic_write_json, canonical_json_sha256
from filters.breakout_quality.daily_trade40_target import compute_counterfactual_trade40_batch
from services.breakout_quality.formal_mintrade40_pit_source import (
    slice_formal_mintrade40_pit_source_for_fold, verify_formal_mintrade40_pit_source,
)


def _stock_risk_records(job):
    root, frame, ticker, positions, source, calendar, cutoff, contract = job
    from services.breakout_quality.formal_mintrade_outcome_cache import _implementation_digest
    frame = frame.loc[frame.index <= cutoff].copy()
    dates = pd.DatetimeIndex(frame.index).normalize()
    positions = np.asarray(positions, dtype=np.int64)
    positions = positions[(positions >= 0) & (positions + 1 < len(frame))]
    shape = (len(positions),)
    empty = {
        "position": positions, "cause": np.full(shape, np.nan),
        "information_date": dates.take(positions).to_numpy(dtype="datetime64[D]"),
        "duration": np.full(shape, np.nan), "net_pnl": np.full(shape, np.nan),
        "fill": np.full(shape, np.datetime64("NaT"), dtype="datetime64[D]"),
        "boundary": np.full(shape, np.datetime64("NaT"), dtype="datetime64[D]"),
        "origin": np.full(shape, "", dtype="U96"),
        "reason": np.full(shape, "no_confirmed_canonical_fill", dtype="U96"),
    }
    if not len(positions):
        return empty
    verify_formal_mintrade40_pit_source(
        source, expected_seed=source.seed, information_dates=dates.take(positions),
        executable_dates=dates.take(positions + 1), fit_cutoff=cutoff,
    )
    identity = sha256(json.dumps({
        "schema": 1, "contract": contract, "seed": source.seed,
        "teacher": source.param_sha256, "periods": [
            [str(p.start), str(p.end), p.params_signature, published]
            for p, published in zip(source.schedule, source.publication_dates)],
        "reset": source.oos_start_date, "cutoff": str(cutoff.date()),
        "ticker": ticker, "attrs": frame.attrs,
        "execution": _implementation_digest(),
        "observer": sha256(Path(__file__).read_bytes()).hexdigest(),
    }, sort_keys=True, default=str).encode())
    identity.update(pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype=np.uint64).tobytes())
    identity.update(positions.tobytes())
    identity.update(calendar.asi8.tobytes())
    key = identity.hexdigest()
    path = Path(root) / "outputs/filters/breakout_quality/censored_trade_path_cache" / key[:2] / (key + ".npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["identity"].item()) != key or set(saved.files) != {*empty, "identity"}:
                raise ValueError("Censored risk cache identity/schema mismatch; preserve original")
            records = {name: saved[name].copy() for name in empty}
        if any(value.shape != shape for value in records.values()) or not np.array_equal(records["position"], positions):
            raise ValueError("Censored risk cache membership mismatch")
        records["_cache_reference"] = {"ticker": ticker, "path": path.relative_to(root).as_posix(),
                                        "sha256": sha256(path.read_bytes()).hexdigest()}
        return records
    observations = {}
    compute_counterfactual_trade40_batch(
        frame, positions, ticker=ticker, schedule=source.schedule,
        exchange_calendar=calendar, horizon_sessions=None, research_cutoff=cutoff,
        include_net_pnl=True, signal_state_reset_date=source.oos_start_date,
        observations_out=observations,
    )
    lookup = {int(pos): index for index, pos in enumerate(positions)}
    for pos, (origin, observation) in observations.items():
        index = lookup[pos]
        empty["origin"][index] = origin
        if observation.fill_date is None:
            empty["reason"][index] = str(observation.reason)
            continue
        fill = pd.Timestamp(observation.fill_date).normalize()
        if fill > cutoff or fill <= dates[pos]:
            raise ValueError("Confirmed fill violates information-date/as-of chronology")
        natural = not observation.forced_closeout and observation.realized_net_pnl is not None
        end = pd.Timestamp(observation.exit_date).normalize() if natural else cutoff
        if end > cutoff or end < fill:
            raise ValueError("Risk observation extends beyond its lawful phase cutoff")
        risk_calendar = calendar[(calendar >= fill) & (calendar <= end)]
        # Missing records are not evidence of administrative independent censoring.
        if not len(risk_calendar) or risk_calendar[0] != fill or risk_calendar[-1] != end or not risk_calendar.isin(dates).all():
            empty["reason"][index] = "missing_observed_exchange_risk_interval"
            continue
        duration = len(risk_calendar) - 1
        if duration < 1:
            empty["reason"][index] = "immature_fill_zero_complete_risk_intervals"
            continue
        if not natural and not (observation.forced_closeout or observation.reason == "horizon_sell_not_executable"):
            empty["reason"][index] = "unverified_open_position_not_administrative_censor"
            continue
        empty["cause"][index] = (int(float(observation.realized_net_pnl) > 0) if natural else -1)
        empty["duration"][index] = duration
        empty["fill"][index] = fill.to_datetime64().astype("datetime64[D]")
        empty["boundary"][index] = end.to_datetime64().astype("datetime64[D]")
        empty["reason"][index] = "natural_event" if natural else "confirmed_open_administrative_right_censor"
        if natural:
            pnl = float(observation.realized_net_pnl)
            if not np.isfinite(pnl):
                raise ValueError("Natural event lacks finite canonical broker NetPnL")
            empty["net_pnl"][index] = pnl
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        np.savez_compressed(temp, identity=np.asarray(key), **empty)
        atomic_replace_with_retry(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    empty["_cache_reference"] = {"ticker": ticker, "path": path.relative_to(root).as_posix(),
                                 "sha256": sha256(path.read_bytes()).hexdigest()}
    return empty


@dataclass(frozen=True)
class RiskPhase:
    targets: np.ndarray
    raw: np.ndarray
    boundary: np.ndarray
    fills: np.ndarray
    origins: np.ndarray
    reasons: np.ndarray
    evidence: dict


class CensoredTradePathSource:
    def __init__(self, *, capability, project_root, frames, group_table, teacher, exchange_calendar,
                 profile, input_inventory):
        if teacher is None or exchange_calendar is None:
            raise ValueError("Censored likelihood requires original verified teacher and exchange calendar")
        self.capability = capability
        self.root = Path(project_root)
        self.frames = frames
        self.groups = group_table
        self.teacher = teacher
        self.profile = str(profile)
        self.input_inventory = dict(input_inventory)
        self.calendar = pd.DatetimeIndex(exchange_calendar).normalize()
        self.phases = {}

    def __deepcopy__(self, memo):
        # Pandas copies attrs while slicing. This read-only owner and its
        # immutable input snapshots remain one run-scoped source, never replicas.
        return self

    def phase(self, exclusive_cutoff):
        boundary = pd.Timestamp(exclusive_cutoff).normalize()
        key = str(boundary.date())
        if key in self.phases:
            return self.phases[key]
        calendar = self.calendar[self.calendar < boundary]
        if not len(calendar):
            raise ValueError("No lawful administrative observation boundary")
        cutoff = calendar[-1]
        source, digest = slice_formal_mintrade40_pit_source_for_fold(self.teacher, fit_cutoff=cutoff)
        n = len(self.groups)
        targets = np.full((n, 2), np.nan, dtype=np.float32)
        raw = np.full(n, np.nan, dtype=np.float32)
        dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[D]")
        fills = dates.copy()
        origins = np.full(n, "", dtype=object)
        reasons = np.full(n, "outside_phase_or_no_executable_session", dtype=object)
        info = pd.to_datetime(self.groups["date"])
        candidates = self.groups.loc[info < boundary]
        jobs, ids_by_ticker = [], []
        artifacts = []
        for ticker_id, rows in candidates.groupby("ticker_id", sort=False, observed=True):
            frame = self.frames[int(ticker_id)]
            usable = rows["source_pos"].to_numpy(dtype=np.int64) + 1 < int((frame.index <= cutoff).sum())
            rows = rows.iloc[np.flatnonzero(usable)].sort_values("source_pos", kind="mergesort")
            if not len(rows):
                continue
            # Feature-complete prices predate the canonical historical teacher.
            # These rows are NULL, exactly as in the original Min target. This
            # eligibility uses only the verified schedule and next session; it
            # never consults a later fill, economic target or natural exit.
            next_sessions = pd.DatetimeIndex(frame.index).take(
                rows["source_pos"].to_numpy(dtype=np.int64) + 1
            )
            covered = next_sessions >= source.schedule[0].start
            reasons[rows.index.to_numpy(dtype=np.int64)[~covered]] = "no_historical_effective_Min_param"
            rows = rows.iloc[np.flatnonzero(covered)]
            if not len(rows):
                continue
            positions = rows["source_pos"].to_numpy(dtype=np.int64)
            jobs.append((self.root, frame, str(rows.iloc[0]["ticker"]), positions, source, calendar, cutoff, self.capability.contract()))
            ids_by_ticker.append(rows.index.to_numpy(dtype=np.int64))
        from config.breakout_quality import BREAKOUT_QUALITY_DAILY_REAL_PATH_WORKERS
        workers = max(1, min(int(BREAKOUT_QUALITY_DAILY_REAL_PATH_WORKERS), len(jobs)))
        print(f"[Risk source] BUILD/REUSE as-of {cutoff.date()}｜{len(jobs)} stocks｜{workers} canonical workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for count, (ids, records) in enumerate(zip(ids_by_ticker, executor.map(_stock_risk_records, jobs)), start=1):
                artifacts.append(records["_cache_reference"])
                targets[ids, 0] = records["cause"]
                targets[ids, 1] = records["duration"]
                raw[ids] = records["net_pnl"].astype(np.float32)
                dates[ids], fills[ids] = records["boundary"], records["fill"]
                origins[ids] = [sys.intern(str(value)) for value in records["origin"]]
                reasons[ids] = [sys.intern(str(value)) for value in records["reason"]]
                if count % 100 == 0 or count == len(jobs):
                    print(f"[Risk source] {count}/{len(jobs)}｜as-of {cutoff.date()}", flush=True)
        valid = np.isfinite(targets).all(axis=1)
        natural = valid & (targets[:, 0] >= 0)
        if np.isfinite(raw[~natural]).any():
            raise ValueError("Censored/NULL rows acquired an economic event label")
        evidence = {
            "exclusive_cutoff": key, "observed_as_of": str(cutoff.date()),
            "teacher_asof_sha256": digest, "seed": source.seed,
            "confirmed_risk_rows": int(valid.sum()), "natural_event_rows": int(natural.sum()),
            "nonpositive_events": int(np.sum(targets[:, 0] == 0)),
            "positive_events": int(np.sum(targets[:, 0] == 1)),
            "administrative_censors": int(np.sum(targets[:, 0] == -1)),
            "distinct_valid_origins": int(len(set(origins[valid]))),
            "null_rows": int(((info < boundary).to_numpy() & ~valid).sum()),
            "null_reasons": {str(k): int(v) for k, v in pd.Series(reasons[(info < boundary).to_numpy() & ~valid]).value_counts().items()},
            "contract": self.capability.contract(),
        }
        result = RiskPhase(targets, raw, dates, fills, origins, reasons, evidence)
        for array in (targets, raw, dates, fills, origins, reasons):
            array.flags.writeable = False
        self.phases[key] = result
        # Independent read-only analyses can verify the exact published phase
        # observations without calling this producer or rebuilding a cache.
        proof = self.proof(self.legal_ids(exclusive_cutoff=boundary), exclusive_cutoff=boundary)
        index = {"schema": "canonical_censored_phase_observations.v1", "profile": self.profile,
                 "input_inventory": self.input_inventory, "source_teacher_sha256": self.teacher.param_sha256,
                 "phase_evidence": proof, "artifacts": artifacts}
        name = f"asof_{cutoff:%Y%m%d}_{proof['ordered_risk_sha256'][:12]}_{canonical_json_sha256(index)[:12]}.json"
        destination = (self.root / "outputs/filters/breakout_quality/censored_phase_evidence"
                       / self.profile / f"seed_{source.seed}" / name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            atomic_write_json(destination, index)
        return result

    def legal_ids(self, *, exclusive_cutoff, start=None):
        phase = self.phase(exclusive_cutoff)
        mask = np.isfinite(phase.targets).all(axis=1)
        if start is not None:
            mask &= (pd.to_datetime(self.groups["date"]) >= pd.Timestamp(start)).to_numpy()
        ids = np.flatnonzero(mask).astype(np.int64)
        # Physical group layout contains inference-only suffixes. It cannot
        # make a future outcome determine this phase's optimizer row order.
        return self.groups.iloc[ids].assign(_id=ids).sort_values(
            ["date", "ticker"], kind="mergesort")["_id"].to_numpy(dtype=np.int64)

    def proof(self, ids, *, exclusive_cutoff):
        ids = np.asarray(ids, dtype=np.int64)
        phase = self.phase(exclusive_cutoff)
        if not len(ids) or not np.isfinite(phase.targets[ids]).all():
            raise ValueError("Unverified or NULL risk periods in fitting identity")
        causes = phase.targets[ids, 0]
        minimum = int(self.capability.contract()["risk_support_minimum"])
        if any(np.sum(causes == cause) < minimum for cause in (0, 1)):
            raise ValueError("BLOCKED_INSUFFICIENT_CAUSE_SUPPORT before FIT")
        digest = sha256(json.dumps(phase.evidence, sort_keys=True).encode())
        rows = self.groups.iloc[ids]
        for row_id, ticker, day, pos in zip(ids, rows["ticker"], rows["date"], rows["source_pos"]):
            digest.update(f"{ticker}|{pd.Timestamp(day).date()}|{int(pos)}|{phase.origins[row_id]}|{phase.fills[row_id]}|{phase.boundary[row_id]}|".encode())
            digest.update(phase.targets[row_id].tobytes())
            digest.update(phase.raw[row_id].tobytes())
        return {**phase.evidence, "selected_rows": len(ids),
                "selected_nonpositive_events": int(np.sum(causes == 0)),
                "selected_positive_events": int(np.sum(causes == 1)),
                "selected_administrative_censors": int(np.sum(causes == -1)),
                "selected_distinct_origins": int(len(set(phase.origins[ids]))),
                "ordered_risk_sha256": digest.hexdigest()}

    def supervision(self, *, source_ids, consumer_ids, cutoff, phase, target_id, target_contract):
        from filters.breakout_quality.phase_supervision import PhaseSupervision
        from filters.breakout_quality.continuous_ranker_data import build_same_date_percentile_targets
        records = self.phase(cutoff)
        source_ids = np.asarray(source_ids, dtype=np.int64)
        consumer_ids = np.asarray(consumer_ids, dtype=np.int64)
        self.proof(source_ids, exclusive_cutoff=cutoff)
        if len(np.unique(source_ids)) != len(source_ids) or not np.isin(consumer_ids, source_ids).all():
            raise ValueError("Censored consumer membership differs from verified phase source")
        mask = np.zeros(len(self.groups), dtype=bool)
        mask[source_ids] = True
        raw = np.where(mask, records.raw, np.nan).astype(np.float32)
        natural = np.isfinite(raw)
        percentile = build_same_date_percentile_targets(raw, natural, self.groups["date"])
        target = np.where(mask[:, None], records.targets, np.nan).astype(np.float32)
        return PhaseSupervision(phase, target_id, target_contract, pd.Timestamp(cutoff), source_ids,
                                consumer_ids, mask, raw, percentile, training_target=target)
