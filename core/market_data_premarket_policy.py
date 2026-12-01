"""One evidence owner for P1/P2 admission and exact-session P3 outcomes.

Admission never inspects execution-day prices.  ALLOW means market membership
is established and no usable premarket exclusion is known; it is not a promise
of a fill.  This execution contract does not change any model's FIT universe,
canonical price sanitizer, target horizon, or holding-period clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from numbers import Integral
from typing import Any, Mapping
from urllib.parse import urlparse

import pandas as pd

from core.file_integrity import canonical_json_sha256

PREMARKET_EVIDENCE_SCHEMA_VERSION = 1
PREMARKET_EVIDENCE_ATTR = "premarket_evidence"
PREMARKET_TIMEZONE = "Asia/Taipei"


def premarket_execution_contract() -> dict:
    """Implementation evidence identity; not a new model/strategy identity."""
    return {
        "contract_version": 2,
        "membership": "positive_historical_as_of_twse_tpex_original_etf_rule",
        "current_security_master_is_historical_permission": False,
        "announcement_cutoff": "08:30:00",
        "timezone": PREMARKET_TIMEZONE,
        "announcement_source": "verified_official_publication_time_or_proven_upper_bound_no_revision_conflict",
        "publication_upper_bound": "verified_date_next_taipei_midnight_or_verified_historical_vintage",
        "declared_source_integrity_failure": "BLOCKED",
        "resumption": "independent_original_publication",
        "premarket_uses_execution_day_quotes": False,
        "reservation_clock": "canonical_market_session",
        "unknown_necessary_outcome": "BLOCKED",
        "same_day_no_fill_reallocation": False,
        "target_horizon_holding_clock_and_fit_universe": "unchanged_original_contract",
        "price_sanitizer": "unchanged_canonical_contract",
    }


class MarketEvidenceBlocked(RuntimeError):
    """A necessary identity or execution outcome is not established."""


@dataclass(frozen=True)
class PremarketDecision:
    status: str
    reason: str
    evidence_ids: tuple[str, ...] = ()
    cutoff: str = ""


@dataclass(frozen=True)
class SessionOutcome:
    status: str
    quote_position: int | None
    reason: str
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class SessionPathEvidence:
    """Explicit execution observations; never a model training-universe gate."""
    trading_dates: tuple
    outcome_frame: Any
    context: Any
    through_date: str


@dataclass(frozen=True)
class PremarketEvidenceContext:
    # Store canonical JSON so callers cannot mutate an accepted context in place.
    _json: str

    @classmethod
    def from_payload(cls, payload: Mapping | None = None):
        value = dict(payload or {})
        value.setdefault("schema_version", PREMARKET_EVIDENCE_SCHEMA_VERSION)
        if value["schema_version"] != PREMARKET_EVIDENCE_SCHEMA_VERSION:
            raise MarketEvidenceBlocked("Unsupported premarket evidence receipt schema")
        for name, default in (("sources", {}), ("memberships", []),
                              ("announcements", []), ("outcomes", [])):
            value.setdefault(name, default)
            if not isinstance(value[name], type(default)):
                raise MarketEvidenceBlocked(f"Invalid premarket evidence field: {name}")
        if any(not isinstance(source, Mapping) for source in value["sources"].values()):
            raise MarketEvidenceBlocked("Invalid premarket original source record")
        record_ids = set()
        for collection in ("memberships", "announcements", "outcomes"):
            for record in value[collection]:
                if not isinstance(record, Mapping) or not record.get("record_id"):
                    raise MarketEvidenceBlocked(f"Invalid premarket evidence record: {collection}")
                rid = str(record["record_id"])
                if rid in record_ids:
                    raise MarketEvidenceBlocked("Duplicate premarket evidence record_id")
                record_ids.add(rid)
        return cls(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))

    def to_payload(self) -> dict:
        return json.loads(self._json)

    @property
    def fingerprint(self) -> str:
        return canonical_json_sha256(self.to_payload())


def premarket_evidence_receipt_path(project_root) -> Path:
    return Path(project_root) / "data" / "market_evidence" / "premarket_receipt.json"


def load_premarket_evidence_receipt(path) -> PremarketEvidenceContext:
    """Read a reviewed receipt and verify its archived original source bytes.

    No current provider security master or audit classification is promoted to
    historical evidence here. Missing receipts deliberately yield no identity.
    """
    path = Path(path)
    if _is_audit_path(path):
        raise MarketEvidenceBlocked("Audit outputs cannot be a runtime evidence dependency")
    if not path.is_file():
        return PremarketEvidenceContext.from_payload({"availability": "RECEIPT_MISSING"})
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        for sid, source in value.get("sources", {}).items():
            relative = source.get("source_path")
            original = path.parent / str(relative) if relative else None
            if original is not None and _is_audit_path(original):
                source["verification_error"] = "AUDIT_OUTPUT_NOT_RUNTIME_EVIDENCE"
            elif original is None or not original.is_file():
                source["verification_error"] = "ORIGINAL_SOURCE_BYTES_MISSING"
            elif hashlib.sha256(original.read_bytes()).hexdigest() != source.get("source_sha256"):
                source["verification_error"] = "ORIGINAL_SOURCE_SHA256_MISMATCH"
        return PremarketEvidenceContext.from_payload(value)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise MarketEvidenceBlocked(f"Invalid premarket evidence receipt: {path.name}") from exc


def load_premarket_evidence_context(project_root) -> PremarketEvidenceContext:
    return load_premarket_evidence_receipt(premarket_evidence_receipt_path(project_root))


def premarket_evidence_fingerprint(context, *, stock_ids=None) -> str:
    """Bind the complete evidence needed by an explicitly declared ticker set.

    This is a cache dependency projection, not permission to reuse a scientific
    result. Time ranges and record order are retained, including unknown-scope
    records and every top-level coverage assertion. Source references are never
    removed or repaired when their target is absent or malformed.
    """
    evidence = get_premarket_evidence_context(context=context)
    if stock_ids is None:
        return evidence.fingerprint
    if isinstance(stock_ids, (str, bytes, Mapping)):
        raise ValueError("stock_ids must be an explicit collection of ticker strings")
    try:
        supplied = tuple(stock_ids)
    except TypeError as exc:
        raise ValueError("stock_ids must be an explicit collection of ticker strings") from exc
    if any(not isinstance(value, str) or not value.strip() for value in supplied):
        raise ValueError("stock_ids must contain nonempty ticker strings")
    tickers = tuple(sorted({value.strip() for value in supplied}))
    selected = set(tickers)
    payload = evidence.to_payload()
    originals = payload.pop("sources")
    for collection in ("memberships", "announcements", "outcomes"):
        payload[collection] = [record for record in payload[collection]
                               if record.get("stock_id") in (None, "")
                               or str(record["stock_id"]) in selected]

    def referenced_sources(value):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key == "source_id" or key.endswith("_source_id"):
                    if item is not None:
                        yield str(item)
                elif key == "source_ids" or key.endswith("_source_ids"):
                    if isinstance(item, list):
                        yield from (entry for entry in item if isinstance(entry, str))
                else:
                    yield from referenced_sources(item)
        elif isinstance(value, list):
            for item in value:
                yield from referenced_sources(item)

    pending = list(referenced_sources(payload))
    visited, sources = set(), {}
    while pending:
        source_id = pending.pop()
        if source_id in visited:
            continue
        visited.add(source_id)
        source = originals.get(source_id)
        if source is not None:
            sources[source_id] = source
            pending.extend(referenced_sources(source))
    payload["sources"] = sources
    return canonical_json_sha256({"projection_version": 1, "stock_ids": tickers, "evidence": payload})


def premarket_execution_identity(project_root, *, stock_ids=None) -> dict:
    return {"contract": premarket_execution_contract(),
            "evidence_sha256": premarket_evidence_fingerprint(
                load_premarket_evidence_context(project_root), stock_ids=stock_ids)}


def _is_audit_path(path) -> bool:
    parts = tuple(part.lower() for part in Path(path).resolve().parts)
    return any(parts[i:i + 2] == ("outputs", "audit") for i in range(len(parts) - 1))


def get_premarket_evidence_context(data=None, context=None) -> PremarketEvidenceContext:
    if context is None:
        if hasattr(data, "attrs"):
            context = data.attrs.get(PREMARKET_EVIDENCE_ATTR)
        elif isinstance(data, Mapping):
            context = data.get(PREMARKET_EVIDENCE_ATTR)
    if isinstance(context, PremarketEvidenceContext):
        return context
    return PremarketEvidenceContext.from_payload(context)


def _day(value) -> str:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Missing session date")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(PREMARKET_TIMEZONE)
    return stamp.strftime("%Y-%m-%d")


def _cutoff(day: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} 08:30:00", tz=PREMARKET_TIMEZONE)


def premarket_decision_time(session) -> pd.Timestamp:
    return _cutoff(_day(session))


@lru_cache(maxsize=16)
def _calendar_dates(values):
    return tuple(sorted({_day(value) for value in values}))


@lru_cache(maxsize=32)
def _context_payload(encoded):
    # Internal consumers only read this cache. Public to_payload returns a copy.
    return json.loads(encoded)


def _source_archive_status(source) -> str:
    """Verify common source provenance, independently of publication semantics."""
    hostname = (urlparse(str(source.get("source_url", ""))).hostname or "").lower()
    authority = str(source.get("authority", "")).upper()
    suffix = {"TWSE": "twse.com.tw", "MOPS": "twse.com.tw", "TPEX": "tpex.org.tw"}.get(authority)
    if not suffix or not (hostname == suffix or hostname.endswith("." + suffix)):
        return "OFFICIAL_ORIGINAL_SOURCE_REQUIRED"
    digest = str(source.get("source_sha256", ""))
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return "ORIGINAL_SOURCE_SHA256_REQUIRED"
    if source.get("verification_error"):
        return str(source["verification_error"])
    return "READY"


def _review_sources_status(payload, source_id) -> str:
    """AI: A review assertion cannot outlive its declared original evidence.

    Review queries corroborate the original publication; their retrieval date
    is never substituted for that publication's historical decision time.
    """
    pending = [(str(source_id), ())]
    reviewed = set()
    while pending:
        current_id, ancestors = pending.pop()
        if current_id in ancestors:
            return "CYCLIC_REVIEW_SOURCE_DEPENDENCY"
        if current_id in reviewed:
            continue
        source = payload["sources"].get(current_id)
        if source is None:
            return "REVIEW_SOURCE_MISSING"
        status = _source_archive_status(source)
        if status != "READY":
            return status
        dependencies = []
        for field in ("review_source_ids", "availability_source_ids"):
            references = source.get(field, [])
            if (not isinstance(references, list)
                    or any(not isinstance(value, str) or not value for value in references)
                    or len(set(references)) != len(references)):
                return "INVALID_REVIEW_SOURCE_DEPENDENCY"
            if field == "availability_source_ids":
                for reference in references:
                    availability_source = payload["sources"].get(reference)
                    if (availability_source is not None
                            and availability_source.get("source_sha256") == source.get("source_sha256")):
                        return "PUBLICATION_UPPER_BOUND_EVIDENCE_NOT_INDEPENDENT"
            dependencies.extend(references)
        reviewed.add(current_id)
        pending.extend((value, (*ancestors, current_id)) for value in dependencies)
    return "READY"


def _strict_source_date(value) -> pd.Timestamp:
    """A reviewed publication/as-of date is not an effective or retrieval date."""
    if not isinstance(value, str):
        raise ValueError("A source date must be YYYY-MM-DD")
    stamp = pd.Timestamp(value)
    if (pd.isna(stamp) or stamp.tzinfo is not None
            or value != stamp.strftime("%Y-%m-%d")):
        raise ValueError("A source date must be YYYY-MM-DD")
    return stamp.tz_localize(PREMARKET_TIMEZONE)


def _verified_publication_bound(source):
    """AI: Accept an explicitly reviewed upper bound, never invent a timestamp.

    ``original_publication_date`` requires the original publication's Taipei
    date, not its legal effective date. ``historical_vintage`` requires an
    archived as-of snapshot and independent evidence for its public availability.
    Both proofs are checked through the same source-dependency graph below.
    """
    if source.get("original_published_at") not in (None, ""):
        return "AMBIGUOUS_PUBLICATION_TIME_EVIDENCE", None
    if source.get("available_by_verified") is not True:
        return "PUBLICATION_UPPER_BOUND_NOT_VERIFIED", None
    references = source.get("availability_source_ids")
    if not isinstance(references, list) or not references:
        return "PUBLICATION_UPPER_BOUND_EVIDENCE_REQUIRED", None
    try:
        available = pd.Timestamp(source.get("available_by"))
        if pd.isna(available) or available.tzinfo is None:
            return "PUBLICATION_UPPER_BOUND_TIMESTAMP_REQUIRED", None
        basis = source.get("availability_basis")
        if basis == "original_publication_date":
            date = _strict_source_date(source.get("original_published_on"))
            if available != date + pd.Timedelta(days=1):
                return "PUBLICATION_DATE_UPPER_BOUND_MISMATCH", None
        elif basis == "historical_vintage":
            if source.get("kind") != "historical_vintage":
                return "HISTORICAL_VINTAGE_SOURCE_REQUIRED", None
            if available < _strict_source_date(source.get("vintage_as_of")):
                return "HISTORICAL_VINTAGE_AVAILABILITY_CONFLICT", None
        else:
            return "PUBLICATION_UPPER_BOUND_BASIS_REQUIRED", None
    except (ValueError, TypeError):
        return "INVALID_PUBLICATION_UPPER_BOUND_EVIDENCE", None
    return "READY", available


def _source_status(payload, source_id, cutoff) -> str:
    source = payload["sources"].get(str(source_id))
    if source is None:
        return "ORIGINAL_SOURCE_MISSING"
    bounded = "available_by" in source
    if bounded:
        status, published = _verified_publication_bound(source)
        if status != "READY":
            return status
    else:
        try:
            published = pd.Timestamp(source.get("original_published_at"))
            if pd.isna(published) or published.tzinfo is None:
                published = None
            elif published > cutoff:
                return "NOT_YET_PUBLISHED"
        except (ValueError, TypeError):
            published = None
    status = _review_sources_status(payload, source_id)
    if status != "READY":
        return status
    if source.get("kind") not in {"historical_publication", "historical_vintage"}:
        return "HISTORICAL_IDENTITY_EVIDENCE_REQUIRED"
    if source.get("original_publication_verified") is not True:
        return "ORIGINAL_PUBLICATION_NOT_VERIFIED"
    if source.get("revision_review_complete") is not True or source.get("revision_conflict") is not False:
        return "REVISION_EVIDENCE_UNRESOLVED"
    if published is None:
        return "ORIGINAL_PUBLICATION_TIMESTAMP_MISSING"
    # A claimed upper bound is usable only after its proof has been verified.
    # An unverified future bound must not hide a corrupt already-declared source.
    if published > cutoff:
        return "NOT_YET_PUBLISHED"
    return "READY"


def _membership_scope_status(payload, record) -> str:
    source = payload["sources"][str(record["source_id"])]
    if source.get("kind") != "historical_vintage":
        return "READY"
    try:
        snapshot = _strict_source_date(source.get("vintage_as_of"))
        start = _strict_source_date(record.get("effective_from"))
        end = _strict_source_date(record.get("effective_through"))
        if start < snapshot or end < start:
            return "HISTORICAL_VINTAGE_MEMBERSHIP_SCOPE_CONFLICT"
    except (ValueError, TypeError):
        return "BOUNDED_HISTORICAL_VINTAGE_MEMBERSHIP_REQUIRED"
    return "READY"


_UNAVAILABLE_PUBLICATION_STATUSES = frozenset({
    "NOT_YET_PUBLISHED", "ORIGINAL_PUBLICATION_TIMESTAMP_MISSING",
})


def _active(record, day):
    start = _day(record["effective_from"])
    end = record.get("effective_through")
    return start <= day and (not end or day <= _day(end))


def _known_full_session_stop(payload, stock_id, day, cutoff, *, require_resumption=True):
    """Validate stop sources; admission also needs independent resumption proof.

    An expired stop cannot prove a later session's outcome. Observed outcomes
    therefore continue past it, while still checking every related source.
    """
    records = [r for r in payload["announcements"] if str(r.get("stock_id")) == stock_id]
    excluded = []
    for stop in records:
        if stop.get("kind") != "suspend" or _day(stop["effective_from"]) > day:
            continue
        status = _source_status(payload, stop.get("source_id"), cutoff)
        if status in _UNAVAILABLE_PUBLICATION_STATUSES:
            continue
        if status != "READY":
            return PremarketDecision("BLOCKED", status, (str(stop["record_id"]),))
        resumed = False
        for resume in records:
            if (resume.get("kind") != "resume"
                    or resume.get("resumes_event_id") != stop.get("record_id")
                    or resume.get("source_id") == stop.get("source_id")
                    or _day(resume["effective_from"]) > day):
                continue
            status = _source_status(payload, resume.get("source_id"), cutoff)
            if status in _UNAVAILABLE_PUBLICATION_STATUSES:
                continue
            if status != "READY":
                return PremarketDecision("BLOCKED", status, (str(stop["record_id"]), str(resume["record_id"])))
            if (payload["sources"][str(resume["source_id"])]["source_sha256"]
                    != payload["sources"][str(stop["source_id"])]["source_sha256"]):
                resumed = True
        if resumed:
            continue
        if not _active(stop, day):
            if require_resumption:
                return PremarketDecision("BLOCKED", "RESUMPTION_EVIDENCE_REQUIRED", (str(stop["record_id"]),))
            continue
        if stop.get("full_session") is True:
            excluded.append(str(stop["record_id"]))
    return (PremarketDecision("EXCLUDE", "ANNOUNCED_FULL_SESSION_SUSPENSION", tuple(sorted(excluded)))
            if excluded else None)


def evaluate_premarket_eligibility(*, stock_id, information_date, execution_date,
                                   trading_dates, context=None,
                                   original_etf_allowed=False) -> PremarketDecision:
    """Apply approved P1/P2 to consecutive canonical market sessions only."""
    try:
        info, day = _day(information_date), _day(execution_date)
        dates = _calendar_dates(tuple(trading_dates))
        pos = bisect_left(dates, info)
        if pos >= len(dates) or dates[pos] != info or pos + 1 >= len(dates) or dates[pos + 1] != day:
            return PremarketDecision("BLOCKED", "CANONICAL_NEXT_MARKET_SESSION_REQUIRED")
        cutoff = _cutoff(day)
        payload = _context_payload(get_premarket_evidence_context(context=context)._json)
        sid = str(stock_id)
        usable = []
        for record in payload["memberships"]:
            if str(record.get("stock_id")) != sid or not _active(record, day):
                continue
            status = _source_status(payload, record.get("source_id"), cutoff)
            if status == "NOT_YET_PUBLISHED":
                continue
            if status != "READY":
                return PremarketDecision("BLOCKED", status, cutoff=cutoff.isoformat())
            status = _membership_scope_status(payload, record)
            if status != "READY":
                return PremarketDecision("BLOCKED", status, cutoff=cutoff.isoformat())
            usable.append(record)
        if not usable:
            return PremarketDecision("BLOCKED", "HISTORICAL_MARKET_MEMBERSHIP_MISSING", cutoff=cutoff.isoformat())
        states = {(r.get("market"), r.get("instrument_kind")) for r in usable}
        ids = tuple(sorted(str(r["record_id"]) for r in usable))
        if len(states) != 1:
            return PremarketDecision("BLOCKED", "CONFLICTING_MARKET_MEMBERSHIP", ids, cutoff.isoformat())
        market, kind = next(iter(states))
        if market not in {"twse", "tpex"} or kind not in {"stock", "etf"} or (kind == "etf" and not original_etf_allowed):
            return PremarketDecision("EXCLUDE", "OUTSIDE_ORIGINAL_TRADING_UNIVERSE", ids, cutoff.isoformat())
        stopped = _known_full_session_stop(payload, sid, day, cutoff)
        if stopped:
            return PremarketDecision(stopped.status, stopped.reason, stopped.evidence_ids, cutoff.isoformat())
        return PremarketDecision("ALLOW", "MEMBERSHIP_ESTABLISHED_NO_KNOWN_PREMARKET_EXCLUSION", ids, cutoff.isoformat())
    except (ValueError, TypeError, KeyError) as exc:
        return PremarketDecision("BLOCKED", f"INVALID_PREMARKET_EVIDENCE:{type(exc).__name__}")


def require_premarket_eligibility(**kwargs) -> bool:
    decision = evaluate_premarket_eligibility(**kwargs)
    if decision.status == "BLOCKED":
        raise MarketEvidenceBlocked(f"{kwargs.get('stock_id')} {kwargs.get('execution_date')}: {decision.reason}")
    return decision.status == "ALLOW"


def _exact_row(frame, day):
    if isinstance(frame, pd.DataFrame):
        if isinstance(frame.index, pd.DatetimeIndex) and "Date" not in frame:
            stamp = pd.Timestamp(day)
            if frame.index.tz is not None:
                stamp = stamp.tz_localize(PREMARKET_TIMEZONE).tz_convert(frame.index.tz)
            if stamp not in frame.index:
                return None, None
            loc = frame.index.get_loc(stamp)
            if not isinstance(loc, Integral):
                return None, None
            return frame.iloc[int(loc)], int(loc)
        values = frame["Date"] if "Date" in frame else frame.index
        matches = [i for i, value in enumerate(values) if _day(value) == day]
        return (frame.iloc[matches[0]], matches[0]) if len(matches) == 1 else (None, None)
    if isinstance(frame, Mapping) and "dates" in frame:
        lookup = frame.get("date_to_pos")
        if lookup is not None:
            pos = lookup.get(pd.Timestamp(day), lookup.get(day))
            matches = [] if pos is None else [int(pos)]
        else:
            matches = [i for i, value in enumerate(frame["dates"]) if _day(value) == day]
        if len(matches) != 1:
            return None, None
        pos = matches[0]
        if pos < 0 or pos >= len(frame["dates"]) or _day(frame["dates"][pos]) != day:
            return None, None
        return {field: frame[field][pos] for field in ("Open", "High", "Low", "Close", "Volume")}, pos
    if isinstance(frame, Mapping):
        rows = [(key, value) for key, value in frame.items() if key != PREMARKET_EVIDENCE_ATTR]
        rows.sort(key=lambda item: _day(item[0]))
        matches = [(i, row) for i, (key, row) in enumerate(rows) if _day(key) == day]
        return (matches[0][1], matches[0][0]) if len(matches) == 1 else (None, None)
    return None, None


def require_session_outcome(*, stock_id, session, frame, context=None, known_at=None) -> SessionOutcome:
    """Resolve a necessary outcome, never fill forward or infer no-fill from a gap.

    A conventional canonical row with positive volume admits the unchanged fill
    engine; zero volume means no execution. Invalid/all-zero prices require
    independent full-session evidence. This does not turn adjusted date presence
    alone into evidence of raw trading, nor reconstruct a missing price.
    """
    try:
        day, sid = _day(session), str(stock_id)
        payload = _context_payload(get_premarket_evidence_context(frame, context)._json)
        row, position = _exact_row(frame, day)
        valid, volume = False, None
        if row is not None:
            opened, high, low, closed, volume = [float(row[c]) for c in ("Open", "High", "Low", "Close", "Volume")]
            valid = (all(math.isfinite(x) for x in (opened, high, low, closed, volume))
                     and min(opened, high, low, closed) > 0
                     and low <= min(opened, closed) <= max(opened, closed) <= high
                     and volume >= 0)
        information_cutoff = None if known_at is None else pd.Timestamp(known_at)
        if information_cutoff is not None and (information_cutoff.tzinfo is None or _day(information_cutoff) <= day):
            raise MarketEvidenceBlocked(f"{sid} {day}: COMPLETED_OUTCOME_INFORMATION_TIME_REQUIRED")
        # Outcomes may use verified later publications. Only a decision-prefix
        # caller constrains knowledge time here; premarket eligibility has its
        # separate immutable 08:30 cutoff above.
        outcome_cutoff = information_cutoff or pd.Timestamp.max.tz_localize("UTC")
        stop = _known_full_session_stop(payload, sid, day, outcome_cutoff, require_resumption=False)
        if stop is not None and stop.status == "BLOCKED":
            raise MarketEvidenceBlocked(f"{sid} {day}: {stop.reason}")
        observed = []
        for record in payload["outcomes"]:
            if (str(record.get("stock_id")) != sid or _day(record.get("session")) != day
                    or record.get("status") != "NO_EXECUTION" or record.get("full_session") is not True):
                continue
            status = _source_status(payload, record.get("source_id"), outcome_cutoff)
            if status in _UNAVAILABLE_PUBLICATION_STATUSES:
                continue
            if status != "READY":
                raise MarketEvidenceBlocked(f"{sid} {day}: {status}")
            observed.append(record)
        no_execution = (stop is not None and stop.status == "EXCLUDE") or bool(observed)
        if valid and volume > 0:
            if no_execution:
                raise MarketEvidenceBlocked(f"{sid} {day}: QUOTE_AND_NO_EXECUTION_EVIDENCE_CONFLICT")
            return SessionOutcome("QUOTE", position, "EXACT_SESSION_LEGAL_QUOTE")
        if valid and volume == 0:
            return SessionOutcome("NO_EXECUTION", position, "EXACT_SESSION_OBSERVED_ZERO_VOLUME")
        if no_execution:
            ids = stop.evidence_ids if stop and stop.status == "EXCLUDE" else tuple(str(r["record_id"]) for r in observed)
            return SessionOutcome("NO_EXECUTION", None, "VERIFIED_FULL_SESSION_NO_EXECUTION", ids)
        raise MarketEvidenceBlocked(f"{sid} {day}: REQUIRED_SESSION_OUTCOME_UNKNOWN")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise MarketEvidenceBlocked(f"{stock_id} {session}: INVALID_SESSION_EVIDENCE") from exc


def require_completed_prefix_gaps(*, stock_id, frame, information_date,
                                  execution_date, trading_dates, context=None) -> None:
    """Verify missing sessions after the last completed bar before a decision.

    Continuing an existing order keeps its original bar clock. Every intervening
    exchange session must nevertheless have a no-execution outcome known by this
    decision's 08:30 cutoff. Today's row and future publications are never read.
    """
    try:
        info, execution = _day(information_date), _day(execution_date)
        dates = _calendar_dates(tuple(trading_dates))
        if info >= execution or info not in dates or execution not in dates:
            raise MarketEvidenceBlocked(f"{stock_id}: COMPLETED_PREFIX_BOUNDS_UNVERIFIED")
        cutoff = _cutoff(execution)
        for session in dates[bisect_left(dates, info) + 1:bisect_left(dates, execution)]:
            outcome = require_session_outcome(stock_id=stock_id, session=session, frame=frame,
                                              context=context, known_at=cutoff)
            if outcome.status != "NO_EXECUTION":
                raise MarketEvidenceBlocked(f"{stock_id} {session}: UNCONSUMED_COMPLETED_QUOTE")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise MarketEvidenceBlocked(f"{stock_id}: INVALID_COMPLETED_PREFIX_EVIDENCE") from exc


def require_session_path(*, stock_id, frame, start_date, through_date, evidence=None, known_at=None) -> None:
    """Validate needed sessions before existing lifecycle code mutates state.

    The caller retains its original expiry, target and holding clocks. A known
    non-execution session supplies no bar. A raw executable quote still needs
    the exact legal canonical bar consumed by that caller's management logic.
    """
    if evidence is None and hasattr(frame, "attrs"):
        evidence = frame.attrs.get("session_path_evidence")
    if not isinstance(evidence, SessionPathEvidence):
        raise MarketEvidenceBlocked("Explicit session path evidence is required")
    try:
        start, through = _day(start_date), _day(through_date)
        dates = _calendar_dates(tuple(evidence.trading_dates))
        if start > through or start not in dates or through not in dates or through > _day(evidence.through_date):
            raise MarketEvidenceBlocked(f"{stock_id}: REQUIRED_SESSION_PATH_BOUNDS_UNVERIFIED")
        for session in dates[bisect_left(dates, start):bisect_left(dates, through) + 1]:
            outcome = require_session_outcome(stock_id=stock_id, session=session,
                                              frame=evidence.outcome_frame, context=evidence.context,
                                              known_at=known_at)
            if outcome.status == "QUOTE":
                canonical = require_session_outcome(stock_id=stock_id, session=session,
                                                     frame=frame, context=evidence.context, known_at=known_at)
                if canonical.status != "QUOTE":
                    raise MarketEvidenceBlocked(f"{stock_id} {session}: RAW_AND_CANONICAL_EXECUTION_CONFLICT")
            elif _exact_row(frame, session)[0] is not None:
                canonical = require_session_outcome(stock_id=stock_id, session=session,
                                                     frame=frame, context=evidence.context, known_at=known_at)
                if canonical.status != "NO_EXECUTION":
                    raise MarketEvidenceBlocked(f"{stock_id} {session}: RAW_AND_CANONICAL_EXECUTION_CONFLICT")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise MarketEvidenceBlocked(f"{stock_id}: INVALID_SESSION_PATH_EVIDENCE") from exc
