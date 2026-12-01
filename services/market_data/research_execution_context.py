"""Bind verified exchange-calendar metadata at Research execution boundaries.

This adapter never infers market sessions from ticker quote rows and never
changes the price-model universe, numeric values, or the canonical sanitizer.
Explicit caller-supplied calendars (including public synthetic fixtures) retain
their identity. Coverage of a necessary execution path is checked by its owner.
"""
from pathlib import Path

import pandas as pd

from core.file_integrity import canonical_json_sha256
from core.market_data_premarket_policy import (
    MarketEvidenceBlocked, load_premarket_evidence_context, premarket_execution_identity,
)


def load_research_exchange_calendar(project_root=None):
    from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive
    from services.breakout_quality.trade_count_source import load_verified_exchange_calendar

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    try:
        archive = load_ready_provider_snapshot_archive(root)
        dates = load_verified_exchange_calendar(root, archive.snapshot_fingerprint)
        if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("invalid verified exchange calendar")
        sessions = dates.strftime("%Y-%m-%d").tolist()
        return sessions, {
            "source_dataset": "TaiwanStockTradingDate",
            "provider_snapshot_fingerprint": archive.snapshot_fingerprint,
            "calendar_sha256": canonical_json_sha256(sessions),
        }
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise MarketEvidenceBlocked(f"BLOCKED: Research requires a verified exchange calendar: {exc}") from exc


def research_market_execution_identity(project_root=None, *, stock_ids=None):
    """Content identity of execution inputs, separate from every price FIT.

    The verified reader retains the archive proof. Only canonical calendar
    content enters this identity, so unrelated snapshot refreshes do not change
    it. A missing calendar is a BLOCKED descriptor, never an empty READY source.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    # AI: Only callers that know their complete input universe may project it.
    # Unscoped scientific producers retain the full evidence identity.
    identity = (premarket_execution_identity(root) if stock_ids is None
                else premarket_execution_identity(root, stock_ids=stock_ids))
    try:
        _dates, proof = load_research_exchange_calendar(root)
        identity["exchange_calendar"] = {
            "status": "VERIFIED",
            "source_dataset": "TaiwanStockTradingDate",
            "calendar_sha256": proof["calendar_sha256"],
        }
    except MarketEvidenceBlocked as exc:
        identity["exchange_calendar"] = {
            "status": "BLOCKED", "source_dataset": "TaiwanStockTradingDate",
            "reason": str(exc),
        }
    return identity


def bind_research_execution_context(frames, project_root=None, *, evaluation_end_date=None, declare_batch_end=False):
    """Attach runtime metadata in memory before worker dispatch; no file writes."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    declared_end = evaluation_end_date
    if declared_end is None and declare_batch_end:
        # This is the original complete input batch's requested DATA_END, not
        # an exchange-calendar tail or an inferred session grid for one ticker.
        ends = [pd.Timestamp(frame.index[-1]) for frame in frames.values() if not frame.empty]
        ends.extend(pd.Timestamp(frame.attrs["execution_evaluation_end"])
                    for frame in frames.values() if frame.attrs.get("execution_evaluation_end") is not None)
        declared_end = max(ends) if ends else None
    if declared_end is not None:
        declared_end = pd.Timestamp(declared_end)
        if pd.isna(declared_end) or declared_end.tzinfo is not None or declared_end != declared_end.normalize():
            raise MarketEvidenceBlocked("BLOCKED: execution evaluation end must be a normalized local date")
    verified = None
    evidence = None
    starts = [pd.Timestamp(frame.index[0]) for frame in frames.values() if not frame.empty]
    starts.extend(pd.Timestamp(frame.attrs['execution_evaluation_start']) for frame in frames.values()
                  if frame.attrs.get('execution_evaluation_start') is not None)
    declared_start = min(starts) if declare_batch_end and starts else None
    for ticker, frame in frames.items():
        # No price prefix means no execution decision or outcome to establish.
        # Preserve existing empty-result/chart behavior without provider IO.
        if frame.empty:
            continue
        if "exchange_calendar" not in frame.attrs:
            if verified is None:
                verified = load_research_exchange_calendar(root)
            frame.attrs["exchange_calendar"] = list(verified[0])
            frame.attrs["exchange_calendar_evidence"] = dict(verified[1])
        try:
            declared = pd.DatetimeIndex(frame.attrs["exchange_calendar"])
            if (declared.empty or declared.hasnans or declared.has_duplicates
                    or not declared.is_monotonic_increasing or declared.tz is not None
                    or not declared.equals(declared.normalize())):
                raise ValueError("sessions must be unique normalized local dates")
        except (ValueError, TypeError) as exc:
            raise MarketEvidenceBlocked(f"BLOCKED: invalid explicit exchange calendar for {ticker}: {exc}") from exc
        if "premarket_evidence" not in frame.attrs:
            if evidence is None:
                evidence = load_premarket_evidence_context(root).to_payload()
            frame.attrs["premarket_evidence"] = evidence
        if declared_end is not None:
            frame.attrs["execution_evaluation_end"] = declared_end.strftime("%Y-%m-%d")
        if declared_start is not None:
            frame.attrs['execution_evaluation_start'] = declared_start.strftime('%Y-%m-%d')
    return frames


def resolve_research_execution_date(value, name):
    """AI: A session bound is a local date, never a silently truncated instant."""
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is not None or stamp != stamp.normalize():
            raise ValueError("expected a normalized local date")
        return stamp
    except (ValueError, TypeError) as exc:
        raise MarketEvidenceBlocked(f"BLOCKED: invalid execution {name}: {exc}") from exc


def research_execution_source_bounds(frames):
    """AI: Inspect input bounds without claiming calendar or execution readiness."""
    starts, ends = [], []
    for data in frames.values():
        metadata = data.attrs if isinstance(data, pd.DataFrame) else data
        dates = data.index if isinstance(data, pd.DataFrame) else data.get('dates', ())
        if len(dates) == 0:
            continue
        starts.append(resolve_research_execution_date(metadata.get('execution_evaluation_start') or dates[0], 'source start'))
        ends.append(resolve_research_execution_date(metadata.get('execution_evaluation_end') or dates[-1], 'source end'))
    return (min(starts), max(ends)) if starts else (None, None)


def _research_calendar(frames):
    """Validate the shared calendar independently of any consumer's scope."""
    calendar = None
    for ticker, data in frames.items():
        metadata = data.attrs if isinstance(data, pd.DataFrame) else data
        dates = data.index if isinstance(data, pd.DataFrame) else data.get('dates', ())
        if len(dates) == 0:
            continue
        raw_calendar = metadata.get('exchange_calendar')
        if raw_calendar is None:
            raise MarketEvidenceBlocked(f'BLOCKED: canonical exchange calendar missing for {ticker}')
        declared = pd.DatetimeIndex(raw_calendar)
        if (declared.empty or declared.hasnans or declared.has_duplicates
                or not declared.is_monotonic_increasing or declared.tz is not None
                or not declared.equals(declared.normalize())):
            raise MarketEvidenceBlocked(f'BLOCKED: invalid canonical exchange calendar for {ticker}')
        if calendar is not None and not calendar.equals(declared):
            raise MarketEvidenceBlocked('BLOCKED: market inputs declare conflicting exchange calendars')
        calendar = declared
    return calendar


def research_preparation_dates(frames):
    """Project prepared indexes only; never establish execution readiness.

    Prices, indicators and original input bounds stay intact. A later execution
    owner must validate its original request with research_execution_dates;
    standalone/PIT preparation that really executes history retains its own
    strict coverage check. This projection cannot authorize that history.
    """
    calendar = _research_calendar(frames)
    if calendar is None:
        return (), ()
    lower, upper = research_execution_source_bounds(frames)
    return tuple(calendar), tuple(calendar[(calendar >= lower) & (calendar <= upper)])


def research_execution_dates(frames, *, start_date=None, end_date=None,
                             start_year=None, end_year=None):
    """Return one calendar and the consumer's declared execution grid.

    Quote endpoints establish default source bounds only. Explicit consumer
    bounds are resolved before coverage, independently of feature prefixes.
    Year selectors restrict original input bounds; exact dates are authoritative.
    Upstream work that actually executes history retains its own strict gate.
    """
    calendar = _research_calendar(frames)
    if calendar is None:
        return (), ()
    source_start, source_end = research_execution_source_bounds(frames)
    lower = source_start if start_date is None else resolve_research_execution_date(start_date, 'start')
    upper = source_end if end_date is None else resolve_research_execution_date(end_date, 'end')
    try:
        if start_date is None and start_year is not None:
            lower = max(lower, pd.Timestamp(year=int(start_year), month=1, day=1))
        if end_date is None and end_year is not None:
            upper = min(upper, pd.Timestamp(year=int(end_year), month=12, day=31))
    except (ValueError, TypeError, OverflowError) as exc:
        raise MarketEvidenceBlocked(f'BLOCKED: invalid execution year: {exc}') from exc
    if lower > upper or lower < calendar[0] or upper > calendar[-1]:
        raise MarketEvidenceBlocked('BLOCKED: canonical calendar does not cover original execution scope')
    return tuple(calendar), tuple(calendar[(calendar >= lower) & (calendar <= upper)])


# AI: The service owns all provider IO. Lower layers see only neutral callables.
# Resolve the canonical functions at call time so injected tests use that owner.
def _port_calendar_loader(project_root=None):
    return load_research_exchange_calendar(project_root)


def _port_identity_resolver(project_root=None, *, stock_ids=None):
    return research_market_execution_identity(project_root, stock_ids=stock_ids)


from core.market_data_execution_port import bind_market_data_execution_port
bind_market_data_execution_port(
    calendar_loader=_port_calendar_loader, identity_resolver=_port_identity_resolver,
)
