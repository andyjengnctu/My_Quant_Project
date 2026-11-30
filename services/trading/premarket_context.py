"""Trading adapters for the shared market eligibility and outcome evidence owner.

The finalized information day is distinct from the next exchange session.  This
module only binds verified storage to that shared policy; it never obtains a
future session from an individual ticker's next quote or invents missing bars.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

from core.file_integrity import canonical_json_sha256
from core.market_data_premarket_policy import (
    MarketEvidenceBlocked,
    PremarketEvidenceContext,
    SessionPathEvidence,
    load_premarket_evidence_context,
    premarket_decision_time,
    premarket_execution_contract,
    require_premarket_eligibility,
    require_session_path,
)
from core.trading_identity import normalize_trading_date, normalize_trading_ticker


def trading_exchange_sessions(view, *, start_date=None, end_date=None) -> tuple[str, ...]:
    if not callable(getattr(view, "read_dataset_frame", None)):
        raise MarketEvidenceBlocked("BLOCKED: Trading canonical market evidence view is unavailable")
    frame = view.read_dataset_frame(
        "TaiwanStockTradingDate", columns=("date",),
        start_date=start_date, end_date=end_date,
    )
    if frame.empty or "date" not in frame:
        raise MarketEvidenceBlocked("BLOCKED: Trading lacks the canonical exchange calendar")
    dates = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
    return tuple(sorted(set(dates)))


@dataclass(frozen=True)
class TradingPremarketContext:
    information_date: str
    execution_date: str
    trading_dates: tuple[str, ...]
    evidence: Any

    def permits(self, ticker: str) -> bool:
        return require_premarket_eligibility(
            stock_id=normalize_trading_ticker(ticker),
            information_date=self.information_date,
            execution_date=self.execution_date,
            trading_dates=self.trading_dates,
            context=self.evidence,
            # Existing Trading's stock/ETF pool and strategy rules are applied
            # before this seam. The shared owner additionally requires the
            # historical listed-market identity, including the ETF kind.
            original_etf_allowed=True,
        )

    def receipt(self) -> dict[str, Any]:
        evidence = self.evidence.to_payload()
        return {
            "information_date": self.information_date,
            "execution_date": self.execution_date,
            "decision_at": premarket_decision_time(self.execution_date).isoformat(),
            "execution_contract": premarket_execution_contract(),
            "trading_dates": list(self.trading_dates),
            "evidence": evidence,
            "evidence_sha256": canonical_json_sha256(evidence),
        }


def resolve_trading_premarket_context(project_root, *, view, information_date) -> TradingPremarketContext:
    information = normalize_trading_date(information_date, allow_none=False)
    sessions = trading_exchange_sessions(view)
    if information not in sessions:
        raise MarketEvidenceBlocked(f"BLOCKED: information day {information} is not a verified exchange session")
    later = tuple(session for session in sessions if session > information)
    if not later:
        raise MarketEvidenceBlocked(f"BLOCKED: canonical next exchange session after {information} is unavailable")
    return TradingPremarketContext(
        information, later[0], sessions, load_premarket_evidence_context(project_root),
    )


def validate_trading_premarket_receipt(payload: Mapping[str, Any]) -> None:
    """Revalidate a frozen plan, without replacing its cutoff with a newer day."""
    receipt = payload.get("premarket_eligibility")
    if not isinstance(receipt, Mapping):
        raise MarketEvidenceBlocked("BLOCKED: proposed orders lack verified premarket eligibility")
    if receipt.get("execution_contract") != premarket_execution_contract():
        raise MarketEvidenceBlocked("BLOCKED: proposed orders use a different market eligibility contract")
    if receipt.get("decision_at") != premarket_decision_time(receipt.get("execution_date")).isoformat():
        raise MarketEvidenceBlocked("BLOCKED: proposed orders lack the canonical premarket cutoff")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, Mapping) or canonical_json_sha256(evidence) != receipt.get("evidence_sha256"):
        raise MarketEvidenceBlocked("BLOCKED: proposed-order market evidence fingerprint mismatch")
    if str(receipt.get("information_date")) != str(payload.get("information_date")):
        raise MarketEvidenceBlocked("BLOCKED: proposed-order information day disagrees with its eligibility receipt")
    if payload.get("execution_date") is not None and str(receipt.get("execution_date")) != str(payload.get("execution_date")):
        raise MarketEvidenceBlocked("BLOCKED: proposed-order execution day disagrees with its eligibility receipt")
    context = TradingPremarketContext(
        str(receipt["information_date"]), str(receipt.get("execution_date") or ""),
        tuple(str(value) for value in receipt.get("trading_dates") or ()),
        PremarketEvidenceContext.from_payload(evidence),
    )
    for order in payload.get("orders") or ():
        if not context.permits(str(order.get("ticker") or "")):
            raise MarketEvidenceBlocked("BLOCKED: proposed order is excluded by its original premarket evidence")


def require_trading_lifecycle_observations(
    project_root, *, view, ticker, frame, start_date, through_date, context=None,
) -> None:
    """Bind raw storage and delegate the necessary interval to the shared owner."""
    evidence = bind_trading_session_path_evidence(
        project_root, view=view, ticker=ticker, frame=frame,
        through_date=through_date, context=context,
    )
    require_session_path(stock_id=ticker, frame=frame, start_date=start_date,
                         through_date=through_date, evidence=evidence)


def bind_trading_session_path_evidence(project_root, *, view, ticker, frame, through_date, context=None):
    """Attach operation-local raw/calendar evidence, without adding adjusted bars."""
    ticker = normalize_trading_ticker(ticker)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise MarketEvidenceBlocked("BLOCKED: Trading lifecycle has no canonical price prefix")
    start = pd.Timestamp(frame.index.min()).strftime("%Y-%m-%d")
    through = normalize_trading_date(through_date, allow_none=False)
    if start > through:
        raise MarketEvidenceBlocked("BLOCKED: lifecycle origin exceeds finalized information day")
    sessions = trading_exchange_sessions(view, start_date=start, end_date=through)
    if start not in sessions or through not in sessions:
        raise MarketEvidenceBlocked("BLOCKED: lifecycle boundary lacks a verified exchange session")
    raw = view.read_dataset_frame(
        "TaiwanStockPrice", data_id=ticker,
        columns=("date", "stock_id", "open", "max", "min", "close", "Trading_Volume"),
        start_date=start, end_date=through,
    ).rename(columns={"date": "Date", "open": "Open", "max": "High", "min": "Low",
                      "close": "Close", "Trading_Volume": "Volume"})
    if "Date" in raw:
        raw = raw.set_index(pd.to_datetime(raw["Date"], errors="raise").dt.normalize())
    evidence = context if context is not None else load_premarket_evidence_context(project_root)
    result = SessionPathEvidence(sessions, raw, evidence, through)
    frame.attrs["session_path_evidence"] = result
    return result
