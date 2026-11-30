"""Explicit, isolated market evidence for Trading engineering fixtures."""
from pathlib import Path
import hashlib
import json

import pandas as pd

from core.market_data_premarket_policy import PremarketEvidenceContext, SessionPathEvidence, premarket_evidence_receipt_path


def publish_trading_premarket_fixture(root, *, tickers, effective_from):
    path = premarket_evidence_receipt_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"Synthetic official publication fixture; never production market evidence.\n"
    source = path.parent / "synthetic_publication.txt"
    source.write_bytes(raw)
    published = (pd.Timestamp(effective_from) - pd.Timedelta(days=1)).strftime("%Y-%m-%dT12:00:00+08:00")
    payload = {
        "schema_version": 1,
        "sources": {"fixture": {
            "authority": "TWSE", "source_url": "https://www.twse.com.tw/synthetic-fixture",
            "source_path": source.name, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "kind": "historical_publication", "original_published_at": published,
            "original_publication_verified": True, "revision_review_complete": True,
            "revision_conflict": False,
        }},
        "memberships": [{"record_id": f"member-{ticker}", "source_id": "fixture",
                         "stock_id": str(ticker), "market": "twse", "instrument_kind": "stock",
                         "effective_from": str(effective_from), "effective_through": None}
                        for ticker in tickers],
        "announcements": [], "outcomes": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


class SyntheticTradingEvidenceView:
    """Storage mock with explicit calendar and raw daily observations."""
    def __init__(self, frames, *, sessions=None):
        self.frames = frames
        self.sessions = tuple(sessions or sorted({pd.Timestamp(d).strftime("%Y-%m-%d")
                                                for frame in frames.values() for d in frame.index}))

    def read_dataset_frame(self, dataset, *, columns=None, data_id=None, start_date=None, end_date=None):
        if dataset == "TaiwanStockTradingDate":
            value = pd.DataFrame({"date": self.sessions})
        elif dataset == "TaiwanStockPrice":
            parts = []
            for ticker, frame in self.frames.items():
                if data_id is not None and str(ticker) != str(data_id):
                    continue
                part = frame.rename(columns={"Open": "open", "High": "max", "Low": "min",
                                             "Close": "close", "Volume": "Trading_Volume"}).copy()
                part["date"] = pd.to_datetime(part.index).strftime("%Y-%m-%d")
                part["stock_id"] = ticker
                parts.append(part.reset_index(drop=True))
            value = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
        else:
            raise AssertionError(f"Unexpected synthetic evidence dataset: {dataset}")
        if start_date is not None:
            value = value.loc[value.date >= str(start_date)]
        if end_date is not None:
            value = value.loc[value.date <= str(end_date)]
        return value.loc[:, list(columns)].copy() if columns else value.copy()


def synthetic_session_path_evidence(frame, *, sessions=None, through_date=None):
    """Explicit fixture calendar/raw rows; missing-session tests pass a wider calendar."""
    dates = tuple(sessions or pd.to_datetime(frame.index).strftime("%Y-%m-%d"))
    return SessionPathEvidence(dates, frame.copy(), PremarketEvidenceContext.from_payload(),
                               through_date or max(dates))


def _inspection_with_synthetic_market_evidence(chart, inspection):
    from copy import deepcopy
    value = deepcopy(inspection)
    if value.get("session_path_evidence") is None:
        frame = value.get("prefill_market_frame")
        if frame is None:
            dates = chart.get("date_labels")
            if dates is None:
                dates = chart.get("dates")
            frame = pd.DataFrame({key.title(): list(chart.get(key, []))
                                  for key in ("open", "high", "low", "close", "volume")},
                                 index=pd.to_datetime(dates))
        if not frame.empty:
            value["session_path_evidence"] = synthetic_session_path_evidence(frame)
    return value


def project_synthetic_trading_chart_payload(chart, inspection, *, params=None):
    from services.trading.single_stock_inspection import project_trading_single_stock_chart_payload
    return project_trading_single_stock_chart_payload(
        chart, _inspection_with_synthetic_market_evidence(chart, inspection), params=params,
    )


def build_synthetic_trading_lifecycle_timeline(inspection, chart, *, params=None):
    from services.trading.single_stock_inspection import build_trading_single_stock_lifecycle_timeline
    return build_trading_single_stock_lifecycle_timeline(
        _inspection_with_synthetic_market_evidence(chart, inspection), chart, params=params,
    )


def build_synthetic_trading_prefill_timeline(inspection, chart, *, params=None):
    from services.trading.single_stock_inspection import _build_trading_prefill_lifecycle_timeline
    return _build_trading_prefill_lifecycle_timeline(
        _inspection_with_synthetic_market_evidence(chart, inspection), chart, params=params,
    )
