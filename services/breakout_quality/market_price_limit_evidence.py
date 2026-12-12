"""Point-in-time market sample evidence, independent of strategy eligibility."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.market_distribution import BREAKOUT_QUALITY_MARKET_LIMIT_ARCHIVE
from core.file_integrity import compute_file_sha256
from core.market_data_bootstrap_requests import BootstrapHttpRequest
from core.market_data_storage_contract import resolve_market_data_request_parquet_path


def _checked(path: Path, sha: str) -> Path:
    if compute_file_sha256(path) != sha:
        raise ValueError(f"Market evidence hash mismatch: {path.name}")
    return path


def price_limit_members(frame: pd.DataFrame, day: str, symbols: pd.Index) -> np.ndarray:
    """Positive, ordered bounds on this security and this session. Ignore the reference price."""
    if (frame.empty or frame["date"].isna().any() or not frame["date"].eq(day).all()
            or frame["stock_id"].isna().any() or frame["stock_id"].duplicated().any()):
        raise ValueError("Expected one complete, unique date/security PriceLimit batch")
    ids = frame["stock_id"]
    if not all(isinstance(t, str) and t and t == t.strip() for t in ids):
        raise ValueError("Invalid PriceLimit security identifier")
    up = frame["limit_up"].to_numpy(dtype=float, na_value=np.nan)
    down = frame["limit_down"].to_numpy(dtype=float, na_value=np.nan)
    loc = symbols.get_indexer(ids)
    valid = np.isfinite(up) & np.isfinite(down) & (up > down) & (down > 0) & (loc >= 0)
    mask = np.zeros(len(symbols), dtype=bool)
    mask[loc[valid]] = True
    return mask


def same_day_adjusted_close_present(frame: pd.DataFrame, ticker: str, day: str) -> bool:
    if (frame["stock_id"].isna().any() or not frame["stock_id"].eq(ticker).all()
            or frame["date"].isna().any() or frame["date"].duplicated().any()):
        raise ValueError("Ambiguous adjusted-price boundary evidence")
    values = frame.loc[frame["date"] == day, "close"].to_numpy(dtype=float, na_value=np.nan)
    return bool(len(values) == 1 and np.isfinite(values[0]) and values[0] > 0)


class MarketLimitArchive:
    """Pinned Downloader receipts are provenance. Only consumed features enter FIT."""

    def __init__(self, project_root: Path, quote_snapshot: str):
        spec = BREAKOUT_QUALITY_MARKET_LIMIT_ARCHIVE
        self.root = project_root / spec["root"]
        if quote_snapshot != spec["quote_snapshot"]:
            raise ValueError("Market limit and quote snapshot mismatch")
        self.identity = {
            "daily": spec["daily_sha256"],
            "first_observation": spec["initial_adjusted_sha256"],
        }
        ledger = _checked(self.root / "committed.json", self.identity["daily"])
        boundary = _checked(self.root / "first_adj_observation" / "manifest.json",
                            self.identity["first_observation"])
        self.data = json.loads(ledger.read_text(encoding="utf-8"))
        self.boundary = json.loads(boundary.read_text(encoding="utf-8"))["items"]

    def mask(self, official_dates: pd.DatetimeIndex, instruments, cutoff):
        items = self.data["artifacts"]
        dates = official_dates[official_dates >= pd.Timestamp(items[0]["start_date"])]
        if (not len(dates) or dates[-1] != cutoff or len(items) != len(dates)
                or not dates.is_monotonic_increasing or dates.has_duplicates):
            raise ValueError("PriceLimit evidence does not cover the required calendar")
        symbols = pd.Index(instruments)
        mask = np.empty((len(dates), len(symbols)), dtype=bool)
        for i, (day, item) in enumerate(zip(dates.strftime("%Y-%m-%d"), items, strict=True)):
            req = BootstrapHttpRequest("TaiwanStockPriceLimit", "bulk_reference_dates", None, day, day)
            if (item["request_id"] != req.request_id or item["ordinal"] != i
                    or item["start_date"] != day or item["end_date"] != day
                    or item["dataset"] != req.dataset or item["data_id"] is not None):
                raise ValueError("Invalid exact-date PriceLimit receipt")
            path = resolve_market_data_request_parquet_path(self.root, self.data["manifest"], req)
            frame = pd.read_parquet(_checked(path, item["content_sha256"]))
            if len(frame) != item["row_count"]:
                raise ValueError("Incomplete PriceLimit evidence")
            mask[i] = price_limit_members(frame, day, symbols)
        return dates, mask

    def confirm_first_dates(self, values, dates, instruments, first_dates):
        evidence = {}
        for item in self.boundary:
            query = item["query"]
            key = (query["data_id"], item["first"])
            if query["dataset"] != "TaiwanStockPriceAdj" or key in evidence:
                raise ValueError("Invalid initial observation receipt")
            evidence[key] = item
        removed = 0
        for col, ticker in enumerate(instruments):
            day = first_dates.get(ticker)
            if day is None or day <= dates[0] or day not in dates:
                continue
            row = dates.get_loc(day)
            if not np.isfinite(values[row, col]):
                continue
            date = day.strftime("%Y-%m-%d")
            item = evidence.pop((ticker, date), None)
            if item is None or not ticker.isalnum():
                raise ValueError("Missing initial adjusted-price verification")
            path = self.root / "first_adj_observation" / (ticker + ".parquet")
            frame = pd.read_parquet(_checked(path, item["sha256"]))
            if len(frame) != item["rows"]:
                raise ValueError("Incomplete initial adjusted-price verification")
            if not same_day_adjusted_close_present(frame, ticker, date):
                values[row, col] = np.nan
                removed += 1
        if evidence:
            raise ValueError("Initial adjusted-price evidence is not aligned to this quote archive")
        return removed
