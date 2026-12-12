"""Immutable local FinMind source for causal market-distribution input only."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from config.market_data import RESEARCH_REQUIRED_CUTOFF
from core.breakout_quality_policy import get_continuous_ranker_execution_recipe
from core.breakout_quality_runtime import MARKET_SAMPLE_POSITIVE_LIMITS
from services.breakout_quality.market_price_limit_evidence import MarketLimitArchive
from core.file_integrity import canonical_json_sha256, compute_file_sha256, atomic_write_json, atomic_replace_with_retry
from core.market_data_instrument_universe import (
    build_historical_stock_etf_universe, build_historical_market_state_guard,
)
from core.market_data_storage_contract import resolve_market_data_request_parquet_path
from core.market_data_raw_quote import raw_research_observed_ohlc_mask, raw_market_positive_volume_mask
from filters.breakout_quality.market_distribution_features import (
    MARKET_DISTRIBUTION_CAPABILITY, build_market_distribution_features, market_distribution_contract,
)
from filters.breakout_quality.models.architectures import get_architecture_descriptor
from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive
from services.market_data.provider_snapshot_view import ProviderSnapshotView


def build_market_distribution_source(project_root, *, sample_policy=None, panel_output=None):
    """Read only required archived price/universe evidence; never download/promote."""
    root = Path(project_root).resolve()
    archive = load_ready_provider_snapshot_archive(root)
    view = ProviderSnapshotView(project_root=root, archive=archive)
    contract = market_distribution_contract(sample_policy)
    identity = {"snapshot": archive.snapshot_fingerprint, "contract": contract}
    limits = None
    if sample_policy == MARKET_SAMPLE_POSITIVE_LIMITS:
        limits = MarketLimitArchive(root, archive.snapshot_fingerprint)
        identity["market_evidence"] = limits.identity
    key = canonical_json_sha256(identity)
    folder = root / "outputs/research/breakout_quality/input_sources/market_distribution_v1" / key
    manifest_path, data_path = folder / "manifest.json", folder / "daily.parquet"
    cached = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["identity"] != key or manifest["contract"] != contract
                or manifest.get("market_evidence") != identity.get("market_evidence")
                or compute_file_sha256(data_path) != manifest["data_sha256"]):
            raise ValueError("market distribution source cache identity/hash conflict")
        daily = pd.read_parquet(data_path).set_index("date")
        daily.index = pd.DatetimeIndex(daily.index)
        cached = {"daily": daily, "contract": contract, "manifest": manifest, "path": manifest_path}
        if panel_output is None:
            return cached
    records = []

    def frames(dataset, data_id=None):
        for artifact in view.dataset_artifacts(dataset):
            if data_id is not None and str(artifact.data_id) != data_id:
                continue
            path = resolve_market_data_request_parquet_path(root, archive.manifest_fingerprint, artifact.to_request())
            actual = compute_file_sha256(path)
            if actual != artifact.content_sha256:
                raise ValueError(f"market input archived source hash drift: {dataset}/{artifact.data_id}")
            records.append({"path": path.relative_to(root).as_posix(), "sha256": actual,
                            "dataset": dataset, "data_id": artifact.data_id, "rows": artifact.row_count})
            yield pd.read_parquet(path)

    def one(dataset):
        items = list(frames(dataset))
        if not items:
            raise ValueError(f"market input lacks {dataset}")
        return pd.concat(items, ignore_index=True)

    archived = view.historical_instruments(source_dataset="TaiwanStockPrice")
    boundaries = {}
    first_dates = {}
    sample = None
    if limits is None:
        info, delisting = one("TaiwanStockInfo"), one("TaiwanStockDelisting")
        instruments = build_historical_stock_etf_universe(info, delisting)
        if set(instruments) != set(archived):
            raise ValueError("market historical stock/ETF pool differs from pinned raw archive")
        boundaries = build_historical_market_state_guard(info, historical_instruments=instruments)
    else:
        # Only the quote inventory is shared. A listing-life guard is not an
        # input to a positive-limit-evidenced market distribution.
        instruments = tuple(sorted(archived))
        if set(instruments) != set(view.historical_instruments(source_dataset="TaiwanStockPriceAdj")):
            raise ValueError("Market raw and adjusted archive inventories differ")
    dates = pd.DatetimeIndex(pd.to_datetime(one("TaiwanStockTradingDate")["date"])).normalize()
    cutoff = min(pd.Timestamp(archive.as_of_date), pd.Timestamp(RESEARCH_REQUIRED_CUTOFF))
    dates = dates[dates <= cutoff].sort_values().unique()
    if limits is not None:
        dates, sample = limits.mask(dates, instruments, cutoff)
    values = np.full((len(dates), len(instruments)), np.nan, dtype=np.float64)
    counts=[]
    for column, ticker in enumerate(instruments):
        raw_parts = list(frames("TaiwanStockPrice", ticker))
        adj_parts = list(frames("TaiwanStockPriceAdj", ticker))
        if not raw_parts or not adj_parts:
            raise ValueError(f"market historical instrument lacks archived source lane: {ticker}")
        raw, adj = pd.concat(raw_parts, ignore_index=True), pd.concat(adj_parts, ignore_index=True)
        if raw.empty or adj.empty:
            counts.append({"ticker":ticker,"raw_rows":len(raw),"adjusted_rows":len(adj),"valid_rows":0})
            continue
        for frame in (raw, adj):
            if set(frame.stock_id.astype(str)) != {ticker}:
                raise ValueError("market source ticker identity conflict")
            frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
            if frame.date.duplicated().any():
                raise ValueError("market source duplicate ticker/date")
        observed = raw.rename(columns={"open":"Open","max":"High","min":"Low","close":"Close"})
        raw_valid = raw_research_observed_ohlc_mask(observed) & raw_market_positive_volume_mask(raw)
        legal_raw = pd.DatetimeIndex(raw.loc[raw_valid, "date"])
        close = pd.to_numeric(adj["close"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(close) & (close > 0) & adj.date.isin(legal_raw).to_numpy()
        if ticker in boundaries:
            valid &= (adj.date > pd.Timestamp(boundaries[ticker])).to_numpy()
        indexes = dates.get_indexer(pd.DatetimeIndex(adj.date))
        valid &= indexes >= 0
        if sample is not None:
            first_dates[ticker] = adj.date.min()
            valid[valid] = sample[indexes[valid], column]
        values[indexes[valid], column] = close[valid]
        counts.append({"ticker":ticker,"raw_rows":len(raw),"adjusted_rows":len(adj),
                       "valid_rows":int(valid.sum()),"raw_unobserved_rows":int((~raw_valid).sum()),
                       "emerging_excluded_through":boundaries.get(ticker)})
        if (column + 1) % 400 == 0:
            print(f"[market input] {column+1}/{len(instruments)} historical instruments", flush=True)
    if limits is not None:
        removed = limits.confirm_first_dates(values, dates, instruments, first_dates)
        for count, total in zip(counts, np.isfinite(values).sum(axis=0), strict=True):
            count["valid_rows"] = int(total)
            count.pop("emerging_excluded_through", None)
    daily = build_market_distribution_features(values, dates)
    folder.mkdir(parents=True, exist_ok=True)
    if cached is not None:
        pd.testing.assert_frame_equal(daily, cached["daily"], check_freq=False)
        if records != cached["manifest"]["source_artifacts"]:
            raise ValueError("immutable market source provenance changed")
        np.savez_compressed(panel_output, closes=values, dates=dates.to_numpy(dtype="datetime64[D]"),
                            tickers=np.asarray(instruments))
        return cached
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".daily.", suffix=".parquet", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        daily.reset_index().to_parquet(temporary, index=False)
        atomic_replace_with_retry(temporary, data_path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {"identity":key,"contract":contract,"provider_snapshot":archive.snapshot_fingerprint,
                "provider_as_of":archive.as_of_date,"effective_cutoff":str(cutoff.date()),
                "data_sha256":compute_file_sha256(data_path),"source_artifacts":records,
                "historical_instrument_count":len(instruments),"transition_boundaries":boundaries,
                "instrument_counts":counts,"dates":len(daily),
                "representation_proof":"positive per-instrument prefix scaling cancels in returns and order/mean comparisons; arbitrary vendor corrections are not covered"}
    if limits is None:
        manifest["delisting_pool_count"] = len(set(delisting.stock_id.astype(str)).intersection(instruments))
    else:
        manifest.pop("transition_boundaries")
        manifest.update(market_evidence=limits.identity, unconfirmed_first_dates=removed)
    atomic_write_json(manifest_path, manifest)
    if panel_output is not None:
        np.savez_compressed(panel_output, closes=values, dates=dates.to_numpy(dtype="datetime64[D]"),
                            tickers=np.asarray(instruments))
    return {"daily":daily,"contract":contract,"manifest":manifest,"path":manifest_path}


def resolve_market_distribution_source(*, model_architecture, project_root, experiment_profile):
    if not get_architecture_descriptor(model_architecture).has_capability(MARKET_DISTRIBUTION_CAPABILITY):
        return None
    recipe = get_continuous_ranker_execution_recipe(experiment_profile)
    if recipe.model_architecture != model_architecture:
        raise ValueError("Market input architecture does not match the requested profile")
    return build_market_distribution_source(project_root, sample_policy=recipe.market_sample_policy)
