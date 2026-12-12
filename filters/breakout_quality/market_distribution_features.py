"""Causal market close-distribution features and an input-only sequence adapter."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from core.breakout_quality_runtime import MARKET_SAMPLE_POSITIVE_LIMITS

MARKET_DISTRIBUTION_CAPABILITY = "market_cross_sectional_distribution_input"
MARKET_DISTRIBUTION_CONTRACT_ID = "market_cross_sectional_close_distribution_22_v1"
MARKET_DISTRIBUTION_HORIZONS = (20, 60, 120)
MARKET_DISTRIBUTION_FEATURES = (
    "up_fraction", "down_fraction", "return_mean_pp", "return_population_std_pp",
    "return_p10_pp", "return_p25_pp", "return_p50_pp", "return_p75_pp", "return_p90_pp",
    "new_high_20", "new_low_20", "new_high_60", "new_low_60", "new_high_120", "new_low_120",
    "above_previous_ma_20", "above_previous_ma_60", "above_previous_ma_120",
    "return_available", "history_20_available", "history_60_available", "history_120_available",
)


def market_distribution_contract(sample_policy=None) -> dict:
    contract = {
        "contract_id": MARKET_DISTRIBUTION_CONTRACT_ID,
        "features": list(MARKET_DISTRIBUTION_FEATURES),
        "horizons": list(MARKET_DISTRIBUTION_HORIZONS),
        "return": "100*(current_close/previous_official_exchange_session_close-1)",
        "valid_close": "historical_stock_etf_guard_and_exact_raw_observed_positive_ohlc_and_positive_volume_and_positive_adjusted_close",
        "universe": "canonical_historical_stock_etf_pool_with_emerging_transition_guard_and_exact_quote_date_presence",
        "history": "current_plus_complete_previous_h_official_exchange_sessions_no_forward_fill",
        "reference": "strict_previous_h_max_min_mean_excluding_current",
        "mean_comparison_precision": "strict_positive_gap_outside_binary64_summation_roundoff_interval_gamma_h_plus_2; indeterminate_roundoff_is_tie",
        "quantile_method": "linear", "std_ddof": 0,
        "breadth_scale": "fraction_0_1_no_window_normalization",
        "return_scale": "percentage_points_no_full_history_normalization",
        "mask": "binary_denominator_positive_else_family_numeric_zero",
        "alignment": "original_benchmark_actual_history_dates",
        "fit_identity": "contract_and_only_actual_consumed_benchmark_windows_not_future_sidecar_rows",
    }

    if sample_policy is not None:
        if sample_policy != MARKET_SAMPLE_POSITIVE_LIMITS:
            raise ValueError("Unknown distribution sample policy")
        contract.update(
            contract_id="market_close_distribution_22_positive_daily_limits_v1",
            market_sample_policy=sample_policy,
            universe="same_security_and_date_finite_limit_up_gt_limit_down_gt_zero",
            valid_close="observed_positive_raw_ohlc_positive_volume_positive_adjusted_close_confirm_first_date",
        )
    return contract


def build_market_distribution_features(closes: np.ndarray, calendar) -> pd.DataFrame:
    """Input is an official-session x historical-instrument matrix, missing=NaN.

    Eligibility belongs to the source owner. All rolling computations stay on
    this dense official calendar: a missing stock session never collapses time.
    """
    values = np.asarray(closes, dtype=np.float64)
    dates = pd.DatetimeIndex(calendar).normalize()
    if values.ndim != 2 or len(values) != len(dates) or values.shape[1] < 1:
        raise ValueError("market close panel/calendar shape mismatch")
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("market calendar must be unique and ordered")
    if np.any(np.isfinite(values) & (values <= 0)) or np.isinf(values).any():
        raise ValueError("market valid close must be finite and positive, otherwise NaN")
    out = np.zeros((len(dates), len(MARKET_DISTRIBUTION_FEATURES)), dtype=np.float64)
    denominators = np.zeros((len(dates), 4), dtype=np.int64)
    valid = np.isfinite(values)
    returns = np.full_like(values, np.nan)
    adjacent = valid[1:] & valid[:-1]
    np.divide(values[1:], values[:-1], out=returns[1:], where=adjacent)
    returns[1:] = (returns[1:] - 1.0) * 100.0
    for row in range(len(dates)):
        local = returns[row, np.isfinite(returns[row])]
        denominators[row, 0] = len(local)
        if len(local):
            out[row, :9] = (
                np.mean(local > 0), np.mean(local < 0), np.mean(local), np.std(local, ddof=0),
                *np.quantile(local, (0.1, 0.25, 0.5, 0.75, 0.9), method="linear"),
            )
            out[row, 18] = 1.0
    previous = pd.DataFrame(values).shift(1)
    for index, horizon in enumerate(MARKET_DISTRIBUTION_HORIZONS):
        rolling = previous.rolling(horizon, min_periods=horizon)
        mean = rolling.mean().to_numpy()
        eligible = valid & np.isfinite(mean)
        count = eligible.sum(axis=1)
        denominators[:, index + 1] = count
        for column, reference, higher in (
            (9 + 2 * index, rolling.max().to_numpy(), True),
            (10 + 2 * index, rolling.min().to_numpy(), False),
            (15 + index, mean, True),
        ):
            hits = ((values > reference) if higher else (values < reference)) & eligible
            if column == 15 + index:
                # Standard forward-error bound for h summands and division.
                # Price restatement must not turn a mathematical equality into
                # a breadth hit through sub-ULP rounding. This is numerical tie
                # handling, independent of outcomes, not a tunable market gap.
                epsilon = np.finfo(np.float64).eps
                gamma = (horizon + 2) * epsilon / (1 - (horizon + 2) * epsilon)
                bound = gamma * np.maximum(np.abs(values), np.abs(reference))
                hits &= (values - reference) > bound
            np.divide(hits.sum(axis=1), count, out=out[:, column], where=count > 0)
        out[:, 19 + index] = (count > 0).astype(float)
    frame = pd.DataFrame(out.astype(np.float32), index=dates, columns=MARKET_DISTRIBUTION_FEATURES)
    frame.index.name = "date"
    for index, name in enumerate(("return", "20", "60", "120")):
        frame[f"denominator_{name}"] = denominators[:, index]
    frame["valid_close_count"] = valid.sum(axis=1)
    return frame


class MarketDistributionFeatureBank:
    """Append common market history without altering base sample or price logic."""

    def __init__(self, base, daily: pd.DataFrame, benchmark_dates, source_contract: dict):
        self.base = base
        self.contract = dict(source_contract)
        dates = pd.DatetimeIndex(benchmark_dates).normalize()
        if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
            raise ValueError("market sidecar date identity invalid")
        # The benchmark can begin years before a bounded market archive. Never
        # shorten a stock window, substitute earlier dates or consume warm-up rows.
        self._market_start = 0
        if self.contract.get("market_sample_policy") == MARKET_SAMPLE_POSITIVE_LIMITS:
            warmup = max(MARKET_DISTRIBUTION_HORIZONS)
            if len(daily) <= warmup or not daily.index.is_monotonic_increasing:
                raise ValueError("Market evidence lacks a complete history")
            self._market_start = int(dates.searchsorted(daily.index[warmup]))
        required = dates[self._market_start:]
        if not len(required) or not required.isin(daily.index).all():
            raise ValueError("market sidecar missing original benchmark dates")
        self.market_dates = dates.to_numpy(dtype="datetime64[D]")
        self.market_values = daily.reindex(dates)[list(MARKET_DISTRIBUTION_FEATURES)].to_numpy(dtype=np.float32)
        if not np.isfinite(self.market_values[self._market_start:]).all():
            raise ValueError("market sidecar contains non-finite feature")
        self.feature_columns = (*base.feature_columns, *MARKET_DISTRIBUTION_FEATURES)
        self.manifest_feature_columns = self.feature_columns

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def __len__(self):
        return len(self.base)

    @property
    def shape(self):
        return (*self.base.shape[:2], len(self.feature_columns))

    @property
    def ndim(self):
        return 3

    def __getitem__(self, item):
        original = self.base[item]
        scalar = original.ndim == 2
        positions = np.atleast_1d(self.base._benchmark_positions[item]).astype(np.int64)
        width = self.base.shape[1]
        indexes = positions[:, None] + np.arange(-width + 1, 1, dtype=np.int64)
        if np.any(indexes < self._market_start):
            raise ValueError("market sequence lacks original benchmark window")
        appended = self.market_values[indexes]
        result = np.concatenate((original[None] if scalar else original, appended), axis=2)
        return result[0] if scalar else result

    def fitting_input_sha256(self, ordered_ids):
        positions = np.unique(self.base._benchmark_positions[np.asarray(ordered_ids, dtype=np.int64)])
        width = self.base.shape[1]
        consumed = np.unique((positions[:, None] + np.arange(-width + 1, 1)).reshape(-1))
        if np.any(consumed < self._market_start):
            raise ValueError("market FIT projection contains incomplete benchmark history")
        digest = sha256(json.dumps(self.contract, sort_keys=True, separators=(",", ":")).encode())
        digest.update(self.market_dates[consumed].astype("<M8[D]").tobytes())
        digest.update(self.market_values[consumed].astype("<f4").tobytes())
        return digest.hexdigest()
