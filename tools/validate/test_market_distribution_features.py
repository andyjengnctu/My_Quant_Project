"""Independent scientific examples for causal market sequence input."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.breakout_quality_runtime import MARKET_SAMPLE_POSITIVE_LIMITS
from filters.breakout_quality.market_distribution_features import (
    MARKET_DISTRIBUTION_FEATURES, MarketDistributionFeatureBank,
    build_market_distribution_features, market_distribution_contract,
)
from services.breakout_quality.market_price_limit_evidence import (
    price_limit_members, same_day_adjusted_close_present,
)
from services.breakout_quality.market_distribution_source import build_market_distribution_source


class _BaseBank:
    def __init__(self):
        self.feature_columns = tuple(f"original_{i}" for i in range(10))
        self._benchmark_positions = np.array([299, 310])
        self.data = np.arange(2*300*10, dtype=np.float32).reshape(2,300,10)/100
        self.shape = self.data.shape

    def __len__(self):
        return 2

    def __getitem__(self, item):
        return self.data[item]


class MarketDistributionFeatureCases(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2010-01-01", periods=330)
        steps = np.arange(len(self.dates), dtype=float)
        self.prices = np.column_stack((100+steps, 500-steps, np.full(len(steps),100.0)))

    def test_strict_prior_h_breadth_and_absolute_fraction(self):
        row = build_market_distribution_features(self.prices, self.dates).iloc[124]
        for horizon in (20,60,120):
            self.assertEqual(row[f"denominator_{horizon}"],3)
            for key in (f"new_high_{horizon}",f"new_low_{horizon}",f"above_previous_ma_{horizon}"):
                self.assertAlmostEqual(row[key],1/3,places=7)
        self.assertAlmostEqual(row.up_fraction,1/3,places=7)
        self.assertAlmostEqual(row.down_fraction,1/3,places=7)

    def test_population_std_linear_quantile_and_percentage_points(self):
        frame = build_market_distribution_features(np.array([[100.,100.,100.],[90.,100.,110.]]),self.dates[:2])
        row=frame.iloc[1]
        self.assertAlmostEqual(row.return_mean_pp,0,places=6)
        self.assertAlmostEqual(row.return_population_std_pp,np.sqrt(200/3),places=6)
        self.assertAlmostEqual(row.return_p10_pp,-8,places=6)
        self.assertAlmostEqual(row.return_p90_pp,8,places=6)

    def test_missing_session_is_not_flat_or_previous_available_quote(self):
        self.prices[123,0]=np.nan
        frame=build_market_distribution_features(self.prices,self.dates)
        self.assertEqual(frame.iloc[124].denominator_return,2)
        self.assertEqual(frame.iloc[124].denominator_20,2)
        self.assertEqual(frame.iloc[143].denominator_20,2)
        self.assertEqual(frame.iloc[144].denominator_20,3)

    def test_empty_family_is_neutral_with_explicit_masks(self):
        prices=np.full((125,2),np.nan)
        frame=build_market_distribution_features(prices,self.dates[:125])
        self.assertTrue((frame.to_numpy()==0).all())
        frame=build_market_distribution_features(self.prices,self.dates)
        self.assertEqual(frame.iloc[119].history_120_available,0)
        self.assertEqual(frame.iloc[120].history_120_available,1)

    def test_future_prefix_and_instrument_scaling(self):
        full=build_market_distribution_features(self.prices,self.dates)
        prefix=build_market_distribution_features(self.prices[:210],self.dates[:210])
        np.testing.assert_array_equal(full.iloc[:210].to_numpy(),prefix.to_numpy())
        scaled=build_market_distribution_features(self.prices*np.array([.125,4.,3.7]),self.dates)
        np.testing.assert_allclose(full.to_numpy(),scaled.to_numpy(),rtol=0,atol=1e-6)

    def test_mean_roundoff_tie_and_strict_resolvable_positive_gap(self):
        prices=np.full((125,2),0.1)
        prices[-1,1]=0.1000000001
        row=build_market_distribution_features(prices,self.dates[:125]).iloc[-1]
        for horizon in (20,60,120):
            self.assertEqual(row[f"above_previous_ma_{horizon}"],0.5)
        scaled=build_market_distribution_features(prices*np.array([7.31,.13]),self.dates[:125]).iloc[-1]
        for horizon in (20,60,120):
            self.assertEqual(scaled[f"above_previous_ma_{horizon}"],0.5)

    def _daily_with_warmup(self):
        history = pd.bdate_range(end=self.dates[0], periods=121)[:-1]
        prices = np.vstack((self.prices[:120], self.prices))
        return build_market_distribution_features(prices, history.append(self.dates))

    def test_input_preserves_original_and_uses_actual_benchmark_dates(self):
        daily = self._daily_with_warmup()
        base=_BaseBank()
        contract = market_distribution_contract(MARKET_SAMPLE_POSITIVE_LIMITS)
        bank = MarketDistributionFeatureBank(base, daily, self.dates, contract)
        self.assertEqual(bank.shape,(2,300,32))
        np.testing.assert_array_equal(bank[:][:,:,:10],base[:])
        expected=daily.loc[self.dates[11:311],list(MARKET_DISTRIBUTION_FEATURES)].to_numpy()
        np.testing.assert_array_equal(bank[1][:,10:],expected)
        np.testing.assert_array_equal(bank[np.array([True,False])],bank[[0]])
        self.assertEqual(bank[[]].shape,(0,300,32))

    def test_fit_identity_changes_only_for_consumed_input(self):
        daily = self._daily_with_warmup()
        contract = market_distribution_contract(MARKET_SAMPLE_POSITIVE_LIMITS)
        bank = MarketDistributionFeatureBank(_BaseBank(), daily, self.dates, contract)
        old=bank.fitting_input_sha256([0])
        extended = daily.copy()
        extended.loc[self.dates[311:], "up_fraction"] = 0.123
        later = MarketDistributionFeatureBank(_BaseBank(), extended, self.dates, contract)
        self.assertEqual(old,later.fitting_input_sha256([0]))
        extended.loc[self.dates[10], "up_fraction"] = 0.7
        later = MarketDistributionFeatureBank(_BaseBank(), extended, self.dates, contract)
        self.assertNotEqual(old,later.fitting_input_sha256([0]))

    def test_market_source_requires_explicit_valid_sampling_evidence(self):
        daily = self._daily_with_warmup()
        contract = market_distribution_contract(MARKET_SAMPLE_POSITIVE_LIMITS)
        missing = dict(contract)
        del missing["market_sample_policy"]
        for policy in (None, "unknown"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "sample policy"):
                build_market_distribution_source(None, sample_policy=policy)
        for invalid in (missing, dict(contract, universe="unverified"), dict(contract, contract_id="other")):
            with self.subTest(contract=invalid), self.assertRaises(ValueError):
                MarketDistributionFeatureBank(_BaseBank(), daily, self.dates, invalid)

    def test_price_limit_membership_uses_only_exact_positive_ordered_bounds(self):
        ids = pd.Index(list("ABCDEFGHI"))
        frame = pd.DataFrame({
            "date": "2014-09-10", "stock_id": list("ABCDEFGX"),
            "limit_up": [101., 0., 12., 9., np.inf, 20., 8., 4.],
            "limit_down": [99., 0., 0., 10., 9., np.nan, 8., 1.],
        })
        actual = price_limit_members(frame.iloc[::-1], "2014-09-10", ids)
        np.testing.assert_array_equal(actual, ids == "A")
        with self.assertRaises(ValueError):
            price_limit_members(frame, "2014-09-11", ids)
        with self.assertRaises(ValueError):
            price_limit_members(pd.concat([frame, frame.iloc[:1]]), "2014-09-10", ids)

    def test_initial_adjusted_price_cannot_borrow_another_day(self):
        frame = pd.DataFrame({"date": ["2014-10-31", "2014-11-03"],
                              "stock_id": ["X", "X"], "close": [10., 12.]})
        self.assertTrue(same_day_adjusted_close_present(frame, "X", "2014-10-31"))
        self.assertFalse(same_day_adjusted_close_present(frame.iloc[1:], "X", "2014-10-31"))
        frame.loc[0, "close"] = 0.
        self.assertFalse(same_day_adjusted_close_present(frame, "X", "2014-10-31"))
        with self.assertRaises(ValueError):
            same_day_adjusted_close_present(frame, "Y", "2014-10-31")

    def test_bounded_market_input_rejects_uncovered_fit_and_inference(self):
        dates = pd.bdate_range("2010-01-01", periods=440)
        daily = build_market_distribution_features(np.ones((435, 3)), dates[5:])
        contract = market_distribution_contract(MARKET_SAMPLE_POSITIVE_LIMITS)
        base = _BaseBank()
        base._benchmark_positions = np.array([423, 424])
        bank = MarketDistributionFeatureBank(base, daily, dates, contract)
        np.testing.assert_array_equal(bank[1][:, :10], base[1])
        self.assertTrue(np.isfinite(bank[1]).all())
        self.assertEqual(len(bank.fitting_input_sha256([1])), 64)
        with self.assertRaises(ValueError):
            bank[0]
        with self.assertRaises(ValueError):
            bank.fitting_input_sha256([0])
        with self.assertRaises(ValueError):
            MarketDistributionFeatureBank(base, daily.drop(dates[300]), dates, contract)


if __name__ == "__main__":
    unittest.main()
