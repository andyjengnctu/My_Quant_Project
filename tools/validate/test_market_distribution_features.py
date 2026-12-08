"""Independent scientific examples for causal market sequence input."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from filters.breakout_quality.market_distribution_features import (
    MARKET_DISTRIBUTION_FEATURES, MarketDistributionFeatureBank,
    build_market_distribution_features, market_distribution_contract,
)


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

    def test_input_preserves_original_and_uses_actual_benchmark_dates(self):
        daily=build_market_distribution_features(self.prices,self.dates)
        base=_BaseBank()
        bank=MarketDistributionFeatureBank(base,daily,self.dates,market_distribution_contract())
        self.assertEqual(bank.shape,(2,300,32))
        np.testing.assert_array_equal(bank[:][:,:,:10],base[:])
        expected=daily.loc[self.dates[11:311],list(MARKET_DISTRIBUTION_FEATURES)].to_numpy()
        np.testing.assert_array_equal(bank[1][:,10:],expected)
        np.testing.assert_array_equal(bank[np.array([True,False])],bank[[0]])
        self.assertEqual(bank[[]].shape,(0,300,32))

    def test_fit_identity_changes_only_for_consumed_input(self):
        daily=build_market_distribution_features(self.prices,self.dates)
        bank=MarketDistributionFeatureBank(_BaseBank(),daily,self.dates,market_distribution_contract())
        old=bank.fitting_input_sha256([0])
        extended=daily.copy(); extended.iloc[311:,0]=0.123
        later=MarketDistributionFeatureBank(_BaseBank(),extended,self.dates,market_distribution_contract())
        self.assertEqual(old,later.fitting_input_sha256([0]))
        extended.iloc[10,0]=0.7
        later=MarketDistributionFeatureBank(_BaseBank(),extended,self.dates,market_distribution_contract())
        self.assertNotEqual(old,later.fitting_input_sha256([0]))


if __name__ == "__main__":
    unittest.main()
