"""Independent scientific examples for causal market sequence input."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from copy import copy
from types import SimpleNamespace

from core.fitted_sequence_input import (
    UNIQUE_DATE_MASKED_ZSCORE, fit_sequence_input, sequence_input_view,
    fitted_sequence_input_checkpoint, restore_fitted_sequence_input,
    model_sequence_input_view, fitting_sequence_input_contract,
)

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

    def _normalization_bank(self):
        daily = build_market_distribution_features(self.prices, self.dates)
        return MarketDistributionFeatureBank(_BaseBank(), daily, self.dates, market_distribution_contract())

    def test_training_dates_are_deduplicated_without_stock_or_window_weights(self):
        bank = self._normalization_bank()
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0, 1, 0])
        self.assertEqual(state["consumed_unique_dates"], 311)
        raw = bank.market_values[:311].astype(np.float64)
        for channel in state["channels"]:
            valid = raw[:, channel["mask_index"]] == 1
            values = raw[valid, channel["index"]]
            self.assertEqual(channel["mu"], float(values.mean()))
            self.assertEqual(channel["sigma"], float(values.std(ddof=0)))
        # Dates shared with a validation window remain legitimate train inputs.
        first = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        self.assertEqual(first["consumed_unique_dates"], 300)
        self.assertEqual(first["date_end"], str(self.dates[299].date()))

    def test_unavailable_is_not_a_training_zero_and_valid_zero_is_kept(self):
        bank = self._normalization_bank()
        bank.market_values = bank.market_values.copy()
        bank.market_values[:2, 18] = 0
        bank.market_values[:2, 2] = 9999
        bank.market_values[2:, 2] = 0
        bank.market_values[299, 2] = 298
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        channel = state["channels"][2]
        self.assertEqual(channel["valid_unique_dates"], 298)
        self.assertEqual(channel["mu"], 1)
        view = sequence_input_view(bank, state)
        self.assertTrue((view[0][:2, 12] == 0).all())
        np.testing.assert_array_equal(view[:][..., :10], bank[:][..., :10])
        np.testing.assert_array_equal(view[:][..., 28:], bank[:][..., 28:])
        self.assertLess(view[0][2, 12], 0)

    def test_exact_zero_sigma_centers_and_empty_family_fails_closed(self):
        bank = self._normalization_bank()
        bank.market_values = bank.market_values.copy()
        bank.market_values[:, 0] = 0.75
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        self.assertEqual(state["channels"][0]["sigma"], 0)
        self.assertEqual(state["channels"][0]["divisor"], 1)
        self.assertTrue((sequence_input_view(bank, state)[0][:, 10] == 0).all())
        bank.market_values[:, 21] = 0
        with self.assertRaisesRegex(ValueError, "BLOCKED"):
            fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])

    def test_future_and_validation_only_values_cannot_change_inner_statistics(self):
        bank = self._normalization_bank()
        before = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        after = copy(bank)
        after.market_values = bank.market_values.copy()
        after.market_values[300:, :18] = 1234
        self.assertEqual(before, fit_sequence_input(after, UNIQUE_DATE_MASKED_ZSCORE, [0]))
        phases = fitting_sequence_input_contract(bank, UNIQUE_DATE_MASKED_ZSCORE, inner_train_ids=[0], final_ids=[0, 1])
        updated = fitting_sequence_input_contract(after, UNIQUE_DATE_MASKED_ZSCORE, inner_train_ids=[0], final_ids=[0, 1])
        self.assertEqual(phases["fitted_sequence_input"]["inner_train"], updated["fitted_sequence_input"]["inner_train"])
        self.assertNotEqual(phases["fitted_sequence_input"]["final_refit"], updated["fitted_sequence_input"]["final_refit"])

    def test_frozen_input_checkpoint_roundtrip_and_no_double_normalization(self):
        bank = self._normalization_bank()
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        model = SimpleNamespace(fitted_sequence_input=state)
        checkpoint = {"experiment_settings": {"sequence_input_normalization": UNIQUE_DATE_MASKED_ZSCORE},
                      **fitted_sequence_input_checkpoint(model)}
        restored = SimpleNamespace()
        restore_fitted_sequence_input(restored, checkpoint)
        view = model_sequence_input_view(bank, restored)
        self.assertIs(model_sequence_input_view(view, restored), view)
        np.testing.assert_array_equal(view[:], sequence_input_view(bank, state)[:])
        checkpoint.pop("fitted_sequence_input")
        with self.assertRaises(ValueError):
            restore_fitted_sequence_input(restored, checkpoint)

    def test_affine_absolute_levels_and_no_clipping(self):
        bank = self._normalization_bank()
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        future = copy(bank)
        future.market_values = bank.market_values.copy()
        future.market_values[310, 2] = 10000
        view = sequence_input_view(future, state)
        channel = state["channels"][2]
        value = float(view[1][-1, 12])
        self.assertGreater(value, 100)
        self.assertAlmostEqual(value * channel["divisor"] + channel["mu"], 10000, places=2)

    def test_legacy_input_and_checkpoint_payload_are_unchanged(self):
        bank = self._normalization_bank()
        self.assertIs(sequence_input_view(bank, fit_sequence_input(bank, None, [0])), bank)
        self.assertEqual(fitting_sequence_input_contract(bank, None, inner_train_ids=[0], final_ids=[0, 1]), {})
        self.assertEqual(fitted_sequence_input_checkpoint(SimpleNamespace()), {})

    def test_nonfinite_valid_observation_fails_closed(self):
        bank = self._normalization_bank()
        bank.market_values = bank.market_values.copy()
        bank.market_values[299, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "BLOCKED"):
            fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])

    def test_factory_checkpoint_inference_consumes_the_frozen_transform(self):
        import io
        import torch
        from filters.breakout_quality.models.factory import build_model
        from filters.breakout_quality.inference import strict_parallel_batched_logits
        bank = self._normalization_bank()
        state = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        model = build_model(32, 0, architecture="inception_time_market_distribution_v1").eval()
        model.fitted_sequence_input = state
        checkpoint = {"model_state_dict": model.state_dict(),
                      "experiment_settings": {"sequence_input_normalization": UNIQUE_DATE_MASKED_ZSCORE},
                      "fold_contract": {"source_contract": {"fitted_sequence_input": {"final_refit": state}}},
                      **fitted_sequence_input_checkpoint(model)}
        stream = io.BytesIO()
        torch.save(checkpoint, stream)
        stream.seek(0)
        loaded = torch.load(stream, map_location="cpu", weights_only=True)
        restored = build_model(32, 0, architecture="inception_time_market_distribution_v1", checkpoint=loaded).eval()
        restored.load_state_dict(loaded["model_state_dict"], strict=True)
        actual = strict_parallel_batched_logits(torch, restored, bank, np.empty((2,0),np.float32),
            indices=np.array([0,1]), batch_size=2, workers=1)
        with torch.no_grad():
            expected = restored(torch.from_numpy(sequence_input_view(bank,state)[[0,1]]), torch.empty((2,0))).numpy()
        np.testing.assert_array_equal(actual, expected)

    def test_forward_loader_rejects_inner_scaler_in_a_final_refit_checkpoint(self):
        import tempfile
        from pathlib import Path
        from dataclasses import replace
        import torch
        from core import breakout_quality_registry as registry
        from filters.breakout_quality.models.factory import build_model, resolve_model_spec
        from services.breakout_quality.fitted_model_artifacts import FittedModelContract, load_model_from_fitted_checkpoint
        bank = self._normalization_bank()
        inner = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0])
        final = fit_sequence_input(bank, UNIQUE_DATE_MASKED_ZSCORE, [0,1])
        profile = replace(registry.get_breakout_quality_experiment_profile(registry.MARKET_DISTRIBUTION_NETPNL_RANK_PROFILE),
            name="normalized_input_phase_fixture", sequence_input_normalization=UNIQUE_DATE_MASKED_ZSCORE)
        spec = resolve_model_spec(architecture=profile.model_architecture)
        model = build_model(32,0,model_spec=spec.as_manifest_payload())
        payload = {"model_state_dict":model.state_dict(),"experiment_settings":profile.as_manifest_payload(),
            "experiment_profile":profile.name,"model_spec":spec.as_manifest_payload(),"feature_count":32,
            "context_count":0,"sequence_length":300,"selected_epoch":1,"fitted_sequence_input":final}
        bundle = SimpleNamespace(profile=profile,model_spec=spec,feature_bank=bank,group_context=np.empty((2,0),np.float32))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"model.pt";torch.save(payload,path)
            contract=FittedModelContract(manifest_path=Path(temp)/"manifest.json",model_path=path,
                manifest={},fitting_identity={"source":{"fitted_sequence_input":{"inner_train":inner,"final_refit":final}}},
                selected_epoch=1,epoch_selection={},final_refit_history=[],source="fixture")
            restored=load_model_from_fitted_checkpoint(torch,contract=contract,bundle=bundle,plan=SimpleNamespace(device=torch.device("cpu")))
            self.assertEqual(restored.fitted_sequence_input,final)
            payload["fitted_sequence_input"]=inner;torch.save(payload,path)
            with self.assertRaisesRegex(ValueError,"final-refit"):
                load_model_from_fitted_checkpoint(torch,contract=contract,bundle=bundle,plan=SimpleNamespace(device=torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
