"""Primitive invariants for complete-duration, as-of censored likelihoods."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.censored_likelihood import GEOMETRIC_COMPETING_RISKS as capability
from services.breakout_quality.censored_trade_path_source import _stock_risk_records


class CensoredLikelihoodCases(TestCase):
    def test_complete_infinite_tail_and_original_positive_scale(self):
        for logits in ([-4., -3.], [2., -1.], [-1., 2.], [-9., -9.]):
            z = np.asarray(logits)
            odds = np.exp(z)
            q = 1. / (1. + odds.sum())
            h = odds * q
            self.assertAlmostEqual(float(h.sum() / (1. - q)), 1., places=10)
            self.assertAlmostEqual(float(h[1] / (1. - q)), float(odds[1] / odds.sum()), places=10)
            for cut in (1, 40, 60, 1000):
                # The ENTIRE tail is retained, even when it exceeds a finite CIF.
                self.assertAlmostEqual(float((1. - q**cut) + q**cut), 1.)
                self.assertAlmostEqual(float(h[1] * (1. - q**cut) / (1. - q)
                                             + q**cut * h[1] / (1. - q)),
                                       float(odds[1] / odds.sum()), places=10)

    def test_cause_and_risk_time_identify_common_logit_shift(self):
        import torch
        target = torch.tensor([[0., 2.], [1., 3.], [-1., 4.]])
        # Two events in nine completed risk intervals: h-=h+=1/9, q=7/9.
        logits = torch.tensor([[np.log(1/7), np.log(1/7)]] * 3, requires_grad=True)
        value = capability.loss(torch, logits, target)
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        np.testing.assert_allclose(logits.grad.sum(dim=0).numpy(), [0., 0.], atol=2e-7)
        self.assertAlmostEqual(float(value.detach()), capability.nll(logits.detach().numpy(), target.numpy()), places=6)
        shifted = logits.detach().numpy() + 2.
        self.assertNotAlmostEqual(capability.nll(shifted, target.numpy()), float(value.detach()), places=3)
        np.testing.assert_allclose(torch.softmax(logits.detach(), dim=1).numpy(),
                                   torch.softmax(torch.tensor(shifted), dim=1).numpy())

    def test_null_immature_and_invalid_class_cannot_contribute(self):
        import torch
        for target in ([[np.nan, 3.]], [[-1., 0.]], [[0., 1.5]], [[2., 3.]], [[-2., 3.]]):
            with self.assertRaises(ValueError):
                capability.loss(torch, torch.zeros(1, 2), torch.tensor(target))
            with self.assertRaises(ValueError):
                capability.nll([[0., 0.]], target)

    def _observe(self, *, forced=False, fill=True, missing=False, future_value=10.):
        sessions = pd.bdate_range("2020-01-01", periods=8)
        frame = pd.DataFrame({name: np.ones(8) * 10 for name in ("Open", "High", "Low", "Close", "Volume")}, index=sessions)
        frame.loc[sessions[5]:, "Close"] = future_value
        if missing:
            frame = frame.drop(sessions[2])
        source = SimpleNamespace(seed=42, param_sha256="a"*64, schedule=(), publication_dates=(), oos_start_date=None)
        cutoff = sessions[4]
        received = []
        def observe(clipped, positions, **kwargs):
            received.append(clipped.copy())
            kwargs["observations_out"][0] = ("TEST|2020-01-01", SimpleNamespace(
                fill_date=str(sessions[1].date()) if fill else None,
                exit_date=str((cutoff if forced else sessions[3]).date()),
                forced_closeout=forced, realized_net_pnl=9999. if forced else 10.,
                reason="realized_net_profit" if fill else "unfilled_at_horizon",
            ))
        with TemporaryDirectory() as root, patch(
            "services.breakout_quality.censored_trade_path_source.verify_formal_mintrade40_pit_source"
        ), patch("services.breakout_quality.formal_mintrade_outcome_cache._implementation_digest", return_value="b"*64), patch(
            "services.breakout_quality.censored_trade_path_source.compute_counterfactual_trade40_batch", side_effect=observe
        ):
            result = _stock_risk_records((Path(root), frame, "TEST", np.array([0]), source,
                                          sessions[:5], cutoff, capability.contract()))
        self.assertEqual(received[0].index.max(), cutoff)
        return result

    def test_forced_boundary_is_censor_and_never_natural_profit(self):
        event = self._observe()
        self.assertEqual(event["cause"].tolist(), [1.])
        self.assertEqual(event["duration"].tolist(), [2.])
        censored = self._observe(forced=True)
        self.assertEqual(censored["cause"].tolist(), [-1.])
        self.assertEqual(censored["duration"].tolist(), [3.])
        self.assertTrue(np.isnan(censored["net_pnl"]).all())
        for records in (self._observe(fill=False), self._observe(missing=True)):
            self.assertTrue(np.isnan(records["cause"]).all())
            self.assertTrue(np.isnan(records["net_pnl"]).all())

    def test_future_prices_cannot_change_asof_observations(self):
        old = self._observe(forced=True, future_value=10.)
        changed = self._observe(forced=True, future_value=1e20)
        for column in old:
            if column.startswith("_"):
                continue  # Physical cache receipt is separate from as-of observation identity.
            np.testing.assert_equal(old[column], changed[column])

    def test_registered_capability_keeps_existing_inference_scale(self):
        from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
        from core.breakout_quality_registry import SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES
        found = 0
        for profile in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES:
            recipe = get_continuous_ranker_execution_recipe(profile)
            policy = recipe.training_policy
            if policy.censored_likelihood is not None and policy.is_binary_sign_model:
                found += 1
                self.assertEqual(policy.categorical_class_count, 2)
                self.assertEqual(policy.categorical_primary_class, 1)
                self.assertEqual(policy.categorical_score_columns, ("positive_p_nonpositive", "positive_p_positive"))
                self.assertEqual(policy.loss_handler, policy.censored_likelihood.loss_handler)
        self.assertGreater(found, 0)


if __name__ == "__main__":
    main(verbosity=2)
