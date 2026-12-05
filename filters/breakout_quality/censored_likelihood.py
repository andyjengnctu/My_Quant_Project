"""Proper all-duration competing risks and reusable censored supervision hooks.

The economic outcome, broker execution and information-date features are owned
elsewhere. This primitive models a confirmed lawful fill's natural completion.
No finite horizon or synthetic terminal PnL defines its positive probability.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GeometricCompetingRisks:
    loss_handler: str = "censored_likelihood"
    epoch_selection_rule: str = "censored_nll_then_event_brier"

    def contract(self):
        return {
            "distribution": "proper_two_cause_geometric_all_positive_exchange_session_durations_v1",
            "output": "two_log_cause_odds_fixed_survival_reference_zero",
            "event_mass": "q**(t-1)*h_cause",
            "administrative_censor_likelihood": "q**c_for_confirmed_fill_complete_risk_c_gte_1",
            "tail": "S(c)=q**c; S(infinity)=0; exact_infinite_geometric_sum",
            "score": "h_plus/(h_minus+h_plus)=softmax(two_logits)[1]",
            "time_origin": "confirmed_actual_fill_exchange_session",
            "null": "unfilled_immature_missing_unverified_never_imputed",
            "natural_event_only": True,
            "risk_support_minimum": 20,
            "assumptions": ["conditional_time_homogeneous_cause_hazards",
                            "conditionally_independent_administrative_censor_and_confirmed_fill_sampling",
                            "no_permanent_noncompletion_atom_in_modeled_population"],
            "sampling": "original_unique_stock_day_correlated_origin_composite_likelihood",
        }

    def bind(self, **kwargs):
        from services.breakout_quality.censored_trade_path_source import CensoredTradePathSource
        return CensoredTradePathSource(capability=self, **kwargs)

    def loss(self, torch, logits, targets):
        if logits.ndim != 2 or logits.shape[1] != 2 or targets.shape != (len(logits), 2):
            raise ValueError("Censored likelihood requires [N,2] logits and [cause,duration] targets")
        cause, duration = targets[:, 0], targets[:, 1]
        if (torch.any(~torch.isfinite(logits)) or torch.any(~torch.isfinite(targets))
                or torch.any(duration < 1) or torch.any(duration != duration.long())
                or torch.any((cause < -1) | (cause > 1)) or torch.any(cause != cause.long())):
            raise ValueError("Invalid event/censor supervision; NULL cannot enter likelihood")
        values = logits.float()
        denominator = torch.logsumexp(torch.cat((torch.zeros_like(values[:, :1]), values), dim=1), dim=1)
        event = cause >= 0
        event_log_odds = values.gather(1, cause.clamp(min=0).long()[:, None]).squeeze(1)
        losses = duration * denominator - torch.where(event, event_log_odds, torch.zeros_like(event_log_odds))
        if torch.any(~torch.isfinite(losses)) or torch.any(losses < 0):
            raise FloatingPointError("Nonfinite or negative proper competing-risks NLL")
        return losses.mean()

    def nll(self, logits, targets):
        values = np.asarray(logits, dtype=np.float64)
        target = np.asarray(targets, dtype=np.float64)
        if values.shape != target.shape or values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("Invalid censored likelihood diagnostic shape")
        cause, duration = target.T
        if (not np.isfinite(values).all() or not np.isfinite(target).all()
                or np.any(duration < 1) or np.any(duration != duration.astype(np.int64))
                or np.any(~np.isin(cause, [-1, 0, 1]))):
            raise ValueError("Invalid censored likelihood diagnostics")
        denominator = np.logaddexp(0.0, np.logaddexp(values[:, 0], values[:, 1]))
        losses = duration * denominator
        event = cause >= 0
        losses[event] -= values[event, cause[event].astype(np.int64)]
        if not np.isfinite(losses).all() or np.any(losses < 0):
            raise FloatingPointError("Invalid complete-duration likelihood diagnostics")
        return float(np.mean(losses))


GEOMETRIC_COMPETING_RISKS = GeometricCompetingRisks()
