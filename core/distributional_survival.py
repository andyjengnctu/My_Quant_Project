"""Parametric joint integer-duration / integer-money survival capability.

No model identity, trading rule or fitted constant belongs in this owner.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def normal_log_cell(torch, midpoint, width):
    """Stable differentiable normal interval mass, including sub-ulp CDF cells.

    For narrow cells use 16-point positive Gauss-Legendre integration. If
    A=|midpoint|h+h²/2 <= .01 its relative error is bounded by
    2 exp(2A) A**16/16! (integrating the degree-15 exponential expansion).
    Wider cells use log-CDF subtraction on the appropriate tail.
    """
    m, w = midpoint.double(), width.double()
    if torch.any(~torch.isfinite(m) | ~torch.isfinite(w) | (w <= 0)):
        raise FloatingPointError("Nonfinite or nonpositive normal observation cell")
    h = w / 2
    narrow = m.abs() * h + h.square() / 2 <= .01
    result = torch.empty_like(m)
    if narrow.any():
        nodes, weights = np.polynomial.legendre.leggauss(16)
        x = torch.as_tensor(nodes, device=m.device, dtype=torch.float64)
        logw = torch.as_tensor(np.log(weights / 2), device=m.device, dtype=torch.float64)
        mm, hh = m[narrow, None], h[narrow, None]
        result[narrow] = (w[narrow].log() - .5 * m[narrow].square()
                          - .5 * math.log(2 * math.pi)
                          + torch.logsumexp(logw - mm * hh * x - .5 * (hh * x).square(), dim=1))
    if (~narrow).any():
        mm, hh = m[~narrow], h[~narrow]
        # Reflection selects the lower normal tail to avoid subtracting two 1s.
        lo, hi = -mm.abs() - hh, -mm.abs() + hh
        a, b = torch.special.log_ndtr(hi), torch.special.log_ndtr(lo)
        result[~narrow] = a + torch.log(-torch.expm1(b - a))
    return result


def parameters(torch, output, locations=(0.,0.)):
    if output.ndim != 2 or output.shape[1] != 5:
        raise ValueError("Joint distribution needs five real parameters, not categorical logits")
    v = output.double()
    # A smooth onto-R link damps extreme feature extrapolation without clipping
    # parameters, durations, money, tails or the expectation score. For finite
    # float32 network outputs its range is +/-5.19, keeping log moments finite.
    z = torch.asinh(torch.asinh(v))
    center = torch.as_tensor(locations,dtype=torch.float64,device=v.device)
    return center[0]+z[:,0], torch.nn.functional.softplus(z[:,1])+1e-4, center[1]+z[:,2], z[:,3], torch.nn.functional.softplus(z[:,4])+1e-4


def expected_money(output, scale, *, locations=(0.,0.), tolerance=.0004, return_diagnostics=False):
    """Full ceil-lognormal power moments with certified residual-tail brackets.

    This is an integration boundary, never a duration/target truncation. The
    residual has its analytic lognormal power moment, bracketed using
    U <= ceil(U) <= (1+1/B)U for U>B. Monetary rounding adds at most .0005 TWD.
    """
    from scipy.special import ndtr, log_ndtr
    v = np.asarray(output, dtype=np.float64)
    z = np.arcsinh(np.arcsinh(v))
    mu, st, a, b, sy = (float(locations[0])+z[:,0], np.logaddexp(0,z[:,1])+1e-4,
                         float(locations[1])+z[:,2],z[:,3],np.logaddexp(0,z[:,4])+1e-4)
    scale = float(scale)
    if not np.isfinite(v).all() or not math.isfinite(scale) or scale <= 0:
        raise FloatingPointError("Invalid distribution parameters/phase scale")
    scores = np.empty(len(v), dtype=np.float64)
    max_error, max_boundary, max_tail_share = 0., 0, 0.
    max_arithmetic, precision_rows, max_duration = 0., 0, 0.
    for start in range(0, len(v), 128):
        end = min(start + 128, len(v))
        mm, ss, aa, bb, yy = (x[start:end] for x in (mu, st, a, b, sy))
        coeff = scale / 2 * np.exp(.5 * yy ** 2)
        cp, cn = coeff * np.exp(aa), coeff * np.exp(-aa)
        if not np.isfinite(cp + cn).all():
            raise FloatingPointError("Nonrepresentable finite expected-money coefficients")
        moment = np.zeros((2, end-start))
        active = np.arange(start,end)
        lower = 0
        boundary = 64
        while True:
            # Block the integration axis; no allocation grows with the tail.
            for left in range(lower + 1, boundary + 1, 256):
                t = np.arange(left, min(left+256, boundary+1), dtype=np.float64)
                zhi = (np.log(t)[None, :] - mm[:, None]) / ss[:, None]
                zlo = (np.log(np.maximum(t-1, 1))[None, :] - mm[:, None]) / ss[:, None]
                zlo[:, t == 1] = -np.inf
                # CDF difference on the nearer tail.
                negative = zhi <= 0
                positive = zlo >= 0
                mass = ndtr(zhi) - ndtr(zlo)
                mass[negative] = np.exp(log_ndtr(zhi[negative])) * (-np.expm1(log_ndtr(zlo[negative])-log_ndtr(zhi[negative])))
                mass[positive] = np.exp(log_ndtr(-zlo[positive])) * (-np.expm1(log_ndtr(-zhi[positive])-log_ndtr(-zlo[positive])))
                for j, r in enumerate((bb, -bb)):
                    moment[j] += np.sum(mass * np.exp(r[:, None] * np.log(t)[None, :]), axis=1)
            tails, widths = [], []
            for r in (bb, -bb):
                logB = math.log(boundary)
                def power_tail(power):
                    return np.exp(power*mm+.5*power*power*ss*ss
                        + log_ndtr((mm+power*ss*ss-logB)/ss))
                tail = power_tail(r)
                factor = np.expm1(r * math.log1p(1/boundary))
                tails.append(tail * (1 + factor/2))
                # A derivative bound is much tighter when a tilted lognormal
                # moment lives far beyond B. Intersect both rigorous brackets.
                r1 = r-1
                derivative = (np.abs(r)*np.exp(r1*mm+.5*r1*r1*ss*ss
                    + log_ndtr((mm+r1*ss*ss-math.log(boundary))/ss))
                    * np.exp(np.maximum(r-1,0)*math.log1p(1/boundary)))
                width = np.minimum(tail*np.abs(factor),derivative)
                lo = tail+np.minimum(np.sign(r)*width,0)
                hi = tail+np.maximum(np.sign(r)*width,0)
                # Certified smooth-tail acceleration. Write eta=ceil(U)-U.
                # Expand (U+eta)^r through eta². Periodic Bernoulli integration
                # gives integral (eta-.5)g = g(B)/12 + remainder, bounded by
                # max|B3|/6 * TV(g'), max|B3|=sqrt(3)/36. The eta² term uses
                # its exact mean 1/3 and periodic-primitive bound 2/(9sqrt(3)).
                # The third Taylor remainder uses E[U^(r-3);U>B].
                def derivative_value(logu, A):
                    return np.abs(r)*np.exp((r-3)*logu-.5*((logu-mm)/ss)**2)*np.abs(A)/(ss*math.sqrt(2*math.pi))
                A = r-2-(logB-mm)/(ss*ss)
                variation_prime = derivative_value(logB,A)
                for rootA in ((1+np.sqrt(1+4/(ss*ss)))/2,(1-np.sqrt(1+4/(ss*ss)))/2):
                    critical = mm+ss*ss*(r-2-rootA)
                    variation_prime += np.where(critical>logB,2*derivative_value(np.maximum(critical,logB),rootA),0)
                signed_gB = r*np.exp((r-2)*logB-.5*((logB-mm)/ss)**2)/(ss*math.sqrt(2*math.pi))
                c2 = r*(r-1)/2
                g2B = np.abs(c2)*np.exp((r-3)*logB-.5*((logB-mm)/ss)**2)/(ss*math.sqrt(2*math.pi))
                mode2 = mm+(r-3)*ss*ss
                safe_mode2=np.maximum(mode2,logB)
                peak2 = np.abs(c2)*np.exp((r-3)*safe_mode2-.5*((safe_mode2-mm)/ss)**2)/(ss*math.sqrt(2*math.pi))
                variation2 = np.where(mode2>logB,2*peak2-g2B,g2B)
                remainder = (math.sqrt(3)/216*variation_prime + 2/(9*math.sqrt(3))*variation2
                    + np.abs(r*(r-1)*(r-2)/6)*np.exp(np.maximum(r-3,0)*math.log1p(1/boundary))*power_tail(r-3))
                center = tail+r/2*power_tail(r-1)+r*(r-1)/6*power_tail(r-2)+signed_gB/12
                lo,hi = np.maximum(lo,center-remainder),np.minimum(hi,center+remainder)
                # A sub-ulp intersection gap is covered by the arithmetic budget.
                width = np.maximum(hi-lo,0)
                tails[-1] = (lo+hi)/2
                widths.append(width)
            error = (cp*widths[0]+cn*widths[1])/2
            mean = cp*(moment[0]+tails[0])-cn*(moment[1]+tails[1])
            # Roundoff is reported separately; reject catastrophic cancellation.
            roundoff = 64*np.finfo(float).eps*(cp*(moment[0]+tails[0])+cn*(moment[1]+tails[1]))
            # Refining B reduces integration error, not IEEE arithmetic error.
            # Keep extreme finite predictions and report their absolute error
            # budget explicitly; never turn this into a score clip or a gate.
            finished = error <= np.maximum(tolerance,roundoff)
            if finished.any():
                scores[active[finished]] = mean[finished]
                max_error = max(max_error, float(np.max((error + roundoff)[finished], initial=0)))
                max_duration = max(max_duration,float(np.max(error[finished],initial=0)))
                max_boundary = max(max_boundary, boundary)
                max_arithmetic = max(max_arithmetic,float(np.max(roundoff[finished],initial=0)))
                precision_rows += int(np.sum((error+roundoff)[finished] > .0005))
                share = (cp*np.abs(tails[0])+cn*np.abs(tails[1])) / np.maximum(cp*moment[0]+cn*moment[1]+cp*np.abs(tails[0])+cn*np.abs(tails[1]), 1e-300)
                max_tail_share = max(max_tail_share, float(np.max(share[finished], initial=0)))
            if finished.all():
                break
            if boundary >= 1048576:
                raise FloatingPointError("Expected-money integration cannot certify milli-TWD precision; "
                    f"tail_error={error.max():.6g}, roundoff={roundoff.max():.6g}, "
                    f"muT={mm.min():.4g}..{mm.max():.4g}, sigmaT={ss.min():.4g}..{ss.max():.4g}, "
                    f"alpha={aa.min():.4g}..{aa.max():.4g}, beta={bb.min():.4g}..{bb.max():.4g}, sigmaY={yy.min():.4g}..{yy.max():.4g}")
            lower, boundary = boundary, boundary*2
            if finished.any():
                keep=~finished
                active=active[keep]
                mm,ss,aa,bb,yy,cp,cn=(x[keep] for x in (mm,ss,aa,bb,yy,cp,cn))
                moment=moment[:,keep]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Expected-money score must be finite signed TWD")
    diagnostics = {"duration_integration_error_bound_twd": max_duration,
                   "combined_numeric_error_budget_twd": max_error,
                   "maximum_arithmetic_error_budget_twd": max_arithmetic,
                   "rows_exceeding_absolute_milli_error_budget": precision_rows,
                   "observed_money_rounding_error_bound_twd": .0005,
                   "maximum_integration_boundary": max_boundary,
                   "maximum_residual_absolute_moment_share": max_tail_share}
    return (scores, diagnostics) if return_diagnostics else scores


@dataclass(frozen=True)
class LognormalAsinh:
    loss_handler: str = "censored_likelihood"
    epoch_selection_rule: str = "daily_spearman_then_percentile_mse"
    phase_source_factory: tuple = ("services.breakout_quality.distributional_trade_path_source", "ExactMoneyRiskSource")
    score_transform: str = "expected_signed_twd"
    source_profile: str = "daily_universal_formal_mintrade_competing_risks_positive_v1"
    target_dtype: str = "float64"
    parameter_width: int = 5

    def contract(self):
        return {"distribution": "ceil_lognormal_conditional_asinh_normal_integer_money_v1",
                "parameter_order": ["raw_mu_T_deviation", "raw_sigma_T", "raw_alpha_deviation", "raw_beta", "raw_sigma_Y"],
                "parameter_link": "h(raw)=asinh(asinh(raw)); muT=train_median_logT+h(raw0), sigmaT=softplus(h(raw1))+.0001; alpha=train_median_asinhY_over_s+h(raw2), beta=h(raw3), sigmaY=softplus(h(raw4))+.0001; no parameter or forecast clipping",
                "sigma_floor": .0001, "t0": 1, "duration_support": "all_positive_integers",
                "initialization": "same_seed_trunk; head_weights_times_.01; train_median_logT_and_asinhY_over_s_location_buffers; zero_location_deviations_and_beta; train_SD_sigma_initialization_only_clamped_to_[.25,2]_then_inverse_link; no_fitted_parameter_cap",
                "money_unit": "integer_milli_TWD", "money_cell": "nearest_milli_half_open_cell",
                "scale": "phase_train_median_nonzero_absolute_natural_netpnl_TWD_no_fallback",
                "event_mass": "P(ceil(U)=t)*P(k-.5<=1000*s*sinh(Z)<k+.5|t)",
                "censor_mass": "P(U>c)_only", "tail": "complete_untruncated_time_and_money_support",
                "score": "E[observed_Broker_NetPnL|X,canonical_fill]",
                "score_approximation": {"duration_tail_tolerance_TWD": "max(.0004,reported_float64_arithmetic_budget)",
                                        "floating_roundoff_budget": "64*float64_epsilon*(positive_plus_negative_first_moment); reported_per_run_not_reduced_by_more_tail_terms",
                                        "monetary_rounding_bound_TWD": .0005,
                                        "total_absolute_error_bound": ".0005_money_rounding + certified_duration_tail_error + reported_floating_budget; extreme_finite_forecasts_retained_and_precision_exceedance_reported",
                                        "method": "exact_finite_integer_sum_intersect_power_derivative_and_Bernoulli_Taylor_complete_tail_brackets"},
                "epoch_selection": self.epoch_selection_rule,
                "sampling": "original_stock_information_day_composite_likelihood_no_origin_reweighting",
                "assumptions": ["conditional_noninformative_administrative_censoring", "confirmed_fill_inclusion",
                                "complete_quote_selection", "transport_to_prefill_candidates", "eventual_natural_completion",
                                "unbounded_negative_asinh_tail_is_statistical_approximation"],
                "risk_support_minimum": 20}

    def prepare_stage(self, torch, model, supervision):
        ids = supervision.source_ids
        target = supervision.training_target[ids]
        natural = target[:, 0] >= 0
        money = target[natural, 2] / 1000
        nonzero = np.abs(money[money != 0])
        if not len(nonzero) or not np.isfinite(nonzero).all():
            raise ValueError("No lawful nonzero phase-train NetPnL scale")
        s = float(np.median(nonzero))
        model.distribution_scale.fill_(s)
        lt = np.log(target[natural, 1])
        z = np.arcsinh(money/s)
        inv = lambda x: math.sinh(math.sinh(math.log(math.expm1(x-.0001))))
        model.distribution_centers.copy_(torch.tensor([float(np.median(lt)),float(np.median(z))],dtype=torch.float64,device=model.distribution_centers.device))
        bias = [0., inv(min(2.,max(.25,float(np.std(lt))))), 0., 0., inv(min(2.,max(.25,float(np.std(z)))))]
        with torch.no_grad():
            model.classifier.weight.mul_(.01)
            model.classifier.bias.copy_(torch.tensor(bias, dtype=model.classifier.bias.dtype, device=model.classifier.bias.device))

    def model_loss(self, torch, model, output, targets):
        return self.loss(torch, output, targets, scale=model.distribution_scale, locations=model.distribution_centers)

    def log_likelihood(self, torch, output, targets, *, scale, locations=(0.,0.)):
        mu, st, a, b, sy = parameters(torch, output,locations)
        if targets.ndim != 2 or tuple(targets.shape) != (len(output),3):
            raise ValueError("Joint observation requires [natural_cause_or_censor,duration,integer_milli_or_NULL]")
        target = targets.double()
        cause, duration = target[:, 0], target[:, 1]
        if torch.any(~torch.isfinite(cause) | ~((cause == -1) | (cause == 0) | (cause == 1))):
            raise ValueError("NULL/unknown natural-event provenance cannot enter likelihood")
        if torch.any(torch.isfinite(target[cause == -1, 2])):
            raise ValueError("Administrative censor cannot carry a NetPnL label")
        if torch.any(~torch.isfinite(duration) | (duration < 1) | (duration != duration.round())):
            raise ValueError("Illegal event/censor integer risk duration")
        natural = cause >= 0
        ll = torch.empty_like(mu)
        ll[~natural] = torch.special.log_ndtr((mu[~natural]-duration[~natural].log())/st[~natural])
        if natural.any():
            t, sig = duration[natural], st[natural]
            one = t == 1
            time = torch.empty_like(t)
            time[one] = torch.special.log_ndtr(-mu[natural][one]/sig[one])
            other = ~one
            midpoint = ((t[other].log()+torch.log(t[other]-1))/2-mu[natural][other])/sig[other]
            width = torch.log1p(1/(t[other]-1))/sig[other]
            time[other] = normal_log_cell(torch, midpoint, width)
            milli = target[natural, 2]
            if torch.any(~torch.isfinite(milli) | (milli != milli.round())):
                raise ValueError("Natural money observation must be exact integer milli-TWD")
            y = milli/1000
            s = torch.as_tensor(scale, dtype=torch.float64, device=y.device)
            high, low = (y+.0005)/s, (y-.0005)/s
            ah, al = torch.asinh(high), torch.asinh(low)
            dz = ah-al
            same = (high*low) > 0
            # Hyperbolic subtraction identity avoids cancellation for large |Y|.
            dz[same] = torch.asinh((.001/s)*(2*y[same]/s)/(high[same]*torch.hypot(torch.ones_like(low[same]),low[same])+low[same]*torch.hypot(torch.ones_like(high[same]),high[same])))
            location = a[natural]+b[natural]*t.log()
            amount = normal_log_cell(torch, ((ah+al)/2-location)/sy[natural], dz/sy[natural])
            ll[natural] = time+amount
        if torch.any(~torch.isfinite(ll)):
            raise FloatingPointError("Nonfinite proper joint log likelihood")
        return ll

    def loss(self, torch, output, targets, *, scale=None, locations=(0.,0.)):
        return -self.log_likelihood(torch, output, targets, scale=scale,locations=locations).mean()

    def predict(self, model, output):
        return expected_money(output, float(model.distribution_scale.detach().cpu()),locations=model.distribution_centers.detach().cpu().numpy())

    def diagnostics(self, model, output, targets):
        import torch
        from scipy.special import ndtr
        scale = float(model.distribution_scale.detach().cpu())
        locations=model.distribution_centers.detach().cpu().numpy()
        with torch.no_grad():
            ll = self.log_likelihood(torch, torch.as_tensor(output), torch.as_tensor(targets), scale=scale,locations=locations).numpy()
        natural = targets[:, 0] >= 0
        mu, st, a, b, sy = parameters(torch, torch.as_tensor(output),locations)
        mu, st, a, b, sy = (v.numpy() for v in (mu, st, a, b, sy))
        t = targets[:, 1]
        pit_hi = ndtr((np.log(t[natural])-mu[natural])/st[natural])
        pit_lo = ndtr((np.log(np.maximum(t[natural]-1,1))-mu[natural])/st[natural]); pit_lo[t[natural]==1]=0
        z = np.arcsinh(targets[natural,2]/1000/scale)
        yp = ndtr((z-a[natural]-b[natural]*np.log(t[natural]))/sy[natural])
        _, numerical = expected_money(output, scale, locations=locations,return_diagnostics=True)
        return {"joint_nll": float(-ll.mean()), "natural_joint_nll": float(-ll[natural].mean()),
                "censor_nll": float(-ll[~natural].mean()) if (~natural).any() else None,
                "likelihood_row_count": len(t), "natural_event_count": int(natural.sum()),
                "administrative_censor_count": int((~natural).sum()), "scale_TWD": scale,"train_location_centers":locations.tolist(),
                "natural_duration_midPIT_mean_selection_conditional": float(np.mean((pit_hi+pit_lo)/2)),
                "natural_money_PIT_deciles_selection_conditional": np.histogram(yp,bins=np.linspace(0,1,11))[0].tolist(),
                "sigma_T_range": [float(st.min()),float(st.max())], "sigma_Y_range": [float(sy.min()),float(sy.max())],
                "beta_range": [float(b.min()),float(b.max())], **numerical}


LOGNORMAL_ASINH = LognormalAsinh()
