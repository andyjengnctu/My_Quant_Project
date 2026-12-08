"""Phase-local fitted sequence inputs and their portable, fail-closed state.

The data provider owns raw observations and channel layout. This owner fits only
the supplied training rows, never an evaluation cohort or a global sidecar.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np

UNIQUE_DATE_MASKED_ZSCORE = "unique_benchmark_date_masked_zscore_v1"


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_sequence_input_policy(policy):
    if policy not in (None, UNIQUE_DATE_MASKED_ZSCORE):
        raise ValueError("unsupported fitted sequence input policy")


def fit_sequence_input(feature_bank, policy, train_ids):
    """Fit arithmetic float64 mean/population std over unique consumed dates."""
    validate_sequence_input_policy(policy)
    if policy is None:
        return None
    provider = getattr(feature_bank, "fitting_input_observations", None)
    if provider is None:
        raise ValueError("fitted sequence input requires canonical raw observations")
    observation = provider(train_ids)
    dates = np.asarray(observation["dates"], dtype="datetime64[D]")
    values = np.asarray(observation["values"], dtype=np.float64)
    if (dates.ndim != 1 or len(dates) == 0 or np.isnat(dates).any()
            or np.any(dates[1:] <= dates[:-1]) or values.shape[0] != len(dates)):
        raise ValueError("BLOCKED: training consumed-date identity invalid or empty")
    columns = list(observation["columns"])
    numeric = list(observation["numeric_indices"])
    masks = list(observation["mask_indices"])
    family = list(observation["numeric_mask_indices"])
    if (values.ndim != 2 or values.shape[1] != len(columns) or len(family) != len(numeric)
            or len(set(numeric + masks)) != len(numeric + masks)
            or sorted(numeric + masks) != list(range(len(columns)))
            or any(m not in masks for m in family)
            or not np.isin(values[:, masks], (0, 1)).all()):
        raise ValueError("BLOCKED: fitted input channel/mask layout invalid")
    channels = []
    for index, mask_index in zip(numeric, family):
        valid = values[:, mask_index] == 1
        raw = values[valid, index]
        if len(raw) == 0 or not np.isfinite(raw).all():
            raise ValueError(f"BLOCKED: no finite legal training observations for {columns[index]}")
        mu = float(np.mean(raw, dtype=np.float64))
        sigma = float(np.std(raw, dtype=np.float64, ddof=0))
        if not np.isfinite(mu) or not np.isfinite(sigma):
            raise ValueError(f"BLOCKED: nonfinite training statistics for {columns[index]}")
        valid_dates = dates[valid]
        channels.append({"feature": columns[index], "index": index, "mask_index": mask_index,
            "mu": mu, "sigma": sigma, "divisor": 1.0 if sigma == 0 else sigma,
            "constant": sigma == 0, "valid_unique_dates": int(len(raw)),
            "valid_date_start": str(valid_dates[0]), "valid_date_end": str(valid_dates[-1]),
            "valid_dates_sha256": sha256(valid_dates.astype("<M8[D]").tobytes()).hexdigest()})
    state = {"policy": policy, "statistic_dtype": "float64", "std_ddof": 0,
        "model_input_dtype": "float32", "columns": columns,
        "numeric_indices": numeric, "mask_indices": masks,
        "output_offset": int(observation["output_offset"]), "channels": channels,
        "raw_contract": deepcopy(observation["raw_contract"]),
        "consumed_unique_dates": int(len(dates)), "consumed_dates": dates.astype(str).tolist(),
        "date_start": str(dates[0]), "date_end": str(dates[-1]),
        "consumed_dates_sha256": sha256(dates.astype("<M8[D]").tobytes()).hexdigest(),
        "raw_consumed_values_sha256": sha256(np.asarray(observation["values"],dtype="<f4").tobytes()).hexdigest(),
        "training_rows_sha256": sha256(np.asarray(train_ids,dtype="<i8").tobytes()).hexdigest()}
    state["state_sha256"] = _digest(state)
    return state


def validate_fitted_sequence_input(state, *, expected_policy=None):
    if not isinstance(state, dict):
        raise ValueError("missing frozen fitted sequence input")
    work = deepcopy(state)
    digest = work.pop("state_sha256", None)
    if _digest(work) != digest:
        raise ValueError("fitted sequence input state hash mismatch")
    validate_sequence_input_policy(work.get("policy"))
    if work.get("policy") is None or (expected_policy is not None and work["policy"] != expected_policy):
        raise ValueError("fitted sequence input policy mismatch")
    if (work.get("statistic_dtype") != "float64" or work.get("std_ddof") != 0
            or work.get("model_input_dtype") != "float32"):
        raise ValueError("fitted sequence input statistic contract mismatch")
    for channel in work["channels"]:
        if (channel["valid_unique_dates"] < 1
                or not np.isfinite([channel["mu"], channel["sigma"], channel["divisor"]]).all()
                or channel["sigma"] < 0
                or channel["divisor"] != (1.0 if channel["sigma"] == 0 else channel["sigma"])
                or channel["constant"] != (channel["sigma"] == 0)):
            raise ValueError("invalid frozen fitted sequence input statistics")
    return state


class FittedSequenceInputView:
    """Immutable view; masks and all other input channels retain original bits."""
    def __init__(self, base, state):
        self.base = base
        self.fitted_sequence_input = deepcopy(validate_fitted_sequence_input(state))
        offset = state["output_offset"]
        if list(base.feature_columns[offset:]) != state["columns"]:
            raise ValueError("fitted sequence input feature ordering mismatch")

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, item):
        output = np.array(self.base[item], dtype=np.float32, copy=True)
        state = self.fitted_sequence_input
        offset = state["output_offset"]
        for channel in state["channels"]:
            index = offset + channel["index"]
            valid = output[..., offset + channel["mask_index"]] == 1
            raw = output[..., index].astype(np.float64)
            normalized = np.where(valid, (raw - channel["mu"]) / channel["divisor"], 0)
            if not np.isfinite(normalized).all():
                raise ValueError("BLOCKED: nonfinite transformed sequence input")
            cast = normalized.astype(np.float32)
            if not np.isfinite(cast).all():
                raise ValueError("BLOCKED: transformed input exceeds model dtype")
            output[..., index] = cast
        return output


def sequence_input_view(feature_bank, state):
    if state is None:
        return feature_bank
    if isinstance(feature_bank, FittedSequenceInputView):
        if feature_bank.fitted_sequence_input != state:
            raise ValueError("fitting phase input state mismatch")
        return feature_bank
    return FittedSequenceInputView(feature_bank, state)


def model_sequence_input_view(feature_bank, model):
    return sequence_input_view(feature_bank, getattr(model, "fitted_sequence_input", None))


def fitted_sequence_input_checkpoint(model):
    state = getattr(model, "fitted_sequence_input", None)
    return {} if state is None else {"fitted_sequence_input": deepcopy(validate_fitted_sequence_input(state))}


def restore_fitted_sequence_input(model, checkpoint):
    policy = dict(checkpoint.get("experiment_settings") or {}).get("sequence_input_normalization")
    validate_sequence_input_policy(policy)
    state = checkpoint.get("fitted_sequence_input")
    if policy is None:
        if state is not None:
            raise ValueError("unexpected fitted input state on an unnormalized model")
        return
    model.fitted_sequence_input = deepcopy(validate_fitted_sequence_input(state, expected_policy=policy))
    source = dict(dict(checkpoint.get("fold_contract") or {}).get("source_contract") or {})
    expected = dict(source.get("fitted_sequence_input") or {}).get("final_refit")
    if expected is not None and expected != state:
        raise ValueError("checkpoint fitted input differs from canonical final-refit source")


def fitting_sequence_input_contract(feature_bank, policy, *, inner_train_ids, final_ids):
    if policy is None:
        return {}
    return {"fitted_sequence_input": {
        "inner_train": fit_sequence_input(feature_bank, policy, inner_train_ids),
        "final_refit": fit_sequence_input(feature_bank, policy, final_ids)}}
