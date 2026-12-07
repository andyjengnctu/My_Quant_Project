"""Full-model, phase-exclusive rank initialization under the canonical trainer.

This is a stage of one registered FIT, not another executable research model.
The source target selects its existing trade-path owner; selection/refit/loss
remain the ordinary ranker APIs. No retired encoder recipe is reactivated.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from core.file_integrity import canonical_json_sha256, compute_file_sha256, exclusive_file_lock
from core.breakout_quality_runtime import FULL_MODEL_RANK_PRETRAINING_CONTRACT
from filters.breakout_quality.workflow_io import PROJECT_ROOT
from filters.breakout_quality.ranker_initialization import state_sha256, apply_pretraining_state

CONTRACT = FULL_MODEL_RANK_PRETRAINING_CONTRACT
_BUNDLES: dict[tuple, Any] = {}
_PLANS: dict[tuple, tuple] = {}
_SOURCE_SECONDS: dict[int, float] = {}


@dataclass(frozen=True)
class RankerPretrainingProvider:
    """Resolved stage dependency supplied by the canonical data composition root."""
    profile: Any
    project_root: Path
    filter_id: str
    architecture: str
    seed: int

    def _validate(self, args):
        if (args.filter_id != self.filter_id or args.model_architecture != self.architecture
                or int(args.seed) != self.seed):
            raise ValueError("Pretraining provider differs from the downstream fitting identity")

    def source_contract(self, *, args, exclusive_cutoff):
        self._validate(args)
        return pretraining_source_contract(profile=self.profile, args=args,
            exclusive_cutoff=exclusive_cutoff, project_root=self.project_root)

    def resolve(self, torch, *, args, plan, exclusive_cutoff):
        self._validate(args)
        return resolve_pretraining_checkpoint(torch, profile=self.profile, args=args, plan=plan,
            exclusive_cutoff=exclusive_cutoff, project_root=self.project_root)


def bind_pretraining_provider(bundle, *, project_root, filter_id, model_architecture, seed):
    """Bind at a composition root; lower FIT/metric owners only consume the provider."""
    if getattr(bundle.profile, "full_model_pretraining_target_id", None) is None:
        return bundle
    if type(seed) is not int or seed <= 0:
        raise ValueError("Pretraining needs the explicit downstream seed")
    return replace(bundle, initialization_provider=RankerPretrainingProvider(
        bundle.profile, Path(project_root).resolve(), str(filter_id), str(model_architecture), seed))


def source_stage_profile(profile):
    if getattr(profile, "full_model_pretraining_target_id", None) is None:
        return None
    from core.breakout_quality_runtime_resolver import get_continuous_ranker_execution_recipe
    target = get_continuous_ranker_execution_recipe(profile).full_model_pretraining_target_id
    if target is None:
        return None
    from core.breakout_quality_runtime import (
        get_continuous_ranker_training_policy,
        CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE,
    )
    policy = get_continuous_ranker_training_policy(profile.training_objective)
    if policy.loss_handler != CONTINUOUS_RANKER_LOSS_HANDLER_SINGLE_PAIRWISE:
        raise ValueError("Full-model rank initialization requires the scalar pairwise trainer")
    return replace(profile, continuous_target_id=target,
                   full_model_pretraining_target_id=None, fit_contract_version=1)


def _source_bundle(profile, args, root):
    stage = source_stage_profile(profile)
    key = (str(root), profile.name, stage.continuous_target_id,
           args.filter_id, args.model_architecture, int(args.seed))
    if key not in _BUNDLES:
        started = time.perf_counter()
        from filters.breakout_quality.daily_ranker_data import load_daily_universal_ranker_data
        from services.breakout_quality.trade_path_target_source import loader_kwargs_for_trade_path
        kwargs = loader_kwargs_for_trade_path(experiment_profile=stage,
            project_root=root, seed=int(args.seed), authorized_build=False)
        _BUNDLES[key] = load_daily_universal_ranker_data(
            filter_id=args.filter_id, model_architecture=args.model_architecture,
            experiment_profile=profile.name, stage_profile=stage,
            preload_feature_bank=False, allow_stale_source=False,
            project_root=root, **kwargs)
        _SOURCE_SECONDS[id(_BUNDLES[key])] = time.perf_counter() - started
    return _BUNDLES[key]


def _settings(args):
    # Feeding resources do not change the canonical fitting identity.
    names = ("epochs", "batch_size", "evaluation_batch_size", "lr", "weight_decay",
             "gradient_clip_norm", "early_stopping_patience", "early_stopping_min_delta",
             "device", "mixed_precision", "mixed_precision_dtype", "deterministic_algorithms",
             "allow_tf32", "seed")
    return {name: getattr(args, name) for name in names}


def _phase_proof(bundle, ids, cutoff):
    from filters.breakout_quality.phase_supervision import build_phase_supervision
    from services.breakout_quality.fitting_data_dependencies import mintrade40_fit_sample_sha256
    phase = build_phase_supervision(bundle.group_table, bundle.raw_target,
        source_ids=ids, consumer_ids=ids, cutoff=cutoff, phase="pretraining_identity",
        target_id=bundle.profile.continuous_target_id,
        target_contract=bundle.target_manifest["target_contract"])
    if not np.array_equal(phase.source_ids, np.sort(ids)):
        raise ValueError("Pretraining phase source membership changed")
    return {"rows": len(ids), "exclusive_cutoff": str(pd.Timestamp(cutoff).date()),
            "ordered_truth_sha256": mintrade40_fit_sample_sha256(bundle, ids, phase_cutoff=cutoff)}


def pretraining_partitions(bundle, exclusive_cutoff, validation_months):
    from filters.breakout_quality.pit_group_selection import _fold_group_ids
    cutoff = pd.Timestamp(exclusive_cutoff).normalize()
    return _fold_group_ids(bundle, {"fold_id": "pretraining", "score_start": cutoff,
        "score_end": cutoff}, validation_months=int(validation_months))


def pretraining_plan(*, profile, args, exclusive_cutoff, project_root=PROJECT_ROOT):
    """Read-only complete source/FIT identity. Never creates weights or scores."""
    if getattr(profile, "full_model_pretraining_target_id", None) is None:
        return None
    if exclusive_cutoff is None or pd.isna(exclusive_cutoff):
        raise ValueError("Pretraining requires the downstream exclusive inner cutoff")
    root = Path(project_root).resolve()
    cutoff = pd.Timestamp(exclusive_cutoff).normalize()
    settings = _settings(args)
    months = int(args.inner_validation_months)
    key = (str(root), profile.name, str(cutoff.date()),
           canonical_json_sha256(settings), months)
    if key in _PLANS:
        return _PLANS[key]
    from services.breakout_quality.fitting_data_dependencies import FitDataDependencies
    bundle = _source_bundle(profile, args, root)
    ids = pretraining_partitions(bundle, cutoff, months)
    phases = {name: _phase_proof(bundle, ids[field], boundary)
              for name, field, boundary in (
                  ("inner_train", "train_ids", ids["validation_start"]),
                  ("validation", "validation_ids", cutoff),
                  ("final_refit", "final_ids", cutoff))}
    maturity = pd.to_datetime(bundle.group_table.iloc[ids["final_ids"]]["label_eval_end_date"])
    payload = {
        "contract": CONTRACT, "exclusive_cutoff": str(cutoff.date()),
        "selection_validation_start": str(ids["validation_start"].date()),
        "validation_months": months, "settings": settings,
        "source_profile": bundle.profile.as_manifest_payload(),
        "model_spec": bundle.model_spec.as_manifest_payload(), "phases": phases,
        "source_contract": FitDataDependencies.from_bundle(bundle).rolling_source(
            fit_cutoff=maturity.max(), daily_training_universe_start_date=str(
                bundle.summary["training_universe_start_date"])),
        "initialization": "all_parameters_and_BN_buffers; fresh_Adam; all_layers_trainable",
        "selection": "canonical_temporal_validation_then_full_pre_cutoff_refit",
    }
    result = (bundle, ids, payload, canonical_json_sha256(payload))
    _PLANS[key] = result
    return result


def pretraining_source_contract(*, profile, args, exclusive_cutoff, project_root=PROJECT_ROOT):
    planned = pretraining_plan(profile=profile, args=args, exclusive_cutoff=exclusive_cutoff,
                              project_root=project_root)
    if planned is None:
        return None
    return {"fitting_identity": planned[3], **planned[2]}


def _load_verified(torch, folder, identity, payload):
    manifest_path, model_path = folder / "manifest.json", folder / "model.pt"
    if not manifest_path.exists() and not model_path.exists():
        return None
    if not manifest_path.is_file() or not model_path.is_file():
        raise RuntimeError("Incomplete pretraining publication; preserve it and resolve before FIT")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("fitting_identity") != identity or manifest.get("contract") != payload
            or manifest.get("checkpoint_sha256") != compute_file_sha256(model_path)):
        raise RuntimeError("Pretraining identity/checkpoint conflict; refusing false REUSE")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if (checkpoint.get("fitting_identity") != identity
            or state_sha256(torch, checkpoint["model_state_dict"]) != manifest["state_sha256"]):
        raise RuntimeError("Pretraining tensor/source identity mismatch")
    return {"manifest": manifest, "state": checkpoint["model_state_dict"],
            "path": model_path}


def resolve_pretraining_checkpoint(torch, *, profile, args, plan, exclusive_cutoff, project_root=PROJECT_ROOT):
    planned = pretraining_plan(profile=profile, args=args, exclusive_cutoff=exclusive_cutoff,
                              project_root=project_root)
    if planned is None:
        return None
    bundle, ids, payload, identity = planned
    from filters.breakout_quality.paths import resolve_filter_model_dir
    folder = resolve_filter_model_dir(project_root, args.filter_id,
        args.model_architecture, profile.name) / "pretraining" / identity
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(folder.parent / (identity + ".lock")):
        ready = _load_verified(torch, folder, identity, payload)
        if ready is not None:
            if ready["manifest"]["torch_execution"] != plan.as_manifest_payload():
                raise RuntimeError("Pretraining execution provenance differs; refusing cross-contract REUSE")
            print(f"[Pretrain REUSE] cutoff<{payload['exclusive_cutoff']} | {identity[:12]}", flush=True)
            return ready
        from services.breakout_quality.train_continuous_ranker import select_epoch, fit_final
        started = time.perf_counter()
        print(f"[Pretrain RUN] cutoff<{payload['exclusive_cutoff']} | "
              f"train/val/refit={len(ids['train_ids'])}/{len(ids['validation_ids'])}/{len(ids['final_ids'])}", flush=True)
        epoch_selection = select_epoch(torch, bundle.feature_bank, bundle.group_context,
            bundle.group_table, bundle.raw_target, ids["train_ids"], ids["validation_ids"],
            args=args, plan=plan, stage_profile=bundle.profile,
            evaluate_train_metrics=False, selection_metrics_only=True,
            inner_cutoff=ids["validation_start"], fit_cutoff=exclusive_cutoff)
        model, history = fit_final(torch, bundle.feature_bank, bundle.group_context,
            bundle.raw_target, bundle.group_table, ids["final_ids"],
            epochs=int(epoch_selection["best_epoch"]), args=args, plan=plan,
            stage_profile=bundle.profile, fit_cutoff=exclusive_cutoff,
            phase_label="Daily NetPnL 預訓練完整合法歷史 refit",
            epoch_selection=epoch_selection)
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model_path = folder / "model.pt"
        staged = folder / "model.pt.pending"
        torch.save({"model_state_dict": state, "fitting_identity": identity,
                    "model_spec": payload["model_spec"]}, staged)
        staged.replace(model_path)
        manifest = {"fitting_identity": identity, "contract": payload,
            "checkpoint_sha256": compute_file_sha256(model_path),
            "state_sha256": state_sha256(torch, state), "epoch_selection": epoch_selection,
            "selected_epoch": int(epoch_selection["best_epoch"]),
            "final_refit_history": history, "elapsed_seconds": time.perf_counter()-started,
            "shared_source_preparation_seconds": _SOURCE_SECONDS[id(bundle)],
            "torch_execution": plan.as_manifest_payload()}
        staged_manifest = folder / "manifest.json.pending"
        staged_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        staged_manifest.replace(folder / "manifest.json")
        del model
        print(f"[Pretrain DONE] cutoff<{payload['exclusive_cutoff']} | "
              f"epoch={manifest['selected_epoch']} | elapsed={manifest['elapsed_seconds']:.1f}s", flush=True)
        return _load_verified(torch, folder, identity, payload)

