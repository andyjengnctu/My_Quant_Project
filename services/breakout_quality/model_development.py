"""Read-only development inspection; scientific execution is a separate decision."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from core.file_integrity import compute_file_sha256


def _pinned_json(path, expected):
    if compute_file_sha256(path) != expected:
        raise ValueError("historical evidence SHA conflict: " + Path(path).name)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_fitting_initialization(root, binding, plan, *, arm, year, phase):
    """Resolve a preserved source; never initialize from a later selection fold.

    This loads tensors only. It cannot fit, predict, publish, or authorize work.
    The binding is the declarative bridge from a frozen human-readable plan.
    """
    from services.breakout_quality.fitting_initialization import FittingInitialization
    pinned = _pinned_json(Path(root) / binding["directory"] / "frozen_plan.json", binding["plan_sha256"])
    if plan != pinned:
        raise ValueError("initialization plan differs from frozen contract")
    if phase not in {"selection", "final"} or year not in plan["years"]:
        raise ValueError("unknown fitting phase or year")
    policy = binding["arms"][arm]
    source = policy[phase + "_initialization"]
    modules = policy["trainable_modules"]
    if source == "random":
        return None if modules is None else FittingInitialization(trainable_modules=tuple(modules))
    if source not in {"base", "previous_final_or_base"}:
        raise ValueError("unregistered initialization capability")
    previous_index = plan["years"].index(year) - 1
    if source == "previous_final_or_base" and previous_index >= 0:
        previous = plan["years"][previous_index]
        directory = Path(root) / binding["directory"] / "models" / arm / str(previous)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["research_id"] != plan["research_id"] or manifest["arm"] != arm
                or manifest["year"] != previous or manifest["plan_sha256"] != binding["plan_sha256"]):
            raise ValueError("parent checkpoint identity conflict")
        path, expected = directory / "model.pt", manifest["checkpoint_sha256"]
    else:
        path, expected = Path(root) / plan["base"]["path"], plan["base"]["sha256"]
    if compute_file_sha256(path) != expected:
        raise ValueError("initialization checkpoint SHA conflict")
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    return FittingInitialization(state, None if modules is None else tuple(modules))


def inspect_development(root: Path, identity: str, bindings: dict) -> dict:
    binding = bindings[identity]
    directory = root / binding["directory"]
    plan = _pinned_json(directory / "frozen_plan.json", binding["plan_sha256"])
    result = _pinned_json(directory / "scientific_result.json", binding["result_sha256"])
    if plan["research_id"] != identity or result["research_id"] != identity:
        raise ValueError("historical scientific identity conflict")
    units = []
    for arm, policy in binding.get("arms", {}).items():
        for year in plan["years"]:
            location = directory / "models" / arm / str(year)
            manifest = json.loads((location / "manifest.json").read_text(encoding="utf-8"))
            if (manifest["research_id"] != identity or manifest["arm"] != arm
                    or manifest["year"] != year or manifest["plan_sha256"] != binding["plan_sha256"]):
                raise ValueError("historical FIT manifest identity conflict")
            for name, key in [("model.pt", "checkpoint_sha256"), ("scores.npz", "score_sha256")]:
                if compute_file_sha256(location / name) != manifest[key]:
                    raise ValueError("historical FIT artifact SHA conflict: " + name)
            from services.breakout_quality.fitting_initialization import tensor_state_sha256
            initialization_sources = {}
            for phase, suffix in [("selection", "inner_selection"), ("final", "final_update")]:
                initialization = resolve_fitting_initialization(root, binding, plan, arm=arm, year=year, phase=phase)
                digest = None if initialization is None or initialization.state is None else tensor_state_sha256(initialization.state)
                traces = [trace for trace in manifest.get("invariants", [])
                          if trace.get("stage") == f"{year}_{suffix}"]
                if digest is not None and (len(traces) != 1 or traces[0]["initial_state_sha256"] != digest):
                    raise ValueError("historical initialization trace conflict")
                initialization_sources[phase] = digest
            units.append({"arm": arm, "year": year, "action": "PRESERVE_EXISTING_FIT",
                          "checkpoint_sha256": manifest["checkpoint_sha256"],
                          "score_sha256": manifest["score_sha256"], "score_count": manifest["score_count"],
                          "development_policy": policy, "verified_initialization_sources": initialization_sources})
    controls = binding.get("controls")
    reused = inspect_development(root, controls, bindings) if controls else None
    learner = plan.get("learner")
    dependency = None if learner is None else {
        "package": learner["package"],
        "available": importlib.util.find_spec(learner["package"]) is not None,
        "installation_authorized": False,
        "native_fit_validation": "PENDING_SEPARATE_AUTHORIZATION",
    }
    return {"research_id": identity, "inspection": "PASS", "capability": binding["capability"],
            "plan_sha256": binding["plan_sha256"], "result_sha256": binding["result_sha256"],
            "historical_result_status": result.get("decision", result.get("status")), "existing_fit_units": units,
            "verified_control_fit_units": None if reused is None else len(reused["existing_fit_units"]),
            "dependency": dependency, "authorization": "ENGINEERING_ONLY_NO_FIT",
            "scientific_execution": "NOT_AUTHORIZED", "new_fit": 0, "new_inference": 0,
            "lifecycle_decision": "PENDING_USER_DECISION",
            "note": "Hashes verify preserved bytes; they do not certify a new implementation as the original trainer."}
