"""Pure complete-state transfer and fresh-optimizer invariants for rank fitting."""
from hashlib import sha256
from core.breakout_quality_runtime import FULL_MODEL_RANK_PRETRAINING_CONTRACT

CONTRACT = FULL_MODEL_RANK_PRETRAINING_CONTRACT


def initialization_source_contract(bundle, *, args, exclusive_cutoff):
    """FIT identity owners consume an already-resolved stage dependency."""
    declared = getattr(bundle.profile, "full_model_pretraining_target_id", None)
    provider = getattr(bundle, "initialization_provider", None)
    if declared is None:
        return None
    if provider is None:
        raise ValueError("Full-model pretraining source dependency was not resolved")
    return provider.source_contract(args=args, exclusive_cutoff=exclusive_cutoff)


def state_sha256(torch, state):
    digest = sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def apply_pretraining_state(torch, model, optimizer, initialization, *, stage):
    """Restore the complete state and witness fresh optimizer/all-layer updates."""
    if initialization is None:
        return None
    state = initialization["state"]
    model.load_state_dict(state, strict=True)
    actual = model.state_dict()
    if (set(actual) != set(state)
            or not all(torch.equal(actual[key].detach().cpu(), value) for key, value in state.items())
            or len(optimizer.state) != 0
            or not all(p.requires_grad for p in model.parameters())):
        raise RuntimeError("Full-model tensor/BN transfer, Adam reset or trainability failed")
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if optimized != {id(p) for p in model.parameters()}:
        raise RuntimeError("Full-model optimizer omits a trainable parameter")
    manifest = initialization["manifest"]
    return {"contract": CONTRACT, "stage": stage,
        "exclusive_cutoff": manifest["contract"]["exclusive_cutoff"],
        "fitting_identity": manifest["fitting_identity"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "state_sha256": state_sha256(torch, actual),
        "all_tensors_equal": True, "BN_buffers_equal": True,
        "optimizer_state_entries": 0, "all_layers_trainable": True,
        "parameter_tensors": len(list(model.parameters())),
        "buffer_tensors": len(list(model.buffers()))}
