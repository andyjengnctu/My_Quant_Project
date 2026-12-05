"""Explicit fitting-stage initialization, independent of research identities.

The canonical trainer owns sampling, loss, epoch selection and Adam creation.
This capability only supplies initial tensors and the trainable module boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MethodType
from typing import Mapping, Any


def tensor_state_sha256(state: Mapping[str, Any]) -> str:
    digest = sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class FittingInitialization:
    state: Mapping[str, Any] | None = None
    trainable_modules: tuple[str, ...] | None = None

    def apply(self, torch, model):
        if self.state is not None:
            model.load_state_dict(self.state, strict=True)
        selected = self.trainable_modules
        if selected is not None:
            if not selected or len(set(selected)) != len(selected):
                raise ValueError("trainable_modules must be nonempty and unique")
            modules = dict(model.named_modules())
            if any(not name or name not in modules for name in selected):
                raise ValueError("trainable_modules must name existing model modules")
            def allowed(name):
                return any(name == prefix or name.startswith(prefix + ".") for prefix in selected)
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(allowed(name))
            if not any(p.requires_grad for p in model.parameters()):
                raise ValueError("initialization has no trainable parameters")
            native_train = model.train
            def guarded_train(instance, mode=True):
                native_train(mode)
                # Frozen subtrees, including BatchNorm buffers, stay in eval.
                for name, module in instance.named_modules():
                    if name and not allowed(name):
                        module.training = False
                return instance
            model.train = MethodType(guarded_train, model)
            model.train()
            frozen = {name: value.detach().cpu().clone()
                      for name, value in model.state_dict().items() if not allowed(name)}
        else:
            frozen = {}
        model._fitting_frozen_state = frozen
        model._fitting_initialization_receipt = {
            "initial_state_sha256": tensor_state_sha256(model.state_dict()),
            "source_state_sha256": None if self.state is None else tensor_state_sha256(self.state),
            "trainable_modules": None if selected is None else list(selected),
            "fresh_optimizer": True,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
        def check_frozen_gradients(module, _inputs):
            for name, parameter in module.named_parameters():
                if not parameter.requires_grad and parameter.grad is not None:
                    raise RuntimeError("frozen parameter has a gradient: " + name)
        model.register_forward_pre_hook(check_frozen_gradients)
        return model


def verify_fitting_initialization(torch, model) -> dict | None:
    receipt = getattr(model, "_fitting_initialization_receipt", None)
    if receipt is None:
        return None
    current = model.state_dict()
    for name, original in model._fitting_frozen_state.items():
        if not torch.equal(original, current[name].detach().cpu()):
            raise RuntimeError("frozen state changed: " + name)
    return {**receipt, "frozen_state_unchanged": True,
            "final_state_sha256": tensor_state_sha256(current)}


def require_initialization_contract(model, fold_contract) -> dict | None:
    """An initialized fit must never masquerade as an unchanged default FitKey."""
    receipt = getattr(model, "_fitting_initialization_receipt", None)
    if receipt is None:
        if fold_contract.get("fitting_initialization") is not None:
            raise ValueError("declared fitting initialization was not applied")
        return None
    identity = {key: receipt[key] for key in
                ("source_state_sha256", "trainable_modules", "fresh_optimizer")}
    if fold_contract.get("fitting_initialization") != identity:
        raise ValueError("fitting initialization must be bound to the declared fold contract")
    return identity
