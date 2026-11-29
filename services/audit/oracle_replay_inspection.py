"""Disposable negative memo for the unchanged canonical Oracle matcher.

Only a previously computed False can be shared. Positive matches, receipt
validation, source admission and REUSE decisions always use their real owner.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
from pathlib import Path

from core.derived_cache_identity import runtime_cache_implementation_sha256
from core.file_integrity import atomic_write_json, canonical_json_sha256, is_sha256_hex
from services.research.oracle_artifact_contract import OracleExecutionIndex as _CanonicalIndex

_SCHEMA = "oracle_native_miss_cache.v1"
_SCOPE = ContextVar("oracle_native_miss_scope", default=None)
_NATIVE_MATCHER = _CanonicalIndex._native_context_matches


class _NativeMissMemo:
    def __init__(self, implementation: str, path: Path | None):
        self.implementation = implementation
        self.path = path
        self.keys = set()
        self.added = False
        self.hits = 0
        self.delegated = 0
        if path is not None:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                body = {key: value for key, value in raw.items() if key != "sha256"}
                if (set(body) == {"schema", "implementation", "negative_keys"}
                        and body["schema"] == _SCHEMA
                        and body["implementation"] == implementation
                        and raw.get("sha256") == canonical_json_sha256(body)
                        and isinstance(body["negative_keys"], list)
                        and all(is_sha256_hex(key) for key in body["negative_keys"])):
                    self.keys = set(body["negative_keys"])
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                logging.getLogger(__name__).warning("Ignoring derived Oracle inspection cache: %s", exc)

    def match(self, context, identity, owner):
        key = canonical_json_sha256([context, identity])
        if key in self.keys:
            self.hits += 1
            return False
        self.delegated += 1
        result = owner(context, identity)
        if result is False:
            self.keys.add(key)
            self.added = True
        return result

    def save(self):
        if self.path is None or not self.added:
            return
        body = {"schema": _SCHEMA, "implementation": self.implementation,
                "negative_keys": sorted(self.keys)}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.path, {**body, "sha256": canonical_json_sha256(body)})
        except OSError as exc:
            logging.getLogger(__name__).warning("Could not save derived Oracle inspection cache: %s", exc)


@contextmanager
def oracle_replay_inspection_read_scope(project_root: Path, *, output_subdir: str):
    """Observe the implementation/build once; never retain a READY decision."""
    if _SCOPE.get() is not None:
        yield _SCOPE.get()
        return
    from services.research.oracle_build_attestation import inspect_oracle_build_attestation

    root = Path(project_root).resolve()
    inspected = inspect_oracle_build_attestation(root)
    build = (inspected.payload or {}) if inspected.ready else {}
    attestation = build.get("attestation_sha256")
    # Isolated engineering fixtures may supply admission without a published
    # build. They get a request-local memo only, never a persisted assertion.
    source = runtime_cache_implementation_sha256() if is_sha256_hex(attestation) else None
    implementation = canonical_json_sha256([source, attestation])
    path = (root / "outputs" / "audit" / output_subdir / "inspection_cache" /
            (implementation + ".json")) if source is not None else None
    memo = _NativeMissMemo(implementation, path)
    token = _SCOPE.set(memo)
    try:
        yield memo
    finally:
        _SCOPE.reset(token)
    if source is not None and runtime_cache_implementation_sha256() != source:
        raise RuntimeError("Oracle inspection implementation changed during read-only planning")
    memo.save()


class OracleReplayInspectionIndex(_CanonicalIndex):
    """Keep every canonical admission check; memoize only pure negative work."""

    @staticmethod
    def _native_context_matches(context, identity):
        owner = _CanonicalIndex._native_context_matches
        memo = _SCOPE.get()
        # A patched/reloaded callable cannot borrow another implementation's
        # memo. This also preserves normal isolated owner fault injection.
        if memo is None or owner is not _NATIVE_MATCHER:
            return owner(context, identity)
        return memo.match(context, identity, owner)
