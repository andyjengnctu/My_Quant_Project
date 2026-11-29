"""Approved public model names, separate from immutable scientific identities.

This adapter belongs at input/presentation boundaries only. Scientific owners
must continue to receive their original canonical references and payloads.
Allocations are permanent, including after a model leaves current membership.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from core.breakout_quality_registry import ContinuousRankerResearchSpec


@dataclass(frozen=True)
class ModelPublicIdentity:
    canonical_research_id: str
    public_id: str
    display_name: str


def validate_model_public_identities(
    identities: Iterable[ModelPublicIdentity],
) -> tuple[ModelPublicIdentity, ...]:
    """Reject ambiguous allocations before building either direction's lookup."""
    entries = tuple(identities)
    public: dict[str, ModelPublicIdentity] = {}
    canonical: dict[str, ModelPublicIdentity] = {}
    for entry in entries:
        match = re.fullmatch(r"MR-([0-9]{4,})", entry.public_id)
        if (match is None or int(match[1]) < 1
                or entry.public_id != f"MR-{int(match[1]):04d}"):
            raise ValueError(f"Invalid public model ID: {entry.public_id!r}")
        if not re.fullmatch(r"MR-[0-9]+[A-Z]*(?:-[A-Z]+)?", entry.canonical_research_id):
            raise ValueError(f"Invalid canonical model ID: {entry.canonical_research_id!r}")
        if not entry.display_name.strip() or entry.display_name != entry.display_name.strip():
            raise ValueError(f"Invalid public model name: {entry.public_id}")
        if entry.public_id in public or entry.canonical_research_id in canonical:
            raise ValueError(f"Ambiguous public model allocation: {entry.public_id}")
        public[entry.public_id] = entry
        canonical[entry.canonical_research_id] = entry
    for key in public.keys() & canonical.keys():
        if public[key] != canonical[key]:
            raise ValueError(f"Public/canonical model ID collision: {key}")
    return entries


# AI: User-approved B2 allocation, 2026-11-29. Never derive these numbers from
# active roster order, and never recycle an allocated public or canonical ID.
MODEL_PUBLIC_IDENTITIES = validate_model_public_identities((
    ModelPublicIdentity("MR-13E", "MR-0001", "Opportunity R 排序"),
    ModelPublicIdentity("MR-13K", "MR-0002", "40 日 MFE 排序"),
    ModelPublicIdentity("MR-13CG", "MR-0003", "D40 Safety／HS-MFE 雙頭"),
    ModelPublicIdentity("MR-13CI", "MR-0004", "R40 排序"),
    ModelPublicIdentity("MR-13CJ", "MR-0005", "T40 排序"),
    ModelPublicIdentity("MR-13CO", "MR-0006", "Breakout Min/P16 淨損益排序"),
    ModelPublicIdentity("MR-13CP", "MR-0007", "Breakout Min/P16 獲利機率"),
    ModelPublicIdentity("MR-13CX", "MR-0008", "T40 成對排序信心"),
    ModelPublicIdentity("MR-13CZ", "MR-0009", "Breakout Full/P17 淨損益排序"),
    ModelPublicIdentity("MR-13DA", "MR-0010", "Breakout Full/P17 獲利機率"),
    ModelPublicIdentity("MR-13DB", "MR-0011", "Daily Full/P20 淨損益排序"),
    ModelPublicIdentity("MR-13DC", "MR-0012", "Daily Full/P20 獲利機率"),
    ModelPublicIdentity("MR-13DH", "MR-0013", "Daily Min/P21 淨損益排序"),
    ModelPublicIdentity("MR-13DI", "MR-0014", "Daily Min/P21 獲利機率"),
    ModelPublicIdentity("MR-13DJ", "MR-0015", "Daily Min/P21 損益加權決策"),
    ModelPublicIdentity("MR-13DL", "MR-0016", "R40 正報酬機率"),
))

_BY_PUBLIC_ID = MappingProxyType({entry.public_id: entry for entry in MODEL_PUBLIC_IDENTITIES})
_BY_CANONICAL_ID = MappingProxyType({
    entry.canonical_research_id: entry for entry in MODEL_PUBLIC_IDENTITIES
})


def lookup_model_public_identity(reference: str) -> ModelPublicIdentity | None:
    """Look up naming metadata, without granting execution eligibility."""
    key = str(reference).strip()
    return _BY_PUBLIC_ID.get(key) or _BY_CANONICAL_ID.get(key)


def format_model_public_identity(reference: str) -> str:
    """Render a known model; preserve generic labels and historical IDs.

    This is not a validator. Machine IDs and source manifests must be validated
    by their canonical owner before a renderer calls this pure text projection.
    """
    text = str(reference)
    identity = lookup_model_public_identity(text)
    if identity is None:
        return text
    return f"{identity.public_id}｜{identity.display_name}"


def resolve_model_reference(reference: str) -> ContinuousRankerResearchSpec:
    """Resolve an exact public/canonical ID or existing profile to its owner.

    Historical allocation is not an executable spec. Unknown, withdrawn and
    ambiguous references cannot select a default model or resurrect a profile.
    Authorization remains the responsibility of the existing workflow owner.
    """
    from core.breakout_quality_registry import (
        SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES,
        get_continuous_ranker_research_spec,
    )

    key = str(reference).strip()
    alias = _BY_PUBLIC_ID.get(key)
    specs = tuple(get_continuous_ranker_research_spec(profile)
                  for profile in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES)
    if alias is not None and not any(
        spec.model_research_id == alias.canonical_research_id for spec in specs
    ):
        raise ValueError(f"公開模型編號沒有現行研究實作: {key}")
    matches = [spec for spec in specs if (
        spec.profile_name == key.lower()
        or spec.model_research_id == key
        or (alias is not None and spec.model_research_id == alias.canonical_research_id)
    )]
    if len(matches) > 1:
        raise ValueError(f"模型編號對應不唯一: {key}")
    if matches:
        return matches[0]
    # Preserve the canonical owner's exact unknown-profile error; no fallback.
    return get_continuous_ranker_research_spec(key)


def model_profile_from_reference(reference: str) -> str:
    """Input adapter returning the existing canonical profile string."""
    return resolve_model_reference(reference).profile_name


def normalize_model_reference_arguments(arguments: Iterable[str]) -> list[str]:
    """Translate model-ID option values at the formal application boundary.

    Existing profile-only and non-model arguments retain their exact bytes.
    Low-level producers therefore never receive public aliases or depend on
    this presentation adapter. Parsing and execution remain with their owners.
    """
    args = list(arguments)
    flags = {"--experiment-profile", "--reference-experiment-profile"}
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            break
        option, separator, value = token.partition("=")
        if option in flags:
            if not separator and index + 1 < len(args):
                value = args[index + 1]
            if value.strip().lower().startswith("mr-"):
                profile = model_profile_from_reference(value)
                if separator:
                    args[index] = f"{option}={profile}"
                else:
                    args[index + 1] = profile
            if not separator:
                index += 1
        index += 1
    return args


def model_public_identity_contract_payload() -> dict[str, object]:
    """Presentation-only evidence; never include this in FIT/Replay identity."""
    return {
        "format": "public_id｜display_name",
        "unknown_display": "preserve_original_text",
        "identities": [
            {"canonical_research_id": entry.canonical_research_id,
             "public_id": entry.public_id, "display_name": entry.display_name}
            for entry in MODEL_PUBLIC_IDENTITIES
        ],
    }
