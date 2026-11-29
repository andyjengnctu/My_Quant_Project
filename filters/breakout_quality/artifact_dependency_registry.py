"""Canonical breakout-quality artifact dependency and readiness registry.

This module owns the reusable model-upstream truth chain used by model research,
Strategy Compare and Multiple-seed robustness.  It intentionally does not train models
or create scientific artifacts; callers decide which work type is allowed to produce a
missing node.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.file_integrity import file_content_signature
from core.research_policy import get_research_artifact_preparation_policy
from core.breakout_quality_runtime import (
    CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY,
    CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE,
)
from core.breakout_quality_runtime_resolver import (
    get_continuous_ranker_execution_recipe,
)
from core.breakout_quality_registry import (
    get_breakout_quality_experiment_profile,
)
from core.console_report import project_relative_display_path
from core.research_orchestration import (
    ResearchArtifactAction,
    ResearchArtifactPlan,
    resolve_research_artifact_action,
)
from filters.breakout_quality.continuous_target import (
    TARGET_MANIFEST_FILENAME,
    TARGET_RAW_FILENAME,
    TARGET_VALID_MASK_FILENAME,
    TARGET_FAVORABLE_RETURN_FILENAME,
    TARGET_ADVERSE_RETURN_FILENAME,
    TARGET_OPPORTUNITY_BAR_FILENAME,
    TARGET_RISK_BREACH_BAR_FILENAME,
    load_validated_continuous_target_manifest,
    resolve_continuous_target_dir,
)
from filters.breakout_quality.dataset_readiness import collect_dataset_readiness
from filters.breakout_quality.dataset_store import resolve_dataset_paths
from filters.breakout_quality.models.architectures import get_architecture_descriptor
from filters.breakout_quality.paths import resolve_filter_output_dir
from core.market_data_storage_contract import MARKET_DATA_BOOTSTRAP_RELATIVE_ROOT
from filters.breakout_quality.trade_count_capture_preflight import preflight_trade_count_capture_evidence
from filters.breakout_quality.predicted_context_artifact import (
    get_predicted_context_artifact_spec,
    load_validated_predicted_context,
    maybe_predicted_context_artifact_spec,
    predicted_context_artifact_specs,
    resolve_predicted_context_dir,
)

ARTIFACT_DATASET_CORE = "dataset_core"
ARTIFACT_CONTINUOUS_TARGET = "continuous_target"
ARTIFACT_TRADE_COUNT_SOURCE = "trade_count_input_source"
ARTIFACT_PREDICTED_UPSIDE_CONTEXT = get_predicted_context_artifact_spec(
    CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_UPSIDE
).artifact_type
ARTIFACT_PREDICTED_SAFETY_CONTEXT = get_predicted_context_artifact_spec(
    CONTINUOUS_RANKER_CONTEXT_SOURCE_PREDICTED_SAFETY
).artifact_type
ARTIFACT_MODEL_CHECKPOINT = "model_checkpoint"
ARTIFACT_FORWARD_SCORE = "forward_score"
ARTIFACT_SELECTION_PIT_SCORE = "selection_pit_score"
ARTIFACT_SELECTION_PIT_AUDIT = "selection_pit_audit"

PRODUCER_MODEL_TRAINING = "model_training"
PRODUCER_EXISTING_ARTIFACT = "existing_artifact"
PRODUCER_STRATEGY_COMPARE_DETERMINISTIC = "strategy_compare_deterministic_rebuild"
PRODUCER_STRATEGY_COMPARE_CHECKPOINT = "strategy_compare_checkpoint_rebuild"


@dataclass(frozen=True)
class ArtifactDependencySpec:
    artifact_type: str
    dependencies: tuple[str, ...]
    producer_work_type: str


ARTIFACT_DEPENDENCY_REGISTRY: dict[str, ArtifactDependencySpec] = {
    ARTIFACT_DATASET_CORE: ArtifactDependencySpec(
        artifact_type=ARTIFACT_DATASET_CORE,
        dependencies=(),
        producer_work_type=PRODUCER_MODEL_TRAINING,
    ),
    ARTIFACT_TRADE_COUNT_SOURCE: ArtifactDependencySpec(
        artifact_type=ARTIFACT_TRADE_COUNT_SOURCE,
        dependencies=(),
        producer_work_type=PRODUCER_EXISTING_ARTIFACT,
    ),
    ARTIFACT_CONTINUOUS_TARGET: ArtifactDependencySpec(
        artifact_type=ARTIFACT_CONTINUOUS_TARGET,
        dependencies=(ARTIFACT_DATASET_CORE,),
        producer_work_type=PRODUCER_MODEL_TRAINING,
    ),
    ARTIFACT_MODEL_CHECKPOINT: ArtifactDependencySpec(
        artifact_type=ARTIFACT_MODEL_CHECKPOINT,
        dependencies=(ARTIFACT_DATASET_CORE, ARTIFACT_CONTINUOUS_TARGET, ARTIFACT_TRADE_COUNT_SOURCE),
        producer_work_type=PRODUCER_MODEL_TRAINING,
    ),
    ARTIFACT_FORWARD_SCORE: ArtifactDependencySpec(
        artifact_type=ARTIFACT_FORWARD_SCORE,
        dependencies=(ARTIFACT_MODEL_CHECKPOINT,),
        producer_work_type=PRODUCER_STRATEGY_COMPARE_DETERMINISTIC,
    ),
    ARTIFACT_SELECTION_PIT_SCORE: ArtifactDependencySpec(
        artifact_type=ARTIFACT_SELECTION_PIT_SCORE,
        dependencies=(ARTIFACT_DATASET_CORE, ARTIFACT_CONTINUOUS_TARGET, ARTIFACT_TRADE_COUNT_SOURCE),
        producer_work_type=PRODUCER_STRATEGY_COMPARE_CHECKPOINT,
    ),
    ARTIFACT_SELECTION_PIT_AUDIT: ArtifactDependencySpec(
        artifact_type=ARTIFACT_SELECTION_PIT_AUDIT,
        dependencies=(ARTIFACT_SELECTION_PIT_SCORE,),
        producer_work_type=PRODUCER_STRATEGY_COMPARE_CHECKPOINT,
    ),
}
ARTIFACT_DEPENDENCY_REGISTRY.update(
    {
        spec.artifact_type: ArtifactDependencySpec(
            artifact_type=spec.artifact_type,
            dependencies=(ARTIFACT_DATASET_CORE,),
            producer_work_type=PRODUCER_MODEL_TRAINING,
        )
        for spec in predicted_context_artifact_specs()
    }
)


@dataclass(frozen=True)
class ArtifactReadiness:
    artifact_type: str
    ready: bool
    status: str
    path: Path
    dependencies: tuple[str, ...]
    producer_work_type: str
    description: str

    def as_dict(self, *, project_root: str | Path) -> dict[str, Any]:
        root = Path(project_root).resolve()
        return {
            "artifact_type": self.artifact_type,
            "ready": bool(self.ready),
            "status": self.status,
            "path": project_relative_display_path(self.path, project_root=root),
            "dependencies": list(self.dependencies),
            "producer_work_type": self.producer_work_type,
            "description": self.description,
        }



def required_upstream_artifact_types(experiment_profile: str) -> tuple[str, ...]:
    """Return persistent upstream truth nodes required by the profile.

    Daily-universal rankers derive their fixed target lazily from canonical OHLCV and
    therefore do not require a persistent event-group Continuous Target artifact.
    """

    recipe = get_continuous_ranker_execution_recipe(str(experiment_profile))
    required = [ARTIFACT_DATASET_CORE]
    if bool(recipe.dependency_spec.requires_continuous_target_artifact):
        required.append(ARTIFACT_CONTINUOUS_TARGET)
    context_spec = maybe_predicted_context_artifact_spec(
        str(recipe.dependency_spec.context_source)
    )
    if context_spec is not None:
        required.append(context_spec.artifact_type)
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    if (
        profile.model_architecture is not None
        and get_architecture_descriptor(profile.model_architecture).has_capability("lagged_trade_count_input")
    ):
        required.append(ARTIFACT_TRADE_COUNT_SOURCE)
    return tuple(required)


@lru_cache(maxsize=128)
def _model_upstream_publication_paths(
    project_root: str,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
) -> tuple[Path, ...]:
    """Resolve canonical upstream publication boundaries, not a second readiness rule."""
    root = Path(project_root).resolve()
    dataset_paths = resolve_dataset_paths(resolve_filter_output_dir(root, filter_id))
    paths = [dataset_paths.summary, *dataset_paths.artifact_paths().values()]
    from filters.breakout_quality.models.spec import get_model_spec
    if bool(get_model_spec(model_architecture).requires_market_set):
        paths.extend(dataset_paths.market_set_artifact_paths().values())
    required = required_upstream_artifact_types(experiment_profile)
    if ARTIFACT_CONTINUOUS_TARGET in required:
        profile = get_breakout_quality_experiment_profile(experiment_profile)
        target_dir = resolve_continuous_target_dir(
            root, filter_id, target_id=str(profile.continuous_target_id)
        )
        paths.extend(target_dir / filename for filename in (
            TARGET_MANIFEST_FILENAME,
            TARGET_RAW_FILENAME,
            TARGET_VALID_MASK_FILENAME,
            TARGET_FAVORABLE_RETURN_FILENAME,
            TARGET_ADVERSE_RETURN_FILENAME,
            TARGET_OPPORTUNITY_BAR_FILENAME,
            TARGET_RISK_BREACH_BAR_FILENAME,
        ))
    context = maybe_predicted_context_artifact_spec(
        get_continuous_ranker_execution_recipe(experiment_profile).context_policy.source
    )
    if context is not None:
        context_dir = resolve_predicted_context_dir(
            context.source, root, filter_id=filter_id,
            model_architecture=model_architecture,
            experiment_profile=experiment_profile,
        )
        paths.extend((context_dir / context.manifest_filename, context_dir / context.filename))
    return tuple(path.resolve() for path in paths)


@lru_cache(maxsize=128)
def _linked_target_manifest_for_revision(
    manifest_path: str, revision: tuple,
) -> Path | None:
    """Resolve a published derived Target's source manifest without new lineage rules.

    Parse only after a freshly observed content signature changes.
    The original Target validator still owns all source SHA and dataset checks.
    """
    if revision == ("missing",):
        return None
    path = Path(manifest_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        payload = None  # The canonical Target validator rejects malformed manifests.
    if file_content_signature(path) != revision:
        raise RuntimeError("Continuous Target manifest changed during upstream version check")
    if not isinstance(payload, dict):
        return None
    source = payload.get("source_target")
    if not isinstance(source, dict):
        return None
    source_id = str(source.get("target_id") or "").strip()
    if not source_id:
        return None
    # A target identity must name a direct sibling target, never a filesystem path.
    if source_id in {".", ".."} or "/" in source_id or "\\" in source_id:
        raise ValueError("Continuous Target source_target.target_id is not a direct target ID")
    return (path.parent.parent / source_id / TARGET_MANIFEST_FILENAME).resolve()


def model_upstream_publication_signature(
    project_root: str | Path,
    *,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
) -> tuple:
    """Current content signatures for cached consumers of canonical upstream truth.

    Include the published physical Dataset/Target/context artifacts as well as
    their manifests: out-of-band byte changes must also invalidate PIT caches.
    A changed Dataset/Target/context publication forces the consumer to re-run
    ``collect_model_upstream_readiness`` and its existing source-provenance gates.
    Fresh byte hashes authorize cache hits; no scientific identity is changed.
    """
    paths = _model_upstream_publication_paths(
        str(Path(project_root).resolve()), str(filter_id),
        str(model_architecture), str(experiment_profile),
    )
    revisions = [file_content_signature(path) for path in paths]
    linked_revisions = []
    for path, revision in zip(paths, revisions):
        if (path.name != TARGET_MANIFEST_FILENAME
                or path.parent.parent.name != "continuous_targets"):
            continue
        source_manifest = _linked_target_manifest_for_revision(str(path), revision)
        if source_manifest is not None:
            # A derived Target is validated against its source Target manifest;
            # changing that manifest must invalidate cached PIT legality as well.
            linked_revisions.append(file_content_signature(source_manifest))
    return tuple(revisions + linked_revisions)


def dependency_types_for(
    artifact_type: str,
    *,
    experiment_profile: str,
) -> tuple[str, ...]:
    spec = ARTIFACT_DEPENDENCY_REGISTRY.get(str(artifact_type))
    if spec is None:
        raise KeyError(f"未註冊的breakout-quality artifact type: {artifact_type}")
    required_upstream = set(required_upstream_artifact_types(experiment_profile))
    return tuple(
        dependency
        for dependency in spec.dependencies
        if dependency not in (ARTIFACT_CONTINUOUS_TARGET, ARTIFACT_TRADE_COUNT_SOURCE)
        or dependency in required_upstream
    )


def collect_model_upstream_readiness(
    project_root: str | Path,
    *,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    dataset: str,
    max_tickers: int = 0,
) -> tuple[ArtifactReadiness, ...]:
    """Validate canonical Dataset/Target truth with one shared implementation."""

    root = Path(project_root).resolve()
    profile = get_breakout_quality_experiment_profile(str(experiment_profile))
    recipe = get_continuous_ranker_execution_recipe(str(experiment_profile))
    dataset_readiness = collect_dataset_readiness(
        root,
        filter_id=str(filter_id),
        dataset=str(dataset),
        max_tickers=int(max_tickers),
        model_architecture=str(model_architecture),
    )
    dataset_ready = bool(dataset_readiness.ready)
    dataset_status = (
        "READY"
        if dataset_ready
        else f"DATASET_{str(dataset_readiness.refresh_mode).upper()}_REQUIRED"
    )
    dataset_description = (
        "重用canonical Dataset truth"
        if dataset_ready
        else "canonical Dataset需更新：" + "；".join(dataset_readiness.reasons)
    )
    rows: list[ArtifactReadiness] = [
        ArtifactReadiness(
            artifact_type=ARTIFACT_DATASET_CORE,
            ready=dataset_ready,
            status=dataset_status,
            path=dataset_readiness.summary_path,
            dependencies=(),
            producer_work_type=(
                PRODUCER_EXISTING_ARTIFACT if dataset_ready else PRODUCER_MODEL_TRAINING
            ),
            description=dataset_description,
        )
    ]

    if bool(recipe.dependency_spec.requires_continuous_target_artifact):
        target_id = str(profile.continuous_target_id or "")
        target_manifest = (
            resolve_continuous_target_dir(root, str(filter_id), target_id=target_id)
            / TARGET_MANIFEST_FILENAME
        )
        target_error: Exception | None = None
        target_ready = False
        if dataset_ready and dataset_readiness.summary is not None:
            try:
                load_validated_continuous_target_manifest(
                    root,
                    str(filter_id),
                    target_id=target_id,
                    expected_dataset_policy=dataset_readiness.summary.get("policy"),
                    expected_dataset_artifacts=dataset_readiness.summary.get("dataset_artifacts"),
                )
                target_ready = True
            except (OSError, ValueError, KeyError, TypeError) as exc:
                target_error = exc
        target_status = "READY" if target_ready else "CONTINUOUS_TARGET_MISSING_OR_INVALID"
        if target_ready:
            target_description = "重用canonical Continuous Target truth"
        elif not dataset_ready:
            target_description = "canonical Dataset未就緒，Continuous Target不可驗證／建立"
        elif target_error is not None:
            target_description = (
                "缺少或無效的canonical Continuous Target："
                f"{type(target_error).__name__}: {target_error}"
            )
        else:
            target_description = "缺少或無效的canonical Continuous Target"
        rows.append(
            ArtifactReadiness(
                artifact_type=ARTIFACT_CONTINUOUS_TARGET,
                ready=target_ready,
                status=target_status,
                path=target_manifest,
                dependencies=(ARTIFACT_DATASET_CORE,),
                producer_work_type=(
                    PRODUCER_EXISTING_ARTIFACT
                    if target_ready
                    else PRODUCER_MODEL_TRAINING
                ),
                description=target_description,
            )
        )
    def append_context_readiness(context_spec) -> None:
        context_dir = resolve_predicted_context_dir(
            context_spec.source,
            root,
            filter_id=str(filter_id),
            model_architecture=str(model_architecture),
            experiment_profile=str(experiment_profile),
        )
        context_manifest = context_dir / context_spec.manifest_filename
        context_ready = False
        context_error: Exception | None = None
        if dataset_ready:
            try:
                load_validated_predicted_context(
                    context_spec.source,
                    root,
                    filter_id=str(filter_id),
                    model_architecture=str(model_architecture),
                    experiment_profile=str(experiment_profile),
                    expected_dataset_policy=(dataset_readiness.summary or {}).get("policy"),
                    expected_dataset_artifacts=(dataset_readiness.summary or {}).get("dataset_artifacts"),
                )
                context_ready = True
            except (OSError, ValueError, KeyError, TypeError) as exc:
                context_error = exc
        ready_description = context_spec.ready_description
        invalid_description_prefix = context_spec.invalid_description_prefix
        dataset_not_ready_description = context_spec.dataset_not_ready_description
        rows.append(
            ArtifactReadiness(
                artifact_type=context_spec.artifact_type,
                ready=context_ready,
                status=("READY" if context_ready else context_spec.invalid_status),
                path=context_manifest,
                dependencies=(ARTIFACT_DATASET_CORE,),
                producer_work_type=(
                    PRODUCER_EXISTING_ARTIFACT if context_ready else PRODUCER_MODEL_TRAINING
                ),
                description=(
                    ready_description
                    if context_ready
                    else dataset_not_ready_description
                    if not dataset_ready
                    else invalid_description_prefix
                    + (
                        f"{type(context_error).__name__}: {context_error}"
                        if context_error
                        else "unknown"
                    )
                ),
            )
        )

    context_spec = maybe_predicted_context_artifact_spec(recipe.context_policy.source)
    if context_spec is not None:
        append_context_readiness(context_spec)

    if get_architecture_descriptor(model_architecture).has_capability("lagged_trade_count_input"):
        # Non-rebuildable source contract. Missing historical evidence must be
        # BLOCKED *before* constructing the 40-bar index or starting any fit.
        source_error = None
        try:
            evidence = preflight_trade_count_capture_evidence(root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            source_error = exc
        source_ready = source_error is None
        rows.append(
            ArtifactReadiness(
                artifact_type=ARTIFACT_TRADE_COUNT_SOURCE,
                ready=source_ready,
                status="CAPTURE_TIME_PREFLIGHT_PASS" if source_ready else "PIT_SOURCE_BLOCKED",
                path=root / MARKET_DATA_BOOTSTRAP_RELATIVE_ROOT,
                dependencies=(),
                producer_work_type=PRODUCER_EXISTING_ARTIFACT,
                description=(
                    "歷史成交筆數capture日期預檢通過；實際讀取仍須驗證ledger／parquet SHA與逐筆可用時點"
                    if source_ready
                    else f"成交筆數PIT來源無法自動補建：{type(source_error).__name__}: {source_error}"
                ),
            )
        )

    return tuple(rows)


def collect_model_upstream_preparation_plan(
    project_root: str | Path,
    *,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    dataset: str,
    max_tickers: int = 0,
) -> ResearchArtifactPlan:
    """Return the canonical deterministic Dataset/Target dependency plan.

    Missing, stale, corrupt, schema-mismatched, relabel-required and partially existing
    artifacts are all represented as BUILD/REBUILD work owned by model training.  A
    downstream consumer never needs to special-case cold-start versus stale states.
    """

    root = Path(project_root).resolve()
    readiness = collect_model_upstream_readiness(
        root,
        filter_id=str(filter_id),
        model_architecture=str(model_architecture),
        experiment_profile=str(experiment_profile),
        dataset=str(dataset),
        max_tickers=int(max_tickers),
    )
    actions: list[ResearchArtifactAction] = []
    priority = {ARTIFACT_DATASET_CORE: 10, ARTIFACT_CONTINUOUS_TARGET: 20}
    builder = {
        ARTIFACT_DATASET_CORE: "breakout_quality_dataset",
        ARTIFACT_CONTINUOUS_TARGET: "breakout_quality_continuous_target",
    }
    for context_spec in predicted_context_artifact_specs():
        priority[context_spec.artifact_type] = 30
        builder[context_spec.artifact_type] = context_spec.builder_type
    policy = get_research_artifact_preparation_policy()
    for item in readiness:
        configured_builder = builder.get(item.artifact_type)
        action = resolve_research_artifact_action(
            ready=bool(item.ready),
            artifact_exists=item.path.exists(),
            has_builder=configured_builder is not None,
            auto_prepare=bool(policy.auto_prepare),
            reuse_ready_artifacts=bool(policy.reuse_ready_artifacts),
            rebuild_stale_artifacts=bool(policy.rebuild_stale_artifacts),
            resume_partial_artifacts=bool(policy.resume_partial_artifacts),
            resumable=False,
        )
        builder_type = None if action in {"REUSE", "BLOCKED"} else configured_builder
        producer = (
            PRODUCER_EXISTING_ARTIFACT
            if action == "REUSE"
            else item.producer_work_type
        )
        actions.append(
            ResearchArtifactAction(
                action_id=f"model-upstream:{item.artifact_type}",
                artifact_key=f"model-upstream:{item.artifact_type}",
                action=action,
                builder_type=builder_type,
                description=item.description,
                path=project_relative_display_path(item.path, project_root=root),
                dependencies=tuple(
                    f"model-upstream:{dependency}" for dependency in item.dependencies
                ),
                producer_work_type=producer,
                execution_priority=int(priority.get(item.artifact_type, 100)),
            )
        )
    return ResearchArtifactPlan.from_actions(actions)


def model_upstream_prerequisite_blockers(
    project_root: str | Path,
    *,
    filter_id: str,
    model_architecture: str,
    experiment_profile: str,
    dataset: str,
    max_tickers: int = 0,
) -> tuple[str, ...]:
    """Return user-facing blockers from the shared upstream readiness snapshot."""

    root = Path(project_root).resolve()
    blockers: list[str] = []
    for item in collect_model_upstream_readiness(
        root,
        filter_id=str(filter_id),
        model_architecture=str(model_architecture),
        experiment_profile=str(experiment_profile),
        dataset=str(dataset),
        max_tickers=int(max_tickers),
    ):
        if item.ready:
            continue
        display_path = project_relative_display_path(item.path, project_root=root)
        blockers.append(f"{item.description}: {display_path}")
    return tuple(blockers)


__all__ = [
    "ARTIFACT_CONTINUOUS_TARGET",
    "ARTIFACT_DATASET_CORE",
    "ARTIFACT_TRADE_COUNT_SOURCE",
    "ARTIFACT_DEPENDENCY_REGISTRY",
    "ARTIFACT_FORWARD_SCORE",
    "ARTIFACT_MODEL_CHECKPOINT",
    "ARTIFACT_SELECTION_PIT_AUDIT",
    "ARTIFACT_SELECTION_PIT_SCORE",
    "ArtifactDependencySpec",
    "ArtifactReadiness",
    "PRODUCER_EXISTING_ARTIFACT",
    "PRODUCER_MODEL_TRAINING",
    "PRODUCER_STRATEGY_COMPARE_CHECKPOINT",
    "PRODUCER_STRATEGY_COMPARE_DETERMINISTIC",
    "collect_model_upstream_readiness",
    "collect_model_upstream_preparation_plan",
    "dependency_types_for",
    "model_upstream_publication_signature",
    "model_upstream_prerequisite_blockers",
    "required_upstream_artifact_types",
]
