"""Shared-capacity supervision for the frozen v3 production P0 stage.

Required-model workers run in parallel when capacity permits.  The optional
Qwen lane is attempted only after both required workers are terminal and can
remain queued without blocking the required panel or canonical evidence merge.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, cast

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_hf import model_slug
from promptcontrollab.prompt_control_pilot_runtime import (
    acquire_shared_gpu_leases,
    host_is_ready,
    system_gpu_snapshot,
    system_host_capacity,
    to_shared_gpu_reading,
)
from promptcontrollab.prompt_control_production_analysis_executor import (
    ProductionAnalysisWorkerResult,
)
from promptcontrollab.prompt_control_production_data import (
    build_production_manifest,
    load_production_source_rows,
)
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionP0WorkerResult,
)
from promptcontrollab.prompt_control_production_repair_executor import (
    ProductionRepairWorkerResult,
)
from promptcontrollab.prompt_control_production_training import (
    ProductionTrainingWorkerResult,
)
from promptcontrollab.prompt_control_schema import (
    PROMPT_CONTROL_SPEC_V3,
    V3_CONDITIONAL_MODEL_IDS,
    V3_REQUIRED_MODEL_IDS,
)
from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

ProductionFailureKind = Literal["none", "resource", "environment", "evidence"]
ProductionWorkerStage = Literal[
    "P0",
    "TRAINING",
    "ANALYSIS",
    "REPAIR",
    "CONFIRMATION_TRAINING",
    "CONFIRMATION_REPAIR",
]
_RETRYABLE = frozenset({"resource", "environment"})
_MODEL_ENVIRONMENT_NAMES = {
    V3_REQUIRED_MODEL_IDS[0]: "granite",
    V3_REQUIRED_MODEL_IDS[1]: "ministral",
    V3_CONDITIONAL_MODEL_IDS[0]: "qwen35",
}


class ProductionSupervisorSpec(Protocol):
    @property
    def schema(self) -> str: ...

    @property
    def execution_mode(self) -> str: ...

    @property
    def experiment_id(self) -> str: ...

    @property
    def evidence_dir(self) -> Path | None: ...

    @property
    def protocol_groups(self) -> Mapping[str, JsonDict]: ...

    def protocol_dict(self) -> JsonDict: ...


class ProductionSupervisorLease(Protocol):
    gpu_index: int
    admission: Any
    memory_cap_mib: int

    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ProductionWorkerOutcome:
    model_id: str
    lifecycle_status: Literal["COMPLETE", "PREEMPTED", "FAILED"]
    scientific_status: Literal["INVALID", "INCONCLUSIVE"]
    failure_kind: ProductionFailureKind
    reason: str
    attempts_consumed: int = 0

    def __post_init__(self) -> None:
        if self.model_id not in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
            raise ValueError("production worker model is outside the frozen panel")
        if self.lifecycle_status not in {"COMPLETE", "PREEMPTED", "FAILED"}:
            raise ValueError("production worker lifecycle is invalid")
        if self.scientific_status not in {"INVALID", "INCONCLUSIVE"}:
            raise ValueError("production worker scientific status is invalid")
        if self.failure_kind not in {"none", "resource", "environment", "evidence"}:
            raise ValueError("production worker failure kind is invalid")
        if not self.reason.strip():
            raise ValueError("production worker reason must be non-empty")
        if self.attempts_consumed not in {0, 1, 2}:
            raise ValueError("production worker attempts consumed must be 0, 1, or 2")
        if self.lifecycle_status == "COMPLETE" and self.failure_kind != "none":
            raise ValueError("complete production worker cannot carry a failure kind")
        if self.lifecycle_status == "PREEMPTED" and self.failure_kind != "resource":
            raise ValueError("production preemption is reserved for shared resource pressure")

    @classmethod
    def complete(
        cls,
        model_id: str,
        *,
        scientific_status: Literal["INVALID", "INCONCLUSIVE"] = "INCONCLUSIVE",
        reason: str = "p0_complete",
        attempts_consumed: int = 1,
    ) -> ProductionWorkerOutcome:
        return cls(
            model_id,
            "COMPLETE",
            scientific_status,
            "none",
            reason,
            attempts_consumed,
        )

    @classmethod
    def preempted(cls, model_id: str, reason: str) -> ProductionWorkerOutcome:
        return cls(model_id, "PREEMPTED", "INCONCLUSIVE", "resource", reason)

    @classmethod
    def failed(
        cls,
        model_id: str,
        *,
        failure_kind: ProductionFailureKind,
        scientific_status: Literal["INVALID", "INCONCLUSIVE"],
        reason: str,
        attempts_consumed: int,
    ) -> ProductionWorkerOutcome:
        if failure_kind == "none":
            raise ValueError("failed production worker requires a failure kind")
        return cls(
            model_id,
            "FAILED",
            scientific_status,
            failure_kind,
            reason,
            attempts_consumed,
        )

    @property
    def terminal(self) -> bool:
        return self.lifecycle_status in {"COMPLETE", "FAILED"}


@dataclass(frozen=True, slots=True)
class ProductionWorkerLaunch:
    model_id: str
    gpu_index: int
    evidence_dir: Path
    asset_dir: Path
    spec_path: Path
    out_dir: Path
    python_executable: Path | None = None
    resource_attempt: int = 0
    stage: ProductionWorkerStage = "P0"

    def __post_init__(self) -> None:
        if self.model_id not in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
            raise ValueError("production launch model is outside the frozen panel")
        if isinstance(self.gpu_index, bool) or self.gpu_index < 0:
            raise ValueError("production launch GPU index must be non-negative")
        if self.resource_attempt not in {0, 1}:
            raise ValueError("production resource attempt must be 0 or 1")
        if self.stage not in {
            "P0",
            "TRAINING",
            "ANALYSIS",
            "REPAIR",
            "CONFIRMATION_TRAINING",
            "CONFIRMATION_REPAIR",
        }:
            raise ValueError("production worker stage is invalid")
        for name in ("evidence_dir", "asset_dir", "spec_path", "out_dir"):
            if not cast(Path, getattr(self, name)).is_absolute():
                raise ValueError(f"production launch {name} must be absolute")
        if self.python_executable is not None and not self.python_executable.is_absolute():
            raise ValueError("production launch python executable must be absolute")

    @property
    def environment(self) -> dict[str, str]:
        return {
            "CUDA_VISIBLE_DEVICES": str(self.gpu_index),
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PCL_PRODUCTION_ASSET_DIR": str(self.asset_dir),
            "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
            "PCL_PRODUCTION_EVIDENCE_DIR": str(self.evidence_dir),
            "PCL_PRODUCTION_GPU_INDEX": str(self.gpu_index),
            "PCL_PRODUCTION_WORKER_MODEL_ID": self.model_id,
        }


@dataclass(frozen=True)
class ProductionSupervisorDependencies:
    prepare_assets: Callable[[], None]
    acquire_leases: Callable[[int, tuple[int, ...]], Sequence[ProductionSupervisorLease]]
    inspect_worker: Callable[[str], ProductionWorkerOutcome | None]
    run_worker: Callable[[ProductionWorkerLaunch], ProductionWorkerOutcome]
    merge_worker_evidence: Callable[
        [dict[str, ProductionWorkerOutcome | None]], Mapping[str, object]
    ]


@dataclass(frozen=True)
class ProductionTrainingSupervisorDependencies:
    acquire_leases: Callable[[int, tuple[int, ...]], Sequence[ProductionSupervisorLease]]
    inspect_worker: Callable[[str], ProductionWorkerOutcome | None]
    run_worker: Callable[[ProductionWorkerLaunch], ProductionWorkerOutcome]
    merge_worker_evidence: Callable[
        [dict[str, ProductionWorkerOutcome | None]], Mapping[str, object]
    ]


@dataclass(frozen=True)
class ProductionAnalysisSupervisorDependencies:
    acquire_leases: Callable[[int, tuple[int, ...]], Sequence[ProductionSupervisorLease]]
    inspect_worker: Callable[[str], ProductionWorkerOutcome | None]
    run_worker: Callable[[ProductionWorkerLaunch], ProductionWorkerOutcome]
    merge_worker_evidence: Callable[
        [dict[str, ProductionWorkerOutcome | None]], Mapping[str, object]
    ]


@dataclass(frozen=True)
class ProductionRepairSupervisorDependencies:
    acquire_leases: Callable[[int, tuple[int, ...]], Sequence[ProductionSupervisorLease]]
    inspect_worker: Callable[[str], ProductionWorkerOutcome | None]
    run_worker: Callable[[ProductionWorkerLaunch], ProductionWorkerOutcome]
    merge_worker_evidence: Callable[
        [dict[str, ProductionWorkerOutcome | None]], Mapping[str, object]
    ]


ProductionConfirmationTrainingSupervisorDependencies = ProductionTrainingSupervisorDependencies
ProductionConfirmationRepairSupervisorDependencies = ProductionRepairSupervisorDependencies


@dataclass(frozen=True, slots=True)
class ProductionWorkerContext:
    model_id: str
    gpu_index: int
    evidence_dir: Path
    asset_dir: Path


@dataclass(frozen=True, slots=True)
class ProductionSupervisorResult:
    required_terminal: bool
    conditional_terminal: bool
    lifecycle_status: Literal["QUEUED", "RUNNING", "PREEMPTED", "COMPLETE"]
    scientific_status: Literal["INVALID", "INCONCLUSIVE"]
    conditional_status: str
    reason: str


def resolve_production_worker_context(
    spec: ProductionSupervisorSpec,
) -> ProductionWorkerContext | None:
    """Resolve a complete supervisor-owned worker environment or reject it."""

    names = (
        "PCL_PRODUCTION_WORKER_MODEL_ID",
        "PCL_PRODUCTION_GPU_INDEX",
        "PCL_PRODUCTION_EVIDENCE_DIR",
        "PCL_PRODUCTION_ASSET_DIR",
        "PCL_PRODUCTION_DEFER_OUTPUTS",
    )
    values = {name: os.environ.get(name) for name in names}
    present = {name for name, value in values.items() if value is not None}
    if not present:
        return None
    if present != set(names):
        raise ValueError("production internal worker environment is incomplete")
    model_id = cast(str, values["PCL_PRODUCTION_WORKER_MODEL_ID"])
    if model_id not in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
        raise ValueError("production internal worker model is outside the frozen panel")
    raw_gpu = cast(str, values["PCL_PRODUCTION_GPU_INDEX"])
    if not raw_gpu.isdigit():
        raise ValueError("production internal worker GPU index is invalid")
    if values["PCL_PRODUCTION_DEFER_OUTPUTS"] != "1":
        raise ValueError("production internal worker must defer public outputs")
    if spec.evidence_dir is None:
        raise ValueError("production internal worker requires canonical evidence_dir")
    expected_evidence = (
        spec.evidence_dir.resolve(strict=False) / "model_shards" / model_slug(model_id)
    ).resolve(strict=False)
    evidence_dir = Path(cast(str, values["PCL_PRODUCTION_EVIDENCE_DIR"])).resolve(strict=False)
    expected_assets = (spec.evidence_dir.resolve(strict=False).parent / "assets").resolve(
        strict=False
    )
    asset_dir = Path(cast(str, values["PCL_PRODUCTION_ASSET_DIR"])).resolve(strict=False)
    if evidence_dir != expected_evidence or asset_dir != expected_assets:
        raise ValueError("production internal worker paths do not match deterministic layout")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != raw_gpu:
        raise ValueError("production internal worker CUDA visibility does not match assignment")
    return ProductionWorkerContext(
        model_id=model_id,
        gpu_index=int(raw_gpu),
        evidence_dir=evidence_dir,
        asset_dir=asset_dir,
    )


def run_production_p0_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Run required P0 workers, then opportunistically attempt conditional Qwen."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("production supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    worker_root = canonical_root / "model_shards"
    asset_root = canonical_root.parent / "assets"
    deps = dependencies or build_default_production_supervisor_dependencies(
        spec,
        spec_path=spec_path.resolve(strict=False),
        out_dir=out_dir.resolve(strict=False),
    )
    deps.prepare_assets()

    outcomes: dict[str, ProductionWorkerOutcome | None] = {
        model_id: deps.inspect_worker(model_id)
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
    }
    attempts = {
        model_id: (0 if outcome is None else outcome.attempts_consumed)
        for model_id, outcome in outcomes.items()
    }
    pinned: dict[str, int] = {}
    pending = [
        model_id
        for model_id in V3_REQUIRED_MODEL_IDS
        if not _terminal_or_exhausted(outcomes[model_id])
    ]

    while pending:
        selected = pending[:2]
        preferred = tuple(pinned[model_id] for model_id in selected if model_id in pinned)
        try:
            leases = _sorted_leases(
                deps.acquire_leases(len(selected), preferred),
                limit=len(selected),
            )
        except TimeoutError:
            return ProductionSupervisorResult(
                required_terminal=False,
                conditional_terminal=False,
                lifecycle_status="PREEMPTED" if preferred else "QUEUED",
                scientific_status="INCONCLUSIVE",
                conditional_status="QUEUED",
                reason=(
                    "required_p0_waiting_for_bound_gpu"
                    if preferred
                    else "required_p0_waiting_for_shared_capacity"
                ),
            )
        selected = selected[: len(leases)]
        launches = {
            model_id: ProductionWorkerLaunch(
                model_id=model_id,
                gpu_index=lease.gpu_index,
                evidence_dir=(worker_root / model_slug(model_id)).resolve(strict=False),
                asset_dir=asset_root.resolve(strict=False),
                spec_path=spec_path.resolve(strict=False),
                out_dir=out_dir.resolve(strict=False),
                resource_attempt=min(attempts[model_id], 1),
            )
            for model_id, lease in zip(selected, leases, strict=True)
        }
        round_results = _run_round(deps, leases, launches)
        next_pending = pending[len(selected) :]
        for model_id in selected:
            outcome = round_results[model_id]
            outcomes[model_id] = outcome
            attempts[model_id] = max(attempts[model_id], outcome.attempts_consumed)
            retryable_failure = outcome.failure_kind in _RETRYABLE and attempts[model_id] < 2
            if outcome.lifecycle_status == "PREEMPTED" or retryable_failure:
                pinned[model_id] = launches[model_id].gpu_index
                next_pending.append(model_id)
        pending = next_pending

    if not all(_terminal_or_exhausted(outcomes[model]) for model in V3_REQUIRED_MODEL_IDS):
        return ProductionSupervisorResult(
            required_terminal=False,
            conditional_terminal=False,
            lifecycle_status="RUNNING",
            scientific_status="INCONCLUSIVE",
            conditional_status="QUEUED",
            reason="required_p0_in_progress",
        )

    conditional_id = V3_CONDITIONAL_MODEL_IDS[0]
    conditional = outcomes[conditional_id]
    if not _terminal_or_exhausted(conditional):
        preferred = (pinned[conditional_id],) if conditional_id in pinned else ()
        try:
            conditional_leases = _sorted_leases(
                deps.acquire_leases(1, preferred),
                limit=1,
            )
        except TimeoutError:
            conditional_leases = ()
        if conditional_leases:
            lease = conditional_leases[0]
            launch = ProductionWorkerLaunch(
                model_id=conditional_id,
                gpu_index=lease.gpu_index,
                evidence_dir=(worker_root / model_slug(conditional_id)).resolve(strict=False),
                asset_dir=asset_root.resolve(strict=False),
                spec_path=spec_path.resolve(strict=False),
                out_dir=out_dir.resolve(strict=False),
                resource_attempt=min(attempts[conditional_id], 1),
            )
            conditional = _run_round(
                deps,
                conditional_leases,
                {conditional_id: launch},
            )[conditional_id]
            attempts[conditional_id] = max(attempts[conditional_id], conditional.attempts_consumed)
            if conditional.lifecycle_status == "PREEMPTED":
                pinned[conditional_id] = launch.gpu_index
                conditional = None
            elif conditional.failure_kind in _RETRYABLE and attempts[conditional_id] < 2:
                pinned[conditional_id] = launch.gpu_index
                try:
                    retry_leases = _sorted_leases(
                        deps.acquire_leases(1, (launch.gpu_index,)),
                        limit=1,
                    )
                except TimeoutError:
                    conditional = None
                else:
                    retry = replace(launch, resource_attempt=1)
                    conditional = _run_round(
                        deps,
                        retry_leases,
                        {conditional_id: retry},
                    )[conditional_id]
            outcomes[conditional_id] = conditional

    merged = dict(deps.merge_worker_evidence(outcomes))
    lifecycle = str(merged.get("lifecycle_status"))
    scientific = str(merged.get("scientific_status"))
    conditional_status = str(merged.get("conditional_status"))
    reason = str(merged.get("reason"))
    if lifecycle != "COMPLETE" or scientific not in {"INVALID", "INCONCLUSIVE"}:
        raise ValueError("production P0 merge returned an invalid required-panel status")
    if not conditional_status or not reason:
        raise ValueError("production P0 merge omitted conditional status or reason")
    return ProductionSupervisorResult(
        required_terminal=True,
        conditional_terminal=_terminal_or_exhausted(outcomes[conditional_id]),
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], scientific),
        conditional_status=conditional_status,
        reason=reason,
    )


def run_production_training_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionTrainingSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Run required training workers after canonical P0, with optional Qwen separate."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("production training supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    canonical_status = ProductionEvidenceStore.open(canonical_root).read_status()
    if canonical_status.get("phase") not in {
        "P0_REQUIRED_COMPLETE",
        "P0_ALL_COMPLETE",
        "TRAINING_REQUIRED_COMPLETE",
        "TRAINING_ALL_COMPLETE",
    }:
        raise ValueError("production training supervisor requires canonical P0 completion")
    if dependencies is None:
        runtime = _DefaultProductionSupervisorRuntime(
            spec,
            spec_path=spec_path.resolve(strict=False),
            out_dir=out_dir.resolve(strict=False),
        )
        deps = ProductionTrainingSupervisorDependencies(
            acquire_leases=runtime.acquire_leases,
            inspect_worker=runtime.inspect_training_worker,
            run_worker=runtime.run_worker,
            merge_worker_evidence=runtime.merge_training_worker_evidence,
        )
    else:
        deps = dependencies
    outcomes: dict[str, ProductionWorkerOutcome | None] = {
        model_id: deps.inspect_worker(model_id)
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
    }
    result = _run_required_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        asset_root=canonical_root.parent / "assets",
        worker_root=canonical_root / "model_shards",
        outcomes=outcomes,
        acquire_leases=deps.acquire_leases,
        run_worker=deps.run_worker,
        stage="TRAINING",
        waiting_reason="required_training_waiting_for_shared_capacity",
    )
    if result is not None:
        return result
    merged = dict(deps.merge_worker_evidence(outcomes))
    scientific = str(merged.get("scientific_status"))
    conditional_status = str(merged.get("conditional_status"))
    reason = str(merged.get("reason"))
    if merged.get("lifecycle_status") != "COMPLETE" or scientific not in {
        "INVALID",
        "INCONCLUSIVE",
    }:
        raise ValueError("production training merge returned an invalid status")
    return ProductionSupervisorResult(
        required_terminal=True,
        conditional_terminal=_terminal_or_exhausted(outcomes[V3_CONDITIONAL_MODEL_IDS[0]]),
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], scientific),
        conditional_status=conditional_status,
        reason=reason,
    )


def run_production_analysis_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionAnalysisSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Run the two required analysis workers after canonical training completion."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("production analysis supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    canonical_status = ProductionEvidenceStore.open(canonical_root).read_status()
    if canonical_status.get("phase") not in {
        "TRAINING_REQUIRED_COMPLETE",
        "TRAINING_ALL_COMPLETE",
        "ANALYSIS_REQUIRED_COMPLETE",
        "ANALYSIS_ALL_COMPLETE",
    }:
        raise ValueError("production analysis supervisor requires canonical training completion")
    if dependencies is None:
        runtime = _DefaultProductionSupervisorRuntime(
            spec,
            spec_path=spec_path.resolve(strict=False),
            out_dir=out_dir.resolve(strict=False),
        )
        deps = ProductionAnalysisSupervisorDependencies(
            acquire_leases=runtime.acquire_leases,
            inspect_worker=runtime.inspect_analysis_worker,
            run_worker=runtime.run_worker,
            merge_worker_evidence=runtime.merge_analysis_worker_evidence,
        )
    else:
        deps = dependencies
    outcomes: dict[str, ProductionWorkerOutcome | None] = {
        model_id: deps.inspect_worker(model_id)
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
    }
    result = _run_required_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        asset_root=canonical_root.parent / "assets",
        worker_root=canonical_root / "model_shards",
        outcomes=outcomes,
        acquire_leases=deps.acquire_leases,
        run_worker=deps.run_worker,
        stage="ANALYSIS",
        waiting_reason="required_analysis_waiting_for_shared_capacity",
    )
    if result is not None:
        return result
    merged = dict(deps.merge_worker_evidence(outcomes))
    scientific = str(merged.get("scientific_status"))
    conditional_status = str(merged.get("conditional_status"))
    reason = str(merged.get("reason"))
    if merged.get("lifecycle_status") != "COMPLETE" or scientific not in {
        "INVALID",
        "INCONCLUSIVE",
    }:
        raise ValueError("production analysis merge returned an invalid status")
    return ProductionSupervisorResult(
        required_terminal=True,
        conditional_terminal=_terminal_or_exhausted(outcomes[V3_CONDITIONAL_MODEL_IDS[0]]),
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], scientific),
        conditional_status=conditional_status,
        reason=reason,
    )


def run_production_repair_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionRepairSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Run the two required first-stage repair workers after analysis."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("production repair supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    canonical_status = ProductionEvidenceStore.open(canonical_root).read_status()
    if canonical_status.get("phase") not in {
        "ANALYSIS_REQUIRED_COMPLETE",
        "ANALYSIS_ALL_COMPLETE",
        "REPAIR_REQUIRED_COMPLETE",
        "REPAIR_ALL_COMPLETE",
    }:
        raise ValueError("production repair supervisor requires canonical analysis completion")
    if dependencies is None:
        runtime = _DefaultProductionSupervisorRuntime(
            spec,
            spec_path=spec_path.resolve(strict=False),
            out_dir=out_dir.resolve(strict=False),
        )
        deps = ProductionRepairSupervisorDependencies(
            acquire_leases=runtime.acquire_leases,
            inspect_worker=runtime.inspect_repair_worker,
            run_worker=runtime.run_worker,
            merge_worker_evidence=runtime.merge_repair_worker_evidence,
        )
    else:
        deps = dependencies
    outcomes: dict[str, ProductionWorkerOutcome | None] = {
        model_id: deps.inspect_worker(model_id)
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
    }
    result = _run_required_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        asset_root=canonical_root.parent / "assets",
        worker_root=canonical_root / "model_shards",
        outcomes=outcomes,
        acquire_leases=deps.acquire_leases,
        run_worker=deps.run_worker,
        stage="REPAIR",
        waiting_reason="required_repair_waiting_for_shared_capacity",
    )
    if result is not None:
        return result
    merged = dict(deps.merge_worker_evidence(outcomes))
    scientific = str(merged.get("scientific_status"))
    conditional_status = str(merged.get("conditional_status"))
    reason = str(merged.get("reason"))
    if merged.get("lifecycle_status") != "COMPLETE" or scientific not in {
        "INVALID",
        "INCONCLUSIVE",
    }:
        raise ValueError("production repair merge returned an invalid status")
    return ProductionSupervisorResult(
        required_terminal=True,
        conditional_terminal=_terminal_or_exhausted(outcomes[V3_CONDITIONAL_MODEL_IDS[0]]),
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], scientific),
        conditional_status=conditional_status,
        reason=reason,
    )


def run_production_confirmation_training_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionConfirmationTrainingSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Expand the two required models to sixteen seeds after all point gates pass."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("confirmation training supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    canonical_status = ProductionEvidenceStore.open(canonical_root).read_status()
    if canonical_status.get("phase") not in {
        "CONFIRMATION_REQUESTED",
        "CONFIRMATION_TRAINING_REQUIRED_COMPLETE",
    }:
        raise ValueError("confirmation training requires an explicit expansion decision")
    if dependencies is None:
        runtime = _DefaultProductionSupervisorRuntime(
            spec,
            spec_path=spec_path.resolve(strict=False),
            out_dir=out_dir.resolve(strict=False),
        )
        deps = ProductionTrainingSupervisorDependencies(
            acquire_leases=runtime.acquire_leases,
            inspect_worker=runtime.inspect_confirmation_training_worker,
            run_worker=runtime.run_worker,
            merge_worker_evidence=runtime.merge_confirmation_training_worker_evidence,
        )
    else:
        deps = dependencies
    return _run_and_merge_continuation_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        canonical_root=canonical_root,
        dependencies=deps,
        stage="CONFIRMATION_TRAINING",
        waiting_reason="confirmation_training_waiting_for_shared_capacity",
        merge_error="confirmation training merge returned an invalid status",
    )


def run_production_confirmation_repair_supervisor(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: ProductionConfirmationRepairSupervisorDependencies | None = None,
) -> ProductionSupervisorResult:
    """Run streams 3101--3108 after the sixteen-seed expansion completes."""

    _validate_supervisor_spec(spec)
    if spec.evidence_dir is None:
        raise ValueError("confirmation repair supervisor requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    canonical_status = ProductionEvidenceStore.open(canonical_root).read_status()
    if canonical_status.get("phase") not in {
        "CONFIRMATION_TRAINING_REQUIRED_COMPLETE",
        "PRODUCTION_REQUIRED_COMPLETE",
    }:
        raise ValueError("confirmation repair requires terminal confirmation training")
    if dependencies is None:
        runtime = _DefaultProductionSupervisorRuntime(
            spec,
            spec_path=spec_path.resolve(strict=False),
            out_dir=out_dir.resolve(strict=False),
        )
        deps = ProductionRepairSupervisorDependencies(
            acquire_leases=runtime.acquire_leases,
            inspect_worker=runtime.inspect_confirmation_repair_worker,
            run_worker=runtime.run_worker,
            merge_worker_evidence=runtime.merge_confirmation_repair_worker_evidence,
        )
    else:
        deps = dependencies
    return _run_and_merge_continuation_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        canonical_root=canonical_root,
        dependencies=deps,
        stage="CONFIRMATION_REPAIR",
        waiting_reason="confirmation_repair_waiting_for_shared_capacity",
        merge_error="confirmation repair merge returned an invalid status",
    )


def _run_and_merge_continuation_stage(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    canonical_root: Path,
    dependencies: ProductionTrainingSupervisorDependencies
    | ProductionRepairSupervisorDependencies,
    stage: Literal["CONFIRMATION_TRAINING", "CONFIRMATION_REPAIR"],
    waiting_reason: str,
    merge_error: str,
) -> ProductionSupervisorResult:
    outcomes: dict[str, ProductionWorkerOutcome | None] = {
        model_id: dependencies.inspect_worker(model_id)
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
    }
    waiting = _run_required_stage(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
        asset_root=canonical_root.parent / "assets",
        worker_root=canonical_root / "model_shards",
        outcomes=outcomes,
        acquire_leases=dependencies.acquire_leases,
        run_worker=dependencies.run_worker,
        stage=stage,
        waiting_reason=waiting_reason,
    )
    if waiting is not None:
        return waiting
    merged = dict(dependencies.merge_worker_evidence(outcomes))
    scientific = str(merged.get("scientific_status"))
    conditional_status = str(merged.get("conditional_status"))
    reason = str(merged.get("reason"))
    if merged.get("lifecycle_status") != "COMPLETE" or scientific not in {
        "INVALID",
        "INCONCLUSIVE",
    }:
        raise ValueError(merge_error)
    return ProductionSupervisorResult(
        required_terminal=True,
        conditional_terminal=True,
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], scientific),
        conditional_status=conditional_status,
        reason=reason,
    )


def _run_required_stage(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    asset_root: Path,
    worker_root: Path,
    outcomes: dict[str, ProductionWorkerOutcome | None],
    acquire_leases: Callable[[int, tuple[int, ...]], Sequence[ProductionSupervisorLease]],
    run_worker: Callable[[ProductionWorkerLaunch], ProductionWorkerOutcome],
    stage: Literal[
        "TRAINING",
        "ANALYSIS",
        "REPAIR",
        "CONFIRMATION_TRAINING",
        "CONFIRMATION_REPAIR",
    ],
    waiting_reason: str,
) -> ProductionSupervisorResult | None:
    del spec
    attempts: dict[str, int] = {}
    for model_id in V3_REQUIRED_MODEL_IDS:
        outcome = outcomes[model_id]
        attempts[model_id] = 0 if outcome is None else outcome.attempts_consumed
    pending = [
        model_id
        for model_id in V3_REQUIRED_MODEL_IDS
        if not _terminal_or_exhausted(outcomes[model_id])
    ]
    pinned: dict[str, int] = {}
    while pending:
        selected = pending[:2]
        preferred = tuple(pinned[model] for model in selected if model in pinned)
        try:
            leases = _sorted_leases(acquire_leases(len(selected), preferred), limit=len(selected))
        except TimeoutError:
            return ProductionSupervisorResult(
                required_terminal=False,
                conditional_terminal=False,
                lifecycle_status="PREEMPTED" if preferred else "QUEUED",
                scientific_status="INCONCLUSIVE",
                conditional_status="QUEUED",
                reason=waiting_reason,
            )
        selected = selected[: len(leases)]
        launches = {
            model_id: ProductionWorkerLaunch(
                model_id=model_id,
                gpu_index=lease.gpu_index,
                evidence_dir=(worker_root / model_slug(model_id)).resolve(strict=False),
                asset_dir=asset_root.resolve(strict=False),
                spec_path=spec_path.resolve(strict=False),
                out_dir=out_dir.resolve(strict=False),
                resource_attempt=min(attempts[model_id], 1),
                stage=stage,
            )
            for model_id, lease in zip(selected, leases, strict=True)
        }
        stage_deps = ProductionSupervisorDependencies(
            prepare_assets=lambda: None,
            acquire_leases=acquire_leases,
            inspect_worker=lambda model_id: outcomes.get(model_id),
            run_worker=run_worker,
            merge_worker_evidence=lambda ignored: {},
        )
        round_results = _run_round(stage_deps, leases, launches)
        next_pending = pending[len(selected) :]
        for model_id in selected:
            outcome = round_results[model_id]
            outcomes[model_id] = outcome
            attempts[model_id] = max(attempts[model_id], outcome.attempts_consumed)
            retry = outcome.failure_kind in _RETRYABLE and attempts[model_id] < 2
            if outcome.lifecycle_status == "PREEMPTED" or retry:
                pinned[model_id] = launches[model_id].gpu_index
                next_pending.append(model_id)
        pending = next_pending
    return None


def _run_round(
    deps: ProductionSupervisorDependencies,
    leases: Sequence[ProductionSupervisorLease],
    launches: Mapping[str, ProductionWorkerLaunch],
) -> dict[str, ProductionWorkerOutcome]:
    assignments = list(zip(launches, leases, strict=True))
    results: dict[str, ProductionWorkerOutcome] = {}
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futures = {
            pool.submit(_run_under_lease, deps, lease, launches[model_id]): model_id
            for model_id, lease in assignments
        }
        for future in as_completed(futures):
            model_id = futures[future]
            try:
                results[model_id] = future.result()
            except (OSError, RuntimeError) as exc:
                results[model_id] = ProductionWorkerOutcome.failed(
                    model_id,
                    failure_kind=(
                        "resource" if _looks_like_resource_failure(exc) else "environment"
                    ),
                    scientific_status="INCONCLUSIVE",
                    reason="worker_process_failure",
                    attempts_consumed=launches[model_id].resource_attempt + 1,
                )
    return results


def _run_under_lease(
    deps: ProductionSupervisorDependencies,
    lease: ProductionSupervisorLease,
    launch: ProductionWorkerLaunch,
) -> ProductionWorkerOutcome:
    with lease:
        return deps.run_worker(launch)


def _sorted_leases(
    leases: Sequence[ProductionSupervisorLease], *, limit: int
) -> tuple[ProductionSupervisorLease, ...]:
    if not leases:
        raise TimeoutError("production admission returned no devices")
    ordered = sorted(
        leases,
        key=lambda lease: (
            -int(lease.admission.launch_free_memory_mib),
            float(lease.admission.utilization_median_percent),
            lease.gpu_index,
        ),
    )[:limit]
    if len({lease.gpu_index for lease in ordered}) != len(ordered):
        for lease in leases:
            lease.__exit__(None, None, None)
        raise ValueError("production supervisor requires distinct GPU leases")
    for lease in leases:
        if all(lease is not selected for selected in ordered):
            lease.__exit__(None, None, None)
    return tuple(ordered)


def _terminal_or_exhausted(outcome: ProductionWorkerOutcome | None) -> bool:
    if outcome is None or outcome.lifecycle_status == "PREEMPTED":
        return False
    return outcome.terminal and (
        outcome.failure_kind not in _RETRYABLE or outcome.attempts_consumed >= 2
    )


def outcome_from_worker_result(
    result: ProductionP0WorkerResult,
    *,
    attempts_consumed: int,
) -> ProductionWorkerOutcome:
    if result.lifecycle_status == "COMPLETE":
        return ProductionWorkerOutcome.complete(
            result.model_id,
            scientific_status=result.scientific_status,
            reason=result.reason,
            attempts_consumed=attempts_consumed,
        )
    if result.lifecycle_status == "PREEMPTED":
        return ProductionWorkerOutcome.preempted(result.model_id, result.reason)
    return ProductionWorkerOutcome.failed(
        result.model_id,
        failure_kind=result.failure_kind,
        scientific_status=result.scientific_status,
        reason=result.reason,
        attempts_consumed=attempts_consumed,
    )


def outcome_from_training_result(
    result: ProductionTrainingWorkerResult,
    *,
    attempts_consumed: int,
) -> ProductionWorkerOutcome:
    if result.lifecycle_status == "COMPLETE":
        return ProductionWorkerOutcome.complete(
            result.model_id,
            scientific_status=result.scientific_status,
            reason=result.reason,
            attempts_consumed=attempts_consumed,
        )
    if result.lifecycle_status == "PREEMPTED":
        return ProductionWorkerOutcome.preempted(result.model_id, result.reason)
    return ProductionWorkerOutcome.failed(
        result.model_id,
        failure_kind=result.failure_kind,
        scientific_status=result.scientific_status,
        reason=result.reason,
        attempts_consumed=attempts_consumed,
    )


def outcome_from_analysis_result(
    result: ProductionAnalysisWorkerResult,
    *,
    attempts_consumed: int,
) -> ProductionWorkerOutcome:
    if result.lifecycle_status == "COMPLETE":
        return ProductionWorkerOutcome.complete(
            result.model_id,
            scientific_status=result.scientific_status,
            reason=result.reason,
            attempts_consumed=attempts_consumed,
        )
    if result.lifecycle_status == "PREEMPTED":
        return ProductionWorkerOutcome.preempted(result.model_id, result.reason)
    return ProductionWorkerOutcome.failed(
        result.model_id,
        failure_kind=result.failure_kind,
        scientific_status=result.scientific_status,
        reason=result.reason,
        attempts_consumed=attempts_consumed,
    )


def outcome_from_repair_result(
    result: ProductionRepairWorkerResult,
    *,
    attempts_consumed: int,
) -> ProductionWorkerOutcome:
    if result.lifecycle_status == "COMPLETE":
        return ProductionWorkerOutcome.complete(
            result.model_id,
            scientific_status=result.scientific_status,
            reason=result.reason,
            attempts_consumed=attempts_consumed,
        )
    if result.lifecycle_status == "PREEMPTED":
        return ProductionWorkerOutcome.preempted(result.model_id, result.reason)
    return ProductionWorkerOutcome.failed(
        result.model_id,
        failure_kind=result.failure_kind,
        scientific_status=result.scientific_status,
        reason=result.reason,
        attempts_consumed=attempts_consumed,
    )


def inspect_production_worker_shard(
    shard: Path,
    *,
    model_id: str,
) -> ProductionWorkerOutcome | None:
    if not shard.exists():
        return None
    attempts = _read_attempts(shard, stage="P0")
    try:
        status = ProductionEvidenceStore.open(shard).read_status()
    except (OSError, TypeError, ValueError):
        return ProductionWorkerOutcome.failed(
            model_id,
            failure_kind="evidence",
            scientific_status="INVALID",
            reason="worker_evidence_invalid",
            attempts_consumed=max(1, attempts),
        )
    lifecycle = str(status["lifecycle_status"])
    scientific = cast(Literal["INVALID", "INCONCLUSIVE"], status["scientific_status"])
    reason = str(status["reason"])
    if lifecycle == "COMPLETE":
        return ProductionWorkerOutcome.complete(
            model_id,
            scientific_status=scientific,
            reason=reason,
            attempts_consumed=max(1, attempts),
        )
    if lifecycle == "PREEMPTED":
        return ProductionWorkerOutcome.preempted(model_id, reason)
    if lifecycle == "FAILED":
        summary = status.get("summary")
        raw_kind = summary.get("failure_kind") if isinstance(summary, Mapping) else None
        failure_kind: ProductionFailureKind = (
            cast(ProductionFailureKind, raw_kind)
            if raw_kind in {"resource", "environment", "evidence"}
            else ("evidence" if scientific == "INVALID" else "environment")
        )
        return ProductionWorkerOutcome.failed(
            model_id,
            failure_kind=failure_kind,
            scientific_status=scientific,
            reason=reason,
            attempts_consumed=max(1, attempts),
        )
    return None


def launch_production_worker_process(
    launch: ProductionWorkerLaunch,
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    inspect: Callable[[str], ProductionWorkerOutcome | None],
    base_environment: Mapping[str, str] | None = None,
) -> ProductionWorkerOutcome:
    source = dict(os.environ if base_environment is None else base_environment)
    environment = {key: value for key, value in source.items() if not key.startswith("PCL_")}
    environment.update(launch.environment)
    _write_attempts(
        launch.evidence_dir,
        launch.resource_attempt + 1,
        stage=launch.stage,
    )
    command = [
        str(launch.python_executable or Path(sys.executable)),
        "-m",
        "promptcontrollab",
        "diagnose",
        "prompt-control",
        "--spec",
        str(launch.spec_path),
        "--out",
        str(launch.out_dir),
    ]
    try:
        completed = run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
    except OSError:
        return ProductionWorkerOutcome.failed(
            launch.model_id,
            failure_kind="environment",
            scientific_status="INCONCLUSIVE",
            reason="worker_process_unavailable",
            attempts_consumed=launch.resource_attempt + 1,
        )
    if completed.returncode == 0:
        outcome = inspect(launch.model_id)
        if outcome is not None:
            return replace(outcome, attempts_consumed=launch.resource_attempt + 1)
        return ProductionWorkerOutcome.failed(
            launch.model_id,
            failure_kind="evidence",
            scientific_status="INVALID",
            reason="worker_exited_without_terminal_evidence",
            attempts_consumed=launch.resource_attempt + 1,
        )
    diagnostic = f"{completed.stdout}\n{completed.stderr}"
    kind: ProductionFailureKind = (
        "resource" if _looks_like_resource_failure(RuntimeError(diagnostic)) else "environment"
    )
    return ProductionWorkerOutcome.failed(
        launch.model_id,
        failure_kind=kind,
        scientific_status="INCONCLUSIVE",
        reason="worker_process_failure",
        attempts_consumed=launch.resource_attempt + 1,
    )


def merge_production_p0_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    if spec.evidence_dir is None:
        raise ValueError("production merge requires evidence_dir")
    canonical = ProductionEvidenceStore(spec.evidence_dir.resolve(strict=False))
    canonical.initialize(spec.protocol_dict())
    worker_root = canonical.root / "model_shards"
    summaries: JsonDict = {}
    total_records = 0
    for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
        outcome = outcomes.get(model_id)
        if outcome is None:
            summaries[model_id] = {"status": "QUEUED", "reason": "conditional_not_blocking"}
            continue
        shard = ProductionEvidenceStore.open(worker_root / model_slug(model_id))
        _validate_worker_protocol(
            shard.protocol_path,
            canonical_protocol=spec.protocol_dict(),
            model_id=model_id,
        )
        records = shard.read_records()
        for record in records:
            coordinate = record.get("record_coordinate")
            if not isinstance(coordinate, list):
                raise ValueError("production worker record coordinate is invalid")
            canonical.append_unique_record(cast(list[str], coordinate), record)
        total_records += len(records)
        summaries[model_id] = {
            "lifecycle_status": outcome.lifecycle_status,
            "scientific_status": outcome.scientific_status,
            "reason": outcome.reason,
            "record_count": len(records),
        }
    required = [outcomes.get(model_id) for model_id in V3_REQUIRED_MODEL_IDS]
    if any(outcome is None or not _terminal_or_exhausted(outcome) for outcome in required):
        raise ValueError("production merge requires terminal required-model workers")
    scientific: Literal["INVALID", "INCONCLUSIVE"] = (
        "INVALID"
        if any(
            cast(ProductionWorkerOutcome, outcome).scientific_status == "INVALID"
            for outcome in required
        )
        else "INCONCLUSIVE"
    )
    conditional = outcomes.get(V3_CONDITIONAL_MODEL_IDS[0])
    conditional_status = "QUEUED" if conditional is None else conditional.lifecycle_status
    reason = "required_p0_invalid" if scientific == "INVALID" else "required_p0_complete"
    canonical.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific,
        reason=reason,
        phase=("P0_ALL_COMPLETE" if conditional is not None else "P0_REQUIRED_COMPLETE"),
        progress={"merged_item_evaluations": total_records},
        summary={"models": summaries, "conditional_status": conditional_status},
    )
    return {
        "lifecycle_status": "COMPLETE",
        "scientific_status": scientific,
        "conditional_status": conditional_status,
        "reason": reason,
    }


def merge_production_training_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    """Merge terminal training shards without reopening the P0 scientific gate."""

    if spec.evidence_dir is None:
        raise ValueError("production training merge requires evidence_dir")
    canonical = ProductionEvidenceStore.open(spec.evidence_dir.resolve(strict=False))
    worker_root = canonical.root / "model_shards"
    model_summaries: JsonDict = {}
    for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
        outcome = outcomes.get(model_id)
        if outcome is None:
            model_summaries[model_id] = {
                "status": "QUEUED",
                "reason": "conditional_not_blocking",
            }
            continue
        shard = ProductionEvidenceStore.open(worker_root / model_slug(model_id))
        _validate_worker_protocol(
            shard.protocol_path,
            canonical_protocol=spec.protocol_dict(),
            model_id=model_id,
        )
        for record in shard.read_records():
            coordinate = record.get("record_coordinate")
            if not isinstance(coordinate, list):
                raise ValueError("production training record coordinate is invalid")
            canonical.append_unique_record(cast(list[str], coordinate), record)
        status = shard.read_status()
        model_summaries[model_id] = {
            "lifecycle_status": outcome.lifecycle_status,
            "scientific_status": outcome.scientific_status,
            "reason": outcome.reason,
            "phase": status["phase"],
            "summary": status["summary"],
        }
    required = [outcomes.get(model_id) for model_id in V3_REQUIRED_MODEL_IDS]
    if any(outcome is None or not _terminal_or_exhausted(outcome) for outcome in required):
        raise ValueError("production training merge requires terminal required workers")
    scientific: Literal["INVALID", "INCONCLUSIVE"] = (
        "INVALID"
        if any(
            cast(ProductionWorkerOutcome, outcome).scientific_status == "INVALID"
            for outcome in required
        )
        else "INCONCLUSIVE"
    )
    conditional = outcomes.get(V3_CONDITIONAL_MODEL_IDS[0])
    conditional_status = "QUEUED" if conditional is None else conditional.lifecycle_status
    reason = (
        "required_training_invalid"
        if scientific == "INVALID"
        else "required_training_complete_analysis_not_started"
    )
    canonical.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific,
        reason=reason,
        phase=(
            "TRAINING_ALL_COMPLETE" if conditional is not None else "TRAINING_REQUIRED_COMPLETE"
        ),
        progress={
            "merged_records": len(canonical.read_records()),
        },
        summary={
            "models": model_summaries,
            "conditional_status": conditional_status,
        },
    )
    return {
        "lifecycle_status": "COMPLETE",
        "scientific_status": scientific,
        "conditional_status": conditional_status,
        "reason": reason,
    }


def merge_production_analysis_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    """Merge terminal analysis rows while retaining Pilot-level claim boundaries."""

    if spec.evidence_dir is None:
        raise ValueError("production analysis merge requires evidence_dir")
    canonical = ProductionEvidenceStore.open(spec.evidence_dir.resolve(strict=False))
    worker_root = canonical.root / "model_shards"
    model_summaries: JsonDict = {}
    for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
        outcome = outcomes.get(model_id)
        if outcome is None:
            model_summaries[model_id] = {
                "status": "QUEUED",
                "reason": "conditional_not_blocking",
            }
            continue
        shard = ProductionEvidenceStore.open(worker_root / model_slug(model_id))
        _validate_worker_protocol(
            shard.protocol_path,
            canonical_protocol=spec.protocol_dict(),
            model_id=model_id,
        )
        for record in shard.read_records():
            coordinate = record.get("record_coordinate")
            if not isinstance(coordinate, list):
                raise ValueError("production analysis record coordinate is invalid")
            canonical.append_unique_record(cast(list[str], coordinate), record)
        status = shard.read_status()
        model_summaries[model_id] = {
            "lifecycle_status": outcome.lifecycle_status,
            "scientific_status": outcome.scientific_status,
            "reason": outcome.reason,
            "phase": status["phase"],
            "summary": status["summary"],
        }
    required = [outcomes.get(model_id) for model_id in V3_REQUIRED_MODEL_IDS]
    if any(outcome is None or not _terminal_or_exhausted(outcome) for outcome in required):
        raise ValueError("production analysis merge requires terminal required workers")
    scientific: Literal["INVALID", "INCONCLUSIVE"] = (
        "INVALID"
        if any(
            cast(ProductionWorkerOutcome, outcome).scientific_status == "INVALID"
            for outcome in required
        )
        else "INCONCLUSIVE"
    )
    conditional = outcomes.get(V3_CONDITIONAL_MODEL_IDS[0])
    conditional_status = "QUEUED" if conditional is None else conditional.lifecycle_status
    reason = (
        "required_analysis_invalid"
        if scientific == "INVALID"
        else "required_analysis_complete_repair_not_started"
    )
    canonical.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific,
        reason=reason,
        phase=(
            "ANALYSIS_ALL_COMPLETE" if conditional is not None else "ANALYSIS_REQUIRED_COMPLETE"
        ),
        progress={"merged_records": len(canonical.read_records())},
        summary={"models": model_summaries, "conditional_status": conditional_status},
    )
    return {
        "lifecycle_status": "COMPLETE",
        "scientific_status": scientific,
        "conditional_status": conditional_status,
        "reason": reason,
    }


def merge_production_repair_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    """Merge first-stage repair results without elevating scientific status."""

    if spec.evidence_dir is None:
        raise ValueError("production repair merge requires evidence_dir")
    canonical = ProductionEvidenceStore.open(spec.evidence_dir.resolve(strict=False))
    worker_root = canonical.root / "model_shards"
    model_summaries: JsonDict = {}
    for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
        outcome = outcomes.get(model_id)
        if outcome is None:
            model_summaries[model_id] = {
                "status": "QUEUED",
                "reason": "conditional_not_blocking",
            }
            continue
        shard = ProductionEvidenceStore.open(worker_root / model_slug(model_id))
        _validate_worker_protocol(
            shard.protocol_path,
            canonical_protocol=spec.protocol_dict(),
            model_id=model_id,
        )
        for record in shard.read_records():
            coordinate = record.get("record_coordinate")
            if not isinstance(coordinate, list):
                raise ValueError("production repair record coordinate is invalid")
            canonical.append_unique_record(cast(list[str], coordinate), record)
        status = shard.read_status()
        model_summaries[model_id] = {
            "lifecycle_status": outcome.lifecycle_status,
            "scientific_status": outcome.scientific_status,
            "reason": outcome.reason,
            "phase": status["phase"],
            "summary": status["summary"],
        }
    required = [outcomes.get(model_id) for model_id in V3_REQUIRED_MODEL_IDS]
    if any(outcome is None or not _terminal_or_exhausted(outcome) for outcome in required):
        raise ValueError("production repair merge requires terminal required workers")
    scientific: Literal["INVALID", "INCONCLUSIVE"] = (
        "INVALID"
        if any(
            cast(ProductionWorkerOutcome, outcome).scientific_status == "INVALID"
            for outcome in required
        )
        else "INCONCLUSIVE"
    )
    conditional = outcomes.get(V3_CONDITIONAL_MODEL_IDS[0])
    conditional_status = "QUEUED" if conditional is None else conditional.lifecycle_status
    reason = (
        "required_repair_invalid"
        if scientific == "INVALID"
        else "required_first_stage_repair_complete"
    )
    canonical.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific,
        reason=reason,
        phase=("REPAIR_ALL_COMPLETE" if conditional is not None else "REPAIR_REQUIRED_COMPLETE"),
        progress={"merged_records": len(canonical.read_records())},
        summary={"models": model_summaries, "conditional_status": conditional_status},
    )
    return {
        "lifecycle_status": "COMPLETE",
        "scientific_status": scientific,
        "conditional_status": conditional_status,
        "reason": reason,
    }


def merge_production_confirmation_training_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    """Merge sixteen-seed worker evidence without consuming held-out outcomes again."""

    return _merge_production_continuation_worker_shards(
        spec,
        outcomes,
        expected_worker_phase="CONFIRMATION_TRAINING_COMPLETE",
        canonical_phase="CONFIRMATION_TRAINING_REQUIRED_COMPLETE",
        complete_reason="required_confirmation_training_complete",
        invalid_reason="required_confirmation_training_invalid",
    )


def merge_production_confirmation_repair_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
) -> Mapping[str, object]:
    """Merge eight-stream repair evidence into the final production terminal."""

    return _merge_production_continuation_worker_shards(
        spec,
        outcomes,
        expected_worker_phase="CONFIRMATION_REPAIR_COMPLETE",
        canonical_phase="PRODUCTION_REQUIRED_COMPLETE",
        complete_reason="required_confirmation_repair_complete",
        invalid_reason="required_confirmation_repair_invalid",
    )


def _merge_production_continuation_worker_shards(
    spec: ProductionSupervisorSpec,
    outcomes: Mapping[str, ProductionWorkerOutcome | None],
    *,
    expected_worker_phase: str,
    canonical_phase: str,
    complete_reason: str,
    invalid_reason: str,
) -> Mapping[str, object]:
    if spec.evidence_dir is None:
        raise ValueError("production continuation merge requires evidence_dir")
    canonical = ProductionEvidenceStore.open(spec.evidence_dir.resolve(strict=False))
    worker_root = canonical.root / "model_shards"
    model_summaries: JsonDict = {}
    for model_id in V3_REQUIRED_MODEL_IDS:
        outcome = outcomes.get(model_id)
        if outcome is None or not _terminal_or_exhausted(outcome):
            raise ValueError("production continuation merge requires terminal required workers")
        shard = ProductionEvidenceStore.open(worker_root / model_slug(model_id))
        _validate_worker_protocol(
            shard.protocol_path,
            canonical_protocol=spec.protocol_dict(),
            model_id=model_id,
        )
        status = shard.read_status()
        if outcome.lifecycle_status == "COMPLETE" and status["phase"] != expected_worker_phase:
            raise ValueError("production continuation worker phase is inconsistent")
        for record in shard.read_records():
            coordinate = record.get("record_coordinate")
            if not isinstance(coordinate, list):
                raise ValueError("production continuation record coordinate is invalid")
            canonical.append_unique_record(cast(list[str], coordinate), record)
        model_summaries[model_id] = {
            "lifecycle_status": outcome.lifecycle_status,
            "scientific_status": outcome.scientific_status,
            "reason": outcome.reason,
            "phase": status["phase"],
            "summary": status["summary"],
        }
    required = tuple(
        cast(ProductionWorkerOutcome, outcomes[model]) for model in V3_REQUIRED_MODEL_IDS
    )
    scientific: Literal["INVALID", "INCONCLUSIVE"] = (
        "INVALID"
        if any(item.scientific_status == "INVALID" for item in required)
        else "INCONCLUSIVE"
    )
    reason = invalid_reason if scientific == "INVALID" else complete_reason
    canonical.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific,
        reason=reason,
        phase=canonical_phase,
        progress={"merged_records": len(canonical.read_records())},
        summary={
            "models": model_summaries,
            "conditional_status": "NOT_RUN",
        },
    )
    return {
        "lifecycle_status": "COMPLETE",
        "scientific_status": scientific,
        "conditional_status": "NOT_RUN",
        "reason": reason,
    }


def build_default_production_supervisor_dependencies(
    spec: ProductionSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
) -> ProductionSupervisorDependencies:
    runtime = _DefaultProductionSupervisorRuntime(
        spec,
        spec_path=spec_path,
        out_dir=out_dir,
    )
    return ProductionSupervisorDependencies(
        prepare_assets=runtime.prepare_assets,
        acquire_leases=runtime.acquire_leases,
        inspect_worker=runtime.inspect_worker,
        run_worker=runtime.run_worker,
        merge_worker_evidence=runtime.merge_worker_evidence,
    )


class _DefaultProductionSupervisorRuntime:
    def __init__(
        self,
        spec: ProductionSupervisorSpec,
        *,
        spec_path: Path,
        out_dir: Path,
        run_process: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        base_environment: Mapping[str, str] | None = None,
    ) -> None:
        if spec.evidence_dir is None:
            raise ValueError("production supervisor requires evidence_dir")
        self.spec = spec
        self.spec_path = spec_path
        self.out_dir = out_dir
        self.canonical_root = spec.evidence_dir.resolve(strict=False)
        self.production_root = self.canonical_root.parent
        self.worker_root = self.canonical_root / "model_shards"
        self.asset_root = self.production_root / "assets"
        self.run_process = run_process or subprocess.run
        self.base_environment = base_environment
        self.policy = _policy_from_spec(spec)
        self.lock_root = Path(
            os.environ.get("PCL_PRODUCTION_LOCK_DIR", "/tmp/pcl-production-locks")
        )

    def prepare_assets(self) -> None:
        status_path = self.asset_root / "asset_status.json"
        if status_path.is_file():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                status = None
            if (
                isinstance(status, Mapping)
                and status.get("status") == "COMPLETE"
                and all(
                    (self.asset_root / "manifests" / f"{task}.json").is_file()
                    for task in ("ecqa", "math")
                )
            ):
                return
        capacity = system_host_capacity(self.production_root)
        if not host_is_ready(capacity, estimated_new_gib=50.0):
            raise RuntimeError("production host memory or disk capacity gate failed")
        self.asset_root.mkdir(parents=True, exist_ok=True)
        _atomic_json(status_path, {"status": "RUNNING", "phase": "models"})
        hub = cast(Any, importlib.import_module("huggingface_hub"))
        for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS):
            snapshot = Path(hub.snapshot_download(repo_id=model_id))
            if not snapshot.is_dir() or not (snapshot / "config.json").is_file():
                raise RuntimeError("prepared model snapshot is incomplete")
        _atomic_json(status_path, {"status": "RUNNING", "phase": "data"})
        transformers = cast(Any, importlib.import_module("transformers"))
        datasets = cast(Any, importlib.import_module("datasets"))
        tokenizers = {
            model_id: transformers.AutoTokenizer.from_pretrained(
                model_id,
                local_files_only=True,
                trust_remote_code=False,
            )
            for model_id in (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
        }
        manifest_dir = self.asset_root / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        for task in ("ecqa", "math"):
            sources = load_production_source_rows(task, load_dataset=datasets.load_dataset)
            manifest = build_production_manifest(task, sources, tokenizers)
            manifest.write(manifest_dir / f"{task}.json")
        _atomic_json(status_path, {"status": "COMPLETE", "phase": "ready"})

    def acquire_leases(
        self,
        requested: int,
        preferred: tuple[int, ...],
    ) -> Sequence[ProductionSupervisorLease]:
        snapshot = tuple(system_gpu_snapshot())
        candidates = _instantaneous_candidates(snapshot, policy=self.policy)
        if preferred and not set(preferred).issubset(candidates):
            raise TimeoutError("bound production GPU is not admission-eligible")
        if not candidates:
            raise TimeoutError("no production GPU is point-eligible")
        acquire_count = min(requested, len(candidates))
        if preferred:
            acquire_count = len(candidates)
        leases = acquire_shared_gpu_leases(
            lock_root=self.lock_root,
            snapshot=system_gpu_snapshot,
            monotonic=time.monotonic,
            sleep=time.sleep,
            total_deadline_seconds=float(
                self.policy.admission_window_seconds + 2 * self.policy.poll_seconds
            ),
            policy=self.policy,
            requested=acquire_count,
        )
        if not preferred:
            return cast(Sequence[ProductionSupervisorLease], leases)
        selected = tuple(lease for lease in leases if lease.gpu_index in set(preferred))
        for lease in leases:
            if lease not in selected:
                lease.__exit__(None, None, None)
        if len(selected) != len(set(preferred)):
            for lease in selected:
                lease.__exit__(None, None, None)
            raise TimeoutError("bound production GPU did not complete admission")
        return cast(Sequence[ProductionSupervisorLease], selected)

    def inspect_worker(self, model_id: str) -> ProductionWorkerOutcome | None:
        return inspect_production_worker_shard(
            self.worker_root / model_slug(model_id),
            model_id=model_id,
        )

    def inspect_training_worker(self, model_id: str) -> ProductionWorkerOutcome | None:
        shard_path = self.worker_root / model_slug(model_id)
        if not shard_path.exists():
            return None
        attempts = _read_attempts(shard_path, stage="TRAINING")
        try:
            status = ProductionEvidenceStore.open(shard_path).read_status()
        except (OSError, TypeError, ValueError):
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind="evidence",
                scientific_status="INVALID",
                reason="worker_evidence_invalid",
                attempts_consumed=max(1, attempts),
            )
        phase = str(status["phase"])
        lifecycle = str(status["lifecycle_status"])
        if phase == "P0_COMPLETE":
            return None
        if phase == "TRAINING_COMPLETE" and lifecycle == "COMPLETE":
            return ProductionWorkerOutcome.complete(
                model_id,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        if phase != "TRAINING":
            return None
        if lifecycle == "PREEMPTED":
            return ProductionWorkerOutcome.preempted(model_id, str(status["reason"]))
        if lifecycle == "FAILED":
            summary = status.get("summary")
            raw_kind = summary.get("failure_kind") if isinstance(summary, Mapping) else None
            kind: ProductionFailureKind = (
                cast(ProductionFailureKind, raw_kind)
                if raw_kind in {"resource", "environment", "evidence"}
                else "environment"
            )
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind=kind,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        return None

    def inspect_analysis_worker(self, model_id: str) -> ProductionWorkerOutcome | None:
        shard_path = self.worker_root / model_slug(model_id)
        if not shard_path.exists():
            return None
        attempts = _read_attempts(shard_path, stage="ANALYSIS")
        try:
            status = ProductionEvidenceStore.open(shard_path).read_status()
        except (OSError, TypeError, ValueError):
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind="evidence",
                scientific_status="INVALID",
                reason="worker_evidence_invalid",
                attempts_consumed=max(1, attempts),
            )
        phase = str(status["phase"])
        lifecycle = str(status["lifecycle_status"])
        if phase == "TRAINING_COMPLETE":
            return None
        if phase == "ANALYSIS_COMPLETE" and lifecycle == "COMPLETE":
            return ProductionWorkerOutcome.complete(
                model_id,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        if phase != "ANALYSIS":
            return None
        if lifecycle == "PREEMPTED":
            return ProductionWorkerOutcome.preempted(model_id, str(status["reason"]))
        if lifecycle == "FAILED":
            summary = status.get("summary")
            raw_kind = summary.get("failure_kind") if isinstance(summary, Mapping) else None
            kind: ProductionFailureKind = (
                cast(ProductionFailureKind, raw_kind)
                if raw_kind in {"resource", "environment", "evidence"}
                else "environment"
            )
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind=kind,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        return None

    def inspect_repair_worker(self, model_id: str) -> ProductionWorkerOutcome | None:
        shard_path = self.worker_root / model_slug(model_id)
        if not shard_path.exists():
            return None
        attempts = _read_attempts(shard_path, stage="REPAIR")
        try:
            status = ProductionEvidenceStore.open(shard_path).read_status()
        except (OSError, TypeError, ValueError):
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind="evidence",
                scientific_status="INVALID",
                reason="worker_evidence_invalid",
                attempts_consumed=max(1, attempts),
            )
        phase = str(status["phase"])
        lifecycle = str(status["lifecycle_status"])
        if phase == "ANALYSIS_COMPLETE":
            return None
        if phase == "REPAIR_COMPLETE" and lifecycle == "COMPLETE":
            return ProductionWorkerOutcome.complete(
                model_id,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        if phase != "REPAIR":
            return None
        if lifecycle == "PREEMPTED":
            return ProductionWorkerOutcome.preempted(model_id, str(status["reason"]))
        if lifecycle == "FAILED":
            summary = status.get("summary")
            raw_kind = summary.get("failure_kind") if isinstance(summary, Mapping) else None
            kind: ProductionFailureKind = (
                cast(ProductionFailureKind, raw_kind)
                if raw_kind in {"resource", "environment", "evidence"}
                else "environment"
            )
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind=kind,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        return None

    def inspect_confirmation_training_worker(
        self,
        model_id: str,
    ) -> ProductionWorkerOutcome | None:
        return self._inspect_continuation_worker(
            model_id,
            attempt_stage="CONFIRMATION_TRAINING",
            predecessor_phase="REPAIR_COMPLETE",
            running_phase="CONFIRMATION_TRAINING",
            terminal_phase="CONFIRMATION_TRAINING_COMPLETE",
        )

    def inspect_confirmation_repair_worker(
        self,
        model_id: str,
    ) -> ProductionWorkerOutcome | None:
        return self._inspect_continuation_worker(
            model_id,
            attempt_stage="CONFIRMATION_REPAIR",
            predecessor_phase="CONFIRMATION_TRAINING_COMPLETE",
            running_phase="CONFIRMATION_REPAIR",
            terminal_phase="CONFIRMATION_REPAIR_COMPLETE",
        )

    def _inspect_continuation_worker(
        self,
        model_id: str,
        *,
        attempt_stage: Literal["CONFIRMATION_TRAINING", "CONFIRMATION_REPAIR"],
        predecessor_phase: str,
        running_phase: str,
        terminal_phase: str,
    ) -> ProductionWorkerOutcome | None:
        shard_path = self.worker_root / model_slug(model_id)
        if not shard_path.exists():
            return None
        attempts = _read_attempts(shard_path, stage=attempt_stage)
        try:
            status = ProductionEvidenceStore.open(shard_path).read_status()
        except (OSError, TypeError, ValueError):
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind="evidence",
                scientific_status="INVALID",
                reason="worker_evidence_invalid",
                attempts_consumed=max(1, attempts),
            )
        phase = str(status["phase"])
        lifecycle = str(status["lifecycle_status"])
        if phase == predecessor_phase:
            return None
        if phase == terminal_phase and lifecycle == "COMPLETE":
            return ProductionWorkerOutcome.complete(
                model_id,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        if phase != running_phase:
            return None
        if lifecycle == "PREEMPTED":
            return ProductionWorkerOutcome.preempted(model_id, str(status["reason"]))
        if lifecycle == "FAILED":
            summary = status.get("summary")
            raw_kind = summary.get("failure_kind") if isinstance(summary, Mapping) else None
            kind: ProductionFailureKind = (
                cast(ProductionFailureKind, raw_kind)
                if raw_kind in {"resource", "environment", "evidence"}
                else "environment"
            )
            return ProductionWorkerOutcome.failed(
                model_id,
                failure_kind=kind,
                scientific_status=cast(
                    Literal["INVALID", "INCONCLUSIVE"],
                    status["scientific_status"],
                ),
                reason=str(status["reason"]),
                attempts_consumed=max(1, attempts),
            )
        return None

    def run_worker(self, launch: ProductionWorkerLaunch) -> ProductionWorkerOutcome:
        try:
            isolated = replace(
                launch,
                python_executable=self._model_python_executable(launch.model_id),
            )
        except (OSError, ValueError):
            return ProductionWorkerOutcome.failed(
                launch.model_id,
                failure_kind="environment",
                scientific_status="INCONCLUSIVE",
                reason="model_environment_unavailable",
                attempts_consumed=launch.resource_attempt + 1,
            )
        return launch_production_worker_process(
            isolated,
            run=self.run_process,
            inspect={
                "P0": self.inspect_worker,
                "TRAINING": self.inspect_training_worker,
                "ANALYSIS": self.inspect_analysis_worker,
                "REPAIR": self.inspect_repair_worker,
                "CONFIRMATION_TRAINING": self.inspect_confirmation_training_worker,
                "CONFIRMATION_REPAIR": self.inspect_confirmation_repair_worker,
            }[launch.stage],
            base_environment=self.base_environment,
        )

    def merge_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_p0_worker_shards(self.spec, outcomes)

    def merge_training_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_training_worker_shards(self.spec, outcomes)

    def merge_analysis_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_analysis_worker_shards(self.spec, outcomes)

    def merge_repair_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_repair_worker_shards(self.spec, outcomes)

    def merge_confirmation_training_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_confirmation_training_worker_shards(self.spec, outcomes)

    def merge_confirmation_repair_worker_evidence(
        self,
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> Mapping[str, object]:
        return merge_production_confirmation_repair_worker_shards(self.spec, outcomes)

    def _model_python_executable(self, model_id: str) -> Path:
        name = _MODEL_ENVIRONMENT_NAMES[model_id]
        configured = os.environ.get("PCL_PRODUCTION_ENV_ROOT")
        environment_root = Path(configured) if configured else self.production_root / "envs"
        executable = (environment_root / name / "bin" / "python").resolve(strict=False)
        if not executable.is_file():
            raise FileNotFoundError("declared production model environment is unavailable")
        return executable


def _validate_supervisor_spec(spec: ProductionSupervisorSpec) -> None:
    if spec.schema != PROMPT_CONTROL_SPEC_V3 or spec.execution_mode != "production_training":
        raise ValueError("production P0 supervisor requires frozen v3 production_training")
    models = spec.protocol_groups.get("models")
    runtime = spec.protocol_groups.get("runtime")
    if not isinstance(models, Mapping) or not isinstance(runtime, Mapping):
        raise ValueError("production supervisor protocol groups are incomplete")
    if tuple(_csv(models.get("required_ids"))) != V3_REQUIRED_MODEL_IDS:
        raise ValueError("production required model order is not frozen")
    if tuple(_csv(models.get("conditional_ids"))) != V3_CONDITIONAL_MODEL_IDS:
        raise ValueError("production conditional model is not frozen")
    if runtime.get("max_required_workers") != 2 or runtime.get("environment_retries") != 1:
        raise ValueError("production worker concurrency or retry count is not frozen")


def _policy_from_spec(spec: ProductionSupervisorSpec) -> SharedGpuPolicy:
    runtime = spec.protocol_groups.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("production runtime group is missing")
    raw = runtime.get("gpu_sharing")
    if not isinstance(raw, Mapping) or raw.get("mode") != "shared_capacity":
        raise ValueError("production shared-capacity policy is missing")
    fields = (
        "admission_window_seconds",
        "poll_seconds",
        "minimum_free_memory_mib",
        "process_memory_cap_mib",
        "reserve_memory_mib",
        "maximum_external_growth_mib",
        "maximum_median_utilization_percent",
        "maximum_peak_utilization_percent",
        "emergency_free_memory_mib",
        "external_growth_stop_mib",
        "maximum_parallel_models",
    )
    values: dict[str, int] = {}
    for field in fields:
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"production shared policy {field} must be an integer")
        values[field] = value
    return SharedGpuPolicy(**values)


def _instantaneous_candidates(
    readings: Sequence[Any],
    *,
    policy: SharedGpuPolicy,
) -> set[int]:
    known = {"enabled", "disabled", "not_supported", "n/a"}
    candidates: set[int] = set()
    for raw in readings:
        try:
            reading = to_shared_gpu_reading(raw, pcl_lease_held=False)
        except (TypeError, ValueError):
            continue
        if (
            reading.free_memory_mib >= policy.minimum_free_memory_mib
            and reading.free_memory_mib - policy.reserve_memory_mib >= policy.process_memory_cap_mib
            and max(reading.gpu_util_percent, reading.memory_util_percent)
            <= policy.maximum_peak_utilization_percent
            and reading.mps_mode.strip().casefold() in known
            and reading.mig_mode.strip().casefold() in known
            and reading.compute_mode.strip().casefold() == "default"
            and reading.health.strip().casefold() == "ok"
            and not reading.pcl_lease_held
        ):
            candidates.add(reading.index)
    return candidates


def _validate_worker_protocol(
    path: Path,
    *,
    canonical_protocol: Mapping[str, object],
    model_id: str,
) -> None:
    try:
        worker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("production worker protocol is unreadable") from exc
    expected = dict(canonical_protocol)
    expected["worker_scope"] = {
        "model_id": model_id,
        "stage": "P0",
        "evidence_scope": "model_only",
    }
    if worker != expected:
        raise ValueError("production worker protocol does not match the canonical protocol")


def _read_attempts(
    shard: Path,
    *,
    stage: ProductionWorkerStage,
) -> int:
    path = shard / f"attempt.{stage.casefold()}.json"
    if stage == "P0" and not path.exists():
        path = shard / "attempt.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    raw = value.get("attempts") if isinstance(value, Mapping) else None
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw in {1, 2} else 0


def _write_attempts(
    shard: Path,
    attempts: int,
    *,
    stage: ProductionWorkerStage,
) -> None:
    if attempts not in {1, 2}:
        raise ValueError("production worker attempts must be one or two")
    previous = _read_attempts(shard, stage=stage)
    if previous > attempts:
        raise ValueError("production worker attempt count cannot decrease")
    shard.mkdir(parents=True, exist_ok=True)
    _atomic_json(shard / f"attempt.{stage.casefold()}.json", {"attempts": attempts})


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(value), stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


def _csv(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, list) and all(isinstance(part, str) for part in value):
        return tuple(cast(str, part).strip() for part in value if cast(str, part).strip())
    raise ValueError("production model ids must be a list or comma-separated text")


def _looks_like_resource_failure(exc: BaseException) -> bool:
    text = str(exc).casefold()
    return any(marker in text for marker in ("cuda", "memory", "allocator", "resource"))
