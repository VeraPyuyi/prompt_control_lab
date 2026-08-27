"""Shared-capacity orchestration for the three-model prompt-control Pilot.

The supervisor owns only operational scheduling.  Scientific work remains in
the existing model worker, each worker writes one model-scoped shard, and the
canonical evidence tree is merged only after every declared model is terminal.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, cast

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_hf import model_slug
from promptcontrollab.prompt_control_shared_gpu import (
    SharedAdmission,
    SharedGpuPolicy,
    boundary_stop_reason,
)

_TERMINAL_LIFECYCLES = frozenset({"COMPLETE", "INCONCLUSIVE", "FAILED"})
_FAILURE_KINDS = frozenset(
    {"none", "resource", "environment", "scientific", "evidence", "capability"}
)
_RETRYABLE_FAILURE_KINDS = frozenset({"resource", "environment"})
_MODEL_ENVIRONMENT_NAMES = {
    "ibm-granite/granite-4.1-8b": "granite",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "ministral",
    "Qwen/Qwen3.5-9B": "qwen35",
}
_RUNTIME_PROFILE_FIELDS = frozenset(
    {
        "model_id",
        "software_environment",
        "gpu_index",
        "memory_policy",
        "tasks",
        "peak_allocated_mib",
        "peak_reserved_mib",
        "elapsed_seconds",
        "identity_max_error",
        "finite",
        "eligible",
        "reason",
    }
)
_RUNTIME_PROFILE_TASK_FIELDS = frozenset(
    {
        "task",
        "peak_allocated_mib",
        "peak_reserved_mib",
        "elapsed_seconds",
        "identity_max_error",
        "finite",
        "eligible",
        "reason",
    }
)
_RUNTIME_PROFILE_ENVIRONMENT_FIELDS = frozenset(
    {"python", "pytorch", "transformers", "cuda", "dtype", "quantization"}
)
_RUNTIME_PROFILE_POLICY_FIELDS = frozenset(
    {
        "mode",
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
    }
)


class SharedSupervisorSpec(Protocol):
    @property
    def execution_mode(self) -> str: ...

    @property
    def experiment_id(self) -> str: ...

    @property
    def evidence_dir(self) -> Path | None: ...

    @property
    def protocol_groups(self) -> Mapping[str, JsonDict]: ...

    def protocol_dict(self) -> JsonDict: ...


class SupervisorLease(Protocol):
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
class WorkerResult:
    """One semantic worker outcome with resource and science kept separate."""

    model_id: str
    lifecycle_status: str
    failure_kind: str
    reason: str
    attempts_consumed: int = 0

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("worker result model_id must be non-empty")
        if self.lifecycle_status not in {
            "COMPLETE",
            "PREEMPTED",
            "FAILED",
            "INCONCLUSIVE",
        }:
            raise ValueError("worker result lifecycle status is invalid")
        if self.failure_kind not in _FAILURE_KINDS:
            raise ValueError("worker result failure kind is invalid")
        if not self.reason.strip():
            raise ValueError("worker result reason must be non-empty")
        if (
            isinstance(self.attempts_consumed, bool)
            or not isinstance(self.attempts_consumed, int)
            or not 0 <= self.attempts_consumed <= 2
        ):
            raise ValueError("worker attempts consumed must be 0, 1, or 2")
        if self.lifecycle_status == "PREEMPTED" and self.failure_kind != "resource":
            raise ValueError("preemption is reserved for shared resource pressure")
        if self.lifecycle_status == "COMPLETE" and self.failure_kind != "none":
            raise ValueError("a complete worker cannot carry a failure kind")

    @classmethod
    def complete(cls, model_id: str) -> WorkerResult:
        return cls(model_id, "COMPLETE", "none", "complete")

    @classmethod
    def preempted(cls, model_id: str, reason: str) -> WorkerResult:
        return cls(model_id, "PREEMPTED", "resource", reason)

    @classmethod
    def failed(
        cls,
        model_id: str,
        failure_kind: str,
        reason: str,
        *,
        attempts_consumed: int = 0,
    ) -> WorkerResult:
        return cls(model_id, "FAILED", failure_kind, reason, attempts_consumed)

    @property
    def terminal(self) -> bool:
        return self.lifecycle_status in _TERMINAL_LIFECYCLES


@dataclass(frozen=True, slots=True)
class WorkerLaunch:
    """Closed supervisor-owned launch description for one model process."""

    model_id: str
    gpu_index: int
    evidence_dir: Path
    budget_path: Path
    spec_path: Path
    out_dir: Path
    python_executable: Path | None = None
    resource_attempt: int = 0
    execution_attempt: int = 1

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("worker launch model_id must be non-empty")
        if isinstance(self.gpu_index, bool) or self.gpu_index < 0:
            raise ValueError("worker launch GPU index must be non-negative")
        if self.resource_attempt not in {0, 1}:
            raise ValueError("worker resource attempt must be 0 or 1")
        if self.execution_attempt != 1:
            raise ValueError("shared Pilot execution attempt must be 1")
        for name, path in (
            ("evidence_dir", self.evidence_dir),
            ("budget_path", self.budget_path),
            ("spec_path", self.spec_path),
            ("out_dir", self.out_dir),
        ):
            if not path.is_absolute():
                raise ValueError(f"worker launch {name} must be absolute")
        if self.python_executable is not None and not self.python_executable.is_absolute():
            raise ValueError("worker launch python_executable must be absolute")

    @property
    def environment(self) -> dict[str, str]:
        """Return only the reviewed worker overrides plus CUDA visibility."""

        return {
            "CUDA_VISIBLE_DEVICES": str(self.gpu_index),
            "PCL_PILOT_MODEL_ID": self.model_id,
            "PCL_PILOT_EVIDENCE_DIR": str(self.evidence_dir),
            "PCL_PILOT_BUDGET_PATH": str(self.budget_path),
            "PCL_PILOT_EXECUTION_ATTEMPT": str(self.execution_attempt),
            "PCL_PILOT_DEFER_OUTPUTS": "1",
            "PCL_PILOT_GPU_INDEX": str(self.gpu_index),
        }


@dataclass(frozen=True)
class SharedSupervisorDependencies:
    """Injectable stateful boundaries used by the supervisor."""

    acquire_leases: Callable[
        [int, tuple[int, ...]], Sequence[SupervisorLease]
    ]
    profile_model: Callable[[str, int], Mapping[str, object]]
    inspect_worker: Callable[[str], WorkerResult | None]
    run_worker: Callable[[WorkerLaunch], WorkerResult]
    mark_terminal_model: Callable[[str, str], None]
    merge_worker_evidence: Callable[[], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class SharedSupervisorResult:
    terminal: bool
    lifecycle_status: str
    scientific_status: str
    reason: str
    merge_summary: JsonDict | None = None


def run_shared_prompt_control_supervisor(
    spec: SharedSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
    dependencies: SharedSupervisorDependencies | None = None,
) -> SharedSupervisorResult:
    """Profile, schedule, and merge one explicit shared-capacity Pilot."""

    _require_shared_mode(spec)
    if spec.execution_mode not in {"pilot_smoke", "pilot_training"}:
        raise ValueError("shared supervisor requires a Pilot execution mode")
    if spec.evidence_dir is None:
        raise ValueError("shared supervisor requires evidence_dir")
    model_ids = _model_ids(spec)
    policy = _shared_policy(spec)
    maximum_parallel = _required_positive_int(policy, "maximum_parallel_models")
    if maximum_parallel > 3:
        raise ValueError("shared supervisor cannot launch more than three models")

    canonical_root = spec.evidence_dir.resolve(strict=False)
    worker_root = Path(f"{canonical_root}.workers")
    absolute_spec = spec_path.resolve(strict=False)
    absolute_out = out_dir.resolve(strict=False)
    deps = dependencies or build_default_shared_supervisor_dependencies(
        spec,
        spec_path=absolute_spec,
        out_dir=absolute_out,
    )

    terminal: dict[str, WorkerResult] = {}
    eligible: list[str] = []
    pinned_gpu: dict[str, int] = {}
    resource_attempts: dict[str, int] = {model_id: 0 for model_id in model_ids}

    for model_id in model_ids:
        existing = deps.inspect_worker(model_id)
        if existing is not None:
            if (
                existing.failure_kind in _RETRYABLE_FAILURE_KINDS
                and existing.lifecycle_status == "FAILED"
                and existing.attempts_consumed < 2
            ):
                resource_attempts[model_id] = existing.attempts_consumed
            elif existing.terminal:
                terminal[model_id] = existing
                continue
        try:
            leases = _sorted_distinct_leases(deps.acquire_leases(1, ()), limit=1)
        except TimeoutError:
            return _waiting_result(existing_results=terminal.values())
        lease = leases[0]
        with lease:
            profile = dict(deps.profile_model(model_id, lease.gpu_index))
        if profile.get("model_id") != model_id:
            raise ValueError("runtime profile model does not match the scheduled model")
        if profile.get("gpu_index") != lease.gpu_index:
            raise ValueError("runtime profile GPU does not match the scheduled GPU")
        if profile.get("eligible") is True:
            eligible.append(model_id)
            continue
        reason = profile.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("ineligible runtime profile requires a semantic reason")
        deps.mark_terminal_model(model_id, reason)
        terminal[model_id] = WorkerResult(
            model_id,
            "INCONCLUSIVE",
            "capability",
            reason,
        )

    pending = list(eligible)
    while pending:
        window = pending[:maximum_parallel]
        candidates = [
            *[model_id for model_id in window if model_id in pinned_gpu],
            *[model_id for model_id in window if model_id not in pinned_gpu],
        ]
        remaining = pending[maximum_parallel:]
        preferred = tuple(
            pinned_gpu[model_id] for model_id in candidates if model_id in pinned_gpu
        )
        try:
            leases = _sorted_distinct_leases(
                deps.acquire_leases(len(candidates), preferred),
                limit=len(candidates),
            )
        except TimeoutError:
            return _waiting_result(existing_results=terminal.values(), preempted=bool(preferred))
        selected = candidates[: len(leases)]
        assignments = list(zip(selected, leases, strict=True))
        launches = {
            model_id: WorkerLaunch(
                model_id=model_id,
                gpu_index=lease.gpu_index,
                evidence_dir=(worker_root / model_slug(model_id)).resolve(strict=False),
                budget_path=(canonical_root / "runtime_budget.json").resolve(strict=False),
                spec_path=absolute_spec,
                out_dir=absolute_out,
                resource_attempt=resource_attempts[model_id],
            )
            for model_id, lease in assignments
        }
        round_results = _run_worker_round(deps, assignments, launches)
        pending = [*candidates[len(assignments) :], *remaining]
        for model_id in selected:
            result = round_results[model_id]
            if result.model_id != model_id:
                raise ValueError("worker returned an outcome for a different model")
            launch = launches[model_id]
            if result.lifecycle_status == "PREEMPTED":
                pinned_gpu[model_id] = launch.gpu_index
                pending.append(model_id)
                continue
            if result.lifecycle_status == "COMPLETE":
                terminal[model_id] = result
                continue
            if (
                result.failure_kind in _RETRYABLE_FAILURE_KINDS
                and resource_attempts[model_id] == 0
            ):
                resource_attempts[model_id] = 1
                pinned_gpu[model_id] = launch.gpu_index
                pending.append(model_id)
                continue
            deps.mark_terminal_model(model_id, result.reason)
            terminal[model_id] = WorkerResult(
                model_id,
                "INCONCLUSIVE",
                result.failure_kind,
                result.reason,
            )

    if set(terminal) != set(model_ids):
        return _waiting_result(existing_results=terminal.values())
    merge = dict(deps.merge_worker_evidence())
    scientific = str(merge.get("scientific_status", "INCONCLUSIVE"))
    if scientific == "SUPPORTED_WITHIN_SCOPE":
        raise ValueError("Pilot merge cannot produce SUPPORTED_WITHIN_SCOPE")
    if scientific not in {"INVALID", "DESCRIPTIVE_ONLY", "INCONCLUSIVE", "FALSIFIED"}:
        raise ValueError("Pilot merge returned an invalid scientific status")
    lifecycle = str(merge.get("lifecycle_status", "COMPLETE"))
    return SharedSupervisorResult(
        terminal=True,
        lifecycle_status=lifecycle,
        scientific_status=scientific,
        reason="All declared shared-capacity model workers reached terminal states.",
        merge_summary=dict(merge),
    )


def _run_worker_round(
    deps: SharedSupervisorDependencies,
    assignments: Sequence[tuple[str, SupervisorLease]],
    launches: Mapping[str, WorkerLaunch],
) -> dict[str, WorkerResult]:
    results: dict[str, WorkerResult] = {}
    with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
        futures = {
            pool.submit(_run_worker_under_lease, deps, lease, launches[model_id]): model_id
            for model_id, lease in assignments
        }
        for future in as_completed(futures):
            model_id = futures[future]
            try:
                results[model_id] = future.result()
            except (OSError, RuntimeError) as exc:
                results[model_id] = WorkerResult.failed(
                    model_id,
                    "environment",
                    _semantic_exception_reason(exc),
                )
    return results


def _run_worker_under_lease(
    deps: SharedSupervisorDependencies,
    lease: SupervisorLease,
    launch: WorkerLaunch,
) -> WorkerResult:
    with lease:
        return deps.run_worker(launch)


def _sorted_distinct_leases(
    leases: Sequence[SupervisorLease], *, limit: int
) -> tuple[SupervisorLease, ...]:
    if not leases:
        raise TimeoutError("shared admission returned no devices")
    ordered = sorted(
        leases,
        key=lambda lease: (
            -int(lease.admission.launch_free_memory_mib),
            float(lease.admission.utilization_median_percent),
            lease.gpu_index,
        ),
    )[: min(limit, len(leases))]
    if len({lease.gpu_index for lease in ordered}) != len(ordered):
        for lease in leases:
            lease.__exit__(None, None, None)
        raise ValueError("shared supervisor requires distinct GPU leases")
    unused = [lease for lease in leases if all(lease is not item for item in ordered)]
    for lease in unused:
        lease.__exit__(None, None, None)
    return tuple(ordered)


def _waiting_result(
    *,
    existing_results: Sequence[WorkerResult] | Any,
    preempted: bool = False,
) -> SharedSupervisorResult:
    del existing_results
    return SharedSupervisorResult(
        terminal=False,
        lifecycle_status="PREEMPTED" if preempted else "QUEUED",
        scientific_status="INCONCLUSIVE",
        reason=(
            "A preempted model is waiting for its original GPU to pass admission."
            if preempted
            else "Shared-capacity admission is not currently available; models remain queued."
        ),
    )


def _model_ids(spec: SharedSupervisorSpec) -> tuple[str, ...]:
    raw = spec.protocol_groups.get("models", {}).get("ids")
    if not isinstance(raw, str):
        raise ValueError("shared supervisor requires comma-separated model ids")
    model_ids = tuple(value.strip() for value in raw.split(",") if value.strip())
    if len(model_ids) != 3 or len(set(model_ids)) != 3:
        raise ValueError("shared supervisor requires the frozen three-model panel")
    return model_ids


def _shared_policy(spec: SharedSupervisorSpec) -> Mapping[str, object]:
    policy = spec.protocol_groups.get("runtime", {}).get("gpu_sharing")
    if not isinstance(policy, Mapping):
        raise ValueError("shared-capacity policy is not configured")
    return policy


def _require_shared_mode(spec: SharedSupervisorSpec) -> None:
    if _shared_policy(spec).get("mode") != "shared_capacity":
        raise ValueError("shared supervisor requires mode=shared_capacity")


def _required_positive_int(value: Mapping[str, object], name: str) -> int:
    raw = value.get(name)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"shared supervisor policy {name} must be a positive integer")
    return raw


def _semantic_exception_reason(exc: BaseException) -> str:
    text = str(exc).casefold()
    if "memory" in text or "cuda" in text or "resource" in text:
        return "resource_or_environment_failure"
    return "worker_environment_failure"


def launch_model_worker_process(
    launch: WorkerLaunch,
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    inspect: Callable[[str], WorkerResult | None],
    base_environment: Mapping[str, str] | None = None,
) -> WorkerResult:
    """Launch one isolated worker through the sole public research entrypoint."""

    source_environment = dict(os.environ if base_environment is None else base_environment)
    environment = {
        key: value for key, value in source_environment.items() if not key.startswith("PCL_")
    }
    environment.update(launch.environment)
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
    completed = run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    if completed.returncode == 0:
        result = inspect(launch.model_id)
        if result is None:
            return WorkerResult.failed(
                launch.model_id,
                "evidence",
                "worker_exited_without_terminal_evidence",
            )
        return result
    diagnostic = f"{completed.stdout}\n{completed.stderr}".casefold()
    resource_markers = (
        "out of memory",
        "cuda",
        "allocator",
        "memory cap",
        "resource exhausted",
    )
    kind = "resource" if any(marker in diagnostic for marker in resource_markers) else "environment"
    reason = (
        "resource_or_environment_failure"
        if kind == "resource"
        else "worker_environment_failure"
    )
    return WorkerResult.failed(
        launch.model_id,
        kind,
        reason,
        attempts_consumed=launch.resource_attempt + 1,
    )


def launch_model_profile_process(
    *,
    model_id: str,
    gpu_index: int,
    python_executable: Path,
    spec_path: Path,
    runtime_profile_root: Path,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    base_environment: Mapping[str, str] | None = None,
) -> Mapping[str, object]:
    """Run one compatibility profile before CUDA exists in the parent process."""

    for name, path in (
        ("python_executable", python_executable),
        ("spec_path", spec_path),
        ("runtime_profile_root", runtime_profile_root),
    ):
        if not path.is_absolute():
            raise ValueError(f"profile launch {name} must be absolute")
    if not python_executable.is_file():
        return _profile_failure(model_id, gpu_index, "model_environment_unavailable")
    source_environment = dict(os.environ if base_environment is None else base_environment)
    environment = {
        key: value for key, value in source_environment.items() if not key.startswith("PCL_")
    }
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    command = [
        str(python_executable),
        "-m",
        "promptcontrollab.prompt_control_shared_supervisor",
        "_profile-model",
        "--spec",
        str(spec_path),
        "--model",
        model_id,
        "--gpu-index",
        str(gpu_index),
        "--runtime-profile-root",
        str(runtime_profile_root),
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
        return _profile_failure(model_id, gpu_index, "profile_process_failed")
    if completed.returncode != 0:
        return _profile_failure(model_id, gpu_index, "profile_process_failed")
    profile_path = runtime_profile_root / model_slug(model_id) / "profile.json"
    try:
        raw_profile = json.loads(profile_path.read_text(encoding="utf-8"))
        return _validate_runtime_profile(
            raw_profile,
            model_id=model_id,
            gpu_index=gpu_index,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return _profile_failure(model_id, gpu_index, "profile_artifact_invalid")


def _profile_failure(model_id: str, gpu_index: int, reason: str) -> Mapping[str, object]:
    return {
        "model_id": model_id,
        "gpu_index": gpu_index,
        "eligible": False,
        "reason": reason,
    }


def _validate_runtime_profile(
    value: object,
    *,
    model_id: str,
    gpu_index: int,
) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != _RUNTIME_PROFILE_FIELDS:
        raise ValueError("runtime profile fields do not match the allowlist")
    if value.get("model_id") != model_id or value.get("gpu_index") != gpu_index:
        raise ValueError("runtime profile assignment does not match its launch")
    if not isinstance(value.get("finite"), bool) or not isinstance(
        value.get("eligible"), bool
    ):
        raise ValueError("runtime profile status fields must be booleans")
    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("runtime profile reason must be non-empty")
    software = value.get("software_environment")
    if (
        not isinstance(software, dict)
        or set(software) != _RUNTIME_PROFILE_ENVIRONMENT_FIELDS
        or not all(isinstance(item, str) for item in software.values())
    ):
        raise ValueError("runtime profile software environment is invalid")
    policy = value.get("memory_policy")
    if not isinstance(policy, dict) or set(policy) != _RUNTIME_PROFILE_POLICY_FIELDS:
        raise ValueError("runtime profile memory policy is invalid")
    tasks = value.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 2:
        raise ValueError("runtime profile must contain two task probes")
    task_names: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != _RUNTIME_PROFILE_TASK_FIELDS:
            raise ValueError("runtime task profile fields do not match the allowlist")
        task_name = task.get("task")
        task_reason = task.get("reason")
        if task_name not in {"ecqa", "math"} or not isinstance(task_reason, str):
            raise ValueError("runtime task profile identity is invalid")
        if not isinstance(task.get("finite"), bool) or not isinstance(
            task.get("eligible"), bool
        ):
            raise ValueError("runtime task profile status fields must be booleans")
        task_names.add(cast(str, task_name))
    if task_names != {"ecqa", "math"}:
        raise ValueError("runtime profile task probes must be distinct")
    return cast(Mapping[str, object], value)


def build_shared_worker_dependencies(
    spec: SharedSupervisorSpec,
    *,
    base_dependencies: Any | None = None,
    worker_context: Any | None = None,
    snapshot: Callable[[], Sequence[Any]] | None = None,
    apply_memory_cap: Callable[..., float] | None = None,
    meter_factory: Callable[[Path], Any] | None = None,
    adapter_cleanup: Callable[[Any], None] | None = None,
) -> Any:
    """Build a worker runtime that trusts only its held parent lease.

    The parent supervisor owns the physical-GPU lock.  This child applies and
    verifies its cap before model loading, meters the canonical aggregate
    budget, and checks stable co-tenancy only at declared executor boundaries.
    """

    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        build_default_pilot_dependencies,
        resolve_pilot_worker_context,
    )
    from promptcontrollab.prompt_control_pilot_runtime import (
        PersistentGpuBudgetMeter,
        apply_torch_process_memory_cap,
        system_gpu_snapshot,
    )

    context = worker_context or resolve_pilot_worker_context(spec)
    if context is None:
        raise ValueError("shared worker dependencies require a validated worker context")
    base = base_dependencies or build_default_pilot_dependencies(spec)
    runtime = _SharedModelWorkerRuntime(
        spec,
        base_dependencies=base,
        worker_context=context,
        snapshot=snapshot or system_gpu_snapshot,
        apply_memory_cap=apply_memory_cap or apply_torch_process_memory_cap,
        meter_factory=meter_factory or (lambda path: PersistentGpuBudgetMeter(path)),
        adapter_cleanup=adapter_cleanup or _default_adapter_cleanup,
    )
    return PilotExecutionDependencies(
        prepare_model=base.prepare_model,
        acquire_adapter=base.acquire_adapter,
        load_manifest=base.load_manifest,
        adapter_session=runtime.adapter_session,
        pre_batch_boundary=runtime.pre_batch_boundary,
        repair_train=base.repair_train,
    )


class _SharedModelWorkerRuntime:
    def __init__(
        self,
        spec: SharedSupervisorSpec,
        *,
        base_dependencies: Any,
        worker_context: Any,
        snapshot: Callable[[], Sequence[Any]],
        apply_memory_cap: Callable[..., float],
        meter_factory: Callable[[Path], Any],
        adapter_cleanup: Callable[[Any], None],
    ) -> None:
        self.policy = _policy_from_spec(spec)
        self.base = base_dependencies
        self.context = worker_context
        self.snapshot = snapshot
        self.apply_memory_cap = apply_memory_cap
        self.meter_factory = meter_factory
        self.adapter_cleanup = adapter_cleanup
        self._baseline: Any | None = None
        self._meter: Any | None = None

    @contextmanager
    def adapter_session(self, model_id: str) -> Any:
        from promptcontrollab.prompt_control_pilot_runtime import to_shared_gpu_reading

        if model_id != self.context.model_id:
            raise ValueError("shared worker adapter model does not match its assignment")
        if self._meter is not None:
            raise RuntimeError("shared worker already has an active adapter session")
        reading = _reading_for_gpu(self.snapshot(), self.context.gpu_index)
        shared = to_shared_gpu_reading(reading, pcl_lease_held=False)
        _require_point_safe(shared, self.policy)
        cap = min(
            self.policy.process_memory_cap_mib,
            shared.free_memory_mib - self.policy.reserve_memory_mib,
        )
        if cap != self.policy.process_memory_cap_mib:
            raise RuntimeError("the fixed shared process memory cap is unavailable")

        previous_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.context.gpu_index)
        adapter: Any | None = None
        meter = self.meter_factory(self.context.budget_path)
        meter_started = False
        try:
            self.apply_memory_cap(
                total_memory_mib=shared.total_memory_mib,
                cap_mib=cap,
                device=0,
            )
            meter.start()
            meter_started = True
            self._meter = meter
            self._baseline = SharedAdmission(
                gpu_index=shared.index,
                admitted_at=0.0,
                launch_free_memory_mib=shared.free_memory_mib,
                baseline_external_memory_mib=shared.external_memory_mib,
                baseline_external_process_handles=shared.external_process_handles,
                process_cap_mib=cap,
                utilization_median_percent=float(
                    max(shared.gpu_util_percent, shared.memory_util_percent)
                ),
                utilization_peak_percent=max(
                    shared.gpu_util_percent, shared.memory_util_percent
                ),
            )
            adapter = self.base.acquire_adapter(model_id)
            yield adapter
        finally:
            try:
                if adapter is not None:
                    self.adapter_cleanup(adapter)
            finally:
                self._baseline = None
                self._meter = None
                if meter_started:
                    meter.close()
                if previous_visible is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous_visible

    def pre_batch_boundary(self) -> None:
        from promptcontrollab.prompt_control_pilot_runtime import (
            ExternalGpuJob,
            to_shared_gpu_reading,
        )

        if self._baseline is None or self._meter is None:
            raise RuntimeError("shared worker boundary check has no active session")
        try:
            self._meter.checkpoint()
        except RuntimeError as exc:
            raise ExternalGpuJob("gpu_time_budget_boundary") from exc
        reading = _reading_for_gpu(self.snapshot(), self.context.gpu_index)
        shared = to_shared_gpu_reading(reading, pcl_lease_held=False)
        reason = boundary_stop_reason(self._baseline, shared, self.policy)
        if reason is not None:
            raise ExternalGpuJob(reason)


def _default_adapter_cleanup(adapter: Any) -> None:
    del adapter
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_terminal_model_shard(
    shard: Path,
    *,
    model_id: str,
    canonical_protocol: Mapping[str, object],
    reason: str,
) -> None:
    """Publish a model-scoped operational terminal marker without public output."""

    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore

    if not reason.strip():
        raise ValueError("terminal model reason must be non-empty")
    protocol = dict(canonical_protocol)
    protocol["worker_scope"] = {
        "model_id": model_id,
        "evidence_scope": "model_only",
        "deferred_outputs": True,
    }
    store = PromptControlEvidenceStore(shard, assigned_model_id=model_id)
    store.initialize(protocol)
    unavailable = {
        "model_id": model_id,
        "task_id": "model",
        "seed": 0,
        "event": "MODEL_UNAVAILABLE",
        "payload": {"reason": reason},
        "execution_attempt": 1,
    }
    prior = tuple(store.read_records())
    existing = [record for record in prior if record.get("event") == "MODEL_UNAVAILABLE"]
    if existing and existing != [unavailable]:
        raise ValueError("terminal model shard contains conflicting availability evidence")
    if not existing:
        store.append_record(unavailable)
    state = store.queue_run(model_id, "model-availability", 0)
    if state.lifecycle_status.value != "COMPLETE":
        handle = store.begin_run(model_id, "model-availability", 0)
        store.write_run_json(
            handle,
            "result.json",
            {"operational_status": "INCONCLUSIVE", "reason": reason},
        )
        store.complete_run(handle)
    store.set_scientific_status(
        "INCONCLUSIVE",
        reason="The model is operationally unavailable under the fixed shared policy.",
    )


def inspect_worker_shard(shard: Path, *, model_id: str) -> WorkerResult | None:
    """Classify one shard without turning scientific failures into preemption."""

    if not shard.exists():
        return None
    from promptcontrollab.prompt_control_evidence import (
        PromptControlEvidenceStore,
        RunLifecycleStatus,
    )

    try:
        store = PromptControlEvidenceStore.open(shard, assigned_model_id=model_id)
        states = store.recover()
        status = store.read_pilot_status()
        records = store.read_records()
    except (OSError, RuntimeError, TypeError, ValueError):
        return WorkerResult.failed(model_id, "evidence", "worker_evidence_invalid")
    scientific = str(status.get("scientific_status"))
    if scientific == "INVALID":
        return WorkerResult.failed(model_id, "scientific", "scientific_gate_invalid")
    if any(state.lifecycle_status is RunLifecycleStatus.PREEMPTED for state in states):
        return WorkerResult.preempted(model_id, "shared_pressure")
    failed = [state for state in states if state.lifecycle_status is RunLifecycleStatus.FAILED]
    if failed:
        reason_text = " ".join(str(state.reason or "") for state in failed).casefold()
        kind = (
            "resource"
            if any(word in reason_text for word in ("memory", "cuda", "resource"))
            else "environment"
        )
        return WorkerResult.failed(
            model_id,
            kind,
            "resource_or_environment_failure",
            attempts_consumed=_worker_attempts_consumed(shard),
        )
    if states and all(
        state.lifecycle_status is RunLifecycleStatus.COMPLETE for state in states
    ):
        return WorkerResult.complete(model_id)
    terminal_events = {"CAPABILITY_MISSING", "MODEL_UNAVAILABLE"}
    if any(record.get("event") in terminal_events for record in records):
        return WorkerResult(
            model_id,
            "INCONCLUSIVE",
            "capability",
            "model_capability_or_runtime_unavailable",
        )
    return None


def _worker_attempts_consumed(shard: Path) -> int:
    attempts = 0
    for path in shard.rglob("attempt.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        raw = value.get("attempts") if isinstance(value, Mapping) else None
        if isinstance(raw, int) and not isinstance(raw, bool):
            attempts = max(attempts, raw)
    return min(2, attempts)


def _policy_from_spec(spec: SharedSupervisorSpec) -> SharedGpuPolicy:
    raw = _shared_policy(spec)
    expected = {
        "mode",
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
    }
    if set(raw) != expected or raw.get("mode") != "shared_capacity":
        raise ValueError("shared worker requires the closed shared-capacity policy")
    return SharedGpuPolicy(
        **{key: cast(int, raw[key]) for key in expected - {"mode"}}
    )


def _reading_for_gpu(readings: Sequence[Any], gpu_index: int) -> Any:
    matches = [reading for reading in readings if reading.index == gpu_index]
    if len(matches) != 1:
        raise RuntimeError("assigned GPU telemetry is missing or ambiguous")
    return matches[0]


def _require_point_safe(reading: Any, policy: SharedGpuPolicy) -> None:
    known = {"enabled", "disabled", "not_supported", "n/a"}
    if (
        reading.free_memory_mib < policy.minimum_free_memory_mib
        or max(reading.gpu_util_percent, reading.memory_util_percent)
        > policy.maximum_peak_utilization_percent
        or reading.mps_mode.strip().casefold() not in known
        or reading.mig_mode.strip().casefold() not in known
        or reading.compute_mode.strip().casefold() != "default"
        or reading.health.strip().casefold() != "ok"
    ):
        raise RuntimeError("shared GPU failed the launch-time admission recheck")


def _instantaneous_candidate_indices(
    readings: Sequence[Any], *, policy: SharedGpuPolicy
) -> set[int]:
    from promptcontrollab.prompt_control_pilot_runtime import to_shared_gpu_reading

    candidates: set[int] = set()
    for raw in readings:
        try:
            reading = to_shared_gpu_reading(raw, pcl_lease_held=False)
            _require_point_safe(reading, policy)
        except (RuntimeError, TypeError, ValueError):
            continue
        if (
            reading.free_memory_mib - policy.reserve_memory_mib
            >= policy.process_memory_cap_mib
            and max(reading.gpu_util_percent, reading.memory_util_percent)
            <= policy.maximum_median_utilization_percent
        ):
            candidates.add(reading.index)
    return candidates


def build_default_shared_supervisor_dependencies(
    spec: SharedSupervisorSpec,
    *,
    spec_path: Path,
    out_dir: Path,
) -> SharedSupervisorDependencies:
    """Build the real system boundaries lazily to keep imports and tests light."""

    runtime = _DefaultSharedSupervisorRuntime(spec, spec_path=spec_path, out_dir=out_dir)
    return SharedSupervisorDependencies(
        acquire_leases=runtime.acquire_leases,
        profile_model=runtime.profile_model,
        inspect_worker=runtime.inspect_worker,
        run_worker=runtime.run_worker,
        mark_terminal_model=runtime.mark_terminal_model,
        merge_worker_evidence=runtime.merge_worker_evidence,
    )


class _DefaultSharedSupervisorRuntime:
    """System-backed admission, profiling, worker launch, and evidence merge."""

    def __init__(
        self,
        spec: SharedSupervisorSpec,
        *,
        spec_path: Path,
        out_dir: Path,
        run_process: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        base_environment: Mapping[str, str] | None = None,
    ) -> None:
        self.spec = spec
        self.spec_path = spec_path
        self.out_dir = out_dir
        if spec.evidence_dir is None:
            raise ValueError("shared supervisor requires evidence_dir")
        self.canonical_root = spec.evidence_dir.resolve(strict=False)
        self.worker_root = Path(f"{self.canonical_root}.workers")
        evidence_parent = self.canonical_root.parent
        self.pilot_root = (
            evidence_parent.parent
            if evidence_parent.name.casefold() == "evidence"
            else evidence_parent
        )
        self.profile_root = self.pilot_root / "runtime_profiles"
        self.run_process = run_process or subprocess.run
        self.base_environment = base_environment
        self.lock_root = Path(
            os.environ.get("PCL_PILOT_LOCK_DIR", "/tmp/pcl-pilot-locks")
        )
        from promptcontrollab.prompt_control_pilot_executor import (
            build_default_pilot_dependencies,
        )

        self.base_dependencies = build_default_pilot_dependencies(spec)
        self.manifests: dict[str, Any] = {}
        self.leases_by_index: dict[int, SupervisorLease] = {}

    def acquire_leases(
        self, requested: int, preferred: tuple[int, ...]
    ) -> Sequence[SupervisorLease]:
        from promptcontrollab.prompt_control_pilot_runtime import (
            acquire_shared_gpu_leases,
            system_gpu_snapshot,
        )

        snapshot = tuple(system_gpu_snapshot())
        candidate_indices = _instantaneous_candidate_indices(
            snapshot,
            policy=_policy_from_spec(self.spec),
        )
        if preferred and not set(preferred).issubset(candidate_indices):
            raise TimeoutError("the bound GPU is not currently admission-eligible")
        candidate_count = len(candidate_indices)
        if candidate_count == 0:
            raise TimeoutError("no shared GPU is currently point-eligible")
        acquire_count = min(requested, candidate_count)
        if preferred:
            acquire_count = candidate_count
        policy = _policy_from_spec(self.spec)
        leases = acquire_shared_gpu_leases(
            lock_root=self.lock_root,
            snapshot=system_gpu_snapshot,
            monotonic=time.monotonic,
            sleep=time.sleep,
            total_deadline_seconds=float(
                policy.admission_window_seconds + 2 * policy.poll_seconds
            ),
            policy=policy,
            requested=acquire_count,
        )
        selected: tuple[SupervisorLease, ...]
        if preferred:
            preferred_set = set(preferred)
            selected = tuple(
                lease for lease in leases if lease.gpu_index in preferred_set
            )
            for acquired_lease in leases:
                if acquired_lease.gpu_index not in preferred_set:
                    acquired_lease.__exit__(None, None, None)
            if len(selected) != len(preferred_set):
                for selected_lease in selected:
                    selected_lease.__exit__(None, None, None)
                raise TimeoutError("the bound GPU did not complete shared admission")
        else:
            selected = cast(tuple[SupervisorLease, ...], leases)
        self.leases_by_index.update({lease.gpu_index: lease for lease in selected})
        return selected

    def profile_model(self, model_id: str, gpu_index: int) -> Mapping[str, object]:
        try:
            python_executable = self._model_python_executable(model_id)
        except (OSError, ValueError):
            return _profile_failure(
                model_id,
                gpu_index,
                "model_environment_unavailable",
            )
        return launch_model_profile_process(
            model_id=model_id,
            gpu_index=gpu_index,
            python_executable=python_executable,
            spec_path=self.spec_path,
            runtime_profile_root=self.profile_root,
            run=self.run_process,
            base_environment=self.base_environment,
        )

    def inspect_worker(self, model_id: str) -> WorkerResult | None:
        return inspect_worker_shard(
            self.worker_root / model_slug(model_id),
            model_id=model_id,
        )

    def run_worker(self, launch: WorkerLaunch) -> WorkerResult:
        try:
            isolated_launch = replace(
                launch,
                python_executable=self._model_python_executable(launch.model_id),
            )
        except (OSError, ValueError):
            return WorkerResult.failed(
                launch.model_id,
                "environment",
                "model_environment_unavailable",
                attempts_consumed=launch.resource_attempt + 1,
            )
        return launch_model_worker_process(
            isolated_launch,
            run=self.run_process,
            inspect=lambda model_id: self.inspect_worker(model_id),
            base_environment=self.base_environment,
        )

    def _model_python_executable(self, model_id: str) -> Path:
        environment_name = _MODEL_ENVIRONMENT_NAMES.get(model_id)
        if environment_name is None:
            raise ValueError("model has no declared isolated environment")
        executable = (
            self.pilot_root / "envs" / environment_name / "bin" / "python"
        ).resolve(strict=False)
        if not executable.is_file():
            raise FileNotFoundError("declared isolated model environment is unavailable")
        return executable

    def mark_terminal_model(self, model_id: str, reason: str) -> None:
        write_terminal_model_shard(
            self.worker_root / model_slug(model_id),
            model_id=model_id,
            canonical_protocol=self._canonical_protocol(),
            reason=reason,
        )

    def merge_worker_evidence(self) -> Mapping[str, object]:
        from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

        model_ids = _model_ids(self.spec)
        return cast(
            Mapping[str, object],
            merge_worker_shards(
                self.canonical_root,
                self.worker_root,
                {
                    model_id: self.worker_root / model_slug(model_id)
                    for model_id in model_ids
                },
                self._canonical_protocol(),
            ),
        )

    def _canonical_protocol(self) -> JsonDict:
        for model_id in _model_ids(self.spec):
            protocol_path = self.worker_root / model_slug(model_id) / "protocol.json"
            if protocol_path.is_file():
                value = json.loads(protocol_path.read_text(encoding="utf-8"))
                if not isinstance(value, dict):
                    raise ValueError("worker protocol must be an object")
                value.pop("worker_scope", None)
                return cast(JsonDict, value)
        if not self.manifests:
            self.manifests = {
                task: self.base_dependencies.load_manifest(task)
                for task in ("ecqa", "math")
            }
        from promptcontrollab.prompt_control_pilot_executor import (
            _enriched_pilot_protocol,
        )

        raw_seeds = self.spec.protocol_groups.get("training", {}).get("seeds")
        if not isinstance(raw_seeds, str):
            raise ValueError("Pilot training seeds must be comma-separated")
        seeds = tuple(int(value.strip()) for value in raw_seeds.split(",") if value.strip())
        if self.spec.execution_mode == "pilot_smoke":
            seeds = seeds[:1]
        return _enriched_pilot_protocol(
            self.spec,
            manifests=self.manifests,
            seeds=seeds,
        )


class _ProfileBudgetMeter:
    """Keep compatibility probes outside the scientific worker budget store."""

    def start(self) -> _ProfileBudgetMeter:
        return self

    def checkpoint(self) -> float:
        return 0.0

    def close(self) -> float:
        return 0.0


def _execute_private_model_profile(
    *,
    spec_path: Path,
    model_id: str,
    gpu_index: int,
    runtime_profile_root: Path,
) -> None:
    """Execute one model probe inside its already-isolated child process."""

    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu_index):
        raise ValueError("private profile process GPU visibility is not isolated")
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotWorkerContext,
        build_default_pilot_dependencies,
        profile_model_runtime,
    )
    from promptcontrollab.prompt_control_pilot_runtime import (
        apply_torch_process_memory_cap,
        system_gpu_snapshot,
    )
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    spec = load_prompt_control_spec(spec_path)
    _require_shared_mode(spec)
    if model_id not in _model_ids(spec):
        raise ValueError("private profile model is not declared by the Pilot")
    if spec.evidence_dir is None:
        raise ValueError("private profile requires evidence_dir")
    canonical_root = spec.evidence_dir.resolve(strict=False)
    evidence_parent = canonical_root.parent
    pilot_root = (
        evidence_parent.parent
        if evidence_parent.name.casefold() == "evidence"
        else evidence_parent
    )
    expected_profile_root = (pilot_root / "runtime_profiles").resolve(strict=False)
    if runtime_profile_root.resolve(strict=False) != expected_profile_root:
        raise ValueError("private profile root is outside the deterministic Pilot layout")

    base = build_default_pilot_dependencies(spec)
    base.prepare_model(model_id)
    manifests = {task: base.load_manifest(task) for task in ("ecqa", "math")}
    context = PilotWorkerContext(
        model_id=model_id,
        evidence_dir=(Path(f"{canonical_root}.workers") / model_slug(model_id)).resolve(
            strict=False
        ),
        budget_path=(canonical_root / "runtime_budget.json").resolve(strict=False),
        execution_attempt=1,
        gpu_index=gpu_index,
    )
    dependencies = build_shared_worker_dependencies(
        spec,
        base_dependencies=base,
        worker_context=context,
        snapshot=system_gpu_snapshot,
        apply_memory_cap=apply_torch_process_memory_cap,
        meter_factory=lambda path: _ProfileBudgetMeter(),
    )
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for shared runtime profiling") from exc
    if dependencies.adapter_session is None:
        raise RuntimeError("private profile adapter session is unavailable")
    profile = profile_model_runtime(
        spec,
        model_id,
        adapter_session_factory=dependencies.adapter_session,
        manifests=manifests,
        gpu_index=gpu_index,
        runtime_profile_root=runtime_profile_root,
        reset_peak_memory=lambda _index: torch.cuda.reset_peak_memory_stats(0),
        synchronize=lambda _index: torch.cuda.synchronize(0),
        peak_allocated_bytes=lambda _index: torch.cuda.max_memory_allocated(0),
        peak_reserved_bytes=lambda _index: torch.cuda.max_memory_reserved(0),
    )
    _validate_runtime_profile(profile, model_id=model_id, gpu_index=gpu_index)


def _private_module_main(argv: Sequence[str] | None = None) -> int:
    import argparse

    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] != "_profile-model":
        return 2
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu-index", required=True, type=int)
    parser.add_argument("--runtime-profile-root", required=True)
    parsed = parser.parse_args(arguments[1:])
    try:
        _execute_private_model_profile(
            spec_path=Path(parsed.spec).resolve(strict=False),
            model_id=str(parsed.model),
            gpu_index=int(parsed.gpu_index),
            runtime_profile_root=Path(parsed.runtime_profile_root).resolve(strict=False),
        )
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        if os.environ.get("PCL_PILOT_RAISE_PROFILE_ERRORS") == "1":
            raise
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as an isolated process
    raise SystemExit(_private_module_main())
