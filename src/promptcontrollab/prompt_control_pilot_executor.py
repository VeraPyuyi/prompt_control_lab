"""Executable, fail-closed orchestration for the three-model white-box Pilot.

The executor deliberately exposes injectable boundaries for downloads, GPU
leases, datasets, and adapters.  The default implementation can use the real
Hugging Face adapters, while unit tests exercise the exact training, recovery,
and evidence transitions without a network or accelerator.
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import os
import platform
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from importlib import metadata as importlib_metadata
from pathlib import Path
from statistics import NormalDist
from typing import Any, Protocol, cast

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_estimator import fit_empirical_subspace
from promptcontrollab.prompt_control_evidence import (
    PromptControlEvidenceStore,
    RunLifecycleStatus,
)
from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    Intervention,
    ReadoutSpec,
    load_whitebox_adapter,
    model_slug,
    supervised_sequence_length,
)
from promptcontrollab.prompt_control_pilot_data import (
    build_pilot_manifest,
    load_pilot_source_rows,
    select_longest_supervised_item,
)
from promptcontrollab.prompt_control_pilot_runtime import (
    ExclusiveFileLock,
    ExternalGpuJob,
    PersistentGpuBudgetLedger,
    acquire_gpu_lease,
    detect_scheduler,
    host_is_ready,
    raise_if_preempted,
    system_gpu_snapshot,
    system_host_capacity,
)
from promptcontrollab.prompt_control_repair import (
    REPAIR_AUXILIARY_GRADIENT_RATIO,
    REPAIR_LEARNING_RATE,
    REPAIR_UPDATES,
    build_repair_plan,
    select_random_family,
    wrong_repair_family,
)
from promptcontrollab.prompt_control_reporting import validate_semantic_provenance
from promptcontrollab.prompt_control_statistics import (
    GAUSS_LEGENDRE_ORDERS,
    RANDOM_BASELINE_COUNT,
    RIDGE_ALPHA_GRID,
    RIDGE_FEATURE_SCHEMA,
    RidgeCandidate,
    adaptive_gauss_legendre,
    aggregate_matched_rank_random_baselines,
    evaluate_multi_position_gate,
    evaluate_operating_point_gate,
    fit_standardized_ridge,
    gauss_legendre_nodes_weights,
    paired_token_normalized_tost,
    select_largest_joint_scale,
    select_one_standard_error,
)


class PilotSpec(Protocol):
    @property
    def execution_mode(self) -> str: ...

    @property
    def experiment_id(self) -> str: ...

    @property
    def evidence_dir(self) -> Path | None: ...

    @property
    def protocol_groups(self) -> Mapping[str, JsonDict]: ...

    def protocol_dict(self) -> JsonDict: ...


class PilotAdapter(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def capabilities(self) -> Any: ...

    @property
    def state_groups(self) -> Sequence[str]: ...

    def initialize_soft_prompt(self, *, prompt_length: int, seed: int) -> Any: ...

    def encode_supervised(self, user_text: str, assistant_gold: str) -> Any: ...

    def forward_soft_prompt(
        self,
        batch: Any,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        intervention: Any | None = None,
        compute_prompt_gradient: bool = True,
        compute_state_gradients: bool = False,
    ) -> Any: ...

    def check_intervention_controls(
        self,
        batch: Any,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        state_group: str,
        layer_index: int,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class FrozenTrainingRecipe:
    prompt_length: int = 8
    updates: int = 100
    learning_rate: float = 0.1
    weight_decay: float = 0.0
    effective_batch_size: int = 8
    gradient_clip_norm: float = 1.0
    checkpoint_steps: tuple[int, ...] = tuple(range(0, 101, 10))
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if self.prompt_length != 8:
            raise ValueError("Pilot prompt length is frozen at 8")
        if self.updates <= 0 or self.effective_batch_size <= 0:
            raise ValueError("updates and effective batch size must be positive")
        if not self.checkpoint_steps or self.checkpoint_steps[0] != 0:
            raise ValueError("checkpoint schedule must include step zero")
        if self.checkpoint_steps[-1] != self.updates:
            raise ValueError("checkpoint schedule must end at the final update")
        if tuple(sorted(set(self.checkpoint_steps))) != self.checkpoint_steps:
            raise ValueError("checkpoint steps must be unique and increasing")


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Training output; ``item_losses`` stores total assistant NLL per item."""

    prompt: Any
    best_step: int
    selection_losses: Mapping[int, float]
    updates_completed: int
    resumed: bool
    item_losses: tuple[float, ...]
    token_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class P0Result:
    valid: bool
    reason: str
    finite_logits: bool
    complete_states: bool
    finite_nonzero_gradient: bool
    identity_passed: bool
    noop_passed: bool
    direction_controls_passed: bool
    parseability_rate: float | None
    behavior_endpoint_measurable: bool
    routing: Mapping[str, object]

    def to_dict(self) -> JsonDict:
        return cast(JsonDict, json.loads(json.dumps(asdict(self), allow_nan=False)))


@dataclass(frozen=True, slots=True)
class PilotExecutionResult:
    lifecycle_status: str
    scientific_status: str
    evidence_dir: Path
    complete_runs: int
    failed_runs: int
    preempted_runs: int


_WORKER_ENVIRONMENT_NAMES = (
    "PCL_PILOT_MODEL_ID",
    "PCL_PILOT_EVIDENCE_DIR",
    "PCL_PILOT_BUDGET_PATH",
    "PCL_PILOT_EXECUTION_ATTEMPT",
    "PCL_PILOT_DEFER_OUTPUTS",
    "PCL_PILOT_GPU_INDEX",
)


@dataclass(frozen=True, slots=True)
class PilotWorkerContext:
    """Validated supervisor-owned boundaries for one internal model worker."""

    model_id: str
    evidence_dir: Path
    budget_path: Path
    execution_attempt: int
    gpu_index: int
    defer_outputs: bool = True


def resolve_pilot_worker_context(spec: PilotSpec) -> PilotWorkerContext | None:
    """Read the closed internal worker environment without creating paths."""

    present = {name: os.environ[name] for name in _WORKER_ENVIRONMENT_NAMES if name in os.environ}
    if not present:
        return None
    if set(present) != set(_WORKER_ENVIRONMENT_NAMES):
        missing = sorted(set(_WORKER_ENVIRONMENT_NAMES) - set(present))
        raise ValueError(f"internal worker environment is incomplete; missing={missing}")
    if spec.evidence_dir is None:
        raise ValueError("internal worker environment requires the configured evidence_dir")

    declared_model_ids = _csv(spec.protocol_groups["models"].get("ids"))
    model_id = present["PCL_PILOT_MODEL_ID"].strip()
    if not model_id or model_id not in declared_model_ids:
        raise ValueError("PCL_PILOT_MODEL_ID must name exactly one model declared by the v2 spec")

    canonical_root = spec.evidence_dir.resolve(strict=False)
    worker_root = Path(f"{canonical_root}.workers")
    expected_shard = worker_root / model_slug(model_id)
    evidence_dir = _absolute_worker_path(
        present["PCL_PILOT_EVIDENCE_DIR"],
        name="PCL_PILOT_EVIDENCE_DIR",
    )
    if evidence_dir.resolve(strict=False) != expected_shard.resolve(strict=False):
        raise ValueError(
            "PCL_PILOT_EVIDENCE_DIR must be the assigned model shard under the worker root"
        )

    budget_path = _absolute_worker_path(
        present["PCL_PILOT_BUDGET_PATH"],
        name="PCL_PILOT_BUDGET_PATH",
    )
    expected_budget = canonical_root / "runtime_budget.json"
    if budget_path.resolve(strict=False) != expected_budget.resolve(strict=False):
        raise ValueError("PCL_PILOT_BUDGET_PATH must be the canonical Pilot budget path")

    raw_attempt = present["PCL_PILOT_EXECUTION_ATTEMPT"]
    if raw_attempt not in {"0", "1"}:
        raise ValueError("PCL_PILOT_EXECUTION_ATTEMPT must be 0 or 1")
    if present["PCL_PILOT_DEFER_OUTPUTS"] != "1":
        raise ValueError("PCL_PILOT_DEFER_OUTPUTS must be 1 for an internal worker")
    raw_gpu_index = present["PCL_PILOT_GPU_INDEX"]
    if not raw_gpu_index.isascii() or not raw_gpu_index.isdigit():
        raise ValueError("PCL_PILOT_GPU_INDEX must be a non-negative integer")

    return PilotWorkerContext(
        model_id=model_id,
        evidence_dir=evidence_dir,
        budget_path=budget_path,
        execution_attempt=int(raw_attempt),
        gpu_index=int(raw_gpu_index),
    )


def _absolute_worker_path(raw_value: str, *, name: str) -> Path:
    value = raw_value.strip()
    if not value:
        raise ValueError(f"{name} must be a non-empty absolute path")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute supervisor-owned path")
    return path


@dataclass(frozen=True)
class PilotExecutionDependencies:
    """All stateful boundaries; callbacks are invoked serially by the executor."""

    prepare_model: Callable[[str], None]
    acquire_adapter: Callable[[str], PilotAdapter]
    load_manifest: Callable[[str], Any]
    adapter_session: Callable[[str], AbstractContextManager[PilotAdapter]] | None = None
    pre_batch_boundary: Callable[[], None] = lambda: None
    repair_train: Callable[[str, int, float, float], Mapping[str, object]] | None = None


class _DefaultPilotRuntime:
    def __init__(self, spec: PilotSpec) -> None:
        self.spec = spec
        self._worker_context = resolve_pilot_worker_context(spec)
        self._manifests: dict[str, Any] = {}
        self._tokenizers: dict[str, Any] | None = None
        self._active_gpu: int | None = None
        self._prepared: set[str] = set()
        self._active_started: float | None = None
        self._gpu_seconds = 0.0
        self._lock_root = Path(os.environ.get("PCL_PILOT_LOCK_DIR", "/tmp/pcl-pilot-locks"))
        if spec.evidence_dir is None:
            raise ValueError("Pilot runtime requires evidence_dir for the persistent GPU budget")
        budget_path = (
            self._worker_context.budget_path
            if self._worker_context is not None
            else spec.evidence_dir / "runtime_budget.json"
        )
        self._budget_ledger = PersistentGpuBudgetLedger(budget_path)

    def prepare_model(self, model_id: str) -> None:
        if model_id in self._prepared:
            return
        capacity = system_host_capacity(Path.cwd())
        if not host_is_ready(capacity, estimated_new_gib=50.0):
            raise RuntimeError("host memory or disk capacity does not meet the frozen Pilot gate")
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - pilot dependencies provide it
            raise RuntimeError(
                "huggingface_hub is required for serialized model preparation"
            ) from exc
        # This callback is invoked serially for each model before any GPU lease.
        snapshot_download(repo_id=model_id)
        self._prepared.add(model_id)

    def load_manifest(self, task: str) -> Any:
        cached = self._manifests.get(task)
        if cached is not None:
            return cached
        if self._tokenizers is None:
            try:
                transformers_module = importlib.import_module("transformers")
            except ImportError as exc:  # pragma: no cover - pilot extra supplies Transformers
                raise RuntimeError("Transformers is required for Pilot tokenizers") from exc
            transformers_any = cast(Any, transformers_module)
            auto_tokenizer: Any = transformers_any.AutoTokenizer
            self._tokenizers = {
                model_id: auto_tokenizer.from_pretrained(
                    model_id,
                    local_files_only=True,
                    trust_remote_code=False,
                )
                for model_id in (GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID)
            }
        try:
            datasets_module = importlib.import_module("datasets")
        except ImportError as exc:  # pragma: no cover - pilot extra supplies datasets
            raise RuntimeError("datasets is required for Pilot data") from exc
        datasets_any = cast(Any, datasets_module)
        load_dataset: Any = datasets_any.load_dataset
        sources = load_pilot_source_rows(task, load_dataset=load_dataset)
        manifest = build_pilot_manifest(task, sources, self._tokenizers)
        self._manifests[task] = manifest
        return manifest

    def acquire_adapter(self, model_id: str) -> PilotAdapter:
        if model_id not in self._prepared:
            raise RuntimeError("model files must be prepared before adapter acquisition")
        return cast(
            PilotAdapter,
            load_whitebox_adapter(
                model_id,
                dtype="bfloat16",
                device="cuda:0",
                local_files_only=True,
                quantization=None,
            ),
        )

    @contextmanager
    def adapter_session(self, model_id: str) -> Any:
        self._gpu_seconds = self._budget_ledger.ensure_can_start()
        scheduler = detect_scheduler()
        allocation_present = any(
            os.environ.get(name) for name in ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID")
        )
        if scheduler is not None and not allocation_present:
            raise RuntimeError(
                f"scheduler {scheduler} is installed; launch the Pilot inside an allocated job"
            )
        if scheduler is not None:
            self._active_gpu = 0
            self._active_started = time.monotonic()
            try:
                yield self.acquire_adapter(model_id)
            finally:
                if self._active_started is not None:
                    self._gpu_seconds = self._budget_ledger.add_completed_seconds(
                        time.monotonic() - self._active_started
                    )
                self._active_started = None
                self._active_gpu = None
            return
        lease = acquire_gpu_lease(
            lock_root=self._lock_root,
            snapshot=system_gpu_snapshot,
            monotonic=time.monotonic,
            sleep=time.sleep,
            total_deadline_seconds=7 * 24 * 60 * 60,
        )
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        with lease:
            os.environ.update(lease.environment)
            self._active_gpu = lease.gpu_index
            self._active_started = time.monotonic()
            try:
                yield self.acquire_adapter(model_id)
            finally:
                if self._active_started is not None:
                    self._gpu_seconds = self._budget_ledger.add_completed_seconds(
                        time.monotonic() - self._active_started
                    )
                self._active_started = None
                self._active_gpu = None
                if previous is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous

    def pre_batch_boundary(self) -> None:
        if (
            self._active_started is not None
            and time.monotonic() - self._active_started >= 8.0 * 60.0 * 60.0
        ):
            raise RuntimeError("the frozen eight-hour job wall limit was reached")
        if self._active_gpu is None:
            return
        reading = {item.index: item for item in system_gpu_snapshot()}.get(self._active_gpu)
        if reading is None:
            raise ExternalGpuJob("leased GPU disappeared")
        raise_if_preempted(reading)


def build_default_pilot_dependencies(spec: PilotSpec) -> PilotExecutionDependencies:
    """Build the real local/server boundaries used by the public CLI."""

    runtime = _DefaultPilotRuntime(spec)
    return PilotExecutionDependencies(
        prepare_model=runtime.prepare_model,
        acquire_adapter=runtime.acquire_adapter,
        load_manifest=runtime.load_manifest,
        adapter_session=runtime.adapter_session,
        pre_batch_boundary=runtime.pre_batch_boundary,
    )


def profile_model_runtime(
    spec: PilotSpec,
    model_id: str,
    *,
    adapter_session_factory: Callable[[str], AbstractContextManager[PilotAdapter]],
    manifests: Mapping[str, Any],
    gpu_index: int,
    runtime_profile_root: Path,
    reset_peak_memory: Callable[[int], None],
    synchronize: Callable[[int], None],
    peak_allocated_bytes: Callable[[int], int | float],
    peak_reserved_bytes: Callable[[int], int | float],
    clock: Callable[[], float] = time.monotonic,
) -> JsonDict:
    """Run two real white-box compatibility probes outside scientific evidence.

    Only the explicit runtime-profile allowlist below reaches disk. Scientific
    values and item coordinates remain process-local and are discarded before
    the single atomic profile publication.
    """

    if isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or gpu_index < 0:
        raise ValueError("runtime profile GPU index must be a non-negative integer")
    if set(manifests) != {"ecqa", "math"}:
        raise ValueError("runtime profile requires exactly the frozen ECQA and MATH manifests")
    declared_models = _csv(spec.protocol_groups["models"].get("ids"))
    if model_id not in declared_models:
        raise ValueError("runtime profile model must be declared by the frozen Pilot spec")
    memory_policy = _runtime_profile_memory_policy(spec)
    task_profiles: list[JsonDict] = []
    try:
        with adapter_session_factory(model_id) as adapter:
            if adapter.model_id != model_id:
                raise ValueError("runtime profile adapter model does not match the requested model")
            for task in ("ecqa", "math"):
                task_profiles.append(
                    _profile_runtime_task(
                        adapter,
                        manifests[task],
                        task=task,
                        gpu_index=gpu_index,
                        memory_policy=memory_policy,
                        reset_peak_memory=reset_peak_memory,
                        synchronize=synchronize,
                        peak_allocated_bytes=peak_allocated_bytes,
                        peak_reserved_bytes=peak_reserved_bytes,
                        clock=clock,
                    )
                )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if os.environ.get("PCL_PILOT_RAISE_PROFILE_ERRORS") == "1":
            raise
        lowered = str(exc).casefold()
        reason = (
            "memory_cap_unavailable"
            if "memory cap" in lowered or "memory-cap" in lowered
            else "adapter_session_failed"
        )
        task_profiles = [_unavailable_runtime_task(task, reason) for task in ("ecqa", "math")]
        unavailable_profile = _unavailable_runtime_profile(
            spec,
            model_id=model_id,
            gpu_index=gpu_index,
            memory_policy=memory_policy,
            task_profiles=task_profiles,
            reason=reason,
        )
        _atomic_json(
            runtime_profile_root / model_slug(model_id) / "profile.json",
            unavailable_profile,
        )
        return unavailable_profile

    first_failure = next(
        (str(row["reason"]) for row in task_profiles if not bool(row["eligible"])),
        "eligible",
    )
    profile: JsonDict = {
        "model_id": model_id,
        "software_environment": _runtime_profile_environment(spec),
        "gpu_index": gpu_index,
        "memory_policy": memory_policy,
        "tasks": task_profiles,
        "peak_allocated_mib": max(float(row["peak_allocated_mib"]) for row in task_profiles),
        "peak_reserved_mib": max(float(row["peak_reserved_mib"]) for row in task_profiles),
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in task_profiles),
        "identity_max_error": max(float(row["identity_max_error"]) for row in task_profiles),
        "finite": all(bool(row["finite"]) for row in task_profiles),
        "eligible": all(bool(row["eligible"]) for row in task_profiles),
        "reason": first_failure,
    }
    _atomic_json(runtime_profile_root / model_slug(model_id) / "profile.json", profile)
    return profile


def _unavailable_runtime_task(task: str, reason: str) -> JsonDict:
    return {
        "task": task,
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
        "elapsed_seconds": 0.0,
        "identity_max_error": None,
        "finite": False,
        "eligible": False,
        "reason": reason,
    }


def _unavailable_runtime_profile(
    spec: PilotSpec,
    *,
    model_id: str,
    gpu_index: int,
    memory_policy: JsonDict,
    task_profiles: list[JsonDict],
    reason: str,
) -> JsonDict:
    return {
        "model_id": model_id,
        "software_environment": _runtime_profile_environment(spec),
        "gpu_index": gpu_index,
        "memory_policy": memory_policy,
        "tasks": task_profiles,
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
        "elapsed_seconds": 0.0,
        "identity_max_error": None,
        "finite": False,
        "eligible": False,
        "reason": reason,
    }


def _profile_runtime_task(
    adapter: PilotAdapter,
    manifest: Any,
    *,
    task: str,
    gpu_index: int,
    memory_policy: Mapping[str, object],
    reset_peak_memory: Callable[[int], None],
    synchronize: Callable[[int], None],
    peak_allocated_bytes: Callable[[int], int | float],
    peak_reserved_bytes: Callable[[int], int | float],
    clock: Callable[[], float],
) -> JsonDict:
    np = _numpy()
    started = _finite_clock(clock())
    reset_peak_memory(gpu_index)
    finite = False
    gradient_nonzero = False
    complete_states = False
    controls_passed = False
    identity_max_error = 0.0
    execution_reason: str | None = None
    try:
        item = select_longest_supervised_item(
            manifest,
            supervised_token_count=lambda candidate: supervised_sequence_length(
                adapter.encode_supervised(str(candidate.prompt), str(candidate.gold))
            ),
        )
        prompt = adapter.initialize_soft_prompt(prompt_length=8, seed=1101)
        batch = adapter.encode_supervised(str(item.prompt), str(item.gold))
        readout = build_item_readout(adapter, item, task=task)
        result = adapter.forward_soft_prompt(
            batch,
            prompt,
            readout=readout,
            compute_prompt_gradient=True,
        )
        logits = _to_numpy(result.logits)
        gradient = _to_numpy(result.prompt_gradient)
        states = getattr(result, "states", None)
        state_values = tuple(states.values()) if isinstance(states, Mapping) else ()
        expected_states = len(tuple(adapter.state_groups))
        finite = bool(
            logits.size
            and gradient.size
            and math.isfinite(float(result.readout_value))
            and np.isfinite(logits).all()
            and np.isfinite(gradient).all()
            and all(np.isfinite(_to_numpy(state)).all() for state in state_values)
        )
        gradient_nonzero = finite and float(np.linalg.norm(gradient)) > 0.0
        complete_states = (
            isinstance(states, Mapping)
            and len(state_values) == expected_states
            and expected_states > 0
            and all(isinstance(name, str) and bool(name) for name in states)
        )
        state_group = str(adapter.state_groups[0])
        controls = adapter.check_intervention_controls(
            batch,
            prompt,
            readout=readout,
            state_group=state_group,
            layer_index=0,
        )
        identity_error = float(controls.identity_max_error)
        noop_error = float(controls.noop_max_error)
        identity_max_error = max(abs(identity_error), abs(noop_error))
        controls_finite = math.isfinite(identity_error) and math.isfinite(noop_error)
        finite = finite and controls_finite
        controls_passed = controls_finite and identity_max_error <= 1e-5
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
        if os.environ.get("PCL_PILOT_RAISE_PROFILE_ERRORS") == "1":
            raise
        lowered = str(exc).casefold()
        if "non-finite" in lowered or "nonfinite" in lowered:
            execution_reason = "non_finite_values"
        else:
            execution_reason = "profile_execution_failed"

    measurement_reason: str | None = None
    try:
        synchronize(gpu_index)
        peak_allocated_mib = _bytes_to_mib(peak_allocated_bytes(gpu_index))
        peak_reserved_mib = _bytes_to_mib(peak_reserved_bytes(gpu_index))
    except (ArithmeticError, RuntimeError, TypeError, ValueError):
        peak_allocated_mib = 0.0
        peak_reserved_mib = 0.0
        measurement_reason = "memory_measurement_failed"
    finished = _finite_clock(clock())
    if finished < started:
        raise ValueError("runtime profile clock must be monotonic")
    elapsed = finished - started
    cap = _runtime_profile_policy_number(memory_policy, "process_memory_cap_mib")
    reserve = _runtime_profile_policy_number(memory_policy, "reserve_memory_mib")
    minimum_free = _runtime_profile_policy_number(
        memory_policy,
        "minimum_free_memory_mib",
    )
    memory_safe = (
        measurement_reason is None
        and peak_reserved_mib <= cap
        and peak_reserved_mib + reserve <= minimum_free
    )
    if execution_reason is not None:
        reason = execution_reason
    elif measurement_reason is not None:
        reason = measurement_reason
    elif not finite:
        reason = "non_finite_values"
    elif not gradient_nonzero:
        reason = "zero_prompt_gradient"
    elif not complete_states:
        reason = "missing_named_states"
    elif not controls_passed:
        reason = "identity_or_noop_failed"
    elif not memory_safe:
        reason = "memory_cap_exceeded"
    else:
        reason = "eligible"
    return {
        "task": task,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "elapsed_seconds": elapsed,
        "identity_max_error": identity_max_error,
        "finite": finite,
        "eligible": reason == "eligible",
        "reason": reason,
    }


def _runtime_profile_memory_policy(spec: PilotSpec) -> JsonDict:
    runtime = spec.protocol_groups.get("runtime", {})
    raw_policy = runtime.get("gpu_sharing")
    required = {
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
    if not isinstance(raw_policy, Mapping) or set(raw_policy) != required:
        raise ValueError("runtime profile requires the closed shared-capacity memory policy")
    return cast(JsonDict, json.loads(json.dumps(dict(raw_policy), allow_nan=False)))


def _runtime_profile_environment(spec: PilotSpec) -> JsonDict:
    runtime = spec.protocol_groups.get("runtime", {})
    torch = sys.modules.get("torch")
    cuda_value = getattr(getattr(torch, "version", None), "cuda", None)
    return {
        "python": platform.python_version(),
        "pytorch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "cuda": str(cuda_value) if cuda_value else "not_available",
        "dtype": str(runtime.get("dtype", "bfloat16")),
        "quantization": str(runtime.get("quantization", "none")),
    }


def _runtime_profile_policy_number(policy: Mapping[str, object], name: str) -> float:
    value = policy.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"runtime profile policy {name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"runtime profile policy {name} must be finite and non-negative")
    return result


def _bytes_to_mib(value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("CUDA peak memory must be numeric bytes")
    result = float(value) / float(1024 * 1024)
    if not math.isfinite(result) or result < 0:
        raise ValueError("CUDA peak memory must be finite and non-negative")
    return result


def _finite_clock(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("runtime profile clock must be finite and non-negative")
    return result


def select_best_checkpoint(losses: Mapping[int, float]) -> int:
    """Return the lowest selection loss, resolving exact ties to the earlier step."""

    if not losses:
        raise ValueError("at least one checkpoint loss is required")
    normalized = [(int(step), float(loss)) for step, loss in losses.items()]
    if not all(step >= 0 and math.isfinite(loss) for step, loss in normalized):
        raise ValueError("checkpoint losses must be finite and steps non-negative")
    return min(normalized, key=lambda item: (item[1], item[0]))[0]


def should_attempt_run(status: RunLifecycleStatus, *, attempts: int) -> bool:
    """Apply COMPLETE skip, PREEMPTED resume, and one-retry FAILED policy."""

    if attempts < 0:
        raise ValueError("attempt count must be non-negative")
    if status is RunLifecycleStatus.COMPLETE:
        return False
    if status is RunLifecycleStatus.FAILED:
        return attempts < 2
    return True


def train_soft_prompt(
    adapter: PilotAdapter,
    manifest: Any,
    *,
    seed: int,
    recipe: FrozenTrainingRecipe | None = None,
    resume_path: Path | None = None,
    pre_batch_boundary: Callable[[], None] = lambda: None,
) -> TrainingResult:
    """Train only the FP32 prompt with the frozen AdamW recipe and resume state."""

    np = _numpy()
    recipe = recipe or FrozenTrainingRecipe()
    optimization = tuple(manifest.pools["optimization"])
    selection = tuple(manifest.pools["selection"])
    pseudo_heldout = tuple(manifest.pools.get("pseudo_heldout", selection))
    if not optimization or not selection:
        raise ValueError("optimization and selection pools must be non-empty")

    resumed = False
    completed = 0
    selection_losses: dict[int, float] = {}
    prompt_array = _to_numpy(
        adapter.initialize_soft_prompt(prompt_length=recipe.prompt_length, seed=seed),
        dtype="float32",
    )
    first_moment = np.zeros_like(prompt_array)
    second_moment = np.zeros_like(prompt_array)
    prompt_checkpoints: dict[int, Any] = {}
    if resume_path is not None and resume_path.is_file():
        state = _read_checkpoint(resume_path)
        if state.get("recipe") != _recipe_signature(recipe) or state.get("seed") != seed:
            raise ValueError("resume checkpoint does not match the frozen run configuration")
        prompt_array = np.asarray(state["prompt"], dtype=np.float32)
        first_moment = np.asarray(state["first_moment"], dtype=np.float32)
        second_moment = np.asarray(state["second_moment"], dtype=np.float32)
        completed = int(state["updates_completed"])
        selection_losses = {
            int(key): float(value) for key, value in state["selection_losses"].items()
        }
        prompt_checkpoints = {
            int(key): np.asarray(value, dtype=np.float32)
            for key, value in state.get("prompt_checkpoints", {}).items()
        }
        resumed = True

    readout = ReadoutSpec.gold_log_likelihood()
    if 0 in recipe.checkpoint_steps and 0 not in selection_losses:
        selection_losses[0] = _mean_loss(adapter, selection, prompt_array, readout)
        prompt_checkpoints[0] = prompt_array.copy()

    parallelism = _training_microbatch_parallelism()
    executor = ThreadPoolExecutor(max_workers=parallelism) if parallelism > 1 else None
    try:
        for update in range(completed + 1, recipe.updates + 1):
            gradients: list[Any] = []
            start = ((update - 1) * recipe.effective_batch_size) % len(optimization)
            batches: list[Any] = []
            for offset in range(recipe.effective_batch_size):
                pre_batch_boundary()
                item = optimization[(start + offset) % len(optimization)]
                batches.append(adapter.encode_supervised(str(item.prompt), str(item.gold)))
            if executor is None:
                gradients = [
                    _training_prompt_gradient(adapter, batch, prompt_array, readout)
                    for batch in batches
                ]
            else:
                for start_index in range(0, len(batches), parallelism):
                    futures = [
                        executor.submit(
                            _training_prompt_gradient,
                            adapter,
                            batch,
                            prompt_array,
                            readout,
                        )
                        for batch in batches[start_index : start_index + parallelism]
                    ]
                    gradients.extend(future.result() for future in futures)
                    pre_batch_boundary()
            if any(
                gradient.shape != prompt_array.shape or not np.isfinite(gradient).all()
                for gradient in gradients
            ):
                raise ValueError("soft-prompt training gradient is non-finite or has wrong shape")
            # forward_soft_prompt differentiates log likelihood, so AdamW minimizes its negative.
            gradient = -np.mean(np.stack(gradients), axis=0)
            norm = float(np.linalg.norm(gradient))
            if norm > recipe.gradient_clip_norm:
                gradient *= recipe.gradient_clip_norm / norm
            first_moment = recipe.adam_beta1 * first_moment + (1 - recipe.adam_beta1) * gradient
            second_moment = (
                recipe.adam_beta2 * second_moment + (1 - recipe.adam_beta2) * gradient**2
            )
            first_hat = first_moment / (1 - recipe.adam_beta1**update)
            second_hat = second_moment / (1 - recipe.adam_beta2**update)
            prompt_array = prompt_array * (1 - recipe.learning_rate * recipe.weight_decay)
            prompt_array -= (
                recipe.learning_rate * first_hat / (np.sqrt(second_hat) + recipe.adam_epsilon)
            )
            prompt_array = prompt_array.astype(np.float32, copy=False)
            completed = update
            if update in recipe.checkpoint_steps:
                selection_losses[update] = _mean_loss(adapter, selection, prompt_array, readout)
                prompt_checkpoints[update] = prompt_array.copy()
            if resume_path is not None:
                _write_checkpoint(
                    resume_path,
                    seed=seed,
                    recipe=recipe,
                    prompt=prompt_array,
                    first_moment=first_moment,
                    second_moment=second_moment,
                    updates_completed=completed,
                    selection_losses=selection_losses,
                    prompt_checkpoints=prompt_checkpoints,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    best_step = select_best_checkpoint(selection_losses)
    best_prompt = prompt_checkpoints[best_step]
    item_losses, token_counts = _item_losses(adapter, pseudo_heldout, best_prompt, readout)
    return TrainingResult(
        prompt=best_prompt.astype(np.float32, copy=True),
        best_step=best_step,
        selection_losses=dict(sorted(selection_losses.items())),
        updates_completed=completed,
        resumed=resumed,
        item_losses=item_losses,
        token_counts=token_counts,
    )


_TRAINING_STREAM_LOCAL = threading.local()


def _training_microbatch_parallelism() -> int:
    raw = os.environ.get("PCL_PILOT_MICROBATCH_PARALLELISM", "1")
    if raw not in {"1", "2"}:
        raise ValueError("PCL_PILOT_MICROBATCH_PARALLELISM must be 1 or 2")
    return int(raw)


def _training_prompt_gradient(
    adapter: PilotAdapter,
    batch: Any,
    prompt_array: Any,
    readout: ReadoutSpec,
) -> Any:
    torch = sys.modules.get("torch")
    embedding = getattr(adapter, "input_embeddings", None)
    weight = getattr(embedding, "weight", None)
    use_cuda_stream = bool(
        torch is not None and weight is not None and bool(getattr(weight, "is_cuda", False))
    )
    if use_cuda_stream:
        streams = getattr(_TRAINING_STREAM_LOCAL, "streams", None)
        if streams is None:
            streams = {}
            _TRAINING_STREAM_LOCAL.streams = streams
        device_key = str(weight.device)
        stream = streams.get(device_key)
        if stream is None:
            stream = torch.cuda.Stream(device=weight.device)
            streams[device_key] = stream
        with torch.cuda.stream(stream):
            result = adapter.forward_soft_prompt(
                batch,
                _from_numpy_like(prompt_array, adapter),
                readout=readout,
                compute_prompt_gradient=True,
            )
        stream.synchronize()
    else:
        result = adapter.forward_soft_prompt(
            batch,
            _from_numpy_like(prompt_array, adapter),
            readout=readout,
            compute_prompt_gradient=True,
        )
    return _to_numpy(result.prompt_gradient, dtype="float32")


def build_item_readout(adapter: PilotAdapter, item: Any, *, task: str) -> ReadoutSpec:
    """Build the task readout from exact official-template assistant target spans."""

    if _normal_task(task) == "math":
        return ReadoutSpec.gold_log_likelihood()
    gold = str(item.gold).strip().upper()
    labels = "ABCDE"
    if gold not in labels or len(gold) != 1:
        raise ValueError("ECQA gold must be exactly one label from A through E")
    token_ids: dict[str, int] = {}
    for label in labels:
        batch = adapter.encode_supervised(str(item.prompt), label)
        start = getattr(batch, "target_start", None)
        end = getattr(batch, "target_end", None)
        if not isinstance(start, int) or not isinstance(end, int) or end - start != 1:
            raise ValueError(
                "each ECQA label must occupy one single official-template target token"
            )
        input_ids = _to_numpy(getattr(batch, "input_ids", None))
        if input_ids.ndim != 1 or not 0 <= start < input_ids.shape[0]:
            raise ValueError("official-template target token index is invalid")
        token_ids[label] = int(input_ids[start])
    if len(set(token_ids.values())) != len(labels):
        raise ValueError("official-template ECQA label target tokens must be distinct")
    return ReadoutSpec.choice_log_odds(
        token_ids[gold],
        tuple(token_ids[label] for label in labels if label != gold),
    )


def run_p0(adapter: PilotAdapter, manifest: Any, *, task: str, seed: int = 1101) -> P0Result:
    """Run the finite-state/gradient/control compatibility gate on the P0 pool."""

    np = _numpy()
    items = tuple(manifest.pools["p0"])
    if not items:
        raise ValueError("P0 pool is empty")
    prompt = _to_numpy(adapter.initialize_soft_prompt(prompt_length=8, seed=seed), dtype="float32")
    finite_logits = True
    complete_states = True
    finite_gradient = True
    identity = True
    noop = True
    directions = True
    parseable: list[bool] = []
    control_rows: list[dict[str, object]] = []
    factorial_rows: list[dict[str, object]] = []
    qwen_rows: dict[str, list[dict[str, object]]] = {
        "full_attention": [],
        "deltanet": [],
    }
    expected_states = len(tuple(adapter.state_groups))
    for item in items:
        readout = build_item_readout(adapter, item, task=task)
        batch = adapter.encode_supervised(str(item.prompt), str(item.gold))
        result = adapter.forward_soft_prompt(
            batch,
            _from_numpy_like(prompt, adapter),
            readout=readout,
            compute_prompt_gradient=True,
        )
        logits = _to_numpy(result.logits)
        gradient = _to_numpy(result.prompt_gradient)
        finite_logits = finite_logits and bool(np.isfinite(logits).all())
        finite_gradient = finite_gradient and bool(
            np.isfinite(gradient).all() and float(np.linalg.norm(gradient)) > 0
        )
        states = tuple(result.states.values())
        complete_states = (
            complete_states
            and len(states) == expected_states
            and all(np.isfinite(_to_numpy(state)).all() for state in states)
        )
        layer_index = 0
        state_group = str(adapter.state_groups[layer_index])
        controls = adapter.check_intervention_controls(
            batch,
            _from_numpy_like(prompt, adapter),
            readout=readout,
            state_group=state_group,
            layer_index=layer_index,
        )
        identity_error = float(controls.identity_max_error)
        noop_error = float(controls.noop_max_error)
        positive_delta = float(controls.positive_readout_delta)
        negative_delta = float(controls.negative_readout_delta)
        identity = identity and math.isfinite(identity_error) and identity_error <= 1e-5
        noop = noop and math.isfinite(noop_error) and noop_error <= 1e-5
        directions = (
            directions
            and all(
                math.isfinite(value) and abs(value) > 0
                for value in (positive_delta, negative_delta)
            )
            and positive_delta * negative_delta < 0
        )
        control_rows.append(
            {
                "item_id": str(item.item_id),
                "identity_max_error": identity_error,
                "noop_max_error": noop_error,
                "positive_readout_delta": positive_delta,
                "negative_readout_delta": negative_delta,
            }
        )
        vector = _intervention_vector(adapter, prompt.shape[1])
        if adapter.model_id == QWEN_MODEL_ID:
            for group in ("full_attention", "deltanet"):
                indices = [
                    index
                    for index, candidate in enumerate(adapter.state_groups)
                    if candidate == group
                ]
                if not indices:
                    directions = False
                    continue
                routed = adapter.forward_soft_prompt(
                    batch,
                    _from_numpy_like(prompt, adapter),
                    readout=readout,
                    intervention=Intervention(indices[0], group, vector, 0.1),
                    compute_prompt_gradient=False,
                )
                qwen_rows[group].append(
                    {"item_id": str(item.item_id), "readout": float(routed.readout_value)}
                )
        else:
            propagated = Intervention(0, str(adapter.state_groups[0]), vector, 0.1)
            direct_index = len(adapter.state_groups) - 1
            direct = Intervention(
                direct_index,
                str(adapter.state_groups[direct_index]),
                vector,
                0.1,
            )
            direct_only = adapter.forward_soft_prompt(
                batch,
                _from_numpy_like(prompt, adapter),
                readout=readout,
                intervention=direct,
                compute_prompt_gradient=False,
            )
            propagated_only = adapter.forward_soft_prompt(
                batch,
                _from_numpy_like(prompt, adapter),
                readout=readout,
                intervention=propagated,
                compute_prompt_gradient=False,
            )
            both = adapter.forward_soft_prompt(
                batch,
                _from_numpy_like(prompt, adapter),
                readout=readout,
                intervention=(direct, propagated),
                compute_prompt_gradient=False,
            )
            factorial_rows.append(
                {
                    "item_id": str(item.item_id),
                    "baseline": float(result.readout_value),
                    "direct_only": float(direct_only.readout_value),
                    "propagated_only": float(propagated_only.readout_value),
                    "both": float(both.readout_value),
                }
            )
        greedy = getattr(adapter, "greedy_answer", None)
        if callable(greedy):
            generated = str(
                greedy(batch, _from_numpy_like(prompt, adapter), manifest.generation.max_new_tokens)
            )
            parseable.append(_is_parseable(task, generated))

    parseability = sum(parseable) / len(parseable) if parseable else None
    threshold = 0.95 if _normal_task(task) == "ecqa" else 0.80
    endpoint_measurable = parseability is not None and parseability >= threshold
    is_qwen = adapter.model_id == QWEN_MODEL_ID
    if is_qwen:
        routing: Mapping[str, object] = {
            "full_attention": {
                "reported_separately": True,
                "readouts": qwen_rows["full_attention"],
            },
            "deltanet": {"reported_separately": True, "readouts": qwen_rows["deltanet"]},
        }
    else:
        routing = {
            "factorial": {
                "arms": ("baseline", "direct_only", "propagated_only", "both"),
                "model_id": adapter.model_id,
                "measurements": factorial_rows,
            },
            "controls": control_rows,
        }
    valid = (
        finite_logits and complete_states and finite_gradient and identity and noop and directions
    )
    return P0Result(
        valid=valid,
        reason=("P0 numerical compatibility passed." if valid else "P0 numerical gate failed."),
        finite_logits=finite_logits,
        complete_states=complete_states,
        finite_nonzero_gradient=finite_gradient,
        identity_passed=identity,
        noop_passed=noop,
        direction_controls_passed=directions,
        parseability_rate=parseability,
        behavior_endpoint_measurable=endpoint_measurable,
        routing=routing,
    )


def select_joint_p0_scale(
    adapter: PilotAdapter,
    manifests: Mapping[str, Any],
    *,
    seed: int,
) -> float | None:
    """Select the largest perturbation scale passing both task P0 probes."""

    np = _numpy()
    if set(manifests) != {"ecqa", "math"}:
        raise ValueError("joint scale selection requires exactly ECQA and MATH-500")
    prompt = _to_numpy(adapter.initialize_soft_prompt(prompt_length=8, seed=seed), dtype="float32")
    median_norm = _median_embedding_norm(adapter, prompt)
    rng = np.random.default_rng(seed + 5000)
    decisions: dict[float, dict[str, bool]] = {}
    for scale in (0.005, 0.01, 0.02, 0.05):
        task_decisions: dict[str, bool] = {}
        norm = scale * median_norm * math.sqrt(prompt.shape[0])
        for task, label in (("ecqa", "ECQA"), ("math", "MATH-500")):
            passed = True
            for item in tuple(manifests[task].pools["p0"]):
                direction = _gaussian_direction(rng, prompt.shape, norm)
                try:
                    readout = build_item_readout(adapter, item, task=task)
                    result = _whitebox_path_result(adapter, item, prompt + direction, readout)
                    passed = passed and bool(
                        np.isfinite(_to_numpy(result.logits)).all()
                        and np.isfinite(_final_state_vector(result)).all()
                        and np.isfinite(_final_state_gradient(result)).all()
                    )
                except (ArithmeticError, TypeError, ValueError):
                    passed = False
                    break
            task_decisions[label] = passed
        decisions[scale] = task_decisions
    selected = select_largest_joint_scale(decisions)
    return None if selected is None else float(selected)


def eligible_run_pairs(
    losses: Mapping[int, tuple[Sequence[float], Sequence[int | float]]],
) -> tuple[tuple[int, int], ...]:
    """Run frozen TOST on item total NLL divided once by shared token counts."""

    eligible: list[tuple[int, int]] = []
    for left, right in itertools.combinations(sorted(losses), 2):
        left_losses, left_counts = losses[left]
        right_losses, right_counts = losses[right]
        if tuple(float(value) for value in left_counts) != tuple(
            float(value) for value in right_counts
        ):
            continue
        result = paired_token_normalized_tost(left_losses, right_losses, left_counts)
        if result.eligible and result.equivalent:
            eligible.append((left, right))
    return tuple(eligible)


def assess_equivalence_design(item_count: int) -> JsonDict:
    """Expose when the frozen standardized TOST gate cannot pass by construction."""

    count = int(item_count)
    if count < 2:
        raise ValueError("equivalence design needs at least two paired items")
    confidence = 0.90
    margin = 0.10
    minimum = next(
        candidate
        for candidate in range(2, 100_000)
        if _student_t_critical(candidate - 1, confidence) / math.sqrt(candidate) < margin
    )
    half_width_floor = _student_t_critical(count - 1, confidence) / math.sqrt(count)
    underpowered = half_width_floor >= margin
    return {
        "structurally_underpowered_equivalence_gate": underpowered,
        "paired_item_count": count,
        "minimum_possible_item_count": minimum,
        "best_case_ci_half_width_in_paired_sd": half_width_floor,
        "equivalence_margin_in_paired_sd": margin,
        "pair_dependent_analysis_enabled": not underpowered,
        "boundary": (
            "The frozen TOST is still computed, but no pair-dependent CF-PED or repair "
            "claim can run when the best-case interval is wider than the frozen margin."
        ),
    }


def _student_t_critical(degrees_of_freedom: int, confidence: float) -> float:
    probability = (1.0 + confidence) / 2.0
    try:
        from scipy.stats import t
    except ImportError:  # pragma: no cover - research extra includes SciPy
        z = NormalDist().inv_cdf(probability)
        df = float(degrees_of_freedom)
        return z + (z**3 + z) / (4.0 * df)
    return float(t.ppf(probability, degrees_of_freedom))


@dataclass(frozen=True, slots=True)
class _NestedRankSelection:
    selected_rank: int
    fold_count: int
    candidates: tuple[RidgeCandidate, ...]


@dataclass(frozen=True, slots=True)
class _TrainHalfPrediction:
    selected_alpha: float
    heldout_predictions: tuple[float, ...]
    training_count: int
    heldout_count: int
    fold_count: int
    candidates: tuple[RidgeCandidate, ...]
    model: Any


def _select_rank_nested_crossfit(calibration_matrix: Any) -> _NestedRankSelection:
    """Select rank with five-fold out-of-fold reconstruction inside calibration only."""

    np = _numpy()
    matrix = np.asarray(calibration_matrix, dtype=float)
    fold_count = 5
    if matrix.ndim != 2 or matrix.shape[0] < fold_count or matrix.shape[1] < 1:
        raise ValueError("nested rank selection needs a 2D calibration matrix with five rows")
    if not np.isfinite(matrix).all():
        raise ValueError("nested rank selection requires finite calibration deltas")
    fold_ids = np.arange(matrix.shape[0]) % fold_count
    training_matrices = tuple(matrix[fold_ids != fold] for fold in range(fold_count))
    maximum_rank = min(_safe_matrix_rank(training) for training in training_matrices)
    allowed_ranks = tuple(rank for rank in (1, 2, 4, 8, 16, 32) if rank <= maximum_rank)
    if not allowed_ranks:
        raise ValueError("calibration perturbations have zero cross-fitted numerical rank")
    candidates: list[RidgeCandidate] = []
    for rank in allowed_ranks:
        errors: list[float] = []
        for fold, training in enumerate(training_matrices):
            validation = matrix[fold_ids == fold]
            fitted = fit_empirical_subspace(
                training,
                rank=rank,
                operating_point="trained_prompt",
                calibration_distribution="isotropic_gaussian",
            )
            residuals = np.linalg.norm(
                validation - _safe_matmul(validation, fitted.projector),
                axis=1,
            )
            errors.extend(float(value) for value in residuals)
        values = np.asarray(errors, dtype=float)
        candidates.append(
            RidgeCandidate(
                rank=rank,
                alpha=1.0,
                mean_error=float(values.mean()),
                standard_error=float(values.std(ddof=1) / math.sqrt(len(values))),
            )
        )
    chosen = select_one_standard_error(candidates)
    return _NestedRankSelection(chosen.rank, fold_count, tuple(candidates))


def _fit_train_half_predictor(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    *,
    rank: int,
    feature_names: Sequence[str] = RIDGE_FEATURE_SCHEMA,
) -> _TrainHalfPrediction:
    """Tune alpha within the training half, refit there, then predict the report half."""

    np = _numpy()
    if len(rows) != len(targets) or len(rows) < 4 or len(rows) % 2:
        raise ValueError(
            "Ridge train/report split requires equal even inputs of length at least four"
        )
    split = len(rows) // 2
    training_rows = tuple(rows[:split])
    training_targets = tuple(float(value) for value in targets[:split])
    heldout_rows = tuple(rows[split:])
    fold_count = min(5, len(training_rows))
    if fold_count < 2:
        raise ValueError("Ridge alpha selection requires at least two inner folds")
    fold_ids = np.arange(len(training_rows)) % fold_count
    candidates: list[RidgeCandidate] = []
    names = tuple(feature_names)
    for alpha in RIDGE_ALPHA_GRID:
        errors: list[float] = []
        for fold in range(fold_count):
            inner_train_rows = tuple(
                row for index, row in enumerate(training_rows) if fold_ids[index] != fold
            )
            inner_train_targets = tuple(
                target for index, target in enumerate(training_targets) if fold_ids[index] != fold
            )
            inner_validation_rows = tuple(
                row for index, row in enumerate(training_rows) if fold_ids[index] == fold
            )
            inner_validation_targets = np.asarray(
                tuple(
                    target
                    for index, target in enumerate(training_targets)
                    if fold_ids[index] == fold
                ),
                dtype=float,
            )
            model = fit_standardized_ridge(
                inner_train_rows,
                inner_train_targets,
                alpha=alpha,
                feature_names=names,
            )
            predictions = np.asarray(model.predict(inner_validation_rows), dtype=float)
            errors.extend(float(value) for value in np.abs(predictions - inner_validation_targets))
        values = np.asarray(errors, dtype=float)
        candidates.append(
            RidgeCandidate(
                rank=rank,
                alpha=alpha,
                mean_error=float(values.mean()),
                standard_error=float(values.std(ddof=1) / math.sqrt(len(values))),
            )
        )
    chosen = select_one_standard_error(candidates)
    final_model = fit_standardized_ridge(
        training_rows,
        training_targets,
        alpha=chosen.alpha,
        feature_names=names,
    )
    predictions = final_model.predict(heldout_rows)
    return _TrainHalfPrediction(
        selected_alpha=chosen.alpha,
        heldout_predictions=predictions,
        training_count=len(training_rows),
        heldout_count=len(heldout_rows),
        fold_count=fold_count,
        candidates=tuple(candidates),
        model=final_model,
    )


def run_cf_ped_analysis(
    adapter: PilotAdapter,
    manifest: Any,
    *,
    trained_prompt: Any,
    scale: float,
    seed: int,
    task: str,
) -> JsonDict:
    """Run the frozen local CF-PED/prediction interfaces for one trained prompt.

    Multi-position evidence is fail-closed unless an adapter supplies explicit
    tokenwise state gradients; a final-layer aggregate is never relabelled as a
    multi-token certificate.
    """

    np = _numpy()
    scale_value = float(scale)
    if scale_value not in {0.005, 0.01, 0.02, 0.05}:
        raise ValueError("CF-PED scale must come from the frozen scale grid")
    calibration_count = 32
    evaluation_count = 32
    prompt = _to_numpy(trained_prompt, dtype="float32")
    prompt_length = int(prompt.shape[0])
    median_norm = _median_embedding_norm(adapter, prompt)
    perturbation_norm = scale_value * median_norm * math.sqrt(prompt_length)
    rng = np.random.default_rng(int(seed))
    calibration_items = tuple(manifest.pools["crossfit"])
    evaluation_items = tuple(manifest.pools["pseudo_heldout"])
    if not calibration_items or not evaluation_items:
        raise ValueError("CF-PED requires non-empty crossfit and pseudo-heldout pools")
    calibration_deltas: list[Any] = []
    for index in range(calibration_count):
        direction = _gaussian_direction(rng, prompt.shape, perturbation_norm)
        item = calibration_items[index % len(calibration_items)]
        readout = build_item_readout(adapter, item, task=task)
        base = _whitebox_path_result(adapter, item, prompt, readout)
        changed = _whitebox_path_result(adapter, item, prompt + direction, readout)
        calibration_deltas.append(_final_state_vector(changed) - _final_state_vector(base))
    calibration_matrix = np.asarray(calibration_deltas, dtype=float)
    rank_selection = _select_rank_nested_crossfit(calibration_matrix)
    selected_rank = rank_selection.selected_rank
    subspace = fit_empirical_subspace(
        calibration_matrix,
        rank=selected_rank,
        operating_point="trained_prompt",
        calibration_distribution="isotropic_gaussian",
    )

    decompositions: list[dict[str, float | int | bool]] = []
    ridge_rows: list[dict[str, float]] = []
    targets: list[float] = []
    signed_effects: list[float] = []
    evaluation_directions: list[Any] = []
    evaluation_sequence: list[Any] = []
    multi_position_items: list[tuple[float, float, float]] = []
    random_projectors: list[Any] = []
    random_tail_energies: list[float] = []
    for _baseline_index in range(RANDOM_BASELINE_COUNT):
        basis_draw = rng.normal(size=(calibration_matrix.shape[1], selected_rank))
        basis, _ = _safe_qr(basis_draw)
        projector = _safe_matmul(basis, basis.T)
        random_projectors.append(projector)
        residuals = calibration_matrix - _safe_matmul(calibration_matrix, projector)
        random_tail_energies.append(float(np.mean(np.sum(residuals**2, axis=1))))
    random_ridge_rows: list[list[dict[str, float]]] = [[] for _ in range(RANDOM_BASELINE_COUNT)]
    for index in range(evaluation_count):
        direction = _gaussian_direction(rng, prompt.shape, perturbation_norm)
        item = evaluation_items[index % len(evaluation_items)]
        evaluation_directions.append(direction)
        evaluation_sequence.append(item)
        readout = build_item_readout(adapter, item, task=task)
        base = _whitebox_path_result(adapter, item, prompt, readout)
        changed = _whitebox_path_result(adapter, item, prompt + direction, readout)
        state_start = _final_state_vector(base)
        state_end = _final_state_vector(changed)
        state_delta = state_end - state_start
        true_effect = float(changed.readout_value - base.readout_value)
        result_cache: dict[float, Any] = {}

        def path_result(
            position: float,
            cache: dict[float, Any] = result_cache,
            current_item: Any = item,
            current_direction: Any = direction,
            current_readout: ReadoutSpec = readout,
        ) -> Any:
            key = float(position)
            cached = cache.get(key)
            if cached is not None:
                return cached
            result = _whitebox_path_result(
                adapter,
                current_item,
                prompt + key * current_direction,
                current_readout,
            )
            cache[key] = result
            return result

        def state_gradient(
            position: float,
        ) -> Any:
            return _final_state_gradient(path_result(position))

        integration = adaptive_gauss_legendre(
            partial(_state_gradient_effect, gradient_fn=state_gradient, delta=state_delta),
            r0=float(base.readout_value),
            r1=float(changed.readout_value),
        )
        within_delta = _safe_matmul(subspace.projector, state_delta)
        outside_delta = state_delta - within_delta
        order = integration.order if integration.order in GAUSS_LEGENDRE_ORDERS else 64
        nodes, weights = gauss_legendre_nodes_weights(order)
        positions = 0.5 * (nodes + 1.0)
        gradients = np.asarray([state_gradient(float(position)) for position in positions])
        mean_gradient = 0.5 * np.sum(weights[:, None] * gradients, axis=0)
        within = float(_safe_matmul(mean_gradient, within_delta))
        outside = float(_safe_matmul(mean_gradient, outside_delta))
        remainder = true_effect - within - outside
        allowed = max(
            1e-6 * max(1.0, abs(float(base.readout_value)), abs(float(changed.readout_value))),
            0.01 * abs(true_effect),
        )
        decompositions.append(
            {
                "true_effect": true_effect,
                "within_effect": within,
                "outside_effect": outside,
                "numerical_remainder": remainder,
                "integration_order": order,
                "ig_converged": bool(integration.converged and abs(remainder) <= allowed),
            }
        )
        row = {
            "within_first_order": float(_safe_matmul(mean_gradient, within_delta)),
            "outside_first_order": float(_safe_matmul(mean_gradient, outside_delta)),
            "state_norm_start": float(np.linalg.norm(state_start)),
            "state_norm_end": float(np.linalg.norm(state_end)),
            "prompt_norm": float(np.linalg.norm(prompt)),
            "spectral_tail": float(subspace.tail_energy),
        }
        ridge_rows.append(row)
        targets.append(abs(true_effect))
        signed_effects.append(true_effect)
        for baseline_index, random_projector in enumerate(random_projectors):
            random_within_delta = _safe_matmul(random_projector, state_delta)
            random_outside_delta = state_delta - random_within_delta
            random_ridge_rows[baseline_index].append(
                {
                    "within_first_order": float(_safe_matmul(mean_gradient, random_within_delta)),
                    "outside_first_order": float(_safe_matmul(mean_gradient, random_outside_delta)),
                    "state_norm_start": row["state_norm_start"],
                    "state_norm_end": row["state_norm_end"],
                    "prompt_norm": row["prompt_norm"],
                    "spectral_tail": random_tail_energies[baseline_index],
                }
            )
        multi_item = _multi_position_item_metrics(
            base=base,
            changed=changed,
            path_results=tuple(path_result(float(position)) for position in positions),
            weights=weights,
            projector=subspace.projector,
            primary_within=within,
            primary_outside=outside,
        )
        if multi_item is not None:
            multi_position_items.append(multi_item)

    split = evaluation_count // 2
    primary_prediction = _fit_train_half_predictor(
        ridge_rows,
        targets,
        rank=selected_rank,
    )
    heldout_predictions = primary_prediction.heldout_predictions
    norm_rows = tuple({"prompt_norm": row["prompt_norm"]} for row in ridge_rows)
    norm_prediction = _fit_train_half_predictor(
        norm_rows,
        targets,
        rank=selected_rank,
        feature_names=("prompt_norm",),
    )
    random_predictions: list[tuple[float, ...]] = []
    random_selected_alphas: list[float] = []
    for baseline_rows in random_ridge_rows:
        fitted_baseline = _fit_train_half_predictor(
            baseline_rows,
            targets,
            rank=selected_rank,
        )
        random_predictions.append(fitted_baseline.heldout_predictions)
        random_selected_alphas.append(fitted_baseline.selected_alpha)
    random_median = aggregate_matched_rank_random_baselines(
        random_predictions,
        baseline_ranks=[selected_rank] * RANDOM_BASELINE_COUNT,
        target_rank=selected_rank,
    )
    norm_predictions = norm_prediction.heldout_predictions

    zero_matrix = _operating_point_matrix(
        adapter,
        calibration_items,
        np.zeros_like(prompt),
        perturbation_norm,
        seed + 10_000,
        task,
    )
    second_matrix = _operating_point_matrix(
        adapter,
        calibration_items,
        prompt,
        perturbation_norm,
        seed + 20_000,
        task,
    )
    overlaps: list[float] = []
    sign_agreements: list[float | None] = []
    mae_degradations: list[float] = []
    operating_details: list[JsonDict] = []
    for matrix, reference_prompt, name in (
        (zero_matrix, np.zeros_like(prompt), "zero_prompt"),
        (second_matrix, prompt, "second_independent_calibration_draw"),
    ):
        rank = min(selected_rank, _safe_matrix_rank(matrix))
        if rank < 1:
            other_projector = np.zeros_like(subspace.projector)
            other_tail = float(np.mean(np.sum(np.asarray(matrix, dtype=float) ** 2, axis=1)))
            overlap = 0.0
        else:
            other = fit_empirical_subspace(
                matrix,
                rank=rank,
                operating_point=name,
                calibration_distribution="isotropic_gaussian",
            )
            other_projector = other.projector
            other_tail = float(other.tail_energy)
            singular = _safe_singular_values(_safe_matmul(subspace.basis.T, other.basis))
            overlap = float(np.sum(singular**2) / selected_rank)
        alternate_rows, alternate_effects = _prediction_rows_at_operating_point(
            adapter,
            evaluation_sequence,
            evaluation_directions,
            prompt=reference_prompt,
            projector=other_projector,
            spectral_tail=other_tail,
            task=task,
        )
        alternate_predictions = primary_prediction.model.predict(alternate_rows[split:])
        sign_agreement = _paired_sign_agreement(signed_effects, alternate_effects)
        degradation = _relative_mae_degradation(
            targets[split:],
            heldout_predictions,
            tuple(abs(value) for value in alternate_effects[split:]),
            alternate_predictions,
        )
        overlaps.append(overlap)
        sign_agreements.append(sign_agreement)
        mae_degradations.append(degradation)
        operating_details.append(
            {
                "name": name,
                "calibration_rank": rank,
                "subspace_overlap": overlap,
                "readout_change_sign_agreement": sign_agreement,
                "transfer_mae_degradation": degradation,
            }
        )
    minimum_sign_agreement = (
        min(cast(list[float], sign_agreements))
        if sign_agreements and all(value is not None for value in sign_agreements)
        else None
    )
    operating_metrics = {
        "minimum_subspace_overlap": min(overlaps) if len(overlaps) == 2 else None,
        "minimum_readout_change_sign_agreement": minimum_sign_agreement,
        "maximum_transfer_mae_degradation": (
            max(mae_degradations) if len(mae_degradations) == 2 else None
        ),
    }
    operating_gate = evaluate_operating_point_gate(
        overlap=operating_metrics["minimum_subspace_overlap"],
        sign_agreement=operating_metrics["minimum_readout_change_sign_agreement"],
        mae_degradation=operating_metrics["maximum_transfer_mae_degradation"],
    )
    if len(multi_position_items) == evaluation_count:
        multi_sign_agreement: float | None = float(
            np.mean([item[0] for item in multi_position_items])
        )
        multi_share_difference: float | None = float(
            np.median([item[1] for item in multi_position_items])
        )
        multi_outside_fraction: float | None = max(item[2] for item in multi_position_items)
        multi_availability = "AVAILABLE"
    else:
        multi_sign_agreement = None
        multi_share_difference = None
        multi_outside_fraction = None
        multi_availability = "UNCERTAIN"
    multi_position_metrics: JsonDict = {
        "availability": multi_availability,
        "complete_item_count": len(multi_position_items),
        "required_item_count": evaluation_count,
        "sign_agreement": multi_sign_agreement,
        "median_within_share_difference": multi_share_difference,
        "cumulative_outside_fraction": multi_outside_fraction,
        "aggregation": "mean_sign_median_share_max_outside",
        "near_zero_rule": "exclude_as_unavailable_at_1e-12_times_max_one_effect_scale",
        "status_boundary": (
            "Implementation-defined conservative aggregation; the protocol freezes thresholds "
            "but not the item aggregation formula."
        ),
    }
    multi_gate = evaluate_multi_position_gate(
        sign_agreement=multi_sign_agreement,
        median_within_share_difference=multi_share_difference,
        cumulative_outside_fraction=multi_outside_fraction,
    )
    passing = sum(bool(row["ig_converged"]) for row in decompositions)
    return {
        "schema": "prompt_control_lab.prompt_control_cf_ped_pilot.v1",
        "scientific_status": "INCONCLUSIVE",
        "calibration_prompt_count": calibration_count,
        "evaluation_prompt_count": evaluation_count,
        "scale": scale_value,
        "selected_rank": selected_rank,
        "rank_selection": {
            "method": "nested_calibration_crossfit_one_se",
            "folds": rank_selection.fold_count,
            "candidates": [
                {
                    "rank": candidate.rank,
                    "mean_error": candidate.mean_error,
                    "standard_error": candidate.standard_error,
                }
                for candidate in rank_selection.candidates
            ],
        },
        "ig": {
            "orders": list(GAUSS_LEGENDRE_ORDERS),
            "passing_count": passing,
            "pass_fraction": passing / evaluation_count,
            "required_pass_fraction": 0.99,
        },
        "prediction": {
            "selected_alpha": primary_prediction.selected_alpha,
            "training_prompt_count": primary_prediction.training_count,
            "heldout_prompt_count": primary_prediction.heldout_count,
            "alpha_selection_folds": primary_prediction.fold_count,
            "heldout_predictions": list(heldout_predictions),
            "norm_only_selected_alpha": norm_prediction.selected_alpha,
            "norm_only_predictions": list(norm_predictions),
            "matched_rank_random_selected_alphas": random_selected_alphas,
            "matched_rank_random_aggregation": "per_item_median",
            "matched_rank_random_median": list(random_median),
        },
        "operating_point_metrics": operating_metrics,
        "operating_point_details": operating_details,
        "operating_point_gate": operating_gate.decision.value,
        "operating_point_claim_status": (
            "LOCAL_ONLY" if operating_gate.decision.value != "PASS" else "TRANSFER_GATE_PASSED"
        ),
        "multi_position_metrics": multi_position_metrics,
        "multi_position_gate": multi_gate.decision.value,
        "decompositions": decompositions,
    }


def run_repair_arms(
    *,
    failure_outcomes: Mapping[str, bool | None],
    random_draw: float,
    train: Callable[[str, int, float, float], Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    """Execute selected, uniform-random, and fixed-wrong repairs at matched budget."""

    selected = build_repair_plan(failure_outcomes).family
    random_family = select_random_family(random_draw)
    wrong_family = wrong_repair_family(selected)
    families = {
        "selected": selected,
        "random": random_family,
        "wrong": wrong_family,
    }
    output: dict[str, Mapping[str, object]] = {}
    for arm, family in families.items():
        result = dict(
            train(
                family.value,
                REPAIR_UPDATES,
                REPAIR_LEARNING_RATE,
                REPAIR_AUXILIARY_GRADIENT_RATIO,
            )
        )
        result["family"] = family.value
        output[arm] = result
    return output


def execute_pilot(
    spec: PilotSpec,
    *,
    dependencies: PilotExecutionDependencies,
) -> PilotExecutionResult:
    """Hold the one-writer lease for the complete evidence mutation."""

    if spec.evidence_dir is None:
        raise ValueError("Pilot execution requires evidence_dir")
    worker_context = resolve_pilot_worker_context(spec)
    evidence_dir = worker_context.evidence_dir if worker_context is not None else spec.evidence_dir
    lock_path = evidence_dir.parent / f".{evidence_dir.name}.writer.lock"
    with ExclusiveFileLock(lock_path):
        return _execute_pilot_unlocked(
            spec,
            dependencies=dependencies,
            worker_context=worker_context,
        )


def _execute_pilot_unlocked(
    spec: PilotSpec,
    *,
    dependencies: PilotExecutionDependencies,
    worker_context: PilotWorkerContext | None = None,
) -> PilotExecutionResult:
    """Execute a smoke/training Pilot while keeping science and lifecycle separate."""

    if spec.execution_mode not in {"pilot_smoke", "pilot_training"}:
        raise ValueError("execute_pilot accepts pilot_smoke or pilot_training only")
    if spec.evidence_dir is None:
        raise ValueError("Pilot execution requires evidence_dir")
    declared_model_ids = _csv(spec.protocol_groups["models"].get("ids"))
    if worker_context is None:
        model_ids = declared_model_ids
        evidence_dir = spec.evidence_dir
    else:
        model_ids = (worker_context.model_id,)
        evidence_dir = worker_context.evidence_dir
    tasks = _pilot_tasks(spec.protocol_groups["tasks"])
    seeds = _integer_csv(spec.protocol_groups["training"].get("seeds"))
    if spec.execution_mode == "pilot_smoke":
        seeds = seeds[:1]

    # Downloads and file validation are serialized and completed before any adapter session.
    for model_id in model_ids:
        dependencies.prepare_model(model_id)
    manifests = {task: dependencies.load_manifest(task) for task in tasks}
    protocol = _enriched_pilot_protocol(
        spec,
        manifests=manifests,
        seeds=seeds,
        worker_context=worker_context,
    )
    store = PromptControlEvidenceStore(
        evidence_dir,
        assigned_model_id=(worker_context.model_id if worker_context is not None else None),
    )
    store.initialize(protocol)
    store.recover()

    existing_status = store.read_pilot_status()
    invalid = existing_status.get("scientific_status") == "INVALID"
    structurally_underpowered = "structurally_underpowered_equivalence_gate" in str(
        existing_status.get("scientific_reason", "")
    )
    stop_new_stages = False
    for model_id in model_ids:
        session_factory = dependencies.adapter_session
        session = (
            session_factory(model_id)
            if session_factory is not None
            else nullcontext(dependencies.acquire_adapter(model_id))
        )
        try:
            with session as adapter:
                _append_event(
                    store,
                    model_id,
                    "runtime",
                    "RUNTIME_METADATA",
                    payload=build_runtime_metadata(spec, adapter, model_id),
                    execution_attempt=(
                        worker_context.execution_attempt if worker_context is not None else None
                    ),
                )
                if not _capabilities_complete(adapter):
                    _append_event(
                        store,
                        model_id,
                        "capability",
                        "CAPABILITY_MISSING",
                        execution_attempt=(
                            worker_context.execution_attempt if worker_context is not None else None
                        ),
                    )
                    continue
                p0_by_task: dict[str, P0Result] = {}
                for task in tasks:
                    manifest = manifests[task]
                    p0 = run_p0(adapter, manifest, task=task)
                    p0_by_task[task] = p0
                    _append_event(store, model_id, task, "P0", payload=p0.to_dict())
                    if not p0.valid:
                        invalid = True
                        continue
                    if spec.execution_mode == "pilot_smoke":
                        _publish_smoke_run(store, model_id, task, seeds[0], p0)
                if spec.execution_mode == "pilot_smoke":
                    continue
                if not all(p0_by_task.get(task) and p0_by_task[task].valid for task in tasks):
                    continue
                selected_scale = select_joint_p0_scale(adapter, manifests, seed=1101)
                _append_event(
                    store,
                    model_id,
                    "joint",
                    "SCALE_SELECTION",
                    payload={"selected_scale": selected_scale},
                )
                if selected_scale is None:
                    invalid = True
                    continue
                for task in tasks:
                    manifest = manifests[task]
                    run_losses: dict[int, tuple[Sequence[float], Sequence[int | float]]] = {}
                    trained_prompts: dict[int, Any] = {}
                    for seed in seeds:
                        if stop_new_stages:
                            break
                        state = store.queue_run(model_id, task, seed)
                        if state.lifecycle_status is RunLifecycleStatus.COMPLETE:
                            run_losses[seed] = _read_completed_losses(store, state.relative_path)
                            trained_prompts[seed] = _read_completed_prompt(
                                store, state.relative_path
                            )
                            continue
                        attempts = _run_attempt_count(store, state.relative_path)
                        if not should_attempt_run(
                            state.lifecycle_status,
                            attempts=attempts,
                        ):
                            _append_event(
                                store,
                                model_id,
                                task,
                                "RETRY_EXHAUSTED",
                                seed=seed,
                            )
                            continue
                        handle = store.begin_run(model_id, task, seed)
                        if state.lifecycle_status is not RunLifecycleStatus.PREEMPTED:
                            attempts += 1
                        store.write_run_json(
                            handle,
                            "attempt.json",
                            {"attempts": attempts, "max_attempts": 2},
                        )
                        try:
                            result = train_soft_prompt(
                                adapter,
                                manifest,
                                seed=seed,
                                resume_path=handle.staging_dir / "checkpoint.json",
                                pre_batch_boundary=dependencies.pre_batch_boundary,
                            )
                            run_payload: JsonDict = {
                                "seed": seed,
                                "best_step": result.best_step,
                                "updates_completed": result.updates_completed,
                                "selection_losses": {
                                    str(key): value
                                    for key, value in result.selection_losses.items()
                                },
                                "item_losses": list(result.item_losses),
                                "item_loss_unit": "assistant_total_nll",
                                "token_counts": list(result.token_counts),
                                "scientific_status": "INCONCLUSIVE",
                            }
                            store.write_run_json(handle, "result.json", run_payload)
                            store.complete_run(handle)
                            run_losses[seed] = (result.item_losses, result.token_counts)
                            trained_prompts[seed] = result.prompt
                            _append_event(store, model_id, task, "P1_COMPLETE", seed=seed)
                        except Exception as exc:
                            if isinstance(exc, ExternalGpuJob):
                                store.preempt_run(model_id, task, seed, reason=str(exc))
                                stop_new_stages = True
                                break
                            store.fail_run(model_id, task, seed, reason=str(exc))
                            _append_event(store, model_id, task, "P1_FAILED", seed=seed)
                    pairs = eligible_run_pairs(run_losses) if len(run_losses) >= 2 else ()
                    design_boundary = assess_equivalence_design(
                        len(tuple(manifest.pools["pseudo_heldout"]))
                    )
                    structurally_underpowered = structurally_underpowered or bool(
                        design_boundary["structurally_underpowered_equivalence_gate"]
                    )
                    _append_event(
                        store,
                        model_id,
                        task,
                        "PAIR_ANALYSIS",
                        payload={
                            "eligible_pairs": [list(pair) for pair in pairs],
                            "design_boundary": design_boundary,
                            "cell_scientific_status": (
                                "INCONCLUSIVE" if not pairs else "PAIR_ANALYSIS_ELIGIBLE_PILOT_ONLY"
                            ),
                        },
                    )
                    for pair_index, pair in enumerate(pairs):
                        try:
                            analysis = run_cf_ped_analysis(
                                adapter,
                                manifest,
                                trained_prompt=trained_prompts[pair[0]],
                                scale=selected_scale,
                                seed=pair[0],
                                task=task,
                            )
                        except (ArithmeticError, TypeError, ValueError) as exc:
                            invalid = True
                            _append_event(
                                store,
                                model_id,
                                task,
                                "CF_PED_INVALID",
                                payload={"pair": list(pair), "reason": str(exc)},
                            )
                            continue
                        _append_event(
                            store,
                            model_id,
                            task,
                            "CF_PED_COMPLETE",
                            payload={"pair": list(pair), "analysis": analysis},
                        )
                        decompositions = cast(
                            list[Mapping[str, object]], analysis["decompositions"]
                        )
                        shard_name = _safe_shard_name(model_id, task, pair_index)
                        if not (store.tensor_shards_dir / f"{shard_name}.npz").exists():
                            store.write_tensor_shard(
                                shard_name,
                                true_effect=[row["true_effect"] for row in decompositions],
                                within_effect=[row["within_effect"] for row in decompositions],
                                outside_effect=[row["outside_effect"] for row in decompositions],
                                numerical_remainder=[
                                    row["numerical_remainder"] for row in decompositions
                                ],
                            )
                    if pairs and dependencies.repair_train is not None:
                        repairs = run_repair_arms(
                            failure_outcomes={"control": False},
                            random_draw=_stable_draw(model_id, task),
                            train=dependencies.repair_train,
                        )
                        _append_event(
                            store,
                            model_id,
                            task,
                            "REPAIR_COMPLETE",
                            payload={key: dict(value) for key, value in repairs.items()},
                        )
        except (RuntimeError, ValueError) as exc:
            _append_event(
                store,
                model_id,
                "model",
                "MODEL_UNAVAILABLE",
                payload={"reason": str(exc)},
                execution_attempt=(
                    worker_context.execution_attempt if worker_context is not None else None
                ),
            )
            continue

    status = "INVALID" if invalid else "INCONCLUSIVE"
    if invalid:
        reason = (
            "At least one Pilot bundle failed a non-finite, state, gradient, "
            "identity/no-op, or direction-control gate."
        )
    elif structurally_underpowered:
        reason = (
            "structurally_underpowered_equivalence_gate: the frozen 40-item paired TOST "
            "cannot fit a 90% interval inside the frozen 0.10 paired-SD margin; real TOST "
            "results are retained, affected cells are INCONCLUSIVE, and pair-dependent "
            "CF-PED and repair are not triggered."
        )
    else:
        reason = (
            "Pilot compatibility evidence is non-production and cannot validate the paper claim."
        )
    store.set_scientific_status(status, reason=reason)
    if invalid and not store.run_states():
        store.complete_terminal_gate_without_runs()
    states = tuple(store.recover())
    return PilotExecutionResult(
        lifecycle_status=str(store.read_pilot_status()["lifecycle_status"]),
        scientific_status=status,
        evidence_dir=evidence_dir,
        complete_runs=sum(
            state.lifecycle_status is RunLifecycleStatus.COMPLETE for state in states
        ),
        failed_runs=sum(state.lifecycle_status is RunLifecycleStatus.FAILED for state in states),
        preempted_runs=sum(
            state.lifecycle_status is RunLifecycleStatus.PREEMPTED for state in states
        ),
    )


def summarize_internal_evidence(evidence_dir: Path) -> JsonDict:
    """Validate internal evidence and return a submission-safe aggregate summary."""

    store = PromptControlEvidenceStore.open(evidence_dir)
    status = store.read_pilot_status()
    records: list[object] = []
    for line in store.records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("internal records.jsonl contains a non-object")
            records.append(value)
    scientific = str(status["scientific_status"])
    if scientific == "SUPPORTED_WITHIN_SCOPE":
        raise ValueError("Pilot evidence cannot carry a supported scientific status")
    environments: dict[str, JsonDict] = {}
    for record in records:
        if not isinstance(record, Mapping) or record.get("event") != "RUNTIME_METADATA":
            continue
        payload = record.get("payload")
        if not isinstance(payload, Mapping):
            raise ValueError("RUNTIME_METADATA payload must be an object")
        normalized = cast(JsonDict, dict(payload))
        validate_semantic_provenance(normalized)
        model_id = str(normalized.get("model_id", ""))
        if not model_id:
            raise ValueError("RUNTIME_METADATA requires model_id")
        previous = environments.get(model_id)
        if previous is not None and previous != normalized:
            raise ValueError("conflicting RUNTIME_METADATA records for one model")
        environments[model_id] = normalized
    return {
        "schema": "prompt_control_lab.prompt_control_pilot_aggregate.v1",
        "scientific_status": scientific,
        "lifecycle_status": str(status["lifecycle_status"]),
        "record_count": len(records),
        "production_evidence": False,
        "reason": str(status["scientific_reason"]),
        "model_environments": [environments[key] for key in sorted(environments)],
    }


def build_runtime_metadata(spec: PilotSpec, adapter: PilotAdapter, model_id: str) -> JsonDict:
    """Collect only semantic, submission-whitelisted runtime metadata."""

    runtime_group = spec.protocol_groups.get("runtime", {})
    dtype = str(runtime_group.get("dtype", "bfloat16"))
    quantization = str(runtime_group.get("quantization", "none"))
    pytorch_version = _package_version("torch")
    transformers_version = _package_version("transformers")
    torch = sys.modules.get("torch")
    cuda = "not_available"
    gpu = "not_available"
    if torch is not None:
        cuda_value = getattr(getattr(torch, "version", None), "cuda", None)
        cuda = str(cuda_value) if cuda_value else "not_available"
        try:
            if bool(torch.cuda.is_available()):
                gpu = str(torch.cuda.get_device_name(0))
        except (AssertionError, RuntimeError):
            gpu = "not_available"
    capabilities = getattr(adapter, "capabilities", None)
    required = (
        "soft_prompt_gradient",
        "state_readout_gradients",
        "named_layer_states",
        "identity_and_noop_checks",
    )
    supported = [name for name in required if bool(getattr(capabilities, name, False))]
    missing = [name for name in required if name not in supported]
    paths = tuple(str(value) for value in getattr(capabilities, "intervention_paths", ()))
    supported.extend(f"intervention:{path}" for path in paths)
    semantics = getattr(capabilities, "state_semantics", {})
    boundaries = ["pure_text_only"]
    if isinstance(semantics, Mapping):
        boundaries.extend(f"{key}:{value}" for key, value in sorted(semantics.items()))
    metadata: JsonDict = {
        "model_id": model_id,
        "tokenizer_name": model_id,
        "tokenizer_version": transformers_version,
        "chat_template_name": "official_model_chat_template",
        "chat_template_version": "pcl_template_span_semantics_v1",
        "environment": {
            "python": platform.python_version(),
            "pytorch": pytorch_version,
            "transformers": transformers_version,
            "cuda": cuda,
            "gpu": gpu,
            "dtype": dtype,
            "quantization": quantization,
        },
        "capabilities": {
            "supported": supported,
            "missing": missing,
            "boundaries": boundaries,
        },
    }
    validate_semantic_provenance(metadata)
    return metadata


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not_installed"


def _mean_loss(
    adapter: PilotAdapter,
    items: Sequence[Any],
    prompt: Any,
    readout: ReadoutSpec,
) -> float:
    total_nll, token_counts = _item_losses(adapter, items, prompt, readout)
    if not total_nll or not all(math.isfinite(value) for value in total_nll):
        raise ValueError("selection loss is empty or non-finite")
    normalized = tuple(total / count for total, count in zip(total_nll, token_counts, strict=True))
    return sum(normalized) / len(normalized)


def _whitebox_path_result(
    adapter: PilotAdapter,
    item: Any,
    prompt: Any,
    readout: ReadoutSpec,
) -> Any:
    batch = adapter.encode_supervised(str(item.prompt), str(item.gold))
    return adapter.forward_soft_prompt(
        batch,
        _from_numpy_like(prompt, adapter),
        readout=readout,
        compute_prompt_gradient=False,
        compute_state_gradients=True,
    )


def _final_state_vector(result: Any) -> Any:
    if not result.states:
        raise ValueError("white-box result contains no named states")
    state = _to_numpy(tuple(result.states.values())[-1], dtype="float64")
    if state.ndim == 3:
        state = state[0, int(result.shifted_pre_answer_index)]
    elif state.ndim == 2:
        state = state[int(result.shifted_pre_answer_index)]
    elif state.ndim != 1:
        raise ValueError("named state has unsupported shape")
    return state


def _final_state_gradient(result: Any) -> Any:
    gradients = getattr(result, "state_gradients", None)
    if not gradients:
        raise ValueError("adapter did not return state-readout gradients")
    gradient = _to_numpy(tuple(gradients.values())[-1], dtype="float64")
    if gradient.ndim == 3:
        gradient = gradient[0, int(result.shifted_pre_answer_index)]
    elif gradient.ndim == 2:
        gradient = gradient[int(result.shifted_pre_answer_index)]
    elif gradient.ndim != 1:
        raise ValueError("state-readout gradient has unsupported shape")
    return gradient


def _state_gradient_effect(
    position: float,
    *,
    gradient_fn: Callable[[float], Any],
    delta: Any,
) -> float:
    return float(_safe_matmul(gradient_fn(position), delta))


def _median_embedding_norm(adapter: PilotAdapter, prompt: Any) -> float:
    np = _numpy()
    embedding = getattr(adapter, "input_embeddings", None)
    weight = getattr(embedding, "weight", None)
    matrix = _to_numpy(weight, dtype="float64") if weight is not None else np.asarray(prompt)
    norms = np.linalg.norm(matrix, axis=1)
    median = float(np.median(norms))
    if not math.isfinite(median) or median <= 0:
        raise ValueError("median embedding norm must be finite and positive")
    return median


def _intervention_vector(adapter: PilotAdapter, hidden_size: int) -> Any:
    np = _numpy()
    vector = np.ones(int(hidden_size), dtype=np.float32) / math.sqrt(float(hidden_size))
    embedding = getattr(adapter, "input_embeddings", None)
    weight = getattr(embedding, "weight", None)
    if weight is None:
        return vector
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        return vector
    return torch.as_tensor(vector, device=weight.device, dtype=weight.dtype)


def _gaussian_direction(rng: Any, shape: Sequence[int], norm: float) -> Any:
    np = _numpy()
    direction = rng.normal(size=tuple(shape))
    length = float(np.linalg.norm(direction))
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Gaussian perturbation direction is degenerate")
    return direction * (float(norm) / length)


def _multi_position_item_metrics(
    *,
    base: Any,
    changed: Any,
    path_results: Sequence[Any],
    weights: Any,
    projector: Any,
    primary_within: float,
    primary_outside: float,
) -> tuple[float, float, float] | None:
    """Return conservative tokenwise/cumulative metrics for one fully observed item.

    The optional adapter contract is explicit: every result must expose
    ``scored_position_indices`` and, for each named layer,
    ``scored_position_state_gradients`` shaped ``[Q, batch, sequence, hidden]``.
    Partial tensors are unavailable rather than being relabelled as multi-position evidence.
    """

    np = _numpy()
    base_payload = _scored_position_payload(base)
    changed_payload = _scored_position_payload(changed)
    path_payloads = tuple(_scored_position_payload(result) for result in path_results)
    if (
        base_payload is None
        or changed_payload is None
        or any(payload is None for payload in path_payloads)
    ):
        return None
    base_indices, _base_gradients, base_states = base_payload
    changed_indices, _changed_gradients, changed_states = changed_payload
    concrete_path_payloads = cast(
        tuple[tuple[tuple[int, ...], Any, Any], ...],
        path_payloads,
    )
    if changed_indices != base_indices or any(
        payload[0] != base_indices for payload in concrete_path_payloads
    ):
        return None
    if not base_indices or base_indices[0] != int(base.shifted_pre_answer_index):
        return None
    state_delta = changed_states - base_states
    within_delta = _safe_matmul(state_delta, projector)
    outside_delta = state_delta - within_delta
    gradients = np.asarray([payload[1] for payload in concrete_path_payloads], dtype=float)
    weight_array = np.asarray(weights, dtype=float)
    if gradients.shape[0] != weight_array.shape[0]:
        return None
    mean_gradients = 0.5 * np.sum(
        weight_array[:, None, None, None] * gradients,
        axis=0,
    )
    token_within = np.sum(mean_gradients * within_delta[None, :, :], axis=(1, 2))
    token_outside = np.sum(mean_gradients * outside_delta[None, :, :], axis=(1, 2))
    cumulative_within = float(np.sum(token_within))
    cumulative_outside = float(np.sum(token_outside))
    primary_scale = abs(float(primary_within)) + abs(float(primary_outside))
    cumulative_scale = abs(cumulative_within) + abs(cumulative_outside)
    epsilon = 1e-12 * max(1.0, primary_scale, cumulative_scale)
    if primary_scale <= epsilon or cumulative_scale <= epsilon:
        return None
    if abs(float(primary_within)) <= epsilon or abs(cumulative_within) <= epsilon:
        return None
    sign_agreement = float(
        math.copysign(1.0, float(primary_within)) == math.copysign(1.0, cumulative_within)
    )
    primary_share = abs(float(primary_within)) / primary_scale
    cumulative_share = abs(cumulative_within) / cumulative_scale
    share_difference = abs(primary_share - cumulative_share)
    outside_fraction = abs(cumulative_outside) / cumulative_scale
    return sign_agreement, share_difference, outside_fraction


def _scored_position_payload(result: Any) -> tuple[tuple[int, ...], Any, Any] | None:
    np = _numpy()
    raw_indices = getattr(result, "scored_position_indices", None)
    gradients_by_layer = getattr(result, "scored_position_state_gradients", None)
    states_by_layer = getattr(result, "states", None)
    if (
        not isinstance(raw_indices, Sequence)
        or isinstance(raw_indices, (str, bytes))
        or not isinstance(gradients_by_layer, Mapping)
        or not gradients_by_layer
        or not isinstance(states_by_layer, Mapping)
        or not states_by_layer
    ):
        return None
    try:
        indices = tuple(int(value) for value in raw_indices)
    except (TypeError, ValueError):
        return None
    if not indices or len(set(indices)) != len(indices) or any(index < 0 for index in indices):
        return None
    last_layer = tuple(states_by_layer)[-1]
    if last_layer not in gradients_by_layer:
        return None
    gradients = _to_numpy(gradients_by_layer[last_layer], dtype="float64")
    if gradients.ndim == 4:
        if gradients.shape[1] != 1:
            return None
        gradients = gradients[:, 0]
    if gradients.ndim != 3 or gradients.shape[0] != len(indices):
        return None
    state = _to_numpy(states_by_layer[last_layer], dtype="float64")
    if state.ndim == 3:
        if state.shape[0] != 1:
            return None
        state = state[0]
    if state.ndim != 2 or gradients.shape[1] != state.shape[0]:
        return None
    if gradients.shape[2] != state.shape[1] or max(indices) >= state.shape[0]:
        return None
    selected_gradients = gradients[:, indices, :]
    selected_states = state[list(indices)]
    if not np.isfinite(selected_gradients).all() or not np.isfinite(selected_states).all():
        return None
    return indices, selected_gradients, selected_states


def _prediction_rows_at_operating_point(
    adapter: PilotAdapter,
    items: Sequence[Any],
    directions: Sequence[Any],
    *,
    prompt: Any,
    projector: Any,
    spectral_tail: float,
    task: str,
) -> tuple[tuple[dict[str, float], ...], tuple[float, ...]]:
    """Recompute frozen predictor features for paired items/directions at one point."""

    np = _numpy()
    if len(items) != len(directions) or not items:
        raise ValueError("operating-point evaluation needs paired non-empty items and directions")
    rows: list[dict[str, float]] = []
    signed_effects: list[float] = []
    for item, direction in zip(items, directions, strict=True):
        readout = build_item_readout(adapter, item, task=task)
        base = _whitebox_path_result(adapter, item, prompt, readout)
        changed = _whitebox_path_result(adapter, item, prompt + direction, readout)
        state_start = _final_state_vector(base)
        state_end = _final_state_vector(changed)
        state_delta = state_end - state_start
        true_effect = float(changed.readout_value - base.readout_value)
        cache: dict[float, Any] = {}

        def state_gradient(
            position: float,
            current_cache: dict[float, Any] = cache,
            current_item: Any = item,
            current_direction: Any = direction,
            current_readout: ReadoutSpec = readout,
        ) -> Any:
            key = float(position)
            result = current_cache.get(key)
            if result is None:
                result = _whitebox_path_result(
                    adapter,
                    current_item,
                    prompt + key * current_direction,
                    current_readout,
                )
                current_cache[key] = result
            return _final_state_gradient(result)

        integration = adaptive_gauss_legendre(
            partial(_state_gradient_effect, gradient_fn=state_gradient, delta=state_delta),
            r0=float(base.readout_value),
            r1=float(changed.readout_value),
        )
        order = integration.order if integration.order in GAUSS_LEGENDRE_ORDERS else 64
        nodes, weights = gauss_legendre_nodes_weights(order)
        positions = 0.5 * (nodes + 1.0)
        gradients = np.asarray([state_gradient(float(position)) for position in positions])
        mean_gradient = 0.5 * np.sum(weights[:, None] * gradients, axis=0)
        within_delta = _safe_matmul(projector, state_delta)
        outside_delta = state_delta - within_delta
        rows.append(
            {
                "within_first_order": float(_safe_matmul(mean_gradient, within_delta)),
                "outside_first_order": float(_safe_matmul(mean_gradient, outside_delta)),
                "state_norm_start": float(np.linalg.norm(state_start)),
                "state_norm_end": float(np.linalg.norm(state_end)),
                "prompt_norm": float(np.linalg.norm(prompt)),
                "spectral_tail": float(spectral_tail),
            }
        )
        signed_effects.append(true_effect)
    return tuple(rows), tuple(signed_effects)


def _paired_sign_agreement(reference: Sequence[float], alternate: Sequence[float]) -> float | None:
    if len(reference) != len(alternate) or not reference:
        raise ValueError("sign agreement requires equal non-empty paired effects")
    maximum = max(abs(float(value)) for value in (*reference, *alternate))
    epsilon = 1e-12 * max(1.0, maximum)
    comparisons = [
        math.copysign(1.0, float(left)) == math.copysign(1.0, float(right))
        for left, right in zip(reference, alternate, strict=True)
        if abs(float(left)) > epsilon and abs(float(right)) > epsilon
    ]
    return sum(comparisons) / len(comparisons) if comparisons else None


def _relative_mae_degradation(
    reference_targets: Sequence[float],
    reference_predictions: Sequence[float],
    alternate_targets: Sequence[float],
    alternate_predictions: Sequence[float],
) -> float:
    np = _numpy()
    if (
        len(reference_targets) != len(reference_predictions)
        or len(alternate_targets) != len(alternate_predictions)
        or not reference_targets
        or not alternate_targets
    ):
        raise ValueError("MAE degradation requires paired non-empty predictions")
    reference_mae = float(
        np.mean(
            np.abs(
                np.asarray(reference_predictions, dtype=float)
                - np.asarray(reference_targets, dtype=float)
            )
        )
    )
    alternate_mae = float(
        np.mean(
            np.abs(
                np.asarray(alternate_predictions, dtype=float)
                - np.asarray(alternate_targets, dtype=float)
            )
        )
    )
    target_scale = float(np.mean(np.abs(np.asarray(reference_targets, dtype=float))))
    denominator = max(reference_mae, 1e-12 * max(1.0, target_scale))
    return (alternate_mae - reference_mae) / denominator


def _operating_point_matrix(
    adapter: PilotAdapter,
    items: Sequence[Any],
    prompt: Any,
    perturbation_norm: float,
    seed: int,
    task: str,
) -> Any:
    np = _numpy()
    rng = np.random.default_rng(seed)
    rows: list[Any] = []
    for index in range(32):
        direction = _gaussian_direction(rng, prompt.shape, perturbation_norm)
        item = items[index % len(items)]
        readout = build_item_readout(adapter, item, task=task)
        base = _whitebox_path_result(adapter, item, prompt, readout)
        changed = _whitebox_path_result(adapter, item, prompt + direction, readout)
        rows.append(_final_state_vector(changed) - _final_state_vector(base))
    return np.asarray(rows, dtype=float)


def _item_losses(
    adapter: PilotAdapter,
    items: Sequence[Any],
    prompt: Any,
    readout: ReadoutSpec,
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Return per-item total assistant NLL and supervised assistant-token counts."""

    total_nll: list[float] = []
    counts: list[int] = []
    for item in items:
        batch = adapter.encode_supervised(str(item.prompt), str(item.gold))
        result = adapter.forward_soft_prompt(
            batch,
            _from_numpy_like(prompt, adapter),
            readout=readout,
            compute_prompt_gradient=False,
        )
        mean_loss = float(result.loss)
        if not math.isfinite(mean_loss):
            raise ValueError("item loss is non-finite")
        labels = getattr(batch, "labels", None)
        if labels is None:
            count = max(1, len(str(item.gold).split()))
        else:
            count = int((_to_numpy(labels) != -100).sum())
        count = max(1, count)
        total_nll.append(mean_loss * count)
        counts.append(count)
    return tuple(total_nll), tuple(counts)


def _from_numpy_like(prompt: Any, adapter: PilotAdapter) -> Any:
    np = _numpy()
    array = np.asarray(prompt, dtype=np.float32)
    embedding = getattr(adapter, "input_embeddings", None)
    weight = getattr(embedding, "weight", None)
    if weight is None:
        return array
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        return array
    return torch.as_tensor(array, dtype=torch.float32, device=weight.device)


def _to_numpy(value: Any, *, dtype: str | None = None) -> Any:
    np = _numpy()
    if hasattr(value, "detach"):
        detached = value.detach()
        if str(getattr(detached, "dtype", "")).casefold() in {
            "torch.bfloat16",
            "bfloat16",
        }:
            detached = detached.float()
        detached = detached.cpu().numpy()
    else:
        detached = value
    return np.asarray(detached, dtype=dtype)


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - pilot extra supplies NumPy
        raise RuntimeError("NumPy is required for prompt-control Pilot execution") from exc
    return np


def _safe_singular_values(matrix: Any) -> Any:
    np = _numpy()
    torch = sys.modules.get("torch")
    if torch is None:
        return np.linalg.svd(matrix, compute_uv=False)
    tensor = torch.as_tensor(matrix, dtype=torch.float64)
    return torch.linalg.svdvals(tensor).cpu().numpy()


def _safe_matrix_rank(matrix: Any) -> int:
    np = _numpy()
    singular = _safe_singular_values(matrix)
    if not len(singular):
        return 0
    tolerance = max(np.asarray(matrix).shape) * np.finfo(float).eps * float(singular[0])
    return int(np.sum(singular > tolerance))


def _safe_qr(matrix: Any) -> tuple[Any, Any]:
    np = _numpy()
    torch = sys.modules.get("torch")
    if torch is None:
        return cast(tuple[Any, Any], np.linalg.qr(matrix, mode="reduced"))
    tensor = torch.as_tensor(matrix, dtype=torch.float64)
    q_value, r_value = torch.linalg.qr(tensor, mode="reduced")
    return q_value.cpu().numpy(), r_value.cpu().numpy()


def _safe_matmul(left: Any, right: Any) -> Any:
    np = _numpy()
    torch = sys.modules.get("torch")
    if torch is None:
        return np.matmul(left, right)
    left_tensor = torch.as_tensor(left, dtype=torch.float64)
    right_tensor = torch.as_tensor(right, dtype=torch.float64)
    return torch.matmul(left_tensor, right_tensor).cpu().numpy()


def _recipe_signature(recipe: FrozenTrainingRecipe) -> JsonDict:
    return cast(JsonDict, json.loads(json.dumps(asdict(recipe))))


def _write_checkpoint(
    path: Path,
    *,
    seed: int,
    recipe: FrozenTrainingRecipe,
    prompt: Any,
    first_moment: Any,
    second_moment: Any,
    updates_completed: int,
    selection_losses: Mapping[int, float],
    prompt_checkpoints: Mapping[int, Any],
) -> None:
    value = {
        "seed": seed,
        "recipe": _recipe_signature(recipe),
        "prompt": prompt.tolist(),
        "first_moment": first_moment.tolist(),
        "second_moment": second_moment.tolist(),
        "updates_completed": updates_completed,
        "selection_losses": {str(key): value for key, value in selection_losses.items()},
        "prompt_checkpoints": {
            str(key): value.tolist() for key, value in prompt_checkpoints.items()
        },
    }
    _atomic_json(path, value)


def _read_checkpoint(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("resume checkpoint must be an object")
    return cast(dict[str, Any], value)


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _csv(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        result = tuple(item.strip() for item in value.split(",") if item.strip())
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = tuple(str(item).strip() for item in value if str(item).strip())
    else:
        raise ValueError("expected a comma-separated value or list")
    if not result:
        raise ValueError("protocol list cannot be empty")
    return result


def _enriched_pilot_protocol(
    spec: PilotSpec,
    *,
    manifests: Mapping[str, Any],
    seeds: Sequence[int],
    worker_context: PilotWorkerContext | None = None,
) -> JsonDict:
    """Attach deterministic item manifests and named random streams to protocol.json."""

    protocol = dict(spec.protocol_dict())
    protocol["pilot_manifests"] = {
        task: _manifest_protocol_payload(manifest) for task, manifest in sorted(manifests.items())
    }
    data_group = spec.protocol_groups.get("data", {})
    raw_split_seed = data_group.get("split_seed")
    split_seed = (
        int(raw_split_seed)
        if isinstance(raw_split_seed, (int, float, str)) and str(raw_split_seed).strip()
        else None
    )
    p0_seed = int(seeds[0])
    protocol["random_streams"] = {
        "data_split_seed": split_seed,
        "training_seeds": [int(seed) for seed in seeds],
        "p0_seed": p0_seed,
        "scale_direction_seed": p0_seed + 5000,
        "cf_ped_seed_source": "left_run_seed",
        "operating_point_seed_offsets": [10000, 20000],
        "repair_draw_rule": "deterministic_model_task_arithmetic",
    }
    if worker_context is not None:
        protocol["worker_scope"] = {
            "model_id": worker_context.model_id,
            "evidence_scope": "model_only",
            "deferred_outputs": True,
        }
    return cast(JsonDict, protocol)


def _manifest_protocol_payload(manifest: Any) -> JsonDict:
    to_dict = getattr(manifest, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if not isinstance(payload, Mapping):
            raise ValueError("Pilot manifest to_dict() must return an object")
        return cast(JsonDict, dict(payload))
    pools = getattr(manifest, "pools", None)
    if not isinstance(pools, Mapping):
        raise ValueError("Pilot manifest must expose named item pools")
    serialized_pools: dict[str, list[JsonDict]] = {}
    for name, items in pools.items():
        serialized_items: list[JsonDict] = []
        for item in items:
            if hasattr(item, "__dataclass_fields__"):
                raw_item = asdict(item)
            else:
                raw_item = {
                    key: getattr(item, key)
                    for key in (
                        "item_id",
                        "task",
                        "source_split",
                        "row_index",
                        "prompt",
                        "gold",
                        "answer",
                        "stratum",
                    )
                    if hasattr(item, key)
                }
            if not raw_item.get("item_id"):
                raise ValueError("Pilot manifest items must expose item_id")
            serialized_items.append(cast(JsonDict, raw_item))
        serialized_pools[str(name)] = serialized_items
    return {"pools": serialized_pools}


def _integer_csv(value: object) -> tuple[int, ...]:
    return tuple(int(item) for item in _csv(value))


def _pilot_tasks(group: Mapping[str, object]) -> tuple[str, ...]:
    raw = group.get("pilot", group.get("tasks"))
    if raw is None:
        mechanism = _csv(group.get("mechanism", ""))
        pressure = _csv(group.get("pressure", ""))
        raw_tasks = (*mechanism, *pressure)
    else:
        raw_tasks = _csv(raw)
    normalized = tuple(_normal_task(task) for task in raw_tasks)
    if normalized != ("ecqa", "math"):
        raise ValueError("Pilot tasks must be exactly ECQA and MATH-500")
    return normalized


def _normal_task(task: str) -> str:
    lowered = task.strip().lower()
    if lowered == "ecqa":
        return "ecqa"
    if lowered in {"math", "math500", "math-500"}:
        return "math"
    raise ValueError(f"unsupported Pilot task: {task}")


def _capabilities_complete(adapter: PilotAdapter) -> bool:
    capabilities = adapter.capabilities
    return all(
        bool(getattr(capabilities, name, False))
        for name in (
            "soft_prompt_gradient",
            "named_layer_states",
            "identity_and_noop_checks",
        )
    )


def _is_parseable(task: str, generated: str) -> bool:
    text = generated.strip()
    if _normal_task(task) == "ecqa":
        return text[:1] in "ABCDE"
    return "Final Answer:" in text


def _append_event(
    store: PromptControlEvidenceStore,
    model_id: str,
    task: str,
    event: str,
    *,
    seed: int = 0,
    payload: Mapping[str, object] | None = None,
    execution_attempt: int | None = None,
) -> None:
    record: dict[str, object] = {
        "model_id": model_id,
        "task_id": task,
        "seed": seed,
        "event": event,
        "payload": dict(payload or {}),
    }
    if execution_attempt is not None:
        if event not in {
            "RUNTIME_METADATA",
            "CAPABILITY_MISSING",
            "MODEL_UNAVAILABLE",
        }:
            raise ValueError(
                "execution_attempt is limited to runtime and model-availability records"
            )
        if execution_attempt not in {0, 1}:
            raise ValueError("execution_attempt must be 0 or 1")
        record["execution_attempt"] = execution_attempt
    store.append_record(record)


def _publish_smoke_run(
    store: PromptControlEvidenceStore,
    model_id: str,
    task: str,
    seed: int,
    result: P0Result,
) -> None:
    state = store.queue_run(model_id, task, seed)
    if state.lifecycle_status is RunLifecycleStatus.COMPLETE:
        return
    handle = store.begin_run(model_id, task, seed)
    store.write_run_json(handle, "result.json", {"p0": result.to_dict()})
    store.complete_run(handle)


def _read_completed_losses(
    store: PromptControlEvidenceStore, relative_path: str
) -> tuple[Sequence[float], Sequence[int | float]]:
    value = json.loads((store.root / relative_path / "result.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("completed run result is not an object")
    if value.get("item_loss_unit") != "assistant_total_nll":
        raise ValueError("completed run item losses must declare assistant_total_nll")
    return cast(Sequence[float], value["item_losses"]), cast(Sequence[int], value["token_counts"])


def _read_completed_prompt(store: PromptControlEvidenceStore, relative_path: str) -> Any:
    state = _read_checkpoint(store.root / relative_path / "checkpoint.json")
    best_step = select_best_checkpoint(
        {int(key): float(value) for key, value in state["selection_losses"].items()}
    )
    checkpoints = cast(Mapping[str, object], state["prompt_checkpoints"])
    return _numpy().asarray(checkpoints[str(best_step)], dtype="float32")


def _run_attempt_count(store: PromptControlEvidenceStore, relative_path: str) -> int:
    final = store.root / relative_path / "attempt.json"
    staging = final.parent.with_name(f".{final.parent.name}.incomplete") / "attempt.json"
    path = final if final.is_file() else staging
    if not path.is_file():
        return 0
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("attempts"), int):
        raise ValueError("run attempt state is invalid")
    return int(value["attempts"])


def _safe_shard_name(model_id: str, task: str, pair_index: int) -> str:
    semantic = f"{model_id}-{task}-pair-{pair_index}"
    return "".join(char if char.isalnum() or char in "_.-" else "-" for char in semantic)


def _stable_draw(model_id: str, task: str) -> float:
    # Semantic, deterministic arithmetic avoids runtime-dependent language hashes.
    codepoints = sum((index + 1) * ord(char) for index, char in enumerate(f"{model_id}:{task}"))
    return (codepoints % 10_000) / 10_000.0
