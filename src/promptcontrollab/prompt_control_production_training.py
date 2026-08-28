"""Resumable real-run training and TOST selection for production v3."""

from __future__ import annotations

import importlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_behavior import score_behavior
from promptcontrollab.prompt_control_hf import (
    QWEN_MODEL_ID,
    WhiteBoxAdapter,
    load_whitebox_adapter,
)
from promptcontrollab.prompt_control_pilot_executor import train_soft_prompt
from promptcontrollab.prompt_control_pilot_runtime import (
    ExternalGpuJob,
    apply_torch_process_memory_cap,
    system_gpu_snapshot,
    to_shared_gpu_reading,
)
from promptcontrollab.prompt_control_production_analysis import (
    EXPANDED_SEEDS,
    STAGE_ONE_SEEDS,
    ProductionAnalysisPlan,
    ProductionPairSelection,
    VerifiedProductionRun,
    build_analysis_plan,
    build_verified_run,
    observe_run_item,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionManifest,
    read_production_manifest,
)
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionPreemptedError,
    _build_production_item_readout,
)
from promptcontrollab.prompt_control_production_p0 import ProductionP0Adapter
from promptcontrollab.prompt_control_schema import (
    PROMPT_CONTROL_SPEC_V3,
    V3_CONDITIONAL_MODEL_IDS,
    V3_REQUIRED_MODEL_IDS,
)
from promptcontrollab.prompt_control_shared_gpu import (
    SharedAdmission,
    SharedGpuPolicy,
    boundary_stop_reason,
)

_TRAINED_RECORD_SCHEMA = "prompt_control_lab.prompt_control_production_trained_run.v1"
_OBSERVATION_RECORD_SCHEMA = "prompt_control_lab.prompt_control_production_run_item.v1"
_PAIR_RECORD_SCHEMA = "prompt_control_lab.prompt_control_production_pair_selection.v1"
_TASK_IDS = ("ECQA", "MATH-500")
_ALL_MODELS = (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)
_OBSERVATION_BATCH_SIZE = 25


class ProductionTrainingSpec(Protocol):
    @property
    def schema(self) -> str: ...

    @property
    def execution_mode(self) -> str: ...

    @property
    def experiment_id(self) -> str: ...

    @property
    def protocol_groups(self) -> Mapping[str, object]: ...

    def protocol_dict(self) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class ProductionTrainingCompletion:
    prompt: NDArray[np.float32]
    best_step: int
    selection_loss: float
    updates_completed: int

    def __post_init__(self) -> None:
        prompt = _float32_array(self.prompt, dimensions=2, name="trained prompt")
        if prompt.shape[0] != 8:
            raise ValueError("production trained prompt must contain eight tokens")
        if (
            isinstance(self.best_step, bool)
            or self.best_step not in range(0, 101, 10)
            or self.updates_completed != 100
        ):
            raise ValueError("production training checkpoint metadata is invalid")
        loss = float(self.selection_loss)
        if not math.isfinite(loss) or loss < 0.0:
            raise ValueError("production selection loss must be finite and non-negative")
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "selection_loss", loss)


@dataclass(frozen=True, slots=True)
class ProductionItemMeasurement:
    item_id: str
    token_normalized_loss: float
    readout_value: float
    final_readout_states: NDArray[np.float32]
    strict_parseable: bool
    normalized_parseable: bool
    conditional_correctness: float | None
    overall_behavior_risk: float

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("production measurement item id must be non-empty")
        for name in ("token_normalized_loss", "readout_value", "overall_behavior_risk"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"production measurement {name} must be finite")
        if not 0.0 <= float(self.overall_behavior_risk) <= 1.0:
            raise ValueError("production overall behavior risk must lie in [0, 1]")
        if not isinstance(self.strict_parseable, bool) or not isinstance(
            self.normalized_parseable,
            bool,
        ):
            raise ValueError("production parseability flags must be booleans")
        if self.strict_parseable and not self.normalized_parseable:
            raise ValueError("strict parseability implies normalized parseability")
        if self.normalized_parseable:
            if self.conditional_correctness not in {0.0, 1.0}:
                raise ValueError("parseable production answer requires binary correctness")
        elif self.conditional_correctness is not None:
            raise ValueError("unparseable production answer cannot have correctness")
        object.__setattr__(
            self,
            "final_readout_states",
            _float32_array(
                self.final_readout_states,
                dimensions=2,
                name="production final readout states",
            ),
        )


@dataclass(frozen=True, slots=True)
class StoredProductionRun:
    model_id: str
    task_id: str
    seed: int
    prompt: NDArray[np.float32]
    selection_loss: float
    measurements: tuple[ProductionItemMeasurement, ...]


@dataclass(frozen=True, slots=True)
class ProductionPairSummary:
    stage_seed_count: int
    eligible_pair_ids: tuple[str, ...]
    full_pair_ids: tuple[str, ...]
    all_pair_records: tuple[Mapping[str, object], ...]
    needs_seed_expansion: bool

    def __post_init__(self) -> None:
        if self.stage_seed_count not in {8, 16}:
            raise ValueError("production pair summary seed count must be eight or sixteen")
        if len(self.full_pair_ids) > 3 or self.full_pair_ids != self.eligible_pair_ids[:3]:
            raise ValueError("production full pairs must be the first three eligible pairs")
        if self.needs_seed_expansion != (
            self.stage_seed_count == 8 and len(self.eligible_pair_ids) < 3
        ):
            raise ValueError("production pair expansion decision is inconsistent")


class ProductionTrainingSession(Protocol):
    def item_ids(self, task_id: str) -> tuple[str, ...]: ...

    def train_run(
        self,
        task_id: str,
        seed: int,
        resume_path: Path,
    ) -> ProductionTrainingCompletion: ...

    def measure_item(
        self,
        task_id: str,
        seed: int,
        prompt: NDArray[np.float32],
        item_index: int,
    ) -> ProductionItemMeasurement: ...

    def select_pairs(
        self,
        task_id: str,
        runs: tuple[StoredProductionRun, ...],
    ) -> ProductionPairSummary: ...


@dataclass(frozen=True)
class ProductionTrainingDependencies:
    model_session: Callable[[str], AbstractContextManager[ProductionTrainingSession]]
    pre_item_boundary: Callable[[], None]
    write_tensors: Callable[[Path, Mapping[str, NDArray[Any]]], None]
    read_tensors: Callable[[Path], Mapping[str, NDArray[Any]]]


@dataclass(frozen=True, slots=True)
class ProductionTrainingWorkerResult:
    model_id: str
    lifecycle_status: Literal["COMPLETE", "PREEMPTED", "FAILED"]
    scientific_status: Literal["INVALID", "INCONCLUSIVE"]
    reason: str
    completed_runs: int
    expanded_cells: tuple[str, ...]
    failure_kind: Literal["none", "resource", "environment", "evidence"] = "none"


def execute_production_training_worker(
    spec: ProductionTrainingSpec,
    *,
    model_id: str,
    evidence_dir: Path,
    dependencies: ProductionTrainingDependencies,
) -> ProductionTrainingWorkerResult:
    """Run or resume both required task cells and their fixed TOST expansion rule."""

    _validate_spec(spec, model_id)
    store = ProductionEvidenceStore.open(evidence_dir)
    _validate_worker_protocol(store, model_id=model_id)
    existing_status = store.read_status()
    if existing_status["phase"] == "TRAINING_COMPLETE":
        return _training_result_from_status(model_id, existing_status)
    _require_p0_available(existing_status, model_id=model_id)
    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason="production_training_running",
        phase="TRAINING",
    )
    expanded_cells: list[str] = []
    pair_summaries: dict[str, ProductionPairSummary] = {}
    try:
        with dependencies.model_session(model_id) as session:
            for task_id in _TASK_IDS:
                item_ids = session.item_ids(task_id)
                if len(item_ids) != 500 or len(set(item_ids)) != 500:
                    raise ValueError("production training requires exactly 500 analysis items")
                stage_runs = tuple(
                    _ensure_run(
                        store,
                        session,
                        dependencies,
                        model_id=model_id,
                        task_id=task_id,
                        seed=seed,
                        item_ids=item_ids,
                    )
                    for seed in STAGE_ONE_SEEDS
                )
                summary = session.select_pairs(task_id, stage_runs)
                _validate_pair_summary(summary, expected_seed_count=8)
                if summary.needs_seed_expansion:
                    expanded_cells.append(task_id)
                    expanded_runs = tuple(
                        _ensure_run(
                            store,
                            session,
                            dependencies,
                            model_id=model_id,
                            task_id=task_id,
                            seed=seed,
                            item_ids=item_ids,
                        )
                        for seed in EXPANDED_SEEDS[len(STAGE_ONE_SEEDS) :]
                    )
                    summary = session.select_pairs(task_id, (*stage_runs, *expanded_runs))
                    _validate_pair_summary(summary, expected_seed_count=16)
                pair_summaries[task_id] = summary
                _record_pair_summary(store, model_id=model_id, task_id=task_id, summary=summary)
    except (ProductionPreemptedError, ExternalGpuJob) as exc:
        return _finish_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            failure_kind="resource",
            reason=_semantic_reason(exc),
            expanded_cells=expanded_cells,
        )
    except ValueError as exc:
        return _finish_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            failure_kind="evidence",
            reason=_semantic_reason(exc),
            expanded_cells=expanded_cells,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        kind: Literal["resource", "environment"] = (
            "resource" if _looks_like_resource_failure(exc) else "environment"
        )
        return _finish_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            failure_kind=kind,
            reason=_semantic_reason(exc),
            expanded_cells=expanded_cells,
        )

    completed_runs = _completed_run_count(store, model_id=model_id)
    summary_payload = {
        "failure_kind": "none",
        "completed_runs": completed_runs,
        "expanded_cells": expanded_cells,
        "eligible_pair_count": {
            task_id: len(summary.eligible_pair_ids) for task_id, summary in pair_summaries.items()
        },
        "full_pair_ids": {
            task_id: list(summary.full_pair_ids) for task_id, summary in pair_summaries.items()
        },
    }
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="training_and_tost_complete_analysis_not_started",
        phase="TRAINING_COMPLETE",
        progress={"completed_runs": completed_runs},
        summary=summary_payload,
    )
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="training_and_tost_complete_analysis_not_started",
        completed_runs=completed_runs,
        expanded_cells=tuple(expanded_cells),
    )


def execute_production_confirmation_training_worker(
    spec: ProductionTrainingSpec,
    *,
    model_id: str,
    evidence_dir: Path,
    dependencies: ProductionTrainingDependencies,
) -> ProductionTrainingWorkerResult:
    """Expand both required task cells to the frozen sixteen-seed budget."""

    _validate_spec(spec, model_id)
    store = ProductionEvidenceStore.open(evidence_dir)
    _validate_worker_protocol(store, model_id=model_id)
    existing = store.read_status()
    if (
        existing["phase"] == "CONFIRMATION_TRAINING_COMPLETE"
        and existing["lifecycle_status"] == "COMPLETE"
    ):
        return _confirmation_training_result_from_status(model_id, existing)
    if existing["phase"] not in {"REPAIR_COMPLETE", "CONFIRMATION_TRAINING"}:
        raise ValueError("confirmation training requires terminal first-stage repair")
    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason="confirmation_training_running",
        phase="CONFIRMATION_TRAINING",
    )
    try:
        with dependencies.model_session(model_id) as session:
            for task_id in _TASK_IDS:
                item_ids = session.item_ids(task_id)
                if len(item_ids) != 500 or len(set(item_ids)) != 500:
                    raise ValueError("confirmation training requires exactly 500 analysis items")
                runs = tuple(
                    _ensure_run(
                        store,
                        session,
                        dependencies,
                        model_id=model_id,
                        task_id=task_id,
                        seed=seed,
                        item_ids=item_ids,
                    )
                    for seed in EXPANDED_SEEDS
                )
                summary = session.select_pairs(task_id, runs)
                _validate_pair_summary(summary, expected_seed_count=16)
                _record_pair_summary(
                    store,
                    model_id=model_id,
                    task_id=task_id,
                    summary=summary,
                )
    except (ProductionPreemptedError, ExternalGpuJob) as exc:
        return _finish_confirmation_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            failure_kind="resource",
            reason=_semantic_reason(exc),
        )
    except ValueError as exc:
        return _finish_confirmation_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            failure_kind="evidence",
            reason=_semantic_reason(exc),
        )
    except (ImportError, OSError, RuntimeError) as exc:
        kind: Literal["resource", "environment"] = (
            "resource" if _looks_like_resource_failure(exc) else "environment"
        )
        return _finish_confirmation_training_failure(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            failure_kind=kind,
            reason=_semantic_reason(exc),
        )
    completed_runs = _completed_run_count(store, model_id=model_id)
    if completed_runs != 32:
        raise ValueError("confirmation training did not complete sixteen seeds per task")
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="confirmation_training_complete_expanded_repair_not_started",
        phase="CONFIRMATION_TRAINING_COMPLETE",
        progress={"completed_runs": completed_runs},
        summary={
            "failure_kind": "none",
            "completed_runs": completed_runs,
            "expanded_cells": list(_TASK_IDS),
        },
    )
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="confirmation_training_complete_expanded_repair_not_started",
        completed_runs=completed_runs,
        expanded_cells=_TASK_IDS,
    )


def _ensure_run(
    store: ProductionEvidenceStore,
    session: ProductionTrainingSession,
    dependencies: ProductionTrainingDependencies,
    *,
    model_id: str,
    task_id: str,
    seed: int,
    item_ids: tuple[str, ...],
) -> StoredProductionRun:
    trained_coordinate = (model_id, task_id, "RUN_TRAINED", str(seed))
    records = {_coordinate(record): record for record in store.read_records()}
    trained = records.get(trained_coordinate)
    prompt_path = _prompt_tensor_path(model_id, task_id, seed)
    if trained is None:
        run_dir = store.runs_dir / model_id.replace("/", "_") / task_id / str(seed)
        run_dir.mkdir(parents=True, exist_ok=True)
        completion = session.train_run(task_id, seed, run_dir / "training_state.json")
        dependencies.write_tensors(prompt_path, {"prompt": completion.prompt})
        trained_record = {
            "schema": _TRAINED_RECORD_SCHEMA,
            "stage": "TRAINING",
            "model_id": model_id,
            "task_id": task_id,
            "seed": seed,
            "best_step": completion.best_step,
            "selection_loss": completion.selection_loss,
            "updates_completed": completion.updates_completed,
            "prompt_tensor": prompt_path.as_posix(),
        }
        store.append_unique_record(trained_coordinate, trained_record)
        trained = {_coordinate(record): record for record in store.read_records()}[
            trained_coordinate
        ]
    prompt = _read_prompt(dependencies, trained)
    pending_rows: list[tuple[Sequence[str], Mapping[str, object]]] = []
    for item_index, item_id in enumerate(item_ids):
        coordinate = (model_id, task_id, "RUN_ITEM", str(seed), item_id)
        if coordinate in records:
            continue
        dependencies.pre_item_boundary()
        measurement = session.measure_item(task_id, seed, prompt, item_index)
        if measurement.item_id != item_id:
            raise ValueError("production measurement item id does not match manifest order")
        state_path = _state_tensor_path(model_id, task_id, seed, item_index)
        dependencies.write_tensors(
            state_path,
            {"final_readout_states": measurement.final_readout_states},
        )
        pending_rows.append(
            (
                coordinate,
                {
                    "schema": _OBSERVATION_RECORD_SCHEMA,
                    "stage": "RUN_ITEM",
                    "model_id": model_id,
                    "task_id": task_id,
                    "seed": seed,
                    "item_id": item_id,
                    "item_index": item_index,
                    "token_normalized_loss": measurement.token_normalized_loss,
                    "readout_value": measurement.readout_value,
                    "strict_parseable": measurement.strict_parseable,
                    "normalized_parseable": measurement.normalized_parseable,
                    "conditional_correctness": measurement.conditional_correctness,
                    "overall_behavior_risk": measurement.overall_behavior_risk,
                    "state_tensor": state_path.as_posix(),
                },
            )
        )
        if len(pending_rows) == _OBSERVATION_BATCH_SIZE:
            store.append_unique_records(pending_rows)
            pending_rows = []
            records = {_coordinate(record): record for record in store.read_records()}
            store.update_status(
                lifecycle_status="RUNNING",
                scientific_status="INCONCLUSIVE",
                reason="production_training_running",
                phase="TRAINING",
                progress={
                    "model_id": model_id,
                    "task_id": task_id,
                    "seed": seed,
                    "completed_item_observations": sum(
                        record.get("schema") == _OBSERVATION_RECORD_SCHEMA
                        for record in store.read_records()
                    ),
                },
            )
    store.append_unique_records(pending_rows)
    return _load_stored_run(
        store,
        dependencies,
        model_id=model_id,
        task_id=task_id,
        seed=seed,
        item_ids=item_ids,
    )


def _load_stored_run(
    store: ProductionEvidenceStore,
    dependencies: ProductionTrainingDependencies,
    *,
    model_id: str,
    task_id: str,
    seed: int,
    item_ids: tuple[str, ...],
) -> StoredProductionRun:
    records = {_coordinate(record): record for record in store.read_records()}
    trained = records.get((model_id, task_id, "RUN_TRAINED", str(seed)))
    if trained is None:
        raise ValueError("production trained-run record is missing")
    prompt = _read_prompt(dependencies, trained)
    measurements: list[ProductionItemMeasurement] = []
    for item_index, item_id in enumerate(item_ids):
        record = records.get((model_id, task_id, "RUN_ITEM", str(seed), item_id))
        if record is None or record.get("schema") != _OBSERVATION_RECORD_SCHEMA:
            raise ValueError("production run does not contain every analysis observation")
        if record.get("item_index") != item_index:
            raise ValueError("production observation index does not match manifest order")
        tensors = dependencies.read_tensors(_relative_tensor_path(record, "state_tensor"))
        states = tensors.get("final_readout_states")
        if states is None:
            raise ValueError("production observation state tensor is missing")
        measurements.append(
            ProductionItemMeasurement(
                item_id=item_id,
                token_normalized_loss=_finite_number(record, "token_normalized_loss"),
                readout_value=_finite_number(record, "readout_value"),
                final_readout_states=states,
                strict_parseable=_boolean(record, "strict_parseable"),
                normalized_parseable=_boolean(record, "normalized_parseable"),
                conditional_correctness=_optional_binary(record, "conditional_correctness"),
                overall_behavior_risk=_finite_number(record, "overall_behavior_risk"),
            )
        )
    return StoredProductionRun(
        model_id=model_id,
        task_id=task_id,
        seed=seed,
        prompt=prompt,
        selection_loss=_finite_number(trained, "selection_loss"),
        measurements=tuple(measurements),
    )


class _DefaultTrainingSession:
    def __init__(
        self,
        whitebox: WhiteBoxAdapter,
        manifests: Mapping[str, ProductionManifest],
        *,
        pre_item_boundary: Callable[[], None],
    ) -> None:
        self.whitebox = whitebox
        self.manifests = dict(manifests)
        self.plans = {
            task_id: build_analysis_plan(self.manifests[_internal_task(task_id)])
            for task_id in _TASK_IDS
        }
        self.production = ProductionP0Adapter(
            whitebox,
            qwen_gradient_checkpointing=whitebox.model_id == QWEN_MODEL_ID,
        )
        self.pre_item_boundary = pre_item_boundary

    def item_ids(self, task_id: str) -> tuple[str, ...]:
        return tuple(handle.item_id for handle in self.plans[task_id].handles)

    def train_run(
        self,
        task_id: str,
        seed: int,
        resume_path: Path,
    ) -> ProductionTrainingCompletion:
        result = train_soft_prompt(
            self.whitebox,
            self.manifests[_internal_task(task_id)],
            seed=seed,
            resume_path=resume_path,
            pre_batch_boundary=self.pre_item_boundary,
        )
        selection_loss = float(result.selection_losses[result.best_step])
        return ProductionTrainingCompletion(
            prompt=np.asarray(result.prompt, dtype=np.float32),
            best_step=result.best_step,
            selection_loss=selection_loss,
            updates_completed=result.updates_completed,
        )

    def measure_item(
        self,
        task_id: str,
        seed: int,
        prompt: NDArray[np.float32],
        item_index: int,
    ) -> ProductionItemMeasurement:
        del seed
        handle = self.plans[task_id].handles[item_index]
        item = handle.item
        batch = self.whitebox.encode_supervised(item.prompt, item.gold)
        readout = _build_production_item_readout(
            self.whitebox,
            item.prompt,
            item.gold,
            task=_internal_task(task_id),
        )
        torch = cast(Any, importlib.import_module("torch"))
        prompt_tensor = torch.as_tensor(
            prompt,
            dtype=torch.float32,
            device=self.whitebox.input_embeddings.weight.device,
        )
        result = self.production.observe(batch, prompt_tensor, readout=readout)
        generated = self.whitebox.greedy_answer(
            batch,
            prompt_tensor,
            self.manifests[_internal_task(task_id)].generation.max_new_tokens,
        )
        behavior = score_behavior(_internal_task(task_id), generated, item.canonical_answer)
        states = result.final_readout_states.detach().to(dtype=torch.float32).cpu().numpy().copy()
        return ProductionItemMeasurement(
            item_id=item.item_id,
            token_normalized_loss=result.loss,
            readout_value=result.readout_value,
            final_readout_states=states,
            strict_parseable=behavior.strict_parseable,
            normalized_parseable=behavior.normalized_parseable,
            conditional_correctness=behavior.conditional_correctness,
            overall_behavior_risk=behavior.overall_behavior_risk,
        )

    def select_pairs(
        self,
        task_id: str,
        runs: tuple[StoredProductionRun, ...],
    ) -> ProductionPairSummary:
        plan = self.plans[task_id]
        verified = tuple(_verified_run(plan, run) for run in runs)
        return _pair_summary(select_production_run_pairs(plan, verified))


class _DefaultTrainingRuntime:
    def __init__(self, spec: ProductionTrainingSpec) -> None:
        self.spec = spec
        self.policy = _shared_policy(spec)
        self.physical_gpu = _worker_gpu_index()
        self.baseline: SharedAdmission | None = None
        self.started_at: float | None = None

    @contextmanager
    def model_session(self, model_id: str) -> Iterator[ProductionTrainingSession]:
        if os.environ.get("PCL_PRODUCTION_WORKER_MODEL_ID") != model_id:
            raise RuntimeError("production training model does not match worker assignment")
        reading = _gpu_reading(self.physical_gpu)
        shared = to_shared_gpu_reading(reading, pcl_lease_held=False)
        usable_memory = shared.free_memory_mib - self.policy.reserve_memory_mib
        if usable_memory < self.policy.process_memory_cap_mib:
            raise RuntimeError("fixed production process memory cap is unavailable")
        apply_torch_process_memory_cap(
            total_memory_mib=shared.total_memory_mib,
            cap_mib=self.policy.process_memory_cap_mib,
            device=0,
        )
        self.baseline = SharedAdmission(
            gpu_index=shared.index,
            admitted_at=0.0,
            launch_free_memory_mib=shared.free_memory_mib,
            baseline_external_memory_mib=shared.external_memory_mib,
            baseline_external_process_handles=shared.external_process_handles,
            process_cap_mib=self.policy.process_memory_cap_mib,
            utilization_median_percent=float(
                max(shared.gpu_util_percent, shared.memory_util_percent)
            ),
            utilization_peak_percent=max(shared.gpu_util_percent, shared.memory_util_percent),
        )
        self.started_at = time_monotonic()
        whitebox: WhiteBoxAdapter | None = None
        try:
            whitebox = load_whitebox_adapter(
                model_id,
                dtype="bfloat16",
                device="cuda:0",
                local_files_only=True,
                quantization=None,
            )
            yield _DefaultTrainingSession(
                whitebox,
                _load_worker_manifests(),
                pre_item_boundary=self.pre_item_boundary,
            )
        finally:
            self.baseline = None
            self.started_at = None
            if whitebox is not None:
                del whitebox
            with suppress(ImportError):
                torch = importlib.import_module("torch")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def pre_item_boundary(self) -> None:
        if self.baseline is None or self.started_at is None:
            raise RuntimeError("production training boundary lacks an active model session")
        if time_monotonic() - self.started_at >= 8.0 * 60.0 * 60.0:
            raise ProductionPreemptedError("production_job_wall_limit")
        shared = to_shared_gpu_reading(_gpu_reading(self.physical_gpu), pcl_lease_held=False)
        reason = boundary_stop_reason(self.baseline, shared, self.policy)
        if reason is not None:
            raise ProductionPreemptedError(reason)


def build_default_production_training_dependencies(
    spec: ProductionTrainingSpec,
) -> ProductionTrainingDependencies:
    runtime = _DefaultTrainingRuntime(spec)
    root = _worker_evidence_dir()
    return ProductionTrainingDependencies(
        model_session=runtime.model_session,
        pre_item_boundary=runtime.pre_item_boundary,
        write_tensors=lambda relative, arrays: _write_tensor_file(root, relative, arrays),
        read_tensors=lambda relative: _read_tensor_file(root, relative),
    )


def _verified_run(
    plan: ProductionAnalysisPlan,
    run: StoredProductionRun,
) -> VerifiedProductionRun:
    if len(run.measurements) != len(plan.handles):
        raise ValueError("stored run measurement count does not match analysis plan")
    observations = [
        observe_run_item(
            handle,
            token_normalized_loss=measurement.token_normalized_loss,
            readout_value=measurement.readout_value,
            final_readout_states=measurement.final_readout_states,
            strict_parseable=measurement.strict_parseable,
            normalized_parseable=measurement.normalized_parseable,
            conditional_correctness=measurement.conditional_correctness,
            overall_behavior_risk=measurement.overall_behavior_risk,
        )
        for handle, measurement in zip(plan.handles, run.measurements, strict=True)
    ]
    return build_verified_run(
        plan,
        model_id=run.model_id,
        seed=run.seed,
        prompt=run.prompt,
        observations=observations,
    )


def _pair_summary(selection: ProductionPairSelection) -> ProductionPairSummary:
    return ProductionPairSummary(
        stage_seed_count=selection.stage_seed_count,
        eligible_pair_ids=tuple(pair.pair_id for pair in selection.eligible_pairs),
        full_pair_ids=tuple(pair.pair_id for pair in selection.full_pairs),
        all_pair_records=tuple(
            {
                "pair_id": pair.pair_id,
                "left_seed": pair.left_seed,
                "right_seed": pair.right_seed,
                "tost": asdict(pair.tost),
            }
            for pair in selection.all_pairs
        ),
        needs_seed_expansion=selection.needs_seed_expansion,
    )


def _record_pair_summary(
    store: ProductionEvidenceStore,
    *,
    model_id: str,
    task_id: str,
    summary: ProductionPairSummary,
) -> None:
    coordinate = (model_id, task_id, "PAIR_SELECTION", str(summary.stage_seed_count))
    store.append_unique_record(
        coordinate,
        {
            "schema": _PAIR_RECORD_SCHEMA,
            "stage": "PAIR_SELECTION",
            "model_id": model_id,
            "task_id": task_id,
            "stage_seed_count": summary.stage_seed_count,
            "eligible_pair_ids": list(summary.eligible_pair_ids),
            "full_pair_ids": list(summary.full_pair_ids),
            "needs_seed_expansion": summary.needs_seed_expansion,
            "pairs": list(summary.all_pair_records),
        },
    )


def _finish_training_failure(
    store: ProductionEvidenceStore,
    *,
    model_id: str,
    lifecycle_status: Literal["PREEMPTED", "FAILED"],
    scientific_status: Literal["INVALID", "INCONCLUSIVE"],
    failure_kind: Literal["resource", "environment", "evidence"],
    reason: str,
    expanded_cells: Sequence[str],
) -> ProductionTrainingWorkerResult:
    completed = _completed_run_count(store, model_id=model_id)
    store.update_status(
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        phase="TRAINING",
        progress={"completed_runs": completed},
        summary={"failure_kind": failure_kind, "expanded_cells": list(expanded_cells)},
    )
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        completed_runs=completed,
        expanded_cells=tuple(expanded_cells),
        failure_kind=failure_kind,
    )


def _finish_confirmation_training_failure(
    store: ProductionEvidenceStore,
    *,
    model_id: str,
    lifecycle_status: Literal["PREEMPTED", "FAILED"],
    scientific_status: Literal["INVALID", "INCONCLUSIVE"],
    failure_kind: Literal["resource", "environment", "evidence"],
    reason: str,
) -> ProductionTrainingWorkerResult:
    completed = _completed_run_count(store, model_id=model_id)
    store.update_status(
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        phase="CONFIRMATION_TRAINING",
        progress={"completed_runs": completed},
        summary={"failure_kind": failure_kind, "expanded_cells": list(_TASK_IDS)},
    )
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        completed_runs=completed,
        expanded_cells=_TASK_IDS,
        failure_kind=failure_kind,
    )


def _confirmation_training_result_from_status(
    model_id: str,
    status: Mapping[str, object],
) -> ProductionTrainingWorkerResult:
    summary = status.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("completed confirmation training status lacks a summary")
    completed = summary.get("completed_runs")
    expanded = summary.get("expanded_cells")
    if completed != 32 or expanded != list(_TASK_IDS):
        raise ValueError("completed confirmation training summary is invalid")
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason=str(status["reason"]),
        completed_runs=32,
        expanded_cells=_TASK_IDS,
    )


def _training_result_from_status(
    model_id: str,
    status: Mapping[str, object],
) -> ProductionTrainingWorkerResult:
    summary = status.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("completed production training status lacks a summary")
    completed = summary.get("completed_runs")
    expanded = summary.get("expanded_cells")
    if isinstance(completed, bool) or not isinstance(completed, int):
        raise ValueError("completed production run count is invalid")
    if not isinstance(expanded, list) or not all(item in _TASK_IDS for item in expanded):
        raise ValueError("completed production expansion cells are invalid")
    return ProductionTrainingWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status=cast(Literal["INVALID", "INCONCLUSIVE"], status["scientific_status"]),
        reason=str(status["reason"]),
        completed_runs=completed,
        expanded_cells=tuple(cast(list[str], expanded)),
    )


def _validate_pair_summary(summary: ProductionPairSummary, *, expected_seed_count: int) -> None:
    if (
        not isinstance(summary, ProductionPairSummary)
        or summary.stage_seed_count != expected_seed_count
    ):
        raise ValueError("production backend returned an invalid pair summary")


def _validate_spec(spec: ProductionTrainingSpec, model_id: str) -> None:
    if spec.schema != PROMPT_CONTROL_SPEC_V3 or spec.execution_mode != "production_training":
        raise ValueError("production training requires frozen v3 production_training")
    if model_id not in _ALL_MODELS:
        raise ValueError("production training model is outside the frozen panel")


def _validate_worker_protocol(store: ProductionEvidenceStore, *, model_id: str) -> None:
    protocol = json.loads(store.protocol_path.read_text(encoding="utf-8"))
    scope = protocol.get("worker_scope") if isinstance(protocol, Mapping) else None
    if not isinstance(scope, Mapping) or scope.get("model_id") != model_id:
        raise ValueError("production training evidence is not bound to this model worker")


def _require_p0_available(status: Mapping[str, object], *, model_id: str) -> None:
    if status.get("phase") != "P0_COMPLETE" or status.get("lifecycle_status") != "COMPLETE":
        raise ValueError("production training requires terminal P0 evidence")
    summary = status.get("summary")
    if (
        not isinstance(summary, Mapping)
        or summary.get("state_readout_analysis_available") is not True
    ):
        boundary = "required" if model_id in V3_REQUIRED_MODEL_IDS else "conditional"
        raise ValueError(f"{boundary} production P0 did not unlock training")


def _completed_run_count(store: ProductionEvidenceStore, *, model_id: str) -> int:
    return sum(
        record.get("schema") == _TRAINED_RECORD_SCHEMA and record.get("model_id") == model_id
        for record in store.read_records()
    )


def _read_prompt(
    dependencies: ProductionTrainingDependencies,
    record: Mapping[str, object],
) -> NDArray[np.float32]:
    arrays = dependencies.read_tensors(_relative_tensor_path(record, "prompt_tensor"))
    prompt = arrays.get("prompt")
    if prompt is None:
        raise ValueError("production prompt tensor is missing")
    return _float32_array(prompt, dimensions=2, name="stored production prompt")


def _prompt_tensor_path(model_id: str, task_id: str, seed: int) -> Path:
    return Path("tensor_shards") / model_id.replace("/", "_") / task_id / str(seed) / "prompt.npz"


def _state_tensor_path(model_id: str, task_id: str, seed: int, item_index: int) -> Path:
    return (
        Path("tensor_shards")
        / model_id.replace("/", "_")
        / task_id
        / str(seed)
        / "items"
        / f"{item_index:03d}.npz"
    )


def _write_tensor_file(
    root: Path,
    relative: Path,
    arrays: Mapping[str, NDArray[Any]],
) -> None:
    path = _under_root(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    temporary = Path(raw)
    try:
        np.savez_compressed(
            temporary,
            **{name: np.asarray(value) for name, value in arrays.items()},
        )
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


def _read_tensor_file(root: Path, relative: Path) -> Mapping[str, NDArray[Any]]:
    path = _under_root(root, relative)
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: np.asarray(archive[name]).copy() for name in archive.files}
    except (OSError, ValueError) as exc:
        raise ValueError("production tensor shard is unreadable") from exc


def _under_root(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("production tensor path must remain relative to its evidence root")
    candidate = (root / relative).resolve(strict=False)
    if not candidate.is_relative_to(root.resolve(strict=False)):
        raise ValueError("production tensor path escapes its evidence root")
    return candidate


def _relative_tensor_path(record: Mapping[str, object], name: str) -> Path:
    raw = record.get(name)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"production record {name} must be a relative tensor path")
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"production record {name} escapes the evidence root")
    return path


def _coordinate(record: Mapping[str, object]) -> tuple[str, ...]:
    raw = record.get("record_coordinate")
    if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
        raise ValueError("production record coordinate is invalid")
    return tuple(cast(list[str], raw))


def _float32_array(value: Any, *, dimensions: int, name: str) -> NDArray[np.float32]:
    raw = np.asarray(value)
    if raw.dtype != np.float32 or raw.ndim != dimensions or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be a finite {dimensions}D float32 array")
    return np.ascontiguousarray(raw, dtype=np.float32)


def _finite_number(record: Mapping[str, object], name: str) -> float:
    raw = record.get(name)
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(float(raw)):
        raise ValueError(f"production record {name} must be finite numeric")
    return float(raw)


def _boolean(record: Mapping[str, object], name: str) -> bool:
    raw = record.get(name)
    if not isinstance(raw, bool):
        raise ValueError(f"production record {name} must be boolean")
    return raw


def _optional_binary(record: Mapping[str, object], name: str) -> float | None:
    raw = record.get(name)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float) or float(raw) not in {0.0, 1.0}:
        raise ValueError(f"production record {name} must be null or binary")
    return float(raw)


def _internal_task(task_id: str) -> str:
    return "ecqa" if task_id == "ECQA" else "math"


def _load_worker_manifests() -> dict[str, ProductionManifest]:
    raw = os.environ.get("PCL_PRODUCTION_ASSET_DIR")
    if raw is None:
        raise RuntimeError("production training worker requires PCL_PRODUCTION_ASSET_DIR")
    root = Path(raw).resolve(strict=False)
    return {
        task: read_production_manifest(root / "manifests" / f"{task}.json")
        for task in ("ecqa", "math")
    }


def _worker_evidence_dir() -> Path:
    raw = os.environ.get("PCL_PRODUCTION_EVIDENCE_DIR")
    if raw is None:
        raise RuntimeError("production worker requires PCL_PRODUCTION_EVIDENCE_DIR")
    return Path(raw).resolve(strict=False)


def _worker_gpu_index() -> int:
    raw = os.environ.get("PCL_PRODUCTION_GPU_INDEX")
    if raw is None or not raw.isdigit():
        raise RuntimeError("production worker requires PCL_PRODUCTION_GPU_INDEX")
    return int(raw)


def _gpu_reading(index: int) -> Any:
    readings = {reading.index: reading for reading in system_gpu_snapshot()}
    if index not in readings:
        raise RuntimeError("assigned production GPU disappeared")
    return readings[index]


def _shared_policy(spec: ProductionTrainingSpec) -> SharedGpuPolicy:
    runtime = spec.protocol_groups.get("runtime")
    raw = runtime.get("gpu_sharing") if isinstance(runtime, Mapping) else None
    if not isinstance(raw, Mapping):
        raise ValueError("production shared GPU policy is unavailable")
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
            raise ValueError(f"production shared GPU policy {field} is invalid")
        values[field] = value
    return SharedGpuPolicy(**values)


def _semantic_reason(exc: BaseException) -> str:
    text = str(exc).strip().casefold()
    normalized = "".join(character if character.isalnum() else "_" for character in text)
    return "_".join(part for part in normalized.split("_") if part)[:120] or "failure"


def _looks_like_resource_failure(exc: BaseException) -> bool:
    return any(
        marker in str(exc).casefold()
        for marker in ("cuda", "memory", "allocator", "resource", "wall_limit")
    )


def time_monotonic() -> float:
    import time

    return time.monotonic()
