"""Resumable real optimization backend for the production repair protocol."""

from __future__ import annotations

import importlib
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_behavior import score_behavior
from promptcontrollab.prompt_control_hf import (
    QWEN_MODEL_ID,
    PromptPlacement,
    ReadoutSpec,
    WhiteBoxAdapter,
    load_whitebox_adapter,
)
from promptcontrollab.prompt_control_pilot_runtime import (
    ExternalGpuJob,
    apply_torch_process_memory_cap,
    system_gpu_snapshot,
    to_shared_gpu_reading,
)
from promptcontrollab.prompt_control_production_analysis import (
    AnalysisItemHandle,
    ProductionAnalysisPlan,
    VerifiedProductionRun,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionPreemptedError,
    _build_production_item_readout,
)
from promptcontrollab.prompt_control_production_p0 import ProductionP0Adapter
from promptcontrollab.prompt_control_production_repair import (
    EXPANDED_REPAIR_STREAMS,
    STAGE_REPAIR_STREAMS,
    ProductionRepairBackend,
    ProductionRepairEvaluationRequest,
    ProductionRepairResult,
    ProductionRepairTrainingCompletion,
    ProductionRepairTrainingRequest,
    RepairFamily,
    RepairHeldoutMeasurement,
    build_production_repair_plan,
    complete_repair_training,
    execute_production_repairs,
    observe_repair_heldout,
)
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

_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_ADAM_EPSILON = 1e-8
_GRADIENT_CLIP_NORM = 1.0
_EVALUATION_CHECKPOINT_INTERVAL = 25
_REPAIR_CELL_SCHEMA = "prompt_control_lab.prompt_control_production_repair_cell.v1"
_TASK_IDS = ("ECQA", "MATH-500")
_MODEL_IDS = (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)


@dataclass(frozen=True, slots=True)
class ProductionRepairCell:
    model_id: str
    task_id: Literal["ECQA", "MATH-500"]
    analysis_plan: ProductionAnalysisPlan
    runs: tuple[VerifiedProductionRun, ...]
    selection_losses: Mapping[int, float]
    diagnostic_outcomes: Mapping[str, bool | None]
    repair_streams: tuple[int, ...] = STAGE_REPAIR_STREAMS

    def __post_init__(self) -> None:
        if not self.model_id.strip() or self.task_id not in {"ECQA", "MATH-500"}:
            raise ValueError("production repair cell identity is invalid")
        if len(self.runs) not in {8, 16} or any(
            run.plan is not self.analysis_plan or run.model_id != self.model_id for run in self.runs
        ):
            raise ValueError("production repair cell runs are incomplete or misbound")
        if set(self.selection_losses) != {run.seed for run in self.runs}:
            raise ValueError("production repair selection losses do not cover every run")
        if self.repair_streams not in {STAGE_REPAIR_STREAMS, EXPANDED_REPAIR_STREAMS}:
            raise ValueError("production repair stream budget is not frozen")
        allowed = {"control", "state", "direct", "propagation", "parse"}
        if not set(self.diagnostic_outcomes).issubset(allowed) or any(
            value not in {True, False, None} for value in self.diagnostic_outcomes.values()
        ):
            raise ValueError("production repair diagnostic outcomes are invalid")


@dataclass(frozen=True, slots=True)
class ProductionRepairCellResult:
    model_id: str
    task_id: str
    decision: Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]
    reason: str
    pair_id: str | None
    repair_stream_count: int
    heldout_measurement_count: int


class ProductionRepairSpec(Protocol):
    @property
    def schema(self) -> str: ...

    @property
    def execution_mode(self) -> str: ...

    @property
    def protocol_groups(self) -> Mapping[str, object]: ...


@dataclass(frozen=True)
class ProductionRepairDependencies:
    model_session: Callable[[str], AbstractContextManager[ProductionRepairBackend]]
    load_cells: Callable[[str], tuple[ProductionRepairCell, ...]]


@dataclass(frozen=True, slots=True)
class ProductionRepairWorkerResult:
    model_id: str
    lifecycle_status: Literal["COMPLETE", "PREEMPTED", "FAILED"]
    scientific_status: Literal["INVALID", "INCONCLUSIVE"]
    reason: str
    cells: tuple[ProductionRepairCellResult, ...]
    failure_kind: Literal["none", "resource", "environment", "evidence"] = "none"


def execute_production_repair_worker(
    spec: ProductionRepairSpec,
    *,
    model_id: str,
    evidence_dir: Path,
    dependencies: ProductionRepairDependencies,
    repair_streams: tuple[int, ...] = STAGE_REPAIR_STREAMS,
) -> ProductionRepairWorkerResult:
    """Run both first-stage repair cells after analysis reaches a terminal state."""

    _validate_repair_spec(spec, model_id)
    if repair_streams not in {STAGE_REPAIR_STREAMS, EXPANDED_REPAIR_STREAMS}:
        raise ValueError("production repair worker stream budget is invalid")
    confirmation = repair_streams == EXPANDED_REPAIR_STREAMS
    target_phase = "CONFIRMATION_REPAIR_COMPLETE" if confirmation else "REPAIR_COMPLETE"
    running_phase = "CONFIRMATION_REPAIR" if confirmation else "REPAIR"
    required_phase = "CONFIRMATION_TRAINING_COMPLETE" if confirmation else "ANALYSIS_COMPLETE"
    completion_reason = (
        "confirmation_repair_complete_final_aggregation_pending"
        if confirmation
        else "first_stage_repair_complete_confirmation_not_decided"
    )
    store = ProductionEvidenceStore.open(evidence_dir)
    status = store.read_status()
    if status["phase"] == target_phase and status["lifecycle_status"] == "COMPLETE":
        return _repair_worker_result_from_store(
            store,
            model_id,
            repair_streams=repair_streams,
        )
    if status["phase"] not in {required_phase, running_phase}:
        raise ValueError("production repair requires terminal analysis evidence")
    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason=(
            "production_confirmation_repair_running"
            if confirmation
            else "production_repair_running"
        ),
        phase=running_phase,
    )
    results: list[ProductionRepairCellResult] = []
    try:
        cells = tuple(
            replace(cell, repair_streams=repair_streams)
            for cell in dependencies.load_cells(model_id)
        )
        if tuple(cell.task_id for cell in cells) != _TASK_IDS:
            raise ValueError("production repair must load both frozen task cells")
        with dependencies.model_session(model_id) as backend:
            for cell in cells:
                results.append(
                    execute_production_repair_cell(
                        store,
                        cell=cell,
                        backend=backend,
                    )
                )
                store.update_status(
                    lifecycle_status="RUNNING",
                    scientific_status="INCONCLUSIVE",
                    reason=(
                        "production_confirmation_repair_running"
                        if confirmation
                        else "production_repair_running"
                    ),
                    phase=running_phase,
                    progress={
                        "completed_cells": len(results),
                        "expected_cells": 2,
                        "current_task": cell.task_id,
                    },
                )
    except (ProductionPreemptedError, ExternalGpuJob) as exc:
        return _finish_repair_worker(
            store,
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            failure_kind="resource",
            cells=results,
            phase=running_phase,
        )
    except ValueError as exc:
        return _finish_repair_worker(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            reason=_semantic_reason(exc),
            failure_kind="evidence",
            cells=results,
            phase=running_phase,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        kind: Literal["resource", "environment"] = (
            "resource" if _looks_like_resource_failure(exc) else "environment"
        )
        return _finish_repair_worker(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            failure_kind=kind,
            cells=results,
            phase=running_phase,
        )
    if len(results) != 2:
        raise ValueError("production repair did not finish both task cells")
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason=completion_reason,
        phase=target_phase,
        progress={"completed_cells": 2, "expected_cells": 2},
        summary={"failure_kind": "none", "cells": [asdict(result) for result in results]},
    )
    return ProductionRepairWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason=completion_reason,
        cells=tuple(results),
    )


def execute_production_repair_cell(
    store: ProductionEvidenceStore,
    *,
    cell: ProductionRepairCell,
    backend: ProductionRepairBackend,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20260828,
) -> ProductionRepairCellResult:
    """Execute one diagnosed cell, or retain a fail-closed no-target result."""

    existing = _repair_terminal_record(store, cell)
    if existing is not None:
        return _repair_result_from_terminal(existing)
    if not any(value is False for value in cell.diagnostic_outcomes.values()):
        result = ProductionRepairCellResult(
            model_id=cell.model_id,
            task_id=cell.task_id,
            decision="INCONCLUSIVE",
            reason="no_explicit_diagnostic_failure_for_repair",
            pair_id=None,
            repair_stream_count=0,
            heldout_measurement_count=0,
        )
        return _record_repair_terminal(store, cell, result, repair=None)
    plan = build_production_repair_plan(
        cell.analysis_plan,
        cell.runs,
        selection_losses=cell.selection_losses,
        diagnostic_outcomes=cell.diagnostic_outcomes,
        repair_streams=cell.repair_streams,
    )
    repair = execute_production_repairs(
        plan,
        backend,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    result = ProductionRepairCellResult(
        model_id=cell.model_id,
        task_id=cell.task_id,
        decision=repair.decision,
        reason={
            "PASS": "selected_repair_passed_both_controls",
            "FALSIFIED": "selected_repair_failed_point_or_loss_gate",
            "INCONCLUSIVE": "repair_intervals_cross_zero",
        }[repair.decision],
        pair_id=plan.pair_id,
        repair_stream_count=len(plan.streams),
        heldout_measurement_count=sum(len(run.measurements) for run in repair.arm_runs),
    )
    return _record_repair_terminal(store, cell, result, repair=repair)


def _record_repair_terminal(
    store: ProductionEvidenceStore,
    cell: ProductionRepairCell,
    result: ProductionRepairCellResult,
    *,
    repair: ProductionRepairResult | None,
) -> ProductionRepairCellResult:
    terminal_stage = _repair_terminal_stage(cell.repair_streams)
    payload: dict[str, object] = {
        "schema": _REPAIR_CELL_SCHEMA,
        "stage": terminal_stage,
        "model_id": result.model_id,
        "task_id": result.task_id,
        "decision": result.decision,
        "reason": result.reason,
        "pair_id": result.pair_id,
        "repair_stream_count": result.repair_stream_count,
        "heldout_measurement_count": result.heldout_measurement_count,
        "diagnostic_outcomes": dict(cell.diagnostic_outcomes),
    }
    if repair is not None:
        payload.update(
            {
                "selection_loss_noninferior": repair.selection_loss_noninferior,
                "selected_vs_random": _comparison_payload(repair.selected_vs_random),
                "selected_vs_wrong": _comparison_payload(repair.selected_vs_wrong),
                "arms": [
                    {
                        "stream": run.stream,
                        "arm": run.arm,
                        "family": run.family.value,
                        "selection_loss_after": run.training.selection_loss_after,
                        "selection_loss_change": run.training.selection_loss_change,
                        "selection_loss_noninferior": run.training.selection_loss_noninferior,
                        "task_gradient_norm_first_step": (
                            run.training.task_gradient_norm_first_step
                        ),
                        "auxiliary_gradient_norm_first_step": (
                            run.training.auxiliary_gradient_norm_first_step
                        ),
                        "outcomes": asdict(run.outcomes),
                    }
                    for run in repair.arm_runs
                ],
            }
        )
    store.append_unique_record(
        (cell.model_id, cell.task_id, terminal_stage),
        payload,
    )
    return result


def _comparison_payload(comparison: Any) -> dict[str, object]:
    return {
        "control_arm": comparison.control_arm,
        "overall_risk": asdict(comparison.overall_risk),
        "parse_failure": asdict(comparison.parse_failure),
        "conditional_error": (
            None if comparison.conditional_error is None else asdict(comparison.conditional_error)
        ),
    }


def _repair_terminal_record(
    store: ProductionEvidenceStore,
    cell: ProductionRepairCell,
) -> Mapping[str, object] | None:
    coordinate = (cell.model_id, cell.task_id, _repair_terminal_stage(cell.repair_streams))
    for record in store.read_records():
        raw = record.get("record_coordinate")
        if isinstance(raw, list) and tuple(raw) == coordinate:
            return cast(Mapping[str, object], record)
    return None


def _repair_result_from_terminal(record: Mapping[str, object]) -> ProductionRepairCellResult:
    decision = record.get("decision")
    if decision not in {"PASS", "FALSIFIED", "INCONCLUSIVE"}:
        raise ValueError("repair terminal decision is invalid")
    pair_id = record.get("pair_id")
    if pair_id is not None and not isinstance(pair_id, str):
        raise ValueError("repair terminal pair id is invalid")
    return ProductionRepairCellResult(
        model_id=_required_text(record, "model_id"),
        task_id=_required_text(record, "task_id"),
        decision=cast(Literal["PASS", "FALSIFIED", "INCONCLUSIVE"], decision),
        reason=_required_text(record, "reason"),
        pair_id=pair_id,
        repair_stream_count=_nonnegative_integer(record, "repair_stream_count"),
        heldout_measurement_count=_nonnegative_integer(
            record,
            "heldout_measurement_count",
        ),
    )


class ProductionRepairGradientEngine(Protocol):
    """Model boundary used by the optimizer; every gradient call is two-pass matched."""

    def gradients(
        self,
        request: ProductionRepairTrainingRequest,
        handle: AnalysisItemHandle,
        prompt: NDArray[np.float32],
    ) -> tuple[NDArray[Any], NDArray[Any]]: ...

    def selection_loss(
        self,
        request: ProductionRepairTrainingRequest,
        prompt: NDArray[np.float32],
    ) -> float: ...

    def behavior(
        self,
        request: ProductionRepairEvaluationRequest,
        handle: AnalysisItemHandle,
    ) -> tuple[float, bool, float | None]: ...


@dataclass(frozen=True)
class ProductionRepairIO:
    root: Path
    pre_item_boundary: Callable[[], None]
    write_tensors: Callable[[Path, Mapping[str, NDArray[Any]]], None]
    read_tensors: Callable[[Path], Mapping[str, NDArray[Any]]]
    tensor_exists: Callable[[Path], bool]

    def __post_init__(self) -> None:
        if not self.root.is_absolute():
            raise ValueError("production repair evidence root must be absolute")


class ResumableProductionRepairBackend:
    """Run the frozen Adam repair budget with item-aligned resumable evidence."""

    def __init__(
        self,
        engine: ProductionRepairGradientEngine,
        *,
        io: ProductionRepairIO,
    ) -> None:
        self.engine = engine
        self.io = io

    def train(
        self,
        request: ProductionRepairTrainingRequest,
    ) -> ProductionRepairTrainingCompletion:
        path = _training_state_path(request)
        state = self._load_training_state(request, path)
        prompt = state["prompt"]
        first_moment = state["first_moment"]
        second_moment = state["second_moment"]
        completed = int(state["completed_updates"])
        auxiliary_weight = float(state["auxiliary_weight"])
        task_norm_first = float(state["task_norm_first"])
        weighted_auxiliary_norm_first = float(state["weighted_auxiliary_norm_first"])
        selection_loss_after = float(state["selection_loss_after"])

        for update in range(completed + 1, request.updates + 1):
            task_gradients: list[NDArray[np.float32]] = []
            auxiliary_gradients: list[NDArray[np.float32]] = []
            start = ((update - 1) * request.effective_batch_size) % len(request.training_handles)
            for offset in range(request.effective_batch_size):
                self.io.pre_item_boundary()
                handle = request.training_handles[(start + offset) % len(request.training_handles)]
                task_raw, auxiliary_raw = self.engine.gradients(request, handle, prompt)
                task_gradients.append(
                    _gradient(task_raw, prompt.shape, name="repair task gradient")
                )
                auxiliary_gradients.append(
                    _gradient(auxiliary_raw, prompt.shape, name="repair auxiliary gradient")
                )
            task_gradient = np.asarray(
                np.mean(np.stack(task_gradients), axis=0),
                dtype=np.float32,
            )
            auxiliary_gradient = np.asarray(
                np.mean(np.stack(auxiliary_gradients), axis=0),
                dtype=np.float32,
            )
            task_norm = float(np.linalg.norm(task_gradient))
            auxiliary_norm = float(np.linalg.norm(auxiliary_gradient))
            if not math.isfinite(task_norm) or task_norm <= 0.0:
                raise ValueError("repair task gradient is degenerate")
            if not math.isfinite(auxiliary_norm) or auxiliary_norm <= 0.0:
                raise ValueError("repair auxiliary gradient is degenerate")
            if update == 1:
                auxiliary_weight = request.auxiliary_gradient_ratio * task_norm / auxiliary_norm
                task_norm_first = task_norm
                weighted_auxiliary_norm_first = auxiliary_weight * auxiliary_norm
            if not math.isfinite(auxiliary_weight) or auxiliary_weight <= 0.0:
                raise ValueError("repair auxiliary weight is invalid")
            combined = np.asarray(
                task_gradient + auxiliary_weight * auxiliary_gradient,
                dtype=np.float32,
            )
            combined_norm = float(np.linalg.norm(combined))
            if not math.isfinite(combined_norm):
                raise ValueError("combined repair gradient is non-finite")
            if combined_norm > _GRADIENT_CLIP_NORM:
                combined *= np.float32(_GRADIENT_CLIP_NORM / combined_norm)
            first_moment = np.asarray(
                _ADAM_BETA1 * first_moment + (1.0 - _ADAM_BETA1) * combined,
                dtype=np.float32,
            )
            second_moment = np.asarray(
                _ADAM_BETA2 * second_moment + (1.0 - _ADAM_BETA2) * combined**2,
                dtype=np.float32,
            )
            first_hat = first_moment / (1.0 - _ADAM_BETA1**update)
            second_hat = second_moment / (1.0 - _ADAM_BETA2**update)
            prompt = np.asarray(
                prompt - request.learning_rate * first_hat / (np.sqrt(second_hat) + _ADAM_EPSILON),
                dtype=np.float32,
            )
            completed = update
            selection_loss_after = float("nan")
            self._write_training_state(
                path,
                prompt=prompt,
                first_moment=first_moment,
                second_moment=second_moment,
                completed_updates=completed,
                auxiliary_weight=auxiliary_weight,
                task_norm_first=task_norm_first,
                weighted_auxiliary_norm_first=weighted_auxiliary_norm_first,
                selection_loss_after=selection_loss_after,
            )

        if completed != request.updates:
            raise ValueError("repair optimizer did not reach the fixed update budget")
        if not math.isfinite(selection_loss_after):
            self.io.pre_item_boundary()
            selection_loss_after = float(self.engine.selection_loss(request, prompt))
            if not math.isfinite(selection_loss_after) or selection_loss_after < 0.0:
                raise ValueError("repair selection loss is invalid")
            self._write_training_state(
                path,
                prompt=prompt,
                first_moment=first_moment,
                second_moment=second_moment,
                completed_updates=completed,
                auxiliary_weight=auxiliary_weight,
                task_norm_first=task_norm_first,
                weighted_auxiliary_norm_first=weighted_auxiliary_norm_first,
                selection_loss_after=selection_loss_after,
            )
        return complete_repair_training(
            request,
            final_prompt=prompt,
            selection_loss_after=selection_loss_after,
            completed_updates=completed,
            training_example_count=len(request.training_handles),
            effective_batch_size=request.effective_batch_size,
            learning_rate=request.learning_rate,
            task_gradient_norm_first_step=task_norm_first,
            auxiliary_gradient_norm_first_step=weighted_auxiliary_norm_first,
        )

    def evaluate(
        self,
        request: ProductionRepairEvaluationRequest,
    ) -> Sequence[RepairHeldoutMeasurement]:
        path = _heldout_state_path(request)
        risk, parse, conditional, completed = _load_evaluation_state(
            self.io,
            request,
            path,
        )
        for index in range(completed, len(request.heldout_handles)):
            self.io.pre_item_boundary()
            handle = request.heldout_handles[index]
            raw_risk, raw_parse, raw_conditional = self.engine.behavior(request, handle)
            risk[index], parse[index], conditional[index] = _validated_behavior(
                raw_risk,
                raw_parse,
                raw_conditional,
            )
            completed = index + 1
            if completed % _EVALUATION_CHECKPOINT_INTERVAL == 0 or completed == len(
                request.heldout_handles
            ):
                _write_evaluation_state(
                    self.io,
                    path,
                    request=request,
                    risk=risk,
                    parse=parse,
                    conditional=conditional,
                    completed=completed,
                )
        if completed != len(request.heldout_handles):
            raise ValueError("repair held-out evaluation is incomplete")
        measurements = []
        for index, handle in enumerate(request.heldout_handles):
            parse_failure = bool(parse[index])
            conditional_error = None if parse_failure else float(conditional[index])
            measurements.append(
                observe_repair_heldout(
                    request,
                    handle,
                    overall_behavior_risk=float(risk[index]),
                    parse_failure=parse_failure,
                    conditional_error=conditional_error,
                )
            )
        return tuple(measurements)

    def _load_training_state(
        self,
        request: ProductionRepairTrainingRequest,
        path: Path,
    ) -> dict[str, Any]:
        shape = request.start_prompt.shape
        if not self.io.tensor_exists(path):
            return {
                "prompt": np.asarray(request.start_prompt, dtype=np.float32).copy(),
                "first_moment": np.zeros(shape, dtype=np.float32),
                "second_moment": np.zeros(shape, dtype=np.float32),
                "completed_updates": 0,
                "auxiliary_weight": float("nan"),
                "task_norm_first": float("nan"),
                "weighted_auxiliary_norm_first": float("nan"),
                "selection_loss_after": float("nan"),
            }
        arrays = self.io.read_tensors(path)
        expected = {
            "prompt",
            "first_moment",
            "second_moment",
            "completed_updates",
            "auxiliary_weight",
            "task_norm_first",
            "weighted_auxiliary_norm_first",
            "selection_loss_after",
        }
        if set(arrays) != expected:
            raise ValueError("repair training checkpoint fields are incomplete")
        prompt = _gradient(arrays["prompt"], shape, name="repair checkpoint prompt")
        first = _gradient(arrays["first_moment"], shape, name="repair first moment")
        second = _gradient(arrays["second_moment"], shape, name="repair second moment")
        if np.any(second < 0.0):
            raise ValueError("repair second moment cannot be negative")
        completed = _scalar_integer(arrays["completed_updates"], "repair completed updates")
        if not 0 <= completed <= request.updates:
            raise ValueError("repair completed update count is invalid")
        return {
            "prompt": prompt,
            "first_moment": first,
            "second_moment": second,
            "completed_updates": completed,
            "auxiliary_weight": _scalar_float(arrays["auxiliary_weight"]),
            "task_norm_first": _scalar_float(arrays["task_norm_first"]),
            "weighted_auxiliary_norm_first": _scalar_float(arrays["weighted_auxiliary_norm_first"]),
            "selection_loss_after": _scalar_float(arrays["selection_loss_after"]),
        }

    def _write_training_state(self, path: Path, **values: Any) -> None:
        self.io.write_tensors(
            path,
            {
                "prompt": np.asarray(values["prompt"], dtype=np.float32),
                "first_moment": np.asarray(values["first_moment"], dtype=np.float32),
                "second_moment": np.asarray(values["second_moment"], dtype=np.float32),
                "completed_updates": np.asarray(values["completed_updates"], dtype=np.int64),
                "auxiliary_weight": np.asarray(values["auxiliary_weight"], dtype=np.float64),
                "task_norm_first": np.asarray(values["task_norm_first"], dtype=np.float64),
                "weighted_auxiliary_norm_first": np.asarray(
                    values["weighted_auxiliary_norm_first"], dtype=np.float64
                ),
                "selection_loss_after": np.asarray(
                    values["selection_loss_after"], dtype=np.float64
                ),
            },
        )


class WhiteBoxProductionRepairEngine:
    """Two-forward implementation of each frozen repair family."""

    def __init__(
        self,
        whitebox: WhiteBoxAdapter,
        *,
        projectors: Mapping[str, NDArray[Any]],
    ) -> None:
        self.whitebox = whitebox
        self.production = ProductionP0Adapter(
            whitebox,
            qwen_gradient_checkpointing=whitebox.model_id == QWEN_MODEL_ID,
        )
        self.projectors = {
            str(task): _projector(value, hidden_size=int(whitebox.input_embeddings.weight.shape[1]))
            for task, value in projectors.items()
        }

    def gradients(
        self,
        request: ProductionRepairTrainingRequest,
        handle: AnalysisItemHandle,
        prompt: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if not any(handle is expected for expected in request.training_handles):
            raise ValueError("repair gradient item is outside the bound calibration set")
        torch = importlib.import_module("torch")
        prompt_tensor = torch.as_tensor(
            prompt,
            dtype=torch.float32,
            device=self.whitebox.input_embeddings.weight.device,
        )
        placement = _repair_placement(request)
        item = handle.item
        task_batch = self.whitebox.encode_supervised(item.prompt, item.gold)
        task_result = self.whitebox.forward_soft_prompt(
            task_batch,
            prompt_tensor,
            readout=ReadoutSpec.gold_log_likelihood(),
            compute_prompt_gradient=True,
            prompt_placement=placement,
        )
        task_gradient = -_to_float32(task_result.prompt_gradient)
        if request.family is RepairFamily.CONTROL:
            self.whitebox.forward_soft_prompt(
                task_batch,
                prompt_tensor,
                readout=ReadoutSpec.gold_log_likelihood(),
                compute_prompt_gradient=True,
                prompt_placement=placement,
            )
            auxiliary = np.asarray(
                2.0 * (prompt - request.reference_prompt),
                dtype=np.float32,
            )
        elif request.family is RepairFamily.STATE:
            projector = self.projectors.get(request.plan.pair.task)
            if projector is None:
                raise ValueError("state repair projector is unavailable")
            readout = _build_production_item_readout(
                self.whitebox,
                item.prompt,
                item.gold,
                task=request.plan.pair.task,
            )
            state_result = self.production.forward(
                task_batch,
                prompt_tensor,
                readout=readout,
                state_projector=projector,
                prompt_placement=placement,
            )
            auxiliary = -_to_float32(state_result.prompt_gradient)
        elif request.family is RepairFamily.ROUTE:
            route_result = self.whitebox.forward_soft_prompt(
                task_batch,
                prompt_tensor,
                readout=ReadoutSpec.gold_log_likelihood(),
                compute_prompt_gradient=True,
                prompt_placement=placement,
            )
            auxiliary = -_to_float32(route_result.prompt_gradient)
        elif request.family is RepairFamily.PARSE:
            format_gold = (
                item.gold
                if request.plan.pair.task == "ecqa"
                else f"Final Answer: {item.canonical_answer}"
            )
            format_batch = self.whitebox.encode_supervised(item.prompt, format_gold)
            format_result = self.whitebox.forward_soft_prompt(
                format_batch,
                prompt_tensor,
                readout=ReadoutSpec.gold_log_likelihood(),
                compute_prompt_gradient=True,
                prompt_placement=placement,
            )
            auxiliary = -_to_float32(format_result.prompt_gradient)
        else:  # pragma: no cover - RepairFamily is closed
            raise ValueError("repair family is unsupported")
        return task_gradient, np.asarray(auxiliary, dtype=np.float32)

    def selection_loss(
        self,
        request: ProductionRepairTrainingRequest,
        prompt: NDArray[np.float32],
    ) -> float:
        torch = importlib.import_module("torch")
        prompt_tensor = torch.as_tensor(
            prompt,
            dtype=torch.float32,
            device=self.whitebox.input_embeddings.weight.device,
        )
        placement = _repair_placement(request)
        losses: list[float] = []
        for item in request.plan.analysis_plan.manifest.pools["selection"]:
            batch = self.whitebox.encode_supervised(item.prompt, item.gold)
            result = self.whitebox.forward_soft_prompt(
                batch,
                prompt_tensor,
                readout=ReadoutSpec.gold_log_likelihood(),
                compute_prompt_gradient=False,
                prompt_placement=placement,
            )
            if result.loss is None:
                raise ValueError("repair selection item loss is unavailable")
            loss = float(result.loss)
            if not math.isfinite(loss):
                raise ValueError("repair selection item loss is non-finite")
            losses.append(loss)
        if len(losses) != 64:
            raise ValueError("repair selection must evaluate exactly 64 items")
        return float(sum(losses) / len(losses))

    def behavior(
        self,
        request: ProductionRepairEvaluationRequest,
        handle: AnalysisItemHandle,
    ) -> tuple[float, bool, float | None]:
        if not any(handle is expected for expected in request.heldout_handles):
            raise ValueError("repair behavior item is outside the bound held-out set")
        torch = importlib.import_module("torch")
        prompt = torch.as_tensor(
            request.final_prompt,
            dtype=torch.float32,
            device=self.whitebox.input_embeddings.weight.device,
        )
        item = handle.item
        batch = self.whitebox.encode_supervised(item.prompt, item.gold)
        generated = self.whitebox.greedy_answer(
            batch,
            prompt,
            request.training.request.plan.analysis_plan.manifest.generation.max_new_tokens,
            prompt_placement=_repair_placement(request.training.request),
        )
        behavior = score_behavior(
            request.training.request.plan.pair.task,
            generated,
            item.canonical_answer,
        )
        return (
            behavior.overall_behavior_risk,
            not behavior.normalized_parseable,
            behavior.conditional_error,
        )


def build_default_production_repair_dependencies(
    spec: ProductionRepairSpec,
) -> ProductionRepairDependencies:
    runtime = _DefaultRepairRuntime(spec)
    root = _worker_evidence_dir()
    from promptcontrollab.prompt_control_production_training import (
        _read_tensor_file,
        _write_tensor_file,
    )

    io = ProductionRepairIO(
        root=root,
        pre_item_boundary=runtime.pre_item_boundary,
        write_tensors=lambda relative, arrays: _write_tensor_file(root, relative, arrays),
        read_tensors=lambda relative: _read_tensor_file(root, relative),
        tensor_exists=lambda relative: _under_root(root, relative).is_file(),
    )
    runtime.io = io
    return ProductionRepairDependencies(
        model_session=runtime.model_session,
        load_cells=lambda model_id: _load_repair_cells(
            root,
            model_id=model_id,
            read_tensors=io.read_tensors,
        ),
    )


class _DefaultRepairRuntime:
    def __init__(self, spec: ProductionRepairSpec) -> None:
        self.spec = spec
        self.policy = _shared_policy(spec)
        self.physical_gpu = _worker_gpu_index()
        self.baseline: SharedAdmission | None = None
        self.started_at: float | None = None
        self.io: ProductionRepairIO | None = None

    @contextmanager
    def model_session(self, model_id: str) -> Iterator[ProductionRepairBackend]:
        if os.environ.get("PCL_PRODUCTION_WORKER_MODEL_ID") != model_id:
            raise RuntimeError("production repair model does not match worker assignment")
        if self.io is None:
            raise RuntimeError("production repair IO was not initialized")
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
        self.started_at = time.monotonic()
        whitebox: WhiteBoxAdapter | None = None
        try:
            whitebox = load_whitebox_adapter(
                model_id,
                dtype="bfloat16",
                device="cuda:0",
                local_files_only=True,
                quantization=None,
            )
            projectors = {
                internal: _read_projector(self.io, model_id=model_id, task_id=public)
                for public, internal in (("ECQA", "ecqa"), ("MATH-500", "math"))
            }
            yield ResumableProductionRepairBackend(
                WhiteBoxProductionRepairEngine(whitebox, projectors=projectors),
                io=self.io,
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
            raise RuntimeError("production repair boundary lacks an active model session")
        if time.monotonic() - self.started_at >= 8.0 * 60.0 * 60.0:
            raise ProductionPreemptedError("production_job_wall_limit")
        shared = to_shared_gpu_reading(_gpu_reading(self.physical_gpu), pcl_lease_held=False)
        reason = boundary_stop_reason(self.baseline, shared, self.policy)
        if reason is not None:
            raise ProductionPreemptedError(reason)


def _load_repair_cells(
    root: Path,
    *,
    model_id: str,
    read_tensors: Callable[[Path], Mapping[str, NDArray[Any]]],
) -> tuple[ProductionRepairCell, ...]:
    from promptcontrollab.prompt_control_production_analysis_executor import (
        _load_manifests,
        _load_production_analysis_cells,
    )

    analysis_cells = _load_production_analysis_cells(
        root,
        model_id=model_id,
        manifests=_load_manifests(),
        read_tensors=read_tensors,
    )
    records = ProductionEvidenceStore.open(root).read_records()
    cells: list[ProductionRepairCell] = []
    for analysis_cell in analysis_cells:
        terminal = _unique_record(
            records,
            (model_id, analysis_cell.task_id, "ANALYSIS_CELL_TERMINAL"),
        )
        selection_losses = {
            run.seed: _selection_loss_record(records, model_id, analysis_cell.task_id, run.seed)
            for run in analysis_cell.runs
        }
        cells.append(
            ProductionRepairCell(
                model_id=model_id,
                task_id=analysis_cell.task_id,
                analysis_plan=analysis_cell.plan,
                runs=analysis_cell.runs,
                selection_losses=selection_losses,
                diagnostic_outcomes=_derive_diagnostic_outcomes(analysis_cell, terminal),
            )
        )
    return tuple(cells)


def _derive_diagnostic_outcomes(
    cell: Any, terminal: Mapping[str, object]
) -> dict[str, bool | None]:
    outcomes: dict[str, bool | None] = {
        "control": True,
        "state": None,
        "direct": None,
        "propagation": None,
        "parse": None,
    }
    selection = select_production_run_pairs(cell.plan, cell.runs)
    if not selection.full_pairs:
        return outcomes
    pair = selection.full_pairs[0]
    by_seed = {run.seed: run for run in cell.runs}
    left = by_seed[pair.left_seed]
    right = by_seed[pair.right_seed]
    handles = tuple(
        handle
        for handle in cell.plan.handles
        if handle.role in {"calibration_p0", "calibration_core"}
    )
    parse_differences: list[float] = []
    conditional_differences: list[float] = []
    risk_differences: list[float] = []
    for handle in handles:
        left_item = left.all_observations[handle.ordinal]
        right_item = right.all_observations[handle.ordinal]
        parse_differences.append(
            abs(float(left_item.normalized_parseable) - float(right_item.normalized_parseable))
        )
        risk_differences.append(
            abs(left_item.overall_behavior_risk - right_item.overall_behavior_risk)
        )
        if left_item.normalized_parseable and right_item.normalized_parseable:
            conditional_differences.append(
                abs(
                    cast(float, left_item.conditional_correctness)
                    - cast(float, right_item.conditional_correctness)
                )
            )
    parse_instability = float(sum(parse_differences) / len(parse_differences))
    conditional_instability = (
        float(sum(conditional_differences) / len(conditional_differences))
        if conditional_differences
        else 0.0
    )
    total_instability = float(sum(risk_differences) / len(risk_differences))
    ig = terminal.get("ig")
    if isinstance(ig, Mapping):
        primary = ig.get("primary_quality_passed")
        sensitivity = ig.get("single_position_sensitivity")
        outside_fraction: float | None = None
        sensitivity_status: object = None
        if isinstance(sensitivity, Mapping):
            raw_outside = sensitivity.get("cumulative_outside_fraction")
            if isinstance(raw_outside, int | float) and not isinstance(raw_outside, bool):
                outside_fraction = float(raw_outside)
            sensitivity_status = sensitivity.get("status")
        if primary is False or (outside_fraction is not None and outside_fraction > 0.10):
            outcomes["state"] = False
        elif primary is True and outside_fraction is not None:
            outcomes["state"] = True
        if sensitivity_status == "PASS":
            outcomes["direct"] = True
        elif sensitivity_status == "REJECT_SINGLE_POSITION" and outcomes["state"] is not False:
            outcomes["direct"] = False
    if total_instability > 0.0:
        outcomes["propagation"] = bool(cell.causal_routing_language_enabled)
        outcomes["parse"] = not (
            parse_instability > 0.0 and parse_instability >= conditional_instability
        )
    return outcomes


def _read_projector(
    io: ProductionRepairIO,
    *,
    model_id: str,
    task_id: str,
) -> NDArray[np.float32]:
    path = Path("tensor_shards") / model_id.replace("/", "_") / task_id / "subspace.npz"
    values = io.read_tensors(path)
    projector = values.get("projector")
    if projector is None:
        raise ValueError("production repair subspace projector is missing")
    hidden_size = int(np.asarray(projector).shape[0])
    return _projector(projector, hidden_size=hidden_size)


def _finish_repair_worker(
    store: ProductionEvidenceStore,
    *,
    model_id: str,
    lifecycle_status: Literal["PREEMPTED", "FAILED"],
    scientific_status: Literal["INVALID", "INCONCLUSIVE"],
    reason: str,
    failure_kind: Literal["resource", "environment", "evidence"],
    cells: Sequence[ProductionRepairCellResult],
    phase: str,
) -> ProductionRepairWorkerResult:
    store.update_status(
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        phase=phase,
        progress={"completed_cells": len(cells), "expected_cells": 2},
        summary={"failure_kind": failure_kind, "cells": [asdict(cell) for cell in cells]},
    )
    return ProductionRepairWorkerResult(
        model_id=model_id,
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        cells=tuple(cells),
        failure_kind=failure_kind,
    )


def _repair_worker_result_from_store(
    store: ProductionEvidenceStore,
    model_id: str,
    *,
    repair_streams: tuple[int, ...],
) -> ProductionRepairWorkerResult:
    terminal_stage = _repair_terminal_stage(repair_streams)
    cells = tuple(
        _repair_result_from_terminal(record)
        for record in store.read_records()
        if record.get("schema") == _REPAIR_CELL_SCHEMA
        and record.get("model_id") == model_id
        and record.get("stage") == terminal_stage
    )
    if tuple(cell.task_id for cell in cells) != _TASK_IDS:
        raise ValueError("completed production repair lacks both terminal cells")
    return ProductionRepairWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason=(
            "confirmation_repair_complete_final_aggregation_pending"
            if repair_streams == EXPANDED_REPAIR_STREAMS
            else "first_stage_repair_complete_confirmation_not_decided"
        ),
        cells=cells,
    )


def _repair_terminal_stage(repair_streams: tuple[int, ...]) -> str:
    if repair_streams == STAGE_REPAIR_STREAMS:
        return "REPAIR_CELL_TERMINAL"
    if repair_streams == EXPANDED_REPAIR_STREAMS:
        return "REPAIR_CONFIRMATION_TERMINAL"
    raise ValueError("production repair stream budget is invalid")


def _validate_repair_spec(spec: ProductionRepairSpec, model_id: str) -> None:
    if spec.schema != PROMPT_CONTROL_SPEC_V3 or spec.execution_mode != "production_training":
        raise ValueError("production repair requires frozen v3 production_training")
    if model_id not in _MODEL_IDS:
        raise ValueError("production repair model is outside the frozen panel")


def _load_evaluation_state(
    io: ProductionRepairIO,
    request: ProductionRepairEvaluationRequest,
    path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.int8], NDArray[np.float64], int]:
    count = len(request.heldout_handles)
    if not io.tensor_exists(path):
        return (
            np.full(count, -1.0, dtype=np.float64),
            np.full(count, -1, dtype=np.int8),
            np.full(count, -1.0, dtype=np.float64),
            0,
        )
    arrays = io.read_tensors(path)
    if set(arrays) != {"ordinals", "risk", "parse", "conditional", "completed"}:
        raise ValueError("repair held-out checkpoint fields are incomplete")
    ordinals = np.asarray(arrays["ordinals"], dtype=np.int64)
    expected_ordinals = np.asarray(
        [handle.ordinal for handle in request.heldout_handles],
        dtype=np.int64,
    )
    if not np.array_equal(ordinals, expected_ordinals):
        raise ValueError("repair held-out checkpoint item order changed")
    risk = np.asarray(arrays["risk"], dtype=np.float64)
    parse = np.asarray(arrays["parse"], dtype=np.int8)
    conditional = np.asarray(arrays["conditional"], dtype=np.float64)
    if risk.shape != (count,) or parse.shape != (count,) or conditional.shape != (count,):
        raise ValueError("repair held-out checkpoint shape is invalid")
    completed = _scalar_integer(arrays["completed"], "repair held-out completion")
    if not 0 <= completed <= count:
        raise ValueError("repair held-out completion count is invalid")
    if not all(
        _cached_behavior_valid(risk[index], parse[index], conditional[index])
        for index in range(completed)
    ) or any(
        risk[index] != -1.0 or parse[index] != -1 or conditional[index] != -1.0
        for index in range(completed, count)
    ):
        raise ValueError("repair held-out checkpoint values are inconsistent")
    return risk.copy(), parse.copy(), conditional.copy(), completed


def _write_evaluation_state(
    io: ProductionRepairIO,
    path: Path,
    *,
    request: ProductionRepairEvaluationRequest,
    risk: NDArray[np.float64],
    parse: NDArray[np.int8],
    conditional: NDArray[np.float64],
    completed: int,
) -> None:
    io.write_tensors(
        path,
        {
            "ordinals": np.asarray(
                [handle.ordinal for handle in request.heldout_handles],
                dtype=np.int64,
            ),
            "risk": risk,
            "parse": parse,
            "conditional": conditional,
            "completed": np.asarray(completed, dtype=np.int64),
        },
    )


def _training_state_path(request: ProductionRepairTrainingRequest) -> Path:
    return _arm_root(request) / "optimizer_state.npz"


def _heldout_state_path(request: ProductionRepairEvaluationRequest) -> Path:
    return _arm_root(request.training.request) / "heldout_state.npz"


def _arm_root(request: ProductionRepairTrainingRequest) -> Path:
    model = str(request.plan.pair.model_id).replace("/", "_")
    task = str(request.plan.pair.task)
    result = Path("runs") / model / task / "repair" / str(request.stream) / str(request.arm)
    return result


def _repair_placement(request: ProductionRepairTrainingRequest) -> PromptPlacement:
    if request.objective == "direct_pre_answer":
        if request.pre_answer_positions != 8:
            raise ValueError("direct route repair must place all eight rows pre-answer")
        return "pre_answer"
    if request.objective == "propagation":
        if (
            request.propagation_source_positions,
            request.propagation_target_positions,
        ) != (4, 4):
            raise ValueError("propagation repair must use the frozen four-plus-four split")
        return "split_4_4"
    return "prefix"


def _projector(value: Any, *, hidden_size: int) -> NDArray[np.float32]:
    result = np.ascontiguousarray(value, dtype=np.float32)
    if result.shape != (hidden_size, hidden_size) or not np.isfinite(result).all():
        raise ValueError("repair projector must be a finite hidden-size square matrix")
    if not np.allclose(result, result.T, rtol=1e-5, atol=1e-6):
        raise ValueError("repair projector must be symmetric")
    return result


def _to_float32(value: Any) -> NDArray[np.float32]:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    result = np.ascontiguousarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("repair model gradient is non-finite")
    return result


def _gradient(value: Any, shape: tuple[int, ...], *, name: str) -> NDArray[np.float32]:
    raw = np.asarray(value)
    converted = np.ascontiguousarray(raw, dtype=np.float32)
    if converted.shape != shape or not np.isfinite(converted).all():
        raise ValueError(f"{name} must be finite and match the prompt shape")
    return converted


def _scalar_integer(value: Any, name: str) -> int:
    raw = np.asarray(value)
    if raw.shape != () or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be an integer scalar")
    return int(raw.item())


def _scalar_float(value: Any) -> float:
    raw = np.asarray(value)
    if raw.shape != () or not np.issubdtype(raw.dtype, np.floating):
        raise ValueError("repair checkpoint scalar must be floating")
    return float(raw.item())


def _validated_behavior(
    risk: float,
    parse_failure: bool,
    conditional_error: float | None,
) -> tuple[float, np.int8, float]:
    value = float(risk)
    if not isinstance(parse_failure, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("repair behavior endpoint is invalid")
    if parse_failure:
        if conditional_error is not None or not math.isclose(value, 1.0, abs_tol=1e-12):
            raise ValueError("repair parse failure endpoint is inconsistent")
        return value, np.int8(1), -1.0
    if conditional_error is None:
        raise ValueError("repair parseable endpoint requires conditional error")
    conditional = float(conditional_error)
    if (
        not math.isfinite(conditional)
        or not 0.0 <= conditional <= 1.0
        or not math.isclose(value, conditional, abs_tol=1e-12)
    ):
        raise ValueError("repair conditional endpoint is inconsistent")
    return value, np.int8(0), conditional


def _cached_behavior_valid(risk: float, parse: int, conditional: float) -> bool:
    if parse == 1:
        return math.isclose(float(risk), 1.0, abs_tol=1e-12) and conditional == -1.0
    return (
        parse == 0
        and 0.0 <= risk <= 1.0
        and 0.0 <= conditional <= 1.0
        and math.isclose(float(risk), float(conditional), abs_tol=1e-12)
    )


def _required_text(record: Mapping[str, object], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"repair terminal {name} is invalid")
    return value


def _nonnegative_integer(record: Mapping[str, object], name: str) -> int:
    value = record.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"repair terminal {name} is invalid")
    return value


def _unique_record(
    records: Sequence[Mapping[str, object]],
    coordinate: tuple[str, ...],
) -> Mapping[str, object]:
    matches = []
    for record in records:
        raw = record.get("record_coordinate")
        if isinstance(raw, list) and tuple(raw) == coordinate:
            matches.append(record)
    if len(matches) != 1:
        raise ValueError("production repair prerequisite record is missing or duplicated")
    return matches[0]


def _selection_loss_record(
    records: Sequence[Mapping[str, object]],
    model_id: str,
    task_id: str,
    seed: int,
) -> float:
    record = _unique_record(records, (model_id, task_id, "RUN_TRAINED", str(seed)))
    raw = record.get("selection_loss")
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError("production repair selection loss is invalid")
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("production repair selection loss is invalid")
    return value


def _worker_evidence_dir() -> Path:
    raw = os.environ.get("PCL_PRODUCTION_EVIDENCE_DIR")
    if raw is None:
        raise RuntimeError("production repair requires PCL_PRODUCTION_EVIDENCE_DIR")
    return Path(raw).resolve(strict=False)


def _worker_gpu_index() -> int:
    raw = os.environ.get("PCL_PRODUCTION_GPU_INDEX")
    if raw is None or not raw.isdigit():
        raise RuntimeError("production repair requires PCL_PRODUCTION_GPU_INDEX")
    return int(raw)


def _gpu_reading(index: int) -> Any:
    readings = {reading.index: reading for reading in system_gpu_snapshot()}
    if index not in readings:
        raise RuntimeError("assigned production GPU disappeared")
    return readings[index]


def _shared_policy(spec: ProductionRepairSpec) -> SharedGpuPolicy:
    runtime = spec.protocol_groups.get("runtime")
    raw = runtime.get("gpu_sharing") if isinstance(runtime, Mapping) else None
    if not isinstance(raw, Mapping):
        raise ValueError("production repair shared GPU policy is unavailable")
    names = (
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
    for name in names:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"production repair shared policy {name} is invalid")
        values[name] = value
    return SharedGpuPolicy(**values)


def _under_root(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("production repair tensor path must remain relative")
    candidate = (root / relative).resolve(strict=False)
    if not candidate.is_relative_to(root.resolve(strict=False)):
        raise ValueError("production repair tensor path escapes its evidence root")
    return candidate


def _semantic_reason(exc: BaseException) -> str:
    raw = str(exc).strip().casefold()
    normalized = "".join(character if character.isalnum() else "_" for character in raw)
    return "_".join(part for part in normalized.split("_") if part)[:120] or "failure"


def _looks_like_resource_failure(exc: BaseException) -> bool:
    return any(
        marker in str(exc).casefold()
        for marker in ("cuda", "memory", "allocator", "resource", "wall_limit")
    )
