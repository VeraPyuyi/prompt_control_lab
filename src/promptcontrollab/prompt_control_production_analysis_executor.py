"""Resumable execution of production CF-PED and sealed held-out prediction."""

from __future__ import annotations

import importlib
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_hf import (
    QWEN_MODEL_ID,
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
    CalibrationDeltaObservation,
    ProductionAnalysisPlan,
    ProductionPairSelection,
    VerifiedProductionRun,
    declare_ig_samples,
    evaluate_ig_quality,
    evaluate_single_position_sensitivity,
    integrate_multi_position_effect,
    observe_calibration_delta,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionManifest,
    read_production_manifest,
)
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionP0ItemEvidence,
    ProductionPreemptedError,
    _build_production_item_readout,
)
from promptcontrollab.prompt_control_production_p0 import ProductionP0Adapter
from promptcontrollab.prompt_control_production_prediction import (
    GradientExecutionRequest,
    build_production_prediction_plan,
    calibrate_matched_recall_gate,
    collect_prediction_gradient_receipts,
    evaluate_production_prediction_terminal,
    fit_production_predictors,
    join_prediction_evidence,
)
from promptcontrollab.prompt_control_production_subspace import (
    ProductionSubspaceMomentSnapshot,
    create_production_subspace_accumulator,
    restore_production_subspace_accumulator,
)
from promptcontrollab.prompt_control_production_training import (
    ProductionItemMeasurement,
    StoredProductionRun,
    _read_tensor_file,
    _verified_run,
    _write_tensor_file,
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

_CELL_TERMINAL_SCHEMA = "prompt_control_lab.prompt_control_production_analysis_cell.v1"
_CALIBRATION_DRAW_SCHEMA = "prompt_control_lab.prompt_control_calibration_draw.v1"
_GRADIENT_SCHEMA = "prompt_control_lab.prompt_control_prediction_gradient.v1"
_SUBSPACE_SCHEMA = "prompt_control_lab.prompt_control_production_subspace.v1"
_IG_ITEMS_PER_PAIR = 32

CellStatus = Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]
_TASK_IDS = ("ECQA", "MATH-500")
_MODEL_IDS = (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)


class ProductionAnalysisSpec(Protocol):
    @property
    def schema(self) -> str: ...

    @property
    def execution_mode(self) -> str: ...

    @property
    def protocol_groups(self) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class ProductionAnalysisCell:
    model_id: str
    task_id: Literal["ECQA", "MATH-500"]
    plan: ProductionAnalysisPlan
    runs: tuple[VerifiedProductionRun, ...]
    selected_scale: float
    causal_routing_language_enabled: bool

    def __post_init__(self) -> None:
        if not self.model_id.strip() or self.task_id not in {"ECQA", "MATH-500"}:
            raise ValueError("production analysis cell identity is invalid")
        if not isinstance(self.plan, ProductionAnalysisPlan):
            raise TypeError("production analysis cell requires a verified plan")
        if len(self.runs) not in {8, 16} or any(
            run.plan is not self.plan
            or run.model_id != self.model_id
            or run.task != self.plan.manifest.task
            for run in self.runs
        ):
            raise ValueError("production analysis cell runs are incomplete or misbound")
        if self.selected_scale not in {0.0025, 0.005, 0.01, 0.02}:
            raise ValueError("production analysis scale is outside the frozen grid")
        if not isinstance(self.causal_routing_language_enabled, bool):
            raise ValueError("production routing capability flag must be boolean")


class ProductionAnalysisSession(Protocol):
    def median_embedding_norm(self) -> float: ...

    def measure_states(
        self,
        task_id: str,
        prompt: NDArray[np.float32],
        item_ordinal: int,
    ) -> NDArray[np.float32]: ...

    def readout_and_gradient(
        self,
        task_id: str,
        item_ordinal: int,
        states: NDArray[Any],
        readout_view: str,
    ) -> tuple[float, NDArray[Any]]: ...


@dataclass(frozen=True)
class ProductionAnalysisIO:
    pre_item_boundary: Callable[[], None]
    write_tensors: Callable[[Path, Mapping[str, NDArray[Any]]], None]
    read_tensors: Callable[[Path], Mapping[str, NDArray[Any]]]
    tensor_exists: Callable[[Path], bool]


@dataclass(frozen=True)
class ProductionAnalysisDependencies:
    model_session: Callable[[str], AbstractContextManager[ProductionAnalysisSession]]
    load_cells: Callable[[str], tuple[ProductionAnalysisCell, ...]]
    io: ProductionAnalysisIO


@dataclass(frozen=True, slots=True)
class ProductionAnalysisCellResult:
    model_id: str
    task_id: str
    status: CellStatus
    reason: str
    full_pair_ids: tuple[str, ...]
    heldout_prediction_samples: int
    ig_primary_samples: int
    prediction_decision: str | None
    gate_decision: str | None


@dataclass(frozen=True, slots=True)
class ProductionAnalysisWorkerResult:
    model_id: str
    lifecycle_status: Literal["COMPLETE", "PREEMPTED", "FAILED"]
    scientific_status: Literal["INVALID", "INCONCLUSIVE"]
    reason: str
    cells: tuple[ProductionAnalysisCellResult, ...]
    failure_kind: Literal["none", "resource", "environment", "evidence"] = "none"


def execute_production_analysis_worker(
    spec: ProductionAnalysisSpec,
    *,
    model_id: str,
    evidence_dir: Path,
    dependencies: ProductionAnalysisDependencies,
) -> ProductionAnalysisWorkerResult:
    """Run both model-task analysis cells after training and TOST are terminal."""

    _validate_analysis_spec(spec, model_id)
    store = ProductionEvidenceStore.open(evidence_dir)
    status = store.read_status()
    if status["phase"] == "ANALYSIS_COMPLETE" and status["lifecycle_status"] == "COMPLETE":
        return _analysis_worker_result_from_store(store, model_id)
    if status["phase"] not in {"TRAINING_COMPLETE", "ANALYSIS"}:
        raise ValueError("production analysis requires terminal training evidence")
    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason="production_analysis_running",
        phase="ANALYSIS",
    )
    results: list[ProductionAnalysisCellResult] = []
    try:
        cells = dependencies.load_cells(model_id)
        if tuple(cell.task_id for cell in cells) != _TASK_IDS:
            raise ValueError("production analysis must load both frozen task cells")
        with dependencies.model_session(model_id) as session:
            for cell in cells:
                results.append(
                    execute_production_analysis_cell(
                        store,
                        session=session,
                        cell=cell,
                        io=dependencies.io,
                    )
                )
                store.update_status(
                    lifecycle_status="RUNNING",
                    scientific_status="INCONCLUSIVE",
                    reason="production_analysis_running",
                    phase="ANALYSIS",
                    progress={
                        "completed_cells": len(results),
                        "expected_cells": 2,
                        "current_task": cell.task_id,
                    },
                )
    except (ProductionPreemptedError, ExternalGpuJob) as exc:
        return _finish_analysis_worker(
            store,
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            failure_kind="resource",
            cells=results,
        )
    except ValueError as exc:
        return _finish_analysis_worker(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            reason=_semantic_reason(exc),
            failure_kind="evidence",
            cells=results,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        kind: Literal["resource", "environment"] = (
            "resource" if _looks_like_resource_failure(exc) else "environment"
        )
        return _finish_analysis_worker(
            store,
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            failure_kind=kind,
            cells=results,
        )
    if len(results) != 2:
        raise ValueError("production analysis did not finish both task cells")
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="analysis_complete_repair_not_started",
        phase="ANALYSIS_COMPLETE",
        progress={"completed_cells": 2, "expected_cells": 2},
        summary={"failure_kind": "none", "cells": [asdict(result) for result in results]},
    )
    return ProductionAnalysisWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="analysis_complete_repair_not_started",
        cells=tuple(results),
    )


def execute_production_analysis_cell(
    store: ProductionEvidenceStore,
    *,
    session: ProductionAnalysisSession,
    cell: ProductionAnalysisCell,
    io: ProductionAnalysisIO,
    pair_selector: Callable[
        [ProductionAnalysisPlan, Sequence[VerifiedProductionRun]], ProductionPairSelection | Any
    ] = select_production_run_pairs,
) -> ProductionAnalysisCellResult:
    """Execute one model-task cell and consume held-out outcomes exactly once."""

    existing = _terminal_record(store, cell)
    if existing is not None:
        return _result_from_terminal(existing)
    selection = pair_selector(cell.plan, cell.runs)
    full_pairs = tuple(selection.full_pairs)
    full_pair_ids = tuple(pair.pair_id for pair in full_pairs)
    if len(full_pairs) != 3:
        return _record_inconclusive_pair_cell(store, cell, full_pair_ids)
    hidden_dimension = int(cell.runs[0].prompt.shape[1])
    accumulator = _load_or_create_accumulator(
        cell,
        io=io,
        hidden_dimension=hidden_dimension,
    )
    by_seed = {run.seed: run for run in cell.runs}
    perturbation_norm = (
        cell.selected_scale
        * _positive_finite(session.median_embedding_norm(), "median embedding norm")
        * math.sqrt(8.0)
    )
    while accumulator.completed_draws < 32:
        draw_id = accumulator.completed_draws
        pair = full_pairs[draw_id % len(full_pairs)]
        reference = by_seed[pair.left_seed]
        direction_seed = _calibration_direction_seed(pair.left_seed, draw_id)
        direction = _gaussian_direction(
            direction_seed,
            (int(reference.prompt.shape[0]), int(reference.prompt.shape[1])),
            perturbation_norm,
        )

        def observations(
            reference_run: VerifiedProductionRun = reference,
            prompt_direction: NDArray[np.float32] = direction,
            current_draw: int = draw_id,
        ) -> Iterator[CalibrationDeltaObservation]:
            for handle in cell.plan.handles:
                if handle.role != "calibration_core":
                    continue
                io.pre_item_boundary()
                baseline = reference_run.all_observations[handle.ordinal].final_readout_states
                changed = _float32_matrix(
                    session.measure_states(
                        cell.task_id,
                        np.asarray(
                            reference_run.prompt + prompt_direction,
                            dtype=np.float32,
                        ),
                        handle.ordinal,
                    ),
                    name="perturbed final readout states",
                )
                if changed.shape != baseline.shape:
                    raise ValueError("calibration perturbation changed the scored position set")
                delta = np.asarray(changed - baseline, dtype=np.float32)
                for position_index in range(int(delta.shape[0])):
                    yield observe_calibration_delta(
                        handle,
                        draw_id=current_draw,
                        position_index=position_index,
                        delta=np.asarray(delta[position_index], dtype=np.float32),
                    )

        accumulator.add_complete_draw(draw_id, observations())
        snapshot = accumulator.snapshot()
        _write_moment_snapshot(io, cell, snapshot)
        store.append_unique_record(
            (cell.model_id, cell.task_id, "CALIBRATION_DRAW", str(draw_id)),
            {
                "schema": _CALIBRATION_DRAW_SCHEMA,
                "stage": "CALIBRATION_DRAW",
                "model_id": cell.model_id,
                "task_id": cell.task_id,
                "draw_id": draw_id,
                "reference_seed": pair.left_seed,
                "direction_seed": direction_seed,
                "perturbation_norm": perturbation_norm,
                "completed_draws": snapshot.completed_draws,
            },
        )
    subspace = accumulator.finalize()
    _persist_subspace(store, cell, subspace, io=io)

    prediction_plan = build_production_prediction_plan(cell.plan, cell.runs)

    def gradient_executor(request: GradientExecutionRequest) -> NDArray[np.float32]:
        relative = _gradient_path(cell, request.pair_id, request.item_handle.ordinal)
        coordinate = (
            cell.model_id,
            cell.task_id,
            "PREDICTION_GRADIENT",
            request.pair_id,
            request.item_handle.item_id,
        )
        records = {_coordinate(row): row for row in store.read_records()}
        if coordinate in records:
            arrays = io.read_tensors(relative)
            stored = arrays.get("reference_gradients")
            if stored is None:
                raise ValueError("prediction gradient tensor is missing")
            gradient = _float32_matrix(stored, name="stored prediction gradient")
        else:
            io.pre_item_boundary()
            _value, raw_gradient = session.readout_and_gradient(
                cell.task_id,
                request.item_handle.ordinal,
                request.reference_states,
                "multi_position",
            )
            gradient = _float32_matrix(raw_gradient, name="prediction gradient")
            io.write_tensors(relative, {"reference_gradients": gradient})
            store.append_unique_record(
                coordinate,
                {
                    "schema": _GRADIENT_SCHEMA,
                    "stage": "PREDICTION_GRADIENT",
                    "model_id": cell.model_id,
                    "task_id": cell.task_id,
                    "pair_id": request.pair_id,
                    "item_id": request.item_handle.item_id,
                    "item_ordinal": request.item_handle.ordinal,
                    "reference_seed": request.reference_seed,
                    "gradient_tensor": relative.as_posix(),
                },
            )
        if gradient.shape != request.reference_states.shape:
            raise ValueError("prediction gradient shape does not match reference states")
        return gradient

    receipts = collect_prediction_gradient_receipts(prediction_plan, gradient_executor)
    prediction_evidence = join_prediction_evidence(prediction_plan, receipts)
    bundle = fit_production_predictors(prediction_plan, subspace, prediction_evidence)
    try:
        thresholds = calibrate_matched_recall_gate(bundle, prediction_evidence)
    except ValueError as exc:
        if "requires true accepts and false accepts" not in str(exc):
            raise
        return _record_terminal(
            store,
            cell,
            ProductionAnalysisCellResult(
                model_id=cell.model_id,
                task_id=cell.task_id,
                status="INCONCLUSIVE",
                reason="development_gate_population_degenerate",
                full_pair_ids=full_pair_ids,
                heldout_prediction_samples=0,
                ig_primary_samples=0,
                prediction_decision=None,
                gate_decision=None,
            ),
            extra={"heldout_consumed_once": False},
        )
    terminal = evaluate_production_prediction_terminal(
        bundle,
        thresholds,
        prediction_evidence,
    )
    ig_summary = _execute_ig_panel(
        store,
        session=session,
        cell=cell,
        selection=selection,
        projector=subspace.projector,
        io=io,
    )
    decisions = (
        terminal.prediction.decision,
        terminal.false_accept_gate.decision,
        "PASS" if ig_summary["primary_quality_passed"] else "INCONCLUSIVE",
    )
    if "FALSIFIED" in decisions:
        status: CellStatus = "FALSIFIED"
        reason = "prediction_or_gate_threshold_failed"
    elif all(decision == "PASS" for decision in decisions):
        status = "PASS"
        reason = "cell_prediction_gate_and_ig_passed"
    else:
        status = "INCONCLUSIVE"
        reason = "cell_interval_or_mechanism_gate_inconclusive"
    result = ProductionAnalysisCellResult(
        model_id=cell.model_id,
        task_id=cell.task_id,
        status=status,
        reason=reason,
        full_pair_ids=full_pair_ids,
        heldout_prediction_samples=terminal.prediction.sample_count,
        ig_primary_samples=cast(int, ig_summary["primary_sample_count"]),
        prediction_decision=terminal.prediction.decision,
        gate_decision=terminal.false_accept_gate.decision,
    )
    return _record_terminal(
        store,
        cell,
        result,
        extra={
            "heldout_consumed_once": True,
            "prediction": asdict(terminal.prediction),
            "false_accept_gate": asdict(terminal.false_accept_gate),
            "ig": ig_summary,
            "causal_routing_language_enabled": cell.causal_routing_language_enabled,
        },
    )


def _execute_ig_panel(
    store: ProductionEvidenceStore,
    *,
    session: ProductionAnalysisSession,
    cell: ProductionAnalysisCell,
    selection: ProductionPairSelection,
    projector: NDArray[Any],
    io: ProductionAnalysisIO,
) -> dict[str, object]:
    development = tuple(handle for handle in cell.plan.handles if handle.role == "development")[
        :_IG_ITEMS_PER_PAIR
    ]
    coordinates = [
        (pair.pair_id, handle.item_id, view)
        for pair in selection.full_pairs
        for handle in development
        for view in ("multi_position", "pre_answer")
    ]
    samples = declare_ig_samples(cell.plan, coordinates)
    by_seed = {run.seed: run for run in cell.runs}
    pairs = {pair.pair_id: pair for pair in selection.full_pairs}
    results = []
    for sample in samples:
        io.pre_item_boundary()
        pair = pairs[sample.pair_id]
        left = by_seed[pair.left_seed].all_observations[sample.item_handle.ordinal]
        right = by_seed[pair.right_seed].all_observations[sample.item_handle.ordinal]
        start = np.asarray(left.final_readout_states, dtype=np.float64)
        end = np.asarray(right.final_readout_states, dtype=np.float64)
        if sample.readout_view == "pre_answer":
            start = start[:1]
            end = end[:1]

        def callback(
            states: NDArray[np.float64],
            current_sample: Any = sample,
        ) -> tuple[float, NDArray[np.float64]]:
            value, gradient = session.readout_and_gradient(
                cell.task_id,
                current_sample.item_handle.ordinal,
                states,
                current_sample.readout_view,
            )
            return float(value), np.asarray(gradient, dtype=np.float64)

        results.append(
            integrate_multi_position_effect(
                sample_handle=sample,
                start_states=start,
                end_states=end,
                projector=projector,
                readout_and_gradient=callback,
            )
        )
    primary = tuple(
        result for result in results if result.sample_handle.readout_view == "multi_position"
    )
    single = tuple(
        result for result in results if result.sample_handle.readout_view == "pre_answer"
    )
    primary_handles = tuple(sample for sample in samples if sample.readout_view == "multi_position")
    single_handles = tuple(sample for sample in samples if sample.readout_view == "pre_answer")
    primary_quality = evaluate_ig_quality(primary, expected_samples=primary_handles)
    single_quality = evaluate_ig_quality(single, expected_samples=single_handles)
    sensitivity = evaluate_single_position_sensitivity(primary, single)
    relative = _ig_tensor_path(cell)
    io.write_tensors(
        relative,
        {
            "true_effect": np.asarray([result.true_effect for result in results]),
            "within_effect": np.asarray([result.within_effect for result in results]),
            "outside_effect": np.asarray([result.outside_effect for result in results]),
            "numerical_remainder": np.asarray([result.numerical_remainder for result in results]),
            "quadrature_order": np.asarray([result.order for result in results]),
        },
    )
    return {
        "primary_sample_count": len(primary),
        "single_position_sample_count": len(single),
        "primary_quality_passed": primary_quality.passed,
        "primary_quality": asdict(primary_quality),
        "single_position_quality": asdict(single_quality),
        "single_position_sensitivity": asdict(sensitivity),
        "tensor": relative.as_posix(),
    }


def _load_or_create_accumulator(
    cell: ProductionAnalysisCell,
    *,
    io: ProductionAnalysisIO,
    hidden_dimension: int,
) -> Any:
    path = _moment_path(cell)
    if not io.tensor_exists(path):
        return create_production_subspace_accumulator(
            cell.plan,
            hidden_dimension=hidden_dimension,
        )
    values = io.read_tensors(path)
    required = {
        "completed_draws",
        "observation_count",
        "expected_positions",
        "full_sum",
        "fold_sums",
        "fold_counts",
    }
    if set(values) != required:
        raise ValueError("production moment checkpoint fields are incomplete")
    completed_draws = _scalar_int(values["completed_draws"], "completed draws")
    observation_count = _scalar_int(values["observation_count"], "observation count")
    snapshot = ProductionSubspaceMomentSnapshot(
        hidden_dimension=hidden_dimension,
        completed_draws=completed_draws,
        observation_count=observation_count,
        item_ids=tuple(
            handle.item_id for handle in cell.plan.handles if handle.role == "calibration_core"
        ),
        expected_positions=tuple(
            int(value) for value in np.asarray(values["expected_positions"]).tolist()
        ),
        full_sum=np.asarray(values["full_sum"], dtype=np.float64),
        fold_sums=np.asarray(values["fold_sums"], dtype=np.float64),
        fold_counts=np.asarray(values["fold_counts"], dtype=np.int64),
    )
    return restore_production_subspace_accumulator(
        cell.plan,
        hidden_dimension=hidden_dimension,
        snapshot=snapshot,
    )


def _write_moment_snapshot(
    io: ProductionAnalysisIO,
    cell: ProductionAnalysisCell,
    snapshot: ProductionSubspaceMomentSnapshot,
) -> None:
    io.write_tensors(
        _moment_path(cell),
        {
            "completed_draws": np.asarray(snapshot.completed_draws, dtype=np.int64),
            "observation_count": np.asarray(snapshot.observation_count, dtype=np.int64),
            "expected_positions": np.asarray(snapshot.expected_positions, dtype=np.int64),
            "full_sum": snapshot.full_sum,
            "fold_sums": snapshot.fold_sums,
            "fold_counts": snapshot.fold_counts,
        },
    )


def _persist_subspace(
    store: ProductionEvidenceStore,
    cell: ProductionAnalysisCell,
    subspace: Any,
    *,
    io: ProductionAnalysisIO,
) -> None:
    path = _subspace_path(cell)
    io.write_tensors(
        path,
        {
            "basis": subspace.basis,
            "projector": subspace.projector,
            "second_moment": subspace.second_moment,
            "spectrum": subspace.spectrum,
            "spectral_tail": subspace.spectral_tail,
        },
    )
    store.append_unique_record(
        (cell.model_id, cell.task_id, "SUBSPACE"),
        {
            "schema": _SUBSPACE_SCHEMA,
            "stage": "SUBSPACE",
            "model_id": cell.model_id,
            "task_id": cell.task_id,
            "rank": subspace.rank,
            "state_dimension": subspace.state_dimension,
            "observation_count": subspace.observation_count,
            "tail_energy": subspace.tail_energy,
            "candidates": [asdict(candidate) for candidate in subspace.candidates],
            "folds": [asdict(fold) for fold in subspace.folds],
            "tensor": path.as_posix(),
        },
    )


def _record_inconclusive_pair_cell(
    store: ProductionEvidenceStore,
    cell: ProductionAnalysisCell,
    full_pair_ids: tuple[str, ...],
) -> ProductionAnalysisCellResult:
    result = ProductionAnalysisCellResult(
        model_id=cell.model_id,
        task_id=cell.task_id,
        status="INCONCLUSIVE",
        reason="fewer_than_three_eligible_pairs_after_frozen_budget",
        full_pair_ids=full_pair_ids,
        heldout_prediction_samples=0,
        ig_primary_samples=0,
        prediction_decision=None,
        gate_decision=None,
    )
    return _record_terminal(
        store,
        cell,
        result,
        extra={"heldout_consumed_once": False},
    )


def _record_terminal(
    store: ProductionEvidenceStore,
    cell: ProductionAnalysisCell,
    result: ProductionAnalysisCellResult,
    *,
    extra: Mapping[str, object],
) -> ProductionAnalysisCellResult:
    store.append_unique_record(
        (cell.model_id, cell.task_id, "ANALYSIS_CELL_TERMINAL"),
        {
            "schema": _CELL_TERMINAL_SCHEMA,
            "stage": "ANALYSIS_CELL_TERMINAL",
            "model_id": result.model_id,
            "task_id": result.task_id,
            "status": result.status,
            "reason": result.reason,
            "full_pair_ids": list(result.full_pair_ids),
            "heldout_prediction_samples": result.heldout_prediction_samples,
            "ig_primary_samples": result.ig_primary_samples,
            "prediction_decision": result.prediction_decision,
            "gate_decision": result.gate_decision,
            **dict(extra),
        },
    )
    return result


def _terminal_record(
    store: ProductionEvidenceStore,
    cell: ProductionAnalysisCell,
) -> Mapping[str, object] | None:
    coordinate = (cell.model_id, cell.task_id, "ANALYSIS_CELL_TERMINAL")
    return next((row for row in store.read_records() if _coordinate(row) == coordinate), None)


def _result_from_terminal(record: Mapping[str, object]) -> ProductionAnalysisCellResult:
    status = record.get("status")
    if status not in {"PASS", "FALSIFIED", "INCONCLUSIVE"}:
        raise ValueError("analysis terminal record status is invalid")
    pair_ids = record.get("full_pair_ids")
    if not isinstance(pair_ids, list) or not all(isinstance(value, str) for value in pair_ids):
        raise ValueError("analysis terminal pair ids are invalid")
    return ProductionAnalysisCellResult(
        model_id=_text(record, "model_id"),
        task_id=_text(record, "task_id"),
        status=cast(CellStatus, status),
        reason=_text(record, "reason"),
        full_pair_ids=tuple(cast(list[str], pair_ids)),
        heldout_prediction_samples=_int(record, "heldout_prediction_samples"),
        ig_primary_samples=_int(record, "ig_primary_samples"),
        prediction_decision=_optional_text(record, "prediction_decision"),
        gate_decision=_optional_text(record, "gate_decision"),
    )


def _moment_path(cell: ProductionAnalysisCell) -> Path:
    return Path("runs") / _slug(cell.model_id) / cell.task_id / "analysis" / "moment_state.npz"


def _subspace_path(cell: ProductionAnalysisCell) -> Path:
    return Path("tensor_shards") / _slug(cell.model_id) / cell.task_id / "subspace.npz"


def _gradient_path(cell: ProductionAnalysisCell, pair_id: str, ordinal: int) -> Path:
    return (
        Path("tensor_shards")
        / _slug(cell.model_id)
        / cell.task_id
        / "prediction_gradients"
        / pair_id
        / f"{ordinal:03d}.npz"
    )


def _ig_tensor_path(cell: ProductionAnalysisCell) -> Path:
    return Path("tensor_shards") / _slug(cell.model_id) / cell.task_id / "ig_summary.npz"


def _calibration_direction_seed(reference_seed: int, draw_id: int) -> int:
    return reference_seed * 100 + draw_id


def _gaussian_direction(seed: int, shape: tuple[int, int], norm: float) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=shape)
    length = float(np.linalg.norm(raw))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("calibration Gaussian direction is degenerate")
    return np.asarray(raw * (norm / length), dtype=np.float32)


def _float32_matrix(value: Any, *, name: str) -> NDArray[np.float32]:
    raw = np.asarray(value)
    if raw.dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
        raise ValueError(f"{name} must use a floating dtype")
    converted = np.ascontiguousarray(raw, dtype=np.float32)
    if converted.ndim != 2 or not np.isfinite(converted).all():
        raise ValueError(f"{name} must be a finite two-dimensional array")
    return converted


def _positive_finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _scalar_int(value: Any, name: str) -> int:
    raw = np.asarray(value)
    if raw.shape != () or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} checkpoint scalar is invalid")
    return int(raw.item())


def _coordinate(record: Mapping[str, object]) -> tuple[str, ...]:
    raw = record.get("record_coordinate")
    if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
        raise ValueError("production analysis record coordinate is invalid")
    return tuple(cast(list[str], raw))


def _text(record: Mapping[str, object], name: str) -> str:
    raw = record.get(name)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"analysis terminal {name} is invalid")
    return raw


def _optional_text(record: Mapping[str, object], name: str) -> str | None:
    raw = record.get(name)
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"analysis terminal {name} is invalid")
    return raw


def _int(record: Mapping[str, object], name: str) -> int:
    raw = record.get(name)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"analysis terminal {name} is invalid")
    return raw


def _slug(model_id: str) -> str:
    return model_id.replace("/", "_")


class _DefaultAnalysisSession:
    def __init__(
        self,
        whitebox: WhiteBoxAdapter,
        manifests: Mapping[str, ProductionManifest],
    ) -> None:
        self.whitebox = whitebox
        self.manifests = dict(manifests)
        from promptcontrollab.prompt_control_production_analysis import build_analysis_plan

        self.plans = {
            task_id: build_analysis_plan(self.manifests[_internal_task(task_id)])
            for task_id in _TASK_IDS
        }
        self.production = ProductionP0Adapter(
            whitebox,
            qwen_gradient_checkpointing=whitebox.model_id == QWEN_MODEL_ID,
        )
        self._median_norm: float | None = None

    def median_embedding_norm(self) -> float:
        if self._median_norm is not None:
            return self._median_norm
        torch = cast(Any, importlib.import_module("torch"))
        weight = self.whitebox.input_embeddings.weight
        values = []
        with torch.no_grad():
            for start in range(0, int(weight.shape[0]), 4096):
                stop = min(start + 4096, int(weight.shape[0]))
                values.append(torch.linalg.vector_norm(weight[start:stop].float(), dim=-1).cpu())
        norms = torch.cat(values)
        median = float(torch.median(norms).item())
        self._median_norm = _positive_finite(median, "median embedding norm")
        return self._median_norm

    def measure_states(
        self,
        task_id: str,
        prompt: NDArray[np.float32],
        item_ordinal: int,
    ) -> NDArray[np.float32]:
        handle = self.plans[task_id].handles[item_ordinal]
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
        return np.asarray(
            result.final_readout_states.detach().float().cpu().numpy(),
            dtype=np.float32,
        )

    def readout_and_gradient(
        self,
        task_id: str,
        item_ordinal: int,
        states: NDArray[Any],
        readout_view: str,
    ) -> tuple[float, NDArray[Any]]:
        handle = self.plans[task_id].handles[item_ordinal]
        item = handle.item
        batch = self.whitebox.encode_supervised(item.prompt, item.gold)
        readout = _build_production_item_readout(
            self.whitebox,
            item.prompt,
            item.gold,
            task=_internal_task(task_id),
        )
        targets = tuple(
            int(value) for value in batch.input_ids[batch.target_start : batch.target_end].tolist()
        )
        selected_states = np.asarray(states, dtype=np.float32)
        if readout_view == "pre_answer":
            selected_states = selected_states[:1]
            targets = targets[:1]
            if readout.kind == "choice_log_odds" and len(targets) != 1:
                raise ValueError("choice pre-answer replay requires one target")
        elif readout_view != "multi_position":
            raise ValueError("production analysis readout view is unsupported")
        value, gradient = self.production.evaluate_readout_states(
            selected_states,
            target_token_ids=targets,
            readout=readout,
        )
        return value, np.asarray(gradient.detach().float().cpu().numpy(), dtype=np.float32)


class _DefaultAnalysisRuntime:
    def __init__(self, spec: ProductionAnalysisSpec) -> None:
        self.spec = spec
        self.policy = _shared_policy(spec)
        self.physical_gpu = _worker_gpu_index()
        self.baseline: SharedAdmission | None = None
        self.started_at: float | None = None

    @contextmanager
    def model_session(self, model_id: str) -> Iterator[ProductionAnalysisSession]:
        if os.environ.get("PCL_PRODUCTION_WORKER_MODEL_ID") != model_id:
            raise RuntimeError("production analysis model does not match worker assignment")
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
            yield _DefaultAnalysisSession(whitebox, _load_manifests())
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
            raise RuntimeError("production analysis boundary lacks an active model session")
        if time.monotonic() - self.started_at >= 8.0 * 60.0 * 60.0:
            raise ProductionPreemptedError("production_job_wall_limit")
        shared = to_shared_gpu_reading(_gpu_reading(self.physical_gpu), pcl_lease_held=False)
        reason = boundary_stop_reason(self.baseline, shared, self.policy)
        if reason is not None:
            raise ProductionPreemptedError(reason)


def build_default_production_analysis_dependencies(
    spec: ProductionAnalysisSpec,
) -> ProductionAnalysisDependencies:
    runtime = _DefaultAnalysisRuntime(spec)
    root = _worker_evidence_dir()
    manifests = _load_manifests()
    io = ProductionAnalysisIO(
        pre_item_boundary=runtime.pre_item_boundary,
        write_tensors=lambda relative, arrays: _write_tensor_file(root, relative, arrays),
        read_tensors=lambda relative: _read_tensor_file(root, relative),
        tensor_exists=lambda relative: _tensor_path(root, relative).is_file(),
    )
    return ProductionAnalysisDependencies(
        model_session=runtime.model_session,
        load_cells=lambda model_id: _load_production_analysis_cells(
            root,
            model_id=model_id,
            manifests=manifests,
            read_tensors=io.read_tensors,
        ),
        io=io,
    )


def _load_production_analysis_cells(
    root: Path,
    *,
    model_id: str,
    manifests: Mapping[str, ProductionManifest],
    read_tensors: Callable[[Path], Mapping[str, NDArray[Any]]],
) -> tuple[ProductionAnalysisCell, ...]:
    store = ProductionEvidenceStore.open(root)
    records = store.read_records()
    selected_scale, routing_enabled = _selected_p0_configuration(records, model_id=model_id)
    cells: list[ProductionAnalysisCell] = []
    from promptcontrollab.prompt_control_production_analysis import build_analysis_plan

    for task_id in _TASK_IDS:
        plan = build_analysis_plan(manifests[_internal_task(task_id)])
        seed_count = _analysis_seed_count(records, model_id=model_id, task_id=task_id)
        runs: list[VerifiedProductionRun] = []
        for seed in range(2101, 2101 + seed_count):
            trained = _record_for(
                records,
                (model_id, task_id, "RUN_TRAINED", str(seed)),
            )
            prompt_values = read_tensors(_relative_path(trained, "prompt_tensor"))
            prompt = prompt_values.get("prompt")
            if prompt is None:
                raise ValueError("production analysis prompt tensor is missing")
            measurements: list[ProductionItemMeasurement] = []
            for handle in plan.handles:
                item_record = _record_for(
                    records,
                    (model_id, task_id, "RUN_ITEM", str(seed), handle.item_id),
                )
                if item_record.get("item_index") != handle.ordinal:
                    raise ValueError("production analysis item ordinal is inconsistent")
                state_values = read_tensors(_relative_path(item_record, "state_tensor"))
                states = state_values.get("final_readout_states")
                if states is None:
                    raise ValueError("production analysis state tensor is missing")
                measurements.append(
                    ProductionItemMeasurement(
                        item_id=handle.item_id,
                        token_normalized_loss=_number(item_record, "token_normalized_loss"),
                        readout_value=_number(item_record, "readout_value"),
                        final_readout_states=np.asarray(states, dtype=np.float32),
                        strict_parseable=_boolean(item_record, "strict_parseable"),
                        normalized_parseable=_boolean(item_record, "normalized_parseable"),
                        conditional_correctness=_optional_binary(
                            item_record,
                            "conditional_correctness",
                        ),
                        overall_behavior_risk=_number(item_record, "overall_behavior_risk"),
                    )
                )
            runs.append(
                _verified_run(
                    plan,
                    StoredProductionRun(
                        model_id=model_id,
                        task_id=task_id,
                        seed=seed,
                        prompt=np.asarray(prompt, dtype=np.float32),
                        selection_loss=_number(trained, "selection_loss"),
                        measurements=tuple(measurements),
                    ),
                )
            )
        cells.append(
            ProductionAnalysisCell(
                model_id=model_id,
                task_id=cast(Literal["ECQA", "MATH-500"], task_id),
                plan=plan,
                runs=tuple(runs),
                selected_scale=selected_scale,
                causal_routing_language_enabled=routing_enabled,
            )
        )
    return tuple(cells)


def _selected_p0_configuration(
    records: Sequence[Mapping[str, object]],
    *,
    model_id: str,
) -> tuple[float, bool]:
    evidence = tuple(
        ProductionP0ItemEvidence.from_record(record)
        for record in records
        if record.get("stage") == "P0" and record.get("model_id") == model_id
    )
    for scale in (0.0025, 0.005, 0.01, 0.02):
        task_rows = {
            task: tuple(row for row in evidence if row.task_id == task and row.scale == scale)
            for task in _TASK_IDS
        }
        if all(
            len(task_rows[task]) == 32 and all(row.direct_numerical_pass for row in task_rows[task])
            for task in _TASK_IDS
        ):
            routing = all(
                all(row.propagated_routing_pass for row in task_rows[task]) for task in _TASK_IDS
            )
            return scale, routing
    raise ValueError("production analysis lacks a common passing P0 scale")


def _analysis_seed_count(
    records: Sequence[Mapping[str, object]],
    *,
    model_id: str,
    task_id: str,
) -> int:
    candidates = [
        record
        for record in records
        if record.get("stage") == "PAIR_SELECTION"
        and record.get("model_id") == model_id
        and record.get("task_id") == task_id
    ]
    counts = [record.get("stage_seed_count") for record in candidates]
    valid = [value for value in counts if value in {8, 16}]
    if not valid:
        raise ValueError("production analysis pair-selection evidence is missing")
    return int(max(cast(list[int], valid)))


def _finish_analysis_worker(
    store: ProductionEvidenceStore,
    *,
    model_id: str,
    lifecycle_status: Literal["PREEMPTED", "FAILED"],
    scientific_status: Literal["INVALID", "INCONCLUSIVE"],
    reason: str,
    failure_kind: Literal["resource", "environment", "evidence"],
    cells: Sequence[ProductionAnalysisCellResult],
) -> ProductionAnalysisWorkerResult:
    store.update_status(
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        phase="ANALYSIS",
        progress={"completed_cells": len(cells), "expected_cells": 2},
        summary={"failure_kind": failure_kind, "cells": [asdict(cell) for cell in cells]},
    )
    return ProductionAnalysisWorkerResult(
        model_id=model_id,
        lifecycle_status=lifecycle_status,
        scientific_status=scientific_status,
        reason=reason,
        cells=tuple(cells),
        failure_kind=failure_kind,
    )


def _analysis_worker_result_from_store(
    store: ProductionEvidenceStore,
    model_id: str,
) -> ProductionAnalysisWorkerResult:
    cells = tuple(
        _result_from_terminal(record)
        for record in store.read_records()
        if record.get("schema") == _CELL_TERMINAL_SCHEMA and record.get("model_id") == model_id
    )
    if tuple(cell.task_id for cell in cells) != _TASK_IDS:
        raise ValueError("completed production analysis lacks both terminal cells")
    return ProductionAnalysisWorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="analysis_complete_repair_not_started",
        cells=cells,
    )


def _validate_analysis_spec(spec: ProductionAnalysisSpec, model_id: str) -> None:
    if spec.schema != PROMPT_CONTROL_SPEC_V3 or spec.execution_mode != "production_training":
        raise ValueError("production analysis requires frozen v3 production_training")
    if model_id not in _MODEL_IDS:
        raise ValueError("production analysis model is outside the frozen panel")


def _record_for(
    records: Sequence[Mapping[str, object]],
    coordinate: tuple[str, ...],
) -> Mapping[str, object]:
    matches = [record for record in records if _coordinate(record) == coordinate]
    if len(matches) != 1:
        raise ValueError("production analysis evidence coordinate is missing or duplicated")
    return matches[0]


def _relative_path(record: Mapping[str, object], name: str) -> Path:
    raw = record.get(name)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"production analysis {name} path is invalid")
    result = Path(raw)
    if result.is_absolute() or ".." in result.parts:
        raise ValueError(f"production analysis {name} path escapes the evidence root")
    return result


def _number(record: Mapping[str, object], name: str) -> float:
    raw = record.get(name)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"production analysis {name} must be numeric")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"production analysis {name} must be finite")
    return value


def _boolean(record: Mapping[str, object], name: str) -> bool:
    raw = record.get(name)
    if not isinstance(raw, bool):
        raise ValueError(f"production analysis {name} must be boolean")
    return raw


def _optional_binary(record: Mapping[str, object], name: str) -> float | None:
    raw = record.get(name)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float) or float(raw) not in {0, 1}:
        raise ValueError(f"production analysis {name} must be null or binary")
    return float(raw)


def _load_manifests() -> dict[str, ProductionManifest]:
    raw = os.environ.get("PCL_PRODUCTION_ASSET_DIR")
    if raw is None:
        raise RuntimeError("production analysis requires PCL_PRODUCTION_ASSET_DIR")
    root = Path(raw).resolve(strict=False)
    return {
        task: read_production_manifest(root / "manifests" / f"{task}.json")
        for task in ("ecqa", "math")
    }


def _worker_evidence_dir() -> Path:
    raw = os.environ.get("PCL_PRODUCTION_EVIDENCE_DIR")
    if raw is None:
        raise RuntimeError("production analysis requires PCL_PRODUCTION_EVIDENCE_DIR")
    return Path(raw).resolve(strict=False)


def _worker_gpu_index() -> int:
    raw = os.environ.get("PCL_PRODUCTION_GPU_INDEX")
    if raw is None or not raw.isdigit():
        raise RuntimeError("production analysis requires PCL_PRODUCTION_GPU_INDEX")
    return int(raw)


def _gpu_reading(index: int) -> Any:
    readings = {reading.index: reading for reading in system_gpu_snapshot()}
    if index not in readings:
        raise RuntimeError("assigned production GPU disappeared")
    return readings[index]


def _shared_policy(spec: ProductionAnalysisSpec) -> SharedGpuPolicy:
    runtime = spec.protocol_groups.get("runtime")
    raw = runtime.get("gpu_sharing") if isinstance(runtime, Mapping) else None
    if not isinstance(raw, Mapping):
        raise ValueError("production analysis shared GPU policy is unavailable")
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
            raise ValueError(f"production analysis shared policy {name} is invalid")
        values[name] = value
    return SharedGpuPolicy(**values)


def _tensor_path(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("production analysis tensor path must remain relative")
    candidate = (root / relative).resolve(strict=False)
    if not candidate.is_relative_to(root.resolve(strict=False)):
        raise ValueError("production analysis tensor path escapes its evidence root")
    return candidate


def _internal_task(task_id: str) -> str:
    return "ecqa" if task_id == "ECQA" else "math"


def _semantic_reason(exc: BaseException) -> str:
    text = str(exc).strip().casefold()
    normalized = "".join(character if character.isalnum() else "_" for character in text)
    return "_".join(part for part in normalized.split("_") if part)[:120] or "failure"


def _looks_like_resource_failure(exc: BaseException) -> bool:
    return any(
        marker in str(exc).casefold()
        for marker in ("cuda", "memory", "allocator", "resource", "wall_limit")
    )
