"""Frozen first-stage continuation rule for the minimal production panel."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from promptcontrollab.prompt_control_schema import V3_REQUIRED_MODEL_IDS

ConfirmationDecision = Literal["EXPAND", "STOP_FALSIFIED", "STOP_INCONCLUSIVE"]
TerminalDecision = Literal["SUPPORTED_WITHIN_SCOPE", "FALSIFIED", "INCONCLUSIVE"]
_TASK_IDS = ("ECQA", "MATH-500")


@dataclass(frozen=True, slots=True)
class ConfirmationCellDecision:
    model_id: str
    task_id: str
    prediction_point_positive: bool | None
    repair_point_positive: bool | None
    selection_loss_noninferior: bool | None


@dataclass(frozen=True, slots=True)
class ConfirmationExpansionDecision:
    decision: ConfirmationDecision
    reason: str
    passing_cells: int
    cells: tuple[ConfirmationCellDecision, ...]


@dataclass(frozen=True, slots=True)
class ProductionTerminalCellDecision:
    model_id: str
    task_id: str
    prediction_passed: bool | None
    gate_passed: bool | None
    ig_passed: bool | None
    repair_passed: bool | None


@dataclass(frozen=True, slots=True)
class ProductionTerminalDecision:
    status: TerminalDecision
    reason: str
    passing_cells: int
    cells: tuple[ProductionTerminalCellDecision, ...]


def decide_confirmation_expansion(
    records: Sequence[Mapping[str, object]],
) -> ConfirmationExpansionDecision:
    """Expand only when every required cell passes all frozen point gates."""

    cells: list[ConfirmationCellDecision] = []
    missing = False
    falsified = False
    for model_id in V3_REQUIRED_MODEL_IDS:
        for task_id in _TASK_IDS:
            analysis = _one_record(records, model_id, task_id, "ANALYSIS_CELL_TERMINAL")
            repair = _one_record(records, model_id, task_id, "REPAIR_CELL_TERMINAL")
            prediction_positive = _prediction_positive(analysis) if analysis is not None else None
            repair_positive = _repair_positive(repair) if repair is not None else None
            loss_noninferior = _optional_boolean(repair, "selection_loss_noninferior")
            cell = ConfirmationCellDecision(
                model_id=model_id,
                task_id=task_id,
                prediction_point_positive=prediction_positive,
                repair_point_positive=repair_positive,
                selection_loss_noninferior=loss_noninferior,
            )
            cells.append(cell)
            values = (
                prediction_positive,
                repair_positive,
                loss_noninferior,
            )
            missing = missing or any(value is None for value in values)
            falsified = falsified or any(value is False for value in values)
    passing = sum(
        cell.prediction_point_positive is True
        and cell.repair_point_positive is True
        and cell.selection_loss_noninferior is True
        for cell in cells
    )
    if falsified:
        decision: ConfirmationDecision = "STOP_FALSIFIED"
        reason = "at_least_one_required_cell_failed_a_confirmation_point_gate"
    elif missing or passing != 4:
        decision = "STOP_INCONCLUSIVE"
        reason = "required_confirmation_point_evidence_is_missing"
    else:
        decision = "EXPAND"
        reason = "all_four_required_cells_passed_confirmation_point_gates"
    return ConfirmationExpansionDecision(
        decision=decision,
        reason=reason,
        passing_cells=passing,
        cells=tuple(cells),
    )


def evaluate_production_terminal(
    records: Sequence[Mapping[str, object]],
    *,
    confirmation_completed: bool,
) -> ProductionTerminalDecision:
    """Apply the frozen interval gates to the four required model-task cells."""

    cells: list[ProductionTerminalCellDecision] = []
    explicit_failure = False
    missing = not confirmation_completed
    repair_stage = (
        "REPAIR_CONFIRMATION_TERMINAL" if confirmation_completed else "REPAIR_CELL_TERMINAL"
    )
    for model_id in V3_REQUIRED_MODEL_IDS:
        for task_id in _TASK_IDS:
            analysis = _one_record(records, model_id, task_id, "ANALYSIS_CELL_TERMINAL")
            repair = _one_record(records, model_id, task_id, repair_stage)
            prediction = _decision_boolean(analysis, "prediction_decision")
            gate = _decision_boolean(analysis, "gate_decision")
            ig = _ig_boolean(analysis)
            repair_passed = _repair_decision_boolean(repair, confirmation_completed)
            values = (prediction, gate, ig, repair_passed)
            explicit_failure = explicit_failure or any(value is False for value in values)
            missing = missing or any(value is None for value in values)
            cells.append(
                ProductionTerminalCellDecision(
                    model_id=model_id,
                    task_id=task_id,
                    prediction_passed=prediction,
                    gate_passed=gate,
                    ig_passed=ig,
                    repair_passed=repair_passed,
                )
            )
    passing = sum(
        all(
            value is True
            for value in (
                cell.prediction_passed,
                cell.gate_passed,
                cell.ig_passed,
                cell.repair_passed,
            )
        )
        for cell in cells
    )
    if explicit_failure:
        status: TerminalDecision = "FALSIFIED"
        reason = "at_least_one_required_cell_failed_a_frozen_scientific_gate"
    elif missing or passing != 4:
        status = "INCONCLUSIVE"
        reason = "required_interval_or_confirmation_evidence_is_incomplete"
    else:
        status = "SUPPORTED_WITHIN_SCOPE"
        reason = "all_four_required_cells_passed_prediction_gate_ig_and_repair"
    return ProductionTerminalDecision(
        status=status,
        reason=reason,
        passing_cells=passing,
        cells=tuple(cells),
    )


def _one_record(
    records: Sequence[Mapping[str, object]],
    model_id: str,
    task_id: str,
    stage: str,
) -> Mapping[str, object] | None:
    matches = tuple(
        record
        for record in records
        if record.get("model_id") == model_id
        and record.get("task_id") == task_id
        and record.get("stage") == stage
    )
    return matches[0] if len(matches) == 1 else None


def _prediction_positive(record: Mapping[str, object] | None) -> bool | None:
    if record is None or record.get("heldout_consumed_once") is not True:
        return None
    prediction = record.get("prediction")
    if not isinstance(prediction, Mapping):
        return None
    values = tuple(
        _finite_number(prediction.get(name)) for name in ("primary_mae", "norm_mae", "random_mae")
    )
    if any(value is None for value in values):
        return None
    primary, norm, random = values
    assert primary is not None and norm is not None and random is not None
    return primary < norm and primary < random


def _repair_positive(record: Mapping[str, object] | None) -> bool | None:
    if record is None:
        return None
    estimates: list[float] = []
    for name in ("selected_vs_random", "selected_vs_wrong"):
        comparison = record.get(name)
        overall = comparison.get("overall_risk") if isinstance(comparison, Mapping) else None
        estimate = _finite_number(overall.get("estimate") if isinstance(overall, Mapping) else None)
        if estimate is None:
            return None
        estimates.append(estimate)
    return all(value > 0.0 for value in estimates)


def _optional_boolean(record: Mapping[str, object] | None, name: str) -> bool | None:
    value = record.get(name) if record is not None else None
    return value if isinstance(value, bool) else None


def _decision_boolean(record: Mapping[str, object] | None, name: str) -> bool | None:
    value = record.get(name) if record is not None else None
    if value == "PASS":
        return True
    if value == "FALSIFIED":
        return False
    return None


def _ig_boolean(record: Mapping[str, object] | None) -> bool | None:
    value = record.get("ig") if record is not None else None
    if not isinstance(value, Mapping):
        return None
    passed = value.get("primary_quality_passed")
    return passed if isinstance(passed, bool) else None


def _repair_decision_boolean(
    record: Mapping[str, object] | None,
    confirmation_completed: bool,
) -> bool | None:
    if record is None:
        return None
    if confirmation_completed and record.get("repair_stream_count") != 8:
        return None
    decision = record.get("decision")
    if decision == "PASS":
        return True
    if decision == "FALSIFIED":
        return False
    return None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) else None
