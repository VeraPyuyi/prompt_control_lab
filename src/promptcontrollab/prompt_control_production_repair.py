"""Executable, held-out-isolated repair protocol for production v3.

The module accepts a backend that performs real optimization and evaluation;
it never accepts a table of precomputed repair measurements.  Every training
and held-out observation is bound to a private request handle allocated from a
verified production analysis plan.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_bootstrap import (
    ClusterObservation,
    TwoWayClusterBootstrapResult,
    two_way_cluster_bootstrap,
)
from promptcontrollab.prompt_control_production_analysis import (
    AnalysisItemHandle,
    ProductionAnalysisPlan,
    ProductionRunPair,
    VerifiedProductionRun,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_repair import (
    REPAIR_AUXILIARY_GRADIENT_RATIO,
    REPAIR_BATCH_SIZE,
    REPAIR_LEARNING_RATE,
    REPAIR_UPDATES,
    FailureLink,
    RepairFamily,
    RepairPlan,
    build_repair_plan,
    select_random_family,
    wrong_repair_family,
)

STAGE_REPAIR_STREAMS = (3101, 3102, 3103, 3104)
EXPANDED_REPAIR_STREAMS = tuple(range(3101, 3109))
REPAIR_TRAINING_EXAMPLES = 200
REPAIR_HELDOUT_EXAMPLES = 200

RepairArm = Literal["selected", "random", "wrong"]
RepairDecision = Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]
ScientificStatus = Literal["FALSIFIED", "INCONCLUSIVE"]

_PLAN_AUTHORITY = object()
_REQUEST_AUTHORITY = object()
_TRAINING_AUTHORITY = object()
_EVALUATION_AUTHORITY = object()
_MEASUREMENT_AUTHORITY = object()


@dataclass(frozen=True, slots=True)
class RepairArmSpecification:
    """One predeclared repair family for one comparison arm."""

    arm: RepairArm
    family: RepairFamily
    objective: str
    pre_answer_positions: int
    propagation_source_positions: int
    propagation_target_positions: int
    random_draw: float | None = None


@dataclass(frozen=True, slots=True)
class RepairStreamSpecification:
    """The three matched arms allocated under one repair random stream."""

    stream: int
    arms: tuple[RepairArmSpecification, RepairArmSpecification, RepairArmSpecification]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ProductionRepairPlan:
    """First eligible real pair plus calibration-selected repair start."""

    analysis_plan: ProductionAnalysisPlan
    pair: ProductionRunPair
    start_seed: int
    reference_seed: int
    start_prompt: NDArray[np.float32]
    reference_prompt: NDArray[np.float32]
    selection_loss_start: float
    equivalence_margin: float
    calibration_risk_by_seed: tuple[tuple[int, float], tuple[int, float]]
    training_handles: tuple[AnalysisItemHandle, ...]
    heldout_handles: tuple[AnalysisItemHandle, ...]
    streams: tuple[RepairStreamSpecification, ...]
    _bound_runs: tuple[VerifiedProductionRun, ...] = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("production repair plans must be built from verified runs")

    @property
    def pair_id(self) -> str:
        return self.pair.pair_id

    def training_request(
        self,
        stream: RepairStreamSpecification,
        arm: RepairArm,
    ) -> ProductionRepairTrainingRequest:
        """Allocate a private, held-out-free request for one declared arm."""

        if self._authority is not _PLAN_AUTHORITY:
            raise ValueError("repair plan authority is invalid")
        if not any(stream is declared for declared in self.streams):
            raise ValueError("repair stream is not declared by this plan")
        matching = tuple(specification for specification in stream.arms if specification.arm == arm)
        if len(matching) != 1:
            raise ValueError("repair arm is not declared exactly once")
        return _make_training_request(self, stream, matching[0])


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ProductionRepairTrainingRequest:
    """Backend request containing calibration examples but no held-out item."""

    plan: ProductionRepairPlan = field(repr=False, compare=False)
    stream: int
    arm: RepairArm
    family: RepairFamily
    objective: str
    pre_answer_positions: int
    propagation_source_positions: int
    propagation_target_positions: int
    start_seed: int
    reference_seed: int
    start_prompt: NDArray[np.float32]
    reference_prompt: NDArray[np.float32]
    training_handles: tuple[AnalysisItemHandle, ...]
    selection_loss_start: float
    equivalence_margin: float
    updates: int
    learning_rate: float
    effective_batch_size: int
    auxiliary_gradient_ratio: float
    _request_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("repair training requests must be allocated from a repair plan")


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ProductionRepairTrainingCompletion:
    """Actual backend completion bound to its exact training request."""

    request: ProductionRepairTrainingRequest = field(repr=False, compare=False)
    final_prompt: NDArray[np.float32]
    selection_loss_after: float
    selection_loss_change: float
    selection_loss_noninferior: bool
    task_gradient_norm_first_step: float
    auxiliary_gradient_norm_first_step: float
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("repair completions must be recorded from a bound request")


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ProductionRepairEvaluationRequest:
    """Post-training request exposing exactly the 200 held-out handles."""

    training: ProductionRepairTrainingCompletion = field(repr=False, compare=False)
    stream: int
    arm: RepairArm
    final_prompt: NDArray[np.float32]
    heldout_handles: tuple[AnalysisItemHandle, ...]
    _evaluation_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("repair evaluation requests require a completed training run")


@dataclass(frozen=True, slots=True, init=False)
class RepairHeldoutMeasurement:
    """One three-endpoint outcome bound to a held-out evaluation request."""

    request: ProductionRepairEvaluationRequest = field(repr=False, compare=False)
    handle: AnalysisItemHandle
    overall_behavior_risk: float
    parse_failure: bool
    conditional_error: float | None
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("held-out repair measurements must use the bound observer")

    @property
    def item_id(self) -> str:
        return self.handle.item_id


class ProductionRepairBackend(Protocol):
    """Backend contract: optimize first, then evaluate its resulting prompt."""

    def train(
        self,
        request: ProductionRepairTrainingRequest,
    ) -> ProductionRepairTrainingCompletion: ...

    def evaluate(
        self,
        request: ProductionRepairEvaluationRequest,
    ) -> Sequence[RepairHeldoutMeasurement]: ...


@dataclass(frozen=True, slots=True)
class RepairOutcomeSummary:
    overall_behavior_risk: float
    parse_failure_rate: float
    conditional_error: float | None
    conditional_item_count: int


@dataclass(frozen=True, slots=True)
class RepairArmRun:
    stream: int
    arm: RepairArm
    family: RepairFamily
    training: ProductionRepairTrainingCompletion
    measurements: tuple[RepairHeldoutMeasurement, ...]
    outcomes: RepairOutcomeSummary


@dataclass(frozen=True, slots=True)
class RepairEndpointComparison:
    control_arm: Literal["random", "wrong"]
    overall_risk: TwoWayClusterBootstrapResult
    parse_failure: TwoWayClusterBootstrapResult
    conditional_error: TwoWayClusterBootstrapResult | None


@dataclass(frozen=True, slots=True)
class ProductionRepairResult:
    arm_runs: tuple[RepairArmRun, ...]
    selected_vs_random: RepairEndpointComparison
    selected_vs_wrong: RepairEndpointComparison
    selection_loss_noninferior: bool
    decision: RepairDecision
    scientific_status: ScientificStatus


def build_production_repair_plan(
    analysis_plan: ProductionAnalysisPlan,
    runs: Sequence[VerifiedProductionRun],
    *,
    selection_losses: Mapping[int, float],
    diagnostic_outcomes: Mapping[str | FailureLink, bool | None],
    repair_streams: Sequence[int] = STAGE_REPAIR_STREAMS,
) -> ProductionRepairPlan:
    """Recompute eligibility and allocate repairs from the first real pair."""

    if not isinstance(analysis_plan, ProductionAnalysisPlan):
        raise TypeError("repair plan requires a ProductionAnalysisPlan")
    records = tuple(runs)
    selection = select_production_run_pairs(analysis_plan, records)
    if not selection.eligible_pairs:
        raise ValueError("repair requires at least one real eligible run pair")
    pair = selection.eligible_pairs[0]
    by_seed = {run.seed: run for run in records}
    expected_seeds = set(by_seed)
    if set(selection_losses) != expected_seeds:
        raise ValueError("selection_losses must explicitly cover every production seed")
    normalized_losses: dict[int, float] = {}
    for seed, raw_loss in selection_losses.items():
        if isinstance(seed, bool) or not isinstance(seed, Integral) or int(seed) not in by_seed:
            raise ValueError("selection loss seeds must be real production integers")
        loss = float(raw_loss)
        if not math.isfinite(loss) or loss < 0.0:
            raise ValueError("checkpoint selection losses must be finite and non-negative")
        normalized_losses[int(seed)] = loss

    left = by_seed[pair.left_seed]
    right = by_seed[pair.right_seed]
    left_risk = _calibration_behavior_risk(left)
    right_risk = _calibration_behavior_risk(right)
    if left_risk >= right_risk:  # frozen tie-break: lexicographic left seed
        start, reference = left, right
    else:
        start, reference = right, left
    margin = pair.tost.equivalence_margin
    if margin is None or not math.isfinite(margin) or margin <= 0.0:
        raise ValueError("eligible repair pair must have a positive TOST equivalence margin")

    selected_plan = build_repair_plan(diagnostic_outcomes)
    normalized_streams = tuple(repair_streams)
    if normalized_streams not in {STAGE_REPAIR_STREAMS, EXPANDED_REPAIR_STREAMS}:
        raise ValueError(
            "repair streams must equal the frozen first-stage or expanded stream sequence"
        )
    streams = tuple(
        _build_stream_specification(stream, selected_plan) for stream in normalized_streams
    )
    training_handles = tuple(
        handle
        for handle in analysis_plan.handles
        if handle.role in {"calibration_p0", "calibration_core"}
    )
    heldout_handles = analysis_plan.heldout_handles
    if len(training_handles) != REPAIR_TRAINING_EXAMPLES or any(
        handle.role == "fully_heldout" for handle in training_handles
    ):
        raise ValueError("repair training must contain 200 non-held-out calibration examples")
    if len(heldout_handles) != REPAIR_HELDOUT_EXAMPLES:
        raise ValueError("repair evaluation must contain exactly 200 held-out examples")

    plan = object.__new__(ProductionRepairPlan)
    values: dict[str, Any] = {
        "analysis_plan": analysis_plan,
        "pair": pair,
        "start_seed": start.seed,
        "reference_seed": reference.seed,
        "start_prompt": _immutable_float32(start.prompt),
        "reference_prompt": _immutable_float32(reference.prompt),
        "selection_loss_start": normalized_losses[start.seed],
        "equivalence_margin": float(margin),
        "calibration_risk_by_seed": (
            (pair.left_seed, left_risk),
            (pair.right_seed, right_risk),
        ),
        "training_handles": training_handles,
        "heldout_handles": heldout_handles,
        "streams": streams,
        "_bound_runs": records,
        "_authority": _PLAN_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(plan, name, value)
    return plan


def complete_repair_training(
    request: ProductionRepairTrainingRequest,
    *,
    final_prompt: Any,
    selection_loss_after: float,
    completed_updates: int,
    training_example_count: int,
    effective_batch_size: int,
    learning_rate: float,
    task_gradient_norm_first_step: float,
    auxiliary_gradient_norm_first_step: float,
) -> ProductionRepairTrainingCompletion:
    """Record an actual fixed-budget backend completion for one request."""

    if not isinstance(request, ProductionRepairTrainingRequest) or (
        request._authority is not _REQUEST_AUTHORITY
    ):
        raise ValueError("training completion requires a bound repair request")
    _require_exact_integer(completed_updates, REPAIR_UPDATES, "exactly 25 updates")
    _require_exact_integer(
        training_example_count,
        REPAIR_TRAINING_EXAMPLES,
        "exactly 200 training examples",
    )
    _require_exact_integer(
        effective_batch_size,
        REPAIR_BATCH_SIZE,
        "effective batch size 8",
    )
    if not math.isclose(float(learning_rate), REPAIR_LEARNING_RATE, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("repair learning rate must equal 0.03")
    task_norm = float(task_gradient_norm_first_step)
    auxiliary_norm = float(auxiliary_gradient_norm_first_step)
    if (
        not math.isfinite(task_norm)
        or not math.isfinite(auxiliary_norm)
        or task_norm <= 0.0
        or auxiliary_norm < 0.0
        or not math.isclose(
            auxiliary_norm / task_norm,
            REPAIR_AUXILIARY_GRADIENT_RATIO,
            rel_tol=1e-6,
            abs_tol=1e-9,
        )
    ):
        raise ValueError("first-step auxiliary-to-task norm ratio must equal 0.10")
    raw_prompt = np.asarray(final_prompt)
    if raw_prompt.dtype != np.float32 or raw_prompt.shape != request.start_prompt.shape:
        raise ValueError("final repair prompt must be FP32 and match the start prompt shape")
    prompt = _immutable_float32(raw_prompt)
    after = float(selection_loss_after)
    if not math.isfinite(after) or after < 0.0:
        raise ValueError("selection_loss_after must be finite and non-negative")
    change = after - request.selection_loss_start
    completion = object.__new__(ProductionRepairTrainingCompletion)
    values: dict[str, Any] = {
        "request": request,
        "final_prompt": prompt,
        "selection_loss_after": after,
        "selection_loss_change": change,
        "selection_loss_noninferior": change <= request.equivalence_margin,
        "task_gradient_norm_first_step": task_norm,
        "auxiliary_gradient_norm_first_step": auxiliary_norm,
        "_authority": _TRAINING_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(completion, name, value)
    return completion


def observe_repair_heldout(
    request: ProductionRepairEvaluationRequest,
    handle: AnalysisItemHandle,
    *,
    overall_behavior_risk: float,
    parse_failure: bool,
    conditional_error: float | None,
) -> RepairHeldoutMeasurement:
    """Bind one measured held-out endpoint triple to its evaluation request."""

    if not isinstance(request, ProductionRepairEvaluationRequest) or (
        request._authority is not _EVALUATION_AUTHORITY
    ):
        raise ValueError("held-out observation requires a bound evaluation request")
    if not any(handle is expected for expected in request.heldout_handles):
        raise ValueError("held-out measurement handle is outside the evaluation request")
    if not isinstance(parse_failure, bool):
        raise ValueError("parse_failure must be boolean")
    risk = _unit_interval(overall_behavior_risk, "overall_behavior_risk")
    conditional: float | None
    if parse_failure:
        if conditional_error is not None:
            raise ValueError("conditional_error must be null after parse failure")
        if not math.isclose(risk, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("overall risk must equal one after parse failure")
        conditional = None
    else:
        if conditional_error is None:
            raise ValueError("conditional_error is required for a parseable output")
        conditional = _unit_interval(conditional_error, "conditional_error")
        if not math.isclose(risk, conditional, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("overall risk must equal conditional error when parseable")
    measurement = object.__new__(RepairHeldoutMeasurement)
    values: dict[str, Any] = {
        "request": request,
        "handle": handle,
        "overall_behavior_risk": risk,
        "parse_failure": parse_failure,
        "conditional_error": conditional,
        "_authority": _MEASUREMENT_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(measurement, name, value)
    return measurement


def execute_production_repairs(
    plan: ProductionRepairPlan,
    backend: ProductionRepairBackend,
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> ProductionRepairResult:
    """Train each arm, then independently evaluate its exact held-out view."""

    if not isinstance(plan, ProductionRepairPlan) or plan._authority is not _PLAN_AUTHORITY:
        raise TypeError("repair execution requires a verified ProductionRepairPlan")
    if not callable(getattr(backend, "train", None)) or not callable(
        getattr(backend, "evaluate", None)
    ):
        raise TypeError("repair backend must implement train and evaluate")
    arm_runs: list[RepairArmRun] = []
    for stream in plan.streams:
        for specification in stream.arms:
            request = plan.training_request(stream, specification.arm)
            training = backend.train(request)
            if not isinstance(training, ProductionRepairTrainingCompletion) or (
                training._authority is not _TRAINING_AUTHORITY
                or training.request is not request
            ):
                raise TypeError("repair backend must return a bound training completion")
            evaluation_request = _make_evaluation_request(training)
            measurements = tuple(backend.evaluate(evaluation_request))
            ordered = _validate_measurements(evaluation_request, measurements)
            arm_runs.append(
                RepairArmRun(
                    stream=stream.stream,
                    arm=specification.arm,
                    family=specification.family,
                    training=training,
                    measurements=ordered,
                    outcomes=_summarize_outcomes(ordered),
                )
            )
    expected_runs = len(plan.streams) * 3
    if len(arm_runs) != expected_runs:  # pragma: no cover - loop invariant
        raise ValueError("repair execution did not complete every declared arm")
    random_comparison = _compare_arms(
        arm_runs,
        control_arm="random",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    wrong_comparison = _compare_arms(
        arm_runs,
        control_arm="wrong",
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed + 1,
    )
    loss_noninferior = all(run.training.selection_loss_noninferior for run in arm_runs)
    decision = decide_repair_gate(
        selected_noninferior=loss_noninferior,
        random_estimate=random_comparison.overall_risk.estimate,
        random_ci_low=random_comparison.overall_risk.ci_low,
        wrong_estimate=wrong_comparison.overall_risk.estimate,
        wrong_ci_low=wrong_comparison.overall_risk.ci_low,
    )
    scientific_status: ScientificStatus = (
        "FALSIFIED" if decision == "FALSIFIED" else "INCONCLUSIVE"
    )
    return ProductionRepairResult(
        arm_runs=tuple(arm_runs),
        selected_vs_random=random_comparison,
        selected_vs_wrong=wrong_comparison,
        selection_loss_noninferior=loss_noninferior,
        decision=decision,
        scientific_status=scientific_status,
    )


def decide_repair_gate(
    *,
    selected_noninferior: bool,
    random_estimate: float,
    random_ci_low: float,
    wrong_estimate: float,
    wrong_ci_low: float,
) -> RepairDecision:
    """Apply positive-point, positive-interval, and loss-noninferiority gates."""

    if not isinstance(selected_noninferior, bool):
        raise ValueError("selected_noninferior must be boolean")
    values = tuple(
        float(value)
        for value in (random_estimate, random_ci_low, wrong_estimate, wrong_ci_low)
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("repair gate inputs must be finite")
    if not selected_noninferior or random_estimate <= 0.0 or wrong_estimate <= 0.0:
        return "FALSIFIED"
    if random_ci_low > 0.0 and wrong_ci_low > 0.0:
        return "PASS"
    return "INCONCLUSIVE"


def _calibration_behavior_risk(run: VerifiedProductionRun) -> float:
    records = tuple(
        observation
        for observation in run.all_observations
        if observation.role in {"calibration_p0", "calibration_core"}
    )
    if len(records) != REPAIR_TRAINING_EXAMPLES:
        raise ValueError("repair start selection requires exactly 200 calibration outcomes")
    value = float(statistics.fmean(item.overall_behavior_risk for item in records))
    if not math.isfinite(value):
        raise ValueError("calibration behavior risk is non-finite")
    return value


def _build_stream_specification(
    stream: int,
    selected_plan: RepairPlan,
) -> RepairStreamSpecification:
    draw = random.Random(stream).random()
    random_family = select_random_family(draw)
    wrong_family = wrong_repair_family(selected_plan.family)
    selected = _arm_specification("selected", selected_plan, random_draw=None)
    random_spec = _arm_specification(
        "random",
        _generic_family_plan(random_family),
        random_draw=draw,
    )
    wrong = _arm_specification(
        "wrong",
        _generic_family_plan(wrong_family),
        random_draw=None,
    )
    return RepairStreamSpecification(stream=stream, arms=(selected, random_spec, wrong))


def _generic_family_plan(family: RepairFamily) -> RepairPlan:
    outcomes: Mapping[str | FailureLink, bool | None] = {
        FailureLink.CONTROL: True,
        FailureLink.STATE: True,
        FailureLink.DIRECT: True,
        FailureLink.PROPAGATION: True,
        FailureLink.PARSE: True,
    }
    failed_link = {
        RepairFamily.CONTROL: FailureLink.CONTROL,
        RepairFamily.STATE: FailureLink.STATE,
        RepairFamily.ROUTE: FailureLink.DIRECT,
        RepairFamily.PARSE: FailureLink.PARSE,
    }[family]
    mutable_outcomes = dict(outcomes)
    mutable_outcomes[failed_link] = False
    return build_repair_plan(mutable_outcomes)


def _arm_specification(
    arm: RepairArm,
    plan: RepairPlan,
    *,
    random_draw: float | None,
) -> RepairArmSpecification:
    return RepairArmSpecification(
        arm=arm,
        family=plan.family,
        objective=plan.objective,
        pre_answer_positions=plan.pre_answer_positions,
        propagation_source_positions=plan.propagation_source_positions,
        propagation_target_positions=plan.propagation_target_positions,
        random_draw=random_draw,
    )


def _make_training_request(
    plan: ProductionRepairPlan,
    stream: RepairStreamSpecification,
    specification: RepairArmSpecification,
) -> ProductionRepairTrainingRequest:
    request = object.__new__(ProductionRepairTrainingRequest)
    values: dict[str, Any] = {
        "plan": plan,
        "stream": stream.stream,
        "arm": specification.arm,
        "family": specification.family,
        "objective": specification.objective,
        "pre_answer_positions": specification.pre_answer_positions,
        "propagation_source_positions": specification.propagation_source_positions,
        "propagation_target_positions": specification.propagation_target_positions,
        "start_seed": plan.start_seed,
        "reference_seed": plan.reference_seed,
        "start_prompt": plan.start_prompt,
        "reference_prompt": plan.reference_prompt,
        "training_handles": plan.training_handles,
        "selection_loss_start": plan.selection_loss_start,
        "equivalence_margin": plan.equivalence_margin,
        "updates": REPAIR_UPDATES,
        "learning_rate": REPAIR_LEARNING_RATE,
        "effective_batch_size": REPAIR_BATCH_SIZE,
        "auxiliary_gradient_ratio": REPAIR_AUXILIARY_GRADIENT_RATIO,
        "_request_token": object(),
        "_authority": _REQUEST_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(request, name, value)
    if len(request.training_handles) != REPAIR_TRAINING_EXAMPLES or any(
        handle.role == "fully_heldout" for handle in request.training_handles
    ):
        raise ValueError("repair training request leaked held-out data")
    return request


def _make_evaluation_request(
    training: ProductionRepairTrainingCompletion,
) -> ProductionRepairEvaluationRequest:
    request = object.__new__(ProductionRepairEvaluationRequest)
    values: dict[str, Any] = {
        "training": training,
        "stream": training.request.stream,
        "arm": training.request.arm,
        "final_prompt": training.final_prompt,
        "heldout_handles": training.request.plan.heldout_handles,
        "_evaluation_token": object(),
        "_authority": _EVALUATION_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(request, name, value)
    return request


def _validate_measurements(
    request: ProductionRepairEvaluationRequest,
    measurements: Sequence[RepairHeldoutMeasurement],
) -> tuple[RepairHeldoutMeasurement, ...]:
    if len(measurements) != REPAIR_HELDOUT_EXAMPLES:
        raise ValueError("repair backend must evaluate exactly 200 held-out items")
    by_handle: dict[int, RepairHeldoutMeasurement] = {}
    for measurement in measurements:
        if not isinstance(measurement, RepairHeldoutMeasurement) or (
            measurement._authority is not _MEASUREMENT_AUTHORITY
            or measurement.request is not request
        ):
            raise TypeError("repair backend returned an unbound held-out measurement")
        key = id(measurement.handle)
        if key in by_handle:
            raise ValueError("repair backend duplicated a held-out measurement")
        by_handle[key] = measurement
    expected = {id(handle) for handle in request.heldout_handles}
    if set(by_handle) != expected:
        raise ValueError("repair backend did not cover the exact 200 held-out handles")
    return tuple(by_handle[id(handle)] for handle in request.heldout_handles)


def _summarize_outcomes(
    measurements: Sequence[RepairHeldoutMeasurement],
) -> RepairOutcomeSummary:
    conditional = tuple(
        measurement.conditional_error
        for measurement in measurements
        if measurement.conditional_error is not None
    )
    return RepairOutcomeSummary(
        overall_behavior_risk=float(
            statistics.fmean(measurement.overall_behavior_risk for measurement in measurements)
        ),
        parse_failure_rate=float(
            statistics.fmean(float(measurement.parse_failure) for measurement in measurements)
        ),
        conditional_error=(
            float(statistics.fmean(conditional)) if conditional else None
        ),
        conditional_item_count=len(conditional),
    )


def _compare_arms(
    runs: Sequence[RepairArmRun],
    *,
    control_arm: Literal["random", "wrong"],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> RepairEndpointComparison:
    by_coordinate = {(run.stream, run.arm): run for run in runs}
    streams = tuple(sorted({run.stream for run in runs}))
    overall: list[ClusterObservation] = []
    parse: list[ClusterObservation] = []
    conditional: list[ClusterObservation] = []
    for stream in streams:
        selected = by_coordinate[(stream, "selected")]
        control = by_coordinate[(stream, control_arm)]
        for selected_item, control_item in zip(
            selected.measurements,
            control.measurements,
            strict=True,
        ):
            if selected_item.handle is not control_item.handle:
                raise ValueError("repair arm held-out items are not aligned")
            cluster = str(stream)
            overall.append(
                ClusterObservation(
                    item_id=selected_item.item_id,
                    run_id=cluster,
                    value=(
                        control_item.overall_behavior_risk
                        - selected_item.overall_behavior_risk
                    ),
                )
            )
            parse.append(
                ClusterObservation(
                    item_id=selected_item.item_id,
                    run_id=cluster,
                    value=float(control_item.parse_failure)
                    - float(selected_item.parse_failure),
                )
            )
            if (
                selected_item.conditional_error is not None
                and control_item.conditional_error is not None
            ):
                conditional.append(
                    ClusterObservation(
                        item_id=selected_item.item_id,
                        run_id=cluster,
                        value=(
                            control_item.conditional_error
                            - selected_item.conditional_error
                        ),
                    )
                )
    overall_result = two_way_cluster_bootstrap(
        overall,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    parse_result = two_way_cluster_bootstrap(
        parse,
        samples=bootstrap_samples,
        seed=bootstrap_seed + 100,
    )
    conditional_result: TwoWayClusterBootstrapResult | None
    try:
        conditional_result = two_way_cluster_bootstrap(
            conditional,
            samples=bootstrap_samples,
            seed=bootstrap_seed + 200,
        )
    except ValueError:
        conditional_result = None
    return RepairEndpointComparison(
        control_arm=control_arm,
        overall_risk=overall_result,
        parse_failure=parse_result,
        conditional_error=conditional_result,
    )


def _require_exact_integer(value: int, expected: int, description: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) != expected:
        raise ValueError(f"repair completion must report {description}")


def _unit_interval(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return result


def _immutable_float32(value: Any) -> NDArray[np.float32]:
    array = np.asarray(value)
    if array.dtype != np.float32 or array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("repair prompts must be finite FP32 matrices")
    contiguous = np.ascontiguousarray(array, dtype=np.float32)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.float32).reshape(
        contiguous.shape
    )
