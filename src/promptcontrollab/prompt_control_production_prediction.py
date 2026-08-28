"""Leakage-resistant prediction and acceptance gates for production CF-PED.

Only calibration plus development records may fit predictors or gate cutoffs.
The fully-held-out view is accepted exclusively by the two terminal evaluators.
All item and pair coordinates are allocated before gradients or outcomes are
consumed, and every baseline is frozen rather than selected by performance.
"""

from __future__ import annotations

import math
import statistics
import threading
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_bootstrap import (
    ClusterObservation,
    TwoWayClusterBootstrapResult,
    two_way_cluster_bootstrap,
)
from promptcontrollab.prompt_control_production_analysis import (
    AnalysisItemHandle,
    AnalysisRole,
    ProductionAnalysisPlan,
    RunItemObservation,
    VerifiedProductionRun,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_production_subspace import (
    CrossFittedProductionSubspace,
    validate_cross_fitted_production_subspace,
)

PREDICTOR_FEATURE_NAMES = (
    "within_first_order",
    "outside_first_order",
    "state_norm_start",
    "state_norm_end",
    "prompt_difference_norm",
    "spectral_tail",
)
NORM_ONLY_FEATURE_NAMES = (
    "state_norm_start",
    "state_norm_end",
    "prompt_difference_norm",
)
RIDGE_ALPHA_GRID = tuple(10.0**power for power in range(-4, 5))
RANDOM_SUBSPACE_COUNT = 32
RANDOM_SUBSPACE_SEEDS = tuple(range(4201, 4201 + RANDOM_SUBSPACE_COUNT))
PREDICTION_FOLDS = 5
PREDICTION_REDUCTION_THRESHOLD = 0.10
FALSE_ACCEPT_REDUCTION_THRESHOLD = 0.50
PREDICTION_BOOTSTRAP_SAMPLES = 10_000
PREDICTION_BOOTSTRAP_SEED = 20260828
SCORE_ONLY_DEFINITION = "absolute_paired_token_normalized_loss_difference"
GATE_THRESHOLD_SELECTION = "development_balanced_error_deterministic"
GATE_TIE_BREAK = "score_then_item_pair_lexicographic"
GATE_RECALL_MATCHING = "exact_stable_accept_count"
BOOTSTRAP_DEGENERATE_POLICY = "inconclusive"

PredictionDecision = Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]

_PLAN_AUTHORITY = object()
_SAMPLE_AUTHORITY = object()
_REQUEST_AUTHORITY = object()
_RECEIPT_AUTHORITY = object()
_COLLECTION_AUTHORITY = object()
_OBSERVATION_AUTHORITY = object()
_EVIDENCE_AUTHORITY = object()
_BUNDLE_AUTHORITY = object()
_THRESHOLD_AUTHORITY = object()
_RUN_SET_LIFECYCLES: dict[
    tuple[object, str, str, tuple[int, ...]], _PredictionLifecycle
] = {}
_RUN_SET_LIFECYCLE_LOCK = threading.Lock()


def _immutable_float_array(
    value: Any,
    *,
    name: str,
    dimensions: int,
    dtype: Any = np.float64,
) -> NDArray[Any]:
    array = np.asarray(value)
    if array.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must use a floating dtype")
    converted = np.ascontiguousarray(array, dtype=dtype)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain only finite values")
    return np.frombuffer(converted.tobytes(order="C"), dtype=converted.dtype).reshape(
        converted.shape
    )


@dataclass(slots=True)
class _PredictionLifecycle:
    gradients_collected: bool = False
    evidence_joined: bool = False
    terminal_evaluated: bool = False


@dataclass(frozen=True, slots=True, init=False)
class PredictionSampleHandle:
    """A safe pair/item coordinate that exposes no comparison outcome."""

    pair_id: str
    item_handle: AnalysisItemHandle
    reference_seed: int
    comparison_seed: int
    state_shape: tuple[int, int]
    _plan_token: object = field(repr=False, compare=False)
    _sample_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("prediction sample handles must be predeclared")

    @property
    def item_id(self) -> str:
        return self.item_handle.item_id

    @property
    def role(self) -> AnalysisRole:
        return self.item_handle.role


@dataclass(frozen=True, slots=True, init=False)
class _BoundPredictionSample:
    handle: PredictionSampleHandle
    reference_prompt: NDArray[Any]
    reference_observation: RunItemObservation
    comparison_observation: RunItemObservation
    prompt_difference_norm: float


@dataclass(frozen=True, slots=True, init=False)
class ProductionPredictionPlan:
    """Exact three-pair design with a one-shot gradient capability."""

    analysis_plan: ProductionAnalysisPlan
    pair_ids: tuple[str, ...]
    sample_handles: tuple[PredictionSampleHandle, ...]
    _bound_samples: tuple[_BoundPredictionSample, ...] = field(repr=False, compare=False)
    _lifecycle: _PredictionLifecycle = field(repr=False, compare=False)
    _plan_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("production prediction plans must be built from verified runs")

    @property
    def selection_sample_handles(self) -> tuple[PredictionSampleHandle, ...]:
        return tuple(sample for sample in self.sample_handles if sample.role != "fully_heldout")

    @property
    def development_sample_handles(self) -> tuple[PredictionSampleHandle, ...]:
        return tuple(sample for sample in self.sample_handles if sample.role == "development")

    @property
    def heldout_sample_count(self) -> int:
        return sum(sample.role == "fully_heldout" for sample in self.sample_handles)


def build_production_prediction_plan(
    analysis_plan: ProductionAnalysisPlan,
    runs: Sequence[VerifiedProductionRun],
) -> ProductionPredictionPlan:
    """Recompute eligibility and bind the first three lexicographic real pairs."""

    if not isinstance(analysis_plan, ProductionAnalysisPlan):
        raise TypeError("prediction plan requires a ProductionAnalysisPlan")
    records = tuple(runs)
    selection = select_production_run_pairs(analysis_plan, records)
    if len(selection.full_pairs) != 3:
        raise ValueError("prediction requires three eligible lexicographic run pairs")
    run_set_key = (
        analysis_plan._plan_token,
        selection.full_pairs[0].model_id,
        selection.full_pairs[0].task,
        tuple(sorted(run.seed for run in records)),
    )
    with _RUN_SET_LIFECYCLE_LOCK:
        if run_set_key in _RUN_SET_LIFECYCLES:
            raise RuntimeError(
                "a prediction capability already exists for this verified production run set"
            )
        lifecycle = _PredictionLifecycle()
        _RUN_SET_LIFECYCLES[run_set_key] = lifecycle
    by_seed = {run.seed: run for run in records}
    plan_token = object()
    samples: list[PredictionSampleHandle] = []
    bound_samples: list[_BoundPredictionSample] = []
    pair_ids: list[str] = []
    for pair in selection.full_pairs:
        left = by_seed[pair.left_seed]
        right = by_seed[pair.right_seed]
        pair_ids.append(pair.pair_id)
        prompt_delta = np.asarray(right.prompt, dtype=np.float64) - np.asarray(
            left.prompt,
            dtype=np.float64,
        )
        prompt_difference_norm = float(np.linalg.norm(prompt_delta))
        if not math.isfinite(prompt_difference_norm):
            raise ValueError("pair prompt difference norm is non-finite")
        for item_index, item_handle in enumerate(analysis_plan.handles):
            left_observation = left.all_observations[item_index]
            right_observation = right.all_observations[item_index]
            if (
                left_observation.handle is not item_handle
                or right_observation.handle is not item_handle
                or left_observation.final_readout_states.shape
                != right_observation.final_readout_states.shape
            ):
                raise ValueError("run observations are not aligned to the analysis plan")
            sample = object.__new__(PredictionSampleHandle)
            values: dict[str, Any] = {
                "pair_id": pair.pair_id,
                "item_handle": item_handle,
                "reference_seed": pair.left_seed,
                "comparison_seed": pair.right_seed,
                "state_shape": tuple(
                    int(value) for value in left_observation.final_readout_states.shape
                ),
                "_plan_token": plan_token,
                "_sample_token": object(),
                "_authority": _SAMPLE_AUTHORITY,
            }
            for name, value in values.items():
                object.__setattr__(sample, name, value)
            bound = object.__new__(_BoundPredictionSample)
            for name, value in {
                "handle": sample,
                "reference_prompt": left.prompt,
                "reference_observation": left_observation,
                "comparison_observation": right_observation,
                "prompt_difference_norm": prompt_difference_norm,
            }.items():
                object.__setattr__(bound, name, value)
            samples.append(sample)
            bound_samples.append(bound)
    plan = object.__new__(ProductionPredictionPlan)
    values = {
        "analysis_plan": analysis_plan,
        "pair_ids": tuple(pair_ids),
        "sample_handles": tuple(samples),
        "_bound_samples": tuple(bound_samples),
        "_lifecycle": lifecycle,
        "_plan_token": plan_token,
        "_authority": _PLAN_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(plan, name, value)
    if len(plan.selection_sample_handles) != 900:
        raise ValueError("prediction selection design must contain 3 x 300 samples")
    if len(plan.development_sample_handles) != 300:
        raise ValueError("prediction development design must contain 3 x 100 samples")
    if plan.heldout_sample_count != 600:
        raise ValueError("prediction heldout design must contain 3 x 200 samples")
    return plan


@dataclass(frozen=True, slots=True, init=False)
class GradientExecutionRequest:
    """Safe capability passed to the gradient executor before outcome joining."""

    pair_id: str
    item_handle: AnalysisItemHandle
    reference_seed: int
    reference_prompt: NDArray[Any]
    reference_states: NDArray[Any]
    _request_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("gradient requests must be allocated by a prediction plan")


@dataclass(frozen=True, slots=True, init=False)
class PredictionGradientReceipt:
    """Unique private-authority receipt for one reference-only gradient."""

    sample_handle: PredictionSampleHandle
    reference_gradients: NDArray[Any]
    _request_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("gradient receipts must be collected by the prediction executor")


@dataclass(frozen=True, slots=True, init=False)
class PredictionGradientCollection:
    receipts: tuple[PredictionGradientReceipt, ...]
    _plan_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("gradient collections must use the one-shot collector")


def collect_prediction_gradient_receipts(
    plan: ProductionPredictionPlan,
    gradient_executor: Callable[[GradientExecutionRequest], Any],
) -> PredictionGradientCollection:
    """Execute the exact reference-only gradient panel once, before joining outcomes."""

    _validate_prediction_plan(plan)
    if not callable(gradient_executor):
        raise TypeError("gradient_executor must be callable")
    if plan._lifecycle.gradients_collected:
        raise RuntimeError("prediction gradients have already been collected for this plan")
    plan._lifecycle.gradients_collected = True
    receipts: list[PredictionGradientReceipt] = []
    for bound in plan._bound_samples:
        request_token = object()
        request = object.__new__(GradientExecutionRequest)
        for name, value in {
            "pair_id": bound.handle.pair_id,
            "item_handle": bound.handle.item_handle,
            "reference_seed": bound.handle.reference_seed,
            "reference_prompt": _immutable_float_array(
                bound.reference_prompt,
                name="reference_prompt",
                dimensions=2,
                dtype=np.float32,
            ),
            "reference_states": _immutable_float_array(
                bound.reference_observation.final_readout_states,
                name="reference_states",
                dimensions=2,
                dtype=np.float32,
            ),
            "_request_token": request_token,
            "_authority": _REQUEST_AUTHORITY,
        }.items():
            object.__setattr__(request, name, value)
        raw_gradient = np.asarray(gradient_executor(request))
        if raw_gradient.dtype != np.float32:
            raise ValueError("prediction reference_gradients must use float32")
        gradient = _immutable_float_array(
            raw_gradient,
            name="reference_gradients",
            dimensions=2,
            dtype=np.float32,
        )
        if gradient.shape != bound.handle.state_shape:
            raise ValueError("reference gradient must match the declared [Q,H] state shape")
        receipt = object.__new__(PredictionGradientReceipt)
        for name, value in {
            "sample_handle": bound.handle,
            "reference_gradients": gradient,
            "_request_token": request_token,
            "_authority": _RECEIPT_AUTHORITY,
        }.items():
            object.__setattr__(receipt, name, value)
        receipts.append(receipt)
    collection = object.__new__(PredictionGradientCollection)
    for name, value in {
        "receipts": tuple(receipts),
        "_plan_token": plan._plan_token,
        "_authority": _COLLECTION_AUTHORITY,
    }.items():
        object.__setattr__(collection, name, value)
    return collection


@dataclass(frozen=True, slots=True, init=False)
class PredictionObservation:
    """Outcome-bound evidence created only after all gradients are sealed."""

    sample_handle: PredictionSampleHandle
    reference_gradients: NDArray[Any]
    start_states: NDArray[Any]
    end_states: NDArray[Any]
    prompt_difference_norm: float
    target_behavior_instability: float
    score_only: float
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("prediction observations must use the outcome join")

    @property
    def pair_id(self) -> str:
        return self.sample_handle.pair_id

    @property
    def item_id(self) -> str:
        return self.sample_handle.item_id

    @property
    def role(self) -> AnalysisRole:
        return self.sample_handle.role


@dataclass(frozen=True, slots=True, init=False)
class ProductionPredictionEvidence:
    """Joined evidence with heldout outcomes available only to one terminal call."""

    prediction_plan: ProductionPredictionPlan
    selection_observations: tuple[PredictionObservation, ...]
    development_observations: tuple[PredictionObservation, ...]
    _heldout_observations: tuple[PredictionObservation, ...] = field(
        repr=False,
        compare=False,
    )
    _evidence_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("prediction evidence must use the sealed outcome join")


def join_prediction_evidence(
    plan: ProductionPredictionPlan,
    collection: PredictionGradientCollection,
) -> ProductionPredictionEvidence:
    """Join sealed gradients to outcomes once, after gradient execution is complete."""

    _validate_prediction_plan(plan)
    if not plan._lifecycle.gradients_collected:
        raise RuntimeError("prediction gradients must be collected before outcomes are joined")
    if plan._lifecycle.evidence_joined:
        raise RuntimeError("prediction outcomes have already been joined for this plan")
    plan._lifecycle.evidence_joined = True
    if (
        not isinstance(collection, PredictionGradientCollection)
        or collection._authority is not _COLLECTION_AUTHORITY
        or collection._plan_token is not plan._plan_token
    ):
        raise ValueError("gradient collection is not bound to the selected prediction plan")
    receipts = collection.receipts
    if len(receipts) != len(plan.sample_handles):
        raise ValueError("gradient collection must cover the exact prediction sample set")
    receipt_by_token: dict[object, PredictionGradientReceipt] = {}
    for receipt in receipts:
        if (
            not isinstance(receipt, PredictionGradientReceipt)
            or receipt._authority is not _RECEIPT_AUTHORITY
            or receipt.sample_handle._plan_token is not plan._plan_token
            or receipt.sample_handle._sample_token in receipt_by_token
        ):
            raise ValueError("gradient collection contains invalid or duplicate receipts")
        receipt_by_token[receipt.sample_handle._sample_token] = receipt
    expected_tokens = {sample._sample_token for sample in plan.sample_handles}
    if set(receipt_by_token) != expected_tokens:
        raise ValueError("gradient collection does not match the exact prediction sample set")

    observations: list[PredictionObservation] = []
    for bound in plan._bound_samples:
        receipt = receipt_by_token[bound.handle._sample_token]
        start = bound.reference_observation.final_readout_states
        end = bound.comparison_observation.final_readout_states
        if receipt.reference_gradients.shape != start.shape or end.shape != start.shape:
            raise ValueError("prediction states and gradients must share [Q,H] shape")
        target = abs(
            bound.comparison_observation.overall_behavior_risk
            - bound.reference_observation.overall_behavior_risk
        )
        score_only = abs(
            bound.comparison_observation.token_normalized_loss
            - bound.reference_observation.token_normalized_loss
        )
        if not math.isfinite(target) or not math.isfinite(score_only):
            raise ValueError("prediction target and score-only value must be finite")
        observation = object.__new__(PredictionObservation)
        for name, value in {
            "sample_handle": bound.handle,
            "reference_gradients": receipt.reference_gradients,
            "start_states": start,
            "end_states": end,
            "prompt_difference_norm": bound.prompt_difference_norm,
            "target_behavior_instability": float(target),
            "score_only": float(score_only),
            "_authority": _OBSERVATION_AUTHORITY,
        }.items():
            object.__setattr__(observation, name, value)
        observations.append(observation)
    evidence = object.__new__(ProductionPredictionEvidence)
    for name, value in {
        "prediction_plan": plan,
        "selection_observations": tuple(
            record for record in observations if record.role != "fully_heldout"
        ),
        "development_observations": tuple(
            record for record in observations if record.role == "development"
        ),
        "_heldout_observations": tuple(
            record for record in observations if record.role == "fully_heldout"
        ),
        "_evidence_token": object(),
        "_authority": _EVIDENCE_AUTHORITY,
    }.items():
        object.__setattr__(evidence, name, value)
    if (
        len(evidence.selection_observations) != 900
        or len(evidence.development_observations) != 300
        or len(evidence._heldout_observations) != 600
    ):
        raise ValueError("joined prediction evidence role counts are invalid")
    return evidence


@dataclass(frozen=True, slots=True, init=False)
class _FeatureRow:
    observation: PredictionObservation
    within_first_order: float
    outside_first_order: float
    state_norm_start: float
    state_norm_end: float
    prompt_difference_norm: float
    spectral_tail: float

    def value(self, name: str) -> float:
        return float(getattr(self, name))


@dataclass(frozen=True, slots=True)
class RidgeSelectionCandidate:
    alpha: float
    mean_absolute_error: float
    standard_error: float


def select_one_se_ridge_candidate(
    candidates: Sequence[RidgeSelectionCandidate],
) -> RidgeSelectionCandidate:
    """Select the strongest regularization within the best model's one-SE band."""

    records = tuple(candidates)
    if not records:
        raise ValueError("one-SE Ridge selection requires at least one candidate")
    if len({candidate.alpha for candidate in records}) != len(records):
        raise ValueError("one-SE Ridge candidates must have unique alphas")
    if any(
        not math.isfinite(candidate.alpha)
        or candidate.alpha <= 0.0
        or not math.isfinite(candidate.mean_absolute_error)
        or candidate.mean_absolute_error < 0.0
        or not math.isfinite(candidate.standard_error)
        or candidate.standard_error < 0.0
        for candidate in records
    ):
        raise ValueError("one-SE Ridge candidates must be finite and valid")
    best = min(records, key=lambda candidate: (candidate.mean_absolute_error, -candidate.alpha))
    threshold = best.mean_absolute_error + best.standard_error
    eligible = [
        candidate for candidate in records if candidate.mean_absolute_error <= threshold
    ]
    return max(eligible, key=lambda candidate: candidate.alpha)


@dataclass(frozen=True, slots=True)
class ProductionRidgeModel:
    feature_names: tuple[str, ...]
    alpha: float
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float


@dataclass(frozen=True, slots=True, init=False)
class ProductionPredictorBundle:
    """Selection-only fitted models and all 32 frozen random baselines."""

    prediction_plan: ProductionPredictionPlan
    primary_model: ProductionRidgeModel
    norm_only_model: ProductionRidgeModel
    random_models: tuple[ProductionRidgeModel, ...]
    primary_projector: NDArray[Any]
    primary_tail_energy: float
    random_projectors: tuple[NDArray[Any], ...]
    random_tail_energies: tuple[float, ...]
    primary_candidates: tuple[RidgeSelectionCandidate, ...]
    norm_candidates: tuple[RidgeSelectionCandidate, ...]
    random_candidates: tuple[tuple[RidgeSelectionCandidate, ...], ...]
    training_sample_count: int
    cross_validation_folds: int
    _evidence_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("predictor bundles must be fitted from selection evidence")


def fit_production_predictors(
    prediction_plan: ProductionPredictionPlan,
    subspace: CrossFittedProductionSubspace,
    evidence: ProductionPredictionEvidence,
) -> ProductionPredictorBundle:
    """Fit primary, norm-only, and every random baseline without heldout access."""

    _validate_prediction_plan(prediction_plan)
    _validate_prediction_evidence(evidence, prediction_plan)
    records = evidence.selection_observations
    projector, second_moment, rank, tail_energy = _validated_subspace(
        subspace,
        prediction_plan.analysis_plan,
        records,
    )
    primary_rows = _feature_rows(records, projector, tail_energy)
    primary_model, primary_candidates = _cross_validated_ridge(
        primary_rows,
        PREDICTOR_FEATURE_NAMES,
    )
    norm_model, norm_candidates = _cross_validated_ridge(
        primary_rows,
        NORM_ONLY_FEATURE_NAMES,
    )
    random_projectors: list[NDArray[Any]] = []
    random_tails: list[float] = []
    random_models: list[ProductionRidgeModel] = []
    random_candidates: list[tuple[RidgeSelectionCandidate, ...]] = []
    for seed in RANDOM_SUBSPACE_SEEDS:
        random_projector = _random_projector(projector.shape[0], rank, seed)
        random_tail = _projector_tail_energy(second_moment, random_projector)
        rows = _feature_rows(records, random_projector, random_tail)
        model, candidates = _cross_validated_ridge(rows, PREDICTOR_FEATURE_NAMES)
        random_projectors.append(
            _immutable_float_array(
                random_projector,
                name="random_projector",
                dimensions=2,
            )
        )
        random_tails.append(random_tail)
        random_models.append(model)
        random_candidates.append(candidates)
    bundle = object.__new__(ProductionPredictorBundle)
    values: dict[str, Any] = {
        "prediction_plan": prediction_plan,
        "primary_model": primary_model,
        "norm_only_model": norm_model,
        "random_models": tuple(random_models),
        "primary_projector": _immutable_float_array(
            projector,
            name="primary_projector",
            dimensions=2,
        ),
        "primary_tail_energy": tail_energy,
        "random_projectors": tuple(random_projectors),
        "random_tail_energies": tuple(random_tails),
        "primary_candidates": primary_candidates,
        "norm_candidates": norm_candidates,
        "random_candidates": tuple(random_candidates),
        "training_sample_count": len(records),
        "cross_validation_folds": PREDICTION_FOLDS,
        "_evidence_token": evidence._evidence_token,
        "_authority": _BUNDLE_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(bundle, name, value)
    return bundle


@dataclass(frozen=True, slots=True)
class HeldoutPredictionRow:
    item_id: str
    pair_id: str
    target: float
    primary_prediction: float
    norm_prediction: float
    random_prediction: float
    random_predictions: tuple[float, ...]
    primary_error: float
    norm_error: float
    random_error: float


@dataclass(frozen=True, slots=True)
class HeldoutPredictionResult:
    decision: PredictionDecision
    sample_count: int
    item_count: int
    pair_count: int
    primary_mae: float
    norm_mae: float
    random_mae: float
    norm_reduction_fraction: float | None
    random_reduction_fraction: float | None
    norm_improvement: TwoWayClusterBootstrapResult | None
    random_improvement: TwoWayClusterBootstrapResult | None
    bootstrap_status: Literal["complete", "inconclusive"]
    bootstrap_reason: str | None
    random_baseline_aggregation: Literal["per_item_median_of_32"]
    rows: tuple[HeldoutPredictionRow, ...]


def _evaluate_heldout_prediction(
    bundle: ProductionPredictorBundle,
    records: Sequence[PredictionObservation],
) -> HeldoutPredictionResult:
    """Evaluate the exact 3 x 200 heldout panel inside the terminal capability."""

    _validate_bundle(bundle)
    primary_rows = _feature_rows(
        records,
        bundle.primary_projector,
        bundle.primary_tail_energy,
    )
    primary_predictions = _predict(bundle.primary_model, primary_rows)
    norm_predictions = _predict(bundle.norm_only_model, primary_rows)
    random_columns: list[tuple[float, ...]] = []
    for model, projector, tail in zip(
        bundle.random_models,
        bundle.random_projectors,
        bundle.random_tail_energies,
        strict=True,
    ):
        random_columns.append(_predict(model, _feature_rows(records, projector, tail)))
    rows: list[HeldoutPredictionRow] = []
    for index, observation in enumerate(records):
        target = observation.target_behavior_instability
        random_predictions = tuple(column[index] for column in random_columns)
        random_prediction = float(statistics.median(random_predictions))
        primary_prediction = primary_predictions[index]
        norm_prediction = norm_predictions[index]
        rows.append(
            HeldoutPredictionRow(
                item_id=observation.item_id,
                pair_id=observation.pair_id,
                target=target,
                primary_prediction=primary_prediction,
                norm_prediction=norm_prediction,
                random_prediction=random_prediction,
                random_predictions=random_predictions,
                primary_error=abs(primary_prediction - target),
                norm_error=abs(norm_prediction - target),
                random_error=abs(random_prediction - target),
            )
        )
    primary_mae = statistics.fmean(row.primary_error for row in rows)
    norm_mae = statistics.fmean(row.norm_error for row in rows)
    random_mae = statistics.fmean(row.random_error for row in rows)
    norm_reduction = None if norm_mae == 0.0 else 1.0 - primary_mae / norm_mae
    random_reduction = None if random_mae == 0.0 else 1.0 - primary_mae / random_mae
    sample_count = PREDICTION_BOOTSTRAP_SAMPLES
    seed = PREDICTION_BOOTSTRAP_SEED
    bootstrap_status: Literal["complete", "inconclusive"]
    bootstrap_reason: str | None
    try:
        norm_improvement = two_way_cluster_bootstrap(
            [
                ClusterObservation(
                    item_id=row.item_id,
                    run_id=row.pair_id,
                    value=row.norm_error - row.primary_error,
                )
                for row in rows
            ],
            samples=sample_count,
            seed=seed,
        )
        random_improvement = two_way_cluster_bootstrap(
            [
                ClusterObservation(
                    item_id=row.item_id,
                    run_id=row.pair_id,
                    value=row.random_error - row.primary_error,
                )
                for row in rows
            ],
            samples=sample_count,
            seed=seed + 1,
        )
    except ValueError as exc:
        if (
            BOOTSTRAP_DEGENERATE_POLICY != "inconclusive"
            or "too few successful two-way bootstrap draws" not in str(exc)
        ):
            raise
        norm_improvement = None
        random_improvement = None
        bootstrap_status = "inconclusive"
        bootstrap_reason = "insufficient_successful_two_way_bootstrap_draws"
    else:
        bootstrap_status = "complete"
        bootstrap_reason = None
    if (
        norm_reduction is None
        or random_reduction is None
        or norm_improvement is None
        or random_improvement is None
    ):
        decision: PredictionDecision = "INCONCLUSIVE"
    elif (
        norm_reduction < PREDICTION_REDUCTION_THRESHOLD
        or random_reduction < PREDICTION_REDUCTION_THRESHOLD
        or norm_improvement.ci_high <= 0.0
        or random_improvement.ci_high <= 0.0
    ):
        decision = "FALSIFIED"
    elif (
        norm_reduction >= PREDICTION_REDUCTION_THRESHOLD
        and random_reduction >= PREDICTION_REDUCTION_THRESHOLD
        and norm_improvement.ci_low > 0.0
        and random_improvement.ci_low > 0.0
    ):
        decision = "PASS"
    else:
        decision = "INCONCLUSIVE"
    return HeldoutPredictionResult(
        decision=decision,
        sample_count=len(rows),
        item_count=len({row.item_id for row in rows}),
        pair_count=len({row.pair_id for row in rows}),
        primary_mae=primary_mae,
        norm_mae=norm_mae,
        random_mae=random_mae,
        norm_reduction_fraction=norm_reduction,
        random_reduction_fraction=random_reduction,
        norm_improvement=norm_improvement,
        random_improvement=random_improvement,
        bootstrap_status=bootstrap_status,
        bootstrap_reason=bootstrap_reason,
        random_baseline_aggregation="per_item_median_of_32",
        rows=tuple(rows),
    )


@dataclass(frozen=True, slots=True)
class ScoreCutoff:
    boundary_score: float | None
    boundary_tie_fraction: float
    development_accepted_count: int


@dataclass(frozen=True, slots=True, init=False)
class MatchedRecallThresholds:
    pcl: ScoreCutoff
    score_only: ScoreCutoff
    pcl_true_accept_recall: float
    score_true_accept_recall: float
    development_item_count: int
    development_pair_count: int
    _bundle_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("gate thresholds must be calibrated on development evidence")


def calibrate_matched_recall_gate(
    bundle: ProductionPredictorBundle,
    evidence: ProductionPredictionEvidence,
) -> MatchedRecallThresholds:
    """Choose deterministic development cutoffs with identical true-accept recall."""

    _validate_bundle(bundle)
    _validate_prediction_evidence(evidence, bundle.prediction_plan)
    if bundle._evidence_token is not evidence._evidence_token:
        raise ValueError("development evidence is not bound to the fitted predictor bundle")
    records = evidence.development_observations
    rows = _feature_rows(records, bundle.primary_projector, bundle.primary_tail_energy)
    pcl_scores = _predict(bundle.primary_model, rows)
    score_values = tuple(record.score_only for record in records)
    stable = tuple(record.target_behavior_instability == 0.0 for record in records)
    keys = tuple((record.item_id, record.pair_id) for record in records)
    if not any(stable) or all(stable):
        raise ValueError("development gate calibration requires true accepts and false accepts")
    pcl_cutoff, stable_accepts = _balanced_cutoff(pcl_scores, stable, keys)
    score_cutoff = _matched_stable_cutoff(score_values, stable, keys, stable_accepts)
    total_stable = sum(stable)
    recall = stable_accepts / total_stable
    result = object.__new__(MatchedRecallThresholds)
    for name, value in {
        "pcl": pcl_cutoff,
        "score_only": score_cutoff,
        "pcl_true_accept_recall": recall,
        "score_true_accept_recall": recall,
        "development_item_count": len({record.item_id for record in records}),
        "development_pair_count": len({record.pair_id for record in records}),
        "_bundle_token": bundle,
        "_authority": _THRESHOLD_AUTHORITY,
    }.items():
        object.__setattr__(result, name, value)
    return result


@dataclass(frozen=True, slots=True)
class FalseAcceptGateResult:
    decision: PredictionDecision
    item_count: int
    pair_count: int
    pcl_true_accept_recall: float
    score_true_accept_recall: float
    pcl_false_accept_rate: float
    score_false_accept_rate: float
    reduction_fraction: float | None


def _evaluate_false_accept_gate(
    bundle: ProductionPredictorBundle,
    thresholds: MatchedRecallThresholds,
    records: Sequence[PredictionObservation],
) -> FalseAcceptGateResult:
    """Apply development-frozen cutoffs inside the terminal capability."""

    _validate_bundle(bundle)
    if (
        not isinstance(thresholds, MatchedRecallThresholds)
        or thresholds._authority is not _THRESHOLD_AUTHORITY
        or thresholds._bundle_token is not bundle
    ):
        raise ValueError("heldout gate requires thresholds calibrated for this bundle")
    rows = _feature_rows(records, bundle.primary_projector, bundle.primary_tail_energy)
    pcl_scores = _predict(bundle.primary_model, rows)
    score_values = tuple(record.score_only for record in records)
    keys = tuple((record.item_id, record.pair_id) for record in records)
    pcl_accepts = _apply_cutoff(pcl_scores, keys, thresholds.pcl)
    score_accepts = _apply_cutoff(score_values, keys, thresholds.score_only)
    stable = tuple(record.target_behavior_instability == 0.0 for record in records)
    stable_count = sum(stable)
    unstable_count = len(stable) - stable_count
    if stable_count == 0 or unstable_count == 0:
        raise ValueError("heldout gate requires true accepts and false accepts")
    pcl_recall = sum(a and s for a, s in zip(pcl_accepts, stable, strict=True)) / stable_count
    score_recall = sum(a and s for a, s in zip(score_accepts, stable, strict=True)) / stable_count
    pcl_far = sum(a and not s for a, s in zip(pcl_accepts, stable, strict=True)) / unstable_count
    score_far = (
        sum(a and not s for a, s in zip(score_accepts, stable, strict=True)) / unstable_count
    )
    if score_far == 0.0:
        reduction = None
        decision: PredictionDecision = "INCONCLUSIVE"
    else:
        reduction = 1.0 - pcl_far / score_far
        decision = "PASS" if reduction >= FALSE_ACCEPT_REDUCTION_THRESHOLD else "FALSIFIED"
    return FalseAcceptGateResult(
        decision=decision,
        item_count=len({record.item_id for record in records}),
        pair_count=len({record.pair_id for record in records}),
        pcl_true_accept_recall=pcl_recall,
        score_true_accept_recall=score_recall,
        pcl_false_accept_rate=pcl_far,
        score_false_accept_rate=score_far,
        reduction_fraction=reduction,
    )


@dataclass(frozen=True, slots=True)
class ProductionTerminalEvaluation:
    """The only public outcome of consuming fully-held-out prediction evidence."""

    prediction: HeldoutPredictionResult
    false_accept_gate: FalseAcceptGateResult


def evaluate_production_prediction_terminal(
    bundle: ProductionPredictorBundle,
    thresholds: MatchedRecallThresholds,
    evidence: ProductionPredictionEvidence,
) -> ProductionTerminalEvaluation:
    """Consume heldout outcomes exactly once for both frozen terminal analyses."""

    _validate_bundle(bundle)
    _validate_prediction_evidence(evidence, bundle.prediction_plan)
    if bundle._evidence_token is not evidence._evidence_token:
        raise ValueError("heldout evidence is not bound to the fitted predictor bundle")
    if (
        not isinstance(thresholds, MatchedRecallThresholds)
        or thresholds._authority is not _THRESHOLD_AUTHORITY
        or thresholds._bundle_token is not bundle
    ):
        raise ValueError("heldout gate requires thresholds calibrated for this bundle")
    lifecycle = bundle.prediction_plan._lifecycle
    if lifecycle.terminal_evaluated:
        raise RuntimeError("fully-held-out prediction evidence has already been consumed")
    lifecycle.terminal_evaluated = True
    records = evidence._heldout_observations
    return ProductionTerminalEvaluation(
        prediction=_evaluate_heldout_prediction(bundle, records),
        false_accept_gate=_evaluate_false_accept_gate(bundle, thresholds, records),
    )


def _validate_prediction_plan(plan: ProductionPredictionPlan) -> None:
    if not isinstance(plan, ProductionPredictionPlan) or plan._authority is not _PLAN_AUTHORITY:
        raise ValueError("invalid production prediction plan")


def _validate_bundle(bundle: ProductionPredictorBundle) -> None:
    if (
        not isinstance(bundle, ProductionPredictorBundle)
        or bundle._authority is not _BUNDLE_AUTHORITY
    ):
        raise ValueError("invalid production predictor bundle")


def _validate_prediction_evidence(
    evidence: ProductionPredictionEvidence,
    plan: ProductionPredictionPlan,
) -> None:
    if (
        not isinstance(evidence, ProductionPredictionEvidence)
        or evidence._authority is not _EVIDENCE_AUTHORITY
        or evidence.prediction_plan is not plan
        or not plan._lifecycle.evidence_joined
    ):
        raise ValueError("prediction evidence is not bound to the selected plan")
    all_records = (
        *evidence.selection_observations,
        *evidence._heldout_observations,
    )
    if len(all_records) != len(plan.sample_handles):
        raise ValueError("prediction evidence does not cover the exact sample set")
    expected_tokens = {sample._sample_token for sample in plan.sample_handles}
    actual_tokens = {record.sample_handle._sample_token for record in all_records}
    if actual_tokens != expected_tokens or len(actual_tokens) != len(all_records):
        raise ValueError("prediction evidence sample binding is invalid")
    if any(
        not isinstance(record, PredictionObservation)
        or record._authority is not _OBSERVATION_AUTHORITY
        or record.sample_handle._plan_token is not plan._plan_token
        for record in all_records
    ):
        raise ValueError("prediction evidence contains unauthorized observations")


def _validated_subspace(
    subspace: CrossFittedProductionSubspace,
    analysis_plan: ProductionAnalysisPlan,
    records: Sequence[PredictionObservation],
) -> tuple[NDArray[Any], NDArray[Any], int, float]:
    validate_cross_fitted_production_subspace(subspace, analysis_plan)
    hidden = int(records[0].reference_gradients.shape[1])
    if subspace.state_dimension != hidden or not 1 <= subspace.rank <= hidden:
        raise ValueError("subspace rank or hidden dimension is inconsistent")
    projector = np.asarray(subspace.projector, dtype=np.float64)
    moment = np.asarray(subspace.second_moment, dtype=np.float64)
    if projector.shape != (hidden, hidden) or moment.shape != (hidden, hidden):
        raise ValueError("subspace matrices must match the prediction hidden dimension")
    if not np.isfinite(projector).all() or not np.isfinite(moment).all():
        raise ValueError("subspace matrices must be finite")
    if not np.allclose(projector, projector.T, rtol=1e-7, atol=1e-9) or not np.allclose(
        projector @ projector,
        projector,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("subspace projector must be symmetric and idempotent")
    tail = _projector_tail_energy(moment, projector)
    if not math.isclose(tail, float(subspace.tail_energy), rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError("subspace tail energy is inconsistent with its second moment")
    return projector, moment, int(subspace.rank), tail


def _feature_rows(
    observations: Sequence[PredictionObservation],
    projector: NDArray[Any],
    spectral_tail: float,
) -> tuple[_FeatureRow, ...]:
    rows: list[_FeatureRow] = []
    for observation in observations:
        start = np.asarray(observation.start_states, dtype=np.float64)
        end = np.asarray(observation.end_states, dtype=np.float64)
        delta = end - start
        within_delta = delta @ projector
        outside_delta = delta - within_delta
        gradient = np.asarray(observation.reference_gradients, dtype=np.float64)
        values = (
            float(np.sum(gradient * within_delta)),
            float(np.sum(gradient * outside_delta)),
            float(np.linalg.norm(start) / math.sqrt(start.shape[0])),
            float(np.linalg.norm(end) / math.sqrt(end.shape[0])),
            observation.prompt_difference_norm,
            float(spectral_tail),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("prediction features must remain finite")
        row = object.__new__(_FeatureRow)
        for name, value in zip(PREDICTOR_FEATURE_NAMES, values, strict=True):
            object.__setattr__(row, name, value)
        object.__setattr__(row, "observation", observation)
        rows.append(row)
    return tuple(rows)


def _cross_validated_ridge(
    rows: Sequence[_FeatureRow],
    feature_names: tuple[str, ...],
) -> tuple[ProductionRidgeModel, tuple[RidgeSelectionCandidate, ...]]:
    if len(rows) < PREDICTION_FOLDS:
        raise ValueError("production Ridge needs at least five rows")
    candidates: list[RidgeSelectionCandidate] = []
    for alpha in RIDGE_ALPHA_GRID:
        item_errors: dict[str, list[float]] = defaultdict(list)
        for fold_index in range(PREDICTION_FOLDS):
            training = tuple(
                row
                for row in rows
                if row.observation.sample_handle.item_handle.ordinal % PREDICTION_FOLDS
                != fold_index
            )
            validation = tuple(
                row
                for row in rows
                if row.observation.sample_handle.item_handle.ordinal % PREDICTION_FOLDS
                == fold_index
            )
            if not training or not validation:
                raise ValueError("every item-grouped prediction fold must be non-empty")
            model = _fit_ridge(training, feature_names, alpha)
            predictions = _predict(model, validation)
            for row, prediction in zip(validation, predictions, strict=True):
                item_errors[row.observation.item_id].append(
                    abs(prediction - row.observation.target_behavior_instability)
                )
        per_item = tuple(statistics.fmean(values) for values in item_errors.values())
        mean_error = statistics.fmean(per_item)
        standard_error = (
            statistics.stdev(per_item) / math.sqrt(len(per_item)) if len(per_item) > 1 else 0.0
        )
        candidates.append(
            RidgeSelectionCandidate(
                alpha=alpha,
                mean_absolute_error=mean_error,
                standard_error=standard_error,
            )
        )
    selected = select_one_se_ridge_candidate(candidates)
    return _fit_ridge(rows, feature_names, selected.alpha), tuple(candidates)


def _fit_ridge(
    rows: Sequence[_FeatureRow],
    feature_names: tuple[str, ...],
    alpha: float,
) -> ProductionRidgeModel:
    matrix = _feature_matrix(rows, feature_names)
    targets = np.asarray(
        [row.observation.target_behavior_instability for row in rows],
        dtype=np.float64,
    )
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales = np.where(scales > 0.0, scales, 1.0)
    standardized = (matrix - means) / scales
    intercept = float(targets.mean())
    centered = targets - intercept
    system = standardized.T @ standardized + alpha * np.eye(standardized.shape[1])
    coefficients = np.linalg.solve(system, standardized.T @ centered)
    values = (*means, *scales, *coefficients, intercept)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Ridge fit produced non-finite parameters")
    return ProductionRidgeModel(
        feature_names=feature_names,
        alpha=float(alpha),
        feature_means=tuple(float(value) for value in means),
        feature_scales=tuple(float(value) for value in scales),
        coefficients=tuple(float(value) for value in coefficients),
        intercept=intercept,
    )


def _predict(
    model: ProductionRidgeModel,
    rows: Sequence[_FeatureRow],
) -> tuple[float, ...]:
    matrix = _feature_matrix(rows, model.feature_names)
    standardized = (matrix - np.asarray(model.feature_means)) / np.asarray(model.feature_scales)
    predictions = model.intercept + standardized @ np.asarray(model.coefficients)
    if not np.isfinite(predictions).all():
        raise ValueError("Ridge prediction produced non-finite values")
    return tuple(float(value) for value in predictions)


def _feature_matrix(
    rows: Sequence[_FeatureRow],
    feature_names: tuple[str, ...],
) -> NDArray[np.float64]:
    if not rows:
        raise ValueError("prediction feature rows must be non-empty")
    if not feature_names or any(name not in PREDICTOR_FEATURE_NAMES for name in feature_names):
        raise ValueError("prediction feature names are outside the frozen schema")
    matrix = np.asarray(
        [[row.value(name) for name in feature_names] for row in rows],
        dtype=np.float64,
    )
    if not np.isfinite(matrix).all():
        raise ValueError("prediction feature matrix must be finite")
    return matrix


def _random_projector(hidden_dimension: int, rank: int, seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    draw = rng.normal(size=(hidden_dimension, rank))
    basis, _ = np.linalg.qr(draw, mode="reduced")
    projector = basis @ basis.T
    if projector.shape != (hidden_dimension, hidden_dimension):
        raise ValueError("matched-rank random projector has an invalid shape")
    return np.asarray(projector, dtype=np.float64)


def _projector_tail_energy(
    second_moment: NDArray[Any],
    projector: NDArray[Any],
) -> float:
    captured = float(np.trace(projector @ second_moment))
    total = float(np.trace(second_moment))
    tail = total - captured
    tolerance = 128.0 * np.finfo(np.float64).eps * max(1.0, abs(total))
    if not math.isfinite(tail) or tail < -tolerance:
        raise ValueError("projector spectral tail is non-finite or negative")
    return max(0.0, tail)


def _balanced_cutoff(
    scores: Sequence[float],
    stable: Sequence[bool],
    keys: Sequence[tuple[str, str]],
) -> tuple[ScoreCutoff, int]:
    ordering = sorted(range(len(scores)), key=lambda index: (scores[index], *keys[index]))
    stable_total = sum(stable)
    unstable_total = len(stable) - stable_total
    stable_accepted = 0
    unstable_accepted = 0
    best_key: tuple[float, int, int, int] | None = None
    best_count = 0
    best_stable = 0
    for accepted_count in range(len(ordering) + 1):
        if accepted_count > 0:
            index = ordering[accepted_count - 1]
            if stable[index]:
                stable_accepted += 1
            else:
                unstable_accepted += 1
        error = 0.5 * (
            (stable_total - stable_accepted) / stable_total + unstable_accepted / unstable_total
        )
        candidate_key = (error, -stable_accepted, unstable_accepted, accepted_count)
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_count = accepted_count
            best_stable = stable_accepted
    return _cutoff_from_order(scores, ordering, best_count), best_stable


def _matched_stable_cutoff(
    scores: Sequence[float],
    stable: Sequence[bool],
    keys: Sequence[tuple[str, str]],
    target_stable_accepts: int,
) -> ScoreCutoff:
    ordering = sorted(range(len(scores)), key=lambda index: (scores[index], *keys[index]))
    if target_stable_accepts == 0:
        return _cutoff_from_order(scores, ordering, 0)
    stable_accepted = 0
    for accepted_count, index in enumerate(ordering, start=1):
        if stable[index]:
            stable_accepted += 1
        if stable_accepted == target_stable_accepts:
            return _cutoff_from_order(scores, ordering, accepted_count)
    raise ValueError("score-only cutoff cannot match development true-accept recall")


def _cutoff_from_order(
    scores: Sequence[float],
    ordering: Sequence[int],
    accepted_count: int,
) -> ScoreCutoff:
    if accepted_count == 0:
        return ScoreCutoff(None, 0.0, 0)
    boundary = float(scores[ordering[accepted_count - 1]])
    if not math.isfinite(boundary):
        raise ValueError("gate cutoff score must be finite")
    boundary_total = sum(
        math.isclose(float(score), boundary, rel_tol=0.0, abs_tol=0.0) for score in scores
    )
    boundary_accepted = sum(
        math.isclose(float(scores[index]), boundary, rel_tol=0.0, abs_tol=0.0)
        for index in ordering[:accepted_count]
    )
    return ScoreCutoff(
        boundary_score=boundary,
        boundary_tie_fraction=boundary_accepted / boundary_total,
        development_accepted_count=accepted_count,
    )


def _apply_cutoff(
    scores: Sequence[float],
    keys: Sequence[tuple[str, str]],
    cutoff: ScoreCutoff,
) -> tuple[bool, ...]:
    if cutoff.boundary_score is None:
        return tuple(False for _ in scores)
    boundary = cutoff.boundary_score
    accepted = [float(score) < boundary for score in scores]
    ties = sorted(
        (
            index
            for index, score in enumerate(scores)
            if math.isclose(float(score), boundary, rel_tol=0.0, abs_tol=0.0)
        ),
        key=lambda index: keys[index],
    )
    tie_accepts = math.floor(cutoff.boundary_tie_fraction * len(ties) + 0.5)
    for index in ties[:tie_accepts]:
        accepted[index] = True
    return tuple(accepted)
