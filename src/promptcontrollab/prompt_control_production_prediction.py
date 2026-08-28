"""Leakage-resistant prediction and acceptance gates for production CF-PED.

Only calibration plus development records may fit predictors or gate cutoffs.
The fully-held-out view is accepted exclusively by the two terminal evaluators.
All item and pair coordinates are allocated before gradients or outcomes are
consumed, and every baseline is frozen rather than selected by performance.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral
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

PredictionDecision = Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]

_PLAN_AUTHORITY = object()
_SAMPLE_AUTHORITY = object()
_OBSERVATION_AUTHORITY = object()
_BUNDLE_AUTHORITY = object()
_THRESHOLD_AUTHORITY = object()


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


@dataclass(frozen=True, slots=True, init=False)
class PredictionSampleHandle:
    """One predeclared real-pair/item coordinate."""

    pair_id: str
    item_handle: AnalysisItemHandle
    left_observation: RunItemObservation = field(repr=False, compare=False)
    right_observation: RunItemObservation = field(repr=False, compare=False)
    prompt_difference_norm: float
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
class ProductionPredictionPlan:
    """Exact three-pair prediction design allocated from verified runs."""

    analysis_plan: ProductionAnalysisPlan
    pair_ids: tuple[str, ...]
    sample_handles: tuple[PredictionSampleHandle, ...]
    _bound_runs: tuple[VerifiedProductionRun, ...] = field(repr=False, compare=False)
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
    def heldout_sample_handles(self) -> tuple[PredictionSampleHandle, ...]:
        return tuple(sample for sample in self.sample_handles if sample.role == "fully_heldout")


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
    by_seed = {run.seed: run for run in records}
    plan_token = object()
    samples: list[PredictionSampleHandle] = []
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
            ):
                raise ValueError("run observations are not aligned to the analysis plan")
            sample = object.__new__(PredictionSampleHandle)
            values: dict[str, Any] = {
                "pair_id": pair.pair_id,
                "item_handle": item_handle,
                "left_observation": left_observation,
                "right_observation": right_observation,
                "prompt_difference_norm": prompt_difference_norm,
                "_plan_token": plan_token,
                "_sample_token": object(),
                "_authority": _SAMPLE_AUTHORITY,
            }
            for name, value in values.items():
                object.__setattr__(sample, name, value)
            samples.append(sample)
    plan = object.__new__(ProductionPredictionPlan)
    values = {
        "analysis_plan": analysis_plan,
        "pair_ids": tuple(pair_ids),
        "sample_handles": tuple(samples),
        "_bound_runs": records,
        "_plan_token": plan_token,
        "_authority": _PLAN_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(plan, name, value)
    if len(plan.selection_sample_handles) != 900:
        raise ValueError("prediction selection design must contain 3 x 300 samples")
    if len(plan.development_sample_handles) != 300:
        raise ValueError("prediction development design must contain 3 x 100 samples")
    if len(plan.heldout_sample_handles) != 600:
        raise ValueError("prediction heldout design must contain 3 x 200 samples")
    return plan


@dataclass(frozen=True, slots=True, init=False)
class PredictionObservation:
    """Reference-gradient evidence with outcomes derived from bound runs."""

    sample_handle: PredictionSampleHandle
    reference_gradients: NDArray[Any]
    target_behavior_instability: float
    score_only: float
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("prediction observations must use observe_prediction_sample")

    @property
    def pair_id(self) -> str:
        return self.sample_handle.pair_id

    @property
    def item_id(self) -> str:
        return self.sample_handle.item_id

    @property
    def role(self) -> AnalysisRole:
        return self.sample_handle.role


def observe_prediction_sample(
    sample_handle: PredictionSampleHandle,
    *,
    reference_gradients: Any,
) -> PredictionObservation:
    """Bind a left-reference readout gradient to one declared pair/item."""

    if not isinstance(sample_handle, PredictionSampleHandle) or (
        sample_handle._authority is not _SAMPLE_AUTHORITY
    ):
        raise ValueError("prediction observation requires a predeclared sample handle")
    raw_gradient = np.asarray(reference_gradients)
    if raw_gradient.dtype != np.float32:
        raise ValueError("prediction reference_gradients must use float32")
    gradient = _immutable_float_array(
        raw_gradient,
        name="reference_gradients",
        dimensions=2,
        dtype=np.float32,
    )
    left_states = sample_handle.left_observation.final_readout_states
    right_states = sample_handle.right_observation.final_readout_states
    if left_states.shape != right_states.shape or gradient.shape != left_states.shape:
        raise ValueError("prediction states and reference gradients must share [Q,H] shape")
    target = abs(
        sample_handle.right_observation.overall_behavior_risk
        - sample_handle.left_observation.overall_behavior_risk
    )
    score_only = abs(
        sample_handle.right_observation.token_normalized_loss
        - sample_handle.left_observation.token_normalized_loss
    )
    if not math.isfinite(target) or not math.isfinite(score_only):
        raise ValueError("prediction target and score-only value must be finite")
    observation = object.__new__(PredictionObservation)
    for name, value in {
        "sample_handle": sample_handle,
        "reference_gradients": gradient,
        "target_behavior_instability": float(target),
        "score_only": float(score_only),
        "_authority": _OBSERVATION_AUTHORITY,
    }.items():
        object.__setattr__(observation, name, value)
    return observation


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
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("predictor bundles must be fitted from selection evidence")


def fit_production_predictors(
    prediction_plan: ProductionPredictionPlan,
    subspace: CrossFittedProductionSubspace,
    observations: Sequence[PredictionObservation],
) -> ProductionPredictorBundle:
    """Fit primary, norm-only, and every random baseline without heldout access."""

    _validate_prediction_plan(prediction_plan)
    records = _validate_exact_observations(
        prediction_plan,
        observations,
        prediction_plan.selection_sample_handles,
        label="selection sample set",
    )
    projector, second_moment, rank, tail_energy = _validated_subspace(
        subspace,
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
    norm_improvement: TwoWayClusterBootstrapResult
    random_improvement: TwoWayClusterBootstrapResult
    random_baseline_aggregation: Literal["per_item_median_of_32"]
    rows: tuple[HeldoutPredictionRow, ...]


def evaluate_heldout_prediction(
    bundle: ProductionPredictorBundle,
    observations: Sequence[PredictionObservation],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> HeldoutPredictionResult:
    """Evaluate once on the exact 3 x 200 heldout pair/item panel."""

    _validate_bundle(bundle)
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, Integral)
        or int(bootstrap_samples) < 1
    ):
        raise ValueError("bootstrap_samples must be a positive integer")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, Integral):
        raise ValueError("bootstrap_seed must be an integer")
    plan = bundle.prediction_plan
    records = _validate_exact_observations(
        plan,
        observations,
        plan.heldout_sample_handles,
        label="heldout sample set",
    )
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
    sample_count = int(bootstrap_samples)
    seed = int(bootstrap_seed)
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
    if norm_reduction is None or random_reduction is None:
        decision: PredictionDecision = "INCONCLUSIVE"
    elif (
        norm_reduction >= PREDICTION_REDUCTION_THRESHOLD
        and random_reduction >= PREDICTION_REDUCTION_THRESHOLD
        and norm_improvement.ci_low > 0.0
        and random_improvement.ci_low > 0.0
    ):
        decision = "PASS"
    else:
        decision = "FALSIFIED"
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
    observations: Sequence[PredictionObservation],
) -> MatchedRecallThresholds:
    """Choose deterministic development cutoffs with identical true-accept recall."""

    _validate_bundle(bundle)
    plan = bundle.prediction_plan
    records = _validate_exact_observations(
        plan,
        observations,
        plan.development_sample_handles,
        label="development sample set",
    )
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


def evaluate_false_accept_gate(
    bundle: ProductionPredictorBundle,
    thresholds: MatchedRecallThresholds,
    observations: Sequence[PredictionObservation],
) -> FalseAcceptGateResult:
    """Apply development-frozen cutoffs once to fully-held-out records."""

    _validate_bundle(bundle)
    if (
        not isinstance(thresholds, MatchedRecallThresholds)
        or thresholds._authority is not _THRESHOLD_AUTHORITY
        or thresholds._bundle_token is not bundle
    ):
        raise ValueError("heldout gate requires thresholds calibrated for this bundle")
    plan = bundle.prediction_plan
    records = _validate_exact_observations(
        plan,
        observations,
        plan.heldout_sample_handles,
        label="heldout sample set",
    )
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


def _validate_prediction_plan(plan: ProductionPredictionPlan) -> None:
    if not isinstance(plan, ProductionPredictionPlan) or plan._authority is not _PLAN_AUTHORITY:
        raise ValueError("invalid production prediction plan")


def _validate_bundle(bundle: ProductionPredictorBundle) -> None:
    if (
        not isinstance(bundle, ProductionPredictorBundle)
        or bundle._authority is not _BUNDLE_AUTHORITY
    ):
        raise ValueError("invalid production predictor bundle")


def _validate_exact_observations(
    plan: ProductionPredictionPlan,
    observations: Sequence[PredictionObservation],
    expected: Sequence[PredictionSampleHandle],
    *,
    label: str,
) -> tuple[PredictionObservation, ...]:
    records = tuple(observations)
    expected_records = tuple(expected)
    expected_tokens = {sample._sample_token for sample in expected_records}
    actual_tokens = {record.sample_handle._sample_token for record in records}
    if (
        len(records) != len(expected_records)
        or len(actual_tokens) != len(records)
        or actual_tokens != expected_tokens
    ):
        raise ValueError(f"observations must match the exact {label}")
    if any(
        not isinstance(record, PredictionObservation)
        or record._authority is not _OBSERVATION_AUTHORITY
        or record.sample_handle._plan_token is not plan._plan_token
        for record in records
    ):
        raise ValueError(f"observations are not bound to the {label}")
    by_token = {record.sample_handle._sample_token: record for record in records}
    return tuple(by_token[sample._sample_token] for sample in expected_records)


def _validated_subspace(
    subspace: CrossFittedProductionSubspace,
    records: Sequence[PredictionObservation],
) -> tuple[NDArray[Any], NDArray[Any], int, float]:
    if not isinstance(subspace, CrossFittedProductionSubspace):
        raise TypeError("prediction requires a cross-fitted production subspace")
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
        start = np.asarray(
            observation.sample_handle.left_observation.final_readout_states,
            dtype=np.float64,
        )
        end = np.asarray(
            observation.sample_handle.right_observation.final_readout_states,
            dtype=np.float64,
        )
        delta = end - start
        within_delta = delta @ projector
        outside_delta = delta - within_delta
        gradient = np.asarray(observation.reference_gradients, dtype=np.float64)
        values = (
            float(np.sum(gradient * within_delta)),
            float(np.sum(gradient * outside_delta)),
            float(np.linalg.norm(start) / math.sqrt(start.shape[0])),
            float(np.linalg.norm(end) / math.sqrt(end.shape[0])),
            observation.sample_handle.prompt_difference_norm,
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
    best = min(candidates, key=lambda candidate: candidate.mean_absolute_error)
    threshold = best.mean_absolute_error + best.standard_error
    selected = min(
        (candidate for candidate in candidates if candidate.mean_absolute_error <= threshold),
        key=lambda candidate: candidate.alpha,
    )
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
