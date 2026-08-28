"""Cross-fitted production subspaces from canonical calibration deltas.

This module is intentionally separate from the Pilot estimators.  It consumes
the production calibration stream once, retains only second-moment sums, and
selects a rank with item-grouped five-fold cross-validation.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_production_analysis import (
    CALIBRATION_CORE_ITEMS,
    CALIBRATION_RANDOM_DRAWS,
    CalibrationDeltaObservation,
    ProductionAnalysisPlan,
)

PRODUCTION_RANK_GRID = (1, 2, 4, 8, 16, 32)
PRODUCTION_CROSSFIT_FOLDS = 5

_SUBSPACE_AUTHORITY = object()


@dataclass(frozen=True, slots=True)
class RankCrossValidationCandidate:
    """Five-fold validation residual summarized for one frozen rank."""

    rank: int
    mean_residual: float
    standard_error: float

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or self.rank not in PRODUCTION_RANK_GRID:
            raise ValueError(f"rank must come from the frozen grid {PRODUCTION_RANK_GRID}")
        if (
            not math.isfinite(self.mean_residual)
            or not math.isfinite(self.standard_error)
            or self.mean_residual < 0.0
            or self.standard_error < 0.0
        ):
            raise ValueError("rank residual summaries must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class CrossFitFoldSummary:
    """Audit record for one item-grouped validation fold."""

    fold_index: int
    validation_item_ids: tuple[str, ...]
    training_item_count: int
    validation_observation_count: int
    training_observation_count: int
    residuals_by_rank: tuple[tuple[int, float], ...]


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CrossFittedProductionSubspace:
    """Immutable full-calibration basis selected without token-vector retention."""

    rank: int
    state_dimension: int
    observation_count: int
    basis: NDArray[np.float64]
    projector: NDArray[np.float64]
    second_moment: NDArray[np.float64]
    spectrum: NDArray[np.float64]
    spectral_tail: NDArray[np.float64]
    tail_energy: float
    candidates: tuple[RankCrossValidationCandidate, ...]
    folds: tuple[CrossFitFoldSummary, ...]
    _analysis_plan_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)
    weighting: str = "token_position_equal_weight"
    source_role: Literal["calibration_core"] = "calibration_core"
    calibration_item_count: int = CALIBRATION_CORE_ITEMS
    random_draw_count: int = CALIBRATION_RANDOM_DRAWS

    def __init__(self) -> None:
        raise TypeError("production subspaces must be fitted from calibration evidence")


def validate_cross_fitted_production_subspace(
    subspace: CrossFittedProductionSubspace,
    plan: ProductionAnalysisPlan,
) -> None:
    """Verify factory authority and exact calibration-plan provenance."""

    if not isinstance(subspace, CrossFittedProductionSubspace) or (
        subspace._authority is not _SUBSPACE_AUTHORITY
    ):
        raise ValueError("production subspace lacks calibration factory authority")
    if not isinstance(plan, ProductionAnalysisPlan) or (
        subspace._analysis_plan_token is not plan._plan_token
    ):
        raise ValueError("production subspace is not bound to the selected analysis plan")
    if (
        subspace.source_role != "calibration_core"
        or subspace.calibration_item_count != CALIBRATION_CORE_ITEMS
        or subspace.random_draw_count != CALIBRATION_RANDOM_DRAWS
    ):
        raise ValueError("production subspace calibration provenance is invalid")


def select_one_se_rank(
    candidates: Iterable[RankCrossValidationCandidate],
) -> RankCrossValidationCandidate:
    """Use the best candidate's SE and return the smallest eligible rank."""

    records = tuple(candidates)
    if not records:
        raise ValueError("one-SE rank selection requires at least one candidate")
    if len({candidate.rank for candidate in records}) != len(records):
        raise ValueError("one-SE rank candidates must have unique ranks")
    best = min(records, key=lambda candidate: (candidate.mean_residual, candidate.rank))
    threshold = best.mean_residual + best.standard_error
    eligible = [candidate for candidate in records if candidate.mean_residual <= threshold]
    return min(eligible, key=lambda candidate: candidate.rank)


def fit_cross_fitted_production_subspace(
    plan: ProductionAnalysisPlan,
    observations: Iterable[CalibrationDeltaObservation],
    *,
    hidden_dimension: int,
) -> CrossFittedProductionSubspace:
    """Fit the frozen production subspace from one canonical single-pass stream.

    Items are assigned to folds by their canonical calibration-core ordinal
    modulo five.  Each fold's basis is fitted from the other four item groups;
    validation error is residual-energy fraction on the held-out item group.
    """

    if not isinstance(plan, ProductionAnalysisPlan):
        raise TypeError("production subspace requires a verified ProductionAnalysisPlan")
    if (
        isinstance(hidden_dimension, bool)
        or not isinstance(hidden_dimension, Integral)
        or int(hidden_dimension) < 1
    ):
        raise ValueError("hidden_dimension must be a positive integer")
    dimension = int(hidden_dimension)
    if dimension < PRODUCTION_RANK_GRID[-1]:
        raise ValueError("hidden_dimension is smaller than the frozen maximum rank 32")

    core_handles = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    if len(core_handles) != CALIBRATION_CORE_ITEMS:
        raise ValueError("production plan must contain exactly 168 calibration-core items")

    full_sum = np.zeros((dimension, dimension), dtype=np.float64)
    fold_sums = np.zeros(
        (PRODUCTION_CROSSFIT_FOLDS, dimension, dimension),
        dtype=np.float64,
    )
    fold_counts = np.zeros(PRODUCTION_CROSSFIT_FOLDS, dtype=np.int64)
    expected_positions: list[int | None] = [None] * CALIBRATION_CORE_ITEMS
    count = 0
    iterator = iter(observations)

    def next_observation() -> CalibrationDeltaObservation | None:
        try:
            observation = next(iterator)
        except StopIteration:
            return None
        _validate_observation(plan, observation, dimension)
        return observation

    pending = next_observation()
    if pending is None:
        raise ValueError(
            "canonical draw/item/position stream must cover 32 draws x 168 items"
        )

    for draw_id in range(CALIBRATION_RANDOM_DRAWS):
        for item_index, expected_handle in enumerate(core_handles):
            position_index = 0
            fold_index = item_index % PRODUCTION_CROSSFIT_FOLDS
            while (
                pending is not None
                and pending.draw_id == draw_id
                and pending.handle is expected_handle
            ):
                if pending.position_index != position_index:
                    raise ValueError(
                        "observations must follow canonical draw/item/position order"
                    )
                vector = np.asarray(pending.delta, dtype=np.float64)
                outer = np.outer(vector, vector)
                if not np.isfinite(outer).all():
                    raise ValueError("calibration second-moment update is non-finite")
                full_sum += outer
                fold_sums[fold_index] += outer
                fold_counts[fold_index] += 1
                count += 1
                position_index += 1
                pending = next_observation()
            if position_index == 0:
                raise ValueError(
                    "canonical draw/item/position stream must cover 32 draws x 168 items"
                )
            frozen_count = expected_positions[item_index]
            if frozen_count is None:
                expected_positions[item_index] = position_index
            elif frozen_count != position_index:
                raise ValueError(
                    "all draws must preserve every item's fixed scored-position count"
                )

    if pending is not None:
        raise ValueError("canonical draw/item/position stream contains extra observations")
    if count != int(fold_counts.sum()):  # pragma: no cover - defensive arithmetic guard
        raise ValueError("cross-fit second-moment accounting is inconsistent")

    full_moment = full_sum / float(count)
    full_spectrum, full_vectors = _eigendecompose_moment(
        full_moment,
        required_rank=PRODUCTION_RANK_GRID[-1],
        label="full calibration",
    )

    residuals: dict[int, list[float]] = {rank: [] for rank in PRODUCTION_RANK_GRID}
    fold_summaries: list[CrossFitFoldSummary] = []
    all_core_ids = tuple(handle.item_id for handle in core_handles)
    for fold_index in range(PRODUCTION_CROSSFIT_FOLDS):
        validation_count = int(fold_counts[fold_index])
        training_count = count - validation_count
        if validation_count < 1 or training_count < 1:
            raise ValueError("cross-fit fold observation counts must be positive")
        validation_moment = fold_sums[fold_index] / float(validation_count)
        training_moment = (full_sum - fold_sums[fold_index]) / float(training_count)
        _validation_spectrum, _validation_vectors = _eigendecompose_moment(
            validation_moment,
            required_rank=PRODUCTION_RANK_GRID[-1],
            label=f"validation fold {fold_index}",
        )
        _training_spectrum, training_vectors = _eigendecompose_moment(
            training_moment,
            required_rank=PRODUCTION_RANK_GRID[-1],
            label=f"training fold {fold_index}",
        )
        total_validation_energy = float(np.trace(validation_moment))
        if not math.isfinite(total_validation_energy) or total_validation_energy <= 0.0:
            raise ValueError(f"validation fold {fold_index} has non-positive energy")

        fold_residuals: list[tuple[int, float]] = []
        for rank in PRODUCTION_RANK_GRID:
            basis = training_vectors[:, :rank]
            captured = float(np.trace(basis.T @ validation_moment @ basis))
            residual = (total_validation_energy - captured) / total_validation_energy
            tolerance = 128.0 * np.finfo(np.float64).eps
            if residual < -tolerance or not math.isfinite(residual):
                raise ValueError("cross-fit residual energy is non-finite or negative")
            value = max(0.0, residual)
            residuals[rank].append(value)
            fold_residuals.append((rank, value))

        validation_ids = tuple(
            item_id
            for item_index, item_id in enumerate(all_core_ids)
            if item_index % PRODUCTION_CROSSFIT_FOLDS == fold_index
        )
        fold_summaries.append(
            CrossFitFoldSummary(
                fold_index=fold_index,
                validation_item_ids=validation_ids,
                training_item_count=CALIBRATION_CORE_ITEMS - len(validation_ids),
                validation_observation_count=validation_count,
                training_observation_count=training_count,
                residuals_by_rank=tuple(fold_residuals),
            )
        )

    candidates = tuple(
        RankCrossValidationCandidate(
            rank=rank,
            mean_residual=float(statistics.fmean(residuals[rank])),
            standard_error=float(
                statistics.stdev(residuals[rank])
                / math.sqrt(PRODUCTION_CROSSFIT_FOLDS)
            ),
        )
        for rank in PRODUCTION_RANK_GRID
    )
    selected = select_one_se_rank(candidates)
    basis = full_vectors[:, : selected.rank]
    projector = basis @ basis.T
    spectral_tail = full_spectrum[selected.rank :]
    tail_energy = float(spectral_tail.sum())
    if not math.isfinite(tail_energy) or tail_energy < 0.0:
        raise ValueError("selected spectral tail is invalid")
    result = object.__new__(CrossFittedProductionSubspace)
    values: dict[str, Any] = {
        "rank": selected.rank,
        "state_dimension": dimension,
        "observation_count": count,
        "basis": _immutable_float64(basis),
        "projector": _immutable_float64(projector),
        "second_moment": _immutable_float64(full_moment),
        "spectrum": _immutable_float64(full_spectrum),
        "spectral_tail": _immutable_float64(spectral_tail),
        "tail_energy": tail_energy,
        "candidates": candidates,
        "folds": tuple(fold_summaries),
        "weighting": "token_position_equal_weight",
        "source_role": "calibration_core",
        "calibration_item_count": CALIBRATION_CORE_ITEMS,
        "random_draw_count": CALIBRATION_RANDOM_DRAWS,
        "_analysis_plan_token": plan._plan_token,
        "_authority": _SUBSPACE_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(result, name, value)
    validate_cross_fitted_production_subspace(result, plan)
    return result


def _validate_observation(
    plan: ProductionAnalysisPlan,
    observation: object,
    hidden_dimension: int,
) -> None:
    if not isinstance(observation, CalibrationDeltaObservation):
        raise TypeError("subspace observations must be CalibrationDeltaObservation records")
    if observation.handle.role != "calibration_core":
        raise ValueError("subspace observations must belong to calibration_core")
    if observation.handle._plan_token is not plan._plan_token:
        raise ValueError("subspace observation handle is not bound to the selected plan")
    if isinstance(observation.draw_id, bool) or not isinstance(observation.draw_id, Integral):
        raise ValueError("draw_id must be a real integer")
    if isinstance(observation.position_index, bool) or not isinstance(
        observation.position_index, Integral
    ):
        raise ValueError("position_index must be a real integer")
    delta = np.asarray(observation.delta)
    if delta.dtype != np.float32:
        raise ValueError("calibration delta must use float32")
    if delta.ndim != 1 or delta.shape[0] != hidden_dimension:
        raise ValueError("calibration delta hidden dimension is inconsistent")
    if not np.isfinite(delta).all():
        raise ValueError("calibration delta must contain only finite values")


def _eigendecompose_moment(
    moment: NDArray[np.float64],
    *,
    required_rank: int,
    label: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not np.isfinite(moment).all():
        raise ValueError(f"{label} second moment is non-finite")
    eigenvalues, eigenvectors = np.linalg.eigh(moment)
    order = np.argsort(eigenvalues)[::-1]
    spectrum = np.asarray(eigenvalues[order], dtype=np.float64)
    vectors = np.asarray(eigenvectors[:, order], dtype=np.float64)
    largest = float(spectrum[0])
    if not math.isfinite(largest) or largest <= 0.0:
        raise ValueError(f"{label} second moment has no positive numerical rank")
    negative_tolerance = max(1.0, largest) * np.finfo(np.float64).eps * moment.shape[0] * 16
    if float(spectrum[-1]) < -negative_tolerance:
        raise ValueError(f"{label} second moment is not positive semidefinite")
    spectrum = np.maximum(spectrum, 0.0)
    rank_tolerance = largest * max(moment.shape) * np.finfo(np.float64).eps
    numerical_rank = int(np.count_nonzero(spectrum > rank_tolerance))
    if numerical_rank < required_rank:
        raise ValueError(
            f"{label} numerical rank {numerical_rank} is below required rank {required_rank}"
        )
    return spectrum, vectors


def _immutable_float64(value: Any) -> NDArray[np.float64]:
    contiguous = np.ascontiguousarray(value, dtype=np.float64)
    if not np.isfinite(contiguous).all():
        raise ValueError("subspace output arrays must contain only finite values")
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=np.float64).reshape(
        contiguous.shape
    )
