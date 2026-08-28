"""Fail-closed production analysis primitives for the ICLR27 protocol.

The v2 Pilot deliberately remains separate.  This module binds analysis rows
to a validated v3 production manifest, selects only real trained-run pairs,
streams the shared-hidden-space second moment, and performs position-specific
integrated-gradient reconstruction along the final-state straight path.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionManifest,
)
from promptcontrollab.prompt_control_statistics import (
    GAUSS_LEGENDRE_ORDERS,
    PairedTOSTResult,
    gauss_legendre_nodes_weights,
    paired_token_normalized_tost,
)

AnalysisRole = Literal[
    "calibration_p0",
    "calibration_core",
    "development",
    "fully_heldout",
]
ScientificStatus = Literal["INVALID", "INCONCLUSIVE", "FALSIFIED"]

STAGE_ONE_SEEDS = tuple(range(2101, 2109))
EXPANDED_SEEDS = tuple(range(2101, 2117))
PRODUCTION_PROMPT_LENGTH = 8
CALIBRATION_RANDOM_DRAWS = 32
CALIBRATION_CORE_ITEMS = 168
TOST_ITEMS = 300
FULL_PAIR_COUNT = 3
IG_REQUIRED_PASS_FRACTION = 0.99
IG_RELATIVE_REMAINDER_LIMIT = 0.01

_ANALYSIS_ROLES: tuple[AnalysisRole, ...] = (
    "calibration_p0",
    "calibration_core",
    "development",
    "fully_heldout",
)
_SUPPORTED_MODELS = {GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID}
_VERIFIED_RUN_AUTHORITY = object()


def _readonly_float_array(
    value: Any,
    *,
    name: str,
    dimensions: int,
    dtype: Any = np.float32,
) -> NDArray[Any]:
    array = np.asarray(value)
    if array.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must use a floating dtype")
    converted = np.array(array, dtype=dtype, copy=True)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain only finite values")
    converted.setflags(write=False)
    return converted


@dataclass(frozen=True, slots=True)
class RunItemObservation:
    """One state/readout/behavior observation for an actual trained run."""

    item_id: str
    role: AnalysisRole
    token_normalized_loss: float
    readout_value: float
    final_readout_states: NDArray[Any]
    strict_parseable: bool
    normalized_parseable: bool
    conditional_correctness: float | None
    overall_behavior_risk: float

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("item_id must be non-empty")
        if self.role not in _ANALYSIS_ROLES:
            raise ValueError("observation role is not a production analysis role")
        numeric = (float(self.token_normalized_loss), float(self.readout_value))
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("loss and readout values must be finite")
        if not isinstance(self.strict_parseable, bool) or not isinstance(
            self.normalized_parseable, bool
        ):
            raise ValueError("parseability flags must be booleans")
        if self.strict_parseable and not self.normalized_parseable:
            raise ValueError("strict parseability implies normalized parseability")
        conditional = self.conditional_correctness
        if self.normalized_parseable:
            if conditional is None or not math.isfinite(float(conditional)):
                raise ValueError("conditional_correctness is required for a parseable answer")
            if not 0.0 <= float(conditional) <= 1.0:
                raise ValueError("conditional_correctness must lie in [0, 1]")
        elif conditional is not None:
            raise ValueError("conditional_correctness must be null for an unparseable answer")
        risk = float(self.overall_behavior_risk)
        if not math.isfinite(risk) or not 0.0 <= risk <= 1.0:
            raise ValueError("overall_behavior_risk must lie in [0, 1]")
        states = _readonly_float_array(
            self.final_readout_states,
            name="final_readout_states",
            dimensions=2,
        )
        if states.shape[0] < 1 or states.shape[1] < 1:
            raise ValueError("final_readout_states must contain positions and hidden units")
        object.__setattr__(self, "token_normalized_loss", numeric[0])
        object.__setattr__(self, "readout_value", numeric[1])
        object.__setattr__(self, "conditional_correctness", conditional)
        object.__setattr__(self, "overall_behavior_risk", risk)
        object.__setattr__(self, "final_readout_states", states)


@dataclass(frozen=True, slots=True)
class VerifiedProductionRun:
    """A complete 500-item analysis view bound to one immutable manifest."""

    model_id: str
    task: str
    seed: int
    prompt: NDArray[Any]
    all_observations: tuple[RunItemObservation, ...]
    _manifest: ProductionManifest = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._authority is not _VERIFIED_RUN_AUTHORITY:
            raise ValueError("verified production runs must be built from a manifest")

    @property
    def selection_observations(self) -> tuple[RunItemObservation, ...]:
        """Return only calibration plus development (exactly 300 items)."""

        return tuple(item for item in self.all_observations if item.role != "fully_heldout")

    @property
    def heldout_observations(self) -> tuple[RunItemObservation, ...]:
        """Return the final-only 200-item view."""

        return tuple(item for item in self.all_observations if item.role == "fully_heldout")

    @property
    def manifest(self) -> ProductionManifest:
        return self._manifest


def build_verified_run(
    manifest: ProductionManifest,
    *,
    model_id: str,
    seed: int,
    prompt: Any,
    observations: list[RunItemObservation] | tuple[RunItemObservation, ...],
) -> VerifiedProductionRun:
    """Bind a run to the exact 500 analysis items of one production manifest."""

    if not isinstance(manifest, ProductionManifest):
        raise TypeError("production run requires a verified ProductionManifest")
    if model_id not in _SUPPORTED_MODELS or model_id not in manifest.model_ids:
        raise ValueError("run model_id is outside the frozen production panel")
    if isinstance(seed, bool) or seed not in EXPANDED_SEEDS:
        raise ValueError("run seed is outside 2101-2116")
    prompt_array = _readonly_float_array(prompt, name="prompt", dimensions=2)
    if prompt_array.dtype != np.float32:
        raise ValueError("production prompt must use float32")
    if prompt_array.shape[0] != PRODUCTION_PROMPT_LENGTH:
        raise ValueError("production prompt length must equal eight")

    expected: dict[str, AnalysisRole] = {
        item.item_id: role for role in _ANALYSIS_ROLES for item in manifest.pools[role]
    }
    records = tuple(observations)
    if len(records) != len(expected) or {item.item_id for item in records} != set(expected):
        raise ValueError("run observations must contain exactly the 500 analysis items")
    if len({item.item_id for item in records}) != len(records):
        raise ValueError("run observations contain duplicate item identities")
    by_id = {item.item_id: item for item in records}
    hidden_dimension = int(prompt_array.shape[1])
    ordered: list[RunItemObservation] = []
    for role in _ANALYSIS_ROLES:
        for manifest_item in manifest.pools[role]:
            record = by_id[manifest_item.item_id]
            if record.role != role:
                raise ValueError("run observation role does not match the manifest pool")
            if int(record.final_readout_states.shape[1]) != hidden_dimension:
                raise ValueError("run state hidden size does not match the prompt")
            ordered.append(record)
    run = VerifiedProductionRun(
        model_id=model_id,
        task=manifest.task,
        seed=int(seed),
        prompt=prompt_array,
        all_observations=tuple(ordered),
        _manifest=manifest,
        _authority=_VERIFIED_RUN_AUTHORITY,
    )
    if len(run.selection_observations) != TOST_ITEMS or len(run.heldout_observations) != 200:
        raise ValueError("production run analysis-role counts are invalid")
    return run


@dataclass(frozen=True, slots=True)
class ProductionRunPair:
    model_id: str
    task: str
    left_seed: int
    right_seed: int
    tost: PairedTOSTResult

    @property
    def pair_id(self) -> str:
        return f"{self.left_seed}-{self.right_seed}"


@dataclass(frozen=True, slots=True)
class ProductionPairSelection:
    all_pairs: tuple[ProductionRunPair, ...]
    eligible_pairs: tuple[ProductionRunPair, ...]
    full_pairs: tuple[ProductionRunPair, ...]
    lightweight_pairs: tuple[ProductionRunPair, ...]
    stage_seed_count: int
    needs_seed_expansion: bool
    scientific_status: ScientificStatus


def select_production_run_pairs(
    manifest: ProductionManifest,
    runs: list[VerifiedProductionRun] | tuple[VerifiedProductionRun, ...],
) -> ProductionPairSelection:
    """Run the frozen 300-item TOST on every real unordered run pair."""

    records = tuple(runs)
    seeds = tuple(sorted(run.seed for run in records))
    if seeds not in {STAGE_ONE_SEEDS, EXPANDED_SEEDS}:
        raise ValueError("runs must cover one complete frozen stage seed set")
    if len(set(seeds)) != len(seeds):
        raise ValueError("production run seeds must be unique")
    if any(run.manifest is not manifest for run in records):
        raise ValueError("every run must be bound to the selected manifest")
    model_ids = {run.model_id for run in records}
    tasks = {run.task for run in records}
    if len(model_ids) != 1 or tasks != {manifest.task}:
        raise ValueError("pair selection requires one model-task cell")
    by_seed = {run.seed: run for run in records}
    ordered_runs = tuple(by_seed[seed] for seed in seeds)
    pairs: list[ProductionRunPair] = []
    for left, right in combinations(ordered_runs, 2):
        left_items = left.selection_observations
        right_items = right.selection_observations
        left_ids = tuple(item.item_id for item in left_items)
        right_ids = tuple(item.item_id for item in right_items)
        if left_ids != right_ids or len(left_ids) != TOST_ITEMS:
            raise ValueError("TOST views must align on exactly 300 manifest items")
        tost = paired_token_normalized_tost(
            [item.token_normalized_loss for item in left_items],
            [item.token_normalized_loss for item in right_items],
            [1] * TOST_ITEMS,
            margin_paired_sd=0.10,
            confidence_level=0.90,
        )
        pairs.append(
            ProductionRunPair(
                model_id=left.model_id,
                task=manifest.task,
                left_seed=left.seed,
                right_seed=right.seed,
                tost=tost,
            )
        )
    all_pairs = tuple(pairs)
    eligible = tuple(pair for pair in all_pairs if pair.tost.eligible and pair.tost.equivalent)
    full = eligible[:FULL_PAIR_COUNT]
    lightweight = eligible[FULL_PAIR_COUNT:]
    needs_expansion = len(seeds) == len(STAGE_ONE_SEEDS) and len(eligible) < FULL_PAIR_COUNT
    return ProductionPairSelection(
        all_pairs=all_pairs,
        eligible_pairs=eligible,
        full_pairs=full,
        lightweight_pairs=lightweight,
        stage_seed_count=len(seeds),
        needs_seed_expansion=needs_expansion,
        scientific_status="INCONCLUSIVE",
    )


@dataclass(frozen=True, slots=True)
class CalibrationDeltaObservation:
    """One token-position state delta from one declared calibration draw."""

    draw_id: int
    item_id: str
    position_index: int
    delta: NDArray[Any]

    def __post_init__(self) -> None:
        if isinstance(self.draw_id, bool) or not 0 <= int(self.draw_id) < 32:
            raise ValueError("draw_id must be an integer in [0, 31]")
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("calibration item_id must be non-empty")
        if isinstance(self.position_index, bool) or int(self.position_index) < 0:
            raise ValueError("position_index must be a non-negative integer")
        delta = _readonly_float_array(self.delta, name="calibration delta", dimensions=1)
        if delta.shape[0] < 1:
            raise ValueError("calibration delta hidden dimension must be positive")
        object.__setattr__(self, "draw_id", int(self.draw_id))
        object.__setattr__(self, "position_index", int(self.position_index))
        object.__setattr__(self, "delta", delta)


class StreamingUncenteredMoment:
    """O(H^2) streaming accumulator that never stores token observations."""

    def __init__(self, hidden_dimension: int) -> None:
        if isinstance(hidden_dimension, bool) or hidden_dimension < 1:
            raise ValueError("hidden_dimension must be a positive integer")
        self.hidden_dimension = int(hidden_dimension)
        self._sum = np.zeros((hidden_dimension, hidden_dimension), dtype=np.float64)
        self._count = 0

    @property
    def observation_count(self) -> int:
        return self._count

    def update(self, values: Any) -> None:
        matrix = np.asarray(values)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.ndim != 2 or matrix.shape[1] != self.hidden_dimension:
            raise ValueError("streaming deltas must have shape [N, hidden_dimension]")
        matrix64 = np.asarray(matrix, dtype=np.float64)
        if matrix64.shape[0] < 1 or not np.isfinite(matrix64).all():
            raise ValueError("streaming deltas must be non-empty and finite")
        self._sum += matrix64.T @ matrix64
        self._count += int(matrix64.shape[0])

    def second_moment(self) -> NDArray[np.float64]:
        if self._count < 1:
            raise ValueError("cannot finalize an empty streaming moment")
        result = np.array(self._sum / self._count, copy=True)
        result.setflags(write=False)
        return result


@dataclass(frozen=True, slots=True)
class UncenteredMomentResult:
    second_moment: NDArray[np.float64]
    observation_count: int
    draw_item_pair_count: int
    state_dimension: int


def fit_streaming_uncentered_moment(
    manifest: ProductionManifest,
    observations: list[CalibrationDeltaObservation] | tuple[CalibrationDeltaObservation, ...],
    *,
    hidden_dimension: int,
) -> UncenteredMomentResult:
    """Validate the 32 x 168 calibration design and stream its token deltas."""

    if not isinstance(manifest, ProductionManifest):
        raise TypeError("streaming moment requires a verified ProductionManifest")
    core_ids = {item.item_id for item in manifest.pools["calibration_core"]}
    if len(core_ids) != CALIBRATION_CORE_ITEMS:
        raise ValueError("manifest must contain 168 calibration_core items")
    grouped_positions: dict[tuple[int, str], set[int]] = {}
    accumulator = StreamingUncenteredMoment(hidden_dimension)
    for observation in observations:
        if not isinstance(observation, CalibrationDeltaObservation):
            raise TypeError("calibration observations must use the declared record type")
        if observation.item_id not in core_ids:
            raise ValueError("moment observations must belong to calibration_core")
        if int(observation.delta.shape[0]) != hidden_dimension:
            raise ValueError("calibration delta hidden dimension is inconsistent")
        key = (observation.draw_id, observation.item_id)
        positions = grouped_positions.setdefault(key, set())
        if observation.position_index in positions:
            raise ValueError("duplicate calibration token-position observation")
        positions.add(observation.position_index)
        accumulator.update(observation.delta)
    expected_pairs = set(product(range(CALIBRATION_RANDOM_DRAWS), core_ids))
    if set(grouped_positions) != expected_pairs:
        raise ValueError("moment requires exactly 32 draws x 168 calibration-core items")
    for positions in grouped_positions.values():
        if positions != set(range(len(positions))):
            raise ValueError("calibration token positions must be contiguous from zero")
    for item_id in core_ids:
        position_sets = {
            tuple(sorted(grouped_positions[(draw_id, item_id)]))
            for draw_id in range(CALIBRATION_RANDOM_DRAWS)
        }
        if len(position_sets) != 1:
            raise ValueError(
                "all calibration draws for an item must use the same scored position set"
            )
    return UncenteredMomentResult(
        second_moment=accumulator.second_moment(),
        observation_count=accumulator.observation_count,
        draw_item_pair_count=len(grouped_positions),
        state_dimension=int(hidden_dimension),
    )


@dataclass(frozen=True, slots=True)
class PositionIntegratedEffect:
    position_index: int
    within_effect: float
    outside_effect: float
    reconstructed_effect: float


@dataclass(frozen=True, slots=True)
class MultiPositionIGResult:
    sample_id: str
    true_effect: float
    within_effect: float
    outside_effect: float
    numerical_remainder: float
    relative_reconstruction_error: float
    allowed_remainder: float
    order: int
    orders_attempted: tuple[int, ...]
    passed: bool
    reason: str
    tokenwise: tuple[PositionIntegratedEffect, ...]
    cumulative_within_effects: tuple[float, ...]
    cumulative_outside_effects: tuple[float, ...]


ReadoutAndGradient = Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]]


def _validated_readout(
    callback: ReadoutAndGradient,
    states: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    raw_value, raw_gradient = callback(states)
    value = float(raw_value)
    gradient = np.asarray(raw_gradient, dtype=np.float64)
    if not math.isfinite(value):
        raise ValueError("readout callback returned a non-finite scalar")
    if gradient.shape != states.shape or not np.isfinite(gradient).all():
        raise ValueError("readout callback gradient must be finite and match states")
    return value, gradient


def integrate_multi_position_effect(
    *,
    sample_id: str,
    start_states: Any,
    end_states: Any,
    projector: Any,
    readout_and_gradient: ReadoutAndGradient,
) -> MultiPositionIGResult:
    """Decompose a final-state straight path using each position's own delta."""

    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("IG sample_id must be non-empty")
    start = _readonly_float_array(
        start_states,
        name="start_states",
        dimensions=2,
        dtype=np.float64,
    )
    end = _readonly_float_array(
        end_states,
        name="end_states",
        dimensions=2,
        dtype=np.float64,
    )
    if start.shape != end.shape or start.shape[0] < 1 or start.shape[1] < 1:
        raise ValueError("IG endpoint states must have the same non-empty [Q,H] shape")
    projection = np.asarray(projector, dtype=np.float64)
    hidden = int(start.shape[1])
    if projection.shape != (hidden, hidden) or not np.isfinite(projection).all():
        raise ValueError("IG projector must be a finite H by H matrix")
    if not np.allclose(projection, projection.T, rtol=1e-7, atol=1e-9) or not np.allclose(
        projection @ projection,
        projection,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("IG projector must be symmetric and idempotent")
    start_value, _ = _validated_readout(readout_and_gradient, start)
    end_value, _ = _validated_readout(readout_and_gradient, end)
    true_effect = end_value - start_value
    absolute_tolerance = 1e-6 * max(1.0, abs(start_value), abs(end_value))
    allowed = (
        absolute_tolerance
        if abs(true_effect) <= absolute_tolerance
        else IG_RELATIVE_REMAINDER_LIMIT * abs(true_effect)
    )
    delta = end - start
    within_delta = delta @ projection
    outside_delta = delta - within_delta
    last_result: MultiPositionIGResult | None = None
    attempted: list[int] = []
    for order in GAUSS_LEGENDRE_ORDERS:
        attempted.append(order)
        nodes, weights = gauss_legendre_nodes_weights(order)
        positions = 0.5 * (np.asarray(nodes, dtype=np.float64) + 1.0)
        quadrature_weights = 0.5 * np.asarray(weights, dtype=np.float64)
        within_values = np.zeros((start.shape[0], order), dtype=np.float64)
        outside_values = np.zeros((start.shape[0], order), dtype=np.float64)
        for node_index, position in enumerate(positions):
            point = start + float(position) * delta
            _, gradient = _validated_readout(readout_and_gradient, point)
            within_values[:, node_index] = np.sum(gradient * within_delta, axis=1)
            outside_values[:, node_index] = np.sum(gradient * outside_delta, axis=1)
        position_within = within_values @ quadrature_weights
        position_outside = outside_values @ quadrature_weights
        within_effect = float(position_within.sum())
        outside_effect = float(position_outside.sum())
        remainder = float(true_effect - within_effect - outside_effect)
        relative_error = abs(remainder) / max(abs(true_effect), absolute_tolerance)
        tokenwise = tuple(
            PositionIntegratedEffect(
                position_index=index,
                within_effect=float(position_within[index]),
                outside_effect=float(position_outside[index]),
                reconstructed_effect=float(position_within[index] + position_outside[index]),
            )
            for index in range(int(start.shape[0]))
        )
        cumulative_within = tuple(float(value) for value in np.cumsum(position_within))
        cumulative_outside = tuple(float(value) for value in np.cumsum(position_outside))
        passed = abs(remainder) <= allowed
        reason = "reconstruction_passed" if passed else f"reconstruction_failed_at_order_{order}"
        last_result = MultiPositionIGResult(
            sample_id=sample_id,
            true_effect=true_effect,
            within_effect=within_effect,
            outside_effect=outside_effect,
            numerical_remainder=remainder,
            relative_reconstruction_error=relative_error,
            allowed_remainder=allowed,
            order=order,
            orders_attempted=tuple(attempted),
            passed=passed,
            reason=reason,
            tokenwise=tokenwise,
            cumulative_within_effects=cumulative_within,
            cumulative_outside_effects=cumulative_outside,
        )
        if passed:
            return last_result
    if last_result is None:  # pragma: no cover - the order schedule is frozen non-empty
        raise RuntimeError("frozen integration order schedule is empty")
    return last_result


@dataclass(frozen=True, slots=True)
class IGQualitySummary:
    sample_count: int
    passing_count: int
    pass_fraction: float
    required_fraction: float
    passed: bool


def evaluate_ig_quality(
    results: list[MultiPositionIGResult] | tuple[MultiPositionIGResult, ...],
) -> IGQualitySummary:
    """Require the frozen one-percent reconstruction bound in 99% of samples."""

    records = tuple(results)
    if not records:
        raise ValueError("IG quality evaluation requires non-empty results")
    sample_ids = tuple(result.sample_id for result in records)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("IG quality results contain duplicate sample identities")
    passing = sum(int(result.passed) for result in records)
    fraction = passing / len(records)
    return IGQualitySummary(
        sample_count=len(records),
        passing_count=passing,
        pass_fraction=fraction,
        required_fraction=IG_REQUIRED_PASS_FRACTION,
        passed=fraction >= IG_REQUIRED_PASS_FRACTION,
    )


@dataclass(frozen=True, slots=True)
class SinglePositionSensitivityResult:
    status: Literal["PASS", "REJECT_SINGLE_POSITION", "INCONCLUSIVE"]
    sign_agreement: float | None
    median_within_share_difference: float | None
    cumulative_outside_fraction: float | None
    multi_position_certificate_retained: bool


def _effect_sign(value: float, tolerance: float) -> int:
    if abs(value) <= tolerance:
        return 0
    return 1 if value > 0 else -1


def _within_share(result: MultiPositionIGResult) -> float | None:
    denominator = abs(result.within_effect) + abs(result.outside_effect)
    if denominator <= result.allowed_remainder:
        return None
    return abs(result.within_effect) / denominator


def evaluate_single_position_sensitivity(
    primary_results: list[MultiPositionIGResult] | tuple[MultiPositionIGResult, ...],
    single_position_results: list[MultiPositionIGResult] | tuple[MultiPositionIGResult, ...],
) -> SinglePositionSensitivityResult:
    """Gate only the single-position claim; never erase a valid multi-position result."""

    primary = tuple(primary_results)
    single = tuple(single_position_results)
    if not primary or len(primary) != len(single):
        raise ValueError("sensitivity results must be equally sized and non-empty")
    primary_by_id = {result.sample_id: result for result in primary}
    single_by_id = {result.sample_id: result for result in single}
    if len(primary_by_id) != len(primary) or len(single_by_id) != len(single):
        raise ValueError("sensitivity results contain duplicate sample identities")
    if set(primary_by_id) != set(single_by_id):
        raise ValueError("primary and single-position sample identities must match")
    ordered_ids = tuple(sorted(primary_by_id))
    if any(
        not primary_by_id[sample_id].passed or not single_by_id[sample_id].passed
        for sample_id in ordered_ids
    ):
        return SinglePositionSensitivityResult(
            status="INCONCLUSIVE",
            sign_agreement=None,
            median_within_share_difference=None,
            cumulative_outside_fraction=None,
            multi_position_certificate_retained=True,
        )
    signs: list[bool] = []
    share_differences: list[float] = []
    for sample_id in ordered_ids:
        multi = primary_by_id[sample_id]
        one = single_by_id[sample_id]
        tolerance = max(multi.allowed_remainder, one.allowed_remainder)
        signs.append(
            _effect_sign(multi.true_effect, tolerance) == _effect_sign(one.true_effect, tolerance)
        )
        multi_share = _within_share(multi)
        one_share = _within_share(one)
        if multi_share is None or one_share is None:
            return SinglePositionSensitivityResult(
                status="INCONCLUSIVE",
                sign_agreement=None,
                median_within_share_difference=None,
                cumulative_outside_fraction=None,
                multi_position_certificate_retained=True,
            )
        share_differences.append(abs(multi_share - one_share))
    true_denominator = sum(abs(primary_by_id[item].true_effect) for item in ordered_ids)
    if true_denominator <= 0.0:
        return SinglePositionSensitivityResult(
            status="INCONCLUSIVE",
            sign_agreement=None,
            median_within_share_difference=None,
            cumulative_outside_fraction=None,
            multi_position_certificate_retained=True,
        )
    sign_agreement = sum(signs) / len(signs)
    share_difference = float(statistics.median(share_differences))
    outside_fraction = (
        sum(abs(primary_by_id[item].outside_effect) for item in ordered_ids) / true_denominator
    )
    passed = sign_agreement >= 0.90 and share_difference <= 0.20 and outside_fraction <= 0.10
    return SinglePositionSensitivityResult(
        status="PASS" if passed else "REJECT_SINGLE_POSITION",
        sign_agreement=sign_agreement,
        median_within_share_difference=share_difference,
        cumulative_outside_fraction=outside_fraction,
        multi_position_certificate_retained=True,
    )
