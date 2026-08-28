"""Fail-closed production analysis primitives for the ICLR27 protocol.

The v2 Pilot deliberately remains separate.  This module binds analysis rows
to a validated v3 production manifest, selects only real trained-run pairs,
streams the shared-hidden-space second moment, and performs position-specific
integrated-gradient reconstruction along the final-state straight path.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import combinations
from numbers import Integral
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionItem,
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
_ANALYSIS_PLAN_AUTHORITY = object()
_OBSERVATION_AUTHORITY = object()
_IG_SAMPLE_AUTHORITY = object()
_IG_RESULT_AUTHORITY = object()


def _immutable_float_array(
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
    converted = np.ascontiguousarray(array, dtype=dtype)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain only finite values")
    immutable = np.frombuffer(converted.tobytes(order="C"), dtype=converted.dtype).reshape(
        converted.shape
    )
    if immutable.flags.writeable:  # pragma: no cover - bytes-backed arrays are read-only
        raise RuntimeError(f"{name} immutable snapshot unexpectedly remained writable")
    return immutable


@dataclass(frozen=True, slots=True, init=False)
class AnalysisItemHandle:
    """A pre-execution, manifest-derived handle that cannot be renamed."""

    item: ProductionItem
    role: AnalysisRole
    ordinal: int
    _plan_token: object = field(repr=False, compare=False)
    _handle_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("analysis handles must be allocated by a production plan")

    @property
    def item_id(self) -> str:
        return self.item.item_id


@dataclass(frozen=True, slots=True, init=False)
class ProductionAnalysisPlan:
    """The exact 500 analysis handles allocated before any model execution."""

    manifest: ProductionManifest
    handles: tuple[AnalysisItemHandle, ...]
    _plan_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("analysis plans must be allocated from a manifest")

    @property
    def selection_handles(self) -> tuple[AnalysisItemHandle, ...]:
        return tuple(handle for handle in self.handles if handle.role != "fully_heldout")

    @property
    def heldout_handles(self) -> tuple[AnalysisItemHandle, ...]:
        return tuple(handle for handle in self.handles if handle.role == "fully_heldout")


def build_analysis_plan(manifest: ProductionManifest) -> ProductionAnalysisPlan:
    """Allocate private handles from the immutable manifest before execution."""

    if not isinstance(manifest, ProductionManifest):
        raise TypeError("analysis plan requires a verified ProductionManifest")
    plan_token = object()
    handles: list[AnalysisItemHandle] = []
    ordinal = 0
    for role in _ANALYSIS_ROLES:
        for item in manifest.pools[role]:
            handle = object.__new__(AnalysisItemHandle)
            for name, value in {
                "item": item,
                "role": role,
                "ordinal": ordinal,
                "_plan_token": plan_token,
                "_handle_token": object(),
                "_authority": _ANALYSIS_PLAN_AUTHORITY,
            }.items():
                object.__setattr__(handle, name, value)
            handles.append(handle)
            ordinal += 1
    plan = object.__new__(ProductionAnalysisPlan)
    for name, value in {
        "manifest": manifest,
        "handles": tuple(handles),
        "_plan_token": plan_token,
        "_authority": _ANALYSIS_PLAN_AUTHORITY,
    }.items():
        object.__setattr__(plan, name, value)
    if len(plan.selection_handles) != TOST_ITEMS or len(plan.heldout_handles) != 200:
        raise ValueError("analysis plan role counts do not match the frozen protocol")
    return plan


@dataclass(frozen=True, slots=True, init=False)
class RunItemObservation:
    """One controlled observation bound to a preallocated item handle."""

    handle: AnalysisItemHandle
    token_normalized_loss: float
    readout_value: float
    final_readout_states: NDArray[Any]
    strict_parseable: bool
    normalized_parseable: bool
    conditional_correctness: float | None
    overall_behavior_risk: float
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("run observations must be created by observe_run_item")

    @property
    def item_id(self) -> str:
        return self.handle.item_id

    @property
    def role(self) -> AnalysisRole:
        return self.handle.role


def observe_run_item(
    handle: AnalysisItemHandle,
    *,
    token_normalized_loss: float,
    readout_value: float,
    final_readout_states: Any,
    strict_parseable: bool,
    normalized_parseable: bool,
    conditional_correctness: float | None,
    overall_behavior_risk: float,
) -> RunItemObservation:
    """Create one immutable observation from its pre-execution handle."""

    if not isinstance(handle, AnalysisItemHandle) or (
        handle._authority is not _ANALYSIS_PLAN_AUTHORITY
    ):
        raise ValueError("run observation requires a valid analysis item handle")
    numeric = (float(token_normalized_loss), float(readout_value))
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("loss and readout values must be finite")
    if not isinstance(strict_parseable, bool) or not isinstance(normalized_parseable, bool):
        raise ValueError("parseability flags must be booleans")
    if strict_parseable and not normalized_parseable:
        raise ValueError("strict parseability implies normalized parseability")
    conditional = conditional_correctness
    if normalized_parseable:
        if conditional is None or not math.isfinite(float(conditional)):
            raise ValueError("conditional_correctness is required for a parseable answer")
        if not 0.0 <= float(conditional) <= 1.0:
            raise ValueError("conditional_correctness must lie in [0, 1]")
        conditional = float(conditional)
    elif conditional is not None:
        raise ValueError("conditional_correctness must be null for an unparseable answer")
    risk = float(overall_behavior_risk)
    if not math.isfinite(risk) or not 0.0 <= risk <= 1.0:
        raise ValueError("overall_behavior_risk must lie in [0, 1]")
    raw_states = np.asarray(final_readout_states)
    if raw_states.dtype != np.float32:
        raise ValueError("final_readout_states must use float32")
    states = _immutable_float_array(
        raw_states,
        name="final_readout_states",
        dimensions=2,
    )
    if states.shape[0] < 1 or states.shape[1] < 1:
        raise ValueError("final_readout_states must contain positions and hidden units")
    observation = object.__new__(RunItemObservation)
    values: dict[str, Any] = {
        "handle": handle,
        "token_normalized_loss": numeric[0],
        "readout_value": numeric[1],
        "final_readout_states": states,
        "strict_parseable": strict_parseable,
        "normalized_parseable": normalized_parseable,
        "conditional_correctness": conditional,
        "overall_behavior_risk": risk,
        "_authority": _OBSERVATION_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(observation, name, value)
    return observation


@dataclass(frozen=True, slots=True)
class VerifiedProductionRun:
    """A complete 500-item analysis view bound to one immutable manifest."""

    model_id: str
    task: str
    seed: int
    prompt: NDArray[Any]
    all_observations: tuple[RunItemObservation, ...]
    _plan: ProductionAnalysisPlan = field(repr=False, compare=False)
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
        return self._plan.manifest

    @property
    def plan(self) -> ProductionAnalysisPlan:
        return self._plan


def build_verified_run(
    plan: ProductionAnalysisPlan,
    *,
    model_id: str,
    seed: int,
    prompt: Any,
    observations: list[RunItemObservation] | tuple[RunItemObservation, ...],
) -> VerifiedProductionRun:
    """Bind a run to the exact 500 analysis items of one production manifest."""

    if not isinstance(plan, ProductionAnalysisPlan) or (
        plan._authority is not _ANALYSIS_PLAN_AUTHORITY
    ):
        raise TypeError("production run requires a verified ProductionAnalysisPlan")
    manifest = plan.manifest
    if model_id not in _SUPPORTED_MODELS or model_id not in manifest.model_ids:
        raise ValueError("run model_id is outside the frozen production panel")
    if isinstance(seed, bool) or seed not in EXPANDED_SEEDS:
        raise ValueError("run seed is outside 2101-2116")
    raw_prompt = np.asarray(prompt)
    if raw_prompt.dtype != np.float32:
        raise ValueError("production prompt must use float32")
    prompt_array = _immutable_float_array(raw_prompt, name="prompt", dimensions=2)
    if prompt_array.shape[0] != PRODUCTION_PROMPT_LENGTH:
        raise ValueError("production prompt length must equal eight")

    records = tuple(observations)
    expected_tokens = {handle._handle_token for handle in plan.handles}
    actual_tokens = {record.handle._handle_token for record in records}
    if len(records) != len(plan.handles) or actual_tokens != expected_tokens:
        raise ValueError("run observations must contain exactly the 500 analysis items")
    if len(actual_tokens) != len(records):
        raise ValueError("run observations contain duplicate item handles")
    if any(
        record._authority is not _OBSERVATION_AUTHORITY
        or record.handle._plan_token is not plan._plan_token
        for record in records
    ):
        raise ValueError("run observations are not bound to the selected analysis plan")
    by_token = {record.handle._handle_token: record for record in records}
    hidden_dimension = int(prompt_array.shape[1])
    ordered: list[RunItemObservation] = []
    for handle in plan.handles:
        record = by_token[handle._handle_token]
        if int(record.final_readout_states.shape[1]) != hidden_dimension:
            raise ValueError("run state hidden size does not match the prompt")
        ordered.append(record)
    run = VerifiedProductionRun(
        model_id=model_id,
        task=manifest.task,
        seed=int(seed),
        prompt=prompt_array,
        all_observations=tuple(ordered),
        _plan=plan,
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
    plan: ProductionAnalysisPlan,
    runs: list[VerifiedProductionRun] | tuple[VerifiedProductionRun, ...],
) -> ProductionPairSelection:
    """Run the frozen 300-item TOST on every real unordered run pair."""

    if not isinstance(plan, ProductionAnalysisPlan) or (
        plan._authority is not _ANALYSIS_PLAN_AUTHORITY
    ):
        raise TypeError("pair selection requires a verified ProductionAnalysisPlan")
    manifest = plan.manifest
    records = tuple(runs)
    seeds = tuple(sorted(run.seed for run in records))
    if seeds not in {STAGE_ONE_SEEDS, EXPANDED_SEEDS}:
        raise ValueError("runs must cover one complete frozen stage seed set")
    if len(set(seeds)) != len(seeds):
        raise ValueError("production run seeds must be unique")
    if any(run.plan is not plan for run in records):
        raise ValueError("every run must be bound to the selected analysis plan")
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


@dataclass(frozen=True, slots=True, init=False)
class CalibrationDeltaObservation:
    """One token-position state delta from one declared calibration draw."""

    handle: AnalysisItemHandle
    draw_id: int
    position_index: int
    delta: NDArray[Any]
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("calibration deltas must be created by observe_calibration_delta")

    @property
    def item_id(self) -> str:
        return self.handle.item_id


def observe_calibration_delta(
    handle: AnalysisItemHandle,
    *,
    draw_id: int,
    position_index: int,
    delta: Any,
) -> CalibrationDeltaObservation:
    """Bind one state delta to a calibration-core handle and strict integer indices."""

    if not isinstance(handle, AnalysisItemHandle) or handle.role != "calibration_core":
        raise ValueError("calibration delta handle must belong to calibration_core")
    if isinstance(draw_id, bool) or not isinstance(draw_id, Integral):
        raise ValueError("draw_id must be an integer in [0, 31]")
    if not 0 <= int(draw_id) < CALIBRATION_RANDOM_DRAWS:
        raise ValueError("draw_id must be an integer in [0, 31]")
    if isinstance(position_index, bool) or not isinstance(position_index, Integral):
        raise ValueError("position_index must be a non-negative integer")
    if int(position_index) < 0:
        raise ValueError("position_index must be a non-negative integer")
    raw_delta = np.asarray(delta)
    if raw_delta.dtype != np.float32:
        raise ValueError("calibration delta must use float32")
    immutable_delta = _immutable_float_array(
        raw_delta,
        name="calibration delta",
        dimensions=1,
    )
    if immutable_delta.shape[0] < 1:
        raise ValueError("calibration delta hidden dimension must be positive")
    observation = object.__new__(CalibrationDeltaObservation)
    values: dict[str, Any] = {
        "handle": handle,
        "draw_id": int(draw_id),
        "position_index": int(position_index),
        "delta": immutable_delta,
        "_authority": _OBSERVATION_AUTHORITY,
    }
    for name, value in values.items():
        object.__setattr__(observation, name, value)
    return observation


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
        return _immutable_float_array(
            self._sum / self._count,
            name="second_moment",
            dimensions=2,
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class UncenteredMomentResult:
    second_moment: NDArray[np.float64]
    observation_count: int
    draw_item_pair_count: int
    state_dimension: int
    weighting: Literal["token_position_equal_weight"]
    update_block_size: int
    matrix_update_count: int


def fit_streaming_uncentered_moment(
    plan: ProductionAnalysisPlan,
    observations: Iterable[CalibrationDeltaObservation],
    *,
    hidden_dimension: int,
    update_block_size: int = 256,
) -> UncenteredMomentResult:
    """Consume canonical draw/item/position order with O(H^2 + block*H) memory.

    Each token position receives equal weight.  The caller must yield records in
    draw-major, manifest-item-major, position-major order; this permits complete
    design validation without retaining O(number-of-token-observations) metadata.
    """

    if not isinstance(plan, ProductionAnalysisPlan):
        raise TypeError("streaming moment requires a verified ProductionAnalysisPlan")
    if not isinstance(update_block_size, Integral) or isinstance(update_block_size, bool):
        raise ValueError("update_block_size must be a positive integer")
    update_block_size_value = int(update_block_size)
    if update_block_size_value < 1:
        raise ValueError("update_block_size must be a positive integer")
    core_handles = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    if len(core_handles) != CALIBRATION_CORE_ITEMS:
        raise ValueError("manifest must contain 168 calibration_core items")
    accumulator = StreamingUncenteredMoment(hidden_dimension)
    buffer: list[NDArray[Any]] = []
    matrix_updates = 0
    expected_position_counts: list[int | None] = [None] * CALIBRATION_CORE_ITEMS
    observations_seen = 0

    def flush() -> None:
        nonlocal matrix_updates
        if buffer:
            accumulator.update(np.stack(buffer, axis=0))
            buffer.clear()
            matrix_updates += 1

    def validate_observation(observation: object) -> CalibrationDeltaObservation:
        if not isinstance(observation, CalibrationDeltaObservation) or (
            observation._authority is not _OBSERVATION_AUTHORITY
        ):
            raise TypeError("calibration observations must use the declared record type")
        if observation.handle._plan_token is not plan._plan_token:
            raise ValueError("moment observations must be bound to the selected plan")
        if observation.handle.role != "calibration_core":
            raise ValueError("moment observations must belong to calibration_core")
        if int(observation.delta.shape[0]) != hidden_dimension:
            raise ValueError("calibration delta hidden dimension is inconsistent")
        return observation

    iterator = iter(observations)
    try:
        pending: CalibrationDeltaObservation | None = validate_observation(next(iterator))
    except StopIteration as error:
        raise ValueError("moment requires exactly 32 draws x 168 calibration-core items") from error
    for draw_id in range(CALIBRATION_RANDOM_DRAWS):
        for item_index, expected_handle in enumerate(core_handles):
            position = 0
            while (
                pending is not None
                and pending.draw_id == draw_id
                and pending.handle._handle_token is expected_handle._handle_token
            ):
                if pending.position_index != position:
                    raise ValueError(
                        "moment observations must use canonical draw/item/position order"
                    )
                buffer.append(pending.delta)
                observations_seen += 1
                position += 1
                if len(buffer) >= update_block_size_value:
                    flush()
                try:
                    pending = validate_observation(next(iterator))
                except StopIteration:
                    pending = None
            if position == 0:
                raise ValueError("moment requires exactly 32 draws x 168 calibration-core items")
            expected_count = expected_position_counts[item_index]
            if expected_count is None:
                expected_position_counts[item_index] = position
            elif position != expected_count:
                raise ValueError(
                    "all calibration draws for an item must use the same scored position set"
                )
            if pending is not None:
                next_item_index = item_index + 1
                next_draw = draw_id
                if next_item_index == CALIBRATION_CORE_ITEMS:
                    next_item_index = 0
                    next_draw += 1
                if next_draw < CALIBRATION_RANDOM_DRAWS and (
                    pending.draw_id != next_draw
                    or pending.handle._handle_token
                    is not core_handles[next_item_index]._handle_token
                ):
                    raise ValueError(
                        "moment observations must use canonical draw/item/position order"
                    )

    flush()
    if pending is not None:
        raise ValueError("moment requires exactly 32 draws x 168 calibration-core items")
    return UncenteredMomentResult(
        second_moment=accumulator.second_moment(),
        observation_count=observations_seen,
        draw_item_pair_count=CALIBRATION_RANDOM_DRAWS * CALIBRATION_CORE_ITEMS,
        state_dimension=int(hidden_dimension),
        weighting="token_position_equal_weight",
        update_block_size=update_block_size_value,
        matrix_update_count=matrix_updates,
    )


@dataclass(frozen=True, slots=True)
class PositionIntegratedEffect:
    position_index: int
    within_effect: float
    outside_effect: float
    reconstructed_effect: float


@dataclass(frozen=True, slots=True, init=False)
class IGSampleHandle:
    """A predeclared pair/item/readout coordinate for one IG computation."""

    pair_id: str
    item_handle: AnalysisItemHandle
    readout_view: Literal["multi_position", "pre_answer"]
    _sample_token: object = field(repr=False, compare=False)
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("IG sample handles must be predeclared")

    @property
    def sample_id(self) -> str:
        return f"{self.pair_id}:{self.item_handle.item_id}:{self.readout_view}"


def declare_ig_samples(
    plan: ProductionAnalysisPlan,
    coordinates: Iterable[tuple[str, str, Literal["multi_position", "pre_answer"]]],
) -> tuple[IGSampleHandle, ...]:
    """Predeclare the exact sample set before evaluating any IG outcome."""

    if not isinstance(plan, ProductionAnalysisPlan):
        raise TypeError("IG samples require a verified ProductionAnalysisPlan")
    by_id = {handle.item_id: handle for handle in plan.handles}
    declared: list[IGSampleHandle] = []
    seen: set[tuple[str, str, str]] = set()
    for pair_id, item_id, readout_view in coordinates:
        parts = pair_id.split("-")
        if len(parts) != 2 or not all(part.isdecimal() for part in parts):
            raise ValueError("IG pair_id must name two frozen training seeds")
        left_seed, right_seed = (int(part) for part in parts)
        if left_seed not in EXPANDED_SEEDS or right_seed not in EXPANDED_SEEDS:
            raise ValueError("IG pair seeds are outside the frozen seed panel")
        if left_seed >= right_seed:
            raise ValueError("IG pair_id must use ascending distinct seeds")
        handle = by_id.get(item_id)
        if handle is None:
            raise ValueError("IG item_id is outside the production analysis plan")
        if readout_view not in {"multi_position", "pre_answer"}:
            raise ValueError("IG readout_view is unsupported")
        key = (pair_id, item_id, readout_view)
        if key in seen:
            raise ValueError("IG sample coordinates must be unique")
        seen.add(key)
        sample = object.__new__(IGSampleHandle)
        for name, value in {
            "pair_id": pair_id,
            "item_handle": handle,
            "readout_view": readout_view,
            "_sample_token": object(),
            "_authority": _IG_SAMPLE_AUTHORITY,
        }.items():
            object.__setattr__(sample, name, value)
        declared.append(sample)
    if not declared:
        raise ValueError("IG sample declaration must be non-empty")
    return tuple(declared)


@dataclass(frozen=True, slots=True, init=False)
class MultiPositionIGResult:
    sample_handle: IGSampleHandle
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
    _authority: object = field(repr=False, compare=False)

    def __init__(self) -> None:
        raise TypeError("IG results can only be created by the production integrator")

    @property
    def sample_id(self) -> str:
        return self.sample_handle.sample_id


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
    sample_handle: IGSampleHandle,
    start_states: Any,
    end_states: Any,
    projector: Any,
    readout_and_gradient: ReadoutAndGradient,
) -> MultiPositionIGResult:
    """Decompose a final-state straight path using each position's own delta."""

    if not isinstance(sample_handle, IGSampleHandle) or (
        sample_handle._authority is not _IG_SAMPLE_AUTHORITY
    ):
        raise ValueError("IG integration requires a predeclared sample handle")
    start = _immutable_float_array(
        start_states,
        name="start_states",
        dimensions=2,
        dtype=np.float64,
    )
    end = _immutable_float_array(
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
    if not math.isfinite(true_effect):
        raise ValueError("IG endpoint difference is non-finite")
    absolute_tolerance = 1e-6 * max(1.0, abs(start_value), abs(end_value))
    allowed = (
        absolute_tolerance
        if abs(true_effect) <= absolute_tolerance
        else IG_RELATIVE_REMAINDER_LIMIT * abs(true_effect)
    )
    if not math.isfinite(absolute_tolerance) or not math.isfinite(allowed):
        raise ValueError("IG reconstruction tolerance is non-finite")
    delta = end - start
    if not np.isfinite(delta).all():
        raise ValueError("IG state delta is non-finite")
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
        if not np.isfinite(within_values).all() or not np.isfinite(outside_values).all():
            raise ValueError("IG path integrands are non-finite")
        position_within = within_values @ quadrature_weights
        position_outside = outside_values @ quadrature_weights
        within_effect = float(position_within.sum())
        outside_effect = float(position_outside.sum())
        remainder = float(true_effect - within_effect - outside_effect)
        relative_error = abs(remainder) / max(abs(true_effect), absolute_tolerance)
        derived_scalars = (
            within_effect,
            outside_effect,
            remainder,
            relative_error,
        )
        if not all(math.isfinite(value) for value in derived_scalars):
            raise ValueError("IG integrated effects are non-finite")
        with np.errstate(over="ignore", invalid="ignore"):
            position_reconstructed = position_within + position_outside
        if not np.isfinite(position_reconstructed).all():
            raise ValueError("IG tokenwise reconstructed effects are non-finite")
        tokenwise = tuple(
            PositionIntegratedEffect(
                position_index=index,
                within_effect=float(position_within[index]),
                outside_effect=float(position_outside[index]),
                reconstructed_effect=float(position_reconstructed[index]),
            )
            for index in range(int(start.shape[0]))
        )
        cumulative_within = tuple(float(value) for value in np.cumsum(position_within))
        cumulative_outside = tuple(float(value) for value in np.cumsum(position_outside))
        passed = abs(remainder) <= allowed
        reason = "reconstruction_passed" if passed else f"reconstruction_failed_at_order_{order}"
        if not all(math.isfinite(value) for value in (*cumulative_within, *cumulative_outside)):
            raise ValueError("IG cumulative effects are non-finite")
        last_result = _make_ig_result(
            sample_handle=sample_handle,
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


def _make_ig_result(**values: Any) -> MultiPositionIGResult:
    result = object.__new__(MultiPositionIGResult)
    for name, value in values.items():
        object.__setattr__(result, name, value)
    object.__setattr__(result, "_authority", _IG_RESULT_AUTHORITY)
    return result


@dataclass(frozen=True, slots=True)
class IGQualitySummary:
    sample_count: int
    passing_count: int
    pass_fraction: float
    required_fraction: float
    passed: bool


def evaluate_ig_quality(
    results: list[MultiPositionIGResult] | tuple[MultiPositionIGResult, ...],
    *,
    expected_samples: list[IGSampleHandle] | tuple[IGSampleHandle, ...],
) -> IGQualitySummary:
    """Require the frozen one-percent reconstruction bound in 99% of samples."""

    records = tuple(results)
    expected = tuple(expected_samples)
    if not records or not expected:
        raise ValueError("IG quality evaluation requires non-empty results")
    if any(
        not isinstance(sample, IGSampleHandle) or sample._authority is not _IG_SAMPLE_AUTHORITY
        for sample in expected
    ):
        raise ValueError("IG quality expected_samples contain an invalid handle")
    expected_tokens = {sample._sample_token for sample in expected}
    actual_tokens = {result.sample_handle._sample_token for result in records}
    if len(expected_tokens) != len(expected):
        raise ValueError("IG quality expected_samples contain duplicate handles")
    if len(actual_tokens) != len(records):
        raise ValueError("IG quality results contain duplicate sample handles")
    if actual_tokens != expected_tokens:
        raise ValueError("IG quality results do not match the predeclared sample set")
    if any(result._authority is not _IG_RESULT_AUTHORITY for result in records):
        raise ValueError("IG quality results were not created by the production integrator")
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

    def coordinate(result: MultiPositionIGResult) -> tuple[str, str]:
        return (result.sample_handle.pair_id, result.sample_handle.item_handle.item_id)

    if any(result._authority is not _IG_RESULT_AUTHORITY for result in (*primary, *single)):
        raise ValueError("sensitivity results must come from the production integrator")
    if any(result.sample_handle.readout_view != "multi_position" for result in primary):
        raise ValueError("primary sensitivity results must use multi_position readouts")
    if any(result.sample_handle.readout_view != "pre_answer" for result in single):
        raise ValueError("single-position sensitivity results must use pre_answer readouts")
    primary_by_id = {coordinate(result): result for result in primary}
    single_by_id = {coordinate(result): result for result in single}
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
