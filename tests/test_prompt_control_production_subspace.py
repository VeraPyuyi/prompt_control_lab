from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_analysis import (
    CalibrationDeltaObservation,
    ProductionAnalysisPlan,
    build_analysis_plan,
    observe_calibration_delta,
)
from promptcontrollab.prompt_control_production_data import (
    ECQA_DATASET,
    GenerationProtocol,
    ProductionItem,
    ProductionManifest,
    SourceCoordinate,
    dataset_requests,
)
from promptcontrollab.prompt_control_production_subspace import (
    PRODUCTION_RANK_GRID,
    CrossFittedProductionSubspace,
    ProductionSubspaceMomentSnapshot,
    RankCrossValidationCandidate,
    create_production_subspace_accumulator,
    fit_cross_fitted_production_subspace,
    restore_production_subspace_accumulator,
    select_one_se_rank,
    validate_cross_fitted_production_subspace,
)

_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}


def _plan() -> ProductionAnalysisPlan:
    pools: dict[str, tuple[ProductionItem, ...]] = {}
    row = 0
    for pool, count in _POOL_COUNTS.items():
        items = []
        for index in range(count):
            items.append(
                ProductionItem(
                    item_id=f"ecqa:{pool}:{index:03d}",
                    task="ecqa",
                    source=SourceCoordinate(ECQA_DATASET, None, "validation", row),
                    prompt=f"question {row}",
                    gold="A",
                    canonical_answer="A",
                    stratum="A",
                )
            )
            row += 1
        pools[pool] = tuple(items)
    manifest = ProductionManifest(
        task="ecqa",
        split_seed=20260828,
        source_requests=dataset_requests("ecqa"),
        pools=pools,
        exclusions={},
        generation=GenerationProtocol(max_new_tokens=8),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )
    return build_analysis_plan(manifest)


def _canonical_deltas(
    plan: ProductionAnalysisPlan,
    *,
    hidden_dimension: int = 40,
    positions: int = 2,
    rank_one: bool = False,
) -> Iterator[CalibrationDeltaObservation]:
    core = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    for draw_id in range(32):
        for item_index, handle in enumerate(core):
            for position_index in range(positions):
                delta = np.zeros(hidden_dimension, dtype=np.float32)
                coordinate = 0 if rank_one else (draw_id + item_index + position_index) % 40
                delta[coordinate] = np.float32(1.0 + (item_index % 7) * 0.05)
                yield observe_calibration_delta(
                    handle,
                    draw_id=draw_id,
                    position_index=position_index,
                    delta=delta,
                )


def test_crossfit_consumes_once_groups_items_and_returns_immutable_arrays() -> None:
    plan = _plan()

    class SinglePass:
        def __init__(self) -> None:
            self.calls = 0

        def __iter__(self) -> Iterator[CalibrationDeltaObservation]:
            self.calls += 1
            if self.calls != 1:
                raise AssertionError("calibration deltas were iterated more than once")
            yield from _canonical_deltas(plan)

    stream = SinglePass()
    result = fit_cross_fitted_production_subspace(
        plan,
        stream,
        hidden_dimension=40,
    )

    assert stream.calls == 1
    assert result.rank in PRODUCTION_RANK_GRID
    assert result.observation_count == 32 * 168 * 2
    assert result.basis.shape == (40, result.rank)
    assert result.projector.shape == (40, 40)
    assert result.second_moment.shape == (40, 40)
    assert result.spectrum.shape == (40,)
    assert result.basis.flags.writeable is False
    assert result.projector.flags.writeable is False
    assert result.second_moment.flags.writeable is False
    assert result.spectrum.flags.writeable is False
    validation_groups = [set(fold.validation_item_ids) for fold in result.folds]
    assert len(validation_groups) == 5
    assert set.union(*validation_groups) == {
        handle.item_id for handle in plan.handles if handle.role == "calibration_core"
    }
    assert all(
        left.isdisjoint(right)
        for index, left in enumerate(validation_groups)
        for right in validation_groups[index + 1 :]
    )
    validate_cross_fitted_production_subspace(result, plan)
    with pytest.raises(ValueError, match="selected analysis plan"):
        validate_cross_fitted_production_subspace(result, _plan())
    with pytest.raises(TypeError, match="must be fitted"):
        CrossFittedProductionSubspace()


def test_one_se_uses_best_candidates_se_then_selects_smallest_rank() -> None:
    candidates = (
        RankCrossValidationCandidate(rank=1, mean_residual=0.25, standard_error=0.01),
        RankCrossValidationCandidate(rank=2, mean_residual=0.205, standard_error=0.01),
        RankCrossValidationCandidate(rank=4, mean_residual=0.20, standard_error=0.02),
    )

    selected = select_one_se_rank(candidates)

    assert selected.rank == 2
    assert PRODUCTION_RANK_GRID == (1, 2, 4, 8, 16, 32)


def test_crossfit_rejects_noncanonical_positions_and_foreign_plan_handles() -> None:
    plan = _plan()
    core = tuple(handle for handle in plan.handles if handle.role == "calibration_core")

    def wrong_position() -> Iterator[CalibrationDeltaObservation]:
        yield observe_calibration_delta(
            core[0],
            draw_id=0,
            position_index=1,
            delta=np.ones(40, dtype=np.float32),
        )

    with pytest.raises(ValueError, match="canonical draw/item/position"):
        fit_cross_fitted_production_subspace(plan, wrong_position(), hidden_dimension=40)

    foreign_plan = _plan()
    with pytest.raises(ValueError, match="selected plan"):
        fit_cross_fitted_production_subspace(
            foreign_plan,
            _canonical_deltas(plan),
            hidden_dimension=40,
        )
    with pytest.raises(ValueError, match="positive integer"):
        fit_cross_fitted_production_subspace(
            plan,
            _canonical_deltas(plan),
            hidden_dimension=True,
        )


def test_crossfit_fails_closed_when_fold_training_moment_lacks_rank_32() -> None:
    plan = _plan()

    with pytest.raises(ValueError, match="numerical rank"):
        fit_cross_fitted_production_subspace(
            plan,
            _canonical_deltas(plan, rank_one=True),
            hidden_dimension=40,
        )


def test_resumable_accumulator_matches_single_pass_factory() -> None:
    plan = _plan()
    observations = tuple(_canonical_deltas(plan))
    expected = fit_cross_fitted_production_subspace(
        plan,
        iter(observations),
        hidden_dimension=40,
    )
    accumulator = create_production_subspace_accumulator(plan, hidden_dimension=40)
    per_draw = 168 * 2
    for draw_id in range(11):
        start = draw_id * per_draw
        accumulator.add_complete_draw(draw_id, iter(observations[start : start + per_draw]))
    snapshot = accumulator.snapshot()
    assert isinstance(snapshot, ProductionSubspaceMomentSnapshot)
    assert snapshot.completed_draws == 11

    restored = restore_production_subspace_accumulator(
        plan,
        hidden_dimension=40,
        snapshot=snapshot,
    )
    for draw_id in range(11, 32):
        start = draw_id * per_draw
        restored.add_complete_draw(draw_id, iter(observations[start : start + per_draw]))
    actual = restored.finalize()

    assert actual.rank == expected.rank
    assert actual.observation_count == expected.observation_count
    np.testing.assert_allclose(actual.second_moment, expected.second_moment)
    np.testing.assert_allclose(actual.projector, expected.projector)
    assert actual.candidates == expected.candidates


def test_resumable_accumulator_rejects_partial_or_out_of_order_draw() -> None:
    plan = _plan()
    observations = tuple(_canonical_deltas(plan))
    accumulator = create_production_subspace_accumulator(plan, hidden_dimension=40)

    with pytest.raises(ValueError, match="complete canonical draw"):
        accumulator.add_complete_draw(0, iter(observations[:17]))
    accumulator = create_production_subspace_accumulator(plan, hidden_dimension=40)
    with pytest.raises(ValueError, match="next canonical draw"):
        accumulator.add_complete_draw(1, iter(observations[: 168 * 2]))
