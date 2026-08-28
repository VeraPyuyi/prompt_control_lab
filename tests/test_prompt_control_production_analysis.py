from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_analysis import (
    CalibrationDeltaObservation,
    IGQualitySummary,
    ProductionAnalysisPlan,
    RunItemObservation,
    VerifiedProductionRun,
    build_analysis_plan,
    build_verified_run,
    declare_ig_samples,
    evaluate_ig_quality,
    evaluate_single_position_sensitivity,
    fit_streaming_uncentered_moment,
    integrate_multi_position_effect,
    observe_calibration_delta,
    observe_run_item,
    select_production_run_pairs,
)
from promptcontrollab.prompt_control_production_data import (
    ECQA_DATASET,
    GenerationProtocol,
    ProductionItem,
    ProductionManifest,
    SourceCoordinate,
    dataset_requests,
)
from promptcontrollab.prompt_control_statistics import paired_token_normalized_tost

_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}


def _manifest() -> ProductionManifest:
    pools: dict[str, tuple[ProductionItem, ...]] = {}
    row = 0
    for pool, count in _POOL_COUNTS.items():
        items: list[ProductionItem] = []
        for index in range(count):
            item_id = f"ecqa:{pool}:{index:03d}"
            items.append(
                ProductionItem(
                    item_id=item_id,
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
    return ProductionManifest(
        task="ecqa",
        split_seed=20260828,
        source_requests=dataset_requests("ecqa"),
        pools=pools,
        exclusions={},
        generation=GenerationProtocol(max_new_tokens=8),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )


def _run(
    plan: ProductionAnalysisPlan,
    seed: int,
    *,
    heldout_shift: float = 0.0,
    equivalent: bool = True,
) -> VerifiedProductionRun:
    coefficient = (seed - 2100) * 0.001
    observations: list[RunItemObservation] = []
    for index, handle in enumerate(plan.handles):
        role = handle.role
        if equivalent:
            loss = 1.0 + coefficient * (1.0 if index % 2 == 0 else -1.0)
        else:
            loss = 1.0 + coefficient
        if role == "fully_heldout":
            loss += heldout_shift
        observations.append(
            observe_run_item(
                handle,
                token_normalized_loss=loss,
                readout_value=coefficient + index * 1e-5,
                final_readout_states=np.asarray(
                    [[coefficient, float(index % 7)]], dtype=np.float32
                ),
                strict_parseable=True,
                normalized_parseable=True,
                conditional_correctness=1.0,
                overall_behavior_risk=0.0,
            )
        )
    return build_verified_run(
        plan,
        model_id=GRANITE_MODEL_ID,
        seed=seed,
        prompt=np.full((8, 2), coefficient, dtype=np.float32),
        observations=observations,
    )


def test_verified_run_is_manifest_bound_and_heldout_is_not_a_selection_view() -> None:
    manifest = _manifest()
    plan = build_analysis_plan(manifest)
    run = _run(plan, 2101)

    assert len(run.selection_observations) == 300
    assert len(run.heldout_observations) == 200
    assert not (
        {item.item_id for item in run.selection_observations}
        & {item.item_id for item in run.heldout_observations}
    )

    missing = list(run.all_observations[:-1])
    with pytest.raises(ValueError, match="exactly the 500 analysis items"):
        build_verified_run(
            plan,
            model_id=GRANITE_MODEL_ID,
            seed=2101,
            prompt=np.zeros((8, 2), dtype=np.float32),
            observations=missing,
        )


def test_pair_selection_uses_exact_300_items_and_lexicographic_actual_pairs() -> None:
    manifest = _manifest()
    plan = build_analysis_plan(manifest)
    runs = [_run(plan, seed) for seed in range(2101, 2109)]
    selection = select_production_run_pairs(plan, runs)

    assert len(selection.eligible_pairs) == 28
    assert [(pair.left_seed, pair.right_seed) for pair in selection.full_pairs] == [
        (2101, 2102),
        (2101, 2103),
        (2101, 2104),
    ]
    assert all(pair.tost.item_count == 300 for pair in selection.eligible_pairs)
    assert selection.needs_seed_expansion is False
    assert selection.scientific_status == "INCONCLUSIVE"

    changed_heldout = [
        _run(plan, seed, heldout_shift=float(seed) * 1000.0) for seed in range(2101, 2109)
    ]
    changed = select_production_run_pairs(plan, changed_heldout)
    assert [pair.tost for pair in changed.eligible_pairs] == [
        pair.tost for pair in selection.eligible_pairs
    ]


def test_pair_selection_requests_expansion_then_becomes_inconclusive() -> None:
    manifest = _manifest()
    plan = build_analysis_plan(manifest)
    stage_one = [_run(plan, seed, equivalent=False) for seed in range(2101, 2109)]
    stage_one_result = select_production_run_pairs(plan, stage_one)
    assert stage_one_result.eligible_pairs == ()
    assert stage_one_result.needs_seed_expansion is True
    assert stage_one_result.scientific_status == "INCONCLUSIVE"

    expanded = [_run(plan, seed, equivalent=False) for seed in range(2101, 2117)]
    expanded_result = select_production_run_pairs(plan, expanded)
    assert expanded_result.eligible_pairs == ()
    assert expanded_result.needs_seed_expansion is False
    assert expanded_result.scientific_status == "INCONCLUSIVE"

    with pytest.raises(ValueError, match="frozen stage seed set"):
        select_production_run_pairs(plan, stage_one[:-1])


def test_streaming_uncentered_moment_uses_shared_hidden_dimension() -> None:
    manifest = _manifest()
    plan = build_analysis_plan(manifest)
    core_handles = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    observations: list[CalibrationDeltaObservation] = []
    expected_sum = np.zeros((2, 2), dtype=np.float64)
    for draw in range(32):
        for item_index, handle in enumerate(core_handles):
            delta = np.asarray([draw + 1.0, (item_index % 5) - 2.0], dtype=np.float32)
            observations.append(
                observe_calibration_delta(
                    handle,
                    draw_id=draw,
                    position_index=0,
                    delta=delta,
                )
            )
            expected_sum += np.outer(delta, delta)

    result = fit_streaming_uncentered_moment(
        plan,
        observations,
        hidden_dimension=2,
    )
    assert result.observation_count == 32 * 168
    assert result.draw_item_pair_count == 32 * 168
    np.testing.assert_allclose(result.second_moment, expected_sum / (32 * 168))
    assert result.state_dimension == 2

    with pytest.raises(ValueError, match="32 draws x 168 calibration-core items"):
        fit_streaming_uncentered_moment(
            plan,
            observations[:-1],
            hidden_dimension=2,
        )

    with pytest.raises(ValueError, match="calibration_core"):
        observe_calibration_delta(
            plan.heldout_handles[0],
            draw_id=0,
            position_index=0,
            delta=np.ones(2, dtype=np.float32),
        )


def test_streaming_moment_requires_the_same_positions_for_all_draws_of_an_item() -> None:
    manifest = _manifest()
    plan = build_analysis_plan(manifest)
    core_handles = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    observations: list[CalibrationDeltaObservation] = []
    for draw in range(32):
        for handle in core_handles:
            positions = (0,) if draw == 0 and handle.item_id.endswith("000") else (0, 1)
            for position in positions:
                observations.append(
                    observe_calibration_delta(
                        handle,
                        draw_id=draw,
                        position_index=position,
                        delta=np.asarray([1.0, float(position)], dtype=np.float32),
                    )
                )
    with pytest.raises(ValueError, match="same scored position set"):
        fit_streaming_uncentered_moment(
            plan,
            observations,
            hidden_dimension=2,
        )


def _quadratic_readout(states: np.ndarray) -> tuple[float, np.ndarray]:
    values = np.asarray(states, dtype=np.float64)
    return float(0.5 * np.square(values).sum()), values.copy()


def _declared_samples(
    count: int,
    *,
    views: tuple[str, ...] = ("multi_position",),
):
    plan = build_analysis_plan(_manifest())
    coordinates = [
        ("2101-2102", plan.handles[index].item_id, view) for view in views for index in range(count)
    ]
    return plan, declare_ig_samples(plan, coordinates)


def test_multi_position_ig_uses_each_positions_own_delta() -> None:
    start = np.asarray([[1.0, 2.0], [3.0, -1.0]], dtype=np.float64)
    end = np.asarray([[2.0, 4.0], [1.0, 2.0]], dtype=np.float64)
    projector = np.diag([1.0, 0.0])
    _, samples = _declared_samples(1)

    result = integrate_multi_position_effect(
        sample_handle=samples[0],
        start_states=start,
        end_states=end,
        projector=projector,
        readout_and_gradient=_quadratic_readout,
    )

    delta = end - start
    midpoint = start + 0.5 * delta
    expected_within = float(np.sum(midpoint[:, 0] * delta[:, 0]))
    expected_outside = float(np.sum(midpoint[:, 1] * delta[:, 1]))
    assert result.passed is True
    assert result.order in (8, 16, 32, 64)
    assert result.within_effect == pytest.approx(expected_within)
    assert result.outside_effect == pytest.approx(expected_outside)
    assert sum(item.within_effect for item in result.tokenwise) == pytest.approx(
        result.within_effect
    )
    assert sum(item.outside_effect for item in result.tokenwise) == pytest.approx(
        result.outside_effect
    )


def test_multi_position_ig_near_zero_and_failed_reconstruction_are_fail_closed() -> None:
    start = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    end = np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    projector = np.eye(2)
    _, samples = _declared_samples(2)

    def linear(states: np.ndarray) -> tuple[float, np.ndarray]:
        return float(states[:, 0].sum()), np.tile([1.0, 0.0], (states.shape[0], 1))

    near_zero = integrate_multi_position_effect(
        sample_handle=samples[0],
        start_states=start,
        end_states=end,
        projector=projector,
        readout_and_gradient=linear,
    )
    assert near_zero.true_effect == pytest.approx(0.0)
    assert near_zero.passed is True
    assert abs(near_zero.numerical_remainder) <= near_zero.allowed_remainder

    def inconsistent(states: np.ndarray) -> tuple[float, np.ndarray]:
        return float(states[:, 0].sum()), np.zeros_like(states)

    failed = integrate_multi_position_effect(
        sample_handle=samples[1],
        start_states=np.zeros((2, 2)),
        end_states=np.ones((2, 2)),
        projector=projector,
        readout_and_gradient=inconsistent,
    )
    assert failed.passed is False
    assert failed.order == 64
    assert failed.reason == "reconstruction_failed_at_order_64"


def test_ig_absolute_tolerance_applies_only_when_the_true_effect_is_near_zero() -> None:
    start = np.zeros((1, 1), dtype=np.float64)
    end = np.ones((1, 1), dtype=np.float64)

    def five_percent_mismatch(states: np.ndarray) -> tuple[float, np.ndarray]:
        value = float(states[0, 0] * 1e-5)
        return value, np.asarray([[0.95e-5]], dtype=np.float64)

    _, samples = _declared_samples(1)
    result = integrate_multi_position_effect(
        sample_handle=samples[0],
        start_states=start,
        end_states=end,
        projector=np.eye(1),
        readout_and_gradient=five_percent_mismatch,
    )
    assert result.true_effect == pytest.approx(1e-5)
    assert result.relative_reconstruction_error == pytest.approx(0.05)
    assert result.passed is False
    assert result.order == 64


def test_ig_quality_requires_at_least_99_percent() -> None:
    _, samples = _declared_samples(100)

    def inconsistent(states: np.ndarray) -> tuple[float, np.ndarray]:
        return float(states.sum()), np.zeros_like(states)

    exactly_results = [
        integrate_multi_position_effect(
            sample_handle=sample,
            start_states=np.zeros((1, 2)),
            end_states=np.ones((1, 2)),
            projector=np.eye(2),
            readout_and_gradient=_quadratic_readout if index < 99 else inconsistent,
        )
        for index, sample in enumerate(samples)
    ]
    exactly = evaluate_ig_quality(exactly_results, expected_samples=samples)
    assert isinstance(exactly, IGQualitySummary)
    assert exactly.pass_fraction == pytest.approx(0.99)
    assert exactly.passed is True

    below_results = [
        integrate_multi_position_effect(
            sample_handle=sample,
            start_states=np.zeros((1, 2)),
            end_states=np.ones((1, 2)),
            projector=np.eye(2),
            readout_and_gradient=_quadratic_readout if index < 98 else inconsistent,
        )
        for index, sample in enumerate(samples)
    ]
    below = evaluate_ig_quality(below_results, expected_samples=samples)
    assert below.passed is False
    with pytest.raises(TypeError):
        replace(exactly_results[0], passed=False)
    with pytest.raises(ValueError, match="predeclared sample set"):
        evaluate_ig_quality(exactly_results[:-1], expected_samples=samples)


def test_single_position_failure_rejects_only_single_position_claim() -> None:
    _, samples = _declared_samples(10, views=("multi_position", "pre_answer"))
    primary_handles = samples[:10]
    single_handles = samples[10:]
    start = np.zeros((1, 2))
    end = np.asarray([[1.0, 0.0]])
    primary = [
        integrate_multi_position_effect(
            sample_handle=sample,
            start_states=start,
            end_states=end,
            projector=np.eye(2),
            readout_and_gradient=_quadratic_readout,
        )
        for sample in primary_handles
    ]

    def negative_quadratic(states: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = _quadratic_readout(states)
        return -value, -gradient

    opposite = [
        integrate_multi_position_effect(
            sample_handle=sample,
            start_states=start,
            end_states=end,
            projector=np.eye(2),
            readout_and_gradient=negative_quadratic,
        )
        for sample in single_handles
    ]

    result = evaluate_single_position_sensitivity(primary, opposite)
    assert result.status == "REJECT_SINGLE_POSITION"
    assert result.multi_position_certificate_retained is True
    assert result.sign_agreement == 0.0


def test_observations_reject_nonfinite_or_invalid_behavior_values() -> None:
    plan = build_analysis_plan(_manifest())
    handle = next(item for item in plan.handles if item.role == "development")
    with pytest.raises(ValueError, match="finite"):
        observe_run_item(
            handle,
            token_normalized_loss=float("nan"),
            readout_value=0.0,
            final_readout_states=np.zeros((1, 2), dtype=np.float32),
            strict_parseable=True,
            normalized_parseable=True,
            conditional_correctness=1.0,
            overall_behavior_risk=0.0,
        )
    with pytest.raises(ValueError, match="conditional_correctness"):
        observe_run_item(
            handle,
            token_normalized_loss=0.0,
            readout_value=0.0,
            final_readout_states=np.zeros((1, 2), dtype=np.float32),
            strict_parseable=False,
            normalized_parseable=False,
            conditional_correctness=1.0,
            overall_behavior_risk=1.0,
        )


def test_private_handles_and_bytes_backed_arrays_reject_rebinding_and_mutation() -> None:
    plan = build_analysis_plan(_manifest())
    run = _run(plan, 2101)
    observation = run.all_observations[0]

    with pytest.raises(TypeError):
        replace(plan.handles[0], item=plan.handles[1].item)
    with pytest.raises(TypeError):
        replace(plan, handles=tuple(reversed(plan.handles)))
    with pytest.raises((TypeError, ValueError)):
        replace(observation, handle=plan.handles[1])
    with pytest.raises(ValueError):
        observation.final_readout_states.setflags(write=True)
    with pytest.raises(ValueError):
        run.prompt.setflags(write=True)

    core_handle = next(item for item in plan.handles if item.role == "calibration_core")
    delta = observe_calibration_delta(
        core_handle,
        draw_id=0,
        position_index=0,
        delta=np.ones(2, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        delta.delta.setflags(write=True)

    sample = declare_ig_samples(
        plan,
        [("2101-2102", plan.heldout_handles[0].item_id, "multi_position")],
    )[0]
    with pytest.raises(TypeError):
        replace(sample, item_handle=plan.heldout_handles[1])


def test_calibration_indices_require_real_integers() -> None:
    plan = build_analysis_plan(_manifest())
    handle = next(item for item in plan.handles if item.role == "calibration_core")
    for draw_id in (1.9, "2", True):
        with pytest.raises(ValueError, match="draw_id must be an integer"):
            observe_calibration_delta(
                handle,
                draw_id=draw_id,  # type: ignore[arg-type]
                position_index=0,
                delta=np.ones(2, dtype=np.float32),
            )
    for position_index in (1.9, "2", True):
        with pytest.raises(ValueError, match="position_index must be"):
            observe_calibration_delta(
                handle,
                draw_id=0,
                position_index=position_index,  # type: ignore[arg-type]
                delta=np.ones(2, dtype=np.float32),
            )


def test_streaming_moment_accepts_one_pass_iterables_and_batches_matrix_updates() -> None:
    plan = build_analysis_plan(_manifest())
    core_handles = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    records = [
        observe_calibration_delta(
            handle,
            draw_id=draw_id,
            position_index=0,
            delta=np.asarray([draw_id + 1.0, item_index + 1.0], dtype=np.float32),
        )
        for draw_id in range(32)
        for item_index, handle in enumerate(core_handles)
    ]

    class SinglePass:
        def __init__(self) -> None:
            self.calls = 0

        def __iter__(self) -> Iterator[CalibrationDeltaObservation]:
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("stream was iterated more than once")
            return iter(records)

    stream = SinglePass()
    result = fit_streaming_uncentered_moment(plan, stream, hidden_dimension=2)
    assert stream.calls == 1
    assert result.weighting == "token_position_equal_weight"
    assert result.matrix_update_count < result.observation_count
    with pytest.raises(ValueError):
        result.second_moment.setflags(write=True)

    for invalid_block_size in (1.9, float("nan"), float("inf"), True, 0):
        with pytest.raises(ValueError, match="positive integer"):
            fit_streaming_uncentered_moment(
                plan,
                iter(records),
                hidden_dimension=2,
                update_block_size=invalid_block_size,  # type: ignore[arg-type]
            )


def test_extreme_finite_tost_values_fail_closed_instead_of_raising() -> None:
    result = paired_token_normalized_tost(
        [-1e308, -1e308],
        [1e308, 1e308],
        [1, 1],
    )
    assert result.eligible is False
    assert result.equivalent is False


def test_ig_rejects_overflowing_endpoint_difference() -> None:
    _, samples = _declared_samples(1)

    def overflowing(states: np.ndarray) -> tuple[float, np.ndarray]:
        value = -1e308 if states[0, 0] < 0.5 else 1e308
        return value, np.zeros_like(states)

    with pytest.raises(ValueError, match="endpoint difference is non-finite"):
        integrate_multi_position_effect(
            sample_handle=samples[0],
            start_states=np.zeros((1, 1)),
            end_states=np.ones((1, 1)),
            projector=np.eye(1),
            readout_and_gradient=overflowing,
        )


def test_ig_rejects_tokenwise_reconstruction_overflow_even_when_totals_cancel() -> None:
    _, samples = _declared_samples(1)

    def cancelling(states: np.ndarray) -> tuple[float, np.ndarray]:
        del states
        return 0.0, np.asarray(
            [[1e308, 1e308], [-1e308, -1e308]],
            dtype=np.float64,
        )

    with pytest.raises(ValueError, match="tokenwise reconstructed effects are non-finite"):
        integrate_multi_position_effect(
            sample_handle=samples[0],
            start_states=np.zeros((2, 2), dtype=np.float64),
            end_states=np.ones((2, 2), dtype=np.float64),
            projector=np.diag([1.0, 0.0]),
            readout_and_gradient=cancelling,
        )
