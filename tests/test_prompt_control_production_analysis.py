from __future__ import annotations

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
    RunItemObservation,
    build_verified_run,
    evaluate_ig_quality,
    evaluate_single_position_sensitivity,
    fit_streaming_uncentered_moment,
    integrate_multi_position_effect,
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


def _analysis_items(manifest: ProductionManifest) -> list[tuple[str, ProductionItem]]:
    return [
        (role, item)
        for role in (
            "calibration_p0",
            "calibration_core",
            "development",
            "fully_heldout",
        )
        for item in manifest.pools[role]
    ]


def _run(
    manifest: ProductionManifest,
    seed: int,
    *,
    heldout_shift: float = 0.0,
    equivalent: bool = True,
):
    coefficient = (seed - 2100) * 0.001
    observations: list[RunItemObservation] = []
    for index, (role, item) in enumerate(_analysis_items(manifest)):
        if equivalent:
            loss = 1.0 + coefficient * (1.0 if index % 2 == 0 else -1.0)
        else:
            loss = 1.0 + coefficient
        if role == "fully_heldout":
            loss += heldout_shift
        observations.append(
            RunItemObservation(
                item_id=item.item_id,
                role=role,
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
        manifest,
        model_id=GRANITE_MODEL_ID,
        seed=seed,
        prompt=np.full((8, 2), coefficient, dtype=np.float32),
        observations=observations,
    )


def test_verified_run_is_manifest_bound_and_heldout_is_not_a_selection_view() -> None:
    manifest = _manifest()
    run = _run(manifest, 2101)

    assert len(run.selection_observations) == 300
    assert len(run.heldout_observations) == 200
    assert not (
        {item.item_id for item in run.selection_observations}
        & {item.item_id for item in run.heldout_observations}
    )

    missing = list(run.all_observations[:-1])
    with pytest.raises(ValueError, match="exactly the 500 analysis items"):
        build_verified_run(
            manifest,
            model_id=GRANITE_MODEL_ID,
            seed=2101,
            prompt=np.zeros((8, 2), dtype=np.float32),
            observations=missing,
        )


def test_pair_selection_uses_exact_300_items_and_lexicographic_actual_pairs() -> None:
    manifest = _manifest()
    runs = [_run(manifest, seed) for seed in range(2101, 2109)]
    selection = select_production_run_pairs(manifest, runs)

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
        _run(manifest, seed, heldout_shift=float(seed) * 1000.0) for seed in range(2101, 2109)
    ]
    changed = select_production_run_pairs(manifest, changed_heldout)
    assert [pair.tost for pair in changed.eligible_pairs] == [
        pair.tost for pair in selection.eligible_pairs
    ]


def test_pair_selection_requests_expansion_then_becomes_inconclusive() -> None:
    manifest = _manifest()
    stage_one = [_run(manifest, seed, equivalent=False) for seed in range(2101, 2109)]
    stage_one_result = select_production_run_pairs(manifest, stage_one)
    assert stage_one_result.eligible_pairs == ()
    assert stage_one_result.needs_seed_expansion is True
    assert stage_one_result.scientific_status == "INCONCLUSIVE"

    expanded = [_run(manifest, seed, equivalent=False) for seed in range(2101, 2117)]
    expanded_result = select_production_run_pairs(manifest, expanded)
    assert expanded_result.eligible_pairs == ()
    assert expanded_result.needs_seed_expansion is False
    assert expanded_result.scientific_status == "INCONCLUSIVE"

    with pytest.raises(ValueError, match="frozen stage seed set"):
        select_production_run_pairs(manifest, stage_one[:-1])


def test_streaming_uncentered_moment_uses_shared_hidden_dimension() -> None:
    manifest = _manifest()
    observations: list[CalibrationDeltaObservation] = []
    expected_sum = np.zeros((2, 2), dtype=np.float64)
    for draw in range(32):
        for item_index, item in enumerate(manifest.pools["calibration_core"]):
            delta = np.asarray([draw + 1.0, (item_index % 5) - 2.0], dtype=np.float32)
            observations.append(
                CalibrationDeltaObservation(
                    draw_id=draw,
                    item_id=item.item_id,
                    position_index=0,
                    delta=delta,
                )
            )
            expected_sum += np.outer(delta, delta)

    result = fit_streaming_uncentered_moment(
        manifest,
        observations,
        hidden_dimension=2,
    )
    assert result.observation_count == 32 * 168
    assert result.draw_item_pair_count == 32 * 168
    np.testing.assert_allclose(result.second_moment, expected_sum / (32 * 168))
    assert result.state_dimension == 2

    with pytest.raises(ValueError, match="32 draws x 168 calibration-core items"):
        fit_streaming_uncentered_moment(
            manifest,
            observations[:-1],
            hidden_dimension=2,
        )

    heldout = replace(
        observations[0],
        item_id=manifest.pools["fully_heldout"][0].item_id,
    )
    with pytest.raises(ValueError, match="calibration_core"):
        fit_streaming_uncentered_moment(
            manifest,
            [heldout, *observations[1:]],
            hidden_dimension=2,
        )


def test_streaming_moment_requires_the_same_positions_for_all_draws_of_an_item() -> None:
    manifest = _manifest()
    observations: list[CalibrationDeltaObservation] = []
    for draw in range(32):
        for item in manifest.pools["calibration_core"]:
            positions = (0,) if draw == 0 and item.item_id.endswith("000") else (0, 1)
            for position in positions:
                observations.append(
                    CalibrationDeltaObservation(
                        draw_id=draw,
                        item_id=item.item_id,
                        position_index=position,
                        delta=np.asarray([1.0, float(position)], dtype=np.float32),
                    )
                )
    with pytest.raises(ValueError, match="same scored position set"):
        fit_streaming_uncentered_moment(
            manifest,
            observations,
            hidden_dimension=2,
        )


def _quadratic_readout(states: np.ndarray) -> tuple[float, np.ndarray]:
    values = np.asarray(states, dtype=np.float64)
    return float(0.5 * np.square(values).sum()), values.copy()


def test_multi_position_ig_uses_each_positions_own_delta() -> None:
    start = np.asarray([[1.0, 2.0], [3.0, -1.0]], dtype=np.float64)
    end = np.asarray([[2.0, 4.0], [1.0, 2.0]], dtype=np.float64)
    projector = np.diag([1.0, 0.0])

    result = integrate_multi_position_effect(
        sample_id="pair:2101-2102:item-1",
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

    def linear(states: np.ndarray) -> tuple[float, np.ndarray]:
        return float(states[:, 0].sum()), np.tile([1.0, 0.0], (states.shape[0], 1))

    near_zero = integrate_multi_position_effect(
        sample_id="near-zero",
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
        sample_id="failed",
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

    result = integrate_multi_position_effect(
        sample_id="not-near-zero",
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
    passed = integrate_multi_position_effect(
        sample_id="pass",
        start_states=np.zeros((1, 2)),
        end_states=np.ones((1, 2)),
        projector=np.eye(2),
        readout_and_gradient=_quadratic_readout,
    )
    failed = replace(
        passed,
        sample_id="fail",
        passed=False,
        reason="reconstruction_failed_at_order_64",
    )
    exactly = evaluate_ig_quality(
        [replace(passed, sample_id=f"p-{index}") for index in range(99)] + [failed]
    )
    assert isinstance(exactly, IGQualitySummary)
    assert exactly.pass_fraction == pytest.approx(0.99)
    assert exactly.passed is True

    below = evaluate_ig_quality(
        [replace(passed, sample_id=f"p-{index}") for index in range(98)]
        + [failed, replace(failed, sample_id="fail-2")]
    )
    assert below.passed is False


def test_single_position_failure_rejects_only_single_position_claim() -> None:
    base = integrate_multi_position_effect(
        sample_id="sample",
        start_states=np.zeros((1, 2)),
        end_states=np.asarray([[1.0, 0.0]]),
        projector=np.eye(2),
        readout_and_gradient=_quadratic_readout,
    )
    primary = [replace(base, sample_id=f"s-{index}") for index in range(10)]
    opposite = [
        replace(
            base,
            sample_id=f"s-{index}",
            true_effect=-base.true_effect,
            within_effect=-base.within_effect,
        )
        for index in range(10)
    ]

    result = evaluate_single_position_sensitivity(primary, opposite)
    assert result.status == "REJECT_SINGLE_POSITION"
    assert result.multi_position_certificate_retained is True
    assert result.sign_agreement == 0.0


def test_observations_reject_nonfinite_or_invalid_behavior_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        RunItemObservation(
            item_id="x",
            role="development",
            token_normalized_loss=float("nan"),
            readout_value=0.0,
            final_readout_states=np.zeros((1, 2), dtype=np.float32),
            strict_parseable=True,
            normalized_parseable=True,
            conditional_correctness=1.0,
            overall_behavior_risk=0.0,
        )
    with pytest.raises(ValueError, match="conditional_correctness"):
        RunItemObservation(
            item_id="x",
            role="development",
            token_normalized_loss=0.0,
            readout_value=0.0,
            final_readout_states=np.zeros((1, 2), dtype=np.float32),
            strict_parseable=False,
            normalized_parseable=False,
            conditional_correctness=1.0,
            overall_behavior_risk=1.0,
        )
