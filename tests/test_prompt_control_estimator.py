from __future__ import annotations

import math
from typing import Literal

import pytest

np = pytest.importorskip("numpy")


def test_subspace_is_fit_from_calibration_only_and_modes_are_explicit() -> None:
    from promptcontrollab.prompt_control_estimator import fit_empirical_subspace

    calibration = np.asarray(
        [
            [3.0, 0.0, 0.02],
            [2.0, 0.0, -0.01],
            [4.0, 0.0, 0.01],
            [3.5, 0.0, -0.02],
        ]
    )
    operating_point = "prompt-length-8/no-thinking"
    calibration_distribution = "held-out ECQA calibration prompts"
    primary = fit_empirical_subspace(
        calibration,
        rank=1,
        mode="uncentered",
        operating_point=operating_point,
        calibration_distribution=calibration_distribution,
    )
    centered = fit_empirical_subspace(
        calibration,
        rank=1,
        mode="centered",
        operating_point=operating_point,
        calibration_distribution=calibration_distribution,
    )
    whitened = fit_empirical_subspace(
        calibration,
        rank=1,
        mode="whitened",
        operating_point=operating_point,
        calibration_distribution=calibration_distribution,
    )

    assert primary.method == "uncentered_second_moment"
    assert centered.method == "centered_second_moment"
    assert whitened.method == "coordinate_whitened_second_moment"
    assert primary.calibration_sample_count == 4
    assert primary.operating_point == operating_point
    assert primary.calibration_distribution == calibration_distribution
    assert primary.leading_energy > 0
    assert primary.tail_energy >= 0
    assert 0 <= primary.cumulative_energy_fraction <= 1
    assert primary.participation_ratio >= 1
    assert abs(primary.project(np.asarray([2.0, 0.0, 0.0]))[0]) > 1.99
    assert np.allclose(primary.projector @ primary.projector, primary.projector)


def test_integrated_gradient_decomposition_is_exact_with_numeric_remainder() -> None:
    from promptcontrollab.prompt_control_estimator import (
        decompose_integrated_gradients,
        fit_empirical_subspace,
    )

    subspace = fit_empirical_subspace(
        np.asarray([[2.0, 0.0], [1.0, 0.0], [-3.0, 0.0]]),
        rank=1,
        mode="uncentered",
        operating_point="toy-origin",
        calibration_distribution="toy-axis-one",
    )
    state_delta = np.asarray([2.0, 3.0])
    positions = np.linspace(0.0, 1.0, 1001)
    gradients = np.column_stack((2.0 * positions, np.full_like(positions, 2.0)))
    true_effect = 8.0

    result = decompose_integrated_gradients(
        state_delta=state_delta,
        path_gradients=gradients,
        subspace=subspace,
        true_effect=true_effect,
        path_positions=positions,
    )

    assert result.within_effect == pytest.approx(2.0, abs=1e-10)
    assert result.outside_effect == pytest.approx(6.0, abs=1e-10)
    assert result.numerical_remainder == pytest.approx(0.0, abs=1e-10)
    assert result.reconstructed_effect == pytest.approx(true_effect, abs=1e-12)
    assert result.relative_reconstruction_error <= 1e-12


def test_toy_dual_path_localization_and_reconstruction_gates_are_real() -> None:
    from promptcontrollab.prompt_control_estimator import (
        decompose_integrated_gradients,
        evaluate_ig_quality_gate,
        fit_empirical_subspace,
        localization_accuracy,
    )

    subspace = fit_empirical_subspace(
        np.asarray([[1.0, 0.0], [-2.0, 0.0]]),
        rank=1,
        operating_point="toy-origin",
        calibration_distribution="toy-axis-one",
    )
    results = []
    expected: list[Literal["within", "outside"]] = []
    gradients = np.ones((65, 2))
    for index in range(200):
        direct = index % 2 == 0
        delta = np.asarray([2.0, 0.05]) if direct else np.asarray([0.05, 2.0])
        true_effect = float(delta.sum())
        results.append(
            decompose_integrated_gradients(
                state_delta=delta,
                path_gradients=gradients,
                subspace=subspace,
                true_effect=true_effect,
            )
        )
        expected.append("within" if direct else "outside")

    assert localization_accuracy(results, expected) >= 0.95
    gate = evaluate_ig_quality_gate(results)
    assert gate.pass_fraction >= 0.99
    assert gate.passed is True
    assert gate.relative_error_limit == 0.01


def test_toy_localization_rejects_zero_signal_and_tied_components() -> None:
    from promptcontrollab.prompt_control_estimator import (
        IntegratedGradientDecomposition,
        localization_accuracy,
    )

    def decomposition(*, within: float, outside: float) -> IntegratedGradientDecomposition:
        return IntegratedGradientDecomposition(
            true_effect=within + outside,
            within_effect=within,
            outside_effect=outside,
            numerical_remainder=0.0,
            relative_reconstruction_error=0.0,
            integration_steps=2,
            readout_positions=("toy-readout",),
            position_within_effects=(within,),
            position_outside_effects=(outside,),
            position_component_disagreement=False,
        )

    with pytest.raises(ValueError, match="nonzero and non-tied"):
        localization_accuracy([decomposition(within=0.0, outside=0.0)], ["within"])
    with pytest.raises(ValueError, match="nonzero and non-tied"):
        localization_accuracy([decomposition(within=1.0, outside=-1.0)], ["within"])


def test_pair_instability_uses_signed_contributions_that_can_cancel() -> None:
    from promptcontrollab.prompt_control_estimator import decompose_functional_instability

    result = decompose_functional_instability(
        total_effects=[1.0, -2.0],
        within_effects=[2.0, -1.0],
        outside_effects=[-1.0, -1.0],
    )

    assert result.total_energy == pytest.approx(2.5)
    assert result.within_signed_energy == pytest.approx(2.0)
    assert result.outside_signed_energy == pytest.approx(0.5)
    assert result.numerical_signed_energy == pytest.approx(0.0)
    assert result.component_sum == pytest.approx(result.total_energy)
    assert any(value < 0 for value in result.item_outside_contributions)


def test_multi_position_readout_reports_cumulative_and_per_position_effects() -> None:
    from promptcontrollab.prompt_control_estimator import (
        decompose_integrated_gradients,
        fit_empirical_subspace,
    )

    subspace = fit_empirical_subspace(
        np.asarray([[1.0, 0.0], [-1.0, 0.0]]),
        rank=1,
        operating_point="toy-origin",
        calibration_distribution="toy-axis-one",
    )
    gradients = np.asarray(
        [
            [[1.0, 0.0], [1.0, 0.0]],
            [[-0.25, 1.0], [-0.25, 1.0]],
        ]
    )
    result = decompose_integrated_gradients(
        state_delta=np.asarray([2.0, 3.0]),
        path_gradients=gradients,
        subspace=subspace,
        true_effect=4.5,
        readout_positions=("reasoning-end", "answer-token"),
    )

    assert result.readout_positions == ("reasoning-end", "answer-token")
    assert result.position_within_effects == pytest.approx((2.0, -0.5))
    assert result.position_outside_effects == pytest.approx((0.0, 3.0))
    assert result.within_effect == pytest.approx(sum(result.position_within_effects))
    assert result.outside_effect == pytest.approx(sum(result.position_outside_effects))
    assert result.position_component_disagreement is True


def test_parseability_and_conditional_correctness_decomposition_is_exact() -> None:
    from promptcontrollab.prompt_control_estimator import decompose_behavior_endpoint

    result = decompose_behavior_endpoint(
        parseability_a=0.96,
        conditional_correctness_a=0.75,
        parseability_b=0.80,
        conditional_correctness_b=0.90,
    )

    assert result.accuracy_delta == pytest.approx(0.0)
    assert result.parseability_contribution == pytest.approx(0.132)
    assert result.conditional_correctness_contribution == pytest.approx(-0.132)
    assert result.residual == pytest.approx(0.0, abs=1e-15)


def test_routing_factorial_reports_two_main_effects_and_interaction() -> None:
    from promptcontrollab.prompt_control_estimator import decompose_routing_factorial

    result = decompose_routing_factorial(m00=1.0, m10=3.0, m01=2.0, m11=7.0)
    assert result.direct_main_effect == pytest.approx(3.5)
    assert result.intermediate_main_effect == pytest.approx(2.5)
    assert result.interaction == pytest.approx(3.0)
    assert math.isfinite(result.direct_main_effect)


def test_estimators_reject_nonfinite_inputs() -> None:
    from promptcontrollab.prompt_control_estimator import fit_empirical_subspace

    with pytest.raises(ValueError, match="finite"):
        fit_empirical_subspace(
            np.asarray([[1.0, float("nan")]]),
            rank=1,
            operating_point="toy-origin",
            calibration_distribution="toy-invalid",
        )
