from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")


def test_token_normalized_paired_tost_requires_ci_inside_point_one_sd() -> None:
    from promptcontrollab.prompt_control_statistics import paired_token_normalized_tost

    baseline = [0.0] * 500
    candidate = [1.0 if index % 2 else -1.0 for index in range(500)]
    token_counts = [10] * 500

    result = paired_token_normalized_tost(baseline, candidate, token_counts)

    assert result.eligible is True
    assert result.equivalent is True
    assert result.confidence_level == 0.90
    assert result.margin_paired_sd == 0.10
    assert result.ci_low > -result.equivalence_margin
    assert result.ci_high < result.equivalence_margin


@pytest.mark.parametrize(
    ("baseline", "candidate", "tokens"),
    [
        ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1, 1, 1]),
        ([0.0, 0.0, 0.0], [0.0, math.nan, 1.0], [1, 1, 1]),
        ([0.0, 0.0, 0.0], [0.0, 1.0, -1.0], [1, 0, 1]),
    ],
)
def test_paired_tost_marks_degenerate_or_nonfinite_inputs_ineligible(
    baseline: list[float], candidate: list[float], tokens: list[int]
) -> None:
    from promptcontrollab.prompt_control_statistics import paired_token_normalized_tost

    result = paired_token_normalized_tost(baseline, candidate, tokens)

    assert result.eligible is False
    assert result.equivalent is False
    assert result.reason


def test_scale_grid_selects_largest_scale_passing_both_tasks() -> None:
    from promptcontrollab.prompt_control_statistics import (
        SCALE_GRID,
        select_largest_joint_scale,
    )

    decisions = {
        0.005: {"ECQA": True, "MATH-500": True},
        0.01: {"ECQA": True, "MATH-500": True},
        0.02: {"ECQA": True, "MATH-500": False},
        0.05: {"ECQA": False, "MATH-500": False},
    }

    assert SCALE_GRID == (0.005, 0.01, 0.02, 0.05)
    assert select_largest_joint_scale(decisions) == 0.01
    decisions[0.01]["MATH-500"] = False
    assert select_largest_joint_scale(decisions) == 0.005


def test_one_se_rule_selects_smallest_rank_then_smallest_alpha() -> None:
    from promptcontrollab.prompt_control_statistics import (
        RidgeCandidate,
        select_one_standard_error,
    )

    candidates = [
        RidgeCandidate(rank=4, alpha=0.1, mean_error=0.190, standard_error=0.020),
        RidgeCandidate(rank=2, alpha=1.0, mean_error=0.205, standard_error=0.005),
        RidgeCandidate(rank=2, alpha=0.1, mean_error=0.209, standard_error=0.005),
        RidgeCandidate(rank=1, alpha=0.1, mean_error=0.250, standard_error=0.010),
    ]

    selected = select_one_standard_error(candidates)

    assert (selected.rank, selected.alpha) == (2, 0.1)


def test_adaptive_gauss_legendre_uses_declared_orders_and_tolerances() -> None:
    from promptcontrollab.prompt_control_statistics import adaptive_gauss_legendre

    result = adaptive_gauss_legendre(lambda x: x**4, r0=-2.0, r1=3.0)

    assert result.converged is True
    assert result.decision == "PASS"
    assert result.order in (16, 32, 64)
    assert result.orders_attempted[0] == 8
    assert result.estimate == pytest.approx(0.2, rel=1e-12)
    assert result.relative_tolerance == 0.01
    assert result.absolute_tolerance == pytest.approx(3e-6)


def test_adaptive_gauss_legendre_failure_is_an_explicit_decision() -> None:
    from promptcontrollab.prompt_control_statistics import adaptive_gauss_legendre

    result = adaptive_gauss_legendre(lambda _x: float("nan"), r0=0.0, r1=0.0)

    assert result.converged is False
    assert result.decision == "FAIL"
    assert result.reason


def test_standardized_ridge_has_fixed_feature_and_alpha_schema() -> None:
    from promptcontrollab.prompt_control_statistics import (
        RIDGE_ALPHA_GRID,
        RIDGE_FEATURE_SCHEMA,
        fit_standardized_ridge,
    )

    rows = []
    targets = []
    for index in range(12):
        row = {
            "within_first_order": float(index),
            "outside_first_order": float(index % 3),
            "state_norm_start": float(index + 1),
            "state_norm_end": float(2 * index + 1),
            "prompt_norm": float(index % 4),
            "spectral_tail": float(index % 5),
        }
        rows.append(row)
        targets.append(2.0 + 3.0 * row["within_first_order"])

    model = fit_standardized_ridge(rows, targets, alpha=0.0001)

    assert tuple(10.0**power for power in range(-4, 5)) == RIDGE_ALPHA_GRID
    assert model.feature_names == RIDGE_FEATURE_SCHEMA
    predictions = model.predict(rows)
    assert np.mean(np.abs(np.asarray(predictions) - np.asarray(targets))) < 0.01

    with pytest.raises(ValueError, match="feature schema"):
        fit_standardized_ridge([dict(rows[0], hidden_feature=1.0)], [1.0], alpha=0.0001)
    with pytest.raises(ValueError, match="alpha grid"):
        fit_standardized_ridge(rows, targets, alpha=0.3)


def test_standardized_ridge_can_fit_the_declared_norm_only_baseline() -> None:
    from promptcontrollab.prompt_control_statistics import fit_standardized_ridge

    rows = [{"prompt_norm": float(index)} for index in range(12)]
    targets = [1.0 + 2.0 * row["prompt_norm"] for row in rows]

    model = fit_standardized_ridge(
        rows,
        targets,
        alpha=0.0001,
        feature_names=("prompt_norm",),
    )

    assert model.feature_names == ("prompt_norm",)
    assert model.predict(rows) == pytest.approx(targets, abs=0.001)

    with pytest.raises(ValueError, match="declared Ridge feature"):
        fit_standardized_ridge(
            rows,
            targets,
            alpha=0.0001,
            feature_names=("not_a_frozen_feature",),
        )


def test_32_matched_rank_random_baselines_aggregate_per_item_median_only() -> None:
    from promptcontrollab.prompt_control_statistics import (
        RANDOM_BASELINE_COUNT,
        aggregate_matched_rank_random_baselines,
    )

    values = [[float(run), float(31 - run), float(run % 2)] for run in range(32)]
    result = aggregate_matched_rank_random_baselines(
        values,
        baseline_ranks=[4] * 32,
        target_rank=4,
    )

    assert RANDOM_BASELINE_COUNT == 32
    assert result == pytest.approx((15.5, 15.5, 0.5))
    with pytest.raises(ValueError, match="exactly 32"):
        aggregate_matched_rank_random_baselines(
            values[:-1], baseline_ranks=[4] * 31, target_rank=4
        )
    with pytest.raises(ValueError, match="matched rank"):
        aggregate_matched_rank_random_baselines(
            values, baseline_ranks=[4] * 31 + [3], target_rank=4
        )


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        ((0.80, 0.90, 0.10), "PASS"),
        ((0.90, 0.95, -0.20), "PASS"),
        ((0.90, 0.95, 1.20), "FAIL"),
        ((1.20, 0.95, 0.05), "UNCERTAIN"),
        ((0.79, 0.95, 0.05), "FAIL"),
        ((None, 0.95, 0.05), "UNCERTAIN"),
    ],
)
def test_operating_point_robustness_gate_has_three_way_decision(
    metrics: tuple[float | None, float | None, float | None], expected: str
) -> None:
    from promptcontrollab.prompt_control_statistics import evaluate_operating_point_gate

    result = evaluate_operating_point_gate(
        overlap=metrics[0], sign_agreement=metrics[1], mae_degradation=metrics[2]
    )
    assert result.decision == expected


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        ((0.90, 0.20, 0.10), "PASS"),
        ((0.95, 0.21, 0.05), "FAIL"),
        ((0.95, 0.10, math.nan), "UNCERTAIN"),
    ],
)
def test_multi_position_gate_and_pilot_summary_never_claim_supported(
    metrics: tuple[float | None, float | None, float | None], expected: str
) -> None:
    from promptcontrollab.prompt_control_statistics import (
        evaluate_multi_position_gate,
        summarize_pilot_robustness,
    )

    gate = evaluate_multi_position_gate(
        sign_agreement=metrics[0],
        median_within_share_difference=metrics[1],
        cumulative_outside_fraction=metrics[2],
    )
    summary = summarize_pilot_robustness(gate)

    assert gate.decision == expected
    assert summary.decision == expected
    assert summary.scientific_status == "INCONCLUSIVE"
    assert summary.supported_within_scope is False
