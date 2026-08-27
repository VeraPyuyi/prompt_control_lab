from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from promptcontrollab.prompt_control_certificate import MainGateEvidence


def _passing_evidence() -> MainGateEvidence:
    from promptcontrollab.prompt_control_certificate import MainGateEvidence

    return MainGateEvidence(
        smoke_test_passed=True,
        endpoint_kind="multiple_choice",
        parseability_rate=0.98,
        toy_localization_accuracy=0.97,
        ig_reconstruction_pass_fraction=0.995,
        heldout_mae_reduction_fraction=0.14,
        heldout_mae_improvement_ci_low=0.02,
        routing_required=True,
        routing_controls_passed=True,
        false_accept_reduction_fraction=0.55,
        repair_vs_random_ci_low=0.01,
        repair_vs_wrong_ci_low=0.02,
        operating_point_stable=True,
        multi_position_agreement=True,
        tail_cumulative_effect_fraction=0.04,
        tail_cumulative_effect_limit=0.10,
    )


def test_theory_certificate_is_fail_closed_when_any_condition_is_unverified() -> None:
    from promptcontrollab.prompt_control_certificate import (
        TheoryConditions,
        evaluate_theory_certificate,
    )
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    conditions = TheoryConditions(
        fixed_dimension=True,
        smooth_c3=True,
        continuous_interior_control=True,
        nonsingular_control_hessian=None,
        hyperbolic_reduced_state_costate_map=True,
        consistent_transverse_endpoint_conditions=True,
    )
    result = evaluate_theory_certificate(conditions)
    assert result.status is DiagnosticStatus.DESCRIPTIVE_ONLY
    assert result.theory_supported is False
    assert result.conclusion == "CONDITIONS_NOT_MET"
    assert "nonsingular_control_hessian" in result.unmet_or_unverified


def test_theory_certificate_is_scoped_even_when_all_conditions_are_verified() -> None:
    from promptcontrollab.prompt_control_certificate import (
        TheoryConditions,
        evaluate_theory_certificate,
    )
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_theory_certificate(
        TheoryConditions(
            fixed_dimension=True,
            smooth_c3=True,
            continuous_interior_control=True,
            nonsingular_control_hessian=True,
            hyperbolic_reduced_state_costate_map=True,
            consistent_transverse_endpoint_conditions=True,
        )
    )
    assert result.status is DiagnosticStatus.SUPPORTED_WITHIN_SCOPE
    assert result.theory_supported is True
    assert result.conclusion == "LOCAL_STATIONARY_BRANCH_ONLY"
    assert "global Transformer dynamics" in result.excluded_claims


def test_main_gate_never_supports_when_required_evidence_is_missing() -> None:
    from promptcontrollab.prompt_control_certificate import MainGateEvidence, evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_main_claim(MainGateEvidence())
    assert result.status is DiagnosticStatus.INCONCLUSIVE
    assert result.supported is False
    assert result.missing_evidence


def test_main_gate_marks_unmeasurable_endpoint_invalid() -> None:
    from dataclasses import replace

    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    evidence = replace(_passing_evidence(), parseability_rate=0.94)
    result = evaluate_main_claim(evidence)
    assert result.status is DiagnosticStatus.INVALID
    assert "parseability_rate" in result.failed_gates


def test_failed_smoke_test_is_invalid_even_before_downstream_evidence_exists() -> None:
    from promptcontrollab.prompt_control_certificate import MainGateEvidence, evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_main_claim(MainGateEvidence(smoke_test_passed=False))
    assert result.status is DiagnosticStatus.INVALID
    assert result.failed_gates == ("smoke_test_passed",)


def test_main_gate_falsifies_failed_prediction_or_repair_claim() -> None:
    from dataclasses import replace

    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    prediction = evaluate_main_claim(
        replace(_passing_evidence(), heldout_mae_reduction_fraction=0.09)
    )
    repair = evaluate_main_claim(replace(_passing_evidence(), repair_vs_wrong_ci_low=-0.01))
    assert prediction.status is DiagnosticStatus.FALSIFIED
    assert repair.status is DiagnosticStatus.FALSIFIED


def test_negative_false_accept_improvement_is_a_failed_gate_not_invalid_input() -> None:
    from dataclasses import replace

    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_main_claim(
        replace(_passing_evidence(), false_accept_reduction_fraction=-0.10)
    )

    assert result.status is DiagnosticStatus.FALSIFIED
    assert result.failed_gates == ("false_accept_reduction_fraction",)


def test_main_gate_supports_only_complete_threshold_passing_evidence() -> None:
    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_main_claim(_passing_evidence())
    assert result.status is DiagnosticStatus.SUPPORTED_WITHIN_SCOPE
    assert result.supported is True
    assert result.missing_evidence == ()
    assert result.failed_gates == ()


def test_math_endpoint_uses_predeclared_lower_parseability_threshold() -> None:
    from dataclasses import replace

    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    result = evaluate_main_claim(
        replace(_passing_evidence(), endpoint_kind="math", parseability_rate=0.81)
    )
    assert result.status is DiagnosticStatus.SUPPORTED_WITHIN_SCOPE


def test_scope_shift_position_disagreement_or_large_tail_caps_the_claim() -> None:
    from dataclasses import replace

    from promptcontrollab.prompt_control_certificate import evaluate_main_claim
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    shifted = evaluate_main_claim(replace(_passing_evidence(), operating_point_stable=False))
    disagreement = evaluate_main_claim(
        replace(_passing_evidence(), multi_position_agreement=False)
    )
    tail = evaluate_main_claim(
        replace(_passing_evidence(), tail_cumulative_effect_fraction=0.11)
    )
    assert shifted.status is DiagnosticStatus.DESCRIPTIVE_ONLY
    assert disagreement.status is DiagnosticStatus.INCONCLUSIVE
    assert tail.status is DiagnosticStatus.INCONCLUSIVE
    assert all(not item.supported for item in (shifted, disagreement, tail))
