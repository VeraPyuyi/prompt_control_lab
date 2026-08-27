"""Fail-closed theory and empirical claim certificates."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Literal

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_schema import DiagnosticStatus


@dataclass(frozen=True)
class TheoryConditions:
    """Verifiable assumptions of the conditional Green-response proposition."""

    fixed_dimension: bool | None = None
    smooth_c3: bool | None = None
    continuous_interior_control: bool | None = None
    nonsingular_control_hessian: bool | None = None
    hyperbolic_reduced_state_costate_map: bool | None = None
    consistent_transverse_endpoint_conditions: bool | None = None


@dataclass(frozen=True)
class TheoryCertificate:
    """Scoped result that never upgrades an unverified assumption."""

    status: DiagnosticStatus
    theory_supported: bool
    conclusion: str
    verified_conditions: tuple[str, ...]
    unmet_or_unverified: tuple[str, ...]
    excluded_claims: tuple[str, ...]

    def to_dict(self) -> JsonDict:
        return {
            "status": self.status.value,
            "theory_supported": self.theory_supported,
            "conclusion": self.conclusion,
            "verified_conditions": list(self.verified_conditions),
            "unmet_or_unverified": list(self.unmet_or_unverified),
            "excluded_claims": list(self.excluded_claims),
        }


@dataclass(frozen=True)
class MainGateEvidence:
    """Predeclared measurements required for the scientific-validation claim."""

    smoke_test_passed: bool | None = None
    endpoint_kind: Literal["multiple_choice", "math", "generative"] | None = None
    parseability_rate: float | None = None
    toy_localization_accuracy: float | None = None
    ig_reconstruction_pass_fraction: float | None = None
    heldout_mae_reduction_fraction: float | None = None
    heldout_mae_improvement_ci_low: float | None = None
    routing_required: bool = False
    routing_controls_passed: bool | None = None
    false_accept_reduction_fraction: float | None = None
    repair_vs_random_ci_low: float | None = None
    repair_vs_wrong_ci_low: float | None = None
    operating_point_stable: bool | None = None
    multi_position_agreement: bool | None = None
    tail_cumulative_effect_fraction: float | None = None
    tail_cumulative_effect_limit: float | None = None


@dataclass(frozen=True)
class MainClaimCertificate:
    """Overall status with every missing, failed, and passing gate exposed."""

    status: DiagnosticStatus
    supported: bool
    passed_gates: tuple[str, ...]
    failed_gates: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    rationale: tuple[str, ...]

    def to_dict(self) -> JsonDict:
        return {
            "status": self.status.value,
            "supported": self.supported,
            "passed_gates": list(self.passed_gates),
            "failed_gates": list(self.failed_gates),
            "missing_evidence": list(self.missing_evidence),
            "rationale": list(self.rationale),
        }


def evaluate_theory_certificate(conditions: TheoryConditions) -> TheoryCertificate:
    """Evaluate theory assumptions without inferring missing evidence."""

    verified: list[str] = []
    unmet: list[str] = []
    for field in fields(conditions):
        value = getattr(conditions, field.name)
        if value is True:
            verified.append(field.name)
        else:
            unmet.append(field.name)
    excluded = (
        "global Transformer dynamics",
        "global empirical reachability",
        "optimality of a learned prompt",
    )
    if unmet:
        return TheoryCertificate(
            status=DiagnosticStatus.DESCRIPTIVE_ONLY,
            theory_supported=False,
            conclusion="CONDITIONS_NOT_MET",
            verified_conditions=tuple(verified),
            unmet_or_unverified=tuple(unmet),
            excluded_claims=excluded,
        )
    return TheoryCertificate(
        status=DiagnosticStatus.SUPPORTED_WITHIN_SCOPE,
        theory_supported=True,
        conclusion="LOCAL_STATIONARY_BRANCH_ONLY",
        verified_conditions=tuple(verified),
        unmet_or_unverified=(),
        excluded_claims=excluded,
    )


def evaluate_main_claim(evidence: MainGateEvidence) -> MainClaimCertificate:
    """Apply fixed empirical gates with missing evidence handled fail-closed."""

    early_invalid = list(_invalid_probability_fields(evidence))
    if evidence.smoke_test_passed is False:
        early_invalid.append("smoke_test_passed")
    valid_endpoints = {"multiple_choice", "math", "generative"}
    if evidence.endpoint_kind is not None and evidence.endpoint_kind not in valid_endpoints:
        early_invalid.append("endpoint_kind")
    if evidence.endpoint_kind in valid_endpoints and evidence.parseability_rate is not None:
        parse_threshold = 0.80 if evidence.endpoint_kind == "math" else 0.95
        if math.isfinite(evidence.parseability_rate) and (
            evidence.parseability_rate < parse_threshold
        ):
            early_invalid.append("parseability_rate")
    if early_invalid:
        return MainClaimCertificate(
            status=DiagnosticStatus.INVALID,
            supported=False,
            passed_gates=(),
            failed_gates=tuple(dict.fromkeys(early_invalid)),
            missing_evidence=(),
            rationale=("The technical smoke test or behavior endpoint is invalid.",),
        )

    missing = _missing_fields(evidence)
    if missing:
        return MainClaimCertificate(
            status=DiagnosticStatus.INCONCLUSIVE,
            supported=False,
            passed_gates=(),
            failed_gates=(),
            missing_evidence=missing,
            rationale=("Required evidence is absent; support is not inferred.",),
        )

    passed: list[str] = []
    assert evidence.smoke_test_passed is not None
    assert evidence.endpoint_kind is not None
    assert evidence.parseability_rate is not None
    passed.append("smoke_test_passed")
    passed.append("parseability_rate")

    assert evidence.operating_point_stable is not None
    if not evidence.operating_point_stable:
        return MainClaimCertificate(
            status=DiagnosticStatus.DESCRIPTIVE_ONLY,
            supported=False,
            passed_gates=tuple(passed),
            failed_gates=("operating_point_stable",),
            missing_evidence=(),
            rationale=(
                "The evaluation operating point differs from the calibrated scope; "
                "only descriptive results are permitted.",
            ),
        )

    assert evidence.multi_position_agreement is not None
    assert evidence.tail_cumulative_effect_fraction is not None
    assert evidence.tail_cumulative_effect_limit is not None
    scope_failures: list[str] = []
    if not evidence.multi_position_agreement:
        scope_failures.append("multi_position_agreement")
    if evidence.tail_cumulative_effect_fraction > evidence.tail_cumulative_effect_limit:
        scope_failures.append("tail_cumulative_effect_fraction")
    if scope_failures:
        return MainClaimCertificate(
            status=DiagnosticStatus.INCONCLUSIVE,
            supported=False,
            passed_gates=tuple(passed),
            failed_gates=tuple(scope_failures),
            missing_evidence=(),
            rationale=(
                "Readout positions disagree or cumulative tail effects are not negligible.",
            ),
        )
    passed.extend(
        (
            "operating_point_stable",
            "multi_position_agreement",
            "tail_cumulative_effect_fraction",
            "tail_cumulative_effect_limit",
        )
    )

    assert evidence.toy_localization_accuracy is not None
    assert evidence.ig_reconstruction_pass_fraction is not None
    assert evidence.heldout_mae_reduction_fraction is not None
    assert evidence.heldout_mae_improvement_ci_low is not None
    assert evidence.false_accept_reduction_fraction is not None
    assert evidence.repair_vs_random_ci_low is not None
    assert evidence.repair_vs_wrong_ci_low is not None
    scientific_failures: list[str] = []
    _gate_at_least(
        evidence.toy_localization_accuracy,
        0.95,
        "toy_localization_accuracy",
        passed,
        scientific_failures,
    )
    _gate_at_least(
        evidence.ig_reconstruction_pass_fraction,
        0.99,
        "ig_reconstruction_pass_fraction",
        passed,
        scientific_failures,
    )
    _gate_at_least(
        evidence.heldout_mae_reduction_fraction,
        0.10,
        "heldout_mae_reduction_fraction",
        passed,
        scientific_failures,
    )
    _gate_above_zero(
        evidence.heldout_mae_improvement_ci_low,
        "heldout_mae_improvement_ci_low",
        passed,
        scientific_failures,
    )
    _gate_at_least(
        evidence.false_accept_reduction_fraction,
        0.50,
        "false_accept_reduction_fraction",
        passed,
        scientific_failures,
    )
    _gate_above_zero(
        evidence.repair_vs_random_ci_low,
        "repair_vs_random_ci_low",
        passed,
        scientific_failures,
    )
    _gate_above_zero(
        evidence.repair_vs_wrong_ci_low,
        "repair_vs_wrong_ci_low",
        passed,
        scientific_failures,
    )
    if evidence.routing_required:
        assert evidence.routing_controls_passed is not None
        if evidence.routing_controls_passed:
            passed.append("routing_controls_passed")
        else:
            return MainClaimCertificate(
                status=DiagnosticStatus.DESCRIPTIVE_ONLY,
                supported=False,
                passed_gates=tuple(passed),
                failed_gates=("routing_controls_passed",),
                missing_evidence=(),
                rationale=("Routing controls failed; causal language is disabled.",),
            )
    if scientific_failures:
        return MainClaimCertificate(
            status=DiagnosticStatus.FALSIFIED,
            supported=False,
            passed_gates=tuple(passed),
            failed_gates=tuple(scientific_failures),
            missing_evidence=(),
            rationale=("At least one predeclared scientific validation threshold failed.",),
        )
    return MainClaimCertificate(
        status=DiagnosticStatus.SUPPORTED_WITHIN_SCOPE,
        supported=True,
        passed_gates=tuple(passed),
        failed_gates=(),
        missing_evidence=(),
        rationale=("All predeclared gates passed within the recorded scope.",),
    )


def _missing_fields(evidence: MainGateEvidence) -> tuple[str, ...]:
    required = (
        "smoke_test_passed",
        "endpoint_kind",
        "parseability_rate",
        "toy_localization_accuracy",
        "ig_reconstruction_pass_fraction",
        "heldout_mae_reduction_fraction",
        "heldout_mae_improvement_ci_low",
        "false_accept_reduction_fraction",
        "repair_vs_random_ci_low",
        "repair_vs_wrong_ci_low",
        "operating_point_stable",
        "multi_position_agreement",
        "tail_cumulative_effect_fraction",
        "tail_cumulative_effect_limit",
    )
    missing = [field_name for field_name in required if getattr(evidence, field_name) is None]
    if evidence.routing_required and evidence.routing_controls_passed is None:
        missing.append("routing_controls_passed")
    return tuple(missing)


def _invalid_probability_fields(evidence: MainGateEvidence) -> tuple[str, ...]:
    probability_fields = (
        "parseability_rate",
        "toy_localization_accuracy",
        "ig_reconstruction_pass_fraction",
        "tail_cumulative_effect_fraction",
        "tail_cumulative_effect_limit",
    )
    invalid: list[str] = []
    for field_name in probability_fields:
        value = getattr(evidence, field_name)
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            invalid.append(field_name)
    finite_fields = (
        "heldout_mae_reduction_fraction",
        "heldout_mae_improvement_ci_low",
        "false_accept_reduction_fraction",
        "repair_vs_random_ci_low",
        "repair_vs_wrong_ci_low",
    )
    for field_name in finite_fields:
        value = getattr(evidence, field_name)
        if value is not None and not math.isfinite(value):
            invalid.append(field_name)
    return tuple(invalid)


def _gate_at_least(
    value: float,
    threshold: float,
    field_name: str,
    passed: list[str],
    failed: list[str],
) -> None:
    (passed if value >= threshold else failed).append(field_name)


def _gate_above_zero(
    value: float,
    field_name: str,
    passed: list[str],
    failed: list[str],
) -> None:
    (passed if value > 0 else failed).append(field_name)
