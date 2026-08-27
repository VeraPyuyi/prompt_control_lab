from __future__ import annotations

import pytest

from promptcontrollab.prompt_control_behavior import (
    answers_equivalent,
    parse_ecqa_answer,
    parse_math_normalized_answer,
    parse_math_strict_answer,
    score_behavior,
)


def test_ecqa_accepts_only_one_exact_label_after_whitespace_normalization() -> None:
    parsed = parse_ecqa_answer("  \n A\t ")
    assert parsed.parseable is True
    assert parsed.answer == "A"
    assert parsed.source == "ecqa_label"

    for invalid in ("", "a", "Answer: A", "A.", "A B", "AB"):
        rejected = parse_ecqa_answer(invalid)
        assert rejected.parseable is False
        assert rejected.answer is None


def test_math_parsers_support_marker_boxed_and_terminal_answer_in_order() -> None:
    marker = parse_math_normalized_answer("Work.\n\\boxed{42}\nFinal Answer: 42")
    boxed_marker = parse_math_normalized_answer(r"Final Answer: \boxed{42}")
    boxed = parse_math_normalized_answer("Work.\n\\boxed{\\frac{1}{2}}")
    terminal = parse_math_normalized_answer("Work.\nAnswer: -3/4")

    assert (marker.answer, marker.source) == ("42", "terminal_marker")
    assert (boxed_marker.answer, boxed_marker.source) == (r"\boxed{42}", "terminal_marker")
    assert (boxed.answer, boxed.source) == (r"\frac{1}{2}", "boxed")
    assert (terminal.answer, terminal.source) == ("-3/4", "terminal_answer")
    assert parse_math_strict_answer("Work.\nFinal Answer: 42").parseable is True
    assert parse_math_strict_answer("Work.\n\\boxed{42}").parseable is False


def test_math_parser_rejects_conflicts_missing_answers_malformed_boxes_and_prose() -> None:
    conflict = parse_math_normalized_answer("\\boxed{2}\nFinal Answer: 3")
    assert conflict.parseable is False
    assert conflict.ambiguity is True
    assert conflict.failure == "multiple_conflicting_candidates"

    malformed = parse_math_normalized_answer("Work.\n\\boxed{2")
    assert malformed.parseable is False
    assert malformed.failure == "malformed_box"

    no_answer = parse_math_normalized_answer("Work without a final answer.")
    assert no_answer.parseable is False
    assert no_answer.failure == "no_answer"

    prose = parse_math_normalized_answer("Work.\nAnswer: 2 or 3")
    assert prose.parseable is False
    assert prose.ambiguity is True
    assert prose.failure == "ambiguous_terminal_answer"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (" same answer ", "same   answer"),
        ("+0.50", "1/2"),
        (r"\frac{1}{2}", "0.5"),
        (r"-\frac {1}{2}", "-0.5"),
        ("\N{MINUS SIGN}2", "-2"),
        ("x + 1", "x+1"),
    ],
)
def test_answer_equivalence_covers_required_normalizations(left: str, right: str) -> None:
    assert answers_equivalent(left, right) is True


@pytest.mark.parametrize(
    ("left", "right"),
    [("1/2", "2/3"), ("x+1", "1+x"), ("x^2", "x*x")],
)
def test_answer_equivalence_is_conservative_for_wrong_or_symbolic_forms(
    left: str, right: str
) -> None:
    assert answers_equivalent(left, right) is False


@pytest.mark.parametrize("candidate", ["Infinity", "-Infinity", "NaN"])
def test_non_finite_numeric_candidates_are_never_equivalent(candidate: str) -> None:
    assert answers_equivalent(candidate, "0") is False
    assert answers_equivalent(candidate, candidate) is False


@pytest.mark.parametrize("candidate", ["Infinity", "-Infinity", "NaN"])
def test_non_finite_marker_answers_return_structured_wrong_scores(candidate: str) -> None:
    score = score_behavior("math", f"Final Answer: {candidate}", "0")

    assert score.strict_parseable is True
    assert score.normalized_parseable is True
    assert score.parseability == 1.0
    assert score.conditional_correctness == 0.0
    assert score.conditional_error == 1.0
    assert score.overall_behavior_risk == 1.0
    assert score.extracted_answer == candidate

    with pytest.raises(ValueError, match="canonical answer"):
        score_behavior("math", f"Final Answer: {candidate}", candidate)


def test_behavior_score_decomposes_correct_wrong_and_unparseable_outputs() -> None:
    correct = score_behavior("math", "Work.\nFinal Answer: 0.5", r"\frac{1}{2}")
    assert correct.strict_parseable is True
    assert correct.normalized_parseable is True
    assert correct.parseability == 1.0
    assert correct.conditional_correctness == 1.0
    assert correct.parse_failure is None
    assert correct.conditional_error == 0.0
    assert correct.overall_behavior_risk == 0.0
    assert correct.extracted_answer == "0.5"
    assert correct.extracted_source == "terminal_marker"
    assert correct.ambiguity is False

    wrong = score_behavior("math", "Work.\n\\boxed{2}", "3")
    assert wrong.strict_parseable is False
    assert wrong.normalized_parseable is True
    assert wrong.parseability == 1.0
    assert wrong.conditional_correctness == 0.0
    assert wrong.conditional_error == 1.0
    assert wrong.overall_behavior_risk == 1.0

    unparseable = score_behavior("math", "Work only.", "3")
    assert unparseable.strict_parseable is False
    assert unparseable.normalized_parseable is False
    assert unparseable.parseability == 0.0
    assert unparseable.conditional_correctness is None
    assert unparseable.conditional_error is None
    assert unparseable.overall_behavior_risk == 1.0
    assert unparseable.parse_failure == "no_answer"


def test_ecqa_score_preserves_strict_parser_failure_as_overall_risk() -> None:
    correct = score_behavior("ecqa", " B \n", "B")
    extra_text = score_behavior("ecqa", "Answer: B", "B")

    assert correct.overall_behavior_risk == 0.0
    assert correct.strict_parseable is True
    assert extra_text.overall_behavior_risk == 1.0
    assert extra_text.conditional_correctness is None
