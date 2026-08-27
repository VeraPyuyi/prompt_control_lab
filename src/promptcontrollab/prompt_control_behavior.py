"""Deterministic production behavior parsing and scoring.

The parsers are deliberately closed: they never invoke a model judge and do
not alter prompts or retry generation at runtime.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal

ParseSource = Literal["ecqa_label", "terminal_marker", "boxed", "terminal_answer"]


@dataclass(frozen=True)
class ParseResult:
    """One deterministic parse result with an explicit failure boundary."""

    parseable: bool
    answer: str | None
    source: ParseSource | None
    failure: str | None
    ambiguity: bool = False

    @property
    def parse_failure(self) -> str | None:
        """Alias used by behavior-report consumers."""

        return self.failure


@dataclass(frozen=True)
class BehaviorScore:
    """Per-generation behavior decomposition suitable for later averaging."""

    strict_parseable: bool
    normalized_parseable: bool
    parseability: float
    conditional_correctness: float | None
    parse_failure: str | None
    conditional_error: float | None
    overall_behavior_risk: float
    extracted_answer: str | None
    extracted_source: ParseSource | None
    ambiguity: bool

    @property
    def source(self) -> ParseSource | None:
        """Return the extraction source under its short report name."""

        return self.extracted_source

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready score without derived or opaque metadata."""

        return asdict(self)


@dataclass(frozen=True)
class _Candidate:
    answer: str
    source: ParseSource
    position: int
    terminal: bool = False


_MARKER_RE = re.compile(
    r"(?m)^[ \t]*Final Answer:[ \t]*(?P<answer>[^\r\n]*?)[ \t]*(?=\r?$)"
)
_BOXED_RE = re.compile(r"\\boxed\b")
_TERMINAL_ANSWER_PATTERNS = (
    re.compile(r"(?i)^Answer\s*:\s*(?P<answer>.+?)\s*$"),
    re.compile(r"(?i)^The answer is\s*:?\s*(?P<answer>.+?)\s*$"),
)
_AMBIGUOUS_WORDS_RE = re.compile(
    r"(?i)(?:\b(?:or|maybe|possibly|probably|because|therefore|perhaps)\b|\band/or\b)"
)


def parse_ecqa_answer(text: str) -> ParseResult:
    """Accept exactly one uppercase A-E label after removing whitespace."""

    if not isinstance(text, str):
        raise TypeError("ECQA output must be text")
    normalized = re.sub(r"\s+", "", text)
    if not normalized:
        return ParseResult(False, None, None, "empty_answer")
    if re.fullmatch(r"[A-E]", normalized) is None:
        return ParseResult(False, None, None, "invalid_ecqa_answer")
    return ParseResult(True, normalized, "ecqa_label", None)


def parse_math_strict_answer(text: str) -> ParseResult:
    """Parse only an explicit terminal ``Final Answer:`` marker."""

    _require_text(text)
    marker_candidates, empty_marker = _marker_candidates(text)
    if empty_marker:
        return ParseResult(False, None, None, "empty_answer")
    ambiguity = _candidate_ambiguity(marker_candidates)
    if ambiguity is not None:
        return ambiguity
    terminal = [candidate for candidate in marker_candidates if candidate.terminal]
    if not terminal:
        failure = "nonterminal_final_answer" if marker_candidates else "no_answer"
        return ParseResult(False, None, None, failure)
    selected = terminal[-1]
    if _ambiguous_candidate(selected.answer):
        return ParseResult(False, None, None, "ambiguous_terminal_answer", True)
    return ParseResult(True, selected.answer, "terminal_marker", None)


def parse_math_normalized_answer(text: str) -> ParseResult:
    """Parse marker, balanced box, or explicit terminal answer in frozen order."""

    _require_text(text)
    marker_candidates, empty_marker = _marker_candidates(text)
    box_candidates, malformed_box, empty_box = _boxed_candidates(text)
    terminal_answer = _terminal_answer_candidate(text)

    if malformed_box:
        return ParseResult(False, None, None, "malformed_box")
    if empty_marker or empty_box:
        return ParseResult(False, None, None, "empty_answer")

    recognized = [*marker_candidates, *box_candidates]
    if terminal_answer is not None:
        recognized.append(terminal_answer)
    ambiguity = _candidate_ambiguity(recognized)
    if ambiguity is not None:
        return ambiguity
    if any(_ambiguous_candidate(candidate.answer) for candidate in recognized):
        return ParseResult(False, None, None, "ambiguous_terminal_answer", True)

    terminal_markers = [candidate for candidate in marker_candidates if candidate.terminal]
    if terminal_markers:
        selected = terminal_markers[-1]
        return ParseResult(True, selected.answer, "terminal_marker", None)
    if box_candidates:
        selected = box_candidates[-1]
        return ParseResult(True, selected.answer, "boxed", None)
    if terminal_answer is not None:
        return ParseResult(True, terminal_answer.answer, "terminal_answer", None)
    return ParseResult(False, None, None, "no_answer")


def answers_equivalent(left: str, right: str) -> bool:
    """Compare answers deterministically, with conservative numeric support."""

    if not isinstance(left, str) or not isinstance(right, str):
        return False
    normalized_left = _normalize_answer_text(left)
    normalized_right = _normalize_answer_text(right)
    if not normalized_left or not normalized_right:
        return False
    if _is_non_finite_decimal(normalized_left) or _is_non_finite_decimal(normalized_right):
        return False
    if normalized_left == normalized_right:
        return True
    numeric_left = _numeric_value(normalized_left)
    numeric_right = _numeric_value(normalized_right)
    return numeric_left is not None and numeric_right is not None and numeric_left == numeric_right


def validate_canonical_answer(task: str, answer: str) -> str:
    """Validate one gold answer under the same closed parser/equivalence rules."""

    if not isinstance(answer, str):
        raise TypeError("canonical answer must be text")
    normalized_task = task.lower()
    if normalized_task == "ecqa":
        parsed = parse_ecqa_answer(answer)
        if not parsed.parseable or parsed.answer is None:
            raise ValueError("ECQA canonical answer must be exactly one uppercase A-E label")
        return parsed.answer
    if normalized_task not in {"math", "math500", "math-500"}:
        raise ValueError("behavior task must be 'ecqa' or 'math'")

    candidate = answer.strip()
    if not candidate or "\n" in candidate or "\r" in candidate or "Final Answer:" in candidate:
        raise ValueError("MATH canonical answer must be one answer, not a full solution")
    parsed = parse_math_normalized_answer(f"Final Answer: {candidate}")
    if (
        not parsed.parseable
        or parsed.answer is None
        or parsed.source != "terminal_marker"
        or not answers_equivalent(parsed.answer, parsed.answer)
    ):
        raise ValueError("MATH canonical answer must be finite and deterministically parseable")
    return parsed.answer


def score_behavior(task: str, generated_text: str, canonical_answer: str) -> BehaviorScore:
    """Return the frozen per-item parseability/correctness/risk decomposition."""

    normalized_task = task.lower()
    if normalized_task == "ecqa":
        strict = parse_ecqa_answer(generated_text)
        normalized = strict
        expected_answer = validate_canonical_answer("ecqa", canonical_answer)
    elif normalized_task in {"math", "math500", "math-500"}:
        strict = parse_math_strict_answer(generated_text)
        normalized = parse_math_normalized_answer(generated_text)
        expected_answer = validate_canonical_answer("math", canonical_answer)
    else:
        raise ValueError("behavior task must be 'ecqa' or 'math'")

    if not normalized.parseable or normalized.answer is None:
        return BehaviorScore(
            strict_parseable=strict.parseable,
            normalized_parseable=False,
            parseability=0.0,
            conditional_correctness=None,
            parse_failure=normalized.failure,
            conditional_error=None,
            overall_behavior_risk=1.0,
            extracted_answer=None,
            extracted_source=None,
            ambiguity=normalized.ambiguity,
        )

    correct = answers_equivalent(normalized.answer, expected_answer)
    conditional_correctness = 1.0 if correct else 0.0
    conditional_error = 0.0 if correct else 1.0
    return BehaviorScore(
        strict_parseable=strict.parseable,
        normalized_parseable=True,
        parseability=1.0,
        conditional_correctness=conditional_correctness,
        parse_failure=None,
        conditional_error=conditional_error,
        overall_behavior_risk=conditional_error,
        extracted_answer=normalized.answer,
        extracted_source=normalized.source,
        ambiguity=False,
    )


def score_ecqa_behavior(generated_text: str, canonical_answer: str) -> BehaviorScore:
    """Score one ECQA generation with the exact-label parser."""

    return score_behavior("ecqa", generated_text, canonical_answer)


def score_math_behavior(generated_text: str, canonical_answer: str) -> BehaviorScore:
    """Score one MATH generation with both frozen deterministic parsers."""

    return score_behavior("math", generated_text, canonical_answer)


def _require_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("MATH output must be text")


def _marker_candidates(text: str) -> tuple[list[_Candidate], bool]:
    candidates: list[_Candidate] = []
    empty = False
    for match in _MARKER_RE.finditer(text):
        answer = match.group("answer").strip()
        if not answer:
            empty = True
            continue
        candidates.append(
            _Candidate(
                answer=answer,
                source="terminal_marker",
                position=match.start(),
                terminal=not text[match.end() :].strip(),
            )
        )
    return candidates, empty


def _boxed_candidates(text: str) -> tuple[list[_Candidate], bool, bool]:
    candidates: list[_Candidate] = []
    malformed = False
    empty = False
    for match in _BOXED_RE.finditer(text):
        cursor = match.end()
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            malformed = True
            continue
        depth = 0
        end: int | None = None
        for index in range(cursor, len(text)):
            character = text[index]
            if character == "{" and not _escaped(text, index):
                depth += 1
            elif character == "}" and not _escaped(text, index):
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end is None:
            malformed = True
            continue
        answer = text[cursor + 1 : end].strip()
        if not answer:
            empty = True
            continue
        candidates.append(_Candidate(answer, "boxed", match.start()))
    return candidates, malformed, empty


def _terminal_answer_candidate(text: str) -> _Candidate | None:
    stripped = text.rstrip()
    if not stripped:
        return None
    start = stripped.rfind("\n") + 1
    line = stripped[start:].strip()
    for pattern in _TERMINAL_ANSWER_PATTERNS:
        match = pattern.fullmatch(line)
        if match is not None:
            return _Candidate(match.group("answer").strip(), "terminal_answer", start, True)
    return None


def _candidate_ambiguity(candidates: list[_Candidate]) -> ParseResult | None:
    if len(candidates) < 2:
        return None
    first = candidates[0].answer
    if any(not answers_equivalent(first, candidate.answer) for candidate in candidates[1:]):
        return ParseResult(False, None, None, "multiple_conflicting_candidates", True)
    return None


def _ambiguous_candidate(answer: str) -> bool:
    return not answer.strip() or _AMBIGUOUS_WORDS_RE.search(answer) is not None


def _normalize_answer_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).strip()
    normalized = normalized.replace("\N{MINUS SIGN}", "-")
    normalized = normalized.replace("\N{EN DASH}", "-").replace("\N{EM DASH}", "-")
    normalized = normalized.replace(r"\left", "").replace(r"\right", "")
    normalized = normalized.replace(r"\displaystyle", "")
    if normalized.startswith("$") and normalized.endswith("$") and len(normalized) >= 2:
        normalized = normalized[1:-1].strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*([+\-*/=^])\s*", r"\1", normalized)
    return _unwrap_boxed(normalized)


def _is_non_finite_decimal(text: str) -> bool:
    try:
        value = Decimal(text)
    except InvalidOperation:
        return False
    return not value.is_finite()


def _unwrap_boxed(text: str) -> str:
    match = re.match(r"\\boxed\s*\{", text)
    if match is None:
        return text
    brace = text.find("{", match.start())
    depth = 0
    for index in range(brace, len(text)):
        character = text[index]
        if character == "{" and not _escaped(text, index):
            depth += 1
        elif character == "}" and not _escaped(text, index):
            depth -= 1
            if depth == 0:
                if text[index + 1 :].strip():
                    return text
                return text[brace + 1 : index].strip()
    return text


def _numeric_value(text: str) -> Fraction | None:
    latex = re.fullmatch(
        r"(?P<sign>[+-]?)\\(?:frac|dfrac|tfrac)\s*"
        r"\{(?P<numerator>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\}\s*"
        r"\{(?P<denominator>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\}",
        text,
    )
    if latex is not None:
        value = _decimal_fraction(latex.group("numerator"), latex.group("denominator"))
        if value is not None and latex.group("sign") == "-":
            return -value
        return value
    slash = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))/"
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
        text,
    )
    if slash is not None:
        return _decimal_fraction(slash.group(1), slash.group(2))
    try:
        decimal_value = Decimal(text)
    except InvalidOperation:
        return None
    if not decimal_value.is_finite():
        return None
    return Fraction(decimal_value)


def _decimal_fraction(numerator: str, denominator: str) -> Fraction | None:
    try:
        denominator_value = Fraction(Decimal(denominator))
        if denominator_value == 0:
            return None
        return Fraction(Decimal(numerator)) / denominator_value
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1
