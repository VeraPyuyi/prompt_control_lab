"""Frozen diagnosis-guided repair state machine for the prompt-control Pilot."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any


class FailureLink(str, Enum):
    CONTROL = "control"
    STATE = "state"
    DIRECT = "direct"
    PROPAGATION = "propagation"
    PARSE = "parse"


class RepairFamily(str, Enum):
    CONTROL = "control"
    STATE = "state"
    ROUTE = "route"
    PARSE = "parse"


FAILURE_LINK_ORDER = (
    FailureLink.CONTROL,
    FailureLink.STATE,
    FailureLink.DIRECT,
    FailureLink.PROPAGATION,
    FailureLink.PARSE,
)
WRONG_REPAIR_CYCLE = (
    RepairFamily.CONTROL,
    RepairFamily.STATE,
    RepairFamily.ROUTE,
    RepairFamily.PARSE,
)

REPAIR_UPDATES = 25
REPAIR_LEARNING_RATE = 0.03
REPAIR_BATCH_SIZE = 8
REPAIR_AUXILIARY_GRADIENT_RATIO = 0.10


@dataclass(frozen=True, slots=True)
class RepairHyperparameters:
    updates: int = REPAIR_UPDATES
    learning_rate: float = REPAIR_LEARNING_RATE
    batch_size: int = REPAIR_BATCH_SIZE
    auxiliary_gradient_ratio: float = REPAIR_AUXILIARY_GRADIENT_RATIO


@dataclass(frozen=True, slots=True)
class RepairPlan:
    failed_link: FailureLink
    family: RepairFamily
    objective: str
    pre_answer_positions: int
    propagation_source_positions: int
    propagation_target_positions: int
    hyperparameters: RepairHyperparameters


def earliest_failed_link(
    outcomes: Mapping[str | FailureLink, bool | None],
) -> FailureLink | None:
    """Return the first explicit failure in the frozen causal-chain order."""

    normalized: dict[FailureLink, bool | None] = {}
    for raw_link, outcome in outcomes.items():
        try:
            link = raw_link if isinstance(raw_link, FailureLink) else FailureLink(raw_link)
        except ValueError as exc:
            raise ValueError(f"Unknown repair failure link: {raw_link}") from exc
        if outcome is not None and not isinstance(outcome, bool):
            raise ValueError(f"Repair outcome for {link.value} must be true, false, or null")
        normalized[link] = outcome
    for link in FAILURE_LINK_ORDER:
        if normalized.get(link) is False:
            return link
    return None


def build_repair_plan(outcomes: Mapping[str | FailureLink, bool | None]) -> RepairPlan:
    """Select the frozen repair mechanism for the earliest failed link."""

    failed = earliest_failed_link(outcomes)
    if failed is None:
        raise ValueError("A repair plan requires at least one failed link")
    family, objective, pre_answer, source, target = {
        FailureLink.CONTROL: (RepairFamily.CONTROL, "proximal_control", 0, 0, 0),
        FailureLink.STATE: (RepairFamily.STATE, "J^T P g", 0, 0, 0),
        FailureLink.DIRECT: (RepairFamily.ROUTE, "direct_pre_answer", 8, 0, 0),
        FailureLink.PROPAGATION: (RepairFamily.ROUTE, "propagation", 0, 4, 4),
        FailureLink.PARSE: (RepairFamily.PARSE, "format_loss", 0, 0, 0),
    }[failed]
    return RepairPlan(
        failed_link=failed,
        family=family,
        objective=objective,
        pre_answer_positions=pre_answer,
        propagation_source_positions=source,
        propagation_target_positions=target,
        hyperparameters=RepairHyperparameters(),
    )


def state_repair_direction(jacobian: object, projector: object, gradient: object) -> Any:
    """Compute the predeclared state repair direction ``J^T P g``."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - research extra is present in tests
        raise RuntimeError("NumPy is required for state repair") from exc
    jacobian_array = np.asarray(jacobian, dtype=float)
    projector_array = np.asarray(projector, dtype=float)
    gradient_array = np.asarray(gradient, dtype=float)
    if jacobian_array.ndim != 2 or projector_array.ndim != 2 or gradient_array.ndim != 1:
        raise ValueError("State repair requires matrix J, matrix P, and vector g")
    state_dimension = jacobian_array.shape[0]
    if projector_array.shape != (state_dimension, state_dimension) or gradient_array.shape != (
        state_dimension,
    ):
        raise ValueError("J, P, and g dimensions do not align for J^T P g")
    if not all(
        np.isfinite(value).all()
        for value in (jacobian_array, projector_array, gradient_array)
    ):
        raise ValueError("State repair inputs must be finite")
    return jacobian_array.T @ projector_array @ gradient_array


def control_proximal_loss(control: Sequence[float], reference: Sequence[float]) -> float:
    """Squared proximal penalty around the declared reference control."""

    if len(control) != len(reference) or not control:
        raise ValueError("Control and reference must be equally sized and non-empty")
    pairs = [(float(value), float(base)) for value, base in zip(control, reference, strict=True)]
    if not all(math.isfinite(value) and math.isfinite(base) for value, base in pairs):
        raise ValueError("Control proximal inputs must be finite")
    return sum((value - base) ** 2 for value, base in pairs)


def parse_format_loss(parse_probability: float) -> float:
    """Negative log-likelihood of producing the required parseable format."""

    probability = float(parse_probability)
    if not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("Parse probability must lie in (0, 1]")
    return -math.log(probability)


def random_family_probabilities() -> dict[RepairFamily, float]:
    """Return the predeclared uniform random-repair family distribution."""

    return {family: 1.0 / len(WRONG_REPAIR_CYCLE) for family in WRONG_REPAIR_CYCLE}


def select_random_family(draw: float) -> RepairFamily:
    """Map a pre-generated uniform draw to one of the four repair families."""

    value = float(draw)
    if not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError("Random-family draw must lie in [0, 1)")
    index = min(int(value * len(WRONG_REPAIR_CYCLE)), len(WRONG_REPAIR_CYCLE) - 1)
    return WRONG_REPAIR_CYCLE[index]


def wrong_repair_family(selected: RepairFamily | str) -> RepairFamily:
    """Advance by one in control->state->route->parse->control."""

    try:
        family = selected if isinstance(selected, RepairFamily) else RepairFamily(selected)
    except ValueError as exc:
        raise ValueError(f"Unknown repair family: {selected}") from exc
    index = WRONG_REPAIR_CYCLE.index(family)
    return WRONG_REPAIR_CYCLE[(index + 1) % len(WRONG_REPAIR_CYCLE)]
