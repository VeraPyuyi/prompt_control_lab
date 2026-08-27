from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")


def test_earliest_failed_link_is_protocol_order_not_mapping_order() -> None:
    from promptcontrollab.prompt_control_repair import FailureLink, earliest_failed_link

    failures = {
        "parse": False,
        "propagation": False,
        "state": False,
        "control": True,
        "direct": True,
    }

    assert earliest_failed_link(failures) is FailureLink.STATE
    assert earliest_failed_link({link.value: True for link in FailureLink}) is None


@pytest.mark.parametrize(
    ("failed", "family", "objective", "positions"),
    [
        ("control", "control", "proximal_control", (0, 0, 0)),
        ("state", "state", "J^T P g", (0, 0, 0)),
        ("direct", "route", "direct_pre_answer", (8, 0, 0)),
        ("propagation", "route", "propagation", (0, 4, 4)),
        ("parse", "parse", "format_loss", (0, 0, 0)),
    ],
)
def test_repair_plan_maps_each_failed_link_to_frozen_mechanism(
    failed: str,
    family: str,
    objective: str,
    positions: tuple[int, int, int],
) -> None:
    from promptcontrollab.prompt_control_repair import FailureLink, build_repair_plan

    outcomes = {link.value: True for link in FailureLink}
    outcomes[failed] = False
    plan = build_repair_plan(outcomes)

    assert plan.failed_link.value == failed
    assert plan.family.value == family
    assert plan.objective == objective
    assert (
        plan.pre_answer_positions,
        plan.propagation_source_positions,
        plan.propagation_target_positions,
    ) == positions
    assert plan.hyperparameters.updates == 25
    assert plan.hyperparameters.learning_rate == 0.03
    assert plan.hyperparameters.batch_size == 8
    assert plan.hyperparameters.auxiliary_gradient_ratio == 0.10


def test_state_direction_is_jacobian_transpose_projector_gradient() -> None:
    from promptcontrollab.prompt_control_repair import state_repair_direction

    jacobian = np.asarray([[1.0, 2.0], [3.0, 4.0], [1.0, -1.0]])
    projector = np.diag([1.0, 0.5, 0.0])
    gradient = np.asarray([2.0, 4.0, 8.0])

    result = state_repair_direction(jacobian, projector, gradient)

    assert result.tolist() == pytest.approx((8.0, 12.0))


def test_control_and_parse_losses_are_finite_protocol_objectives() -> None:
    from promptcontrollab.prompt_control_repair import (
        control_proximal_loss,
        parse_format_loss,
    )

    assert control_proximal_loss([2.0, 4.0], [1.0, 2.0]) == pytest.approx(5.0)
    assert parse_format_loss(0.8) == pytest.approx(-np.log(0.8))
    with pytest.raises(ValueError, match="probability"):
        parse_format_loss(0.0)


def test_random_family_is_uniform_and_wrong_family_uses_fixed_cycle() -> None:
    from promptcontrollab.prompt_control_repair import (
        RepairFamily,
        random_family_probabilities,
        select_random_family,
        wrong_repair_family,
    )

    probabilities = random_family_probabilities()
    assert probabilities == {
        RepairFamily.CONTROL: 0.25,
        RepairFamily.STATE: 0.25,
        RepairFamily.ROUTE: 0.25,
        RepairFamily.PARSE: 0.25,
    }
    assert [select_random_family(draw).value for draw in (0.0, 0.25, 0.50, 0.75)] == [
        "control",
        "state",
        "route",
        "parse",
    ]
    assert [
        wrong_repair_family(family).value
        for family in (
            RepairFamily.CONTROL,
            RepairFamily.STATE,
            RepairFamily.ROUTE,
            RepairFamily.PARSE,
        )
    ] == ["state", "route", "parse", "control"]
