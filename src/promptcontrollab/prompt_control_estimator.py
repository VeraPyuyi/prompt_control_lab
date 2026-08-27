"""Cross-fitted prompt-effect estimators for raw white-box observations.

The caller is responsible for passing calibration observations that are
disjoint from evaluation observations.  This module makes that separation
visible in result metadata and never fits a basis inside an effect estimator.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray
else:
    ArrayLike = object
    NDArray = object


SubspaceMode = Literal["uncentered", "centered", "whitened"]


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - exercised in minimal installs
        msg = (
            "Prompt-control estimators require the optional research dependency; "
            "install promptcontrollab[research]."
        )
        raise RuntimeError(msg) from exc
    return numpy


@dataclass(frozen=True)
class EmpiricalPerturbationSubspace:
    """A calibration-only linear subspace in the original state coordinates."""

    basis: NDArray[np.float64]
    projector: NDArray[np.float64]
    spectrum: NDArray[np.float64]
    rank: int
    state_dimension: int
    calibration_sample_count: int
    method: str
    operating_point: str
    calibration_distribution: str
    leading_energy: float
    tail_energy: float
    total_energy: float
    cumulative_energy_fraction: float
    participation_ratio: float
    feature_mean: NDArray[np.float64]
    feature_scale: NDArray[np.float64]

    def project(self, vector: ArrayLike) -> NDArray[np.float64]:
        """Project one state-space vector onto the empirical subspace."""

        np_module = _numpy()
        array = np_module.asarray(vector, dtype=float)
        if array.shape != (self.state_dimension,):
            msg = f"vector must have shape ({self.state_dimension},)"
            raise ValueError(msg)
        if not np_module.isfinite(array).all():
            raise ValueError("vector must contain only finite values")
        return cast("NDArray[np.float64]", _safe_matmul(self.projector, array, np_module))


@dataclass(frozen=True)
class IntegratedGradientDecomposition:
    """Subspace-in, subspace-out, and integration-remainder effects."""

    true_effect: float
    within_effect: float
    outside_effect: float
    numerical_remainder: float
    relative_reconstruction_error: float
    integration_steps: int
    readout_positions: tuple[str, ...]
    position_within_effects: tuple[float, ...]
    position_outside_effects: tuple[float, ...]
    position_component_disagreement: bool

    @property
    def reconstructed_effect(self) -> float:
        return self.within_effect + self.outside_effect + self.numerical_remainder

    @property
    def dominant_component(self) -> Literal["within", "outside", "tie"]:
        within = abs(self.within_effect)
        outside = abs(self.outside_effect)
        if within == outside:
            return "tie"
        return "within" if within > outside else "outside"


@dataclass(frozen=True)
class IGQualityGate:
    """Predeclared aggregate reconstruction-quality gate."""

    sample_count: int
    passing_count: int
    pass_fraction: float
    relative_error_limit: float
    required_pass_fraction: float
    passed: bool


@dataclass(frozen=True)
class FunctionalInstabilityDecomposition:
    """Signed attribution of pairwise functional-instability energy."""

    total_energy: float
    within_signed_energy: float
    outside_signed_energy: float
    numerical_signed_energy: float
    item_within_contributions: tuple[float, ...]
    item_outside_contributions: tuple[float, ...]
    item_numerical_contributions: tuple[float, ...]

    @property
    def component_sum(self) -> float:
        return (
            self.within_signed_energy
            + self.outside_signed_energy
            + self.numerical_signed_energy
        )


@dataclass(frozen=True)
class BehaviorEndpointDecomposition:
    """Exact parseability versus conditional-correctness decomposition."""

    accuracy_delta: float
    parseability_contribution: float
    conditional_correctness_contribution: float
    residual: float


@dataclass(frozen=True)
class RoutingFactorialDecomposition:
    """Symmetric main effects and interaction for a two-by-two intervention."""

    m00: float
    m10: float
    m01: float
    m11: float
    direct_main_effect: float
    intermediate_main_effect: float
    interaction: float


def fit_empirical_subspace(
    calibration_deltas: ArrayLike,
    *,
    rank: int,
    operating_point: str,
    calibration_distribution: str,
    mode: SubspaceMode = "uncentered",
    whitening_epsilon: float = 1e-12,
) -> EmpiricalPerturbationSubspace:
    """Fit a perturbation subspace using calibration observations only.

    ``uncentered`` eigendecomposes the uncentered second moment and is the
    primary analysis.  ``centered`` and coordinate-wise ``whitened`` modes are
    declared sensitivity analyses.  Whitened directions are mapped back to the
    original state coordinates and orthonormalized before projection.
    """

    np_module = _numpy()
    matrix = np_module.asarray(calibration_deltas, dtype=float)
    if not np_module.isfinite(matrix).all():
        raise ValueError("calibration_deltas must contain only finite values")
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("calibration_deltas must be a two-dimensional matrix with two rows")
    max_rank = min(matrix.shape)
    if isinstance(rank, bool) or rank < 1 or rank > max_rank:
        msg = f"rank must be between 1 and {max_rank}"
        raise ValueError(msg)
    if mode not in {"uncentered", "centered", "whitened"}:
        raise ValueError("mode must be uncentered, centered, or whitened")
    if whitening_epsilon <= 0 or not math.isfinite(whitening_epsilon):
        raise ValueError("whitening_epsilon must be positive and finite")
    if not operating_point.strip():
        raise ValueError("operating_point must be non-empty")
    if not calibration_distribution.strip():
        raise ValueError("calibration_distribution must be non-empty")

    dimension = int(matrix.shape[1])
    mean = np_module.zeros(dimension, dtype=float)
    scale = np_module.ones(dimension, dtype=float)
    working = matrix.copy()
    method = "uncentered_second_moment"
    if mode in {"centered", "whitened"}:
        mean = matrix.mean(axis=0)
        working = matrix - mean
        method = "centered_second_moment"
    if mode == "whitened":
        empirical_scale = working.std(axis=0, ddof=1)
        scale = np_module.where(empirical_scale > whitening_epsilon, empirical_scale, 1.0)
        working = working / scale
        method = "coordinate_whitened_second_moment"

    _left, singular_values, right_transpose = _safe_svd(working, np_module)
    tolerance = max(working.shape) * np_module.finfo(float).eps * singular_values[0]
    numerical_rank = int(np_module.sum(singular_values > tolerance))
    if rank > numerical_rank:
        msg = f"rank {rank} exceeds calibration matrix numerical rank {numerical_rank}"
        raise ValueError(msg)

    directions = right_transpose[:rank].T
    if mode == "whitened":
        directions = scale[:, None] * directions
        directions, _triangular = _safe_qr(directions, np_module)
    basis = directions[:, :rank]
    projector = _safe_matmul(basis, basis.T, np_module)
    spectrum = (singular_values**2) / float(matrix.shape[0])
    leading_energy = float(np_module.sum(spectrum[:rank]))
    tail_energy = float(np_module.sum(spectrum[rank:]))
    total_energy = leading_energy + tail_energy
    cumulative_fraction = leading_energy / total_energy
    participation_ratio = float(total_energy**2 / np_module.sum(spectrum**2))
    return EmpiricalPerturbationSubspace(
        basis=basis,
        projector=projector,
        spectrum=spectrum,
        rank=rank,
        state_dimension=dimension,
        calibration_sample_count=int(matrix.shape[0]),
        method=method,
        operating_point=operating_point,
        calibration_distribution=calibration_distribution,
        leading_energy=leading_energy,
        tail_energy=tail_energy,
        total_energy=total_energy,
        cumulative_energy_fraction=cumulative_fraction,
        participation_ratio=participation_ratio,
        feature_mean=mean,
        feature_scale=scale,
    )


def decompose_integrated_gradients(
    *,
    state_delta: ArrayLike,
    path_gradients: ArrayLike,
    subspace: EmpiricalPerturbationSubspace,
    true_effect: float,
    path_positions: ArrayLike | None = None,
    readout_positions: Sequence[str] | None = None,
    denominator_floor: float = 1e-12,
) -> IntegratedGradientDecomposition:
    """Decompose a true readout change along a fixed state-space path."""

    np_module = _numpy()
    delta = np_module.asarray(state_delta, dtype=float)
    gradients = np_module.asarray(path_gradients, dtype=float)
    if delta.shape != (subspace.state_dimension,):
        msg = f"state_delta must have shape ({subspace.state_dimension},)"
        raise ValueError(msg)
    if gradients.ndim == 2:
        gradients = gradients[None, :, :]
    if gradients.ndim != 3 or gradients.shape[2] != subspace.state_dimension:
        msg = (
            "path_gradients must have shape (steps, state) or "
            "(readout_positions, steps, state)"
        )
        raise ValueError(msg)
    if gradients.shape[0] < 1 or gradients.shape[1] < 1:
        raise ValueError("path_gradients must contain at least one step")
    if not np_module.isfinite(delta).all() or not np_module.isfinite(gradients).all():
        raise ValueError("integrated-gradient inputs must contain only finite values")
    if not math.isfinite(true_effect):
        raise ValueError("true_effect must be finite")
    if denominator_floor <= 0 or not math.isfinite(denominator_floor):
        raise ValueError("denominator_floor must be positive and finite")

    position_count = int(gradients.shape[0])
    steps = int(gradients.shape[1])
    if readout_positions is None:
        position_names = (
            ("primary_readout",)
            if position_count == 1
            else tuple(f"readout_{index}" for index in range(position_count))
        )
    else:
        position_names = tuple(readout_positions)
    if len(position_names) != position_count or any(not item.strip() for item in position_names):
        raise ValueError("readout_positions must name every readout position")
    if path_positions is None:
        positions = np_module.linspace(0.0, 1.0, steps) if steps > 1 else np_module.asarray([0.0])
    else:
        positions = np_module.asarray(path_positions, dtype=float)
    if positions.shape != (steps,) or not np_module.isfinite(positions).all():
        raise ValueError("path_positions must be a finite vector matching gradient steps")
    if steps > 1:
        if not np_module.all(np_module.diff(positions) > 0):
            raise ValueError("path_positions must be strictly increasing")
        if not np_module.isclose(positions[0], 0.0) or not np_module.isclose(positions[-1], 1.0):
            raise ValueError("path_positions must span the closed interval from zero to one")

    within_delta = _safe_matmul(subspace.projector, delta, np_module)
    outside_delta = delta - within_delta
    within_curves = _safe_matmul(gradients, within_delta, np_module)
    outside_curves = _safe_matmul(gradients, outside_delta, np_module)
    if steps == 1:
        position_within = tuple(float(value) for value in within_curves[:, 0])
        position_outside = tuple(float(value) for value in outside_curves[:, 0])
    else:
        position_within = tuple(
            float(np_module.trapz(curve, x=positions)) for curve in within_curves
        )
        position_outside = tuple(
            float(np_module.trapz(curve, x=positions)) for curve in outside_curves
        )
    within_effect = sum(position_within)
    outside_effect = sum(position_outside)
    dominant_components = tuple(
        "within" if abs(inside) >= abs(outside) else "outside"
        for inside, outside in zip(position_within, position_outside, strict=True)
    )
    position_disagreement = len(set(dominant_components)) > 1
    remainder = float(true_effect - within_effect - outside_effect)
    relative_error = abs(remainder) / max(abs(true_effect), denominator_floor)
    return IntegratedGradientDecomposition(
        true_effect=float(true_effect),
        within_effect=within_effect,
        outside_effect=outside_effect,
        numerical_remainder=remainder,
        relative_reconstruction_error=relative_error,
        integration_steps=steps,
        readout_positions=position_names,
        position_within_effects=position_within,
        position_outside_effects=position_outside,
        position_component_disagreement=position_disagreement,
    )


def evaluate_ig_quality_gate(
    results: Sequence[IntegratedGradientDecomposition],
    *,
    relative_error_limit: float = 0.01,
    required_pass_fraction: float = 0.99,
) -> IGQualityGate:
    """Evaluate the predeclared per-sample reconstruction gate."""

    if not results:
        raise ValueError("results must be non-empty")
    if relative_error_limit < 0 or not math.isfinite(relative_error_limit):
        raise ValueError("relative_error_limit must be non-negative and finite")
    if not 0 <= required_pass_fraction <= 1:
        raise ValueError("required_pass_fraction must lie between zero and one")
    passing = sum(
        result.relative_reconstruction_error <= relative_error_limit for result in results
    )
    fraction = passing / len(results)
    return IGQualityGate(
        sample_count=len(results),
        passing_count=passing,
        pass_fraction=fraction,
        relative_error_limit=relative_error_limit,
        required_pass_fraction=required_pass_fraction,
        passed=fraction >= required_pass_fraction,
    )


def localization_accuracy(
    results: Sequence[IntegratedGradientDecomposition],
    expected_components: Sequence[Literal["within", "outside"]],
) -> float:
    """Fraction of toy samples whose dominant path is localized correctly."""

    if not results or len(results) != len(expected_components):
        raise ValueError("results and expected_components must be equally sized and non-empty")
    valid = {"within", "outside"}
    if any(component not in valid for component in expected_components):
        raise ValueError("expected components must be within or outside")
    if any(result.dominant_component == "tie" for result in results):
        raise ValueError("toy localization effects must be nonzero and non-tied")
    correct = sum(
        result.dominant_component == expected
        for result, expected in zip(results, expected_components, strict=True)
    )
    return correct / len(results)


def decompose_functional_instability(
    *,
    total_effects: Sequence[float],
    within_effects: Sequence[float],
    outside_effects: Sequence[float],
    numerical_remainders: Sequence[float] | None = None,
) -> FunctionalInstabilityDecomposition:
    """Attribute mean squared pair effects using signed inner products."""

    totals = _finite_float_tuple(total_effects, "total_effects")
    within = _finite_float_tuple(within_effects, "within_effects")
    outside = _finite_float_tuple(outside_effects, "outside_effects")
    if not totals or len(totals) != len(within) or len(totals) != len(outside):
        raise ValueError("effect sequences must be equally sized and non-empty")
    if numerical_remainders is None:
        numerical = tuple(
            total - inside - out for total, inside, out in zip(totals, within, outside, strict=True)
        )
    else:
        numerical = _finite_float_tuple(numerical_remainders, "numerical_remainders")
        if len(numerical) != len(totals):
            raise ValueError("numerical_remainders must match total_effects")
        for index, (total, inside, out, remainder) in enumerate(
            zip(totals, within, outside, numerical, strict=True)
        ):
            if not math.isclose(total, inside + out + remainder, rel_tol=1e-9, abs_tol=1e-12):
                msg = f"components do not reconstruct total_effects at index {index}"
                raise ValueError(msg)

    inside_items = tuple(total * inside for total, inside in zip(totals, within, strict=True))
    outside_items = tuple(total * out for total, out in zip(totals, outside, strict=True))
    numerical_items = tuple(
        total * remainder for total, remainder in zip(totals, numerical, strict=True)
    )
    return FunctionalInstabilityDecomposition(
        total_energy=_mean(tuple(total * total for total in totals)),
        within_signed_energy=_mean(inside_items),
        outside_signed_energy=_mean(outside_items),
        numerical_signed_energy=_mean(numerical_items),
        item_within_contributions=inside_items,
        item_outside_contributions=outside_items,
        item_numerical_contributions=numerical_items,
    )


def decompose_behavior_endpoint(
    *,
    parseability_a: float,
    conditional_correctness_a: float,
    parseability_b: float,
    conditional_correctness_b: float,
) -> BehaviorEndpointDecomposition:
    """Decompose an accuracy difference without conflating format and knowledge."""

    values = {
        "parseability_a": parseability_a,
        "conditional_correctness_a": conditional_correctness_a,
        "parseability_b": parseability_b,
        "conditional_correctness_b": conditional_correctness_b,
    }
    for field_name, value in values.items():
        if not math.isfinite(value) or not 0 <= value <= 1:
            msg = f"{field_name} must lie between zero and one"
            raise ValueError(msg)
    accuracy_delta = parseability_a * conditional_correctness_a - (
        parseability_b * conditional_correctness_b
    )
    parseability = (parseability_a - parseability_b) * (
        conditional_correctness_a + conditional_correctness_b
    ) / 2.0
    correctness = (conditional_correctness_a - conditional_correctness_b) * (
        parseability_a + parseability_b
    ) / 2.0
    residual = accuracy_delta - parseability - correctness
    return BehaviorEndpointDecomposition(
        accuracy_delta=accuracy_delta,
        parseability_contribution=parseability,
        conditional_correctness_contribution=correctness,
        residual=residual,
    )


def decompose_routing_factorial(
    *,
    m00: float,
    m10: float,
    m01: float,
    m11: float,
) -> RoutingFactorialDecomposition:
    """Compute direct, propagated, and interaction effects for four arms."""

    arms = (float(m00), float(m10), float(m01), float(m11))
    if not all(math.isfinite(value) for value in arms):
        raise ValueError("routing arm outcomes must be finite")
    direct = 0.5 * ((m10 - m00) + (m11 - m01))
    intermediate = 0.5 * ((m01 - m00) + (m11 - m10))
    interaction = m11 - m10 - m01 + m00
    return RoutingFactorialDecomposition(
        m00=float(m00),
        m10=float(m10),
        m01=float(m01),
        m11=float(m11),
        direct_main_effect=direct,
        intermediate_main_effect=intermediate,
        interaction=interaction,
    )


def _finite_float_tuple(values: Sequence[float], field_name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        msg = f"{field_name} must contain only finite values"
        raise ValueError(msg)
    return result


def _safe_svd(matrix: Any, np_module: Any) -> tuple[Any, Any, Any]:
    """Avoid mixing Anaconda NumPy and an already-loaded PyTorch OpenMP runtime."""

    torch = sys.modules.get("torch")
    if torch is None:
        return cast(tuple[Any, Any, Any], np_module.linalg.svd(matrix, full_matrices=False))
    tensor = torch.as_tensor(matrix, dtype=torch.float64)
    left, singular, right = torch.linalg.svd(tensor, full_matrices=False)
    return left.cpu().numpy(), singular.cpu().numpy(), right.cpu().numpy()


def _safe_qr(matrix: Any, np_module: Any) -> tuple[Any, Any]:
    torch = sys.modules.get("torch")
    if torch is None:
        return cast(tuple[Any, Any], np_module.linalg.qr(matrix, mode="reduced"))
    tensor = torch.as_tensor(matrix, dtype=torch.float64)
    q_value, r_value = torch.linalg.qr(tensor, mode="reduced")
    return q_value.cpu().numpy(), r_value.cpu().numpy()


def _safe_matmul(left: Any, right: Any, np_module: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is None:
        return np_module.matmul(left, right)
    left_tensor = torch.as_tensor(left, dtype=torch.float64)
    right_tensor = torch.as_tensor(right, dtype=torch.float64)
    return torch.matmul(left_tensor, right_tensor).cpu().numpy()


def _mean(values: tuple[float, ...]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)
