"""Pure statistical protocol utilities for the three-model prompt-control Pilot."""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

SCALE_GRID = (0.005, 0.01, 0.02, 0.05)
GAUSS_LEGENDRE_ORDERS = (8, 16, 32, 64)
RIDGE_ALPHA_GRID = tuple(10.0**power for power in range(-4, 5))
RIDGE_FEATURE_SCHEMA = (
    "within_first_order",
    "outside_first_order",
    "state_norm_start",
    "state_norm_end",
    "prompt_norm",
    "spectral_tail",
)
RANDOM_BASELINE_COUNT = 32


@dataclass(frozen=True, slots=True)
class PairedTOSTResult:
    eligible: bool
    equivalent: bool
    reason: str
    item_count: int
    confidence_level: float
    margin_paired_sd: float
    mean_difference: float | None
    paired_sd: float | None
    equivalence_margin: float | None
    ci_low: float | None
    ci_high: float | None


def paired_token_normalized_tost(
    baseline: Sequence[float],
    candidate: Sequence[float],
    token_counts: Sequence[int | float],
    *,
    margin_paired_sd: float = 0.10,
    confidence_level: float = 0.90,
) -> PairedTOSTResult:
    """Run paired equivalence testing on per-item, per-token differences.

    Equivalence is declared only when the full 90% Student-t interval for the
    mean normalized paired difference lies strictly inside +/- 0.10 paired SD.
    Invalid, non-finite, or zero-variance samples return an ineligible result.
    """

    count = len(baseline)
    if count != len(candidate) or count != len(token_counts) or count < 2:
        return _ineligible_tost(count, "Paired inputs must have equal length of at least two.")
    if not math.isfinite(margin_paired_sd) or margin_paired_sd <= 0 or not 0 < confidence_level < 1:
        return _ineligible_tost(count, "TOST margin and confidence level are invalid.")
    normalized: list[float] = []
    for base, cand, tokens in zip(baseline, candidate, token_counts, strict=True):
        values = (float(base), float(cand), float(tokens))
        if not all(math.isfinite(value) for value in values) or values[2] <= 0:
            return _ineligible_tost(count, "Paired values must be finite and tokens positive.")
        difference = (values[1] - values[0]) / values[2]
        if not math.isfinite(difference):
            return _ineligible_tost(count, "Paired loss differences must remain finite.")
        normalized.append(difference)
    try:
        paired_sd = statistics.stdev(normalized)
        mean_difference = statistics.fmean(normalized)
    except (ArithmeticError, AttributeError, statistics.StatisticsError):
        return _ineligible_tost(count, "Paired summary statistics are numerically invalid.")
    if not math.isfinite(paired_sd) or paired_sd <= 0:
        return _ineligible_tost(count, "Paired variance is degenerate.")
    if not math.isfinite(mean_difference):
        return _ineligible_tost(count, "Paired mean difference is non-finite.")
    critical = _student_t_quantile((1.0 + confidence_level) / 2.0, count - 1)
    half_width = critical * paired_sd / math.sqrt(count)
    ci_low = mean_difference - half_width
    ci_high = mean_difference + half_width
    margin = margin_paired_sd * paired_sd
    if not all(math.isfinite(value) for value in (half_width, ci_low, ci_high, margin)):
        return _ineligible_tost(count, "Paired confidence bounds are non-finite.")
    equivalent = ci_low > -margin and ci_high < margin
    return PairedTOSTResult(
        eligible=True,
        equivalent=equivalent,
        reason=(
            "The 90% CI is wholly inside the equivalence bounds."
            if equivalent
            else "The 90% CI is not wholly inside the equivalence bounds."
        ),
        item_count=count,
        confidence_level=confidence_level,
        margin_paired_sd=margin_paired_sd,
        mean_difference=mean_difference,
        paired_sd=paired_sd,
        equivalence_margin=margin,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def select_largest_joint_scale(
    decisions: Mapping[float, Mapping[str, bool | PairedTOSTResult]],
) -> float | None:
    """Choose the largest frozen scale passing both ECQA and MATH-500."""

    actual = tuple(sorted(float(scale) for scale in decisions))
    if actual != SCALE_GRID:
        raise ValueError(f"Scale decisions must cover the frozen grid {SCALE_GRID}")
    passing: list[float] = []
    for scale in SCALE_GRID:
        task_results = decisions[scale]
        if set(task_results) != {"ECQA", "MATH-500"}:
            raise ValueError("Every scale must contain exactly ECQA and MATH-500")
        if all(_equivalence_passed(task_results[task]) for task in ("ECQA", "MATH-500")):
            passing.append(scale)
    return max(passing) if passing else None


@dataclass(frozen=True, slots=True)
class RidgeCandidate:
    rank: int
    alpha: float
    mean_error: float
    standard_error: float


def select_one_standard_error(candidates: Sequence[RidgeCandidate]) -> RidgeCandidate:
    """Apply one-SE then choose the smallest rank and smallest alpha."""

    if not candidates:
        raise ValueError("One-SE selection requires at least one candidate")
    for candidate in candidates:
        if candidate.rank <= 0:
            raise ValueError("Candidate rank must be positive")
        if (
            not all(
                math.isfinite(value)
                for value in (candidate.alpha, candidate.mean_error, candidate.standard_error)
            )
            or candidate.alpha <= 0
            or candidate.standard_error < 0
        ):
            raise ValueError("Candidate statistics must be finite and valid")
    best = min(candidates, key=lambda item: item.mean_error)
    threshold = best.mean_error + best.standard_error
    eligible = [candidate for candidate in candidates if candidate.mean_error <= threshold]
    return min(eligible, key=lambda item: (item.rank, item.alpha))


@dataclass(frozen=True, slots=True)
class GaussLegendreResult:
    converged: bool
    decision: str
    reason: str
    estimate: float | None
    order: int
    orders_attempted: tuple[int, ...]
    estimated_error: float | None
    relative_tolerance: float
    absolute_tolerance: float


def adaptive_gauss_legendre(
    integrand: Callable[[float], float],
    *,
    r0: float,
    r1: float,
    relative_tolerance: float = 0.01,
    orders: Sequence[int] = GAUSS_LEGENDRE_ORDERS,
) -> GaussLegendreResult:
    """Integrate over [0, 1] with the frozen 8->16->32->64 schedule."""

    endpoints = (float(r0), float(r1))
    frozen_orders = tuple(int(order) for order in orders)
    absolute_tolerance = 1e-6 * max(1.0, abs(endpoints[0]), abs(endpoints[1]))
    if (
        not all(math.isfinite(value) for value in endpoints)
        or not math.isfinite(relative_tolerance)
        or relative_tolerance <= 0
        or frozen_orders != GAUSS_LEGENDRE_ORDERS
    ):
        return GaussLegendreResult(
            converged=False,
            decision="FAIL",
            reason="Integration endpoints, tolerance, or order schedule are invalid.",
            estimate=None,
            order=0,
            orders_attempted=(),
            estimated_error=None,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - research extra is present in tests
        raise RuntimeError("NumPy is required for Gauss-Legendre integration") from exc
    previous: float | None = None
    last_error: float | None = None
    attempted: list[int] = []
    for order in frozen_orders:
        attempted.append(order)
        try:
            nodes, weights = _leggauss(order, np)
            positions = 0.5 * (nodes + 1.0)
            values = np.asarray([float(integrand(float(x))) for x in positions], dtype=float)
            estimate = float(0.5 * _safe_matmul(weights, values, np))
        except (ArithmeticError, TypeError, ValueError) as exc:
            return _failed_integration(
                reason=f"Integrand evaluation failed: {exc}",
                estimate=previous,
                order=order,
                attempted=tuple(attempted),
                error=last_error,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        if not math.isfinite(estimate):
            return _failed_integration(
                reason="Integrand produced a non-finite quadrature estimate.",
                estimate=None,
                order=order,
                attempted=tuple(attempted),
                error=None,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
            )
        if previous is not None:
            last_error = abs(estimate - previous)
            allowed = max(
                absolute_tolerance,
                relative_tolerance * max(abs(estimate), abs(previous)),
            )
            if last_error <= allowed:
                return GaussLegendreResult(
                    converged=True,
                    decision="PASS",
                    reason="Successive Gauss-Legendre estimates met tolerance.",
                    estimate=estimate,
                    order=order,
                    orders_attempted=tuple(attempted),
                    estimated_error=last_error,
                    relative_tolerance=relative_tolerance,
                    absolute_tolerance=absolute_tolerance,
                )
        previous = estimate
    return _failed_integration(
        reason="Gauss-Legendre estimates did not converge by order 64.",
        estimate=previous,
        order=frozen_orders[-1],
        attempted=tuple(attempted),
        error=last_error,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


@dataclass(frozen=True, slots=True)
class StandardizedRidgeModel:
    feature_names: tuple[str, ...]
    alpha: float
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, rows: Sequence[Mapping[str, float]]) -> tuple[float, ...]:
        matrix = _feature_matrix(rows, self.feature_names)
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("NumPy is required for Ridge prediction") from exc
        standardized = (matrix - np.asarray(self.feature_means)) / np.asarray(self.feature_scales)
        values = self.intercept + _safe_matmul(
            standardized,
            np.asarray(self.coefficients),
            np,
        )
        return tuple(float(value) for value in values)


def fit_standardized_ridge(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    *,
    alpha: float,
    feature_names: Sequence[str] = RIDGE_FEATURE_SCHEMA,
) -> StandardizedRidgeModel:
    """Fit Ridge after train-only standardization on a declared frozen feature subset."""

    names = tuple(feature_names)
    if (
        not names
        or len(names) != len(set(names))
        or any(name not in RIDGE_FEATURE_SCHEMA for name in names)
    ):
        raise ValueError(
            f"Every declared Ridge feature must be a unique member of {RIDGE_FEATURE_SCHEMA}"
        )
    matrix = _feature_matrix(rows, names)
    if len(rows) != len(targets) or not rows:
        raise ValueError("Ridge rows and targets must be equally sized and non-empty")
    alpha_value = float(alpha)
    alpha_allowed = any(
        math.isclose(alpha_value, item, rel_tol=0.0, abs_tol=1e-12) for item in RIDGE_ALPHA_GRID
    )
    if not alpha_allowed:
        raise ValueError(f"Ridge alpha must come from the alpha grid {RIDGE_ALPHA_GRID}")
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NumPy is required for standardized Ridge") from exc
    target = np.asarray(tuple(float(value) for value in targets), dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("Ridge targets must be finite")
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales = np.where(scales > 0, scales, 1.0)
    standardized = (matrix - means) / scales
    intercept = float(target.mean())
    centered_target = target - intercept
    gram = _safe_matmul(standardized.T, standardized, np)
    coefficients = _safe_solve(
        gram + alpha_value * np.eye(standardized.shape[1]),
        _safe_matmul(standardized.T, centered_target, np),
        np,
    )
    return StandardizedRidgeModel(
        feature_names=names,
        alpha=alpha_value,
        feature_means=tuple(float(value) for value in means),
        feature_scales=tuple(float(value) for value in scales),
        coefficients=tuple(float(value) for value in coefficients),
        intercept=intercept,
    )


def aggregate_matched_rank_random_baselines(
    item_values: Sequence[Sequence[float]],
    *,
    baseline_ranks: Sequence[int],
    target_rank: int,
) -> tuple[float, ...]:
    """Aggregate 32 predeclared matched-rank baselines by per-item median."""

    if len(item_values) != RANDOM_BASELINE_COUNT or len(baseline_ranks) != RANDOM_BASELINE_COUNT:
        raise ValueError("Random baseline aggregation requires exactly 32 baselines")
    if target_rank <= 0 or any(rank != target_rank for rank in baseline_ranks):
        raise ValueError("Every random baseline must use the matched rank")
    widths = {len(row) for row in item_values}
    if len(widths) != 1 or not widths or next(iter(widths)) == 0:
        raise ValueError("Random baselines must contain the same nonzero item count")
    width = next(iter(widths))
    columns: list[list[float]] = [[] for _ in range(width)]
    for row in item_values:
        for index, raw_value in enumerate(row):
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError("Random baseline values must be finite")
            columns[index].append(value)
    return tuple(float(statistics.median(column)) for column in columns)


class GateDecision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True, slots=True)
class RobustnessGateResult:
    name: str
    decision: GateDecision
    failed_metrics: tuple[str, ...]
    uncertain_metrics: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PilotRobustnessSummary:
    decision: GateDecision
    scientific_status: str
    supported_within_scope: bool


def evaluate_operating_point_gate(
    *,
    overlap: float | None,
    sign_agreement: float | None,
    mae_degradation: float | None,
) -> RobustnessGateResult:
    """Apply overlap >= .80, sign >= .90, and MAE degradation <= .10."""

    return _evaluate_threshold_gate(
        "operating_point",
        {
            "overlap": (_unit_interval_or_none(overlap), "minimum", 0.80),
            "sign_agreement": (_unit_interval_or_none(sign_agreement), "minimum", 0.90),
            "mae_degradation": (mae_degradation, "maximum", 0.10),
        },
    )


def evaluate_multi_position_gate(
    *,
    sign_agreement: float | None,
    median_within_share_difference: float | None,
    cumulative_outside_fraction: float | None,
) -> RobustnessGateResult:
    """Apply multi-position sign/share/outside-effect robustness thresholds."""

    return _evaluate_threshold_gate(
        "multi_position",
        {
            "sign_agreement": (_unit_interval_or_none(sign_agreement), "minimum", 0.90),
            "median_within_share_difference": (
                _unit_interval_or_none(median_within_share_difference),
                "maximum",
                0.20,
            ),
            "cumulative_outside_fraction": (
                _unit_interval_or_none(cumulative_outside_fraction),
                "maximum",
                0.10,
            ),
        },
    )


def summarize_pilot_robustness(
    *gates: RobustnessGateResult,
) -> PilotRobustnessSummary:
    """Summarize gate evidence while keeping Pilot claims non-confirmatory."""

    if not gates:
        decision = GateDecision.UNCERTAIN
    elif any(gate.decision is GateDecision.FAIL for gate in gates):
        decision = GateDecision.FAIL
    elif any(gate.decision is GateDecision.UNCERTAIN for gate in gates):
        decision = GateDecision.UNCERTAIN
    else:
        decision = GateDecision.PASS
    return PilotRobustnessSummary(
        decision=decision,
        scientific_status="INCONCLUSIVE",
        supported_within_scope=False,
    )


def _evaluate_threshold_gate(
    name: str,
    metrics: Mapping[str, tuple[float | None, str, float]],
) -> RobustnessGateResult:
    failed: list[str] = []
    uncertain: list[str] = []
    for metric_name, (raw_value, direction, threshold) in metrics.items():
        if raw_value is None:
            uncertain.append(metric_name)
            continue
        value = float(raw_value)
        if not math.isfinite(value):
            uncertain.append(metric_name)
            continue
        if (direction == "minimum" and value < threshold) or (
            direction == "maximum" and value > threshold
        ):
            failed.append(metric_name)
    if failed:
        decision = GateDecision.FAIL
    elif uncertain:
        decision = GateDecision.UNCERTAIN
    else:
        decision = GateDecision.PASS
    return RobustnessGateResult(
        name=name,
        decision=decision,
        failed_metrics=tuple(failed),
        uncertain_metrics=tuple(uncertain),
    )


def _unit_interval_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) and 0 <= numeric <= 1 else None


def _feature_matrix(rows: Sequence[Mapping[str, float]], names: tuple[str, ...]) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NumPy is required for Ridge features") from exc
    expected = set(names)
    matrix: list[list[float]] = []
    for row in rows:
        if set(row) != expected:
            raise ValueError(f"Ridge feature schema must be exactly {names}")
        values = [float(row[name]) for name in names]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Ridge features must be finite")
        matrix.append(values)
    return np.asarray(matrix, dtype=float)


def _equivalence_passed(value: bool | PairedTOSTResult) -> bool:
    return value if isinstance(value, bool) else value.eligible and value.equivalent


def _ineligible_tost(count: int, reason: str) -> PairedTOSTResult:
    return PairedTOSTResult(
        eligible=False,
        equivalent=False,
        reason=reason,
        item_count=count,
        confidence_level=0.90,
        margin_paired_sd=0.10,
        mean_difference=None,
        paired_sd=None,
        equivalence_margin=None,
        ci_low=None,
        ci_high=None,
    )


def _student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    if "torch" in sys.modules:
        from statistics import NormalDist

        z = NormalDist().inv_cdf(probability)
        df = float(degrees_of_freedom)
        return z + (z**3 + z) / (4.0 * df)
    try:
        from scipy.stats import t
    except ImportError:  # pragma: no cover - conservative asymptotic fallback
        from statistics import NormalDist

        z = NormalDist().inv_cdf(probability)
        df = float(degrees_of_freedom)
        return z + (z**3 + z) / (4.0 * df)
    return float(t.ppf(probability, degrees_of_freedom))


def _safe_solve(matrix: Any, target: Any, np: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is None:
        return np.linalg.solve(matrix, target)
    matrix_tensor = torch.as_tensor(matrix, dtype=torch.float64)
    target_tensor = torch.as_tensor(target, dtype=torch.float64)
    return torch.linalg.solve(matrix_tensor, target_tensor).cpu().numpy()


def _safe_matmul(left: Any, right: Any, np: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is None:
        return np.matmul(left, right)
    left_tensor = torch.as_tensor(left, dtype=torch.float64)
    right_tensor = torch.as_tensor(right, dtype=torch.float64)
    return torch.matmul(left_tensor, right_tensor).cpu().numpy()


def _leggauss(order: int, np: Any) -> tuple[Any, Any]:
    torch = sys.modules.get("torch")
    if torch is None:
        return cast(tuple[Any, Any], np.polynomial.legendre.leggauss(order))
    indices = torch.arange(1, order, dtype=torch.float64)
    beta = indices / torch.sqrt(4.0 * indices**2 - 1.0)
    matrix = torch.zeros((order, order), dtype=torch.float64)
    matrix.diagonal(offset=1).copy_(beta)
    matrix.diagonal(offset=-1).copy_(beta)
    nodes, vectors = torch.linalg.eigh(matrix)
    weights = 2.0 * vectors[0] ** 2
    return nodes.cpu().numpy(), weights.cpu().numpy()


def gauss_legendre_nodes_weights(order: int) -> tuple[Any, Any]:
    """Return quadrature nodes without mixing NumPy/MKL with a loaded Torch runtime."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NumPy is required for Gauss-Legendre integration") from exc
    return _leggauss(order, np)


def _failed_integration(
    *,
    reason: str,
    estimate: float | None,
    order: int,
    attempted: tuple[int, ...],
    error: float | None,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> GaussLegendreResult:
    return GaussLegendreResult(
        converged=False,
        decision="FAIL",
        reason=reason,
        estimate=estimate,
        order=order,
        orders_attempted=attempted,
        estimated_error=error,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )
