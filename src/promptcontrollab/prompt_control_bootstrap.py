"""Item-by-run two-way cluster bootstrap for fixed experimental panels."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClusterObservation:
    """One scalar contrast indexed by an item cluster and a run cluster."""

    item_id: str
    run_id: str
    value: float

    def __post_init__(self) -> None:
        if not self.item_id.strip() or not self.run_id.strip():
            raise ValueError("item_id and run_id must be non-empty")
        if not math.isfinite(self.value):
            raise ValueError("cluster observation value must be finite")


@dataclass(frozen=True)
class TwoWayClusterBootstrapResult:
    """Point estimate and percentile interval from pigeonhole resampling."""

    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_observations: int
    n_items: int
    n_runs: int
    requested_samples: int
    successful_samples: int
    seed: int


def two_way_cluster_bootstrap(
    observations: Sequence[ClusterObservation],
    *,
    samples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> TwoWayClusterBootstrapResult:
    """Independently resample item and run clusters with replacement.

    Each cell receives the product of its resampled item and run
    multiplicities.  This is the two-way pigeonhole bootstrap and preserves
    dependence induced by both axes.  Missing cells are allowed, but a draw
    with no observed intersection is discarded and reported.
    """

    records = tuple(observations)
    if not records:
        raise ValueError("observations must be non-empty")
    if isinstance(samples, bool) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between zero and one")
    item_ids = tuple(sorted({record.item_id for record in records}))
    run_ids = tuple(sorted({record.run_id for record in records}))
    if len(item_ids) < 2 or len(run_ids) < 2:
        raise ValueError("two-way clustering requires at least two item and two run clusters")

    estimate = sum(record.value for record in records) / len(records)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        item_counts = Counter(rng.choice(item_ids) for _ in item_ids)
        run_counts = Counter(rng.choice(run_ids) for _ in run_ids)
        weighted_sum = 0.0
        total_weight = 0
        for record in records:
            weight = item_counts[record.item_id] * run_counts[record.run_id]
            weighted_sum += weight * record.value
            total_weight += weight
        if total_weight:
            estimates.append(weighted_sum / total_weight)

    minimum_successful = max(1, math.ceil(samples * 0.90))
    if len(estimates) < minimum_successful:
        msg = (
            "too few successful two-way bootstrap draws; the item-by-run panel "
            "is too sparse for the requested interval"
        )
        raise ValueError(msg)
    estimates.sort()
    alpha = (1.0 - confidence_level) / 2.0
    return TwoWayClusterBootstrapResult(
        estimate=estimate,
        ci_low=_quantile(estimates, alpha),
        ci_high=_quantile(estimates, 1.0 - alpha),
        confidence_level=confidence_level,
        n_observations=len(records),
        n_items=len(item_ids),
        n_runs=len(run_ids),
        requested_samples=samples,
        successful_samples=len(estimates),
        seed=seed,
    )


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a quantile of an empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)
