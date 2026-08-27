from __future__ import annotations

import pytest


def test_two_way_cluster_bootstrap_resamples_items_and_runs_deterministically() -> None:
    from promptcontrollab.prompt_control_bootstrap import (
        ClusterObservation,
        two_way_cluster_bootstrap,
    )

    observations = [
        ClusterObservation(item_id=f"item-{item}", run_id=f"run-{run}", value=item + run)
        for item in range(4)
        for run in range(3)
    ]
    first = two_way_cluster_bootstrap(observations, samples=500, seed=19)
    second = two_way_cluster_bootstrap(observations, samples=500, seed=19)

    assert first == second
    assert first.estimate == pytest.approx(2.5)
    assert first.n_items == 4
    assert first.n_runs == 3
    assert first.ci_low < first.estimate < first.ci_high
    assert first.successful_samples == 500


def test_two_way_cluster_bootstrap_constant_cells_have_degenerate_interval() -> None:
    from promptcontrollab.prompt_control_bootstrap import (
        ClusterObservation,
        two_way_cluster_bootstrap,
    )

    observations = [
        ClusterObservation(item_id=f"i-{item}", run_id=f"r-{run}", value=4.25)
        for item in range(2)
        for run in range(2)
    ]
    result = two_way_cluster_bootstrap(observations, samples=100, seed=3)
    assert result.estimate == pytest.approx(4.25)
    assert result.ci_low == pytest.approx(4.25)
    assert result.ci_high == pytest.approx(4.25)


def test_two_way_cluster_bootstrap_requires_two_clusters_per_axis() -> None:
    from promptcontrollab.prompt_control_bootstrap import (
        ClusterObservation,
        two_way_cluster_bootstrap,
    )

    with pytest.raises(ValueError, match="at least two item and two run"):
        two_way_cluster_bootstrap(
            [ClusterObservation(item_id="i", run_id="r", value=1.0)],
            samples=10,
            seed=1,
        )
