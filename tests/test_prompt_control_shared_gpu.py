from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest


def test_shared_gpu_policy_has_frozen_defaults() -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    policy = SharedGpuPolicy()

    assert policy.admission_window_seconds == 600
    assert policy.poll_seconds == 60
    assert policy.minimum_free_memory_mib == 57344
    assert policy.process_memory_cap_mib == 45056
    assert policy.reserve_memory_mib == 12288
    assert policy.maximum_external_growth_mib == 2048
    assert policy.maximum_median_utilization_percent == 40
    assert policy.maximum_peak_utilization_percent == 70
    assert policy.emergency_free_memory_mib == 10240
    assert policy.external_growth_stop_mib == 8192
    assert policy.maximum_parallel_models == 3
    assert not hasattr(policy, "__dict__")
    with pytest.raises(FrozenInstanceError):
        policy.poll_seconds = 30  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("admission_window_seconds", 0),
        ("poll_seconds", 0),
        ("minimum_free_memory_mib", 0),
        ("process_memory_cap_mib", 0),
        ("reserve_memory_mib", -1),
        ("maximum_external_growth_mib", -1),
        ("maximum_median_utilization_percent", -1),
        ("maximum_peak_utilization_percent", 101),
        ("emergency_free_memory_mib", 0),
        ("external_growth_stop_mib", -1),
        ("maximum_parallel_models", 0),
    ],
)
def test_shared_gpu_policy_rejects_invalid_field_ranges(
    field_name: str, value: int
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    with pytest.raises(ValueError, match=field_name):
        SharedGpuPolicy(**{field_name: value})


@pytest.mark.parametrize(
    "field_name",
    [
        "admission_window_seconds",
        "poll_seconds",
        "minimum_free_memory_mib",
        "process_memory_cap_mib",
        "reserve_memory_mib",
        "maximum_external_growth_mib",
        "maximum_median_utilization_percent",
        "maximum_peak_utilization_percent",
        "emergency_free_memory_mib",
        "external_growth_stop_mib",
        "maximum_parallel_models",
    ],
)
def test_shared_gpu_policy_rejects_booleans(field_name: str) -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    with pytest.raises(ValueError, match=field_name):
        SharedGpuPolicy(**{field_name: True})


@pytest.mark.parametrize(
    "overrides",
    [
        {"admission_window_seconds": 30, "poll_seconds": 31},
        {"minimum_free_memory_mib": 100, "reserve_memory_mib": 100},
        {"minimum_free_memory_mib": 100, "emergency_free_memory_mib": 101},
        {"maximum_external_growth_mib": 9, "external_growth_stop_mib": 8},
        {
            "maximum_median_utilization_percent": 71,
            "maximum_peak_utilization_percent": 70,
        },
    ],
)
def test_shared_gpu_policy_rejects_inconsistent_thresholds(
    overrides: dict[str, int],
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    with pytest.raises(ValueError):
        SharedGpuPolicy(**overrides)


def _reading(**overrides: object) -> object:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuReading

    values: dict[str, object] = {
        "index": 0,
        "total_memory_mib": 81920,
        "free_memory_mib": 65536,
        "gpu_util_percent": 10,
        "memory_util_percent": 20,
        "external_memory_mib": 8192,
        "external_process_handles": frozenset({"tenant-a"}),
        "mps_mode": "disabled",
        "mig_mode": "not_supported",
        "compute_mode": "default",
        "health": "ok",
    }
    values.update(overrides)
    return SharedGpuReading(**values)


def test_shared_gpu_reading_is_frozen_and_accepts_consistent_values() -> None:
    reading = _reading()

    assert reading.free_memory_mib == 65536
    assert reading.external_process_handles == frozenset({"tenant-a"})
    assert reading.pcl_lease_held is False
    assert not hasattr(reading, "__dict__")
    with pytest.raises(FrozenInstanceError):
        reading.free_memory_mib = 0  # type: ignore[attr-defined,misc]


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("index", -1),
        ("index", True),
        ("total_memory_mib", 0),
        ("total_memory_mib", 81920.0),
        ("free_memory_mib", -1),
        ("free_memory_mib", 81921),
        ("gpu_util_percent", -1),
        ("gpu_util_percent", 101),
        ("memory_util_percent", -1),
        ("memory_util_percent", 101),
        ("external_memory_mib", -1),
        ("pcl_lease_held", 1),
    ],
)
def test_shared_gpu_reading_rejects_invalid_ranges_and_types(
    field_name: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field_name):
        _reading(**{field_name: value})


def test_shared_gpu_reading_rejects_inconsistent_external_memory() -> None:
    with pytest.raises(ValueError, match="external_memory_mib"):
        _reading(total_memory_mib=81920, free_memory_mib=80000, external_memory_mib=2000)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("external_process_handles", {"tenant-a"}),
        ("external_process_handles", frozenset({""})),
        ("mps_mode", 1),
        ("mig_mode", 1),
        ("compute_mode", 1),
        ("health", 1),
    ],
)
def test_shared_gpu_reading_rejects_invalid_metadata(
    field_name: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field_name):
        _reading(**{field_name: value})


def test_shared_admission_is_frozen_and_validated() -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedAdmission

    admission = SharedAdmission(
        gpu_index=0,
        admitted_at=600.0,
        launch_free_memory_mib=65536,
        baseline_external_memory_mib=8192,
        baseline_external_process_handles=frozenset({"tenant-a"}),
        process_cap_mib=45056,
        utilization_median_percent=20.0,
        utilization_peak_percent=30,
    )

    assert admission.gpu_index == 0
    assert not hasattr(admission, "__dict__")
    with pytest.raises(FrozenInstanceError):
        admission.gpu_index = 1  # type: ignore[misc]

    invalid_values = [
        {"gpu_index": True},
        {"admitted_at": math.inf},
        {"launch_free_memory_mib": -1},
        {"baseline_external_memory_mib": -1},
        {"baseline_external_process_handles": {"tenant-a"}},
        {"process_cap_mib": -1},
        {"utilization_median_percent": math.nan},
        {"utilization_peak_percent": 101},
    ]
    base = {
        "gpu_index": 0,
        "admitted_at": 600.0,
        "launch_free_memory_mib": 65536,
        "baseline_external_memory_mib": 8192,
        "baseline_external_process_handles": frozenset({"tenant-a"}),
        "process_cap_mib": 45056,
        "utilization_median_percent": 20.0,
        "utilization_peak_percent": 30,
    }
    for overrides in invalid_values:
        with pytest.raises(ValueError):
            SharedAdmission(**(base | overrides))


@pytest.mark.parametrize(
    ("free_memory_mib", "expected"),
    [(65536, 45056), (50000, 37712), (10000, 0)],
)
def test_process_cap_respects_fixed_cap_reserve_and_zero_floor(
    free_memory_mib: int, expected: int
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy, process_cap_mib

    assert process_cap_mib(_reading(free_memory_mib=free_memory_mib), SharedGpuPolicy()) == expected


def test_stable_cotenant_is_admitted_at_exact_window_boundary() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading(gpu_util_percent=40)], now=0.0) == ()
    assert (
        tracker.observe(
            [_reading(external_memory_mib=9216, memory_util_percent=40)], now=5.0
        )
        == ()
    )
    admissions = tracker.observe(
        [
            _reading(
                external_memory_mib=10240,
                gpu_util_percent=70,
                memory_util_percent=40,
                mps_mode="EnAbLeD",
                mig_mode="N/A",
                compute_mode="Default",
                health="OK",
            )
        ],
        now=10.0,
    )

    assert len(admissions) == 1
    admission = admissions[0]
    assert admission.gpu_index == 0
    assert admission.admitted_at == 10.0
    assert admission.launch_free_memory_mib == 65536
    assert admission.baseline_external_memory_mib == 8192
    assert admission.baseline_external_process_handles == frozenset({"tenant-a"})
    assert admission.process_cap_mib == 45056
    assert admission.utilization_median_percent == 40.0
    assert admission.utilization_peak_percent == 70


def test_default_window_does_not_infer_continuity_across_a_600_second_gap() -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedAdmissionTracker

    tracker = SharedAdmissionTracker()

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([_reading()], now=600.0) == ()
    for now in range(660, 1200, 60):
        assert tracker.observe([_reading()], now=float(now)) == ()
    assert [item.gpu_index for item in tracker.observe([_reading()], now=1200.0)] == [0]


def test_poll_gap_resets_only_when_it_is_greater_than_poll_seconds() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    policy = SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    continuous = SharedAdmissionTracker(policy)
    assert continuous.observe([_reading()], now=0.0) == ()
    assert continuous.observe([_reading()], now=5.0) == ()
    assert [item.gpu_index for item in continuous.observe([_reading()], now=10.0)] == [0]

    gapped = SharedAdmissionTracker(policy)
    assert gapped.observe([_reading()], now=0.0) == ()
    assert gapped.observe([_reading()], now=6.0) == ()
    assert gapped.observe([_reading()], now=11.0) == ()
    assert [item.gpu_index for item in gapped.observe([_reading()], now=16.0)] == [0]


def test_insufficient_free_memory_resets_the_window() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    policy = SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    tracker = SharedAdmissionTracker(policy)

    assert tracker.observe([_reading()], now=0.0) == ()
    assert (
        tracker.observe(
            [_reading(free_memory_mib=policy.minimum_free_memory_mib - 1)], now=5.0
        )
        == ()
    )
    assert tracker.observe([_reading()], now=10.0) == ()
    assert tracker.observe([_reading()], now=15.0) == ()
    assert [item.gpu_index for item in tracker.observe([_reading()], now=20.0)] == [0]


def test_external_memory_growth_restarts_with_a_new_baseline() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )
    grown_memory = 8192 + 2048 + 1

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([_reading(external_memory_mib=grown_memory)], now=5.0) == ()
    assert tracker.observe([_reading(external_memory_mib=grown_memory)], now=10.0) == ()
    admissions = tracker.observe([_reading(external_memory_mib=grown_memory)], now=15.0)

    assert admissions[0].baseline_external_memory_mib == grown_memory


def test_external_handle_change_restarts_with_the_new_stable_set() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )
    changed = frozenset({"tenant-b"})

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([_reading(external_process_handles=changed)], now=5.0) == ()
    assert tracker.observe([_reading(external_process_handles=changed)], now=10.0) == ()
    admissions = tracker.observe(
        [_reading(external_process_handles=changed)],
        now=15.0,
    )

    assert admissions[0].baseline_external_process_handles == changed


def test_window_median_above_threshold_prevents_admission() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(
            admission_window_seconds=10,
            poll_seconds=5,
            maximum_peak_utilization_percent=100,
        )
    )

    assert tracker.observe([_reading(gpu_util_percent=10)], now=0.0) == ()
    assert tracker.observe([_reading(gpu_util_percent=41)], now=5.0) == ()
    assert tracker.observe([_reading(gpu_util_percent=70)], now=10.0) == ()


def test_single_peak_burst_above_threshold_prevents_admission() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading(gpu_util_percent=10)], now=0.0) == ()
    assert tracker.observe([_reading(gpu_util_percent=10)], now=5.0) == ()
    assert tracker.observe([_reading(gpu_util_percent=71)], now=10.0) == ()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("mps_mode", "unknown"),
        ("mig_mode", "UNKNOWN"),
        ("compute_mode", "unknown"),
        ("compute_mode", "  "),
        ("health", "unknown"),
        ("health", "degraded"),
    ],
)
def test_unknown_or_unhealthy_device_fields_are_ineligible(
    field_name: str, value: str
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading(**{field_name: value})], now=0.0) == ()
    assert tracker.observe([_reading(**{field_name: value})], now=10.0) == ()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("mps_mode", "unknown"),
        ("mig_mode", "unknown"),
        ("compute_mode", "unknown"),
        ("health", "degraded"),
    ],
)
def test_unknown_or_unhealthy_mid_window_reading_forces_a_fresh_window(
    field_name: str, value: str
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([_reading(**{field_name: value})], now=5.0) == ()
    assert tracker.observe([_reading()], now=10.0) == ()
    assert tracker.observe([_reading()], now=15.0) == ()
    assert [item.gpu_index for item in tracker.observe([_reading()], now=20.0)] == [0]


def test_competing_pcl_lease_resets_the_window() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([_reading(pcl_lease_held=True)], now=5.0) == ()
    assert tracker.observe([_reading()], now=10.0) == ()
    assert tracker.observe([_reading()], now=15.0) == ()
    assert [item.gpu_index for item in tracker.observe([_reading()], now=20.0)] == [0]


def test_gpu_disappearance_resets_the_window() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    )

    assert tracker.observe([_reading()], now=0.0) == ()
    assert tracker.observe([], now=5.0) == ()
    assert tracker.observe([_reading()], now=10.0) == ()
    assert tracker.observe([_reading()], now=15.0) == ()
    assert [item.gpu_index for item in tracker.observe([_reading()], now=20.0)] == [0]


def test_gpu_zero_is_rejected_only_by_capacity_then_admitted_when_capable() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    policy = SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)
    tracker = SharedAdmissionTracker(policy)

    assert (
        tracker.observe(
            [_reading(index=0, free_memory_mib=policy.minimum_free_memory_mib - 1)],
            now=0.0,
        )
        == ()
    )
    assert tracker.observe([_reading(index=0)], now=10.0) == ()
    assert tracker.observe([_reading(index=0)], now=15.0) == ()
    assert [item.gpu_index for item in tracker.observe([_reading(index=0)], now=20.0)] == [
        0
    ]


def test_admissions_are_sorted_by_capacity_utilization_and_index_then_limited() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1)
    )
    readings = [
        _reading(index=0, free_memory_mib=65000, gpu_util_percent=5, memory_util_percent=0),
        _reading(index=1, free_memory_mib=66000, gpu_util_percent=20, memory_util_percent=0),
        _reading(index=2, free_memory_mib=66000, gpu_util_percent=10, memory_util_percent=0),
        _reading(index=3, free_memory_mib=64000, gpu_util_percent=1, memory_util_percent=0),
        _reading(index=4, free_memory_mib=63000, gpu_util_percent=0, memory_util_percent=0),
    ]

    assert tracker.observe(readings, now=0.0) == ()
    admissions = tracker.observe(readings, now=1.0)

    assert [item.gpu_index for item in admissions] == [2, 1, 0]
    assert len({item.gpu_index for item in admissions}) == 3


def test_equal_capacity_and_utilization_candidates_are_sorted_by_gpu_index() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedAdmissionTracker,
        SharedGpuPolicy,
    )

    tracker = SharedAdmissionTracker(
        SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1)
    )
    tied_readings = [
        _reading(index=7, free_memory_mib=66000, gpu_util_percent=20),
        _reading(index=2, free_memory_mib=66000, gpu_util_percent=20),
    ]

    assert tracker.observe(tied_readings, now=0.0) == ()
    assert [
        item.gpu_index for item in tracker.observe(tied_readings, now=1.0)
    ] == [2, 7]


def test_observe_rejects_duplicate_gpu_indices_and_invalid_time() -> None:
    from promptcontrollab.prompt_control_shared_gpu import SharedAdmissionTracker

    tracker = SharedAdmissionTracker()

    with pytest.raises(ValueError, match="duplicate GPU index"):
        tracker.observe([_reading(index=1), _reading(index=1)], now=0.0)
    with pytest.raises(ValueError, match="now"):
        tracker.observe([], now=math.nan)
    with pytest.raises(ValueError, match="now"):
        tracker.observe([], now=True)


def _admission(**overrides: object) -> object:
    from promptcontrollab.prompt_control_shared_gpu import SharedAdmission

    values: dict[str, object] = {
        "gpu_index": 0,
        "admitted_at": 600.0,
        "launch_free_memory_mib": 65536,
        "baseline_external_memory_mib": 8192,
        "baseline_external_process_handles": frozenset({"tenant-a", "tenant-b"}),
        "process_cap_mib": 45056,
        "utilization_median_percent": 20.0,
        "utilization_peak_percent": 30,
    }
    values.update(overrides)
    return SharedAdmission(**values)


@pytest.mark.parametrize(
    ("reading_overrides", "expected"),
    [
        ({"index": 1}, "gpu_index_mismatch"),
        ({"free_memory_mib": 10239}, "emergency_free_memory"),
        (
            {"free_memory_mib": 60000, "external_memory_mib": 16385},
            "external_memory_growth",
        ),
        (
            {"external_process_handles": frozenset({"tenant-a", "tenant-b", "tenant-c"})},
            "new_external_process",
        ),
        ({"mps_mode": "unknown"}, "unknown_device_mode"),
        ({"mig_mode": "unexpected"}, "unknown_device_mode"),
        ({"compute_mode": ""}, "unknown_device_mode"),
        ({"compute_mode": "unknown"}, "unknown_device_mode"),
        ({"health": "degraded"}, "unhealthy_device"),
    ],
)
def test_boundary_stop_reason_reports_each_semantic_boundary(
    reading_overrides: dict[str, object], expected: str
) -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedGpuPolicy,
        boundary_stop_reason,
    )

    assert (
        boundary_stop_reason(_admission(), _reading(**reading_overrides), SharedGpuPolicy())
        == expected
    )


def test_boundary_allows_threshold_equality_and_disappearing_cotenant() -> None:
    from promptcontrollab.prompt_control_shared_gpu import (
        SharedGpuPolicy,
        boundary_stop_reason,
    )

    reading = _reading(
        free_memory_mib=10240,
        external_memory_mib=16384,
        external_process_handles=frozenset({"tenant-a"}),
        mps_mode="DISABLED",
        mig_mode="Not_Supported",
        compute_mode="exclusive_process",
        health="Ok",
    )

    assert boundary_stop_reason(_admission(), reading, SharedGpuPolicy()) is None


def test_ephemeral_handles_have_no_generic_serialization_surface() -> None:
    assert not hasattr(_reading(), "to_dict")
    assert not hasattr(_admission(), "to_dict")


def test_shared_gpu_source_has_no_mutating_or_process_control_surface() -> None:
    import inspect

    import promptcontrollab.prompt_control_shared_gpu as shared_gpu

    source = inspect.getsource(shared_gpu).casefold()
    forbidden_surfaces = (
        "subprocess",
        "os.kill",
        "send_signal",
        "terminate(",
        "popen(",
        "signal.",
        "sleep(",
        "torch.cuda",
        "nvidia-smi",
        "write_text",
        "write_bytes",
        "open(",
    )

    assert all(surface not in source for surface in forbidden_surfaces)
