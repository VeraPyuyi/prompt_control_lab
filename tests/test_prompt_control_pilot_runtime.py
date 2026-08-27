from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from promptcontrollab.prompt_control_pilot_runtime import GpuReading, SharedGpuLease


def _reading(
    index: int = 1,
    *,
    memory: int = 0,
    gpu_util: int = 0,
    memory_util: int = 0,
    processes: tuple[str, ...] = (),
    mps: str = "disabled",
    mig: str = "disabled",
    total_memory_mib: int = 0,
    free_memory_mib: int = 0,
    external_memory_mib: int = 0,
    compute_mode: str = "unknown",
    health: str = "unknown",
) -> GpuReading:
    from promptcontrollab.prompt_control_pilot_runtime import GpuReading

    return GpuReading(
        index=index,
        memory_used_mib=memory,
        gpu_util_percent=gpu_util,
        memory_util_percent=memory_util,
        compute_processes=processes,
        mps_mode=mps,
        mig_mode=mig,
        total_memory_mib=total_memory_mib,
        free_memory_mib=free_memory_mib,
        external_memory_mib=external_memory_mib,
        compute_mode=compute_mode,
        health=health,
    )


def _shared_ready_reading(
    index: int = 0,
    *,
    free_memory_mib: int = 65536,
    external_memory_mib: int = 8192,
    processes: tuple[str, ...] = ("tenant-a",),
    gpu_util: int = 20,
    memory_util: int = 10,
    mps: str = "disabled",
    mig: str = "disabled",
    compute_mode: str = "default",
    health: str = "ok",
) -> GpuReading:
    used_memory_mib = max(8192, external_memory_mib)
    return _reading(
        index=index,
        memory=used_memory_mib,
        gpu_util=gpu_util,
        memory_util=memory_util,
        processes=processes,
        mps=mps,
        mig=mig,
        total_memory_mib=used_memory_mib + free_memory_mib,
        free_memory_mib=free_memory_mib,
        external_memory_mib=external_memory_mib,
        compute_mode=compute_mode,
        health=health,
    )


def test_gpu_reading_keeps_legacy_construction_and_validates_enriched_memory() -> None:
    legacy = _reading(memory=17)

    assert legacy.total_memory_mib == 0
    assert legacy.free_memory_mib == 0
    assert legacy.external_memory_mib == 0
    assert legacy.compute_mode == "unknown"
    assert legacy.health == "unknown"

    enriched = _reading(
        memory=20,
        total_memory_mib=100,
        free_memory_mib=80,
        external_memory_mib=12,
        compute_mode="default",
        health="ok",
    )
    assert enriched.total_memory_mib == enriched.memory_used_mib + enriched.free_memory_mib

    reserved_gap = _reading(memory=20, total_memory_mib=100, free_memory_mib=79)
    assert (
        reserved_gap.total_memory_mib
        - reserved_gap.memory_used_mib
        - reserved_gap.free_memory_mib
        == 1
    )
    with pytest.raises(ValueError, match=r"total.*used.*free"):
        _reading(memory=20, total_memory_mib=100, free_memory_mib=81)
    with pytest.raises(ValueError, match="external_memory_mib"):
        _reading(
            memory=20,
            total_memory_mib=100,
            free_memory_mib=80,
            external_memory_mib=21,
        )
    with pytest.raises(ValueError, match="integers"):
        _reading(total_memory_mib=True)
    with pytest.raises(ValueError, match="integers"):
        _reading(free_memory_mib=False)
    with pytest.raises(ValueError, match="integers"):
        _reading(memory=True, total_memory_mib=1)


def test_system_gpu_snapshot_aggregates_external_memory_and_excludes_this_process() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import system_gpu_snapshot

    responses = iter(
        (
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=(
                    "0, GPU-a, 100, 40, 60, 30, 25, Disabled, Default, 0\n"
                    "1, GPU-b, 200, 7, 193, 5, 4, N/A, Default, 0\n"
                ),
                stderr="",
            ),
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=(
                    "GPU-a, 111, tenant, 10\n"
                    "GPU-a, 222, this-process, 20\n"
                    "GPU-b, 333, other, 7\n"
                ),
                stderr="",
            ),
        )
    )
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return next(responses)

    readings = system_gpu_snapshot(
        run=run,
        current_pid=222,
        mps_mode="disabled",
    )

    assert len(commands) == 2
    assert "memory.total" in commands[0][1]
    assert "memory.free" in commands[0][1]
    assert "compute_mode" in commands[0][1]
    assert "ecc.errors.uncorrected.volatile.total" in commands[0][1]
    assert "used_memory" in commands[1][1]
    assert readings[0] == _reading(
        index=0,
        memory=40,
        gpu_util=30,
        memory_util=25,
        processes=("111:tenant",),
        mps="disabled",
        mig="disabled",
        total_memory_mib=100,
        free_memory_mib=60,
        external_memory_mib=10,
        compute_mode="default",
        health="ok",
    )
    assert readings[1].external_memory_mib == 7
    assert readings[1].compute_processes == ("333:other",)


def test_system_gpu_snapshot_accepts_driver_reserved_gap_without_counting_it_free() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import system_gpu_snapshot

    responses = iter(
        (
            subprocess.CompletedProcess(
                [],
                0,
                "0, GPU-a, 81920, 8192, 72845, 0, 0, Disabled, Default, 0\n",
                "",
            ),
            subprocess.CompletedProcess([], 0, "", ""),
        )
    )

    reading = system_gpu_snapshot(
        run=lambda *_args, **_kwargs: next(responses),
        current_pid=222,
        mps_mode="disabled",
    )[0]

    assert reading.total_memory_mib == 81920
    assert reading.memory_used_mib == 8192
    assert reading.free_memory_mib == 72845
    assert reading.total_memory_mib - reading.memory_used_mib - reading.free_memory_mib == 883


@pytest.mark.parametrize(
    ("gpu_output", "process_output", "process_returncode"),
    [
        ("0, GPU-a, 100, 40, 61, 0, 0, Disabled, Default, 0\n", "", 0),
        ("0, GPU-a, 100, 40, 60, 0, 0, Disabled, Unknown, 0\n", "", 0),
        (
            "0, GPU-a, 100, 40, 60, 0, 0, Disabled, Default, 0\n",
            "GPU-a, 111, tenant, N/A\n",
            0,
        ),
        (
            "0, GPU-a, 100, 40, 60, 0, 0, Disabled, Default, 0\n",
            "GPU-missing, 111, tenant, 10\n",
            0,
        ),
        ("0, GPU-a, 100, 40, 60, 0, 0, Disabled, Default, 0\n", "", 1),
    ],
)
def test_system_gpu_snapshot_fails_closed_on_incomplete_or_unknown_telemetry(
    gpu_output: str,
    process_output: str,
    process_returncode: int,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import system_gpu_snapshot

    responses = iter(
        (
            subprocess.CompletedProcess([], 0, gpu_output, ""),
            subprocess.CompletedProcess([], process_returncode, process_output, "failed"),
        )
    )

    with pytest.raises(RuntimeError, match="GPU telemetry"):
        system_gpu_snapshot(
            run=lambda *_args, **_kwargs: next(responses),
            current_pid=222,
            mps_mode="disabled",
        )


@pytest.mark.parametrize(
    ("raw_health", "expected_health"),
    [("0", "ok"), ("3", "degraded"), ("N/A", "unknown"), ("[Not Supported]", "unknown")],
)
def test_system_gpu_snapshot_derives_health_from_uncorrected_ecc_errors(
    raw_health: str,
    expected_health: str,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import system_gpu_snapshot

    responses = iter(
        (
            subprocess.CompletedProcess(
                [],
                0,
                f"0, GPU-a, 100, 40, 60, 0, 0, Disabled, Default, {raw_health}\n",
                "",
            ),
            subprocess.CompletedProcess([], 0, "", ""),
        )
    )

    reading = system_gpu_snapshot(
        run=lambda *_args, **_kwargs: next(responses),
        current_pid=222,
        mps_mode="disabled",
    )[0]

    assert reading.health == expected_health


@pytest.mark.parametrize("raw_health", ["-1", "1.5", "malformed"])
def test_system_gpu_snapshot_rejects_malformed_ecc_health(raw_health: str) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import system_gpu_snapshot

    responses = iter(
        (
            subprocess.CompletedProcess(
                [],
                0,
                f"0, GPU-a, 100, 40, 60, 0, 0, Disabled, Default, {raw_health}\n",
                "",
            ),
            subprocess.CompletedProcess([], 0, "", ""),
        )
    )

    with pytest.raises(RuntimeError, match="GPU telemetry"):
        system_gpu_snapshot(
            run=lambda *_args, **_kwargs: next(responses),
            current_pid=222,
            mps_mode="disabled",
        )


def test_enriched_gpu_reading_converts_explicitly_without_serializing_handles() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import to_shared_gpu_reading

    private_handle = "111:private-tenant"
    reading = _reading(
        index=3,
        memory=40,
        gpu_util=30,
        memory_util=25,
        processes=(private_handle,),
        total_memory_mib=100,
        free_memory_mib=60,
        external_memory_mib=10,
        compute_mode="default",
        health="ok",
    )

    shared = to_shared_gpu_reading(reading, pcl_lease_held=True)

    assert shared.index == 3
    assert shared.external_process_handles == frozenset({private_handle})
    assert shared.pcl_lease_held is True
    assert private_handle not in repr(reading)
    assert private_handle not in repr(shared)
    assert not hasattr(reading, "to_dict")


def test_shared_admission_polls_fixed_deadlines_and_returns_ranked_candidates() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    sleeps: list[float] = []
    readings = (
        _shared_ready_reading(index=0, free_memory_mib=65000, gpu_util=5),
        _shared_ready_reading(index=1, free_memory_mib=66000, gpu_util=20),
        _shared_ready_reading(index=2, free_memory_mib=66000, gpu_util=10),
        _shared_ready_reading(index=3, free_memory_mib=64000, gpu_util=1),
    )

    def monotonic() -> float:
        return clock[0]

    def snapshot() -> tuple[GpuReading, ...]:
        clock[0] += 2.0
        return readings

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    admissions = wait_for_shared_gpu_admissions(
        snapshot=snapshot,
        monotonic=monotonic,
        sleep=sleep,
        total_deadline_seconds=15,
        policy=SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5),
    )

    assert [admission.gpu_index for admission in admissions] == [2, 1, 0]
    assert admissions[0].admitted_at == 12.0
    assert sleeps == [3.0, 3.0]
    assert clock[0] == 12.0


def test_shared_admission_uses_live_lease_callback_and_times_out_fail_closed() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    policy = SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5)

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    admissions = wait_for_shared_gpu_admissions(
        snapshot=lambda: (_shared_ready_reading(),),
        monotonic=lambda: clock[0],
        sleep=sleep,
        total_deadline_seconds=25,
        policy=policy,
        lease_held=lambda _index: clock[0] == 5.0,
    )

    assert admissions[0].admitted_at == 20.0

    timed_out_clock = [0.0]
    with pytest.raises(TimeoutError, match="shared GPU"):
        wait_for_shared_gpu_admissions(
            snapshot=lambda: (_shared_ready_reading(),),
            monotonic=lambda: timed_out_clock[0],
            sleep=lambda seconds: timed_out_clock.__setitem__(
                0, timed_out_clock[0] + seconds
            ),
            total_deadline_seconds=9,
            policy=policy,
        )


@pytest.mark.parametrize("minimum_candidates", [0, True, 4])
def test_shared_admission_validates_minimum_candidates(minimum_candidates: int) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    with pytest.raises(ValueError, match="minimum_candidates"):
        wait_for_shared_gpu_admissions(
            snapshot=lambda: (),
            monotonic=lambda: 0.0,
            sleep=lambda _seconds: None,
            total_deadline_seconds=1,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
            minimum_candidates=minimum_candidates,
        )


@pytest.mark.parametrize("health", ["degraded", "unknown"])
def test_shared_admission_gate_rejects_non_ok_health(health: str) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    with pytest.raises(TimeoutError, match="shared GPU"):
        wait_for_shared_gpu_admissions(
            snapshot=lambda: (_shared_ready_reading(health=health),),
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=1,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
        )


def test_shared_lease_rechecks_stable_cotenant_under_queue_and_gpu_locks(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshot_calls = [0]
    queue_path = tmp_path / "host-queue.lock"
    gpu_path = tmp_path / "gpu-0.lock"

    def snapshot() -> tuple[GpuReading, ...]:
        snapshot_calls[0] += 1
        if snapshot_calls[0] < 3:
            with ExclusiveFileLock(queue_path):
                pass
        else:
            with pytest.raises(RuntimeError, match="already held"):
                ExclusiveFileLock(queue_path).acquire()
            with pytest.raises(RuntimeError, match="already held"):
                ExclusiveFileLock(gpu_path).acquire()
        return (_shared_ready_reading(),)

    lease = acquire_shared_gpu_lease(
        lock_root=tmp_path,
        snapshot=snapshot,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        total_deadline_seconds=2,
        policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
    )

    assert snapshot_calls[0] == 3
    assert lease.gpu_index == 0
    assert lease.memory_cap_mib == 45056
    assert lease.environment == {"CUDA_VISIBLE_DEVICES": "0"}
    assert lease.admission.baseline_external_process_handles == frozenset({"tenant-a"})
    lease.lock.release()
    with ExclusiveFileLock(gpu_path):
        pass


@pytest.mark.parametrize(
    "changed_reading",
    [
        _shared_ready_reading(processes=("tenant-b",)),
        _shared_ready_reading(external_memory_mib=8192 + 2049),
        _shared_ready_reading(free_memory_mib=57343),
        _shared_ready_reading(gpu_util=71),
        _shared_ready_reading(compute_mode="exclusive_process"),
        _shared_ready_reading(health="degraded"),
        _shared_ready_reading(health="unknown"),
    ],
)
def test_shared_lease_atomic_recheck_fails_closed_and_releases_lock(
    tmp_path: Path,
    changed_reading: GpuReading,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        ExternalGpuJob,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    samples = iter(
        (
            (_shared_ready_reading(),),
            (_shared_ready_reading(),),
            (changed_reading,),
        )
    )

    with pytest.raises(ExternalGpuJob, match="shared GPU changed"):
        acquire_shared_gpu_lease(
            lock_root=tmp_path,
            snapshot=lambda: next(samples),
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=2,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
        )

    with ExclusiveFileLock(tmp_path / "gpu-0.lock"):
        pass


def test_shared_lease_recheck_rejects_a_smaller_current_process_cap(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExternalGpuJob,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    policy = SharedGpuPolicy(
        admission_window_seconds=1,
        poll_seconds=1,
        minimum_free_memory_mib=50000,
        reserve_memory_mib=10000,
    )
    admitted = _shared_ready_reading(free_memory_mib=70000)
    smaller_cap = _shared_ready_reading(free_memory_mib=55000)
    samples = iter(((admitted,), (admitted,), (smaller_cap,)))
    clock = [0.0]

    with pytest.raises(ExternalGpuJob, match="shared GPU changed"):
        acquire_shared_gpu_lease(
            lock_root=tmp_path,
            snapshot=lambda: next(samples),
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=2,
            policy=policy,
        )


def test_concurrent_shared_acquisitions_hold_distinct_gpu_leases_twenty_times(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import acquire_shared_gpu_lease
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    policy = SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1)
    readings = (_shared_ready_reading(index=0), _shared_ready_reading(index=1))

    def acquire_one(_: int) -> SharedGpuLease:
        clock = [0.0]

        def yield_and_advance(seconds: float) -> None:
            # Let the competing thread release the real kernel queue lock before
            # advancing this worker's synthetic admission deadline.
            time.sleep(0.001)
            clock[0] += seconds

        return acquire_shared_gpu_lease(
            lock_root=tmp_path,
            snapshot=lambda: readings,
            monotonic=lambda: clock[0],
            sleep=yield_and_advance,
            total_deadline_seconds=100,
            policy=policy,
        )

    for _attempt in range(20):
        with ThreadPoolExecutor(max_workers=2) as pool:
            leases = tuple(pool.map(acquire_one, range(2)))
        try:
            assert {lease.gpu_index for lease in leases} == {0, 1}
        finally:
            for lease in leases:
                lease.lock.release()


def test_lost_shared_lease_race_cannot_launch(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        ExternalGpuJob,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    calls = [0]
    competing_lock = ExclusiveFileLock(tmp_path / "gpu-0.lock")

    def snapshot() -> tuple[GpuReading, ...]:
        calls[0] += 1
        if calls[0] == 2:
            competing_lock.acquire()
        return (_shared_ready_reading(),)

    try:
        with pytest.raises(ExternalGpuJob, match="lease"):
            acquire_shared_gpu_lease(
                lock_root=tmp_path,
                snapshot=snapshot,
                monotonic=lambda: clock[0],
                sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
                total_deadline_seconds=2,
                policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
                lease_held=lambda _index: False,
            )
    finally:
        competing_lock.release()


def test_multi_lease_partial_recheck_failure_releases_every_lock(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        ExternalGpuJob,
        acquire_shared_gpu_leases,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    stable = (_shared_ready_reading(index=0), _shared_ready_reading(index=1))
    changed = (
        _shared_ready_reading(index=0),
        _shared_ready_reading(index=1, processes=("new-tenant",)),
    )
    samples = iter((stable, stable, changed))
    clock = [0.0]

    with pytest.raises(ExternalGpuJob, match="shared GPU changed"):
        acquire_shared_gpu_leases(
            lock_root=tmp_path,
            snapshot=lambda: next(samples),
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=2,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
            requested=2,
        )

    with ExclusiveFileLock(tmp_path / "gpu-0.lock"), ExclusiveFileLock(
        tmp_path / "gpu-1.lock"
    ):
        pass


def test_stale_gpu_lock_file_is_recovered_before_shared_admission(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import acquire_shared_gpu_lease
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    (tmp_path / "gpu-0.lock").write_text("99999999", encoding="ascii")
    clock = [0.0]
    lease = acquire_shared_gpu_lease(
        lock_root=tmp_path,
        snapshot=lambda: (_shared_ready_reading(),),
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        total_deadline_seconds=2,
        policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
    )
    lease.lock.release()


def test_requested_shared_leases_wait_for_staggered_candidates_until_t15(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import acquire_shared_gpu_leases
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshot_calls = [0]
    gpu_zero = _shared_ready_reading(index=0)
    gpu_one = _shared_ready_reading(index=1)

    def snapshot() -> tuple[GpuReading, ...]:
        snapshot_calls[0] += 1
        if snapshot_calls[0] == 1:
            return (gpu_zero,)
        return (gpu_zero, gpu_one)

    leases = acquire_shared_gpu_leases(
        lock_root=tmp_path,
        snapshot=snapshot,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        total_deadline_seconds=20,
        policy=SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5),
        requested=2,
    )
    try:
        assert clock[0] == 15.0
        assert snapshot_calls[0] == 5
        assert [lease.gpu_index for lease in leases] == [0, 1]
        assert {lease.admission.admitted_at for lease in leases} == {15.0}
    finally:
        for lease in leases:
            lease.lock.release()


def test_insufficient_shared_candidates_fail_only_at_deadline_without_locks(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        acquire_shared_gpu_leases,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshots = [0]

    def snapshot() -> tuple[GpuReading, ...]:
        snapshots[0] += 1
        return (_shared_ready_reading(index=0),)

    with pytest.raises(TimeoutError, match="shared GPU"):
        acquire_shared_gpu_leases(
            lock_root=tmp_path,
            snapshot=snapshot,
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=20,
            policy=SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5),
            requested=2,
        )

    assert clock[0] == 20.0
    assert snapshots[0] == 5
    with ExclusiveFileLock(tmp_path / "host-queue.lock"), ExclusiveFileLock(
        tmp_path / "gpu-0.lock"
    ):
        pass


def test_non_aligned_shared_deadline_is_observed_before_timeout_without_locks(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        acquire_shared_gpu_leases,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshots = [0]

    def snapshot() -> tuple[GpuReading, ...]:
        snapshots[0] += 1
        return (_shared_ready_reading(index=0),)

    with pytest.raises(TimeoutError, match="shared GPU"):
        acquire_shared_gpu_leases(
            lock_root=tmp_path,
            snapshot=snapshot,
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=12,
            policy=SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5),
            requested=2,
        )

    assert clock[0] == 12.0
    assert snapshots[0] == 4
    with ExclusiveFileLock(tmp_path / "host-queue.lock"), ExclusiveFileLock(
        tmp_path / "gpu-0.lock"
    ):
        pass


def test_candidate_can_mature_on_non_aligned_final_observation() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshots = [0]

    def snapshot() -> tuple[GpuReading, ...]:
        snapshots[0] += 1
        return (_shared_ready_reading(index=0),)

    admissions = wait_for_shared_gpu_admissions(
        snapshot=snapshot,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        total_deadline_seconds=12,
        policy=SharedGpuPolicy(admission_window_seconds=12, poll_seconds=5),
    )

    assert admissions[0].admitted_at == 12.0
    assert clock[0] == 12.0
    assert snapshots[0] == 4


def test_snapshot_reaching_next_deadline_does_not_duplicate_tracker_timestamp() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        wait_for_shared_gpu_admissions,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshot_times: list[float] = []

    def snapshot() -> tuple[GpuReading, ...]:
        snapshot_times.append(clock[0])
        if len(snapshot_times) == 1:
            clock[0] = 5.0
        return (_shared_ready_reading(index=0),)

    admissions = wait_for_shared_gpu_admissions(
        snapshot=snapshot,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        total_deadline_seconds=15,
        policy=SharedGpuPolicy(admission_window_seconds=10, poll_seconds=5),
    )

    assert admissions[0].admitted_at == 15.0
    assert snapshot_times == [0.0, 10.0, 15.0]


def test_shared_launch_rejects_final_snapshot_finishing_after_deadline(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshot_calls = [0]

    def snapshot() -> tuple[GpuReading, ...]:
        snapshot_calls[0] += 1
        if snapshot_calls[0] == 3:
            clock[0] = 3.0
        return (_shared_ready_reading(),)

    with pytest.raises(RuntimeError, match="deadline"):
        acquire_shared_gpu_lease(
            lock_root=tmp_path,
            snapshot=snapshot,
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=2,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
        )

    assert snapshot_calls[0] == 3
    with ExclusiveFileLock(tmp_path / "host-queue.lock"), ExclusiveFileLock(
        tmp_path / "gpu-0.lock"
    ):
        pass


def test_shared_launch_rejects_queue_lock_acquired_after_deadline(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        acquire_shared_gpu_lease,
    )
    from promptcontrollab.prompt_control_shared_gpu import SharedGpuPolicy

    clock = [0.0]
    snapshot_calls = [0]
    after_admission_reads = [0]

    def snapshot() -> tuple[GpuReading, ...]:
        snapshot_calls[0] += 1
        return (_shared_ready_reading(),)

    def monotonic() -> float:
        if snapshot_calls[0] == 2:
            after_admission_reads[0] += 1
            if after_admission_reads[0] > 1:
                return 3.0
        return clock[0]

    with pytest.raises(RuntimeError, match="deadline"):
        acquire_shared_gpu_lease(
            lock_root=tmp_path,
            snapshot=snapshot,
            monotonic=monotonic,
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            total_deadline_seconds=2,
            policy=SharedGpuPolicy(admission_window_seconds=1, poll_seconds=1),
        )

    assert snapshot_calls[0] == 2
    with ExclusiveFileLock(tmp_path / "host-queue.lock"), ExclusiveFileLock(
        tmp_path / "gpu-0.lock"
    ):
        pass


@pytest.mark.parametrize(
    ("post_sleep_time", "error"),
    [(0.0, "advance"), (-1.0, "backwards")],
)
def test_queue_lock_wait_rejects_nonadvancing_and_backwards_clocks(
    tmp_path: Path,
    post_sleep_time: float,
    error: str,
) -> None:
    import promptcontrollab.prompt_control_pilot_runtime as runtime

    path = tmp_path / "host-queue.lock"
    owner = runtime.ExclusiveFileLock(path).acquire()
    clock = [0.0]
    sleeps = [0]

    def sleep(_seconds: float) -> None:
        sleeps[0] += 1
        if sleeps[0] > 1:
            raise AssertionError("lock wait spun on an invalid clock")
        clock[0] = post_sleep_time

    try:
        with pytest.raises(RuntimeError, match=error):
            runtime._acquire_lock_until(
                runtime.ExclusiveFileLock(path),
                monotonic=lambda: clock[0],
                sleep=sleep,
                final_deadline=1.0,
            )
    finally:
        owner.release()

    assert sleeps[0] == 1


def test_process_memory_cap_sets_before_readback_and_accepts_small_numeric_noise() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import apply_process_memory_cap

    calls: list[tuple[str, float | None]] = []

    def setter(fraction: float) -> None:
        calls.append(("set", fraction))

    def reader() -> float:
        calls.append(("read", None))
        return 0.5000000000001

    fraction = apply_process_memory_cap(80000, 40000, setter, reader)

    assert fraction == 0.5
    assert calls == [("set", 0.5), ("read", None)]


@pytest.mark.parametrize(
    ("total_memory_mib", "cap_mib"),
    [(0, 1), (100, 0), (100, 101), (True, 1), (100, float("nan"))],
)
def test_process_memory_cap_rejects_invalid_inputs(
    total_memory_mib: float,
    cap_mib: float,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import apply_process_memory_cap

    with pytest.raises(ValueError, match="memory"):
        apply_process_memory_cap(
            total_memory_mib=total_memory_mib,
            cap_mib=cap_mib,
            setter=lambda _fraction: None,
            reader=lambda: 0.5,
        )


@pytest.mark.parametrize("readback", [None, 0.49, float("nan"), True])
def test_process_memory_cap_fails_when_readback_is_unavailable_or_mismatched(
    readback: object,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import apply_process_memory_cap

    with pytest.raises(RuntimeError, match="memory cap"):
        apply_process_memory_cap(
            total_memory_mib=100,
            cap_mib=50,
            setter=lambda _fraction: None,
            reader=lambda: readback,
        )


def test_torch_memory_cap_uses_public_setter_and_getter_on_visible_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import promptcontrollab.prompt_control_pilot_runtime as runtime

    calls: list[tuple[str, float | int]] = []
    state = [0.0]

    def setter(fraction: float, *, device: int) -> None:
        calls.append(("set", fraction))
        calls.append(("device", device))
        state[0] = fraction

    def reader(*, device: int) -> float:
        calls.append(("read-device", device))
        return state[0]

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            set_per_process_memory_fraction=setter,
            get_per_process_memory_fraction=reader,
        )
    )
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_torch)

    assert (
        runtime.apply_torch_process_memory_cap(
            total_memory_mib=80000,
            cap_mib=40000,
            device=0,
        )
        == 0.5
    )
    assert calls == [("set", 0.5), ("device", 0), ("read-device", 0)]


def test_torch_memory_cap_fails_closed_when_public_getter_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import promptcontrollab.prompt_control_pilot_runtime as runtime

    calls: list[tuple[float, int]] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            set_per_process_memory_fraction=lambda fraction, *, device: calls.append(
                (fraction, device)
            )
        )
    )
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_torch)

    with pytest.raises(RuntimeError, match="getter"):
        runtime.apply_torch_process_memory_cap(
            total_memory_mib=80000,
            cap_mib=40000,
            device=0,
        )
    assert calls == []


def test_persistent_gpu_budget_meters_add_each_workers_elapsed_time(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
    )

    path = tmp_path / "evidence" / "runtime_budget.json"

    def meter_worker(_: int) -> None:
        clock = [0.0]
        meter = PersistentGpuBudgetMeter(
            PersistentGpuBudgetLedger(path),
            monotonic=lambda: clock[0],
        )
        meter.start()
        clock[0] = 10.0
        meter.checkpoint()
        clock[0] = 15.0
        meter.close()
        meter.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        tuple(pool.map(meter_worker, range(8)))

    assert PersistentGpuBudgetLedger(path).read_completed_seconds() == 120.0


def test_persistent_gpu_budget_meter_rejects_backwards_clock_and_double_charge(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
    )

    ledger = PersistentGpuBudgetLedger(tmp_path / "runtime_budget.json")
    clock = [10.0]
    meter = PersistentGpuBudgetMeter(ledger, monotonic=lambda: clock[0])
    meter.start()

    clock[0] = 9.0
    with pytest.raises(RuntimeError, match="monotonic"):
        meter.checkpoint()
    assert ledger.read_completed_seconds() == 0.0

    clock[0] = 12.0
    assert meter.checkpoint() == 2.0
    clock[0] = 15.0
    assert meter.close() == 5.0
    assert meter.close() == 5.0
    assert ledger.read_completed_seconds() == 5.0
    with pytest.raises(RuntimeError, match="closed"):
        meter.checkpoint()


def test_persistent_gpu_budget_meter_start_checks_ceiling_and_state_boundaries(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_TOTAL_GPU_SECONDS,
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
    )

    ledger = PersistentGpuBudgetLedger(tmp_path / "runtime_budget.json")
    ledger.add_completed_seconds(FROZEN_TOTAL_GPU_SECONDS)
    meter = PersistentGpuBudgetMeter(ledger, monotonic=lambda: 0.0)
    with pytest.raises(RuntimeError, match="72 GPU-hour"):
        meter.start()

    fresh = PersistentGpuBudgetMeter(
        PersistentGpuBudgetLedger(tmp_path / "fresh_budget.json"),
        monotonic=lambda: 0.0,
    )
    with pytest.raises(RuntimeError, match="started"):
        fresh.checkpoint()
    fresh.start()
    with pytest.raises(RuntimeError, match="already started"):
        fresh.start()


def test_gpu_budget_v1_is_readable_and_first_mutation_upgrades_to_v2(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import PersistentGpuBudgetLedger

    path = tmp_path / "runtime_budget.json"
    path.write_text(
        json.dumps(
            {
                "schema": "prompt_control_lab.internal_gpu_budget.v1",
                "completed_gpu_seconds": 10.0,
            }
        ),
        encoding="utf-8",
    )
    ledger = PersistentGpuBudgetLedger(path)

    assert ledger.read_completed_seconds() == 10.0
    assert ledger.read_committed_seconds() == 10.0
    assert ledger.reserve_seconds(5.0) == 5.0

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "schema": "prompt_control_lab.internal_gpu_budget.v2",
        "completed_gpu_seconds": 10.0,
        "reserved_gpu_seconds": 5.0,
    }


def test_gpu_budget_reserve_charge_release_and_forfeit_are_atomic(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import PersistentGpuBudgetLedger

    ledger = PersistentGpuBudgetLedger(tmp_path / "runtime_budget.json")

    assert ledger.reserve_seconds(30.0) == 30.0
    assert ledger.read_committed_seconds() == 30.0
    assert ledger.charge_reserved_seconds(10.0) == 10.0
    assert ledger.read_reserved_seconds() == 20.0
    assert ledger.read_committed_seconds() == 30.0
    assert ledger.release_reserved_seconds(5.0) == 15.0
    assert ledger.read_committed_seconds() == 25.0
    assert ledger.forfeit_abandoned_reservations() == 25.0
    assert ledger.read_completed_seconds() == 25.0
    assert ledger.read_reserved_seconds() == 0.0


def test_gpu_budget_add_and_reserve_reject_crossing_committed_ceiling(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_TOTAL_GPU_SECONDS,
        PersistentGpuBudgetLedger,
    )

    ledger = PersistentGpuBudgetLedger(tmp_path / "runtime_budget.json")
    ledger.reserve_seconds(FROZEN_TOTAL_GPU_SECONDS - 1.0)

    with pytest.raises(RuntimeError, match="72 GPU-hour"):
        ledger.add_completed_seconds(2.0)
    with pytest.raises(RuntimeError, match="72 GPU-hour"):
        ledger.reserve_seconds(2.0)
    assert ledger.read_committed_seconds() == FROZEN_TOTAL_GPU_SECONDS - 1.0


def test_near_ceiling_concurrent_meter_starts_reserve_only_one_session(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_TOTAL_GPU_SECONDS,
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
        PilotBudget,
    )

    path = tmp_path / "runtime_budget.json"
    session_seconds = PilotBudget().per_job_hours * 60.0 * 60.0
    completed = FROZEN_TOTAL_GPU_SECONDS - 1.5 * session_seconds
    PersistentGpuBudgetLedger(path).add_completed_seconds(completed)

    def try_start(_: int) -> PersistentGpuBudgetMeter | None:
        meter = PersistentGpuBudgetMeter(
            PersistentGpuBudgetLedger(path),
            monotonic=lambda: 0.0,
        )
        try:
            return meter.start()
        except RuntimeError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(try_start, range(2)))

    started = tuple(meter for meter in results if meter is not None)
    assert len(started) == 1
    assert PersistentGpuBudgetLedger(path).read_committed_seconds() == (
        completed + session_seconds
    )
    started[0].close()
    assert PersistentGpuBudgetLedger(path).read_committed_seconds() == completed


def test_crashed_meter_reservation_persists_and_supervisor_can_forfeit_it(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_TOTAL_GPU_SECONDS,
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
        PilotBudget,
    )

    path = tmp_path / "runtime_budget.json"
    session_seconds = PilotBudget().per_job_hours * 60.0 * 60.0
    ledger = PersistentGpuBudgetLedger(path)
    ledger.add_completed_seconds(FROZEN_TOTAL_GPU_SECONDS - session_seconds)
    crashed = PersistentGpuBudgetMeter(ledger, monotonic=lambda: 0.0).start()
    del crashed

    recovered = PersistentGpuBudgetLedger(path)
    assert recovered.read_reserved_seconds() == session_seconds
    assert recovered.read_committed_seconds() == FROZEN_TOTAL_GPU_SECONDS
    with pytest.raises(RuntimeError, match="72 GPU-hour"):
        PersistentGpuBudgetMeter(recovered, monotonic=lambda: 0.0).start()

    assert recovered.forfeit_abandoned_reservations() == FROZEN_TOTAL_GPU_SECONDS
    assert recovered.read_reserved_seconds() == 0.0


def test_meter_overrun_consumes_remaining_reservation_and_fails_closed(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        PersistentGpuBudgetLedger,
        PersistentGpuBudgetMeter,
    )

    ledger = PersistentGpuBudgetLedger(tmp_path / "runtime_budget.json")
    clock = [0.0]
    meter = PersistentGpuBudgetMeter(
        ledger,
        monotonic=lambda: clock[0],
        reservation_seconds=5.0,
    ).start()
    clock[0] = 6.0

    with pytest.raises(RuntimeError, match="reservation"):
        meter.checkpoint()

    assert ledger.read_completed_seconds() == 5.0
    assert ledger.read_reserved_seconds() == 0.0


def test_frozen_gpu_policy_rejects_processes_limits_and_unknown_modes() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_GPU_POLICY,
        gpu_is_idle,
    )

    assert FROZEN_GPU_POLICY.idle_seconds == 600
    assert FROZEN_GPU_POLICY.poll_seconds == 60
    assert FROZEN_GPU_POLICY.max_memory_mib == 2048
    assert FROZEN_GPU_POLICY.max_util_percent == 5
    assert gpu_is_idle(_reading())
    assert not gpu_is_idle(_reading(processes=("external",)))
    assert not gpu_is_idle(_reading(memory=2049))
    assert not gpu_is_idle(_reading(gpu_util=6))
    assert not gpu_is_idle(_reading(memory_util=6))
    assert not gpu_is_idle(_reading(mps="unknown"))
    assert not gpu_is_idle(_reading(mig="unknown"))


def test_host_capacity_requires_memory_disk_and_twice_estimate() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import HostCapacity, host_is_ready

    assert host_is_ready(HostCapacity(available_memory_gib=64, free_disk_gib=200), 100)
    assert not host_is_ready(HostCapacity(available_memory_gib=63.9, free_disk_gib=500), 100)
    assert not host_is_ready(HostCapacity(available_memory_gib=64, free_disk_gib=199.9), 100)
    assert not host_is_ready(HostCapacity(available_memory_gib=64, free_disk_gib=99), 10)


def test_idle_window_is_continuous_and_uses_injected_clock() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import wait_for_idle_gpu

    clock = [0.0]
    samples = iter([_reading(), _reading(processes=("other",)), *[_reading()] * 11])

    def monotonic() -> float:
        return clock[0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    selected = wait_for_idle_gpu(
        snapshot=lambda: (next(samples),),
        monotonic=monotonic,
        sleep=sleep,
        total_deadline_seconds=1300,
    )

    assert selected == 1
    # The busy sample resets the window; ten full minutes start at t=120.
    assert clock[0] == 720


def test_scheduler_is_preferred_and_file_lease_prevents_gpu_competition(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExclusiveFileLock,
        detect_scheduler,
    )

    assert detect_scheduler(lambda command: command == "srun") == "srun"
    path = tmp_path / "gpu-1.lock"
    with (
        ExclusiveFileLock(path),
        pytest.raises(RuntimeError, match="already held"),
        ExclusiveFileLock(path),
    ):
        pass
    with ExclusiveFileLock(path):
        assert path.exists()

    path.write_text("99999999", encoding="ascii")
    with ExclusiveFileLock(path):
        assert path.exists()


def test_kernel_lock_file_persists_and_stale_metadata_is_not_ownership(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock

    path = tmp_path / "gpu-0.lock"
    path.write_text("stale diagnostic metadata", encoding="ascii")

    with ExclusiveFileLock(path):
        assert path.exists()

    assert path.exists()
    with ExclusiveFileLock(path):
        pass
    assert path.read_text(encoding="ascii") == "free\n"


def test_free_or_missing_gpu_lease_state_never_probes_the_kernel_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import promptcontrollab.prompt_control_pilot_runtime as runtime

    path = tmp_path / "gpu-0.lock"

    def unexpected_probe(_descriptor: int, _path: Path) -> None:
        raise AssertionError("free GPU liveness must not acquire a kernel lock")

    monkeypatch.setattr(runtime, "_acquire_kernel_lock", unexpected_probe)

    assert runtime._gpu_lease_is_live(path) is False
    assert not path.exists()
    path.write_bytes(b"free\n")
    assert runtime._gpu_lease_is_live(path) is False
    assert path.read_text(encoding="ascii") == "free\n"


def test_explicit_held_gpu_state_probes_and_reports_live_owner(tmp_path: Path) -> None:
    import os

    import promptcontrollab.prompt_control_pilot_runtime as runtime

    path = tmp_path / "gpu-0.lock"
    owner = runtime.ExclusiveFileLock(path).acquire()
    try:
        descriptor = owner._descriptor
        assert descriptor is not None
        os.lseek(descriptor, 0, os.SEEK_SET)
        assert os.read(descriptor, 5) == b"held\n"
        assert runtime._gpu_lease_is_live(path) is True
    finally:
        owner.release()

    assert path.read_text(encoding="ascii") == "free\n"


@pytest.mark.parametrize("stale_state", [b"held\n", b"99999999\n"])
def test_stale_or_legacy_gpu_state_is_probed_and_normalized_free(
    tmp_path: Path,
    stale_state: bytes,
) -> None:
    import promptcontrollab.prompt_control_pilot_runtime as runtime

    path = tmp_path / "gpu-0.lock"
    path.write_bytes(stale_state)

    assert runtime._gpu_lease_is_live(path) is False
    assert path.read_text(encoding="ascii") == "free\n"


def test_kernel_lock_contends_across_threads(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock

    path = tmp_path / "thread.lock"
    owner = ExclusiveFileLock(path).acquire()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            contender = pool.submit(ExclusiveFileLock(path).acquire)
            with pytest.raises(RuntimeError, match="already held"):
                contender.result()
    finally:
        owner.release()


def test_kernel_lock_contends_across_processes(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock

    path = tmp_path / "process.lock"
    child_script = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))
from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock
lock = ExclusiveFileLock(Path(sys.argv[1])).acquire()
print("locked", flush=True)
sys.stdin.readline()
lock.release()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", child_script, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="already held"):
            ExclusiveFileLock(path).acquire()
    finally:
        if child.poll() is None and child.stdin is not None:
            child.stdin.write("release\n")
            child.stdin.flush()
        child.wait(timeout=10)

    assert child.stderr is not None
    assert child.returncode == 0, child.stderr.read()
    with ExclusiveFileLock(path):
        pass


def test_lock_metadata_failure_releases_kernel_ownership(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock

    path = tmp_path / "metadata.lock"

    def fail_metadata(_descriptor: int) -> None:
        raise OSError("injected metadata failure")

    with pytest.raises(OSError, match="injected metadata failure"):
        ExclusiveFileLock(path, metadata_writer=fail_metadata).acquire()

    assert path.read_bytes() == b"free\n"
    with ExclusiveFileLock(path):
        pass


def test_release_state_failure_still_releases_kernel_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    import promptcontrollab.prompt_control_pilot_runtime as runtime

    path = tmp_path / "release-metadata.lock"
    owner = runtime.ExclusiveFileLock(path).acquire()
    real_fsync = os.fsync

    def fail_fsync(_descriptor: int) -> None:
        raise OSError("injected release-state fsync failure")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="release-state fsync"):
        owner.release()

    monkeypatch.setattr(os, "fsync", real_fsync)
    with runtime.ExclusiveFileLock(path):
        pass


def test_runtime_locking_has_no_pid_reclamation_or_process_signal() -> None:
    import inspect

    import promptcontrollab.prompt_control_pilot_runtime as runtime

    source = inspect.getsource(runtime)
    lock_source = inspect.getsource(runtime.ExclusiveFileLock) + inspect.getsource(
        runtime._write_lock_state
    )
    assert "_stale_lock_owner" not in source
    assert "os.kill" not in source
    assert "os.getpid" not in lock_source


def test_budget_and_retry_are_frozen() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import PilotBudget

    budget = PilotBudget()
    assert budget.per_job_hours == 8
    assert budget.total_gpu_hours == 72
    assert budget.max_retries == 1
    assert budget.can_start(elapsed_gpu_hours=71.9)
    assert not budget.can_start(elapsed_gpu_hours=72)
    assert budget.can_retry(attempts_already_run=1)
    assert not budget.can_retry(attempts_already_run=2)


def test_preemption_never_calls_a_kill_function() -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        ExternalGpuJob,
        raise_if_preempted,
    )

    killed: list[str] = []
    with pytest.raises(ExternalGpuJob):
        raise_if_preempted(_reading(processes=("external",)), kill=lambda pid: killed.append(pid))
    assert killed == []


def test_persistent_gpu_budget_recovers_and_rejects_exhausted_total(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import (
        FROZEN_TOTAL_GPU_SECONDS,
        PersistentGpuBudgetLedger,
    )

    path = tmp_path / "evidence" / "runtime_budget.json"
    first = PersistentGpuBudgetLedger(path)
    assert first.read_completed_seconds() == 0.0
    assert first.add_completed_seconds(10.0) == 10.0

    recovered = PersistentGpuBudgetLedger(path)
    assert recovered.read_completed_seconds() == 10.0
    recovered.add_completed_seconds(FROZEN_TOTAL_GPU_SECONDS - 10.0)
    with pytest.raises(RuntimeError, match="72 GPU-hour"):
        recovered.ensure_can_start()


def test_persistent_gpu_budget_serializes_concurrent_updates(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import PersistentGpuBudgetLedger

    path = tmp_path / "evidence" / "runtime_budget.json"

    def add_one(_: int) -> float:
        return PersistentGpuBudgetLedger(path).add_completed_seconds(1.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        tuple(pool.map(add_one, range(24)))

    assert PersistentGpuBudgetLedger(path).read_completed_seconds() == 24.0
