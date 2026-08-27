"""Conservative, testable runtime admission for the white-box Pilot.

The runtime owns only this process.  It never terminates, signals, or migrates
another process.  All waiting, clocks, probes, and sleeps are injectable so the
ten-minute idle rule is exercised in unit tests without sleeping.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

from promptcontrollab.prompt_control_shared_gpu import (
    SharedAdmission,
    SharedAdmissionTracker,
    SharedGpuPolicy,
    SharedGpuReading,
    process_cap_mib,
)


@dataclass(frozen=True, slots=True)
class GpuLeasePolicy:
    idle_seconds: int = 600
    poll_seconds: int = 60
    max_memory_mib: int = 2048
    max_util_percent: int = 5


FROZEN_GPU_POLICY = GpuLeasePolicy()
FROZEN_SHARED_GPU_POLICY = SharedGpuPolicy()


@dataclass(frozen=True, slots=True)
class GpuReading:
    index: int
    memory_used_mib: int
    gpu_util_percent: int
    memory_util_percent: int
    compute_processes: tuple[str, ...] = field(repr=False)
    mps_mode: str
    mig_mode: str
    total_memory_mib: int = 0
    free_memory_mib: int = 0
    external_memory_mib: int = 0
    compute_mode: str = "unknown"
    health: str = "unknown"

    def __post_init__(self) -> None:
        enriched_memory = (
            self.total_memory_mib,
            self.free_memory_mib,
            self.external_memory_mib,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in enriched_memory):
            raise ValueError("enriched GPU memory values must be integers")
        if enriched_memory == (0, 0, 0):
            return
        if isinstance(self.memory_used_mib, bool) or not isinstance(self.memory_used_mib, int):
            raise ValueError("enriched GPU memory values must be integers")
        if self.total_memory_mib <= 0:
            raise ValueError("total_memory_mib must be positive for enriched telemetry")
        if self.memory_used_mib < 0 or self.free_memory_mib < 0:
            raise ValueError("used and free GPU memory must be non-negative")
        if self.total_memory_mib != self.memory_used_mib + self.free_memory_mib:
            raise ValueError("total GPU memory must equal used plus free memory")
        if not 0 <= self.external_memory_mib <= self.memory_used_mib:
            raise ValueError("external_memory_mib must be between zero and used memory")


def to_shared_gpu_reading(
    reading: GpuReading,
    *,
    pcl_lease_held: bool,
) -> SharedGpuReading:
    """Explicitly adapt enriched runtime telemetry for shared admission.

    Process handles stay only in the in-memory decision object; this function
    deliberately provides no generic serialization surface.
    """

    return SharedGpuReading(
        index=reading.index,
        total_memory_mib=reading.total_memory_mib,
        free_memory_mib=reading.free_memory_mib,
        gpu_util_percent=reading.gpu_util_percent,
        memory_util_percent=reading.memory_util_percent,
        external_memory_mib=reading.external_memory_mib,
        external_process_handles=frozenset(reading.compute_processes),
        mps_mode=reading.mps_mode,
        mig_mode=reading.mig_mode,
        compute_mode=reading.compute_mode,
        health=reading.health,
        pcl_lease_held=pcl_lease_held,
    )


@dataclass(frozen=True, slots=True)
class HostCapacity:
    available_memory_gib: float
    free_disk_gib: float


@dataclass(frozen=True, slots=True)
class PilotBudget:
    per_job_hours: float = 8.0
    total_gpu_hours: float = 72.0
    max_retries: int = 1

    def can_start(self, *, elapsed_gpu_hours: float) -> bool:
        return 0 <= float(elapsed_gpu_hours) < self.total_gpu_hours

    def can_retry(self, *, attempts_already_run: int) -> bool:
        """An initial attempt plus one retry are allowed."""

        return 0 <= int(attempts_already_run) <= self.max_retries


FROZEN_TOTAL_GPU_SECONDS = PilotBudget().total_gpu_hours * 60.0 * 60.0


class ExternalGpuJobError(RuntimeError):
    """Raised at a batch boundary when another compute process appears."""


ExternalGpuJob = ExternalGpuJobError


class ExclusiveFileLock(AbstractContextManager["ExclusiveFileLock"]):
    """Small cross-process exclusive lock using atomic file creation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._descriptor: int | None = None

    def acquire(self) -> ExclusiveFileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            descriptor = os.open(self.path, flags, 0o600)
        except PermissionError as exc:
            raise RuntimeError(f"lock is already held: {self.path}") from exc
        except FileExistsError as exc:
            if _stale_lock_owner(self.path):
                with suppress(FileNotFoundError):
                    self.path.unlink()
                try:
                    descriptor = os.open(self.path, flags, 0o600)
                except FileExistsError as retry_exc:
                    raise RuntimeError(f"lock is already held: {self.path}") from retry_exc
            else:
                raise RuntimeError(f"lock is already held: {self.path}") from exc
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.fsync(descriptor)
        self._descriptor = descriptor
        return self

    def release(self) -> None:
        if self._descriptor is None:
            return
        os.close(self._descriptor)
        self._descriptor = None
        for attempt in range(100):
            try:
                self.path.unlink()
                break
            except FileNotFoundError:
                break
            except PermissionError:
                if attempt == 99:
                    raise
                time.sleep(0.001)

    def __enter__(self) -> ExclusiveFileLock:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


class PersistentGpuBudgetLedger:
    """Cross-worker ledger for completed GPU time; never exported to paper reports."""

    _SCHEMA = "prompt_control_lab.internal_gpu_budget.v1"

    def __init__(
        self,
        path: Path,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        lock_timeout_seconds: float = 30.0,
    ) -> None:
        self.path = path
        self.lock_path = path.with_name(f".{path.name}.lock")
        self._monotonic = monotonic
        self._sleep = sleep
        self._lock_timeout_seconds = float(lock_timeout_seconds)

    def read_completed_seconds(self) -> float:
        with self._locked():
            return self._read_unlocked()

    def ensure_can_start(self) -> float:
        with self._locked():
            completed = self._read_unlocked()
            if completed >= FROZEN_TOTAL_GPU_SECONDS:
                raise RuntimeError("the frozen 72 GPU-hour Pilot budget is exhausted")
            return completed

    def add_completed_seconds(self, seconds: float) -> float:
        elapsed = float(seconds)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("completed GPU seconds must be finite and non-negative")
        with self._locked():
            total = self._read_unlocked() + elapsed
            self._write_unlocked(total)
            return total

    @contextmanager
    def _locked(self) -> Iterator[None]:
        deadline = self._monotonic() + self._lock_timeout_seconds
        while True:
            lock = ExclusiveFileLock(self.lock_path)
            try:
                lock.acquire()
                break
            except RuntimeError as exc:
                if self._monotonic() >= deadline:
                    raise RuntimeError(
                        "timed out waiting for the Pilot GPU-budget ledger lock"
                    ) from exc
                self._sleep(0.01)
        try:
            yield
        finally:
            lock.release()

    def _read_unlocked(self) -> float:
        if not self.path.exists():
            return 0.0
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("persistent GPU-budget ledger is unreadable") from exc
        if not isinstance(payload, dict) or set(payload) != {
            "schema",
            "completed_gpu_seconds",
        }:
            raise ValueError("persistent GPU-budget ledger has invalid fields")
        value = payload.get("completed_gpu_seconds")
        if (
            payload.get("schema") != self._SCHEMA
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise ValueError("persistent GPU-budget ledger is invalid")
        return float(value)

    def _write_unlocked(self, completed_seconds: float) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": self._SCHEMA,
            "completed_gpu_seconds": float(completed_seconds),
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        try:
            os.replace(temporary, self.path)
        finally:
            with suppress(FileNotFoundError):
                temporary.unlink()


class PersistentGpuBudgetMeter(AbstractContextManager["PersistentGpuBudgetMeter"]):
    """Incrementally charge one worker's own elapsed GPU time to a shared ledger."""

    def __init__(
        self,
        ledger: PersistentGpuBudgetLedger | Path,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ledger = (
            ledger
            if isinstance(ledger, PersistentGpuBudgetLedger)
            else PersistentGpuBudgetLedger(ledger)
        )
        self._monotonic = monotonic
        self._last_checkpoint: float | None = None
        self._closed_total: float | None = None

    def start(self) -> PersistentGpuBudgetMeter:
        if self._closed_total is not None:
            raise RuntimeError("GPU-budget meter is already closed")
        if self._last_checkpoint is not None:
            raise RuntimeError("GPU-budget meter is already started")
        self.ledger.ensure_can_start()
        self._last_checkpoint = _monotonic_value(self._monotonic())
        return self

    def checkpoint(self) -> float:
        if self._closed_total is not None:
            raise RuntimeError("GPU-budget meter is closed")
        if self._last_checkpoint is None:
            raise RuntimeError("GPU-budget meter has not been started")
        now = _monotonic_value(self._monotonic())
        if now < self._last_checkpoint:
            raise RuntimeError("monotonic clock moved backwards while metering GPU time")
        elapsed = now - self._last_checkpoint
        total = self.ledger.add_completed_seconds(elapsed)
        self._last_checkpoint = now
        return total

    def close(self) -> float:
        if self._closed_total is not None:
            return self._closed_total
        total = self.checkpoint()
        self._closed_total = total
        return total

    def __enter__(self) -> PersistentGpuBudgetMeter:
        if self._last_checkpoint is None:
            self.start()
        elif self._closed_total is not None:
            raise RuntimeError("GPU-budget meter is already closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(slots=True)
class GpuLease(AbstractContextManager["GpuLease"]):
    """A held per-GPU lock and the environment required by the child run."""

    gpu_index: int
    lock: ExclusiveFileLock

    @property
    def environment(self) -> dict[str, str]:
        return {"CUDA_VISIBLE_DEVICES": str(self.gpu_index)}

    def __enter__(self) -> GpuLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.lock.release()


@dataclass(slots=True)
class SharedGpuLease(AbstractContextManager["SharedGpuLease"]):
    """A shared admission protected by one live, atomic per-GPU lock."""

    gpu_index: int
    lock: ExclusiveFileLock
    admission: SharedAdmission
    memory_cap_mib: int

    @property
    def environment(self) -> dict[str, str]:
        return {"CUDA_VISIBLE_DEVICES": str(self.gpu_index)}

    def __enter__(self) -> SharedGpuLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.lock.release()


def gpu_is_idle(reading: GpuReading, policy: GpuLeasePolicy = FROZEN_GPU_POLICY) -> bool:
    known = {"enabled", "disabled", "not_supported", "n/a"}
    return (
        not reading.compute_processes
        and reading.memory_used_mib <= policy.max_memory_mib
        and reading.gpu_util_percent <= policy.max_util_percent
        and reading.memory_util_percent <= policy.max_util_percent
        and reading.mps_mode.lower() in known
        and reading.mig_mode.lower() in known
    )


def _stale_lock_owner(path: Path) -> bool:
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        psutil: Any = importlib.import_module("psutil")
    except ImportError:
        if os.name != "posix":
            return False
    else:
        return not bool(psutil.pid_exists(pid))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except (OSError, OverflowError):
        return False
    return False


def host_is_ready(capacity: HostCapacity, estimated_new_gib: float) -> bool:
    estimate = float(estimated_new_gib)
    if estimate < 0:
        raise ValueError("estimated_new_gib must be non-negative")
    required_disk = max(100.0, 2.0 * estimate)
    return capacity.available_memory_gib >= 64.0 and capacity.free_disk_gib >= required_disk


def detect_scheduler(probe: Callable[[str], bool] | None = None) -> str | None:
    """Return the first supported scheduler command, preferring Slurm."""

    available = probe or (lambda command: shutil.which(command) is not None)
    for command in ("srun", "qsub", "bsub"):
        if available(command):
            return command
    return None


def wait_for_idle_gpu(
    *,
    snapshot: Callable[[], Sequence[GpuReading]],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    total_deadline_seconds: float,
    policy: GpuLeasePolicy = FROZEN_GPU_POLICY,
) -> int:
    """Wait until one GPU has remained eligible for one continuous window."""

    if total_deadline_seconds <= 0:
        raise ValueError("total_deadline_seconds must be positive")
    started = monotonic()
    idle_since: dict[int, float] = {}
    while monotonic() - started <= total_deadline_seconds:
        now = monotonic()
        readings = tuple(snapshot())
        present = {reading.index for reading in readings}
        for index in tuple(idle_since):
            if index not in present:
                idle_since.pop(index, None)
        for reading in readings:
            if not gpu_is_idle(reading, policy):
                idle_since.pop(reading.index, None)
                continue
            idle_since.setdefault(reading.index, now)
            if now - idle_since[reading.index] >= policy.idle_seconds:
                return reading.index
        sleep(float(policy.poll_seconds))
    raise TimeoutError("no GPU completed the continuous idle admission window")


def wait_for_shared_gpu_admissions(
    *,
    snapshot: Callable[[], Sequence[GpuReading | SharedGpuReading]],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    total_deadline_seconds: float,
    policy: SharedGpuPolicy = FROZEN_SHARED_GPU_POLICY,
    lease_held: Callable[[int], bool] | None = None,
    minimum_candidates: int = 1,
) -> tuple[SharedAdmission, ...]:
    """Wait for shared-capacity candidates on fixed monotonic poll deadlines."""

    if (
        isinstance(minimum_candidates, bool)
        or not isinstance(minimum_candidates, int)
        or not 1 <= minimum_candidates <= policy.maximum_parallel_models
    ):
        raise ValueError(
            "minimum_candidates must be between one and the shared GPU policy limit"
        )
    if (
        isinstance(total_deadline_seconds, bool)
        or not isinstance(total_deadline_seconds, int | float)
        or not math.isfinite(float(total_deadline_seconds))
        or total_deadline_seconds <= 0
    ):
        raise ValueError("total_deadline_seconds must be finite and positive")
    lease_probe = lease_held or (lambda _index: False)
    tracker = SharedAdmissionTracker(policy)
    started = _monotonic_value(monotonic())
    final_deadline = started + float(total_deadline_seconds)
    poll_deadline = started
    previous_clock = started

    while poll_deadline <= final_deadline:
        now = _monotonic_value(monotonic())
        if now < previous_clock:
            raise RuntimeError("monotonic clock moved backwards during shared GPU admission")
        while now < poll_deadline:
            sleep(poll_deadline - now)
            advanced = _monotonic_value(monotonic())
            if advanced <= now:
                raise RuntimeError("sleep did not advance the monotonic clock")
            now = advanced
        if now > final_deadline:
            break

        readings = tuple(snapshot())
        shared_readings = tuple(
            _as_shared_gpu_reading(reading, lease_held=lease_probe(reading.index))
            for reading in readings
        )
        observed_at = _monotonic_value(monotonic())
        if observed_at < now:
            raise RuntimeError("monotonic clock moved backwards during shared GPU admission")
        if observed_at > final_deadline:
            break
        admissions = tracker.observe(shared_readings, now=observed_at)
        if len(admissions) >= minimum_candidates:
            return admissions

        previous_clock = observed_at
        if observed_at >= final_deadline:
            break
        next_poll_deadline = poll_deadline + float(policy.poll_seconds)
        while next_poll_deadline <= observed_at:
            next_poll_deadline += float(policy.poll_seconds)
        poll_deadline = min(next_poll_deadline, final_deadline)

    raise TimeoutError("no shared GPU completed the continuous admission window")


def _as_shared_gpu_reading(
    reading: GpuReading | SharedGpuReading,
    *,
    lease_held: bool,
) -> SharedGpuReading:
    if isinstance(reading, GpuReading):
        return to_shared_gpu_reading(reading, pcl_lease_held=lease_held)
    held = reading.pcl_lease_held or lease_held
    if held == reading.pcl_lease_held:
        return reading
    return SharedGpuReading(
        index=reading.index,
        total_memory_mib=reading.total_memory_mib,
        free_memory_mib=reading.free_memory_mib,
        gpu_util_percent=reading.gpu_util_percent,
        memory_util_percent=reading.memory_util_percent,
        external_memory_mib=reading.external_memory_mib,
        external_process_handles=reading.external_process_handles,
        mps_mode=reading.mps_mode,
        mig_mode=reading.mig_mode,
        compute_mode=reading.compute_mode,
        health=reading.health,
        pcl_lease_held=held,
    )


def _monotonic_value(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuntimeError("monotonic clock must return a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise RuntimeError("monotonic clock must return a finite number")
    return numeric


def acquire_gpu_lease(
    *,
    lock_root: Path,
    snapshot: Callable[[], Sequence[GpuReading]],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    total_deadline_seconds: float,
) -> GpuLease:
    """Serialize selection, hold a GPU lease, and double-check before launch."""

    queue_lock = ExclusiveFileLock(lock_root / "host-queue.lock")
    with queue_lock:
        index = wait_for_idle_gpu(
            snapshot=snapshot,
            monotonic=monotonic,
            sleep=sleep,
            total_deadline_seconds=total_deadline_seconds,
        )
        gpu_lock = ExclusiveFileLock(lock_root / f"gpu-{index}.lock")
        gpu_lock.acquire()
        current = {reading.index: reading for reading in snapshot()}.get(index)
        if current is None or not gpu_is_idle(current):
            gpu_lock.release()
            raise ExternalGpuJob("GPU changed state between lease and launch")
    return GpuLease(index, gpu_lock)


def acquire_shared_gpu_leases(
    *,
    lock_root: Path,
    snapshot: Callable[[], Sequence[GpuReading | SharedGpuReading]],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    total_deadline_seconds: float,
    policy: SharedGpuPolicy = FROZEN_SHARED_GPU_POLICY,
    requested: int,
    lease_held: Callable[[int], bool] | None = None,
) -> tuple[SharedGpuLease, ...]:
    """Observe without the queue lock, then atomically recheck before launch."""

    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError("requested must be a positive integer")
    if requested > policy.maximum_parallel_models:
        raise ValueError("requested exceeds the shared GPU policy limit")

    acquisition_started = _monotonic_value(monotonic())
    final_deadline = acquisition_started + float(total_deadline_seconds)
    live_lease_probe = lease_held or (
        lambda index: _gpu_lease_is_live(lock_root / f"gpu-{index}.lock")
    )
    admissions = wait_for_shared_gpu_admissions(
        snapshot=snapshot,
        monotonic=monotonic,
        sleep=sleep,
        total_deadline_seconds=total_deadline_seconds,
        policy=policy,
        lease_held=live_lease_probe,
        minimum_candidates=requested,
    )

    queue_lock = ExclusiveFileLock(lock_root / "host-queue.lock")
    _acquire_lock_until(
        queue_lock,
        monotonic=monotonic,
        sleep=sleep,
        final_deadline=final_deadline,
    )
    acquired: list[tuple[SharedAdmission, ExclusiveFileLock]] = []
    try:
        for admission in admissions:
            gpu_lock = ExclusiveFileLock(lock_root / f"gpu-{admission.gpu_index}.lock")
            try:
                gpu_lock.acquire()
            except RuntimeError:
                continue
            acquired.append((admission, gpu_lock))
            if len(acquired) == requested:
                break
        if len(acquired) != requested:
            raise ExternalGpuJob("a shared GPU lease was lost before launch")

        current_readings = tuple(snapshot())
        current_by_index: dict[int, SharedGpuReading] = {}
        for reading in current_readings:
            current = _as_shared_gpu_reading(reading, lease_held=False)
            if current.index in current_by_index:
                raise ExternalGpuJob("shared GPU changed before launch: duplicate index")
            current_by_index[current.index] = current

        leases: list[SharedGpuLease] = []
        for admission, gpu_lock in acquired:
            launch_reading = current_by_index.get(admission.gpu_index)
            reason = _shared_launch_recheck_reason(admission, launch_reading, policy)
            if reason is not None:
                raise ExternalGpuJob(f"shared GPU changed before launch: {reason}")
            leases.append(
                SharedGpuLease(
                    gpu_index=admission.gpu_index,
                    lock=gpu_lock,
                    admission=admission,
                    memory_cap_mib=admission.process_cap_mib,
                )
            )
        return tuple(leases)
    except BaseException:
        for _admission, gpu_lock in reversed(acquired):
            gpu_lock.release()
        raise
    finally:
        queue_lock.release()


def acquire_shared_gpu_lease(
    *,
    lock_root: Path,
    snapshot: Callable[[], Sequence[GpuReading | SharedGpuReading]],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    total_deadline_seconds: float,
    policy: SharedGpuPolicy = FROZEN_SHARED_GPU_POLICY,
    lease_held: Callable[[int], bool] | None = None,
) -> SharedGpuLease:
    """Acquire one shared GPU lease using the multi-lease transaction."""

    return acquire_shared_gpu_leases(
        lock_root=lock_root,
        snapshot=snapshot,
        monotonic=monotonic,
        sleep=sleep,
        total_deadline_seconds=total_deadline_seconds,
        policy=policy,
        requested=1,
        lease_held=lease_held,
    )[0]


def _gpu_lease_is_live(path: Path) -> bool:
    """Probe a lease atomically so a stale file is never mistaken for a live owner."""

    probe = ExclusiveFileLock(path)
    try:
        probe.acquire()
    except RuntimeError:
        return True
    probe.release()
    return False


def _acquire_lock_until(
    lock: ExclusiveFileLock,
    *,
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    final_deadline: float,
) -> None:
    while True:
        try:
            lock.acquire()
            return
        except RuntimeError as exc:
            now = _monotonic_value(monotonic())
            if now >= final_deadline:
                raise RuntimeError("timed out waiting for the host GPU queue lock") from exc
            sleep(min(0.01, final_deadline - now))


def _shared_launch_recheck_reason(
    admission: SharedAdmission,
    reading: SharedGpuReading | None,
    policy: SharedGpuPolicy,
) -> str | None:
    if reading is None:
        return "GPU disappeared"
    if reading.external_process_handles != admission.baseline_external_process_handles:
        return "external process handles changed"
    if (
        reading.external_memory_mib - admission.baseline_external_memory_mib
        > policy.maximum_external_growth_mib
    ):
        return "external memory grew"
    if reading.free_memory_mib < policy.minimum_free_memory_mib:
        return "free memory fell below the admission minimum"
    if (
        max(reading.gpu_util_percent, reading.memory_util_percent)
        > policy.maximum_peak_utilization_percent
    ):
        return "utilization exceeded the admission peak"
    if (
        _normalize_mode(reading.mps_mode) == "unknown"
        or _normalize_mode(reading.mig_mode) == "unknown"
        or _normalize_compute_mode(reading.compute_mode) != "default"
    ):
        return "device mode is not launch-safe"
    if reading.health.strip().casefold() != "ok":
        return "device health is not ok"
    if process_cap_mib(reading, policy) < admission.process_cap_mib:
        return "current process cap is smaller than the admitted cap"
    return None


def apply_process_memory_cap(
    total_memory_mib: int | float,
    cap_mib: int | float,
    setter: Callable[[float], None],
    reader: Callable[[], object],
) -> float:
    """Set a process allocation fraction and verify its public readback."""

    fraction = _process_memory_fraction(total_memory_mib, cap_mib)
    try:
        setter(fraction)
        readback = reader()
    except Exception as exc:
        raise RuntimeError("process memory cap could not be applied and read back") from exc
    if (
        isinstance(readback, bool)
        or not isinstance(readback, int | float)
        or not math.isfinite(float(readback))
        or not math.isclose(
            float(readback),
            fraction,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeError("process memory cap readback did not match the requested fraction")
    return fraction


def apply_torch_process_memory_cap(
    *,
    total_memory_mib: int | float,
    cap_mib: int | float,
    device: int = 0,
) -> float:
    """Apply the cap to a selected visible Torch device before model loading.

    When the installed public Torch API has a getter, readback is verified here.
    Older public APIs acknowledge only the setter; Task 4's synchronized peak-
    memory profile then provides the full operational verification.
    """

    if isinstance(device, bool) or not isinstance(device, int) or device < 0:
        raise ValueError("visible CUDA device must be a non-negative integer")
    fraction = _process_memory_fraction(total_memory_mib, cap_mib)
    try:
        torch: Any = importlib.import_module("torch")
        setter = torch.cuda.set_per_process_memory_fraction
    except (AttributeError, ImportError) as exc:
        raise RuntimeError("the public Torch process memory-cap setter is unavailable") from exc
    getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if callable(getter):
        return apply_process_memory_cap(
            total_memory_mib=total_memory_mib,
            cap_mib=cap_mib,
            setter=lambda requested: setter(requested, device=device),
            reader=lambda: getter(device=device),
        )
    try:
        setter(fraction, device=device)
    except Exception as exc:
        raise RuntimeError("the public Torch process memory-cap setter failed") from exc
    return fraction


def _process_memory_fraction(
    total_memory_mib: int | float,
    cap_mib: int | float,
) -> float:
    values = (total_memory_mib, cap_mib)
    if any(
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        for value in values
    ):
        raise ValueError("GPU memory values must be finite numbers")
    total = float(total_memory_mib)
    cap = float(cap_mib)
    if total <= 0 or cap <= 0 or cap > total:
        raise ValueError("GPU memory cap must be positive and no larger than total memory")
    return cap / total


def raise_if_preempted(
    reading: GpuReading,
    *,
    kill: Callable[[str], Any] | None = None,
) -> None:
    """Stop this run when a foreign job appears; the kill callback is never called."""

    del kill
    modes_known = reading.mps_mode.lower() != "unknown" and reading.mig_mode.lower() != "unknown"
    if reading.compute_processes or not modes_known:
        raise ExternalGpuJob("external GPU activity appeared; checkpoint and exit this run")


def system_host_capacity(path: Path) -> HostCapacity:
    """Read host capacity without creating files or importing GPU packages."""

    try:
        psutil: Any = importlib.import_module("psutil")
    except ImportError as exc:
        if os.name == "posix" and Path("/proc/meminfo").is_file():
            values: dict[str, float] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                name, raw = line.split(":", maxsplit=1)
                values[name] = float(raw.strip().split()[0]) / (1024.0**2)
            memory_gib = values.get("MemAvailable", 0.0)
        else:  # pragma: no cover - default server path is Linux
            raise RuntimeError("host memory capacity cannot be read fail-closed") from exc
    else:
        memory_gib = float(psutil.virtual_memory().available) / (1024.0**3)
    free_gib = float(shutil.disk_usage(path).free) / (1024.0**3)
    return HostCapacity(memory_gib, free_gib)


def system_gpu_snapshot(
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    current_pid: int | None = None,
    mps_mode: str | None = None,
) -> tuple[GpuReading, ...]:
    """Read one complete NVIDIA GPU/process snapshot without mutation.

    ``run``, ``current_pid``, and ``mps_mode`` are injectable so parsing and
    self-process exclusion can be tested without NVIDIA hardware.
    """

    runner = run or subprocess.run
    try:
        gpu_query = runner(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.total,memory.used,memory.free,"
                "utilization.gpu,utilization.memory,mig.mode.current,compute_mode,"
                "ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        process_query = runner(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if gpu_query.returncode != 0 or process_query.returncode != 0:
            raise ValueError("an nvidia-smi query failed")
        if not isinstance(gpu_query.stdout, str) or not isinstance(process_query.stdout, str):
            raise ValueError("nvidia-smi output was not text")
        observed_mps_mode = mps_mode if mps_mode is not None else _system_mps_mode(run=runner)
        normalized_mps = _normalize_mode(observed_mps_mode)
        if normalized_mps == "unknown":
            raise ValueError("MPS mode is unknown")
        return _parse_gpu_snapshot(
            gpu_query.stdout,
            process_query.stdout,
            current_pid=os.getpid() if current_pid is None else current_pid,
            mps_mode=normalized_mps,
        )
    except (OSError, subprocess.SubprocessError, TypeError, ValueError) as exc:
        raise RuntimeError("GPU telemetry is incomplete, malformed, or unknown") from exc


def _parse_gpu_snapshot(
    gpu_output: str,
    process_output: str,
    *,
    current_pid: int,
    mps_mode: str,
) -> tuple[GpuReading, ...]:
    if isinstance(current_pid, bool) or not isinstance(current_pid, int) or current_pid <= 0:
        raise ValueError("current_pid must be a positive integer")

    gpu_rows = _csv_rows(gpu_output)
    if not gpu_rows:
        raise ValueError("GPU query returned no devices")

    devices: dict[str, tuple[int, int, int, int, int, int, str, str, str]] = {}
    indices: set[int] = set()
    for row in gpu_rows:
        if len(row) != 10:
            raise ValueError("GPU query row has unexpected fields")
        index = _telemetry_integer(row[0], "GPU index", minimum=0)
        uuid = row[1]
        total_memory = _telemetry_integer(row[2], "total memory", minimum=1)
        used_memory = _telemetry_integer(row[3], "used memory", minimum=0)
        free_memory = _telemetry_integer(row[4], "free memory", minimum=0)
        gpu_util = _telemetry_integer(row[5], "GPU utilization", minimum=0, maximum=100)
        memory_util = _telemetry_integer(
            row[6], "memory utilization", minimum=0, maximum=100
        )
        mig_mode = _normalize_mode(row[7])
        compute_mode = _normalize_compute_mode(row[8])
        health = _health_from_ecc_errors(row[9])
        if (
            not uuid
            or uuid in devices
            or index in indices
            or total_memory != used_memory + free_memory
            or mig_mode == "unknown"
            or compute_mode == "unknown"
        ):
            raise ValueError("GPU device telemetry is inconsistent or unknown")
        indices.add(index)
        devices[uuid] = (
            index,
            total_memory,
            used_memory,
            free_memory,
            gpu_util,
            memory_util,
            mig_mode,
            compute_mode,
            health,
        )

    external_memory: dict[str, int] = {uuid: 0 for uuid in devices}
    external_handles: dict[str, set[str]] = {uuid: set() for uuid in devices}
    for row in _csv_rows(process_output):
        if len(row) != 4:
            raise ValueError("compute-process query row has unexpected fields")
        uuid, raw_pid, process_name, raw_used_memory = row
        if uuid not in devices or not process_name:
            raise ValueError("compute-process telemetry references an unknown device")
        process_id = _telemetry_integer(raw_pid, "process handle", minimum=1)
        process_memory = _telemetry_integer(raw_used_memory, "process memory", minimum=0)
        if process_id == current_pid:
            continue
        external_memory[uuid] += process_memory
        external_handles[uuid].add(f"{process_id}:{process_name}")

    readings: list[GpuReading] = []
    for uuid, values in devices.items():
        (
            index,
            total_memory,
            used_memory,
            free_memory,
            gpu_util,
            memory_util,
            mig_mode,
            compute_mode,
            health,
        ) = values
        readings.append(
            GpuReading(
                index=index,
                memory_used_mib=used_memory,
                gpu_util_percent=gpu_util,
                memory_util_percent=memory_util,
                compute_processes=tuple(sorted(external_handles[uuid])),
                mps_mode=mps_mode,
                mig_mode=mig_mode,
                total_memory_mib=total_memory,
                free_memory_mib=free_memory,
                external_memory_mib=external_memory[uuid],
                compute_mode=compute_mode,
                health=health,
            )
        )
    return tuple(sorted(readings, key=lambda reading: reading.index))


def _csv_rows(output: str) -> tuple[tuple[str, ...], ...]:
    rows: list[tuple[str, ...]] = []
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        fields = tuple(field.strip() for field in row)
        if not fields or all(not field for field in fields):
            continue
        if any(not field for field in fields):
            raise ValueError("GPU telemetry contains an empty field")
        rows.append(fields)
    return tuple(rows)


def _telemetry_integer(
    raw: str,
    field_name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    try:
        numeric = float(raw)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not numeric") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{field_name} is not an integer")
    value = int(numeric)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{field_name} is outside its valid range")
    return value


def _system_mps_mode(
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> str:
    runner = run or subprocess.run
    probe = runner(
        ["pgrep", "-f", "[n]vidia-cuda-mps-control"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if probe.returncode == 0 and probe.stdout.strip():
        return "enabled"
    if probe.returncode == 1:
        return "disabled"
    return "unknown"


def _normalize_mode(value: str) -> str:
    lowered = value.strip().lower().replace(" ", "_")
    if lowered in {"enabled", "disabled", "n/a", "not_supported"}:
        return lowered
    return "unknown"


def _normalize_compute_mode(value: str) -> str:
    lowered = value.strip().casefold().replace(" ", "_").replace("-", "_")
    if lowered in {"default", "exclusive_process", "exclusive_thread", "prohibited"}:
        return lowered
    return "unknown"


def _health_from_ecc_errors(value: str) -> str:
    normalized = value.strip().casefold().strip("[]").replace("_", " ").replace("-", " ")
    if normalized in {"n/a", "not supported", "unsupported"}:
        return "unknown"
    errors = _telemetry_integer(value, "uncorrected volatile ECC errors", minimum=0)
    return "ok" if errors == 0 else "degraded"
