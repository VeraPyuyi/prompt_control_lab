"""Pure shared-capacity admission decisions for prompt-control GPU work."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

_KNOWN_MODES = frozenset({"enabled", "disabled", "not_supported", "n/a"})


@dataclass(frozen=True, slots=True)
class SharedGpuPolicy:
    """Thresholds for admitting bounded work beside stable GPU co-tenants."""

    admission_window_seconds: int = 600
    poll_seconds: int = 60
    minimum_free_memory_mib: int = 57344
    process_memory_cap_mib: int = 45056
    reserve_memory_mib: int = 12288
    maximum_external_growth_mib: int = 2048
    maximum_median_utilization_percent: int = 40
    maximum_peak_utilization_percent: int = 70
    emergency_free_memory_mib: int = 10240
    external_growth_stop_mib: int = 8192
    maximum_parallel_models: int = 3

    def __post_init__(self) -> None:
        positive_fields = (
            "admission_window_seconds",
            "poll_seconds",
            "minimum_free_memory_mib",
            "process_memory_cap_mib",
            "emergency_free_memory_mib",
            "maximum_parallel_models",
        )
        nonnegative_fields = (
            "reserve_memory_mib",
            "maximum_external_growth_mib",
            "maximum_median_utilization_percent",
            "maximum_peak_utilization_percent",
            "external_growth_stop_mib",
        )
        for field_name in positive_fields:
            _require_int(field_name, getattr(self, field_name), minimum=1)
        for field_name in nonnegative_fields:
            _require_int(field_name, getattr(self, field_name), minimum=0)
        _require_int(
            "maximum_median_utilization_percent",
            self.maximum_median_utilization_percent,
            minimum=0,
            maximum=100,
        )
        _require_int(
            "maximum_peak_utilization_percent",
            self.maximum_peak_utilization_percent,
            minimum=0,
            maximum=100,
        )
        if self.poll_seconds > self.admission_window_seconds:
            raise ValueError("poll_seconds must not exceed admission_window_seconds")
        if self.reserve_memory_mib >= self.minimum_free_memory_mib:
            raise ValueError("reserve_memory_mib must be below minimum_free_memory_mib")
        if self.emergency_free_memory_mib > self.minimum_free_memory_mib:
            raise ValueError(
                "emergency_free_memory_mib must not exceed minimum_free_memory_mib"
            )
        if self.maximum_external_growth_mib > self.external_growth_stop_mib:
            raise ValueError(
                "maximum_external_growth_mib must not exceed external_growth_stop_mib"
            )
        if self.maximum_median_utilization_percent > self.maximum_peak_utilization_percent:
            raise ValueError(
                "maximum_median_utilization_percent must not exceed "
                "maximum_peak_utilization_percent"
            )


@dataclass(frozen=True, slots=True)
class SharedGpuReading:
    """One immutable GPU sample supplied by an external observer."""

    index: int
    total_memory_mib: int
    free_memory_mib: int
    gpu_util_percent: int
    memory_util_percent: int
    external_memory_mib: int
    external_process_handles: frozenset[str] = field(repr=False)
    mps_mode: str
    mig_mode: str
    compute_mode: str
    health: str
    pcl_lease_held: bool = False

    def __post_init__(self) -> None:
        _require_int("index", self.index, minimum=0)
        _require_int("total_memory_mib", self.total_memory_mib, minimum=1)
        _require_int(
            "free_memory_mib",
            self.free_memory_mib,
            minimum=0,
            maximum=self.total_memory_mib,
        )
        _require_int("gpu_util_percent", self.gpu_util_percent, minimum=0, maximum=100)
        _require_int(
            "memory_util_percent", self.memory_util_percent, minimum=0, maximum=100
        )
        _require_int(
            "external_memory_mib",
            self.external_memory_mib,
            minimum=0,
            maximum=self.total_memory_mib - self.free_memory_mib,
        )
        _require_handles("external_process_handles", self.external_process_handles)
        for field_name in ("mps_mode", "mig_mode", "compute_mode", "health"):
            if not isinstance(getattr(self, field_name), str):
                raise ValueError(f"{field_name} must be a string")
        if not isinstance(self.pcl_lease_held, bool):
            raise ValueError("pcl_lease_held must be a boolean")


@dataclass(frozen=True, slots=True)
class SharedAdmission:
    """A launch-safe snapshot produced after a continuous stable window."""

    gpu_index: int
    admitted_at: float
    launch_free_memory_mib: int
    baseline_external_memory_mib: int
    baseline_external_process_handles: frozenset[str] = field(repr=False)
    process_cap_mib: int
    utilization_median_percent: float
    utilization_peak_percent: int

    def __post_init__(self) -> None:
        _require_int("gpu_index", self.gpu_index, minimum=0)
        _require_finite_real("admitted_at", self.admitted_at, minimum=0.0)
        _require_int("launch_free_memory_mib", self.launch_free_memory_mib, minimum=0)
        _require_int(
            "baseline_external_memory_mib", self.baseline_external_memory_mib, minimum=0
        )
        _require_handles(
            "baseline_external_process_handles", self.baseline_external_process_handles
        )
        _require_int("process_cap_mib", self.process_cap_mib, minimum=0)
        _require_finite_real(
            "utilization_median_percent",
            self.utilization_median_percent,
            minimum=0.0,
            maximum=100.0,
        )
        _require_int(
            "utilization_peak_percent",
            self.utilization_peak_percent,
            minimum=0,
            maximum=100,
        )


@dataclass(slots=True)
class _AdmissionWindow:
    started_at: float
    last_seen_at: float
    last_bucket_index: int
    baseline_external_memory_mib: int
    baseline_external_process_handles: frozenset[str]
    utilization_samples: list[int]


def process_cap_mib(reading: SharedGpuReading, policy: SharedGpuPolicy) -> int:
    """Return the bounded per-process allocation for a current reading."""

    return max(
        0,
        min(policy.process_memory_cap_mib, reading.free_memory_mib - policy.reserve_memory_mib),
    )


def boundary_stop_reason(
    admission: SharedAdmission,
    reading: SharedGpuReading,
    policy: SharedGpuPolicy,
) -> str | None:
    """Return a stable fail-safe reason without mutating any external process."""

    if reading.index != admission.gpu_index:
        return "gpu_index_mismatch"
    if reading.free_memory_mib < policy.emergency_free_memory_mib:
        return "emergency_free_memory"
    if (
        reading.external_memory_mib - admission.baseline_external_memory_mib
        > policy.external_growth_stop_mib
    ):
        return "external_memory_growth"
    if reading.external_process_handles - admission.baseline_external_process_handles:
        return "new_external_process"
    if not _device_modes_are_known(reading):
        return "unknown_device_mode"
    if reading.health.strip().casefold() != "ok":
        return "unhealthy_device"
    return None


def _combined_utilization(reading: SharedGpuReading) -> int:
    return max(reading.gpu_util_percent, reading.memory_util_percent)


def _base_reading_is_eligible(reading: SharedGpuReading, policy: SharedGpuPolicy) -> bool:
    return (
        reading.free_memory_mib >= policy.minimum_free_memory_mib
        and _combined_utilization(reading) <= policy.maximum_peak_utilization_percent
        and _device_modes_are_known(reading)
        and reading.health.strip().casefold() == "ok"
        and not reading.pcl_lease_held
    )


def _device_modes_are_known(reading: SharedGpuReading) -> bool:
    return (
        _known_mode(reading.mps_mode)
        and _known_mode(reading.mig_mode)
        and reading.compute_mode.strip().casefold() == "default"
    )


def _known_mode(value: str) -> bool:
    return value.strip().casefold() in _KNOWN_MODES


def _require_int(
    field_name: str,
    value: object,
    *,
    minimum: int,
    maximum: int | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{field_name} must be at least {minimum}")
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")


def _require_finite_real(
    field_name: str,
    value: object,
    *,
    minimum: float,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{field_name} must be at least {minimum}")
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")


def _require_handles(field_name: str, value: object) -> None:
    if not isinstance(value, frozenset) or any(
        not isinstance(handle, str) or not handle.strip() for handle in value
    ):
        raise ValueError(f"{field_name} must be a frozenset of non-empty strings")


_DEFAULT_SHARED_GPU_POLICY = SharedGpuPolicy()


class SharedAdmissionTracker:
    """Track continuous per-GPU eligibility windows from supplied samples."""

    __slots__ = ("_last_observed_at", "_windows", "policy")

    def __init__(self, policy: SharedGpuPolicy = _DEFAULT_SHARED_GPU_POLICY) -> None:
        self.policy = policy
        self._last_observed_at: float | None = None
        self._windows: dict[int, _AdmissionWindow] = {}

    def observe(
        self, readings: Sequence[SharedGpuReading], now: float
    ) -> tuple[SharedAdmission, ...]:
        """Return advisory, idempotent candidates from one complete snapshot.

        An admission may be emitted repeatedly.  A caller must recheck it under
        the PCL lease immediately before launch.
        """

        _require_finite_real("now", now, minimum=0.0)
        observation_time = float(now)
        if self._last_observed_at is not None and observation_time <= self._last_observed_at:
            raise ValueError("now must be strictly increasing across observations")
        readings_by_index: dict[int, SharedGpuReading] = {}
        for reading in readings:
            if reading.index in readings_by_index:
                raise ValueError(f"duplicate GPU index: {reading.index}")
            readings_by_index[reading.index] = reading
        self._last_observed_at = observation_time

        visible_indices = set(readings_by_index)
        for missing_index in self._windows.keys() - visible_indices:
            del self._windows[missing_index]

        candidates: list[tuple[SharedAdmission, SharedGpuReading]] = []
        for reading in readings:
            combined_utilization = _combined_utilization(reading)
            if not _base_reading_is_eligible(reading, self.policy):
                self._windows.pop(reading.index, None)
                continue

            window = self._windows.get(reading.index)
            if window is None or (
                observation_time - window.last_seen_at > self.policy.poll_seconds
                or reading.external_process_handles != window.baseline_external_process_handles
                or reading.external_memory_mib - window.baseline_external_memory_mib
                > self.policy.maximum_external_growth_mib
            ):
                window = self._new_window(reading, observation_time, combined_utilization)
                if window is None:
                    continue
            else:
                self._record_utilization(
                    window,
                    now=observation_time,
                    combined_utilization=combined_utilization,
                )

            utilization_median = float(median(window.utilization_samples))
            utilization_peak = max(window.utilization_samples)
            if (
                utilization_median > self.policy.maximum_median_utilization_percent
                or utilization_peak > self.policy.maximum_peak_utilization_percent
            ):
                self._windows.pop(reading.index, None)
                continue
            if observation_time - window.started_at < self.policy.admission_window_seconds:
                continue

            candidates.append(
                (
                    SharedAdmission(
                        gpu_index=reading.index,
                        admitted_at=observation_time,
                        launch_free_memory_mib=reading.free_memory_mib,
                        baseline_external_memory_mib=window.baseline_external_memory_mib,
                        baseline_external_process_handles=(
                            window.baseline_external_process_handles
                        ),
                        process_cap_mib=process_cap_mib(reading, self.policy),
                        utilization_median_percent=utilization_median,
                        utilization_peak_percent=utilization_peak,
                    ),
                    reading,
                )
            )

        candidates.sort(
            key=lambda item: (
                -item[1].free_memory_mib,
                _combined_utilization(item[1]),
                item[1].index,
            )
        )
        return tuple(
            admission for admission, _reading in candidates[: self.policy.maximum_parallel_models]
        )

    def _new_window(
        self,
        reading: SharedGpuReading,
        now: float,
        combined_utilization: int,
    ) -> _AdmissionWindow | None:
        if combined_utilization > self.policy.maximum_median_utilization_percent:
            self._windows.pop(reading.index, None)
            return None
        window = _AdmissionWindow(
            started_at=now,
            last_seen_at=now,
            last_bucket_index=0,
            baseline_external_memory_mib=reading.external_memory_mib,
            baseline_external_process_handles=reading.external_process_handles,
            utilization_samples=[combined_utilization],
        )
        self._windows[reading.index] = window
        return window

    def _record_utilization(
        self,
        window: _AdmissionWindow,
        *,
        now: float,
        combined_utilization: int,
    ) -> None:
        bucket_index = int((now - window.started_at) // self.policy.poll_seconds)
        if bucket_index == window.last_bucket_index:
            window.utilization_samples[-1] = max(
                window.utilization_samples[-1], combined_utilization
            )
        else:
            window.utilization_samples.append(combined_utilization)
            window.last_bucket_index = bucket_index
            maximum_bucket_values = (
                self.policy.admission_window_seconds + self.policy.poll_seconds - 1
            ) // self.policy.poll_seconds + 1
            if len(window.utilization_samples) > maximum_bucket_values:
                del window.utilization_samples[:-maximum_bucket_values]
        window.last_seen_at = now
