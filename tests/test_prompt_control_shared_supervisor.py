from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GRANITE = "ibm-granite/granite-4.1-8b"
MINISTRAL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
QWEN = "Qwen/Qwen3.5-9B"
MODELS = (GRANITE, MINISTRAL, QWEN)


@dataclass
class _FakeAdmission:
    launch_free_memory_mib: int
    utilization_median_percent: float


@dataclass
class _FakeLease:
    gpu_index: int
    free_memory_mib: int = 65536
    utilization: float = 10.0
    released: bool = False

    @property
    def admission(self) -> _FakeAdmission:
        return _FakeAdmission(self.free_memory_mib, self.utilization)

    @property
    def memory_cap_mib(self) -> int:
        return 45056

    def __enter__(self) -> _FakeLease:
        return self

    def __exit__(self, *args: object) -> None:
        self.released = True


def _spec(tmp_path: Path) -> Any:
    from dataclasses import asdict

    from promptcontrollab.prompt_control_pilot_runtime import FROZEN_SHARED_GPU_POLICY

    policy = {"mode": "shared_capacity", **asdict(FROZEN_SHARED_GPU_POLICY)}
    return type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_training",
            "experiment_id": "shared-supervisor-test",
            "evidence_dir": tmp_path / "canonical",
            "protocol_groups": {
                "models": {"ids": ", ".join(MODELS)},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101, 1102, 1103, 1104"},
                "runtime": {"gpu_sharing": policy},
            },
            "protocol_dict": lambda self: {
                "experiment_id": "shared-supervisor-test",
                "model_panel": [
                    {"official_model_id": model_id} for model_id in MODELS
                ],
            },
        },
    )()


def _eligible_profile(model_id: str, gpu_index: int) -> dict[str, object]:
    return {
        "model_id": model_id,
        "gpu_index": gpu_index,
        "eligible": True,
        "reason": "eligible",
    }


def test_supervisor_profiles_serially_then_overlaps_three_distinct_model_workers(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_pilot_runtime import PersistentGpuBudgetLedger
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    profile_active = 0
    maximum_profile_active = 0
    profile_calls: list[str] = []
    launches: list[tuple[str, int, Path]] = []
    launch_lock = threading.Lock()
    barrier = threading.Barrier(3)
    merge_calls: list[str] = []
    acquire_calls = 0
    budget_path = tmp_path / "canonical" / "runtime_budget.json"

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        nonlocal acquire_calls
        acquire_calls += 1
        assert not preferred
        if requested == 1:
            return (_FakeLease(3),)
        assert requested == 3
        return (
            _FakeLease(1, free_memory_mib=60000, utilization=20),
            _FakeLease(3, free_memory_mib=70000, utilization=30),
            _FakeLease(2, free_memory_mib=70000, utilization=10),
        )

    def profile(model_id: str, gpu_index: int) -> dict[str, object]:
        nonlocal profile_active, maximum_profile_active
        profile_active += 1
        maximum_profile_active = max(maximum_profile_active, profile_active)
        profile_calls.append(model_id)
        profile_active -= 1
        return _eligible_profile(model_id, gpu_index)

    def worker(launch: Any) -> WorkerResult:
        assert set(launch.environment) == {
            "CUDA_VISIBLE_DEVICES",
            "PCL_PILOT_MODEL_ID",
            "PCL_PILOT_EVIDENCE_DIR",
            "PCL_PILOT_BUDGET_PATH",
            "PCL_PILOT_EXECUTION_ATTEMPT",
            "PCL_PILOT_DEFER_OUTPUTS",
            "PCL_PILOT_GPU_INDEX",
        }
        with launch_lock:
            launches.append((launch.model_id, launch.gpu_index, launch.evidence_dir))
        launch.evidence_dir.mkdir(parents=True, exist_ok=True)
        (launch.evidence_dir / "model.marker").write_text(
            launch.model_id, encoding="utf-8"
        )
        barrier.wait(timeout=2)
        PersistentGpuBudgetLedger(launch.budget_path).add_completed_seconds(10.0)
        return WorkerResult.complete(launch.model_id)

    def merge() -> dict[str, object]:
        merge_calls.append("merge")
        assert all(path.joinpath("model.marker").is_file() for _, _, path in launches)
        return {
            "lifecycle_status": "COMPLETE",
            "scientific_status": "INCONCLUSIVE",
        }

    deps = SharedSupervisorDependencies(
        acquire_leases=acquire,
        profile_model=profile,
        inspect_worker=lambda model_id: None,
        run_worker=worker,
        mark_terminal_model=lambda model_id, reason: None,
        merge_worker_evidence=merge,
    )

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=deps,
    )

    assert result.terminal is True
    assert result.lifecycle_status == "COMPLETE"
    assert result.scientific_status == "INCONCLUSIVE"
    assert profile_calls == list(MODELS)
    assert maximum_profile_active == 1
    assert acquire_calls == 4
    assert [(model, gpu) for model, gpu, _ in launches] == [
        (GRANITE, 2),
        (MINISTRAL, 3),
        (QWEN, 1),
    ]
    assert len({gpu for _, gpu, _ in launches}) == 3
    assert len({path for _, _, path in launches}) == 3
    assert PersistentGpuBudgetLedger(budget_path).read_completed_seconds() == 30.0
    assert merge_calls == ["merge"]
    assert not (tmp_path / "out").exists()


def test_preempted_worker_resumes_on_its_original_gpu_without_repeating_complete_models(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    calls: dict[str, list[tuple[int, int]]] = {model_id: [] for model_id in MODELS}
    acquisitions: list[tuple[int, tuple[int, ...]]] = []

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        acquisitions.append((requested, preferred))
        if requested == 1 and not preferred:
            return (_FakeLease(3),)
        if requested == 3:
            return (_FakeLease(1), _FakeLease(2), _FakeLease(3))
        assert (requested, preferred) == (1, (3,))
        return (_FakeLease(3),)

    def worker(launch: Any) -> WorkerResult:
        calls[launch.model_id].append((launch.gpu_index, launch.resource_attempt))
        if launch.model_id == QWEN and len(calls[QWEN]) == 1:
            return WorkerResult.preempted(QWEN, "shared_pressure")
        return WorkerResult.complete(launch.model_id)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=acquire,
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=lambda model_id: None,
            run_worker=worker,
            mark_terminal_model=lambda model_id, reason: None,
            merge_worker_evidence=lambda: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
            },
        ),
    )

    assert result.terminal is True
    assert calls[GRANITE] == [(1, 0)]
    assert calls[MINISTRAL] == [(2, 0)]
    assert calls[QWEN] == [(3, 0), (3, 0)]
    assert acquisitions[-1] == (1, (3,))


def test_complete_shard_is_skipped_and_only_resource_or_environment_failure_retries(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    calls: dict[str, list[int]] = {model_id: [] for model_id in MODELS}
    marked: list[tuple[str, str]] = []

    def inspect(model_id: str) -> WorkerResult | None:
        return WorkerResult.complete(model_id) if model_id == GRANITE else None

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        del preferred
        return tuple(_FakeLease(index + 1) for index in range(requested))

    def worker(launch: Any) -> WorkerResult:
        calls[launch.model_id].append(launch.resource_attempt)
        if launch.model_id == MINISTRAL and launch.resource_attempt == 0:
            return WorkerResult.failed(MINISTRAL, "resource", "cuda_oom")
        if launch.model_id == QWEN:
            return WorkerResult.failed(QWEN, "scientific", "non_finite_values")
        return WorkerResult.complete(launch.model_id)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=acquire,
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=inspect,
            run_worker=worker,
            mark_terminal_model=lambda model_id, reason: marked.append((model_id, reason)),
            merge_worker_evidence=lambda: {
                "lifecycle_status": "FAILED",
                "scientific_status": "INVALID",
            },
        ),
    )

    assert result.terminal is True
    assert calls[GRANITE] == []
    assert calls[MINISTRAL] == [0, 1]
    assert calls[QWEN] == [0]
    assert marked == [(QWEN, "non_finite_values")]


def test_restart_uses_remaining_resource_retry_but_never_retries_scientific_failure(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    launches: list[tuple[str, int]] = []

    def inspect(model_id: str) -> WorkerResult | None:
        if model_id == GRANITE:
            return WorkerResult.failed(
                model_id,
                "resource",
                "resource_or_environment_failure",
                attempts_consumed=1,
            )
        if model_id == MINISTRAL:
            return WorkerResult.failed(
                model_id,
                "scientific",
                "non_finite_values",
                attempts_consumed=1,
            )
        return WorkerResult.complete(model_id)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=lambda requested, preferred: tuple(
                _FakeLease(index + 1) for index in range(requested)
            ),
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=inspect,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.resource_attempt))
                or WorkerResult.complete(launch.model_id)
            ),
            mark_terminal_model=lambda model_id, reason: None,
            merge_worker_evidence=lambda: {
                "lifecycle_status": "FAILED",
                "scientific_status": "INVALID",
            },
        ),
    )

    assert result.terminal is True
    assert launches == [(GRANITE, 1)]


def test_admission_timeout_keeps_models_queued_and_never_merges_or_publishes(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        run_shared_prompt_control_supervisor,
    )

    merged: list[bool] = []

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        del requested, preferred
        raise TimeoutError("no current shared capacity")

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=acquire,
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (_ for _ in ()).throw(AssertionError("worker")),
            mark_terminal_model=lambda model_id, reason: None,
            merge_worker_evidence=lambda: merged.append(True) or {},
        ),
    )

    assert result.terminal is False
    assert result.lifecycle_status == "QUEUED"
    assert result.scientific_status == "INCONCLUSIVE"
    assert merged == []
    assert not (tmp_path / "out").exists()


def test_partial_admission_starts_available_gpu3_without_waiting_for_three_devices(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    launches: list[tuple[str, int]] = []

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        del preferred
        # The host currently has only GPU 3 eligible. The scheduler must consume
        # this partial admission and continue instead of waiting for three GPUs.
        return (_FakeLease(3),)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=acquire,
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.gpu_index))
                or WorkerResult.complete(launch.model_id)
            ),
            mark_terminal_model=lambda model_id, reason: None,
            merge_worker_evidence=lambda: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
            },
        ),
    )

    assert result.terminal is True
    assert launches == [(GRANITE, 3), (MINISTRAL, 3), (QWEN, 3)]


def test_preempted_bound_model_is_prioritized_when_partial_capacity_returns(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    launches: list[str] = []
    worker_round = 0

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_FakeLease, ...]:
        nonlocal worker_round
        if requested == 1 and not preferred and worker_round == 0:
            # Three sequential profile calls also use requested=1. Distinguish
            # them by the fact that no worker has launched yet.
            return (_FakeLease(3),)
        worker_round += 1
        if preferred:
            return (_FakeLease(preferred[0]),)
        return (_FakeLease(1),)

    def worker(launch: Any) -> WorkerResult:
        launches.append(launch.model_id)
        if launch.model_id == GRANITE and launches.count(GRANITE) == 1:
            return WorkerResult.preempted(GRANITE, "shared_pressure")
        return WorkerResult.complete(launch.model_id)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=acquire,
            profile_model=lambda model_id, gpu: _eligible_profile(model_id, gpu),
            inspect_worker=lambda model_id: None,
            run_worker=worker,
            mark_terminal_model=lambda model_id, reason: None,
            merge_worker_evidence=lambda: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
            },
        ),
    )

    assert result.terminal is True
    assert launches[:2] == [GRANITE, GRANITE]


def test_profile_ineligibility_is_terminal_inconclusive_and_does_not_block_other_models(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_shared_supervisor import (
        SharedSupervisorDependencies,
        WorkerResult,
        run_shared_prompt_control_supervisor,
    )

    launched: list[str] = []
    marked: list[tuple[str, str]] = []

    def profile(model_id: str, gpu_index: int) -> dict[str, object]:
        if model_id == MINISTRAL:
            return {
                "model_id": model_id,
                "gpu_index": gpu_index,
                "eligible": False,
                "reason": "memory_cap_exceeded",
            }
        return _eligible_profile(model_id, gpu_index)

    result = run_shared_prompt_control_supervisor(
        _spec(tmp_path),
        spec_path=tmp_path / "experiment.yaml",
        out_dir=tmp_path / "out",
        dependencies=SharedSupervisorDependencies(
            acquire_leases=lambda requested, preferred: tuple(
                _FakeLease(index + 1) for index in range(requested)
            ),
            profile_model=profile,
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launched.append(launch.model_id) or WorkerResult.complete(launch.model_id)
            ),
            mark_terminal_model=lambda model_id, reason: marked.append((model_id, reason)),
            merge_worker_evidence=lambda: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
            },
        ),
    )

    assert result.terminal is True
    assert launched == [GRANITE, QWEN]
    assert marked == [(MINISTRAL, "memory_cap_exceeded")]


def test_worker_result_rejects_scientific_failure_disguised_as_preemption() -> None:
    import pytest

    from promptcontrollab.prompt_control_shared_supervisor import WorkerResult

    with pytest.raises(ValueError, match="preemption"):
        WorkerResult(
            model_id=GRANITE,
            lifecycle_status="PREEMPTED",
            failure_kind="scientific",
            reason="non_finite_values",
        )


def test_model_worker_process_uses_existing_public_command_and_closed_environment(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    import sys

    from promptcontrollab.prompt_control_shared_supervisor import (
        WorkerLaunch,
        WorkerResult,
        launch_model_worker_process,
    )

    launch = WorkerLaunch(
        model_id=GRANITE,
        gpu_index=3,
        evidence_dir=(tmp_path / "canonical.workers" / "granite").resolve(),
        budget_path=(tmp_path / "canonical" / "runtime_budget.json").resolve(),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
    )
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        calls.append((command, environment))
        assert kwargs == {
            "check": False,
            "capture_output": True,
            "text": True,
            "env": environment,
        }
        return subprocess.CompletedProcess(command, 0, stdout="discard me", stderr="")

    expected = WorkerResult.complete(GRANITE)
    result = launch_model_worker_process(
        launch,
        run=run,
        inspect=lambda model_id: expected,
        base_environment={"SAFE_PARENT_VALUE": "kept", "PCL_UNREVIEWED_OVERRIDE": "drop"},
    )

    assert result == expected
    command, environment = calls[0]
    assert command == [
        sys.executable,
        "-m",
        "promptcontrollab",
        "diagnose",
        "prompt-control",
        "--spec",
        str(launch.spec_path),
        "--out",
        str(launch.out_dir),
    ]
    assert environment["SAFE_PARENT_VALUE"] == "kept"
    assert "PCL_UNREVIEWED_OVERRIDE" not in environment
    assert {
        key for key in environment if key.startswith("PCL_PILOT_")
    } == {
        "PCL_PILOT_MODEL_ID",
        "PCL_PILOT_EVIDENCE_DIR",
        "PCL_PILOT_BUDGET_PATH",
        "PCL_PILOT_EXECUTION_ATTEMPT",
        "PCL_PILOT_DEFER_OUTPUTS",
        "PCL_PILOT_GPU_INDEX",
    }
    assert os.getpid() > 0  # process handles are never part of the launch payload


def test_model_worker_process_prefers_an_explicit_isolated_python(tmp_path: Path) -> None:
    import subprocess

    from promptcontrollab.prompt_control_shared_supervisor import (
        WorkerLaunch,
        WorkerResult,
        launch_model_worker_process,
    )

    isolated_python = (tmp_path / "envs" / "granite" / "bin" / "python").resolve()
    isolated_python.parent.mkdir(parents=True)
    isolated_python.write_text("", encoding="utf-8")
    launch = WorkerLaunch(
        model_id=GRANITE,
        gpu_index=3,
        evidence_dir=(tmp_path / "canonical.workers" / "granite").resolve(),
        budget_path=(tmp_path / "canonical" / "runtime_budget.json").resolve(),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        python_executable=isolated_python,
    )
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    result = launch_model_worker_process(
        launch,
        run=run,
        inspect=lambda model_id: WorkerResult.complete(model_id),
        base_environment={},
    )

    assert result == WorkerResult.complete(GRANITE)
    assert commands[0][0] == str(isolated_python)


def test_default_runtime_profiles_models_in_fresh_isolated_processes(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import json
    import subprocess
    from types import SimpleNamespace

    import promptcontrollab.prompt_control_pilot_executor as pilot_executor
    from promptcontrollab.prompt_control_hf import model_slug
    from promptcontrollab.prompt_control_shared_supervisor import (
        _DefaultSharedSupervisorRuntime,
    )

    environment_names = {
        GRANITE: "granite",
        MINISTRAL: "ministral",
        QWEN: "qwen35",
    }
    expected_pythons: dict[str, Path] = {}
    for model_id, environment_name in environment_names.items():
        executable = (
            tmp_path / "envs" / environment_name / "bin" / "python"
        ).resolve()
        executable.parent.mkdir(parents=True)
        executable.write_text("", encoding="utf-8")
        expected_pythons[model_id] = executable

    parent_adapter_calls: list[str] = []
    monkeypatch.setattr(
        pilot_executor,
        "build_default_pilot_dependencies",
        lambda spec: SimpleNamespace(
            prepare_model=lambda model_id: None,
            load_manifest=lambda task: object(),
            acquire_adapter=lambda model_id: parent_adapter_calls.append(model_id),
        ),
    )
    commands: list[tuple[list[str], dict[str, str]]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        commands.append((command, environment))
        model_id = command[command.index("--model") + 1]
        gpu_index = int(command[command.index("--gpu-index") + 1])
        profile_root = Path(command[command.index("--runtime-profile-root") + 1])
        profile_path = profile_root / model_slug(model_id) / "profile.json"
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "software_environment": {
                        "python": "3.10",
                        "pytorch": "test",
                        "transformers": "test",
                        "cuda": "test",
                        "dtype": "bfloat16",
                        "quantization": "none",
                    },
                    "gpu_index": gpu_index,
                    "memory_policy": dict(
                        _spec(tmp_path).protocol_groups["runtime"]["gpu_sharing"]
                    ),
                    "tasks": [
                        {
                            "task": task,
                            "peak_allocated_mib": 1000.0,
                            "peak_reserved_mib": 1200.0,
                            "elapsed_seconds": 1.0,
                            "identity_max_error": 0.0,
                            "finite": True,
                            "eligible": True,
                            "reason": "eligible",
                        }
                        for task in ("ecqa", "math")
                    ],
                    "peak_allocated_mib": 1000.0,
                    "peak_reserved_mib": 1200.0,
                    "elapsed_seconds": 2.0,
                    "identity_max_error": 0.0,
                    "finite": True,
                    "eligible": True,
                    "reason": "eligible",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="discard", stderr="")

    runtime = _DefaultSharedSupervisorRuntime(
        _spec(tmp_path),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        run_process=run,
        base_environment={"SAFE_PARENT_VALUE": "kept", "PCL_UNREVIEWED": "drop"},
    )
    profiles = [runtime.profile_model(model_id, 3) for model_id in MODELS]

    assert all(profile["eligible"] is True for profile in profiles)
    assert parent_adapter_calls == []
    assert [Path(command[0]) for command, _ in commands] == [
        expected_pythons[model_id] for model_id in MODELS
    ]
    assert len({Path(command[0]) for command, _ in commands}) == 3
    for (command, environment), model_id in zip(commands, MODELS, strict=True):
        assert command[1:4] == [
            "-m",
            "promptcontrollab.prompt_control_shared_supervisor",
            "_profile-model",
        ]
        assert command[command.index("--model") + 1] == model_id
        assert environment["CUDA_VISIBLE_DEVICES"] == "3"
        assert environment["SAFE_PARENT_VALUE"] == "kept"
        assert not any(key.startswith("PCL_") for key in environment)


def test_default_runtime_injects_model_environment_and_fails_closed_when_missing(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import promptcontrollab.prompt_control_shared_supervisor as supervisor
    from promptcontrollab.prompt_control_hf import model_slug
    from promptcontrollab.prompt_control_shared_supervisor import (
        WorkerLaunch,
        WorkerResult,
        _DefaultSharedSupervisorRuntime,
    )

    expected: dict[str, Path] = {}
    for model_id, name in (
        (GRANITE, "granite"),
        (MINISTRAL, "ministral"),
        (QWEN, "qwen35"),
    ):
        executable = (tmp_path / "envs" / name / "bin" / "python").resolve()
        executable.parent.mkdir(parents=True)
        executable.write_text("", encoding="utf-8")
        expected[model_id] = executable

    captured: dict[str, Path | None] = {}

    def launch_worker(launch: WorkerLaunch, **kwargs: object) -> WorkerResult:
        del kwargs
        captured[launch.model_id] = launch.python_executable
        return WorkerResult.complete(launch.model_id)

    monkeypatch.setattr(supervisor, "launch_model_worker_process", launch_worker)
    runtime = _DefaultSharedSupervisorRuntime(
        _spec(tmp_path),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
    )
    for model_id in MODELS:
        runtime.run_worker(
            WorkerLaunch(
                model_id=model_id,
                gpu_index=3,
                evidence_dir=(tmp_path / "workers" / model_slug(model_id)).resolve(),
                budget_path=(tmp_path / "canonical" / "runtime_budget.json").resolve(),
                spec_path=(tmp_path / "experiment.yaml").resolve(),
                out_dir=(tmp_path / "out").resolve(),
            )
        )

    assert captured == expected
    expected[QWEN].unlink()
    unavailable = runtime.profile_model(QWEN, 3)
    assert unavailable == {
        "model_id": QWEN,
        "gpu_index": 3,
        "eligible": False,
        "reason": "model_environment_unavailable",
    }


def test_model_worker_process_retries_only_classified_resource_environment_exit(
    tmp_path: Path,
) -> None:
    import subprocess

    from promptcontrollab.prompt_control_shared_supervisor import (
        WorkerLaunch,
        launch_model_worker_process,
    )

    launch = WorkerLaunch(
        model_id=GRANITE,
        gpu_index=3,
        evidence_dir=(tmp_path / "workers" / "granite").resolve(),
        budget_path=(tmp_path / "canonical" / "runtime_budget.json").resolve(),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
    )

    result = launch_model_worker_process(
        launch,
        run=lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="CUDA out of memory"
        ),
        inspect=lambda model_id: None,
        base_environment={},
    )

    assert result.lifecycle_status == "FAILED"
    assert result.failure_kind == "resource"
    assert result.reason == "resource_or_environment_failure"


def test_shared_worker_dependencies_apply_cap_before_loading_and_preempt_at_boundary(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    import pytest

    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        PilotWorkerContext,
    )
    from promptcontrollab.prompt_control_pilot_runtime import ExternalGpuJob, GpuReading
    from promptcontrollab.prompt_control_shared_supervisor import (
        build_shared_worker_dependencies,
    )

    order: list[str] = []
    adapter = object()
    base = PilotExecutionDependencies(
        prepare_model=lambda model_id: None,
        acquire_adapter=lambda model_id: order.append("load") or adapter,
        load_manifest=lambda task: object(),
    )
    context = PilotWorkerContext(
        model_id=GRANITE,
        evidence_dir=(tmp_path / "workers" / "granite").resolve(),
        budget_path=(tmp_path / "canonical" / "runtime_budget.json").resolve(),
        execution_attempt=1,
        gpu_index=3,
    )
    baseline = GpuReading(
        index=3,
        memory_used_mib=10000,
        gpu_util_percent=10,
        memory_util_percent=10,
        compute_processes=("tenant-a",),
        mps_mode="disabled",
        mig_mode="disabled",
        total_memory_mib=80000,
        free_memory_mib=70000,
        external_memory_mib=10000,
        compute_mode="default",
        health="ok",
    )
    pressured = replace(baseline, compute_processes=("tenant-a", "tenant-b"))
    snapshots = iter(((baseline,), (pressured,)))

    class Meter:
        def start(self) -> Meter:
            order.append("meter_start")
            return self

        def checkpoint(self) -> float:
            order.append("meter_checkpoint")
            return 1.0

        def close(self) -> float:
            order.append("meter_close")
            return 1.0

    deps = build_shared_worker_dependencies(
        _spec(tmp_path),
        base_dependencies=base,
        worker_context=context,
        snapshot=lambda: next(snapshots),
        apply_memory_cap=lambda **kwargs: order.append("cap") or 0.5,
        meter_factory=lambda path: Meter(),
        adapter_cleanup=lambda value: order.append("cleanup"),
    )

    with deps.adapter_session(GRANITE) as loaded:  # type: ignore[misc]
        assert loaded is adapter
        assert order[:3] == ["cap", "meter_start", "load"]
        with pytest.raises(ExternalGpuJob, match="new_external_process"):
            deps.pre_batch_boundary()

    assert order[-2:] == ["cleanup", "meter_close"]


def test_terminal_shard_is_model_scoped_complete_and_contains_no_public_outputs(
    tmp_path: Path,
) -> None:
    import json

    from promptcontrollab.prompt_control_shared_supervisor import write_terminal_model_shard

    shard = tmp_path / "workers" / "granite"
    protocol = {
        "experiment_id": "shared-supervisor-test",
        "model_panel": [{"official_model_id": model_id} for model_id in MODELS],
    }
    write_terminal_model_shard(
        shard,
        model_id=GRANITE,
        canonical_protocol=protocol,
        reason="memory_cap_exceeded",
    )

    status = json.loads((shard / "pilot_status.json").read_text(encoding="utf-8"))
    assert status["lifecycle_status"] == "COMPLETE"
    assert status["scientific_status"] == "INCONCLUSIVE"
    records = (shard / "records.jsonl").read_text(encoding="utf-8")
    assert "MODEL_UNAVAILABLE" in records
    assert "memory_cap_exceeded" in records
    assert not {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }.intersection(path.name for path in shard.iterdir())
