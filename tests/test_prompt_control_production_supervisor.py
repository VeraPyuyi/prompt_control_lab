from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GRANITE = "ibm-granite/granite-4.1-8b"
MINISTRAL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
QWEN = "Qwen/Qwen3.5-9B"


@dataclass
class _Admission:
    launch_free_memory_mib: int = 70000
    utilization_median_percent: float = 1.0


@dataclass
class _Lease:
    gpu_index: int
    released: bool = False

    @property
    def admission(self) -> _Admission:
        return _Admission()

    @property
    def memory_cap_mib(self) -> int:
        return 45056

    def __enter__(self) -> _Lease:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.released = True


def _spec(tmp_path: Path) -> Any:
    return type(
        "Spec",
        (),
        {
            "schema": "prompt_control_lab.prompt_control_experiment.v3",
            "execution_mode": "production_training",
            "experiment_id": "pcl-iclr27-minimal-production",
            "evidence_dir": (tmp_path / "evidence").resolve(),
            "protocol_groups": {
                "models": {
                    "required_ids": f"{GRANITE}, {MINISTRAL}",
                    "conditional_ids": QWEN,
                },
                "runtime": {
                    "max_required_workers": 2,
                    "environment_retries": 1,
                    "gpu_sharing": {
                        "mode": "shared_capacity",
                        "maximum_parallel_models": 3,
                    },
                },
            },
            "protocol_dict": lambda self: {
                "schema": "prompt_control_lab.prompt_control_experiment.v3",
                "experiment_id": "pcl-iclr27-minimal-production",
            },
        },
    )()


def test_required_workers_overlap_and_conditional_lane_never_blocks_merge(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_p0_supervisor,
    )

    active = 0
    maximum_active = 0
    lock = threading.Lock()
    required_barrier = threading.Barrier(2)
    launches: list[tuple[str, int]] = []
    merges: list[dict[str, ProductionWorkerOutcome | None]] = []
    acquisitions = 0

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_Lease, ...]:
        nonlocal acquisitions
        acquisitions += 1
        assert not preferred
        if acquisitions == 1:
            assert requested == 2
            return (_Lease(1), _Lease(2))
        assert requested == 1
        raise TimeoutError("conditional capacity unavailable")

    def worker(launch: Any) -> ProductionWorkerOutcome:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
            launches.append((launch.model_id, launch.gpu_index))
        required_barrier.wait(timeout=2)
        with lock:
            active -= 1
        return ProductionWorkerOutcome.complete(launch.model_id)

    def merge(
        outcomes: dict[str, ProductionWorkerOutcome | None],
    ) -> dict[str, object]:
        merges.append(dict(outcomes))
        return {
            "lifecycle_status": "COMPLETE",
            "scientific_status": "INCONCLUSIVE",
            "conditional_status": "QUEUED",
            "reason": "required_p0_complete",
        }

    result = run_production_p0_supervisor(
        _spec(tmp_path),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionSupervisorDependencies(
            prepare_assets=lambda: None,
            acquire_leases=acquire,
            inspect_worker=lambda model_id: None,
            run_worker=worker,
            merge_worker_evidence=merge,
        ),
    )

    assert result.required_terminal is True
    assert result.conditional_terminal is False
    assert result.lifecycle_status == "COMPLETE"
    assert result.scientific_status == "INCONCLUSIVE"
    assert maximum_active == 2
    assert launches == [(GRANITE, 1), (MINISTRAL, 2)]
    assert merges[0][QWEN] is None
    assert not (tmp_path / "out").exists()


def test_resource_failure_retries_once_but_invalid_p0_never_retries(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_p0_supervisor,
    )

    launches: dict[str, list[int]] = {GRANITE: [], MINISTRAL: [], QWEN: []}
    acquire_calls = 0

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_Lease, ...]:
        nonlocal acquire_calls
        acquire_calls += 1
        if preferred:
            return tuple(_Lease(index) for index in preferred)
        return tuple(_Lease(index + 1) for index in range(requested))

    def worker(launch: Any) -> ProductionWorkerOutcome:
        launches[launch.model_id].append(launch.resource_attempt)
        if launch.model_id == GRANITE and launch.resource_attempt == 0:
            return ProductionWorkerOutcome.failed(
                GRANITE,
                failure_kind="resource",
                scientific_status="INCONCLUSIVE",
                reason="resource_failure",
                attempts_consumed=1,
            )
        if launch.model_id == MINISTRAL:
            return ProductionWorkerOutcome.failed(
                MINISTRAL,
                failure_kind="evidence",
                scientific_status="INVALID",
                reason="numeric_failure",
                attempts_consumed=1,
            )
        return ProductionWorkerOutcome.complete(launch.model_id)

    result = run_production_p0_supervisor(
        _spec(tmp_path),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionSupervisorDependencies(
            prepare_assets=lambda: None,
            acquire_leases=acquire,
            inspect_worker=lambda model_id: None,
            run_worker=worker,
            merge_worker_evidence=lambda outcomes: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INVALID",
                "conditional_status": "COMPLETE",
                "reason": "required_p0_invalid",
            },
        ),
    )

    assert result.required_terminal is True
    assert result.scientific_status == "INVALID"
    assert launches[GRANITE] == [0, 1]
    assert launches[MINISTRAL] == [0]
    assert launches[QWEN] == [0]
    assert acquire_calls == 3


def test_preempted_required_worker_is_bound_to_original_gpu_and_defers_merge(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_p0_supervisor,
    )

    launches: list[tuple[str, int]] = []
    merges: list[bool] = []
    acquisition = 0

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_Lease, ...]:
        nonlocal acquisition
        acquisition += 1
        if acquisition == 1:
            return (_Lease(1), _Lease(2))
        assert preferred == (1,)
        raise TimeoutError("bound GPU busy")

    def worker(launch: Any) -> ProductionWorkerOutcome:
        launches.append((launch.model_id, launch.gpu_index))
        if launch.model_id == GRANITE:
            return ProductionWorkerOutcome.preempted(GRANITE, "shared_pressure")
        return ProductionWorkerOutcome.complete(MINISTRAL)

    result = run_production_p0_supervisor(
        _spec(tmp_path),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionSupervisorDependencies(
            prepare_assets=lambda: None,
            acquire_leases=acquire,
            inspect_worker=lambda model_id: None,
            run_worker=worker,
            merge_worker_evidence=lambda outcomes: merges.append(True) or {},
        ),
    )

    assert result.required_terminal is False
    assert result.lifecycle_status == "PREEMPTED"
    assert launches == [(GRANITE, 1), (MINISTRAL, 2)]
    assert merges == []


def test_worker_launch_uses_closed_production_environment(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionWorkerLaunch,
    )

    launch = ProductionWorkerLaunch(
        model_id=GRANITE,
        gpu_index=2,
        evidence_dir=(tmp_path / "evidence" / "model_shards" / "granite").resolve(),
        asset_dir=(tmp_path / "assets").resolve(),
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
    )

    assert launch.environment == {
        "CUDA_VISIBLE_DEVICES": "2",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PCL_PRODUCTION_ASSET_DIR": str(launch.asset_dir),
        "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
        "PCL_PRODUCTION_EVIDENCE_DIR": str(launch.evidence_dir),
        "PCL_PRODUCTION_GPU_INDEX": "2",
        "PCL_PRODUCTION_WORKER_MODEL_ID": GRANITE,
    }


def test_runner_dispatches_internal_production_worker_without_public_outputs(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_executor import (
        ProductionP0WorkerResult,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "prompt_control_iclr27_minimal_production.yaml"
    )
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    parsed = runner.load_prompt_control_spec(spec_path)
    assert parsed.evidence_dir is not None
    evidence = parsed.evidence_dir.resolve(strict=False)
    production_root = evidence.parent
    shard = evidence / "model_shards" / "granite"
    environment = {
        "CUDA_VISIBLE_DEVICES": "2",
        "PCL_PRODUCTION_ASSET_DIR": str(production_root / "assets"),
        "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
        "PCL_PRODUCTION_EVIDENCE_DIR": str(shard),
        "PCL_PRODUCTION_GPU_INDEX": "2",
        "PCL_PRODUCTION_WORKER_MODEL_ID": GRANITE,
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    calls: list[tuple[str, Path, object]] = []

    def execute(
        spec: object,
        *,
        model_id: str,
        evidence_dir: Path,
        dependencies: object,
    ) -> ProductionP0WorkerResult:
        del spec
        calls.append((model_id, evidence_dir, dependencies))
        return ProductionP0WorkerResult(
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            reason="shared_pressure",
            selected_scale=None,
            state_readout_analysis_available=False,
            causal_routing_language_enabled=False,
            record_count=4,
            failure_kind="resource",
        )

    monkeypatch.setattr(runner, "execute_production_p0_worker", execute)
    out_dir = tmp_path / "out"
    dependency = object()
    result = runner.run_prompt_control_diagnosis(
        spec_path,
        out_dir,
        production_p0_dependencies=dependency,
    )

    assert calls == [(GRANITE, shard, dependency)]
    assert result["lifecycle_status"] == "PREEMPTED"
    assert result["outputs"] == []
    assert not out_dir.exists()


def test_training_supervisor_launches_p0_complete_required_workers_as_new_stage(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_executor import (
        ProductionEvidenceStore,
    )
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionTrainingSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_training_supervisor,
    )

    spec = _spec(tmp_path)
    store = ProductionEvidenceStore(spec.evidence_dir)
    store.initialize(spec.protocol_dict())
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="required_p0_complete",
        phase="P0_REQUIRED_COMPLETE",
    )
    launches: list[tuple[str, str]] = []
    acquire_count = 0

    def acquire(requested: int, preferred: tuple[int, ...]) -> tuple[_Lease, ...]:
        nonlocal acquire_count
        acquire_count += 1
        assert not preferred
        if acquire_count == 1:
            return tuple(_Lease(index + 1) for index in range(requested))
        raise TimeoutError("conditional unavailable")

    result = run_production_training_supervisor(
        spec,
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionTrainingSupervisorDependencies(
            acquire_leases=acquire,
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.stage))
                or ProductionWorkerOutcome.complete(launch.model_id)
            ),
            merge_worker_evidence=lambda outcomes: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
                "conditional_status": "QUEUED",
                "reason": "required_training_complete_analysis_not_started",
            },
        ),
    )

    assert result.required_terminal is True
    assert launches == [(GRANITE, "TRAINING"), (MINISTRAL, "TRAINING")]


def test_runner_advances_internal_worker_from_p0_to_training(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_training import (
        ProductionTrainingWorkerResult,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "prompt_control_iclr27_minimal_production.yaml"
    )
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    spec = runner.load_prompt_control_spec(spec_path)
    assert spec.evidence_dir is not None
    evidence = spec.evidence_dir.resolve(strict=False)
    shard = evidence / "model_shards" / "granite"
    for name, value in {
        "CUDA_VISIBLE_DEVICES": "1",
        "PCL_PRODUCTION_ASSET_DIR": str(evidence.parent / "assets"),
        "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
        "PCL_PRODUCTION_EVIDENCE_DIR": str(shard),
        "PCL_PRODUCTION_GPU_INDEX": "1",
        "PCL_PRODUCTION_WORKER_MODEL_ID": GRANITE,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(runner, "_production_store_phase", lambda path: "P0_COMPLETE")
    calls: list[tuple[str, Path, object]] = []

    def execute(
        spec: object,
        *,
        model_id: str,
        evidence_dir: Path,
        dependencies: object,
    ) -> ProductionTrainingWorkerResult:
        del spec
        calls.append((model_id, evidence_dir, dependencies))
        return ProductionTrainingWorkerResult(
            model_id=model_id,
            lifecycle_status="COMPLETE",
            scientific_status="INCONCLUSIVE",
            reason="training_complete",
            completed_runs=16,
            expanded_cells=(),
        )

    monkeypatch.setattr(runner, "execute_production_training_worker", execute)
    dependency = object()
    result = runner.run_prompt_control_diagnosis(
        spec_path,
        tmp_path / "out",
        production_training_dependencies=dependency,
    )

    assert calls == [(GRANITE, shard, dependency)]
    assert result["lifecycle_status"] == "COMPLETE"
    assert result["outputs"] == []


def test_analysis_supervisor_launches_training_complete_required_workers(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionAnalysisSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_analysis_supervisor,
    )

    spec = _spec(tmp_path)
    store = ProductionEvidenceStore(spec.evidence_dir)
    store.initialize(spec.protocol_dict())
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="required_training_complete_analysis_not_started",
        phase="TRAINING_REQUIRED_COMPLETE",
    )
    launches: list[tuple[str, str]] = []

    result = run_production_analysis_supervisor(
        spec,
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionAnalysisSupervisorDependencies(
            acquire_leases=lambda requested, preferred: tuple(
                _Lease(index + 1) for index in range(requested)
            ),
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.stage))
                or ProductionWorkerOutcome.complete(launch.model_id)
            ),
            merge_worker_evidence=lambda outcomes: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
                "conditional_status": "QUEUED",
                "reason": "required_analysis_complete_repair_not_started",
            },
        ),
    )

    assert result.required_terminal is True
    assert launches == [(GRANITE, "ANALYSIS"), (MINISTRAL, "ANALYSIS")]


def test_runner_advances_internal_worker_from_training_to_analysis(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_analysis_executor import (
        ProductionAnalysisWorkerResult,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "prompt_control_iclr27_minimal_production.yaml"
    )
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    spec = runner.load_prompt_control_spec(spec_path)
    assert spec.evidence_dir is not None
    evidence = spec.evidence_dir.resolve(strict=False)
    shard = evidence / "model_shards" / "granite"
    for name, value in {
        "CUDA_VISIBLE_DEVICES": "1",
        "PCL_PRODUCTION_ASSET_DIR": str(evidence.parent / "assets"),
        "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
        "PCL_PRODUCTION_EVIDENCE_DIR": str(shard),
        "PCL_PRODUCTION_GPU_INDEX": "1",
        "PCL_PRODUCTION_WORKER_MODEL_ID": GRANITE,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(runner, "_production_store_phase", lambda path: "TRAINING_COMPLETE")
    calls: list[tuple[str, Path, object]] = []

    def execute(
        spec: object,
        *,
        model_id: str,
        evidence_dir: Path,
        dependencies: object,
    ) -> ProductionAnalysisWorkerResult:
        del spec
        calls.append((model_id, evidence_dir, dependencies))
        return ProductionAnalysisWorkerResult(
            model_id=model_id,
            lifecycle_status="COMPLETE",
            scientific_status="INCONCLUSIVE",
            reason="analysis_complete_repair_not_started",
            cells=(),
        )

    monkeypatch.setattr(runner, "execute_production_analysis_worker", execute)
    dependency = object()
    result = runner.run_prompt_control_diagnosis(
        spec_path,
        tmp_path / "out",
        production_analysis_dependencies=dependency,
    )

    assert calls == [(GRANITE, shard, dependency)]
    assert result["lifecycle_status"] == "COMPLETE"
    assert result["outputs"] == []


def test_repair_supervisor_launches_analysis_complete_required_workers(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionRepairSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_repair_supervisor,
    )

    spec = _spec(tmp_path)
    store = ProductionEvidenceStore(spec.evidence_dir)
    store.initialize(spec.protocol_dict())
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="required_analysis_complete_repair_not_started",
        phase="ANALYSIS_REQUIRED_COMPLETE",
    )
    launches: list[tuple[str, str]] = []

    result = run_production_repair_supervisor(
        spec,
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionRepairSupervisorDependencies(
            acquire_leases=lambda requested, preferred: tuple(
                _Lease(index + 1) for index in range(requested)
            ),
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.stage))
                or ProductionWorkerOutcome.complete(launch.model_id)
            ),
            merge_worker_evidence=lambda outcomes: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
                "conditional_status": "QUEUED",
                "reason": "required_first_stage_repair_complete",
            },
        ),
    )

    assert result.required_terminal is True
    assert launches == [(GRANITE, "REPAIR"), (MINISTRAL, "REPAIR")]


def test_runner_advances_internal_worker_from_analysis_to_repair(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_repair_executor import (
        ProductionRepairWorkerResult,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "prompt_control_iclr27_minimal_production.yaml"
    )
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    spec = runner.load_prompt_control_spec(spec_path)
    assert spec.evidence_dir is not None
    evidence = spec.evidence_dir.resolve(strict=False)
    shard = evidence / "model_shards" / "granite"
    for name, value in {
        "CUDA_VISIBLE_DEVICES": "1",
        "PCL_PRODUCTION_ASSET_DIR": str(evidence.parent / "assets"),
        "PCL_PRODUCTION_DEFER_OUTPUTS": "1",
        "PCL_PRODUCTION_EVIDENCE_DIR": str(shard),
        "PCL_PRODUCTION_GPU_INDEX": "1",
        "PCL_PRODUCTION_WORKER_MODEL_ID": GRANITE,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(runner, "_production_store_phase", lambda path: "ANALYSIS_COMPLETE")
    calls: list[tuple[str, Path, object]] = []

    def execute(
        spec: object,
        *,
        model_id: str,
        evidence_dir: Path,
        dependencies: object,
    ) -> ProductionRepairWorkerResult:
        del spec
        calls.append((model_id, evidence_dir, dependencies))
        return ProductionRepairWorkerResult(
            model_id=model_id,
            lifecycle_status="COMPLETE",
            scientific_status="INCONCLUSIVE",
            reason="first_stage_repair_complete_confirmation_not_decided",
            cells=(),
        )

    monkeypatch.setattr(runner, "execute_production_repair_worker", execute)
    dependency = object()
    result = runner.run_prompt_control_diagnosis(
        spec_path,
        tmp_path / "out",
        production_repair_dependencies=dependency,
    )

    assert calls == [(GRANITE, shard, dependency)]
    assert result["lifecycle_status"] == "COMPLETE"
    assert result["outputs"] == []


def test_confirmation_supervisors_launch_frozen_continuation_stages(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionRepairSupervisorDependencies,
        ProductionTrainingSupervisorDependencies,
        ProductionWorkerOutcome,
        run_production_confirmation_repair_supervisor,
        run_production_confirmation_training_supervisor,
    )

    spec = _spec(tmp_path)
    store = ProductionEvidenceStore(spec.evidence_dir)
    store.initialize(spec.protocol_dict())
    launches: list[tuple[str, str]] = []

    def dependencies(reason: str) -> ProductionTrainingSupervisorDependencies:
        return ProductionTrainingSupervisorDependencies(
            acquire_leases=lambda requested, preferred: tuple(
                _Lease(index + 1) for index in range(requested)
            ),
            inspect_worker=lambda model_id: None,
            run_worker=lambda launch: (
                launches.append((launch.model_id, launch.stage))
                or ProductionWorkerOutcome.complete(launch.model_id)
            ),
            merge_worker_evidence=lambda outcomes: {
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
                "conditional_status": "NOT_RUN",
                "reason": reason,
            },
        )

    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="all_point_gates_passed",
        phase="CONFIRMATION_REQUESTED",
    )
    training = run_production_confirmation_training_supervisor(
        spec,
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=dependencies("required_confirmation_training_complete"),
    )
    assert training.required_terminal is True
    assert launches == [
        (GRANITE, "CONFIRMATION_TRAINING"),
        (MINISTRAL, "CONFIRMATION_TRAINING"),
    ]

    launches.clear()
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="required_confirmation_training_complete",
        phase="CONFIRMATION_TRAINING_REQUIRED_COMPLETE",
    )
    repair_deps = dependencies("required_confirmation_repair_complete")
    repair = run_production_confirmation_repair_supervisor(
        spec,
        spec_path=(tmp_path / "experiment.yaml").resolve(),
        out_dir=(tmp_path / "out").resolve(),
        dependencies=ProductionRepairSupervisorDependencies(
            acquire_leases=repair_deps.acquire_leases,
            inspect_worker=repair_deps.inspect_worker,
            run_worker=repair_deps.run_worker,
            merge_worker_evidence=repair_deps.merge_worker_evidence,
        ),
    )
    assert repair.required_terminal is True
    assert launches == [
        (GRANITE, "CONFIRMATION_REPAIR"),
        (MINISTRAL, "CONFIRMATION_REPAIR"),
    ]
