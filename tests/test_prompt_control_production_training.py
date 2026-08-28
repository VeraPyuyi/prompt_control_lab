from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

GRANITE = "ibm-granite/granite-4.1-8b"


def _spec(root: Path) -> Any:
    return type(
        "Spec",
        (),
        {
            "schema": "prompt_control_lab.prompt_control_experiment.v3",
            "execution_mode": "production_training",
            "experiment_id": "pcl-iclr27-minimal-production",
            "protocol_groups": {
                "routing": {"numerical_p0_prompt_seed": 2101},
            },
            "protocol_dict": lambda self: {
                "schema": "prompt_control_lab.prompt_control_experiment.v3",
                "execution_mode": "production_training",
                "experiment_id": "pcl-iclr27-minimal-production",
                "worker_scope": {
                    "model_id": GRANITE,
                    "stage": "P0",
                    "evidence_scope": "model_only",
                },
            },
        },
    )()


class _Session:
    def __init__(self) -> None:
        self.training_calls: list[tuple[str, int]] = []
        self.measurement_calls = 0

    def item_ids(self, task_id: str) -> tuple[str, ...]:
        return tuple(f"{task_id}-{index:03d}" for index in range(500))

    def train_run(
        self,
        task_id: str,
        seed: int,
        resume_path: Path,
    ) -> Any:
        from promptcontrollab.prompt_control_production_training import (
            ProductionTrainingCompletion,
        )

        del resume_path
        self.training_calls.append((task_id, seed))
        return ProductionTrainingCompletion(
            prompt=np.full((8, 2), seed / 10000, dtype=np.float32),
            best_step=20,
            selection_loss=0.5,
            updates_completed=100,
        )

    def measure_item(
        self,
        task_id: str,
        seed: int,
        prompt: np.ndarray[Any, Any],
        item_index: int,
    ) -> Any:
        from promptcontrollab.prompt_control_production_training import (
            ProductionItemMeasurement,
        )

        del prompt
        self.measurement_calls += 1
        return ProductionItemMeasurement(
            item_id=f"{task_id}-{item_index:03d}",
            token_normalized_loss=0.5 + seed * 1e-8 + item_index * 1e-7,
            readout_value=-0.5,
            final_readout_states=np.ones((1, 2), dtype=np.float32),
            strict_parseable=True,
            normalized_parseable=True,
            conditional_correctness=1.0,
            overall_behavior_risk=0.0,
        )

    def select_pairs(self, task_id: str, runs: tuple[Any, ...]) -> Any:
        from promptcontrollab.prompt_control_production_training import (
            ProductionPairSummary,
        )

        del task_id
        seeds = tuple(run.seed for run in runs)
        assert seeds in {tuple(range(2101, 2109)), tuple(range(2101, 2117))}
        return ProductionPairSummary(
            stage_seed_count=len(seeds),
            eligible_pair_ids=("2101-2102", "2101-2103", "2101-2104"),
            full_pair_ids=("2101-2102", "2101-2103", "2101-2104"),
            all_pair_records=(),
            needs_seed_expansion=False,
        )


def _initialize_p0(root: Path) -> None:
    from promptcontrollab.prompt_control_production_executor import (
        ProductionEvidenceStore,
    )

    store = ProductionEvidenceStore(root)
    store.initialize(_spec(root).protocol_dict())
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="p0_complete_training_not_started",
        phase="P0_COMPLETE",
        summary={
            "selected_scale": 0.0025,
            "state_readout_analysis_available": True,
            "causal_routing_language_enabled": False,
        },
    )


def test_training_worker_completes_stage_one_and_resumes_without_recomputation(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_training import (
        ProductionTrainingDependencies,
        execute_production_training_worker,
    )

    root = (tmp_path / "worker").resolve()
    _initialize_p0(root)
    session = _Session()
    tensors: dict[str, dict[str, np.ndarray[Any, Any]]] = {}

    @contextmanager
    def model_session(model_id: str) -> Iterator[_Session]:
        assert model_id == GRANITE
        yield session

    dependencies = ProductionTrainingDependencies(
        model_session=model_session,
        pre_item_boundary=lambda: None,
        write_tensors=lambda path, arrays: tensors.__setitem__(
            path.as_posix(), {name: value.copy() for name, value in arrays.items()}
        ),
        read_tensors=lambda path: tensors[path.as_posix()],
    )

    first = execute_production_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=dependencies,
    )
    second = execute_production_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=dependencies,
    )

    assert first.lifecycle_status == "COMPLETE"
    assert first.scientific_status == "INCONCLUSIVE"
    assert first.completed_runs == 16
    assert second == first
    assert len(session.training_calls) == 16
    assert session.measurement_calls == 2 * 8 * 500


def test_training_worker_expands_only_cell_with_too_few_pairs(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_training import (
        ProductionPairSummary,
        ProductionTrainingDependencies,
        execute_production_training_worker,
    )

    root = (tmp_path / "worker").resolve()
    _initialize_p0(root)
    session = _Session()
    tensors: dict[str, dict[str, np.ndarray[Any, Any]]] = {}

    def select_pairs(task_id: str, runs: tuple[Any, ...]) -> ProductionPairSummary:
        seeds = tuple(run.seed for run in runs)
        expand = task_id == "ECQA" and len(seeds) == 8
        return ProductionPairSummary(
            stage_seed_count=len(seeds),
            eligible_pair_ids=() if expand else ("2101-2102", "2101-2103", "2101-2104"),
            full_pair_ids=() if expand else ("2101-2102", "2101-2103", "2101-2104"),
            all_pair_records=(),
            needs_seed_expansion=expand,
        )

    session.select_pairs = select_pairs  # type: ignore[method-assign]

    @contextmanager
    def model_session(model_id: str) -> Iterator[_Session]:
        assert model_id == GRANITE
        yield session

    result = execute_production_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=ProductionTrainingDependencies(
            model_session=model_session,
            pre_item_boundary=lambda: None,
            write_tensors=lambda path, arrays: tensors.__setitem__(
                path.as_posix(), {name: value.copy() for name, value in arrays.items()}
            ),
            read_tensors=lambda path: tensors[path.as_posix()],
        ),
    )

    assert result.completed_runs == 24
    assert [seed for task, seed in session.training_calls if task == "ECQA"] == list(
        range(2101, 2117)
    )
    assert [seed for task, seed in session.training_calls if task == "MATH-500"] == list(
        range(2101, 2109)
    )


def test_confirmation_training_expands_both_cells_to_sixteen_seeds(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore
    from promptcontrollab.prompt_control_production_training import (
        ProductionTrainingDependencies,
        execute_production_confirmation_training_worker,
        execute_production_training_worker,
    )

    root = (tmp_path / "worker").resolve()
    _initialize_p0(root)
    session = _Session()
    tensors: dict[str, dict[str, np.ndarray[Any, Any]]] = {}

    @contextmanager
    def model_session(model_id: str) -> Iterator[_Session]:
        assert model_id == GRANITE
        yield session

    dependencies = ProductionTrainingDependencies(
        model_session=model_session,
        pre_item_boundary=lambda: None,
        write_tensors=lambda path, arrays: tensors.__setitem__(
            path.as_posix(), {name: value.copy() for name, value in arrays.items()}
        ),
        read_tensors=lambda path: tensors[path.as_posix()],
    )
    execute_production_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=dependencies,
    )
    store = ProductionEvidenceStore.open(root)
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="first_stage_repair_complete_confirmation_not_decided",
        phase="REPAIR_COMPLETE",
    )

    first = execute_production_confirmation_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=dependencies,
    )
    second = execute_production_confirmation_training_worker(
        _spec(root),
        model_id=GRANITE,
        evidence_dir=root,
        dependencies=dependencies,
    )

    assert first == second
    assert first.completed_runs == 32
    assert first.expanded_cells == ("ECQA", "MATH-500")
    assert len(session.training_calls) == 32
    assert store.read_status()["phase"] == "CONFIRMATION_TRAINING_COMPLETE"
