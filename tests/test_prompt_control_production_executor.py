from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from promptcontrollab.prompt_control_hf import GRANITE_MODEL_ID
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionP0Dependencies,
    ProductionP0ItemEvidence,
    ProductionPreemptedError,
    execute_production_p0_worker,
)
from promptcontrollab.prompt_control_runner import load_prompt_control_spec

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "examples/prompt_control_iclr27_minimal_production.yaml"
TASK_IDS = ("ECQA", "MATH-500")


class _FakeP0Session:
    def __init__(self, *, preempt_after: int | None = None) -> None:
        self.calls: list[tuple[str, float, int]] = []
        self.preempt_after = preempt_after

    def item_ids(self, task_id: str) -> tuple[str, ...]:
        return tuple(f"{task_id}:{index:02d}" for index in range(32))

    def evaluate_item(
        self,
        task_id: str,
        scale: float,
        item_index: int,
    ) -> ProductionP0ItemEvidence:
        if self.preempt_after is not None and len(self.calls) >= self.preempt_after:
            raise ProductionPreemptedError("new_external_process")
        self.calls.append((task_id, scale, item_index))
        direct = scale >= 0.005
        propagated = direct and item_index % 2 == 0
        item_id = self.item_ids(task_id)[item_index]
        return ProductionP0ItemEvidence(
            model_id=GRANITE_MODEL_ID,
            task_id=task_id,
            scale=scale,
            item_id=item_id,
            direct_numerical_pass=direct,
            propagated_routing_pass=propagated,
            diagnostic_status="INCONCLUSIVE" if direct else "INVALID",
            internal_record={"source": "fake", "item_index": item_index},
        )


def _dependencies(session: _FakeP0Session) -> ProductionP0Dependencies:
    @contextmanager
    def model_session(_model_id: str) -> Iterator[_FakeP0Session]:
        yield session

    return ProductionP0Dependencies(model_session=model_session)


def test_production_evidence_store_is_closed_idempotent_and_separates_statuses(
    tmp_path: Path,
) -> None:
    root = tmp_path / "evidence"
    store = ProductionEvidenceStore(root)
    store.initialize({"schema": "v3-test", "experiment_id": "example"})

    assert store.protocol_path.is_file()
    assert store.records_path.is_file()
    assert store.tensor_shards_dir.is_dir()
    assert store.runs_dir.is_dir()
    status = store.read_status()
    assert status["lifecycle_status"] == "QUEUED"
    assert status["scientific_status"] == "INCONCLUSIVE"

    coordinate = (GRANITE_MODEL_ID, "ECQA", "p0", "0.005", "item-00")
    store.append_unique_record(coordinate, {"model_id": GRANITE_MODEL_ID, "value": 1})
    store.append_unique_record(coordinate, {"model_id": GRANITE_MODEL_ID, "value": 1})
    assert len(store.read_records()) == 1
    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason="p0_running",
        phase="P0",
    )
    reopened = ProductionEvidenceStore.open(root)
    assert reopened.read_status()["phase"] == "P0"


def test_p0_worker_runs_complete_grid_selects_smallest_common_scale_and_resumes(
    tmp_path: Path,
) -> None:
    spec = load_prompt_control_spec(SPEC_PATH)
    session = _FakeP0Session()
    evidence_dir = tmp_path / "granite"

    result = execute_production_p0_worker(
        spec,
        model_id=GRANITE_MODEL_ID,
        evidence_dir=evidence_dir,
        dependencies=_dependencies(session),
    )

    assert result.lifecycle_status == "COMPLETE"
    assert result.scientific_status == "INCONCLUSIVE"
    assert result.selected_scale == 0.005
    assert result.state_readout_analysis_available is True
    assert result.causal_routing_language_enabled is False
    assert len(session.calls) == 2 * 4 * 32
    store = ProductionEvidenceStore.open(evidence_dir)
    assert len(store.read_records()) == 2 * 4 * 32

    resumed_session = _FakeP0Session()
    resumed = execute_production_p0_worker(
        spec,
        model_id=GRANITE_MODEL_ID,
        evidence_dir=evidence_dir,
        dependencies=_dependencies(resumed_session),
    )
    assert resumed == result
    assert resumed_session.calls == []
    assert len(store.read_records()) == 2 * 4 * 32


def test_p0_worker_preserves_partial_evidence_and_resumes_after_preemption(
    tmp_path: Path,
) -> None:
    spec = load_prompt_control_spec(SPEC_PATH)
    evidence_dir = tmp_path / "granite"
    first_session = _FakeP0Session(preempt_after=5)

    first = execute_production_p0_worker(
        spec,
        model_id=GRANITE_MODEL_ID,
        evidence_dir=evidence_dir,
        dependencies=_dependencies(first_session),
    )

    assert first.lifecycle_status == "PREEMPTED"
    assert first.scientific_status == "INCONCLUSIVE"
    assert len(ProductionEvidenceStore.open(evidence_dir).read_records()) == 5

    resumed_session = _FakeP0Session()
    second = execute_production_p0_worker(
        spec,
        model_id=GRANITE_MODEL_ID,
        evidence_dir=evidence_dir,
        dependencies=_dependencies(resumed_session),
    )
    assert second.lifecycle_status == "COMPLETE"
    assert len(resumed_session.calls) == 2 * 4 * 32 - 5
    assert len(ProductionEvidenceStore.open(evidence_dir).read_records()) == 2 * 4 * 32
