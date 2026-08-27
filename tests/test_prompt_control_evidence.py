from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


def _protocol() -> dict[str, object]:
    return {
        "schema": "prompt_control_lab.prompt_control_experiment.v2",
        "experiment_id": "pcl-three-model-pilot",
        "execution_mode": "pilot_training",
    }


def test_internal_evidence_layout_and_atomic_run_publication(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence import (
        PromptControlEvidenceStore,
        RunLifecycleStatus,
    )

    root = tmp_path / "evidence"
    store = PromptControlEvidenceStore(root)
    store.initialize(_protocol())

    assert json.loads((root / "protocol.json").read_text(encoding="utf-8")) == _protocol()
    assert (root / "records.jsonl").read_text(encoding="utf-8") == ""
    assert (root / "tensor_shards").is_dir()
    assert (root / "runs").is_dir()
    assert (root / "pilot_status.json").is_file()

    store.queue_run("vendor/model", "ECQA", 7)
    handle = store.begin_run("vendor/model", "ECQA", 7)
    assert handle.staging_dir.is_dir()
    assert not handle.final_dir.exists()
    store.write_run_json(handle, "metrics.json", {"loss": 0.25})

    published = store.complete_run(handle)

    assert published == handle.final_dir
    assert json.loads((published / "metrics.json").read_text(encoding="utf-8")) == {
        "loss": 0.25
    }
    assert not handle.staging_dir.exists()
    run = store.get_run("vendor/model", "ECQA", 7)
    assert run.lifecycle_status is RunLifecycleStatus.COMPLETE
    status = store.read_pilot_status()
    assert status["scientific_status"] == "INCONCLUSIVE"
    assert status["lifecycle_status"] == "COMPLETE"


def test_recovery_is_idempotent_and_marks_interrupted_run_preempted(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence import (
        PromptControlEvidenceStore,
        RunLifecycleStatus,
    )

    root = tmp_path / "evidence"
    store = PromptControlEvidenceStore(root)
    store.initialize(_protocol())
    handle = store.begin_run("model-a", "MATH-500", 3)
    store.write_run_json(handle, "partial.json", {"step": 11})

    reopened = PromptControlEvidenceStore.open(root)
    first = reopened.recover()
    second = reopened.recover()

    assert first == second
    recovered = reopened.get_run("model-a", "MATH-500", 3)
    assert recovered.lifecycle_status is RunLifecycleStatus.PREEMPTED
    assert handle.staging_dir.is_dir()
    resumed = reopened.begin_run("model-a", "MATH-500", 3)
    assert resumed.staging_dir == handle.staging_dir
    assert json.loads((resumed.staging_dir / "partial.json").read_text(encoding="utf-8")) == {
        "step": 11
    }
    reopened.complete_run(resumed)
    assert reopened.complete_run(resumed) == resumed.final_dir


def test_records_tensor_shards_and_scientific_status_are_separate(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore

    root = tmp_path / "evidence"
    store = PromptControlEvidenceStore(root)
    store.initialize(_protocol())
    store.append_record({"item_id": "ecqa-1", "score": 1.0})
    shard = store.write_tensor_shard("ecqa-state", state=np.asarray([[1.0, 2.0]]))

    assert json.loads((root / "records.jsonl").read_text(encoding="utf-8")) == {
        "item_id": "ecqa-1",
        "score": 1.0,
    }
    with np.load(shard) as arrays:
        assert arrays["state"].tolist() == [[1.0, 2.0]]

    store.begin_run("model-a", "ECQA", 0)
    store.fail_run("model-a", "ECQA", 0, reason="local test failure")
    status = store.read_pilot_status()
    assert status["lifecycle_status"] == "FAILED"
    assert status["scientific_status"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="SUPPORTED_WITHIN_SCOPE"):
        store.set_scientific_status("SUPPORTED_WITHIN_SCOPE", reason="pilot is enough")


def test_submission_export_does_not_copy_internal_evidence(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore
    from promptcontrollab.prompt_control_reporting import write_prompt_control_outputs

    internal = tmp_path / "internal"
    PromptControlEvidenceStore(internal).initialize(_protocol())
    documents = {
        name: {"status": "INCONCLUSIVE", "reason": "Pilot evidence is not confirmatory."}
        for name in (
            "theory_certificate",
            "effect_decomposition",
            "stability_transfer",
            "routing_factorial",
            "claim_check",
        )
    }

    submission = tmp_path / "submission"
    written = write_prompt_control_outputs(submission, documents)

    assert {path.name for path in written} == {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }
    assert not ({"protocol.json", "records.jsonl", "pilot_status.json"} & {
        path.name for path in submission.iterdir()
    })


def test_model_scoped_store_rejects_records_and_runs_for_other_models(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore

    assigned = "ibm-granite/granite-4.1-8b"
    store = PromptControlEvidenceStore(tmp_path / "granite", assigned_model_id=assigned)
    store.initialize(_protocol())

    store.append_record(
        {
            "model_id": assigned,
            "task_id": "runtime",
            "seed": 0,
            "event": "RUNTIME_METADATA",
            "payload": {},
            "execution_attempt": 1,
        }
    )
    store.queue_run(assigned, "ECQA", 1101)

    with pytest.raises(ValueError, match="assigned model"):
        store.append_record(
            {
                "model_id": "Qwen/Qwen3.5-9B",
                "task_id": "runtime",
                "seed": 0,
                "event": "RUNTIME_METADATA",
                "payload": {},
                "execution_attempt": 1,
            }
        )
    with pytest.raises(ValueError, match="assigned model"):
        store.queue_run("Qwen/Qwen3.5-9B", "ECQA", 1101)

    PromptControlEvidenceStore.open(
        tmp_path / "granite", assigned_model_id=assigned
    ).validate_model_scope()


def test_model_scoped_store_detects_preexisting_wrong_model_record(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore

    assigned = "ibm-granite/granite-4.1-8b"
    root = tmp_path / "granite"
    store = PromptControlEvidenceStore(root, assigned_model_id=assigned)
    store.initialize(_protocol())
    (root / "records.jsonl").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3.5-9B",
                "task_id": "runtime",
                "seed": 0,
                "event": "MODEL_UNAVAILABLE",
                "payload": {},
                "execution_attempt": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="assigned model"):
        PromptControlEvidenceStore.open(
            root, assigned_model_id=assigned
        ).validate_model_scope()
