from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")


GRANITE = "ibm-granite/granite-4.1-8b"
MINISTRAL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
QWEN = "Qwen/Qwen3.5-9B"


def _protocol() -> dict[str, object]:
    return {
        "schema": "prompt_control_lab.prompt_control_experiment.v2",
        "experiment_id": "pcl-three-model-pilot",
        "model_panel": [
            {"official_model_id": model_id}
            for model_id in (GRANITE, MINISTRAL, QWEN)
        ],
        "groups": {
            "training": {"seeds": "1101, 1102, 1103, 1104"},
            "runtime": {
                "gpu_wait_timeout_seconds": 28800,
                "gpu_sharing": {
                    "mode": "shared_capacity",
                    "admission_window_seconds": 600,
                    "poll_seconds": 60,
                    "minimum_free_memory_mib": 57344,
                    "process_memory_cap_mib": 45056,
                    "reserve_memory_mib": 12288,
                    "maximum_external_growth_mib": 2048,
                    "maximum_median_utilization_percent": 40,
                    "maximum_peak_utilization_percent": 70,
                    "emergency_free_memory_mib": 10240,
                    "external_growth_stop_mib": 8192,
                    "maximum_parallel_models": 3,
                },
            },
        },
    }


def _protocol_before_shared_mode(protocol: dict[str, object]) -> dict[str, object]:
    legacy = deepcopy(protocol)
    groups = legacy["groups"]
    assert isinstance(groups, dict)
    runtime = groups["runtime"]
    assert isinstance(runtime, dict)
    del runtime["gpu_sharing"]
    return legacy


def _worker_protocol(protocol: dict[str, object], model_id: str) -> dict[str, object]:
    return {
        **protocol,
        "worker_scope": {
            "model_id": model_id,
            "evidence_scope": "model_only",
            "deferred_outputs": True,
        },
    }


def _runtime_record(
    model_id: str,
    *,
    attempt: int | None = 1,
    payload: dict[str, object] | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "model_id": model_id,
        "task_id": "runtime",
        "seed": 0,
        "event": "RUNTIME_METADATA",
        "payload": payload or {"dtype": "bfloat16"},
    }
    if attempt is not None:
        record["execution_attempt"] = attempt
    return record


def _science_record(
    model_id: str,
    *,
    task: str = "ECQA",
    run: str = "seed-1101",
    seed: int = 1101,
    intervention: str = "none",
    kind: str = "P0",
    tensor_ref: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "model_id": model_id,
        "task_id": task,
        "run_id": run,
        "seed": seed,
        "intervention_id": intervention,
        "record_kind": kind,
        "payload": {"finite": True},
    }
    if tensor_ref is not None:
        record["tensor_shard"] = tensor_ref
    return record


def _make_store(
    root: Path,
    *,
    protocol: dict[str, object],
    model_id: str | None,
    records: tuple[dict[str, object], ...] = (),
) -> Any:
    from promptcontrollab.prompt_control_evidence import PromptControlEvidenceStore

    store = PromptControlEvidenceStore(root, assigned_model_id=model_id)
    store.initialize(
        _worker_protocol(protocol, model_id) if model_id is not None else protocol
    )
    for record in records:
        store.append_record(record)
    return store


def _three_shards(
    tmp_path: Path,
    *,
    protocol: dict[str, object] | None = None,
) -> tuple[Path, dict[str, Path], dict[str, object]]:
    expected = protocol or _protocol()
    worker_root = tmp_path / "workers"
    mapping: dict[str, Path] = {}
    for slug, model_id in (
        ("granite", GRANITE),
        ("ministral", MINISTRAL),
        ("qwen35", QWEN),
    ):
        shard = worker_root / slug
        _make_store(
            shard,
            protocol=expected,
            model_id=model_id,
            records=(_runtime_record(model_id), _science_record(model_id)),
        )
        mapping[model_id] = shard
    return worker_root, mapping, expected


def _tree_bytes(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_merge_three_shards_migrates_attempts_and_sorts_semantically(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"
    historical = _make_store(
        canonical,
        protocol=protocol,
        model_id=None,
        records=(_runtime_record(GRANITE, attempt=None, payload={"phase": "legacy"}),),
    )
    historical.queue_run(GRANITE, "ECQA", 1101)
    handle = historical.begin_run(GRANITE, "ECQA", 1101)
    historical.write_run_json(handle, "result.json", {"finite": True})
    historical.complete_run(handle)

    summary = merge_worker_shards(canonical, worker_root, mapping, protocol)

    records = [
        json.loads(line)
        for line in (canonical / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    granite_runtime = [
        record
        for record in records
        if record["model_id"] == GRANITE and record.get("event") == "RUNTIME_METADATA"
    ]
    assert {record["execution_attempt"] for record in granite_runtime} == {0, 1}
    semantic = [
        (
            record["model_id"],
            record["task_id"],
            record.get("run_id", ""),
            record["seed"],
            record.get("intervention_id", ""),
            record.get("execution_attempt", -1),
            record.get("record_kind", record.get("event", "")),
        )
        for record in records
    ]
    assert semantic == sorted(semantic)
    assert summary == {
        "record_count": 7,
        "tensor_shard_count": 0,
        "run_count": 1,
        "lifecycle_status": "COMPLETE",
        "scientific_status": "INCONCLUSIVE",
        "source_status_counts": {"INCONCLUSIVE": 3},
    }


def test_merge_accepts_the_internal_runtime_budget_lock_in_canonical_input(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"
    _make_store(canonical, protocol=protocol, model_id=None)
    (canonical / "runtime_budget.json").write_text("{}", encoding="utf-8")
    (canonical / ".runtime_budget.json.lock").write_text("", encoding="utf-8")

    merge_worker_shards(canonical, worker_root, mapping, protocol)

    assert not (canonical / ".runtime_budget.json.lock").exists()


def test_terminal_worker_gates_supersede_canonical_queued_runs(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    protocol = _protocol()
    canonical = tmp_path / "canonical"
    canonical_store = _make_store(
        canonical,
        protocol=protocol,
        model_id=None,
    )
    for model_id in (GRANITE, MINISTRAL, QWEN):
        canonical_store.queue_run(model_id, "ECQA", 1101)

    worker_root = tmp_path / "workers"
    mapping: dict[str, Path] = {}
    for slug, model_id in (
        ("granite", GRANITE),
        ("ministral", MINISTRAL),
        ("qwen35", QWEN),
    ):
        shard = worker_root / slug
        worker = _make_store(shard, protocol=protocol, model_id=model_id)
        worker.set_scientific_status("INVALID", reason="terminal P0 gate")
        worker.complete_terminal_gate_without_runs()
        mapping[model_id] = shard

    summary = merge_worker_shards(canonical, worker_root, mapping, protocol)
    status = json.loads(
        (canonical / "pilot_status.json").read_text(encoding="utf-8")
    )

    assert summary["lifecycle_status"] == "COMPLETE"
    assert summary["run_count"] == 0
    assert status["lifecycle_status"] == "COMPLETE"
    assert status["runs"] == []
    assert not {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }.intersection(path.name for path in canonical.iterdir())


def test_merge_rejects_protocol_mismatch_before_publish(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"
    _make_store(canonical, protocol=protocol, model_id=None)
    before = _tree_bytes(canonical)
    mismatched = mapping[MINISTRAL] / "protocol.json"
    payload = json.loads(mismatched.read_text(encoding="utf-8"))
    payload["experiment_id"] = "different"
    mismatched.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol"):
        merge_worker_shards(canonical, worker_root, mapping, protocol)

    assert _tree_bytes(canonical) == before


def test_merge_accepts_canonical_protocol_missing_only_shared_policy(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"
    _make_store(
        canonical,
        protocol=_protocol_before_shared_mode(protocol),
        model_id=None,
        records=(_runtime_record(GRANITE, attempt=None),),
    )

    merge_worker_shards(canonical, worker_root, mapping, protocol)

    assert json.loads(
        (canonical / "protocol.json").read_text(encoding="utf-8")
    ) == protocol


@pytest.mark.parametrize("change", ("scientific", "runtime", "policy"))
def test_canonical_protocol_migration_rejects_every_other_difference(
    tmp_path: Path, change: str
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    candidate = deepcopy(protocol)
    groups = candidate["groups"]
    assert isinstance(groups, dict)
    runtime = groups["runtime"]
    assert isinstance(runtime, dict)
    if change == "scientific":
        training = groups["training"]
        assert isinstance(training, dict)
        training["seeds"] = "1101"
        del runtime["gpu_sharing"]
    elif change == "runtime":
        runtime["gpu_wait_timeout_seconds"] = 1
        del runtime["gpu_sharing"]
    else:
        sharing = runtime["gpu_sharing"]
        assert isinstance(sharing, dict)
        sharing["process_memory_cap_mib"] = 1
    canonical = tmp_path / "canonical"
    _make_store(canonical, protocol=candidate, model_id=None)

    with pytest.raises(ValueError, match="protocol"):
        merge_worker_shards(canonical, worker_root, mapping, protocol)


def test_merge_rejects_wrong_model_record(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    records_path = mapping[MINISTRAL] / "records.jsonl"
    records_path.write_text(
        json.dumps(_science_record(GRANITE)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="assigned model"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_merge_rejects_non_disjoint_worker_shards(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    mapping[MINISTRAL] = mapping[GRANITE]

    with pytest.raises(ValueError, match="disjoint"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_merge_rejects_conflicting_same_attempt_record(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    records_path = mapping[GRANITE] / "records.jsonl"
    records_path.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                _runtime_record(GRANITE, payload={"dtype": "bfloat16"}),
                _runtime_record(GRANITE, payload={"dtype": "float16"}),
            )
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"conflicting.*attempt"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_merge_deduplicates_only_equal_records_in_same_attempt(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    records_path = mapping[GRANITE] / "records.jsonl"
    record = _runtime_record(GRANITE)
    reversed_record = dict(reversed(tuple(record.items())))
    records_path.write_text(
        json.dumps(record) + "\n" + json.dumps(reversed_record) + "\n",
        encoding="utf-8",
    )

    summary = merge_worker_shards(
        tmp_path / "canonical", worker_root, mapping, protocol
    )

    assert summary["record_count"] == 5


def test_merge_rejects_shared_runtime_without_attempt_one(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    (mapping[QWEN] / "records.jsonl").write_text(
        json.dumps(_runtime_record(QWEN, attempt=None)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="attempt 1"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_merge_validates_and_rewrites_tensor_references(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    granite = mapping[GRANITE]
    np.savez(granite / "tensor_shards" / "state.npz", state=np.asarray([1.0, 2.0]))
    (granite / "records.jsonl").write_text(
        json.dumps(_science_record(GRANITE, tensor_ref="tensor_shards/state.npz")) + "\n",
        encoding="utf-8",
    )

    summary = merge_worker_shards(
        tmp_path / "canonical", worker_root, mapping, protocol
    )

    assert summary["tensor_shard_count"] == 1
    merged = next(
        json.loads(line)
        for line in (tmp_path / "canonical" / "records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if '"model_id":"ibm-granite/granite-4.1-8b"' in line
    )
    assert merged["tensor_shard"] == "tensor_shards/granite/state.npz"
    with np.load(tmp_path / "canonical" / merged["tensor_shard"]) as arrays:
        assert arrays["state"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "reference",
    ("../outside.npz", "tensor_shards/missing.npz", "C:/outside.npz"),
)
def test_merge_rejects_invalid_tensor_reference(
    tmp_path: Path, reference: str
) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    (mapping[GRANITE] / "records.jsonl").write_text(
        json.dumps(_science_record(GRANITE, tensor_ref=reference)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="tensor reference"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_merge_rejects_tensor_symlink_escape(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    outside = tmp_path / "outside.npz"
    np.savez(outside, state=np.asarray([1.0]))
    link = mapping[GRANITE] / "tensor_shards" / "linked.npz"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    (mapping[GRANITE] / "records.jsonl").write_text(
        json.dumps(_science_record(GRANITE, tensor_ref="tensor_shards/linked.npz"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="symlink"):
        merge_worker_shards(tmp_path / "canonical", worker_root, mapping, protocol)


def test_repeated_merge_is_byte_stable(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"

    first_summary = merge_worker_shards(canonical, worker_root, mapping, protocol)
    first = _tree_bytes(canonical)
    second_summary = merge_worker_shards(canonical, worker_root, mapping, protocol)

    assert second_summary == first_summary
    assert _tree_bytes(canonical) == first


def test_conflict_during_remerge_preserves_previous_canonical(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_evidence_merge import merge_worker_shards

    worker_root, mapping, protocol = _three_shards(tmp_path)
    canonical = tmp_path / "canonical"
    merge_worker_shards(canonical, worker_root, mapping, protocol)
    before = _tree_bytes(canonical)
    records_path = mapping[GRANITE] / "records.jsonl"
    records_path.write_text(
        json.dumps(_runtime_record(GRANITE, payload={"changed": True})) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"conflicting.*attempt"):
        merge_worker_shards(canonical, worker_root, mapping, protocol)

    assert _tree_bytes(canonical) == before
