"""Deterministic, fail-closed publication of model-scoped Pilot evidence."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, cast
from urllib.parse import quote

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_evidence import (
    PromptControlEvidenceStore,
    RunLifecycleStatus,
    RunState,
    evidence_writer_lock_path,
)
from promptcontrollab.prompt_control_hf import model_slug
from promptcontrollab.prompt_control_pilot_runtime import ExclusiveFileLock

_STATUS_SCHEMA = "prompt_control_lab.prompt_control_pilot_status.v1"
_HISTORICAL_MODEL = "ibm-granite/granite-4.1-8b"
_ATTEMPT_RECORD_KINDS = frozenset(
    {"RUNTIME_METADATA", "CAPABILITY_MISSING", "MODEL_UNAVAILABLE"}
)
_TENSOR_REFERENCE_KEYS = frozenset(
    {
        "tensor_ref",
        "tensor_reference",
        "tensor_path",
        "tensor_shard",
        "tensor_refs",
        "tensor_references",
        "tensor_paths",
        "tensor_shards",
    }
)
_PUBLIC_OUTPUT_NAMES = frozenset(
    {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }
)
_CANONICAL_ROOT_NAMES = frozenset(
    {
        "protocol.json",
        "records.jsonl",
        "tensor_shards",
        "runs",
        "pilot_status.json",
        "runtime_budget.json",
        ".runtime_budget.json.lock",
    }
)


def merge_worker_shards(
    canonical_evidence_root: Path,
    worker_root: Path,
    model_shards: Mapping[str, Path | str],
    expected_protocol: Mapping[str, object],
) -> JsonDict:
    """Validate and atomically publish three disjoint model evidence shards.

    The existing canonical tree is a read-only source until a fully built sibling
    tree has passed the same structural checks as every worker shard.
    """

    canonical_root = Path(canonical_evidence_root)
    workers = Path(worker_root)
    protocol = _json_object(expected_protocol)
    resolved_shards = _validate_declared_shards(
        canonical_root, workers, model_shards, protocol
    )
    lock_path = evidence_writer_lock_path(canonical_root)
    with ExclusiveFileLock(lock_path):
        return _merge_locked(canonical_root, resolved_shards, protocol)


def _merge_locked(
    canonical_root: Path,
    shards: Mapping[str, Path],
    protocol: JsonDict,
) -> JsonDict:
    declared_models = frozenset(shards)
    sources: list[tuple[str, Path, str | None, PromptControlEvidenceStore]] = []
    if canonical_root.exists():
        _validate_source_root(canonical_root, canonical=True)
        canonical_store = PromptControlEvidenceStore.open(canonical_root)
        _validate_protocol(canonical_store.protocol_path, protocol, model_id=None)
        sources.append(("canonical", canonical_root, None, canonical_store))
    for model_id, shard in sorted(shards.items()):
        _validate_source_root(shard, canonical=False)
        store = PromptControlEvidenceStore.open(shard, assigned_model_id=model_id)
        _validate_protocol(store.protocol_path, protocol, model_id=model_id)
        sources.append((f"worker:{model_id}", shard, model_id, store))

    source_status_entries = [
        (assigned_model, store.read_pilot_status())
        for _, _, assigned_model, store in sources
    ]
    source_statuses = [status for _, status in source_status_entries]
    worker_statuses = [
        status
        for assigned_model, status in source_status_entries
        if assigned_model is not None
    ]
    terminal_worker_models = frozenset(
        assigned_model
        for assigned_model, status in source_status_entries
        if assigned_model is not None
        and status.get("lifecycle_status") == RunLifecycleStatus.COMPLETE.value
    )
    _validate_source_statuses(source_statuses)
    tensor_maps, tensors = _collect_tensors(sources, declared_models)
    records = _merge_records(sources, declared_models, tensor_maps)
    states, run_sources = _merge_run_states(
        sources,
        declared_models,
        terminal_worker_models=terminal_worker_models,
    )
    scientific_status = _aggregate_scientific_status(source_statuses)
    all_workers_terminal = bool(worker_statuses) and all(
        status.get("lifecycle_status") == RunLifecycleStatus.COMPLETE.value
        for status in worker_statuses
    )
    lifecycle_status = (
        RunLifecycleStatus.COMPLETE.value
        if all_workers_terminal
        else _aggregate_lifecycle(states)
    )
    status_counts = Counter(str(status["scientific_status"]) for status in worker_statuses)
    summary: JsonDict = {
        "record_count": len(records),
        "tensor_shard_count": len(tensors),
        "run_count": len(states),
        "lifecycle_status": lifecycle_status,
        "scientific_status": scientific_status,
        "source_status_counts": {
            key: status_counts[key] for key in sorted(status_counts)
        },
    }

    canonical_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            dir=canonical_root.parent,
            prefix=f".{canonical_root.name}.merge-staging-",
        )
    )
    try:
        _build_staging_tree(
            staging,
            protocol=protocol,
            records=records,
            states=states,
            run_sources=run_sources,
            tensors=tensors,
            lifecycle_status=lifecycle_status,
            scientific_status=scientific_status,
            canonical_source=canonical_root if canonical_root.exists() else None,
        )
        _validate_built_tree(staging, protocol, declared_models)
        _fsync_tree(staging)
        _publish_directory(staging, canonical_root)
    finally:
        if staging.exists():
            _remove_temporary_tree(staging, canonical_root.parent)
    return summary


def _validate_declared_shards(
    canonical_root: Path,
    worker_root: Path,
    model_shards: Mapping[str, Path | str],
    protocol: JsonDict,
) -> dict[str, Path]:
    if len(model_shards) != 3:
        raise ValueError("exactly three disjoint model shards are required")
    if worker_root.is_symlink():
        raise ValueError("worker root must not be a symlink")
    try:
        resolved_worker_root = worker_root.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ValueError("worker root must be an existing directory") from exc
    if not resolved_worker_root.is_dir():
        raise ValueError("worker root must be an existing directory")
    canonical_resolved = canonical_root.resolve(strict=False)
    if canonical_resolved == resolved_worker_root or _is_relative_to(
        canonical_resolved, resolved_worker_root
    ):
        raise ValueError("canonical evidence root must be disjoint from worker root")

    declared = _declared_protocol_models(protocol)
    if declared and frozenset(model_shards) != declared:
        raise ValueError("declared model-to-shard mapping does not match the protocol")
    resolved: dict[str, Path] = {}
    seen: set[Path] = set()
    for model_id, raw_path in model_shards.items():
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model shard keys must be non-empty model identifiers")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = resolved_worker_root / candidate
        if candidate.is_symlink():
            raise ValueError("model shard must not be a symlink")
        try:
            shard = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise ValueError(f"model shard is missing for {model_id}") from exc
        if not shard.is_dir() or not _is_relative_to(shard, resolved_worker_root):
            raise ValueError("model shard must stay inside the declared worker root")
        if shard in seen:
            raise ValueError("model shards must be disjoint")
        seen.add(shard)
        resolved[model_id] = shard
    return resolved


def _declared_protocol_models(protocol: Mapping[str, object]) -> frozenset[str]:
    panel = protocol.get("model_panel")
    if isinstance(panel, Sequence) and not isinstance(panel, (str, bytes)):
        model_ids: set[str] = set()
        for entry in panel:
            if not isinstance(entry, Mapping):
                raise ValueError("protocol model_panel entries must be objects")
            model_id = entry.get("official_model_id")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("protocol model_panel entry lacks official_model_id")
            model_ids.add(model_id)
        return frozenset(model_ids)
    groups = protocol.get("groups")
    if isinstance(groups, Mapping):
        models = groups.get("models")
        if isinstance(models, Mapping) and isinstance(models.get("ids"), str):
            return frozenset(
                value.strip() for value in str(models["ids"]).split(",") if value.strip()
            )
    return frozenset()


def _validate_source_root(root: Path, *, canonical: bool) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("evidence source must be a real directory, not a symlink")
    _reject_symlinks(root)
    names = {path.name for path in root.iterdir()}
    required = {
        "protocol.json",
        "records.jsonl",
        "tensor_shards",
        "runs",
        "pilot_status.json",
    }
    if not required.issubset(names):
        raise ValueError("evidence source layout is incomplete")
    if canonical:
        unexpected = names - _CANONICAL_ROOT_NAMES
        if unexpected:
            raise ValueError("canonical evidence contains unexpected root entries")
    else:
        unexpected = names - (required | {"runtime_budget.json"})
        if unexpected:
            raise ValueError("worker evidence contains unexpected root entries")
    if names & _PUBLIC_OUTPUT_NAMES:
        raise ValueError("scientific public outputs cannot be evidence merge inputs")


def _reject_symlinks(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("evidence source contains a symlink")


def _validate_protocol(path: Path, expected: JsonDict, *, model_id: str | None) -> None:
    raw = _read_json_object(path)
    worker_scope = raw.pop("worker_scope", None)
    if model_id is None:
        if worker_scope is not None:
            raise ValueError("canonical protocol must not contain worker scope")
        if not _canonical_protocol_matches(raw, expected):
            raise ValueError("evidence protocol does not match the expected protocol")
        return
    if raw != expected:
        raise ValueError("evidence protocol does not match the expected protocol")
    expected_scope = {
        "model_id": model_id,
        "evidence_scope": "model_only",
        "deferred_outputs": True,
    }
    if worker_scope != expected_scope:
        raise ValueError("worker protocol scope does not match its assigned model")


def _canonical_protocol_matches(actual: JsonDict, expected: JsonDict) -> bool:
    if actual == expected:
        return True
    legacy = _json_object(expected)
    groups = legacy.get("groups")
    if not isinstance(groups, dict):
        return False
    runtime = groups.get("runtime")
    if not isinstance(runtime, dict) or "gpu_sharing" not in runtime:
        return False
    del runtime["gpu_sharing"]
    return actual == legacy


def _validate_source_statuses(statuses: Sequence[Mapping[str, object]]) -> None:
    for status in statuses:
        scientific = status.get("scientific_status")
        if scientific not in {
            "INVALID",
            "DESCRIPTIVE_ONLY",
            "INCONCLUSIVE",
            "FALSIFIED",
        }:
            raise ValueError("Pilot evidence contains an unsupported scientific status")
        lifecycle = status.get("lifecycle_status")
        if lifecycle not in {item.value for item in RunLifecycleStatus}:
            raise ValueError("Pilot evidence contains an invalid lifecycle status")


def _merge_records(
    sources: Sequence[tuple[str, Path, str | None, PromptControlEvidenceStore]],
    declared_models: frozenset[str],
    tensor_maps: Mapping[str, Mapping[str, str]],
) -> list[JsonDict]:
    by_key: dict[tuple[str, str, str, int, str, int, str], JsonDict] = {}
    serialized: dict[tuple[str, str, str, int, str, int, str], str] = {}
    worker_scientific_sources: dict[tuple[str, str, str, int, str], str] = {}
    canonical_science: dict[tuple[str, str, str, int, str], set[str]] = {}
    worker_science: dict[tuple[str, str, str, int, str], set[str]] = {}
    for source_name, _, assigned_model, store in sources:
        for raw_record in store.read_records():
            record = _normalize_record(
                raw_record,
                assigned_model=assigned_model,
                is_canonical=assigned_model is None,
                declared_models=declared_models,
            )
            record = _rewrite_tensor_references(record, tensor_maps[source_name])
            key = _record_sort_key(record)
            text = _canonical_record(record)
            existing = serialized.get(key)
            if existing is not None:
                if existing != text:
                    if key[5] >= 0:
                        raise ValueError("conflicting record in the same execution attempt")
                    raise ValueError("conflicting scientific record identity")
                continue
            by_key[key] = record
            serialized[key] = text
            if key[5] < 0:
                identity = key[:5]
                if assigned_model is None:
                    canonical_science.setdefault(identity, set()).add(text)
                else:
                    previous_source = worker_scientific_sources.get(identity)
                    if previous_source is not None and previous_source != source_name:
                        raise ValueError(
                            "overlapping scientific run identity across worker shards"
                        )
                    worker_scientific_sources[identity] = source_name
                    worker_science.setdefault(identity, set()).add(text)
    for identity in canonical_science.keys() & worker_science.keys():
        if canonical_science[identity] != worker_science[identity]:
            raise ValueError("overlapping scientific run identity conflicts with canonical input")
    return [by_key[key] for key in sorted(by_key)]


def _normalize_record(
    raw: Mapping[str, object],
    *,
    assigned_model: str | None,
    is_canonical: bool,
    declared_models: frozenset[str],
) -> JsonDict:
    record = _json_object(raw)
    model_id = _coordinate(record, "model_id", required=True)
    if not isinstance(model_id, str) or model_id not in declared_models:
        raise ValueError("evidence record model is not declared by the protocol")
    if assigned_model is not None and model_id != assigned_model:
        raise ValueError("Worker evidence record does not match the assigned model")
    task = _coordinate(record, "task_id", required=True)
    if not isinstance(task, str) or not task.strip():
        raise ValueError("evidence record task_id must be non-empty")
    seed = _coordinate(record, "seed", required=True)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("evidence record seed must be a non-negative integer")
    kind = _record_kind(record)
    attempt = record.get("execution_attempt")
    if kind in _ATTEMPT_RECORD_KINDS:
        if attempt is None:
            if is_canonical and model_id == _HISTORICAL_MODEL:
                record["execution_attempt"] = 0
                attempt = 0
            elif assigned_model is not None:
                raise ValueError("shared runtime and availability records require attempt 1")
            else:
                raise ValueError("historical attempt migration is limited to Granite")
        if isinstance(attempt, bool) or attempt not in {0, 1}:
            raise ValueError("execution_attempt must be 0 or 1")
        if assigned_model is not None and attempt != 1:
            raise ValueError("shared runtime and availability records require attempt 1")
    elif attempt is not None:
        raise ValueError("scientific records must not carry an execution attempt")
    return record


def _coordinate(record: Mapping[str, object], name: str, *, required: bool) -> object:
    direct = record.get(name)
    nested: object = None
    ids = record.get("ids")
    if isinstance(ids, Mapping):
        nested = ids.get(name)
    if direct is not None and nested is not None and direct != nested:
        raise ValueError(f"evidence record has conflicting {name} coordinates")
    value = direct if direct is not None else nested
    if required and value is None:
        raise ValueError(f"evidence record is missing {name}")
    return value


def _record_kind(record: Mapping[str, object]) -> str:
    raw_kind = record.get("record_kind")
    raw_event = record.get("event")
    if raw_kind is None:
        raw_kind = raw_event
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise ValueError("evidence record requires record_kind or event")
    return raw_kind.strip()


def _record_sort_key(
    record: Mapping[str, object],
) -> tuple[str, str, str, int, str, int, str]:
    model_id = cast(str, _coordinate(record, "model_id", required=True))
    task_id = cast(str, _coordinate(record, "task_id", required=True))
    seed = cast(int, _coordinate(record, "seed", required=True))
    run_id = _optional_coordinate(record, "run_id")
    if not run_id:
        payload = record.get("payload")
        if isinstance(payload, Mapping):
            pair = payload.get("pair")
            if (
                isinstance(pair, Sequence)
                and not isinstance(pair, (str, bytes))
                and all(isinstance(item, int) and not isinstance(item, bool) for item in pair)
            ):
                run_id = "pair-" + "-".join(str(item) for item in pair)
    intervention = _optional_coordinate(record, "intervention_id")
    raw_attempt = record.get("execution_attempt", -1)
    attempt = cast(int, raw_attempt)
    return (
        model_id,
        task_id,
        run_id,
        seed,
        intervention,
        attempt,
        _record_kind(record),
    )


def _optional_coordinate(record: Mapping[str, object], name: str) -> str:
    value = _coordinate(record, name, required=False)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"evidence record {name} must be a string")
    return value


def _canonical_record(record: Mapping[str, object]) -> str:
    return json.dumps(
        dict(record),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _collect_tensors(
    sources: Sequence[tuple[str, Path, str | None, PromptControlEvidenceStore]],
    declared_models: frozenset[str],
) -> tuple[dict[str, dict[str, str]], dict[str, Path]]:
    target_sources: dict[str, Path] = {}
    source_maps: dict[str, dict[str, str]] = {}
    model_segments = {_model_segment(model_id): model_id for model_id in declared_models}
    for source_name, root, assigned_model, store in sources:
        mapping: dict[str, str] = {}
        for path in sorted(store.tensor_shards_dir.rglob("*")):
            if path.is_dir():
                continue
            if path.is_symlink():
                raise ValueError("tensor shard must not be a symlink")
            if path.suffix != ".npz" or not path.is_file():
                raise ValueError("tensor_shards may contain only regular NPZ files")
            _validate_npz(path)
            relative = path.relative_to(root).as_posix()
            shard_relative = path.relative_to(store.tensor_shards_dir)
            if assigned_model is not None:
                if len(shard_relative.parts) != 1:
                    raise ValueError("worker tensor shards must use one safe filename")
                target = (
                    PurePosixPath("tensor_shards")
                    / _model_segment(assigned_model)
                    / shard_relative.name
                ).as_posix()
            else:
                if len(shard_relative.parts) == 1:
                    target = (
                        PurePosixPath("tensor_shards")
                        / _model_segment(_HISTORICAL_MODEL)
                        / shard_relative.name
                    ).as_posix()
                elif shard_relative.parts[0] in model_segments:
                    target = (PurePosixPath("tensor_shards") / shard_relative).as_posix()
                else:
                    raise ValueError("canonical tensor shard has no stable model scope")
            existing = target_sources.get(target)
            if existing is not None and existing.read_bytes() != path.read_bytes():
                raise ValueError("conflicting tensor shards target the same semantic path")
            target_sources[target] = path
            mapping[relative] = target
            mapping[shard_relative.as_posix()] = target
        source_maps[source_name] = mapping
    return source_maps, dict(sorted(target_sources.items()))


def _validate_npz(path: Path) -> None:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - research dependencies provide NumPy
        raise RuntimeError("NumPy is required to validate tensor shards") from exc
    try:
        with np.load(path, allow_pickle=False) as arrays:
            if not arrays.files:
                raise ValueError("tensor shard must contain at least one array")
            for name in arrays.files:
                value = arrays[name]
                if value.dtype.hasobject:
                    raise ValueError("tensor shard must not contain object arrays")
                if np.issubdtype(value.dtype, np.number) and not bool(
                    np.all(np.isfinite(value))
                ):
                    raise ValueError("tensor shard contains non-finite values")
    except (OSError, ValueError, TypeError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("tensor shard"):
            raise
        raise ValueError("tensor shard is not a readable NPZ archive") from exc


def _rewrite_tensor_references(
    record: JsonDict, source_map: Mapping[str, str]
) -> JsonDict:
    def rewrite(value: object, *, reference: bool = False) -> object:
        if reference:
            if isinstance(value, str):
                normalized = _normalize_tensor_reference(value)
                target = source_map.get(normalized)
                if target is None:
                    raise ValueError("tensor reference does not name a validated tensor shard")
                return target
            if isinstance(value, list):
                return [rewrite(item, reference=True) for item in value]
            raise ValueError("tensor reference must be a string or list of strings")
        if isinstance(value, dict):
            return {
                str(key): rewrite(
                    item,
                    reference=str(key).strip().lower() in _TENSOR_REFERENCE_KEYS,
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        return value

    rewritten = rewrite(dict(record))
    if not isinstance(rewritten, dict):  # pragma: no cover - input is always an object
        raise ValueError("evidence record must remain an object")
    return _json_object(cast(Mapping[str, object], rewritten))


def _normalize_tensor_reference(value: str) -> str:
    if not value.strip() or "\\" in value:
        raise ValueError("tensor reference must be a non-empty POSIX relative path")
    if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ValueError("tensor reference must stay inside tensor_shards")
    path = PurePosixPath(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("tensor reference contains path traversal")
    if path.suffix != ".npz":
        raise ValueError("tensor reference must name an NPZ file")
    if path.parts[0] != "tensor_shards":
        path = PurePosixPath("tensor_shards") / path
    return path.as_posix()


def _merge_run_states(
    sources: Sequence[tuple[str, Path, str | None, PromptControlEvidenceStore]],
    declared_models: frozenset[str],
    *,
    terminal_worker_models: frozenset[str],
) -> tuple[list[RunState], dict[str, Path]]:
    states: dict[tuple[str, str, int], RunState] = {}
    run_sources: dict[str, Path] = {}
    worker_sources: dict[tuple[str, str, int], str] = {}
    for source_name, root, assigned_model, store in sources:
        for state in store.run_states():
            if state.model_id not in declared_models:
                raise ValueError("run state model is not declared by the protocol")
            if assigned_model is not None and state.model_id != assigned_model:
                raise ValueError("Worker evidence run does not match the assigned model")
            if (
                assigned_model is None
                and state.model_id in terminal_worker_models
                and state.lifecycle_status is not RunLifecycleStatus.COMPLETE
            ):
                # The canonical tree may contain the initial queue blueprint. Once a
                # model-scoped worker is terminal, its shard is authoritative for all
                # unfinished runs while completed historical artifacts remain valid.
                continue
            identity = (state.model_id, state.task_id, state.seed)
            if assigned_model is not None:
                previous_source = worker_sources.get(identity)
                if previous_source is not None and previous_source != source_name:
                    raise ValueError(
                        "overlapping scientific run identity across worker shards"
                    )
                worker_sources[identity] = source_name
            target_relative = _semantic_run_path(*identity)
            normalized = replace(state, relative_path=target_relative)
            previous = states.get(identity)
            if previous is not None and previous != normalized:
                raise ValueError("conflicting run state for one scientific run identity")
            states[identity] = normalized
            source_final = _validated_run_source(root, state)
            if source_final is not None:
                previous_path = run_sources.get(target_relative)
                if previous_path is not None and not _trees_equal(previous_path, source_final):
                    raise ValueError("conflicting run artifacts for one scientific run identity")
                run_sources[target_relative] = source_final
    return [states[key] for key in sorted(states)], run_sources


def _validated_run_source(root: Path, state: RunState) -> Path | None:
    relative = PurePosixPath(state.relative_path)
    if (
        "\\" in state.relative_path
        or PureWindowsPath(state.relative_path).is_absolute()
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError("run relative_path contains path traversal")
    if relative.as_posix() != _semantic_run_path(
        state.model_id, state.task_id, state.seed
    ):
        raise ValueError("run relative_path does not match its scientific identity")
    source = root.joinpath(*relative.parts)
    if source.is_symlink():
        raise ValueError("run artifact path must not be a symlink")
    if source.exists():
        if not source.is_dir() or not _is_relative_to(
            source.resolve(strict=True), (root / "runs").resolve(strict=True)
        ):
            raise ValueError("run artifact path escapes the evidence root")
        _reject_symlinks(source)
        if state.lifecycle_status is not RunLifecycleStatus.COMPLETE:
            raise ValueError("only COMPLETE runs may have a published run directory")
        return source
    if state.lifecycle_status is RunLifecycleStatus.COMPLETE:
        raise ValueError("COMPLETE run is missing its published artifacts")
    return None


def _semantic_run_path(model_id: str, task_id: str, seed: int) -> str:
    return (
        PurePosixPath("runs")
        / quote(model_id, safe="-_.")
        / quote(task_id, safe="-_.")
        / str(seed)
    ).as_posix()


def _trees_equal(left: Path, right: Path) -> bool:
    left_files = {
        path.relative_to(left).as_posix(): path.read_bytes()
        for path in left.rglob("*")
        if path.is_file()
    }
    right_files = {
        path.relative_to(right).as_posix(): path.read_bytes()
        for path in right.rglob("*")
        if path.is_file()
    }
    return left_files == right_files


def _aggregate_lifecycle(states: Sequence[RunState]) -> str:
    if not states:
        return RunLifecycleStatus.QUEUED.value
    values = {state.lifecycle_status for state in states}
    if values == {RunLifecycleStatus.COMPLETE}:
        return RunLifecycleStatus.COMPLETE.value
    for status in (
        RunLifecycleStatus.RUNNING,
        RunLifecycleStatus.FAILED,
        RunLifecycleStatus.PREEMPTED,
    ):
        if status in values:
            return status.value
    return RunLifecycleStatus.QUEUED.value


def _aggregate_scientific_status(statuses: Sequence[Mapping[str, object]]) -> str:
    values = {str(status["scientific_status"]) for status in statuses}
    if "INVALID" in values:
        return "INVALID"
    if "FALSIFIED" in values:
        return "FALSIFIED"
    return "INCONCLUSIVE"


def _build_staging_tree(
    staging: Path,
    *,
    protocol: JsonDict,
    records: Sequence[JsonDict],
    states: Sequence[RunState],
    run_sources: Mapping[str, Path],
    tensors: Mapping[str, Path],
    lifecycle_status: str,
    scientific_status: str,
    canonical_source: Path | None,
) -> None:
    (staging / "tensor_shards").mkdir(parents=True)
    (staging / "runs").mkdir()
    _write_json(staging / "protocol.json", protocol)
    _write_records(staging / "records.jsonl", records)
    for target, source in sorted(tensors.items()):
        destination = staging.joinpath(*PurePosixPath(target).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    for relative, source in sorted(run_sources.items()):
        destination = staging.joinpath(*PurePosixPath(relative).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
    status: JsonDict = {
        "schema": _STATUS_SCHEMA,
        "lifecycle_status": lifecycle_status,
        "scientific_status": scientific_status,
        "scientific_reason": (
            "Merged Pilot evidence contains an invalid numerical or intervention bundle."
            if scientific_status == "INVALID"
            else (
                "Merged Pilot evidence falsified at least one declared Pilot gate."
                if scientific_status == "FALSIFIED"
                else "Merged Pilot evidence is non-production and remains INCONCLUSIVE."
            )
        ),
        "runs": [_run_state_dict(state) for state in states],
    }
    _write_json(staging / "pilot_status.json", status)
    if canonical_source is not None:
        budget = canonical_source / "runtime_budget.json"
        if budget.exists():
            if budget.is_symlink() or not budget.is_file():
                raise ValueError("runtime budget must be a regular file")
            _read_json_object(budget)
            shutil.copyfile(budget, staging / "runtime_budget.json")


def _run_state_dict(state: RunState) -> JsonDict:
    return {
        "model_id": state.model_id,
        "task_id": state.task_id,
        "seed": state.seed,
        "lifecycle_status": state.lifecycle_status.value,
        "relative_path": state.relative_path,
        "reason": state.reason,
    }


def _validate_built_tree(
    root: Path, protocol: JsonDict, declared_models: frozenset[str]
) -> None:
    _validate_source_root(root, canonical=True)
    store = PromptControlEvidenceStore.open(root)
    _validate_protocol(store.protocol_path, protocol, model_id=None)
    for record in store.read_records():
        _normalize_record(
            record,
            assigned_model=None,
            is_canonical=True,
            declared_models=declared_models,
        )
        _rewrite_tensor_references(
            record,
            {
                path.relative_to(root).as_posix(): path.relative_to(root).as_posix()
                for path in (root / "tensor_shards").rglob("*.npz")
            },
        )
    for path in (root / "tensor_shards").rglob("*.npz"):
        _validate_npz(path)
    for state in store.run_states():
        _validated_run_source(root, state)


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    serialized = (
        json.dumps(
            dict(value),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        + "\n"
    )
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())


def _write_records(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(_canonical_record(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            try:
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
            except OSError:
                # Windows may reject directory-style durability operations for
                # individual copied files; files written here were already
                # flushed before this final best-effort tree barrier.
                pass
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        _fsync_directory(directory)
    _fsync_directory(root)


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _publish_directory(staging: Path, destination: Path) -> None:
    backup: Path | None = None
    if destination.exists():
        backup = Path(
            tempfile.mkdtemp(
                dir=destination.parent,
                prefix=f".{destination.name}.merge-backup-",
            )
        )
        backup.rmdir()
        os.replace(destination, backup)
    try:
        os.replace(staging, destination)
    except BaseException:
        if backup is not None and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise
    else:
        _fsync_directory(destination.parent)
        if backup is not None and backup.exists():
            _remove_temporary_tree(backup, destination.parent)


def _remove_temporary_tree(path: Path, expected_parent: Path) -> None:
    resolved_parent = expected_parent.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    if resolved_path.parent != resolved_parent or not path.name.startswith("."):
        raise RuntimeError("refusing to remove a non-temporary merge tree")
    shutil.rmtree(path)


def _model_segment(model_id: str) -> str:
    try:
        return model_slug(model_id)
    except ValueError:
        return quote(model_id, safe="-_.")


def _read_json_object(path: Path) -> JsonDict:
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON object: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return _json_object(cast(Mapping[str, object], value))


def _json_object(value: Mapping[str, object]) -> JsonDict:
    try:
        serialized = json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
        loaded: Any = json.loads(serialized)
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence JSON must contain only finite serializable values") from exc
    if not isinstance(loaded, dict):  # pragma: no cover - mappings encode as objects
        raise ValueError("expected a JSON object")
    _reject_nonfinite(loaded)
    return cast(JsonDict, loaded)


def _reject_nonfinite(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("evidence JSON contains a non-finite value")
    if isinstance(value, dict):
        for item in value.values():
            _reject_nonfinite(item)
    elif isinstance(value, list):
        for item in value:
            _reject_nonfinite(item)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
