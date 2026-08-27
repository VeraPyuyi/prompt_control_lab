"""Internal, resumable evidence store for prompt-control Pilot runs.

This layer is intentionally separate from the fixed submission exporter.  It
keeps raw records, tensor shards, and per-run artifacts needed for recovery;
none of those paths are accepted by the six-file paper bundle writer.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_schema import DiagnosticStatus


class RunLifecycleStatus(str, Enum):
    """Execution state kept independently from scientific interpretation."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PREEMPTED = "PREEMPTED"
    FAILED = "FAILED"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True, slots=True)
class RunState:
    model_id: str
    task_id: str
    seed: int
    lifecycle_status: RunLifecycleStatus
    relative_path: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RunHandle:
    model_id: str
    task_id: str
    seed: int
    staging_dir: Path
    final_dir: Path


_STATUS_SCHEMA = "prompt_control_lab.prompt_control_pilot_status.v1"
_SAFE_ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_TRANSITIONS = {
    RunLifecycleStatus.QUEUED: {
        RunLifecycleStatus.RUNNING,
        RunLifecycleStatus.FAILED,
    },
    RunLifecycleStatus.RUNNING: {
        RunLifecycleStatus.PREEMPTED,
        RunLifecycleStatus.FAILED,
        RunLifecycleStatus.COMPLETE,
    },
    RunLifecycleStatus.PREEMPTED: {
        RunLifecycleStatus.RUNNING,
        RunLifecycleStatus.FAILED,
    },
    RunLifecycleStatus.FAILED: {RunLifecycleStatus.RUNNING},
    RunLifecycleStatus.COMPLETE: set(),
}


def evidence_writer_lock_path(root: Path) -> Path:
    """Return the one canonical lock path for an evidence root."""

    return root.parent / f".{root.name}.writer.lock"


class PromptControlEvidenceStore:
    """One-writer evidence store with deterministic, idempotent recovery APIs."""

    def __init__(self, root: Path, *, assigned_model_id: str | None = None) -> None:
        if assigned_model_id is not None and not assigned_model_id.strip():
            raise ValueError("assigned_model_id must be non-empty when provided")
        self.root = root
        self.assigned_model_id = assigned_model_id
        self.protocol_path = root / "protocol.json"
        self.records_path = root / "records.jsonl"
        self.tensor_shards_dir = root / "tensor_shards"
        self.runs_dir = root / "runs"
        self.status_path = root / "pilot_status.json"

    @classmethod
    def open(
        cls, root: Path, *, assigned_model_id: str | None = None
    ) -> PromptControlEvidenceStore:
        store = cls(root, assigned_model_id=assigned_model_id)
        required = (
            store.protocol_path,
            store.records_path,
            store.tensor_shards_dir,
            store.runs_dir,
            store.status_path,
        )
        if not all(path.exists() for path in required):
            raise ValueError(f"Incomplete prompt-control evidence store: {root}")
        store.read_pilot_status()
        store.validate_model_scope()
        return store

    def initialize(self, protocol: Mapping[str, object]) -> None:
        """Create the internal layout, or verify an identical existing store."""

        normalized = _json_object(protocol)
        if self.protocol_path.exists():
            existing = _read_json_object(self.protocol_path)
            if existing != normalized:
                raise ValueError("Existing protocol.json does not match the requested protocol")
        self.root.mkdir(parents=True, exist_ok=True)
        self.tensor_shards_dir.mkdir(exist_ok=True)
        self.runs_dir.mkdir(exist_ok=True)
        if not self.protocol_path.exists():
            _atomic_write_json(self.protocol_path, normalized)
        self.records_path.touch(exist_ok=True)
        if not self.status_path.exists():
            _atomic_write_json(
                self.status_path,
                {
                    "schema": _STATUS_SCHEMA,
                    "lifecycle_status": RunLifecycleStatus.QUEUED.value,
                    "scientific_status": DiagnosticStatus.INCONCLUSIVE.value,
                    "scientific_reason": "Pilot evidence has not been interpreted.",
                    "runs": [],
                },
            )
        self.validate_model_scope()

    def append_record(self, record: Mapping[str, object]) -> None:
        """Append one finite JSON object to the one-writer records stream."""

        normalized = _json_object(record)
        self._validate_record_model(normalized)
        payload = json.dumps(normalized, ensure_ascii=False, allow_nan=False)
        with self.records_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def write_tensor_shard(self, name: str, **arrays: object) -> Path:
        """Atomically publish one NumPy tensor shard under ``tensor_shards``."""

        _validate_artifact_name(name)
        if not arrays:
            raise ValueError("A tensor shard must contain at least one named array")
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - exercised without research extra
            raise RuntimeError("NumPy is required to write tensor shards") from exc
        destination = self.tensor_shards_dir / f"{name}.npz"
        if destination.exists():
            raise ValueError(f"Tensor shard already exists: {destination}")
        with tempfile.NamedTemporaryFile(
            dir=self.tensor_shards_dir, prefix=f".{name}.", suffix=".npz", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            np.savez(temporary, **cast(dict[str, Any], arrays))
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    def queue_run(self, model_id: str, task_id: str, seed: int) -> RunState:
        """Declare one run once; repeated declarations return the same state."""

        _validate_coordinates(model_id, task_id, seed)
        self._validate_assigned_model(model_id)
        states = list(self._states())
        for state in states:
            if _same_run(state, model_id, task_id, seed):
                return state
        relative_path = self._relative_run_path(model_id, task_id, seed).as_posix()
        state = RunState(
            model_id=model_id,
            task_id=task_id,
            seed=seed,
            lifecycle_status=RunLifecycleStatus.QUEUED,
            relative_path=relative_path,
        )
        states.append(state)
        self._write_states(states)
        return state

    def begin_run(self, model_id: str, task_id: str, seed: int) -> RunHandle:
        """Enter RUNNING using a deterministic staging directory for resume."""

        state = self.queue_run(model_id, task_id, seed)
        final_dir = self.root / state.relative_path
        staging_dir = final_dir.with_name(f".{final_dir.name}.incomplete")
        if state.lifecycle_status is RunLifecycleStatus.COMPLETE:
            return RunHandle(model_id, task_id, seed, staging_dir, final_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        if state.lifecycle_status is not RunLifecycleStatus.RUNNING:
            self._transition(model_id, task_id, seed, RunLifecycleStatus.RUNNING)
        return RunHandle(model_id, task_id, seed, staging_dir, final_dir)

    def write_run_json(
        self, handle: RunHandle, filename: str, value: Mapping[str, object]
    ) -> Path:
        """Write an artifact inside a run's unpublished staging directory."""

        _validate_artifact_name(filename)
        if Path(filename).suffix != ".json":
            raise ValueError("Run JSON artifact names must end in .json")
        if not handle.staging_dir.is_dir():
            raise ValueError("Run staging directory is not available")
        destination = handle.staging_dir / filename
        _atomic_write_json(destination, _json_object(value))
        return destination

    def complete_run(self, handle: RunHandle) -> Path:
        """Atomically rename one fully staged run, then record COMPLETE."""

        state = self.get_run(handle.model_id, handle.task_id, handle.seed)
        if handle.final_dir.is_dir():
            if state.lifecycle_status is not RunLifecycleStatus.COMPLETE:
                self._replace_state(
                    handle.model_id,
                    handle.task_id,
                    handle.seed,
                    RunLifecycleStatus.COMPLETE,
                )
            return handle.final_dir
        if state.lifecycle_status is not RunLifecycleStatus.RUNNING:
            raise ValueError("Only a RUNNING run can be completed")
        if not handle.staging_dir.is_dir():
            raise ValueError("Run staging directory is missing")
        handle.final_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(handle.staging_dir, handle.final_dir)
        self._transition(
            handle.model_id,
            handle.task_id,
            handle.seed,
            RunLifecycleStatus.COMPLETE,
        )
        return handle.final_dir

    def preempt_run(self, model_id: str, task_id: str, seed: int, *, reason: str) -> None:
        self._transition(
            model_id,
            task_id,
            seed,
            RunLifecycleStatus.PREEMPTED,
            reason=reason,
        )

    def fail_run(self, model_id: str, task_id: str, seed: int, *, reason: str) -> None:
        self._transition(
            model_id,
            task_id,
            seed,
            RunLifecycleStatus.FAILED,
            reason=reason,
        )

    def get_run(self, model_id: str, task_id: str, seed: int) -> RunState:
        self._validate_assigned_model(model_id)
        for state in self._states():
            if _same_run(state, model_id, task_id, seed):
                return state
        raise KeyError(f"Run is not queued: {model_id}/{task_id}/{seed}")

    def recover(self) -> tuple[RunState, ...]:
        """Reconcile on-disk run directories after interruption, idempotently."""

        states = list(self._states())
        changed = False
        recovered: list[RunState] = []
        for state in states:
            final_dir = self.root / state.relative_path
            if final_dir.is_dir() and state.lifecycle_status is not RunLifecycleStatus.COMPLETE:
                state = _with_status(state, RunLifecycleStatus.COMPLETE)
                changed = True
            elif (
                state.lifecycle_status is RunLifecycleStatus.RUNNING
                and not final_dir.exists()
            ):
                state = _with_status(
                    state,
                    RunLifecycleStatus.PREEMPTED,
                    "Recovered an interrupted RUNNING run.",
                )
                changed = True
            elif (
                state.lifecycle_status is RunLifecycleStatus.COMPLETE
                and not final_dir.is_dir()
            ):
                state = _with_status(
                    state,
                    RunLifecycleStatus.FAILED,
                    "Published run directory is missing.",
                )
                changed = True
            recovered.append(state)
        if changed:
            self._write_states(recovered)
        return tuple(recovered)

    def resumable_runs(self) -> tuple[RunState, ...]:
        return tuple(
            state
            for state in self._states()
            if state.lifecycle_status
            in {RunLifecycleStatus.QUEUED, RunLifecycleStatus.PREEMPTED}
        )

    def set_scientific_status(self, status: str, *, reason: str) -> None:
        """Record a bounded scientific decision without changing run lifecycle."""

        try:
            scientific = DiagnosticStatus(status)
        except ValueError as exc:
            raise ValueError(f"Unknown scientific status: {status}") from exc
        if scientific is DiagnosticStatus.SUPPORTED_WITHIN_SCOPE:
            raise ValueError("A Pilot cannot set scientific status SUPPORTED_WITHIN_SCOPE")
        if not reason.strip():
            raise ValueError("Scientific status reason must be non-empty")
        payload = self.read_pilot_status()
        payload["scientific_status"] = scientific.value
        payload["scientific_reason"] = reason.strip()
        _atomic_write_json(self.status_path, payload)

    def complete_terminal_gate_without_runs(self) -> None:
        """Complete a Pilot stopped by a terminal pre-training scientific gate."""

        payload = self.read_pilot_status()
        if payload["runs"]:
            raise ValueError("terminal gate completion requires an empty run set")
        if payload.get("scientific_status") != DiagnosticStatus.INVALID.value:
            raise ValueError("terminal gate completion requires scientific status INVALID")
        payload["lifecycle_status"] = RunLifecycleStatus.COMPLETE.value
        _atomic_write_json(self.status_path, payload)

    def read_pilot_status(self) -> JsonDict:
        payload = _read_json_object(self.status_path)
        if payload.get("schema") != _STATUS_SCHEMA or not isinstance(payload.get("runs"), list):
            raise ValueError("pilot_status.json has an invalid schema")
        return payload

    def validate_model_scope(self) -> None:
        """Fail closed when a private worker shard contains another model."""

        if self.assigned_model_id is None:
            return
        if self.status_path.is_file():
            for state in self._states():
                self._validate_assigned_model(state.model_id)
        if self.records_path.is_file():
            for line_number, line in enumerate(
                self.records_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"records.jsonl line {line_number} is invalid JSON"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"records.jsonl line {line_number} must be a JSON object"
                    )
                self._validate_record_model(cast(JsonDict, record))

    def read_records(self) -> tuple[JsonDict, ...]:
        """Read and validate the finite JSONL record stream."""

        records: list[JsonDict] = []
        for line_number, line in enumerate(
            self.records_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                value: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"records.jsonl line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"records.jsonl line {line_number} must be a JSON object"
                )
            record = _json_object(cast(Mapping[str, object], value))
            self._validate_record_model(record)
            records.append(record)
        return tuple(records)

    def run_states(self) -> tuple[RunState, ...]:
        """Return validated run states without mutating recovery state."""

        return self._states()

    def _validate_record_model(self, record: Mapping[str, object]) -> None:
        if self.assigned_model_id is None:
            return
        model_id = record.get("model_id")
        if model_id != self.assigned_model_id:
            raise ValueError("Worker evidence record does not match the assigned model")

    def _validate_assigned_model(self, model_id: str) -> None:
        if self.assigned_model_id is not None and model_id != self.assigned_model_id:
            raise ValueError("Worker evidence run does not match the assigned model")

    def _states(self) -> tuple[RunState, ...]:
        payload = self.read_pilot_status()
        raw_runs = cast(list[object], payload["runs"])
        return tuple(_parse_state(raw) for raw in raw_runs)

    def _write_states(self, states: list[RunState]) -> None:
        payload = self.read_pilot_status()
        ordered = sorted(states, key=lambda item: (item.model_id, item.task_id, item.seed))
        payload["runs"] = [_state_dict(state) for state in ordered]
        payload["lifecycle_status"] = _aggregate_lifecycle(ordered).value
        _atomic_write_json(self.status_path, payload)

    def _transition(
        self,
        model_id: str,
        task_id: str,
        seed: int,
        target: RunLifecycleStatus,
        *,
        reason: str | None = None,
    ) -> None:
        current = self.get_run(model_id, task_id, seed)
        if current.lifecycle_status is target:
            return
        if target not in _TRANSITIONS[current.lifecycle_status]:
            raise ValueError(
                f"Invalid run transition {current.lifecycle_status.value}->{target.value}"
            )
        self._replace_state(model_id, task_id, seed, target, reason=reason)

    def _replace_state(
        self,
        model_id: str,
        task_id: str,
        seed: int,
        target: RunLifecycleStatus,
        *,
        reason: str | None = None,
    ) -> None:
        states = [
            _with_status(state, target, reason)
            if _same_run(state, model_id, task_id, seed)
            else state
            for state in self._states()
        ]
        self._write_states(states)

    def _relative_run_path(self, model_id: str, task_id: str, seed: int) -> Path:
        return Path("runs") / _path_segment(model_id) / _path_segment(task_id) / str(seed)


def _aggregate_lifecycle(states: list[RunState]) -> RunLifecycleStatus:
    if not states:
        return RunLifecycleStatus.QUEUED
    values = {state.lifecycle_status for state in states}
    if values == {RunLifecycleStatus.COMPLETE}:
        return RunLifecycleStatus.COMPLETE
    for status in (
        RunLifecycleStatus.RUNNING,
        RunLifecycleStatus.FAILED,
        RunLifecycleStatus.PREEMPTED,
    ):
        if status in values:
            return status
    return RunLifecycleStatus.QUEUED


def _parse_state(value: object) -> RunState:
    if not isinstance(value, Mapping):
        raise ValueError("pilot_status run entry must be an object")
    try:
        model_id = value["model_id"]
        task_id = value["task_id"]
        seed = value["seed"]
        status = value["lifecycle_status"]
        relative_path = value["relative_path"]
    except KeyError as exc:
        raise ValueError("pilot_status run entry is incomplete") from exc
    if not isinstance(model_id, str) or not isinstance(task_id, str):
        raise ValueError("pilot_status run coordinates must be strings")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("pilot_status run seed must be an integer")
    if not isinstance(relative_path, str):
        raise ValueError("pilot_status relative_path must be a string")
    raw_reason = value.get("reason")
    if raw_reason is not None and not isinstance(raw_reason, str):
        raise ValueError("pilot_status reason must be a string or null")
    return RunState(
        model_id=model_id,
        task_id=task_id,
        seed=seed,
        lifecycle_status=RunLifecycleStatus(str(status)),
        relative_path=relative_path,
        reason=raw_reason,
    )


def _state_dict(state: RunState) -> JsonDict:
    return {
        "model_id": state.model_id,
        "task_id": state.task_id,
        "seed": state.seed,
        "lifecycle_status": state.lifecycle_status.value,
        "relative_path": state.relative_path,
        "reason": state.reason,
    }


def _with_status(
    state: RunState, status: RunLifecycleStatus, reason: str | None = None
) -> RunState:
    return RunState(
        model_id=state.model_id,
        task_id=state.task_id,
        seed=state.seed,
        lifecycle_status=status,
        relative_path=state.relative_path,
        reason=reason,
    )


def _same_run(state: RunState, model_id: str, task_id: str, seed: int) -> bool:
    return (state.model_id, state.task_id, state.seed) == (model_id, task_id, seed)


def _path_segment(value: str) -> str:
    return quote(value, safe="-_.")


def _validate_coordinates(model_id: str, task_id: str, seed: int) -> None:
    if not model_id.strip() or not task_id.strip():
        raise ValueError("model_id and task_id must be non-empty")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _validate_artifact_name(name: str) -> None:
    if not _SAFE_ARTIFACT_NAME.fullmatch(name):
        raise ValueError("Artifact name must be one safe path segment")


def _read_json_object(path: Path) -> JsonDict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return cast(JsonDict, value)


def _json_object(value: Mapping[str, object]) -> JsonDict:
    serialized = json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
    loaded: Any = json.loads(serialized)
    if not isinstance(loaded, dict):  # pragma: no cover - Mapping always encodes as object
        raise ValueError("Expected a JSON object")
    return cast(JsonDict, loaded)


def _atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(dict(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
