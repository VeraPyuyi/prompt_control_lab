"""Resumable v3 production execution, beginning with the real numerical P0 gate.

This module is separate from the v2 Pilot executor.  It stores model-scoped
evidence, preserves partial item progress at safe boundaries, and keeps
operational lifecycle separate from scientific interpretation.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_hf import (
    QWEN_MODEL_ID,
    ReadoutSpec,
    WhiteBoxAdapter,
    load_whitebox_adapter,
)
from promptcontrollab.prompt_control_pilot_runtime import (
    ExternalGpuJob,
    apply_torch_process_memory_cap,
    system_gpu_snapshot,
    to_shared_gpu_reading,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionManifest,
    read_production_manifest,
)
from promptcontrollab.prompt_control_production_p0 import (
    PRODUCTION_P0_SCALE_GRID,
    P0ItemResult,
    ProductionP0Adapter,
)
from promptcontrollab.prompt_control_schema import (
    PROMPT_CONTROL_SPEC_V3,
    V3_CONDITIONAL_MODEL_IDS,
    V3_REQUIRED_MODEL_IDS,
)
from promptcontrollab.prompt_control_shared_gpu import (
    SharedAdmission,
    SharedGpuPolicy,
    boundary_stop_reason,
)

ProductionLifecycle = Literal["QUEUED", "RUNNING", "PREEMPTED", "FAILED", "COMPLETE"]
ProductionScientificStatus = Literal["INVALID", "INCONCLUSIVE"]
ProductionFailureKind = Literal["none", "resource", "environment", "evidence"]

_STATUS_SCHEMA = "prompt_control_lab.prompt_control_production_status.v1"
_P0_RECORD_SCHEMA = "prompt_control_lab.prompt_control_production_p0_item.v1"
_P0_PROMPT_SEED = 2101
_TASK_IDS = ("ECQA", "MATH-500")
_MODEL_IDS = (*V3_REQUIRED_MODEL_IDS, *V3_CONDITIONAL_MODEL_IDS)


class ProductionSpec(Protocol):
    @property
    def schema(self) -> str: ...

    @property
    def execution_mode(self) -> str: ...

    @property
    def experiment_id(self) -> str: ...

    @property
    def protocol_groups(self) -> Mapping[str, JsonDict]: ...

    def protocol_dict(self) -> JsonDict: ...


class ProductionP0Session(Protocol):
    def item_ids(self, task_id: str) -> tuple[str, ...]: ...

    def evaluate_item(
        self,
        task_id: str,
        scale: float,
        item_index: int,
    ) -> ProductionP0ItemEvidence: ...


class ProductionPreemptedError(RuntimeError):
    """Raised only at an item boundary when shared GPU capacity changed."""


@dataclass(frozen=True, slots=True)
class ProductionP0Dependencies:
    model_session: Callable[[str], AbstractContextManager[ProductionP0Session]]
    pre_item_boundary: Callable[[], None] = lambda: None


@dataclass(frozen=True, slots=True)
class ProductionP0ItemEvidence:
    model_id: str
    task_id: str
    scale: float
    item_id: str
    direct_numerical_pass: bool
    propagated_routing_pass: bool
    diagnostic_status: ProductionScientificStatus
    internal_record: Mapping[str, object]

    def __post_init__(self) -> None:
        if self.model_id not in _MODEL_IDS:
            raise ValueError("production P0 item model is outside the frozen panel")
        if self.task_id not in _TASK_IDS:
            raise ValueError("production P0 item task must be ECQA or MATH-500")
        if self.scale not in PRODUCTION_P0_SCALE_GRID:
            raise ValueError("production P0 item scale is outside the frozen grid")
        if not self.item_id.strip():
            raise ValueError("production P0 item_id must be non-empty")
        if not isinstance(self.direct_numerical_pass, bool) or not isinstance(
            self.propagated_routing_pass,
            bool,
        ):
            raise ValueError("production P0 pass flags must be booleans")
        if self.propagated_routing_pass and not self.direct_numerical_pass:
            raise ValueError("propagated routing cannot pass when direct numerical P0 fails")
        if self.diagnostic_status not in {"INVALID", "INCONCLUSIVE"}:
            raise ValueError("production P0 diagnostic status is invalid")
        _json_object(self.internal_record)

    def to_record(self) -> JsonDict:
        return {
            "schema": _P0_RECORD_SCHEMA,
            "stage": "P0",
            "model_id": self.model_id,
            "task_id": self.task_id,
            "scale": self.scale,
            "item_id": self.item_id,
            "direct_numerical_pass": self.direct_numerical_pass,
            "propagated_routing_pass": self.propagated_routing_pass,
            "diagnostic_status": self.diagnostic_status,
            "evidence": _json_object(self.internal_record),
        }

    @classmethod
    def from_record(cls, value: Mapping[str, object]) -> ProductionP0ItemEvidence:
        if value.get("schema") != _P0_RECORD_SCHEMA or value.get("stage") != "P0":
            raise ValueError("record is not production P0 item evidence")
        raw_evidence = value.get("evidence")
        if not isinstance(raw_evidence, Mapping):
            raise ValueError("production P0 item evidence payload must be an object")
        return cls(
            model_id=_required_text(value, "model_id"),
            task_id=_required_text(value, "task_id"),
            scale=_required_float(value, "scale"),
            item_id=_required_text(value, "item_id"),
            direct_numerical_pass=_required_bool(value, "direct_numerical_pass"),
            propagated_routing_pass=_required_bool(value, "propagated_routing_pass"),
            diagnostic_status=cast(
                ProductionScientificStatus,
                _required_text(value, "diagnostic_status"),
            ),
            internal_record=_json_object(raw_evidence),
        )


@dataclass(frozen=True, slots=True)
class ProductionP0WorkerResult:
    model_id: str
    lifecycle_status: ProductionLifecycle
    scientific_status: ProductionScientificStatus
    reason: str
    selected_scale: float | None
    state_readout_analysis_available: bool
    causal_routing_language_enabled: bool
    record_count: int
    failure_kind: ProductionFailureKind = "none"


class ProductionEvidenceStore:
    """Closed, atomic, model-scoped v3 evidence store."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.protocol_path = root / "protocol.json"
        self.records_path = root / "records.jsonl"
        self.tensor_shards_dir = root / "tensor_shards"
        self.runs_dir = root / "runs"
        self.status_path = root / "production_status.json"
        self._records_cache: tuple[JsonDict, ...] | None = None

    @classmethod
    def open(cls, root: Path) -> ProductionEvidenceStore:
        store = cls(root)
        required = (
            store.protocol_path,
            store.records_path,
            store.tensor_shards_dir,
            store.runs_dir,
            store.status_path,
        )
        if not all(path.exists() for path in required):
            raise ValueError(f"incomplete production evidence store: {root}")
        store.read_status()
        store.read_records()
        return store

    def initialize(self, protocol: Mapping[str, object]) -> None:
        normalized = _json_object(protocol)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tensor_shards_dir.mkdir(exist_ok=True)
        self.runs_dir.mkdir(exist_ok=True)
        if self.protocol_path.exists():
            if _read_json_object(self.protocol_path) != normalized:
                raise ValueError("existing production protocol does not match requested protocol")
        else:
            _atomic_write_json(self.protocol_path, normalized)
        self.records_path.touch(exist_ok=True)
        if not self.status_path.exists():
            _atomic_write_json(
                self.status_path,
                {
                    "schema": _STATUS_SCHEMA,
                    "lifecycle_status": "QUEUED",
                    "scientific_status": "INCONCLUSIVE",
                    "reason": "production_not_started",
                    "phase": "QUEUED",
                    "progress": {},
                    "summary": {},
                },
            )

    def read_status(self) -> JsonDict:
        payload = _read_json_object(self.status_path)
        if payload.get("schema") != _STATUS_SCHEMA:
            raise ValueError("production_status.json has an invalid schema")
        lifecycle = payload.get("lifecycle_status")
        scientific = payload.get("scientific_status")
        if lifecycle not in {"QUEUED", "RUNNING", "PREEMPTED", "FAILED", "COMPLETE"}:
            raise ValueError("production lifecycle status is invalid")
        if scientific not in {"INVALID", "INCONCLUSIVE"}:
            raise ValueError("production scientific status is invalid")
        if not isinstance(payload.get("phase"), str) or not isinstance(
            payload.get("reason"),
            str,
        ):
            raise ValueError("production status phase and reason must be text")
        for name in ("progress", "summary"):
            if not isinstance(payload.get(name), Mapping):
                raise ValueError(f"production status {name} must be an object")
        return payload

    def update_status(
        self,
        *,
        lifecycle_status: ProductionLifecycle,
        scientific_status: ProductionScientificStatus,
        reason: str,
        phase: str,
        progress: Mapping[str, object] | None = None,
        summary: Mapping[str, object] | None = None,
    ) -> None:
        if lifecycle_status not in {"QUEUED", "RUNNING", "PREEMPTED", "FAILED", "COMPLETE"}:
            raise ValueError("production lifecycle status is invalid")
        if scientific_status not in {"INVALID", "INCONCLUSIVE"}:
            raise ValueError("production scientific status is invalid")
        if not reason.strip() or not phase.strip():
            raise ValueError("production status reason and phase must be non-empty")
        current = self.read_status()
        _atomic_write_json(
            self.status_path,
            {
                "schema": _STATUS_SCHEMA,
                "lifecycle_status": lifecycle_status,
                "scientific_status": scientific_status,
                "reason": reason,
                "phase": phase,
                "progress": _json_object(
                    current["progress"] if progress is None else progress
                ),
                "summary": _json_object(
                    current["summary"] if summary is None else summary
                ),
            },
        )

    def read_records(self) -> tuple[JsonDict, ...]:
        if self._records_cache is not None:
            return self._records_cache
        records: list[JsonDict] = []
        seen: set[tuple[str, ...]] = set()
        if not self.records_path.exists():
            raise ValueError("production records.jsonl is missing")
        for line_number, raw_line in enumerate(
            self.records_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not raw_line.strip():
                continue
            try:
                raw = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"production records.jsonl line {line_number} is invalid"
                ) from exc
            if not isinstance(raw, Mapping):
                raise ValueError("production evidence records must be objects")
            record = _json_object(raw)
            coordinate = _record_coordinate(record)
            if coordinate in seen:
                raise ValueError("production evidence contains a duplicate record coordinate")
            seen.add(coordinate)
            records.append(record)
        self._records_cache = tuple(records)
        return self._records_cache

    def append_unique_record(
        self,
        coordinate: Sequence[str],
        record: Mapping[str, object],
    ) -> None:
        self.append_unique_records(((coordinate, record),))

    def append_unique_records(
        self,
        rows: Sequence[tuple[Sequence[str], Mapping[str, object]]],
    ) -> None:
        """Append one validated batch with a single durable file synchronization."""

        existing_records = self.read_records()
        existing = {_record_coordinate(row): row for row in existing_records}
        additions: list[JsonDict] = []
        for coordinate, record in rows:
            normalized_coordinate = _normalize_coordinate(coordinate)
            normalized = _json_object(record)
            normalized["record_coordinate"] = list(normalized_coordinate)
            prior = existing.get(normalized_coordinate)
            if prior is not None:
                if prior != normalized:
                    raise ValueError(
                        "production record coordinate already has different evidence"
                    )
                continue
            existing[normalized_coordinate] = normalized
            additions.append(normalized)
        if not additions:
            return
        with self.records_path.open("a", encoding="utf-8", newline="\n") as stream:
            for normalized in additions:
                stream.write(
                    json.dumps(
                        normalized,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            stream.flush()
            os.fsync(stream.fileno())
        self._records_cache = (*existing_records, *additions)


def execute_production_p0_worker(
    spec: ProductionSpec,
    *,
    model_id: str,
    evidence_dir: Path,
    dependencies: ProductionP0Dependencies,
) -> ProductionP0WorkerResult:
    """Run or resume the complete two-task, four-scale, 32-item P0 grid."""

    _validate_production_spec(spec)
    if model_id not in _MODEL_IDS:
        raise ValueError("production P0 worker model is outside the frozen panel")
    if not evidence_dir.is_absolute():
        raise ValueError("production worker evidence_dir must be absolute")
    protocol = spec.protocol_dict()
    protocol["worker_scope"] = {
        "model_id": model_id,
        "stage": "P0",
        "evidence_scope": "model_only",
    }
    store = ProductionEvidenceStore(evidence_dir)
    store.initialize(protocol)
    status = store.read_status()
    if status["lifecycle_status"] == "COMPLETE" and status["phase"] == "P0_COMPLETE":
        return _result_from_status(model_id, status, len(store.read_records()))

    store.update_status(
        lifecycle_status="RUNNING",
        scientific_status="INCONCLUSIVE",
        reason="p0_running",
        phase="P0",
    )
    try:
        with dependencies.model_session(model_id) as session:
            expected_ids = {task: session.item_ids(task) for task in _TASK_IDS}
            for task_id, item_ids in expected_ids.items():
                if len(item_ids) != 32 or len(set(item_ids)) != 32:
                    raise ValueError(
                        f"production P0 session must expose exactly 32 unique {task_id} items"
                    )
            for task_id in _TASK_IDS:
                for scale in PRODUCTION_P0_SCALE_GRID:
                    for item_index, item_id in enumerate(expected_ids[task_id]):
                        coordinate = _p0_coordinate(model_id, task_id, scale, item_id)
                        existing = _p0_records_by_coordinate(store).get(coordinate)
                        if existing is not None:
                            _validate_expected_p0_item(
                                ProductionP0ItemEvidence.from_record(existing),
                                model_id=model_id,
                                task_id=task_id,
                                scale=scale,
                                item_id=item_id,
                            )
                            continue
                        dependencies.pre_item_boundary()
                        result = session.evaluate_item(task_id, scale, item_index)
                        _validate_expected_p0_item(
                            result,
                            model_id=model_id,
                            task_id=task_id,
                            scale=scale,
                            item_id=item_id,
                        )
                        store.append_unique_record(coordinate, result.to_record())
                        record_count = len(store.read_records())
                        store.update_status(
                            lifecycle_status="RUNNING",
                            scientific_status="INCONCLUSIVE",
                            reason="p0_running",
                            phase="P0",
                            progress={
                                "completed_item_evaluations": record_count,
                                "expected_item_evaluations": 2 * 4 * 32,
                                "current_task": task_id,
                                "current_scale": scale,
                            },
                        )
    except (ProductionPreemptedError, ExternalGpuJob) as exc:
        records = store.read_records()
        store.update_status(
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            phase="P0",
            progress={
                "completed_item_evaluations": len(records),
                "expected_item_evaluations": 2 * 4 * 32,
            },
            summary={"failure_kind": "resource"},
        )
        return ProductionP0WorkerResult(
            model_id=model_id,
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            selected_scale=None,
            state_readout_analysis_available=False,
            causal_routing_language_enabled=False,
            record_count=len(records),
            failure_kind="resource",
        )
    except ValueError as exc:
        records = store.read_records()
        store.update_status(
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            reason="p0_evidence_or_numeric_failure",
            phase="P0",
            progress={
                "completed_item_evaluations": len(records),
                "expected_item_evaluations": 2 * 4 * 32,
            },
            summary={"failure_kind": "evidence"},
        )
        return ProductionP0WorkerResult(
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INVALID",
            reason=_semantic_reason(exc),
            selected_scale=None,
            state_readout_analysis_available=False,
            causal_routing_language_enabled=False,
            record_count=len(records),
            failure_kind="evidence",
        )
    except (ImportError, OSError, RuntimeError) as exc:
        records = store.read_records()
        failure_kind: ProductionFailureKind = (
            "resource" if _looks_like_resource_failure(exc) else "environment"
        )
        store.update_status(
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            reason="p0_runtime_failure",
            phase="P0",
            progress={
                "completed_item_evaluations": len(records),
                "expected_item_evaluations": 2 * 4 * 32,
            },
            summary={"failure_kind": failure_kind},
        )
        return ProductionP0WorkerResult(
            model_id=model_id,
            lifecycle_status="FAILED",
            scientific_status="INCONCLUSIVE",
            reason=_semantic_reason(exc),
            selected_scale=None,
            state_readout_analysis_available=False,
            causal_routing_language_enabled=False,
            record_count=len(records),
            failure_kind=failure_kind,
        )

    p0_evidence = tuple(
        ProductionP0ItemEvidence.from_record(record)
        for record in store.read_records()
        if record.get("schema") == _P0_RECORD_SCHEMA
    )
    if len(p0_evidence) != 2 * 4 * 32:
        raise ValueError("production P0 evidence does not contain the complete grid")
    direct_counts = _p0_counts(p0_evidence, propagated=False)
    propagated_counts = _p0_counts(p0_evidence, propagated=True)
    selected_scale = next(
        (
            scale
            for scale in PRODUCTION_P0_SCALE_GRID
            if all(direct_counts[(task_id, scale)] == 32 for task_id in _TASK_IDS)
        ),
        None,
    )
    required = model_id in V3_REQUIRED_MODEL_IDS
    if selected_scale is None:
        scientific_status: ProductionScientificStatus = "INVALID" if required else "INCONCLUSIVE"
        reason = "required_p0_no_common_scale" if required else "conditional_p0_unavailable"
        state_available = False
        routing_enabled = False
    else:
        scientific_status = "INCONCLUSIVE"
        reason = "p0_complete_training_not_started"
        state_available = True
        routing_enabled = all(
            propagated_counts[(task_id, selected_scale)] == 32 for task_id in _TASK_IDS
        )
    summary: JsonDict = {
        "selected_scale": selected_scale,
        "state_readout_analysis_available": state_available,
        "causal_routing_language_enabled": routing_enabled,
        "direct_pass_counts": _counts_json(direct_counts),
        "propagated_pass_counts": _counts_json(propagated_counts),
    }
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status=scientific_status,
        reason=reason,
        phase="P0_COMPLETE",
        progress={
            "completed_item_evaluations": len(p0_evidence),
            "expected_item_evaluations": 2 * 4 * 32,
        },
        summary=summary,
    )
    return ProductionP0WorkerResult(
        model_id=model_id,
        lifecycle_status="COMPLETE",
        scientific_status=scientific_status,
        reason=reason,
        selected_scale=selected_scale,
        state_readout_analysis_available=state_available,
        causal_routing_language_enabled=routing_enabled,
        record_count=len(p0_evidence),
    )


class _DefaultProductionP0Session:
    def __init__(
        self,
        whitebox: WhiteBoxAdapter,
        manifests: Mapping[str, ProductionManifest],
    ) -> None:
        self.whitebox = whitebox
        self.manifests = dict(manifests)
        self.adapter = ProductionP0Adapter(
            whitebox,
            qwen_gradient_checkpointing=whitebox.model_id == QWEN_MODEL_ID,
        )
        self.prompts = {
            task_id: whitebox.initialize_soft_prompt(
                prompt_length=8,
                seed=_P0_PROMPT_SEED,
            )
            for task_id in _TASK_IDS
        }

    def item_ids(self, task_id: str) -> tuple[str, ...]:
        manifest = self.manifests[_internal_task(task_id)]
        return tuple(item.item_id for item in manifest.pools["calibration_p0"])

    def evaluate_item(
        self,
        task_id: str,
        scale: float,
        item_index: int,
    ) -> ProductionP0ItemEvidence:
        internal_task = _internal_task(task_id)
        manifest = self.manifests[internal_task]
        item = manifest.pools["calibration_p0"][item_index]
        readout = _build_production_item_readout(
            self.whitebox,
            item.prompt,
            item.gold,
            task=internal_task,
        )
        result = self.adapter.evaluate_item(
            manifest,
            item,
            self.prompts[task_id],
            readout=readout,
            scale=scale,
        )
        return _evidence_from_real_result(result)


class _DefaultProductionP0Runtime:
    def __init__(self, spec: ProductionSpec) -> None:
        self.spec = spec
        self._manifests: dict[str, ProductionManifest] | None = None
        self._baseline: SharedAdmission | None = None
        self._policy = _shared_policy(spec)
        self._physical_gpu_index = _required_worker_gpu_index()

    def _load_manifests(self) -> dict[str, ProductionManifest]:
        if self._manifests is not None:
            return self._manifests
        raw_asset_dir = os.environ.get("PCL_PRODUCTION_ASSET_DIR")
        if raw_asset_dir is None:
            raise RuntimeError("production worker requires PCL_PRODUCTION_ASSET_DIR")
        asset_dir = Path(raw_asset_dir).resolve(strict=False)
        manifests = {
            task: read_production_manifest(asset_dir / "manifests" / f"{task}.json")
            for task in ("ecqa", "math")
        }
        self._manifests = manifests
        return manifests

    @contextmanager
    def model_session(self, model_id: str) -> Iterator[ProductionP0Session]:
        assigned = os.environ.get("PCL_PRODUCTION_WORKER_MODEL_ID")
        if assigned != model_id:
            raise RuntimeError("production model session does not match worker assignment")
        reading = _reading_for_gpu(self._physical_gpu_index)
        shared = to_shared_gpu_reading(reading, pcl_lease_held=False)
        cap = min(
            self._policy.process_memory_cap_mib,
            shared.free_memory_mib - self._policy.reserve_memory_mib,
        )
        if cap != self._policy.process_memory_cap_mib:
            raise RuntimeError("the fixed production process memory cap is unavailable")
        apply_torch_process_memory_cap(
            total_memory_mib=shared.total_memory_mib,
            cap_mib=cap,
            device=0,
        )
        self._baseline = SharedAdmission(
            gpu_index=shared.index,
            admitted_at=0.0,
            launch_free_memory_mib=shared.free_memory_mib,
            baseline_external_memory_mib=shared.external_memory_mib,
            baseline_external_process_handles=shared.external_process_handles,
            process_cap_mib=cap,
            utilization_median_percent=float(
                max(shared.gpu_util_percent, shared.memory_util_percent)
            ),
            utilization_peak_percent=max(
                shared.gpu_util_percent,
                shared.memory_util_percent,
            ),
        )
        whitebox: WhiteBoxAdapter | None = None
        try:
            whitebox = load_whitebox_adapter(
                model_id,
                dtype="bfloat16",
                device="cuda:0",
                local_files_only=True,
                quantization=None,
            )
            yield _DefaultProductionP0Session(whitebox, self._load_manifests())
        finally:
            self._baseline = None
            if whitebox is not None:
                del whitebox
            try:
                torch = importlib.import_module("torch")
            except ImportError:
                pass
            else:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def pre_item_boundary(self) -> None:
        if self._baseline is None:
            raise RuntimeError("production P0 boundary has no active model session")
        reading = _reading_for_gpu(self._physical_gpu_index)
        shared = to_shared_gpu_reading(reading, pcl_lease_held=False)
        reason = boundary_stop_reason(self._baseline, shared, self._policy)
        if reason is not None:
            raise ProductionPreemptedError(reason)


def build_default_production_p0_dependencies(
    spec: ProductionSpec,
) -> ProductionP0Dependencies:
    runtime = _DefaultProductionP0Runtime(spec)
    return ProductionP0Dependencies(
        model_session=runtime.model_session,
        pre_item_boundary=runtime.pre_item_boundary,
    )


def _evidence_from_real_result(result: P0ItemResult) -> ProductionP0ItemEvidence:
    return ProductionP0ItemEvidence(
        model_id=result.model_id,
        task_id=result.task_id,
        scale=result.scale,
        item_id=result.item_id,
        direct_numerical_pass=result.direct_numerical_pass,
        propagated_routing_pass=result.propagated_routing_pass,
        diagnostic_status=result.diagnostic_status,
        internal_record={
            "identity": result.identity.to_internal_record(),
            "direct": asdict(result.direct),
            "propagated": asdict(result.propagated),
            "finite_signals": result.finite_signals,
            "prompt_gradient_nonzero": result.prompt_gradient_nonzero,
            "state_readout_analysis_available": result.state_readout_analysis_available,
            "causal_routing_language_enabled": result.causal_routing_language_enabled,
        },
    )


def _build_production_item_readout(
    adapter: WhiteBoxAdapter,
    prompt: str,
    gold: str,
    *,
    task: str,
) -> ReadoutSpec:
    if task == "math":
        return ReadoutSpec.gold_log_likelihood()
    if task != "ecqa":
        raise ValueError("production readout task must be ecqa or math")
    normalized_gold = gold.strip().upper()
    labels = "ABCDE"
    if normalized_gold not in labels or len(normalized_gold) != 1:
        raise ValueError("ECQA gold must be exactly one label from A through E")
    token_ids: dict[str, int] = {}
    for label in labels:
        batch = adapter.encode_supervised(prompt, label)
        if batch.target_end - batch.target_start != 1:
            raise ValueError("each ECQA label must occupy one target token")
        token_ids[label] = int(batch.input_ids[batch.target_start].item())
    if len(set(token_ids.values())) != len(labels):
        raise ValueError("official-template ECQA label target tokens must be distinct")
    return ReadoutSpec.choice_log_odds(
        token_ids[normalized_gold],
        tuple(token_ids[label] for label in labels if label != normalized_gold),
    )


def _validate_production_spec(spec: ProductionSpec) -> None:
    if spec.schema != PROMPT_CONTROL_SPEC_V3 or spec.execution_mode != "production_training":
        raise ValueError("production executor requires the frozen v3 production_training spec")
    routing = spec.protocol_groups.get("routing")
    if not isinstance(routing, Mapping) or routing.get("numerical_p0_prompt_seed") != 2101:
        raise ValueError("production numerical P0 prompt seed is not frozen at 2101")


def _validate_expected_p0_item(
    result: ProductionP0ItemEvidence,
    *,
    model_id: str,
    task_id: str,
    scale: float,
    item_id: str,
) -> None:
    if (
        result.model_id != model_id
        or result.task_id != task_id
        or result.scale != scale
        or result.item_id != item_id
    ):
        raise ValueError("production P0 result does not match its declared coordinate")


def _p0_records_by_coordinate(store: ProductionEvidenceStore) -> dict[tuple[str, ...], JsonDict]:
    return {
        _record_coordinate(record): record
        for record in store.read_records()
        if record.get("schema") == _P0_RECORD_SCHEMA
    }


def _p0_coordinate(
    model_id: str,
    task_id: str,
    scale: float,
    item_id: str,
) -> tuple[str, ...]:
    return (model_id, task_id, "P0", format(scale, ".4f"), item_id)


def _p0_counts(
    records: Sequence[ProductionP0ItemEvidence],
    *,
    propagated: bool,
) -> dict[tuple[str, float], int]:
    counts = {(task, scale): 0 for task in _TASK_IDS for scale in PRODUCTION_P0_SCALE_GRID}
    for record in records:
        passed = (
            record.propagated_routing_pass if propagated else record.direct_numerical_pass
        )
        counts[(record.task_id, record.scale)] += int(passed)
    return counts


def _counts_json(counts: Mapping[tuple[str, float], int]) -> JsonDict:
    return {
        task_id: {
            format(scale, ".4f"): counts[(task_id, scale)]
            for scale in PRODUCTION_P0_SCALE_GRID
        }
        for task_id in _TASK_IDS
    }


def _result_from_status(
    model_id: str,
    status: Mapping[str, object],
    record_count: int,
) -> ProductionP0WorkerResult:
    summary = status.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("completed production P0 status lacks a summary")
    raw_scale = summary.get("selected_scale")
    selected_scale = None if raw_scale is None else float(raw_scale)
    if selected_scale is not None and selected_scale not in PRODUCTION_P0_SCALE_GRID:
        raise ValueError("completed production P0 selected scale is invalid")
    return ProductionP0WorkerResult(
        model_id=model_id,
        lifecycle_status=cast(ProductionLifecycle, status["lifecycle_status"]),
        scientific_status=cast(ProductionScientificStatus, status["scientific_status"]),
        reason=_required_text(status, "reason"),
        selected_scale=selected_scale,
        state_readout_analysis_available=_required_bool(
            summary,
            "state_readout_analysis_available",
        ),
        causal_routing_language_enabled=_required_bool(
            summary,
            "causal_routing_language_enabled",
        ),
        record_count=record_count,
    )


def _record_coordinate(record: Mapping[str, object]) -> tuple[str, ...]:
    raw = record.get("record_coordinate")
    if not isinstance(raw, list):
        raise ValueError("production evidence record lacks a coordinate")
    return _normalize_coordinate(raw)


def _normalize_coordinate(values: Sequence[object]) -> tuple[str, ...]:
    result = tuple(values)
    if not result or any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError("production record coordinate must contain non-empty strings")
    return cast(tuple[str, ...], result)


def _json_object(value: Mapping[str, object]) -> JsonDict:
    try:
        encoded = json.dumps(dict(value), ensure_ascii=False, allow_nan=False, sort_keys=True)
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError("production evidence must be finite JSON") from exc
    if not isinstance(decoded, dict):
        raise ValueError("production evidence must be a JSON object")
    return cast(JsonDict, decoded)


def _atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    normalized = _json_object(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                normalized,
                stream,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json_object(path: Path) -> JsonDict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid production JSON: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"production JSON must be an object: {path}")
    return _json_object(value)


def _required_text(value: Mapping[str, object], name: str) -> str:
    raw = value.get(name)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"production field {name} must be non-empty text")
    return raw


def _required_float(value: Mapping[str, object], name: str) -> float:
    raw = value.get(name)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"production field {name} must be numeric")
    result = float(raw)
    if not math.isfinite(result):
        raise ValueError(f"production field {name} must be finite")
    return result


def _required_bool(value: Mapping[str, object], name: str) -> bool:
    raw = value.get(name)
    if not isinstance(raw, bool):
        raise ValueError(f"production field {name} must be boolean")
    return raw


def _semantic_reason(exc: BaseException) -> str:
    text = str(exc).strip().casefold()
    if not text:
        return "production_execution_failure"
    allowed = "".join(character if character.isalnum() else "_" for character in text)
    return "_".join(part for part in allowed.split("_") if part)[:120]


def _looks_like_resource_failure(exc: BaseException) -> bool:
    text = str(exc).casefold()
    return any(marker in text for marker in ("cuda", "memory", "resource", "allocator"))


def _internal_task(task_id: str) -> str:
    if task_id == "ECQA":
        return "ecqa"
    if task_id == "MATH-500":
        return "math"
    raise ValueError("production task must be ECQA or MATH-500")


def _shared_policy(spec: ProductionSpec) -> SharedGpuPolicy:
    runtime = spec.protocol_groups.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("production runtime group is missing")
    raw = runtime.get("gpu_sharing")
    if not isinstance(raw, Mapping):
        raise ValueError("production shared-capacity policy is missing")
    names = (
        "admission_window_seconds",
        "poll_seconds",
        "minimum_free_memory_mib",
        "process_memory_cap_mib",
        "reserve_memory_mib",
        "maximum_external_growth_mib",
        "maximum_median_utilization_percent",
        "maximum_peak_utilization_percent",
        "emergency_free_memory_mib",
        "external_growth_stop_mib",
        "maximum_parallel_models",
    )
    values: dict[str, int] = {}
    for name in names:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"production shared policy {name} must be an integer")
        values[name] = value
    return SharedGpuPolicy(**values)


def _required_worker_gpu_index() -> int:
    raw = os.environ.get("PCL_PRODUCTION_GPU_INDEX")
    if raw is None or not raw.isdigit():
        raise RuntimeError("production worker requires PCL_PRODUCTION_GPU_INDEX")
    return int(raw)


def _reading_for_gpu(index: int) -> Any:
    readings = {reading.index: reading for reading in system_gpu_snapshot()}
    reading = readings.get(index)
    if reading is None:
        raise RuntimeError("assigned production GPU disappeared")
    return reading
