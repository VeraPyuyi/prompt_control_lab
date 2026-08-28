"""Frozen production-data manifests for the approved ICLR27 v3 protocol.

This module intentionally does not reuse the Pilot data builder.  Production
pool names, source boundaries, prompt construction, and held-out access rules
are separate so changing them cannot silently change the compatibility Pilot.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from promptcontrollab.files import write_json
from promptcontrollab.prompt_control_behavior import validate_canonical_answer
from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    render_supervised_prompt,
)

ECQA_DATASET = "yangdong/ecqa"
MATH_TRAIN_DATASET = "EleutherAI/hendrycks_math"
ANALYSIS_DATASET = "HuggingFaceH4/MATH-500"
PRODUCTION_SPLIT_SEED = 20260828
MAX_PRODUCTION_TOKENS = 4096
MATH_USER_INSTRUCTION = (
    'Provide the full solution and end with exactly "Final Answer: <answer>".'
)
MATH_CONFIGURATIONS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

_MODEL_IDS = (GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID)
_EXPECTED_TOKENIZERS = set(_MODEL_IDS)
_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}

TaskName = Literal["ecqa", "math"]


@dataclass(frozen=True)
class DatasetRequest:
    """One exact public dataset coordinate allowed by production v3."""

    dataset_id: str
    split: str
    role: Literal["optimization_source", "analysis_source"]
    configuration: str | None = None


@dataclass(frozen=True)
class SourceCoordinate:
    """Stable source coordinate retained for every selected item."""

    dataset_id: str
    configuration: str | None
    split: str
    row_index: int


@dataclass(frozen=True)
class ProductionSourceRows:
    """Already-loaded rows separated at the optimization/analysis boundary."""

    optimization: Sequence[Mapping[str, Any]]
    analysis: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class GenerationProtocol:
    """Frozen greedy generation settings for one task."""

    max_new_tokens: int
    do_sample: bool = False
    num_beams: int = 1
    decoding: Literal["greedy"] = "greedy"


@dataclass(frozen=True)
class ProductionItem:
    """One deterministic, source-addressed production item."""

    item_id: str
    task: TaskName
    source: SourceCoordinate
    prompt: str
    gold: str
    canonical_answer: str
    stratum: str


@dataclass(frozen=True)
class ProductionManifest:
    """Complete production pools plus explicit pre-held-out derived views."""

    task: TaskName
    split_seed: int
    source_requests: tuple[DatasetRequest, ...]
    pools: Mapping[str, tuple[ProductionItem, ...]]
    exclusions: Mapping[str, int]
    generation: GenerationProtocol
    model_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Snapshot and validate every mutable constructor input."""

        normalized_task = _normalize_task(self.task)
        if normalized_task != self.task:
            raise ValueError("production manifest task must use its canonical name")
        if self.split_seed != PRODUCTION_SPLIT_SEED:
            raise ValueError(f"production split_seed must be frozen at {PRODUCTION_SPLIT_SEED}")

        source_requests = tuple(self.source_requests)
        if source_requests != dataset_requests(self.task):
            raise ValueError("production manifest source requests must match the frozen protocol")
        model_ids = tuple(self.model_ids)
        if model_ids != _MODEL_IDS:
            raise ValueError("production manifest model ids must match the frozen model panel")
        expected_generation = GenerationProtocol(
            max_new_tokens=8 if self.task == "ecqa" else 512
        )
        if self.generation != expected_generation:
            raise ValueError("production manifest generation protocol must remain frozen")

        pools = _snapshot_pools(self.pools)
        _validate_pools(pools, task=self.task)
        exclusions = _snapshot_exclusions(self.exclusions)
        object.__setattr__(self, "source_requests", source_requests)
        object.__setattr__(self, "pools", MappingProxyType(pools))
        object.__setattr__(self, "exclusions", MappingProxyType(exclusions))
        object.__setattr__(self, "model_ids", model_ids)

    @property
    def calibration(self) -> tuple[ProductionItem, ...]:
        """Return calibration-p0 plus calibration-core without touching held-out data."""

        return tuple(calibration_view(self))

    @property
    def tost_selection(self) -> tuple[ProductionItem, ...]:
        """Return calibration plus development without touching held-out data."""

        return tuple(tost_selection_view(self))

    def to_dict(self) -> dict[str, Any]:
        """Return an explicit JSON-ready production manifest."""

        calibration = self.calibration
        tost = self.tost_selection
        return {
            "task": self.task,
            "split_seed": self.split_seed,
            "source_requests": [asdict(request) for request in self.source_requests],
            "pools": {
                name: [asdict(item) for item in items] for name, items in self.pools.items()
            },
            "derived_views": {
                "calibration": [item.item_id for item in calibration],
                "tost_selection": [item.item_id for item in tost],
            },
            "exclusions": dict(self.exclusions),
            "model_ids": list(self.model_ids),
            "generation": asdict(self.generation),
            "boundary": (
                "Production v3 source rows and deterministic pools only. Fully-held-out items "
                "are reserved for final scientific analysis and are excluded from training, "
                "scale/rank, pair-equivalence, checkpoint, and repair-selection views."
            ),
        }

    def write(self, path: Path) -> None:
        """Write the deterministic manifest as normalized JSON."""

        write_json(path, self.to_dict())


ProductionDataManifest = ProductionManifest


def read_production_manifest(path: Path) -> ProductionManifest:
    """Load one exact manifest previously emitted by :meth:`ProductionManifest.write`."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("production manifest is unreadable") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("production manifest must be a JSON object")
    try:
        requests = tuple(
            DatasetRequest(
                dataset_id=request["dataset_id"],
                split=request["split"],
                role=request["role"],
                configuration=request["configuration"],
            )
            for request in payload["source_requests"]
        )
        pools = {
            name: tuple(
                ProductionItem(
                    item_id=item["item_id"],
                    task=item["task"],
                    source=SourceCoordinate(**item["source"]),
                    prompt=item["prompt"],
                    gold=item["gold"],
                    canonical_answer=item["canonical_answer"],
                    stratum=item["stratum"],
                )
                for item in items
            )
            for name, items in payload["pools"].items()
        }
        generation = GenerationProtocol(**payload["generation"])
        manifest = ProductionManifest(
            task=payload["task"],
            split_seed=payload["split_seed"],
            source_requests=requests,
            pools=pools,
            exclusions=payload["exclusions"],
            generation=generation,
            model_ids=tuple(payload["model_ids"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("production manifest fields are invalid") from exc
    if manifest.to_dict() != payload:
        raise ValueError("production manifest is not a canonical frozen manifest")
    return manifest


def dataset_requests(task: str) -> tuple[DatasetRequest, ...]:
    """Return the only source requests approved for production v3."""

    normalized_task = _normalize_task(task)
    if normalized_task == "ecqa":
        return (
            DatasetRequest(ECQA_DATASET, "train", "optimization_source"),
            DatasetRequest(ECQA_DATASET, "validation", "analysis_source"),
            DatasetRequest(ECQA_DATASET, "test", "analysis_source"),
        )
    optimization = tuple(
        DatasetRequest(
            MATH_TRAIN_DATASET,
            "train",
            "optimization_source",
            configuration,
        )
        for configuration in MATH_CONFIGURATIONS
    )
    return (
        *optimization,
        DatasetRequest(ANALYSIS_DATASET, "test", "analysis_source"),
    )


def load_production_source_rows(
    task: str,
    *,
    load_dataset: Callable[..., Any],
) -> ProductionSourceRows:
    """Load every frozen source exactly once and retain public row coordinates."""

    optimization: list[Mapping[str, Any]] = []
    analysis: list[Mapping[str, Any]] = []
    for request in dataset_requests(task):
        kwargs: dict[str, Any] = {"split": request.split, "trust_remote_code": False}
        if request.configuration is None:
            rows = load_dataset(request.dataset_id, **kwargs)
        else:
            rows = load_dataset(request.dataset_id, request.configuration, **kwargs)
        destination = optimization if request.role == "optimization_source" else analysis
        for row_index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError("production datasets must yield mapping rows")
            destination.append(
                {
                    **row,
                    "_pcl_dataset_id": request.dataset_id,
                    "_pcl_configuration": request.configuration,
                    "_pcl_split": request.split,
                    "_pcl_row_index": row_index,
                }
            )
    return ProductionSourceRows(
        optimization=tuple(optimization),
        analysis=tuple(analysis),
    )


def build_production_manifest(
    task: str,
    sources: ProductionSourceRows,
    tokenizers: Mapping[str, Any],
    *,
    split_seed: int = PRODUCTION_SPLIT_SEED,
    max_tokens: int = MAX_PRODUCTION_TOKENS,
) -> ProductionManifest:
    """Filter the three-tokenizer intersection, then form the frozen disjoint pools."""

    normalized_task = _normalize_task(task)
    if isinstance(split_seed, bool) or split_seed != PRODUCTION_SPLIT_SEED:
        raise ValueError(f"production split_seed must be frozen at {PRODUCTION_SPLIT_SEED}")
    if isinstance(max_tokens, bool) or max_tokens != MAX_PRODUCTION_TOKENS:
        raise ValueError(f"production max_tokens must be frozen at {MAX_PRODUCTION_TOKENS}")
    if set(tokenizers) != _EXPECTED_TOKENIZERS:
        raise ValueError("tokenizers must contain exactly the three production model ids")
    if normalized_task == "ecqa":
        _validate_single_token_labels(tokenizers)

    requests = dataset_requests(normalized_task)
    optimization_requests = tuple(
        request for request in requests if request.role == "optimization_source"
    )
    analysis_requests = tuple(request for request in requests if request.role == "analysis_source")
    _validate_source_coverage(sources.optimization, optimization_requests, "optimization")
    _validate_source_coverage(sources.analysis, analysis_requests, "analysis")

    exclusions = {"invalid_gold": 0, "over_token_limit": 0}
    optimization = _eligible_items(
        normalized_task,
        sources.optimization,
        allowed_requests=optimization_requests,
        tokenizers=tokenizers,
        exclusions=exclusions,
    )
    analysis = _eligible_items(
        normalized_task,
        sources.analysis,
        allowed_requests=analysis_requests,
        tokenizers=tokenizers,
        exclusions=exclusions,
    )
    if len(optimization) < 192:
        raise ValueError(
            "production needs 192 eligible optimization-source rows after intersection "
            f"filtering; found {len(optimization)}"
        )
    if len(analysis) < 500:
        raise ValueError(
            "production needs 500 eligible analysis-source rows after intersection filtering; "
            f"found {len(analysis)}"
        )

    optimization_order = _stratified_order(
        optimization,
        seed=split_seed,
        namespace=f"{normalized_task}:optimization",
    )
    analysis_order = _stratified_order(
        analysis,
        seed=split_seed,
        namespace=f"{normalized_task}:analysis",
    )
    pools = {
        "optimization": tuple(optimization_order[:128]),
        "selection": tuple(optimization_order[128:192]),
        "calibration_p0": tuple(analysis_order[:32]),
        "calibration_core": tuple(analysis_order[32:200]),
        "development": tuple(analysis_order[200:300]),
        "fully_heldout": tuple(analysis_order[300:500]),
    }
    generation = GenerationProtocol(max_new_tokens=8 if normalized_task == "ecqa" else 512)
    return ProductionManifest(
        task=normalized_task,
        split_seed=split_seed,
        source_requests=requests,
        pools=pools,
        exclusions=exclusions,
        generation=generation,
        model_ids=_MODEL_IDS,
    )


def calibration_view(source: ProductionManifest) -> tuple[ProductionItem, ...]:
    """Return the 200-item derived calibration view without held-out access."""

    manifest = _require_manifest(source)
    return (*manifest.pools["calibration_p0"], *manifest.pools["calibration_core"])


def tost_selection_view(source: ProductionManifest) -> tuple[ProductionItem, ...]:
    """Return calibration plus development for the frozen 300-item TOST view."""

    manifest = _require_manifest(source)
    return (*calibration_view(manifest), *manifest.pools["development"])


def pre_heldout_selection_views(source: ProductionManifest) -> dict[str, tuple[str, ...]]:
    """Return only item ids for validated pre-held-out stage routing."""

    manifest = _require_manifest(source)
    calibration_ids = tuple(item.item_id for item in calibration_view(manifest))
    tost_ids = (*calibration_ids, *(item.item_id for item in manifest.pools["development"]))
    return {
        "training": tuple(item.item_id for item in manifest.pools["optimization"]),
        "scale_rank": calibration_ids,
        "pair_equivalence": tost_ids,
        "checkpoint": tuple(item.item_id for item in manifest.pools["selection"]),
        "repair_selection": tost_ids,
    }


def _require_manifest(source: object) -> ProductionManifest:
    if not isinstance(source, ProductionManifest):
        raise TypeError("pre-held-out views require a validated ProductionManifest")
    return source


def _normalize_task(task: str) -> TaskName:
    if task == "ecqa":
        return "ecqa"
    if task in {"math", "math500", "math-500"}:
        return "math"
    raise ValueError("production task must be 'ecqa' or 'math'")


def _validate_single_token_labels(tokenizers: Mapping[str, Any]) -> None:
    for model_id, tokenizer in tokenizers.items():
        for label in "ABCDE":
            ids = _ids(tokenizer(label, add_special_tokens=False))
            if len(ids) != 1:
                raise ValueError(
                    f"ECQA label {label} must be a single token for {model_id}; found {len(ids)}"
                )


def _request_key(request: DatasetRequest) -> tuple[str, str | None, str]:
    return request.dataset_id, request.configuration, request.split


def _row_coordinate(row: Mapping[str, Any]) -> SourceCoordinate:
    dataset_id = row.get("_pcl_dataset_id")
    configuration = row.get("_pcl_configuration")
    split = row.get("_pcl_split")
    row_index = row.get("_pcl_row_index")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("production row is missing an explicit dataset id")
    if configuration is not None and not isinstance(configuration, str):
        raise ValueError("production row configuration must be a string or null")
    if not isinstance(split, str) or not split:
        raise ValueError("production row is missing an explicit source split")
    if isinstance(row_index, bool) or not isinstance(row_index, int) or row_index < 0:
        raise ValueError("production row index must be a non-negative integer")
    return SourceCoordinate(dataset_id, configuration, split, row_index)


def _validate_source_coverage(
    rows: Sequence[Mapping[str, Any]],
    requests: Sequence[DatasetRequest],
    role: str,
) -> None:
    expected = {_request_key(request) for request in requests}
    observed = {_coordinate_key(_row_coordinate(row)) for row in rows}
    unknown = observed - expected
    missing = expected - observed
    if unknown:
        raise ValueError(f"unapproved {role} source coordinates: {sorted(unknown)!r}")
    if missing:
        raise ValueError(f"missing required {role} source coordinates: {sorted(missing)!r}")


def _coordinate_key(coordinate: SourceCoordinate) -> tuple[str, str | None, str]:
    return coordinate.dataset_id, coordinate.configuration, coordinate.split


def _eligible_items(
    task: TaskName,
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_requests: Sequence[DatasetRequest],
    tokenizers: Mapping[str, Any],
    exclusions: dict[str, int],
) -> list[ProductionItem]:
    allowed = {_request_key(request) for request in allowed_requests}
    result: list[ProductionItem] = []
    seen_ids: set[str] = set()
    for row in rows:
        coordinate = _row_coordinate(row)
        if _coordinate_key(coordinate) not in allowed:
            raise ValueError(f"unapproved production source coordinate: {coordinate}")
        item = _parse_item(task, row, coordinate)
        if item is None:
            exclusions["invalid_gold"] += 1
            continue
        if item.item_id in seen_ids:
            raise ValueError(f"duplicate production source coordinate: {item.item_id}")
        seen_ids.add(item.item_id)
        if not _within_all_token_limits(item, tokenizers):
            exclusions["over_token_limit"] += 1
            continue
        result.append(item)
    return result


def _parse_item(
    task: TaskName,
    row: Mapping[str, Any],
    coordinate: SourceCoordinate,
) -> ProductionItem | None:
    item_id = _item_id(task, coordinate)
    if task == "ecqa":
        question = _clean_text(row.get("q_text", row.get("question")))
        options = [
            _clean_text(row.get(f"q_op{index}", row.get(f"option_{index}")))
            for index in range(1, 6)
        ]
        answer = _clean_text(row.get("q_ans", row.get("answer")))
        if not question or not answer or any(not option for option in options):
            return None
        matching = [index for index, option in enumerate(options) if option == answer]
        if len(matching) == 1:
            answer_index = matching[0]
        elif answer in set("ABCDE"):
            answer_index = ord(answer) - ord("A")
        else:
            return None
        label = "ABCDE"[answer_index]
        prompt = question + "\n" + "\n".join(
            f"{letter}. {option}" for letter, option in zip("ABCDE", options, strict=True)
        )
        prompt += "\nReturn exactly one answer letter from A to E."
        return ProductionItem(item_id, "ecqa", coordinate, prompt, label, label, label)

    problem = _clean_text(row.get("problem"))
    solution = _clean_text(row.get("solution"))
    answer = _clean_text(row.get("answer")) or _extract_boxed_answer(solution)
    if not problem or not solution or not answer:
        return None
    try:
        canonical_answer = validate_canonical_answer("math", answer)
    except ValueError:
        return None
    gold = _math_gold(solution, canonical_answer)
    if gold is None:
        return None
    prompt = f"{problem}\n\n{MATH_USER_INSTRUCTION}"
    return ProductionItem(
        item_id=item_id,
        task="math",
        source=coordinate,
        prompt=prompt,
        gold=gold,
        canonical_answer=canonical_answer,
        stratum=_math_stratum(row),
    )


def _item_id(task: TaskName, coordinate: SourceCoordinate) -> str:
    configuration = coordinate.configuration or "default"
    return (
        f"{task}:{coordinate.dataset_id}:{configuration}:{coordinate.split}:"
        f"{coordinate.row_index:06d}"
    )


def _math_stratum(row: Mapping[str, Any]) -> str:
    components = [
        (name, _clean_text(row.get(name))) for name in ("subject", "type", "level")
    ]
    present = [f"{name}={value}" for name, value in components if value]
    return "|".join(present) if present else "unspecified"


def _math_gold(solution: str, canonical_answer: str) -> str | None:
    marker = re.search(r"(?:^|\n)[ \t]*Final Answer:[ \t]*(.+?)[ \t]*\Z", solution)
    if marker is not None:
        return solution if marker.group(1).strip() == canonical_answer else None
    return solution.rstrip() + f"\nFinal Answer: {canonical_answer}"


def _extract_boxed_answer(solution: str) -> str:
    starts = [match.start() for match in re.finditer(r"\\boxed\s*\{", solution)]
    for start in reversed(starts):
        brace = solution.find("{", start)
        depth = 0
        for index in range(brace, len(solution)):
            character = solution[index]
            if character == "{" and not _escaped(solution, index):
                depth += 1
            elif character == "}" and not _escaped(solution, index):
                depth -= 1
                if depth == 0:
                    return solution[brace + 1 : index].strip()
        return ""
    return ""


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _within_all_token_limits(
    item: ProductionItem,
    tokenizers: Mapping[str, Any],
) -> bool:
    for model_id, tokenizer in tokenizers.items():
        rendered = render_supervised_prompt(tokenizer, model_id, item.prompt, item.gold)
        if len(_ids(tokenizer(rendered, add_special_tokens=False))) > MAX_PRODUCTION_TOKENS:
            return False
    return True


def _ids(encoded: Any) -> list[int]:
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise ValueError("tokenizer must return input_ids")
    values = encoded["input_ids"]
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, list) and values and isinstance(values[0], list):
        if len(values) != 1:
            raise ValueError("tokenizer must encode one sequence")
        values = values[0]
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise ValueError("tokenizer input_ids must be a list of integers")
    return [int(value) for value in values]


def _stratified_order(
    items: Sequence[ProductionItem],
    *,
    seed: int,
    namespace: str,
) -> list[ProductionItem]:
    groups: dict[str, list[ProductionItem]] = {}
    ordered_sources = sorted(
        items,
        key=lambda item: (
            item.source.dataset_id,
            item.source.configuration or "",
            item.source.split,
            item.source.row_index,
        ),
    )
    for item in ordered_sources:
        groups.setdefault(item.stratum, []).append(item)
    for stratum, values in groups.items():
        random.Random(f"{seed}:{namespace}:{stratum}").shuffle(values)

    result: list[ProductionItem] = []
    positions = {stratum: 0 for stratum in groups}
    while len(result) < len(items):
        progressed = False
        for stratum in sorted(groups):
            position = positions[stratum]
            if position < len(groups[stratum]):
                result.append(groups[stratum][position])
                positions[stratum] += 1
                progressed = True
        if not progressed:
            break
    return result


def _snapshot_pools(pools: Mapping[str, object]) -> dict[str, tuple[ProductionItem, ...]]:
    if not isinstance(pools, Mapping):
        raise TypeError("production pools must be a mapping")
    snapshot: dict[str, tuple[ProductionItem, ...]] = {}
    for name, values in pools.items():
        if not isinstance(name, str):
            raise TypeError("production pool names must be strings")
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError(f"production pool {name} must be a sequence")
        snapshot[name] = tuple(values)
    return snapshot


def _snapshot_exclusions(exclusions: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(exclusions, Mapping):
        raise TypeError("production exclusions must be a mapping")
    snapshot = dict(exclusions)
    for name, count in snapshot.items():
        if not isinstance(name, str):
            raise TypeError("production exclusion names must be strings")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("production exclusion counts must be non-negative integers")
    return snapshot


def _validate_pools(
    pools: Mapping[str, tuple[ProductionItem, ...]],
    *,
    task: TaskName,
) -> None:
    if set(pools) != set(_POOL_COUNTS):
        raise ValueError("production pools must use exactly the frozen pool names")
    seen_objects: set[int] = set()
    seen_item_ids: set[str] = set()
    seen_sources: set[SourceCoordinate] = set()
    for name, expected_count in _POOL_COUNTS.items():
        items = pools[name]
        if len(items) != expected_count:
            raise ValueError(f"production pool {name} must contain {expected_count} items")
        for item in items:
            if not isinstance(item, ProductionItem):
                raise TypeError(f"production pool {name} must contain ProductionItem records")
            if id(item) in seen_objects:
                raise ValueError(f"cross-pool object alias detected for {item.item_id}")
            if item.item_id in seen_item_ids:
                raise ValueError(f"cross-pool item id alias detected for {item.item_id}")
            if item.source in seen_sources:
                raise ValueError(f"cross-pool source coordinate alias detected for {item.source}")
            if item.task != task:
                raise ValueError(f"production item task mismatch for {item.item_id}")
            canonical_answer = validate_canonical_answer(item.task, item.canonical_answer)
            if canonical_answer != item.canonical_answer:
                raise ValueError(
                    f"production item canonical answer is not normalized: {item.item_id}"
                )
            seen_objects.add(id(item))
            seen_item_ids.add(item.item_id)
            seen_sources.add(item.source)


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""
