"""Deterministic data and template layer for the three-model white-box Pilot."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from promptcontrollab.files import write_json
from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    render_supervised_prompt,
)

ECQA_DATASET = "yangdong/ecqa"
MATH_TRAIN_DATASET = "EleutherAI/hendrycks_math"
ANALYSIS_DATASET = "HuggingFaceH4/MATH-500"
PILOT_SPLIT_SEED = 20260826
MAX_PILOT_TOKENS = 4096

_MATH_CONFIGURATIONS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
_EXPECTED_TOKENIZERS = {GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID}
_FORBIDDEN_SOURCE_ROLES = {"development", "fully_held_out", "fully-held-out"}

TaskName = Literal["ecqa", "math"]


@dataclass(frozen=True)
class DatasetRequest:
    """One allowed public Pilot source request."""

    dataset_id: str
    split: str
    role: str
    configuration: str | None = None


@dataclass(frozen=True)
class PilotSourceRows:
    """Already-loaded source rows with explicit non-production roles."""

    optimization: Sequence[Mapping[str, Any]]
    analysis: Sequence[Mapping[str, Any]]
    optimization_split: str
    analysis_split: str


@dataclass(frozen=True)
class GenerationProtocol:
    """Fixed greedy generation boundary for one task."""

    max_new_tokens: int
    do_sample: bool = False
    num_beams: int = 1


@dataclass(frozen=True)
class PilotItem:
    """A shared row-index item selected after three-tokenizer filtering."""

    item_id: str
    task: TaskName
    source_split: str
    row_index: int
    prompt: str
    gold: str
    answer: str
    stratum: str


@dataclass(frozen=True)
class PilotManifest:
    """The complete non-production item manifest for one Pilot task."""

    task: TaskName
    split_seed: int
    pools: Mapping[str, tuple[PilotItem, ...]]
    exclusions: Mapping[str, int]
    generation: GenerationProtocol
    model_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready manifest without adding hidden data roles."""

        return {
            "task": self.task,
            "split_seed": self.split_seed,
            "pools": {
                name: [asdict(item) for item in items] for name, items in self.pools.items()
            },
            "exclusions": dict(self.exclusions),
            "generation": asdict(self.generation),
            "model_ids": list(self.model_ids),
            "boundary": (
                "Pilot compatibility data only; no development or fully held-out items are "
                "loaded or represented."
            ),
        }

    def write(self, path: Path) -> None:
        """Write the normalized row-index manifest."""

        write_json(path, self.to_dict())


def select_longest_supervised_item(
    manifest: PilotManifest,
    *,
    supervised_token_count: Callable[[PilotItem], int],
) -> PilotItem:
    """Select the longest encoded item, preserving frozen manifest order on ties."""

    selected: PilotItem | None = None
    selected_count = -1
    for items in manifest.pools.values():
        for item in items:
            token_count = supervised_token_count(item)
            if (
                isinstance(token_count, bool)
                or not isinstance(token_count, int)
                or token_count <= 0
            ):
                raise ValueError("supervised token count must be a positive integer")
            if token_count > selected_count:
                selected = item
                selected_count = token_count
    if selected is None:
        raise ValueError("runtime profile manifest contains no items")
    return selected


def dataset_requests(task: str) -> tuple[DatasetRequest, ...]:
    """Return the only dataset requests the Pilot data loader may issue."""

    if task == "ecqa":
        return (
            DatasetRequest(ECQA_DATASET, "train", "optimization_source"),
            DatasetRequest(ECQA_DATASET, "validation", "analysis_calibration"),
            DatasetRequest(ECQA_DATASET, "test", "analysis_calibration"),
        )
    if task == "math":
        optimization = tuple(
            DatasetRequest(
                MATH_TRAIN_DATASET,
                "train",
                "optimization_source",
                configuration,
            )
            for configuration in _MATH_CONFIGURATIONS
        )
        return (
            *optimization,
            DatasetRequest(ANALYSIS_DATASET, "test", "analysis_calibration"),
        )
    raise ValueError("Pilot task must be 'ecqa' or 'math'")


def load_pilot_source_rows(
    task: str,
    *,
    load_dataset: Callable[..., Any],
) -> PilotSourceRows:
    """Load only approved optimization and calibration sources with no hidden fallback."""

    optimization: list[Mapping[str, Any]] = []
    analysis: list[Mapping[str, Any]] = []
    for request in dataset_requests(task):
        kwargs: dict[str, Any] = {
            "split": request.split,
            "trust_remote_code": False,
        }
        if request.configuration is None:
            rows = load_dataset(request.dataset_id, **kwargs)
        else:
            rows = load_dataset(request.dataset_id, request.configuration, **kwargs)
        destination = optimization if request.role == "optimization_source" else analysis
        source_name = (
            f"{request.dataset_id}:{request.configuration or 'default'}:{request.split}"
        )
        for row_index, row in enumerate(rows):
            normalized_row = dict(row)
            normalized_row["_pcl_source_split"] = source_name
            normalized_row["_pcl_row_index"] = row_index
            destination.append(normalized_row)
    if task == "ecqa":
        return PilotSourceRows(
            optimization=optimization,
            analysis=analysis,
            optimization_split="train",
            analysis_split="validation_test_calibration",
        )
    return PilotSourceRows(
        optimization=optimization,
        analysis=analysis,
        optimization_split="hendrycks_math_train",
        analysis_split="math500_calibration",
    )


def build_pilot_manifest(
    task: str,
    sources: PilotSourceRows,
    tokenizers: Mapping[str, Any],
    *,
    split_seed: int = PILOT_SPLIT_SEED,
    max_tokens: int = MAX_PILOT_TOKENS,
) -> PilotManifest:
    """Filter the shared tokenizer intersection, then make fixed disjoint pools."""

    normalized_task = _normalize_task(task)
    if set(tokenizers) != _EXPECTED_TOKENIZERS:
        raise ValueError("tokenizers must contain exactly the three registered Pilot model ids")
    for source_role in (sources.optimization_split, sources.analysis_split):
        lowered = source_role.lower()
        if any(forbidden in lowered for forbidden in _FORBIDDEN_SOURCE_ROLES):
            raise ValueError(f"forbidden Pilot source role: {source_role}")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if normalized_task == "ecqa":
        _validate_single_token_labels(tokenizers)

    exclusions = {"gold_unavailable": 0, "too_long": 0}
    optimization = _eligible_items(
        normalized_task,
        sources.optimization,
        source_split=sources.optimization_split,
        tokenizers=tokenizers,
        max_tokens=max_tokens,
        exclusions=exclusions,
    )
    analysis = _eligible_items(
        normalized_task,
        sources.analysis,
        source_split=sources.analysis_split,
        tokenizers=tokenizers,
        max_tokens=max_tokens,
        exclusions=exclusions,
    )
    if len(optimization) < 192:
        raise ValueError(
            f"Pilot needs 192 eligible optimization-source rows after intersection filtering; "
            f"found {len(optimization)}"
        )
    if len(analysis) < 96:
        raise ValueError(
            "Pilot needs 96 eligible analysis-calibration rows after intersection filtering; "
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
        "p0": tuple(analysis_order[:16]),
        "crossfit": tuple(analysis_order[16:56]),
        "pseudo_heldout": tuple(analysis_order[56:96]),
    }
    _validate_disjoint_pools(pools)
    generation = GenerationProtocol(max_new_tokens=8 if normalized_task == "ecqa" else 512)
    return PilotManifest(
        task=normalized_task,
        split_seed=int(split_seed),
        pools=pools,
        exclusions=exclusions,
        generation=generation,
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )


def _normalize_task(task: str) -> TaskName:
    if task == "ecqa":
        return "ecqa"
    if task in {"math", "math500", "math-500"}:
        return "math"
    raise ValueError("Pilot task must be 'ecqa' or 'math'")


def _validate_single_token_labels(tokenizers: Mapping[str, Any]) -> None:
    for model_id, tokenizer in tokenizers.items():
        for label in "ABCDE":
            encoded = tokenizer(label, add_special_tokens=False)
            ids = _ids(encoded)
            if len(ids) != 1:
                raise ValueError(
                    f"ECQA label {label} must be a single token for {model_id}; found {len(ids)}"
                )


def _eligible_items(
    task: TaskName,
    rows: Sequence[Mapping[str, Any]],
    *,
    source_split: str,
    tokenizers: Mapping[str, Any],
    max_tokens: int,
    exclusions: dict[str, int],
) -> list[PilotItem]:
    result: list[PilotItem] = []
    for row_index, row in enumerate(rows):
        item_source_split = row.get("_pcl_source_split", source_split)
        item_row_index = row.get("_pcl_row_index", row_index)
        if not isinstance(item_source_split, str) or not item_source_split:
            raise ValueError("Pilot source metadata contains an invalid source split")
        if (
            not isinstance(item_row_index, int)
            or isinstance(item_row_index, bool)
            or item_row_index < 0
        ):
            raise ValueError("Pilot source metadata contains an invalid row index")
        item = _parse_item(
            task,
            row,
            source_split=item_source_split,
            row_index=item_row_index,
        )
        if item is None:
            exclusions["gold_unavailable"] += 1
            continue
        if not _within_all_token_limits(item, tokenizers, max_tokens=max_tokens):
            exclusions["too_long"] += 1
            continue
        result.append(item)
    return result


def _parse_item(
    task: TaskName,
    row: Mapping[str, Any],
    *,
    source_split: str,
    row_index: int,
) -> PilotItem | None:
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
        if len(matching) != 1:
            if answer.upper() in set("ABCDE"):
                answer_index = ord(answer.upper()) - ord("A")
            else:
                return None
        else:
            answer_index = matching[0]
        if not 0 <= answer_index < 5:
            return None
        label = "ABCDE"[answer_index]
        prompt = question + "\n" + "\n".join(
            f"{letter}. {option}" for letter, option in zip("ABCDE", options, strict=True)
        )
        prompt += "\nReturn exactly one answer letter from A to E."
        return PilotItem(
            item_id=f"ecqa:{source_split}:{row_index:06d}",
            task="ecqa",
            source_split=source_split,
            row_index=row_index,
            prompt=prompt,
            gold=label,
            answer=label,
            stratum=label,
        )

    problem = _clean_text(row.get("problem"))
    solution = _clean_text(row.get("solution"))
    answer = _clean_text(row.get("answer")) or _extract_boxed_answer(solution)
    if not problem or not solution or not answer:
        return None
    stratum = (
        _clean_text(row.get("subject"))
        or _clean_text(row.get("type"))
        or _clean_text(row.get("level"))
        or "unspecified"
    )
    gold = solution.rstrip() + f"\nFinal Answer: {answer}"
    return PilotItem(
        item_id=f"math:{source_split}:{row_index:06d}",
        task="math",
        source_split=source_split,
        row_index=row_index,
        prompt=problem,
        gold=gold,
        answer=answer,
        stratum=stratum,
    )


def _within_all_token_limits(
    item: PilotItem,
    tokenizers: Mapping[str, Any],
    *,
    max_tokens: int,
) -> bool:
    for model_id, tokenizer in tokenizers.items():
        rendered = render_supervised_prompt(
            tokenizer,
            model_id,
            item.prompt,
            item.gold,
        )
        if len(_ids(tokenizer(rendered, add_special_tokens=False))) > max_tokens:
            return False
    return True


def _stratified_order(
    items: Sequence[PilotItem],
    *,
    seed: int,
    namespace: str,
) -> list[PilotItem]:
    groups: dict[str, list[PilotItem]] = {}
    for item in items:
        groups.setdefault(item.stratum, []).append(item)
    for stratum, values in groups.items():
        generator = random.Random(f"{seed}:{namespace}:{stratum}")
        generator.shuffle(values)

    ordered: list[PilotItem] = []
    positions = {stratum: 0 for stratum in groups}
    strata = sorted(groups)
    while len(ordered) < len(items):
        progressed = False
        for stratum in strata:
            position = positions[stratum]
            if position < len(groups[stratum]):
                ordered.append(groups[stratum][position])
                positions[stratum] += 1
                progressed = True
        if not progressed:
            break
    return ordered


def _validate_disjoint_pools(pools: Mapping[str, tuple[PilotItem, ...]]) -> None:
    seen: set[str] = set()
    for name, items in pools.items():
        if name in _FORBIDDEN_SOURCE_ROLES:
            raise ValueError(f"forbidden Pilot pool: {name}")
        for item in items:
            if item.item_id in seen:
                raise ValueError(f"Pilot item appears in more than one pool: {item.item_id}")
            seen.add(item.item_id)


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
    if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
        raise ValueError("tokenizer input_ids must be a list of integers")
    return [int(value) for value in values]


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _extract_boxed_answer(solution: str) -> str:
    starts = [match.start() for match in re.finditer(r"\\boxed\s*\{", solution)]
    for start in reversed(starts):
        brace = solution.find("{", start)
        depth = 0
        for index in range(brace, len(solution)):
            if solution[index] == "{":
                depth += 1
            elif solution[index] == "}":
                depth -= 1
                if depth == 0:
                    return solution[brace + 1 : index].strip()
    simple: list[str] = re.findall(r"\\boxed\s+([^\s.$]+)", solution)
    return simple[-1].strip() if simple else ""
