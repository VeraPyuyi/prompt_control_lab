from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_pilot_data import (
    PilotSourceRows,
    build_pilot_manifest,
)
from promptcontrollab.prompt_control_production_data import (
    ANALYSIS_DATASET,
    ECQA_DATASET,
    MATH_CONFIGURATIONS,
    MATH_TRAIN_DATASET,
    MATH_USER_INSTRUCTION,
    MAX_PRODUCTION_TOKENS,
    PRODUCTION_SPLIT_SEED,
    ProductionManifest,
    ProductionSourceRows,
    build_production_manifest,
    calibration_view,
    dataset_requests,
    load_production_source_rows,
    pre_heldout_selection_views,
    read_production_manifest,
    tost_selection_view,
)


class LengthTokenizer:
    all_special_ids: ClassVar[list[int]] = [0]

    def __init__(self, *, multi_token_labels: bool = False) -> None:
        self.multi_token_labels = multi_token_labels

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        **_: Any,
    ) -> Any:
        if enable_thinking is True:
            raise AssertionError("thinking must remain off")
        rendered = "<U>" + messages[0]["content"] + "</U>"
        if len(messages) > 1:
            rendered += "<A>" + messages[1]["content"] + "</A>"
        elif add_generation_prompt:
            rendered += "<A>"
        if tokenize:
            return self(rendered, add_special_tokens=False)["input_ids"]
        return rendered

    def __call__(self, text: str, *, add_special_tokens: bool = False, **_: Any) -> dict[str, Any]:
        del add_special_tokens
        if self.multi_token_labels and text in set("ABCDE"):
            return {"input_ids": [1, 2]}
        return {"input_ids": list(range(len(text)))}


def _tokenizers() -> dict[str, LengthTokenizer]:
    return {
        GRANITE_MODEL_ID: LengthTokenizer(),
        MINISTRAL_MODEL_ID: LengthTokenizer(),
        QWEN_MODEL_ID: LengthTokenizer(),
    }


def _tag(
    row: Mapping[str, Any],
    *,
    dataset_id: str,
    split: str,
    row_index: int,
    configuration: str | None = None,
) -> dict[str, Any]:
    return {
        **row,
        "_pcl_dataset_id": dataset_id,
        "_pcl_configuration": configuration,
        "_pcl_split": split,
        "_pcl_row_index": row_index,
    }


def _ecqa_rows(count: int, *, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(count):
        options = [f"option-{index}-{label}" for label in "ABCDE"]
        answer_index = index % 5
        rows.append(
            _tag(
                {
                    "q_text": f"question {split} {index}",
                    "q_op1": options[0],
                    "q_op2": options[1],
                    "q_op3": options[2],
                    "q_op4": options[3],
                    "q_op5": options[4],
                    "q_ans": options[answer_index],
                },
                dataset_id=ECQA_DATASET,
                split=split,
                row_index=index,
            )
        )
    return rows


def _math_rows(
    count: int,
    *,
    dataset_id: str,
    split: str,
    configuration: str | None,
) -> list[dict[str, Any]]:
    return [
        _tag(
            {
                "problem": f"Compute {index}+1.",
                "solution": f"Adding gives \\boxed{{{index + 1}}}.",
                "answer": str(index + 1),
                "subject": "algebra",
                "type": "arithmetic",
                "level": "Level 1" if index % 2 else "Level 2",
            },
            dataset_id=dataset_id,
            split=split,
            row_index=index,
            configuration=configuration,
        )
        for index in range(count)
    ]


def _all_math_train_rows(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base, remainder = divmod(count, len(MATH_CONFIGURATIONS))
    for position, configuration in enumerate(MATH_CONFIGURATIONS):
        rows.extend(
            _math_rows(
                base + (1 if position < remainder else 0),
                dataset_id=MATH_TRAIN_DATASET,
                split="train",
                configuration=configuration,
            )
        )
    return rows


def test_production_dataset_requests_and_loader_use_only_frozen_official_sources() -> None:
    ecqa = dataset_requests("ecqa")
    math = dataset_requests("math")

    ecqa_coordinates = [
        (request.dataset_id, request.configuration, request.split, request.role)
        for request in ecqa
    ]
    assert ecqa_coordinates == [
        (ECQA_DATASET, None, "train", "optimization_source"),
        (ECQA_DATASET, None, "validation", "analysis_source"),
        (ECQA_DATASET, None, "test", "analysis_source"),
    ]
    assert [request.configuration for request in math[:-1]] == list(MATH_CONFIGURATIONS)
    assert all(request.dataset_id == MATH_TRAIN_DATASET for request in math[:-1])
    assert (math[-1].dataset_id, math[-1].split, math[-1].role) == (
        ANALYSIS_DATASET,
        "test",
        "analysis_source",
    )

    calls: list[tuple[str, tuple[str, ...], str]] = []

    def fake_loader(dataset_id: str, *args: str, **kwargs: Any) -> list[dict[str, str]]:
        calls.append((dataset_id, args, kwargs["split"]))
        return [{"origin": "row"}]

    sources = load_production_source_rows("ecqa", load_dataset=fake_loader)
    assert calls == [
        (ECQA_DATASET, (), "train"),
        (ECQA_DATASET, (), "validation"),
        (ECQA_DATASET, (), "test"),
    ]
    assert sources.optimization[0]["_pcl_dataset_id"] == ECQA_DATASET
    assert sources.analysis[0]["_pcl_split"] == "validation"
    assert sources.analysis[1]["_pcl_split"] == "test"


def test_manifest_has_exact_disjoint_pools_reproducible_ids_and_derived_views() -> None:
    sources = ProductionSourceRows(
        optimization=_ecqa_rows(230, split="train"),
        analysis=[*_ecqa_rows(280, split="validation"), *_ecqa_rows(280, split="test")],
    )

    first = build_production_manifest("ecqa", sources, _tokenizers())
    second = build_production_manifest("ecqa", sources, _tokenizers())

    assert first == second
    assert first.split_seed == PRODUCTION_SPLIT_SEED == 20260828
    assert {name: len(items) for name, items in first.pools.items()} == {
        "optimization": 128,
        "selection": 64,
        "calibration_p0": 32,
        "calibration_core": 168,
        "development": 100,
        "fully_heldout": 200,
    }
    assert len(calibration_view(first)) == 200
    assert len(tost_selection_view(first)) == 300
    all_items = [item for items in first.pools.values() for item in items]
    assert len({item.item_id for item in all_items}) == 692
    assert {item.stratum for item in all_items} == set("ABCDE")
    assert all(item.item_id.endswith(f":{item.source.row_index:06d}") for item in all_items)


def test_production_manifest_round_trips_as_canonical_worker_asset(tmp_path: Path) -> None:
    sources = ProductionSourceRows(
        optimization=_ecqa_rows(192, split="train"),
        analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(250, split="test")],
    )
    manifest = build_production_manifest("ecqa", sources, _tokenizers())
    path = tmp_path / "ecqa.json"
    manifest.write(path)

    assert read_production_manifest(path) == manifest


def test_filtering_is_intersection_first_and_fails_closed_without_exact_counts() -> None:
    optimization = _ecqa_rows(194, split="train")
    analysis = [*_ecqa_rows(251, split="validation"), *_ecqa_rows(251, split="test")]
    optimization[0]["q_text"] = "x" * (MAX_PRODUCTION_TOKENS + 1)
    optimization[1]["q_ans"] = "not-an-option"
    analysis[0]["q_text"] = "x" * (MAX_PRODUCTION_TOKENS + 1)
    analysis[1]["q_ans"] = "not-an-option"

    manifest = build_production_manifest(
        "ecqa",
        ProductionSourceRows(optimization=optimization, analysis=analysis),
        _tokenizers(),
    )
    assert manifest.exclusions == {"invalid_gold": 2, "over_token_limit": 2}
    excluded_ids = {
        f"ecqa:{ECQA_DATASET}:default:train:000000",
        f"ecqa:{ECQA_DATASET}:default:train:000001",
        f"ecqa:{ECQA_DATASET}:default:validation:000000",
        f"ecqa:{ECQA_DATASET}:default:validation:000001",
    }
    assert excluded_ids.isdisjoint(
        item.item_id for items in manifest.pools.values() for item in items
    )

    bad_tokenizers = _tokenizers()
    bad_tokenizers[QWEN_MODEL_ID] = LengthTokenizer(multi_token_labels=True)
    with pytest.raises(ValueError, match="single token"):
        build_production_manifest(
            "ecqa",
            ProductionSourceRows(optimization=optimization, analysis=analysis),
            bad_tokenizers,
        )

    with pytest.raises(ValueError, match="500 eligible analysis-source rows"):
        build_production_manifest(
            "ecqa",
            ProductionSourceRows(
                optimization=_ecqa_rows(192, split="train"),
                analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(249, split="test")],
            ),
            _tokenizers(),
        )


def test_production_math_prompt_and_gold_are_new_while_pilot_prompt_is_unchanged() -> None:
    production = build_production_manifest(
        "math",
        ProductionSourceRows(
            optimization=_all_math_train_rows(192),
            analysis=_math_rows(
                500,
                dataset_id=ANALYSIS_DATASET,
                split="test",
                configuration=None,
            ),
        ),
        _tokenizers(),
    )
    sample = production.pools["optimization"][0]
    assert sample.prompt.endswith(MATH_USER_INSTRUCTION)
    assert "Provide the full solution" in sample.prompt
    assert sample.gold.count("Final Answer:") == 1
    assert sample.gold.rstrip().endswith(f"Final Answer: {sample.canonical_answer}")
    assert all(part in sample.stratum for part in ("algebra", "arithmetic", "Level"))
    assert production.generation.max_new_tokens == 512
    assert production.generation.do_sample is False
    assert production.generation.num_beams == 1

    pilot_rows = [
        {
            "problem": f"Compute {index}+1.",
            "solution": f"Adding gives \\boxed{{{index + 1}}}.",
            "answer": str(index + 1),
            "subject": "algebra",
        }
        for index in range(200)
    ]
    pilot = build_pilot_manifest(
        "math",
        PilotSourceRows(
            optimization=pilot_rows,
            analysis=pilot_rows[:100],
            optimization_split="train",
            analysis_split="math500_calibration",
        ),
        _tokenizers(),
    )
    assert MATH_USER_INSTRUCTION not in pilot.pools["optimization"][0].prompt


def test_math_full_supervision_and_canonical_answer_are_separate_for_scoring() -> None:
    from promptcontrollab.prompt_control_behavior import score_behavior

    optimization = _all_math_train_rows(192)
    optimization[0]["solution"] = (
        r"An intermediate attempt gives \boxed{1}, but correction gives \boxed{2}."
    )
    optimization[0]["answer"] = "2"
    manifest = build_production_manifest(
        "math",
        ProductionSourceRows(
            optimization=optimization,
            analysis=_math_rows(
                500,
                dataset_id=ANALYSIS_DATASET,
                split="test",
                configuration=None,
            ),
        ),
        _tokenizers(),
    )
    item_id = f"math:{MATH_TRAIN_DATASET}:algebra:train:000000"
    item = next(
        item
        for pool_name in ("optimization", "selection")
        for item in manifest.pools[pool_name]
        if item.item_id == item_id
    )

    assert item.canonical_answer == "2"
    assert item.gold.startswith(r"An intermediate attempt gives \boxed{1}")
    assert item.gold.rstrip().endswith("Final Answer: 2")
    score = score_behavior("math", "Final Answer: 2", item.canonical_answer)
    assert score.overall_behavior_risk == 0.0

    serialized = next(
        serialized
        for pool_name in ("optimization", "selection")
        for serialized in manifest.to_dict()["pools"][pool_name]
        if serialized["item_id"] == item_id
    )
    assert serialized["canonical_answer"] == "2"
    assert "answer" not in serialized


def test_build_fails_closed_for_invalid_math_canonical_answer() -> None:
    optimization = _all_math_train_rows(192)
    optimization[0]["answer"] = "Infinity"

    with pytest.raises(ValueError, match="192 eligible optimization-source rows"):
        build_production_manifest(
            "math",
            ProductionSourceRows(
                optimization=optimization,
                analysis=_math_rows(
                    500,
                    dataset_id=ANALYSIS_DATASET,
                    split="test",
                    configuration=None,
                ),
            ),
            _tokenizers(),
        )


def test_manifest_serializes_coordinates_protocol_boundary_without_opaque_metadata() -> None:
    manifest = build_production_manifest(
        "ecqa",
        ProductionSourceRows(
            optimization=_ecqa_rows(192, split="train"),
            analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(250, split="test")],
        ),
        _tokenizers(),
    )

    payload = manifest.to_dict()
    first = payload["pools"]["optimization"][0]
    assert first["source"] == {
        "dataset_id": ECQA_DATASET,
        "configuration": None,
        "split": "train",
        "row_index": first["source"]["row_index"],
    }
    assert payload["model_ids"] == [GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID]
    assert payload["generation"]["decoding"] == "greedy"
    assert payload["derived_views"]["calibration"]
    assert payload["derived_views"]["tost_selection"]
    assert "fully-held-out" in payload["boundary"].lower()
    assert "canonical_answer" in first
    assert "answer" not in first
    prohibited = {"checksum", "fingerprint", "digest", "long_hex"}
    assert _walk_keys(payload).isdisjoint(prohibited)


def _copy_manifest(
    manifest: ProductionManifest,
    *,
    pools: Mapping[str, object],
    exclusions: Mapping[str, int] | None = None,
) -> ProductionManifest:
    return ProductionManifest(
        task=manifest.task,
        split_seed=manifest.split_seed,
        source_requests=manifest.source_requests,
        pools=pools,  # type: ignore[arg-type]
        exclusions=manifest.exclusions if exclusions is None else exclusions,
        generation=manifest.generation,
        model_ids=manifest.model_ids,
    )


def test_manifest_takes_immutable_nested_snapshots_and_serializes_copies() -> None:
    built = build_production_manifest(
        "ecqa",
        ProductionSourceRows(
            optimization=_ecqa_rows(192, split="train"),
            analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(250, split="test")],
        ),
        _tokenizers(),
    )
    raw_pools = {name: list(items) for name, items in built.pools.items()}
    raw_exclusions = dict(built.exclusions)
    snapshot = _copy_manifest(built, pools=raw_pools, exclusions=raw_exclusions)
    original_id = snapshot.pools["optimization"][0].item_id

    raw_pools["optimization"][0] = raw_pools["fully_heldout"][0]
    raw_pools["optimization"].append(raw_pools["fully_heldout"][1])
    raw_pools["new_pool"] = []
    raw_exclusions["invalid_gold"] = 999

    assert snapshot.pools["optimization"][0].item_id == original_id
    assert len(snapshot.pools["optimization"]) == 128
    assert "new_pool" not in snapshot.pools
    assert snapshot.exclusions["invalid_gold"] == 0
    with pytest.raises(TypeError):
        snapshot.pools["optimization"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        snapshot.pools["optimization"][0] = snapshot.pools["selection"][0]  # type: ignore[index]

    payload = snapshot.to_dict()
    payload["pools"]["optimization"].clear()
    payload["derived_views"]["calibration"].clear()
    assert len(snapshot.to_dict()["pools"]["optimization"]) == 128
    assert len(snapshot.to_dict()["derived_views"]["calibration"]) == 200


def test_manifest_rejects_cross_pool_object_and_item_id_aliases() -> None:
    built = build_production_manifest(
        "ecqa",
        ProductionSourceRows(
            optimization=_ecqa_rows(192, split="train"),
            analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(250, split="test")],
        ),
        _tokenizers(),
    )
    object_alias = {name: list(items) for name, items in built.pools.items()}
    object_alias["selection"][0] = object_alias["optimization"][0]
    with pytest.raises(ValueError, match="object alias"):
        _copy_manifest(built, pools=object_alias)

    id_alias = {name: list(items) for name, items in built.pools.items()}
    id_alias["selection"][0] = replace(
        id_alias["selection"][0], item_id=id_alias["optimization"][0].item_id
    )
    with pytest.raises(ValueError, match="item id alias"):
        _copy_manifest(built, pools=id_alias)


def test_pre_heldout_selection_views_require_valid_manifest_and_return_only_ids() -> None:
    manifest = build_production_manifest(
        "ecqa",
        ProductionSourceRows(
            optimization=_ecqa_rows(192, split="train"),
            analysis=[*_ecqa_rows(250, split="validation"), *_ecqa_rows(250, split="test")],
        ),
        _tokenizers(),
    )
    views = pre_heldout_selection_views(manifest)
    heldout_ids = {item.item_id for item in manifest.pools["fully_heldout"]}
    all_view_ids = {item_id for item_ids in views.values() for item_id in item_ids}

    assert set(views) == {
        "training",
        "scale_rank",
        "pair_equivalence",
        "checkpoint",
        "repair_selection",
    }
    assert all(isinstance(item_id, str) for item_ids in views.values() for item_id in item_ids)
    assert all_view_ids.isdisjoint(heldout_ids)
    assert all("Final Answer:" not in item_id for item_id in all_view_ids)
    with pytest.raises(TypeError, match="ProductionManifest"):
        pre_heldout_selection_views(manifest.pools)  # type: ignore[arg-type]


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, Mapping):
        return {
            nested_key
            for key, nested in value.items()
            for nested_key in (str(key).lower(), *_walk_keys(nested))
        }
    if isinstance(value, list):
        return {nested_key for nested in value for nested_key in _walk_keys(nested)}
    return set()
