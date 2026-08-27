from __future__ import annotations

from typing import Any, ClassVar, cast

import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_pilot_data import (
    ANALYSIS_DATASET,
    ECQA_DATASET,
    MATH_TRAIN_DATASET,
    PILOT_SPLIT_SEED,
    PilotItem,
    PilotManifest,
    PilotSourceRows,
    build_pilot_manifest,
    dataset_requests,
    load_pilot_source_rows,
    select_longest_supervised_item,
)


class LengthTokenizer:
    all_special_ids: ClassVar[list[int]] = [0]

    def __init__(self, *, multiplier: int = 1, multi_token_labels: bool = False) -> None:
        self.multiplier = multiplier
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
            raise AssertionError("thinking must be off")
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
        if self.multi_token_labels and text in {"A", "B", "C", "D", "E"}:
            return {"input_ids": [1, 2]}
        length = len(text) * self.multiplier
        return {"input_ids": list(range(length))}


def _tokenizers(**overrides: LengthTokenizer) -> dict[str, LengthTokenizer]:
    base = {
        GRANITE_MODEL_ID: LengthTokenizer(),
        MINISTRAL_MODEL_ID: LengthTokenizer(),
        QWEN_MODEL_ID: LengthTokenizer(),
    }
    base.update(overrides)
    return base


def _ecqa_rows(count: int, *, split: str, long_at: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        question = f"question {split} {index}"
        if long_at == index:
            question = "x" * 5000
        answer_index = index % 5
        options = [f"option-{index}-{letter}" for letter in "ABCDE"]
        rows.append(
            {
                "q_text": question,
                "q_op1": options[0],
                "q_op2": options[1],
                "q_op3": options[2],
                "q_op4": options[3],
                "q_op5": options[4],
                "q_ans": options[answer_index],
            }
        )
    return rows


def _math_rows(count: int, *, split: str) -> list[dict[str, Any]]:
    return [
        {
            "problem": f"Compute {index}+1 ({split}).",
            "solution": f"Adding gives \\boxed{{{index + 1}}}.",
            "answer": str(index + 1),
            "subject": "algebra" if index % 2 else "geometry",
        }
        for index in range(count)
    ]


def test_dataset_requests_are_exact_and_never_request_formal_holdouts() -> None:
    ecqa = dataset_requests("ecqa")
    math = dataset_requests("math")

    assert {(request.dataset_id, request.split) for request in ecqa} == {
        (ECQA_DATASET, "train"),
        (ECQA_DATASET, "validation"),
        (ECQA_DATASET, "test"),
    }
    assert MATH_TRAIN_DATASET in {request.dataset_id for request in math}
    assert ANALYSIS_DATASET in {request.dataset_id for request in math}
    assert not {request.role for request in ecqa + math} & {"development", "fully_held_out"}


def test_loader_preserves_original_dataset_split_and_row_number() -> None:
    def fake_loader(dataset_id: str, *args: str, **kwargs: Any) -> list[dict[str, str]]:
        configuration = args[0] if args else "default"
        return [{"origin": f"{dataset_id}:{configuration}:{kwargs['split']}"}]

    sources = load_pilot_source_rows("ecqa", load_dataset=fake_loader)

    assert sources.optimization[0]["_pcl_source_split"] == f"{ECQA_DATASET}:default:train"
    assert sources.optimization[0]["_pcl_row_index"] == 0
    assert [row["_pcl_source_split"] for row in sources.analysis] == [
        f"{ECQA_DATASET}:default:validation",
        f"{ECQA_DATASET}:default:test",
    ]


def test_manifest_counts_disjointness_row_ids_and_reproducibility() -> None:
    sources = PilotSourceRows(
        optimization=_ecqa_rows(230, split="train"),
        analysis=_ecqa_rows(130, split="analysis"),
        optimization_split="train",
        analysis_split="validation_test_calibration",
    )
    first = build_pilot_manifest("ecqa", sources, _tokenizers())
    second = build_pilot_manifest("ecqa", sources, _tokenizers())

    assert first.split_seed == PILOT_SPLIT_SEED
    assert first == second
    assert {name: len(items) for name, items in first.pools.items()} == {
        "optimization": 128,
        "selection": 64,
        "p0": 16,
        "crossfit": 40,
        "pseudo_heldout": 40,
    }
    all_ids = [item.item_id for pool in first.pools.values() for item in pool]
    assert len(all_ids) == len(set(all_ids))
    assert all(item.item_id.startswith("ecqa:") for pool in first.pools.values() for item in pool)
    assert not set(first.pools) & {"development", "fully_held_out"}
    assert {item.gold for pool in first.pools.values() for item in pool} == set("ABCDE")


def test_intersection_filter_runs_before_sampling_for_length_and_gold() -> None:
    optimization = _ecqa_rows(195, split="train", long_at=0)
    optimization.append({"q_text": "bad", "q_op1": "one", "q_ans": "missing"})
    analysis = _ecqa_rows(97, split="analysis", long_at=0)
    sources = PilotSourceRows(
        optimization=optimization,
        analysis=analysis,
        optimization_split="train",
        analysis_split="validation_test_calibration",
    )

    manifest = build_pilot_manifest("ecqa", sources, _tokenizers())
    selected_indexes = {
        item.row_index
        for pool in manifest.pools.values()
        for item in pool
        if item.source_split == "train"
    }
    assert 0 not in selected_indexes
    assert 195 not in selected_indexes
    assert manifest.exclusions["too_long"] == 2
    assert manifest.exclusions["gold_unavailable"] == 1

    bad_tokenizers = _tokenizers()
    bad_tokenizers[QWEN_MODEL_ID] = LengthTokenizer(multi_token_labels=True)
    with pytest.raises(ValueError, match="single token"):
        build_pilot_manifest("ecqa", sources, bad_tokenizers)


def test_math_target_is_full_solution_with_final_answer_and_greedy_limits() -> None:
    sources = PilotSourceRows(
        optimization=_math_rows(200, split="train"),
        analysis=_math_rows(100, split="analysis"),
        optimization_split="train",
        analysis_split="math500_calibration",
    )
    manifest = build_pilot_manifest("math", sources, _tokenizers())
    sample = manifest.pools["optimization"][0]

    assert "Adding gives" in sample.gold
    assert sample.gold.rstrip().endswith(f"Final Answer: {sample.answer}")
    assert manifest.generation.do_sample is False
    assert manifest.generation.num_beams == 1
    assert manifest.generation.max_new_tokens == 512


def test_manifest_rejects_missing_exact_tokenizer_set_and_forbidden_source_roles() -> None:
    sources = PilotSourceRows(
        optimization=_ecqa_rows(230, split="train"),
        analysis=_ecqa_rows(130, split="analysis"),
        optimization_split="train",
        analysis_split="fully_held_out",
    )
    tokenizers = _tokenizers()
    tokenizers.pop(QWEN_MODEL_ID)
    with pytest.raises(ValueError, match="exactly the three"):
        build_pilot_manifest("ecqa", sources, tokenizers)

    with pytest.raises(ValueError, match="forbidden"):
        build_pilot_manifest("ecqa", sources, _tokenizers())


def test_runtime_profile_selector_uses_longest_item_with_manifest_order_ties() -> None:
    def item(item_id: str, prompt: str) -> PilotItem:
        return PilotItem(item_id, "ecqa", "calibration", 0, prompt, "A", "A", "A")

    first_longest = item("first-longest", "xxxx")
    later_tie = item("later-tie", "yyyy")
    manifest = PilotManifest(
        task="ecqa",
        split_seed=PILOT_SPLIT_SEED,
        pools={
            "optimization": (item("short", "x"), first_longest),
            "selection": (later_tie,),
            "p0": (),
            "crossfit": (),
            "pseudo_heldout": (),
        },
        exclusions={},
        generation=type("Generation", (), {"max_new_tokens": 8})(),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )

    selected = select_longest_supervised_item(
        manifest,
        supervised_token_count=lambda candidate: len(candidate.prompt),
    )

    assert selected is first_longest


@pytest.mark.parametrize("invalid_count", [0, -1, True, 1.5])
def test_runtime_profile_selector_rejects_invalid_token_counts(invalid_count: object) -> None:
    candidate = PilotItem("candidate", "math", "calibration", 0, "q", "g", "a", "s")
    manifest = PilotManifest(
        task="math",
        split_seed=PILOT_SPLIT_SEED,
        pools={"p0": (candidate,)},
        exclusions={},
        generation=type("Generation", (), {"max_new_tokens": 512})(),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )

    def invalid_counter(_: PilotItem) -> int:
        return cast(int, invalid_count)

    with pytest.raises(ValueError, match="positive integer"):
        select_longest_supervised_item(
            manifest,
            supervised_token_count=invalid_counter,
        )
