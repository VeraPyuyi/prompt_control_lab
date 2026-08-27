from __future__ import annotations


def test_iclr26_model_panel_is_fixed_and_architecture_aware() -> None:
    from promptcontrollab.prompt_control_models import build_iclr26_model_panel

    panel = build_iclr26_model_panel(retrieved_date="2026-08-26")
    by_id = {model.model_id: model for model in panel}

    assert tuple(by_id) == (
        "ibm-granite/granite-4.1-8b",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.8-27B",
        "microsoft/Phi-4-mini-flash-reasoning",
        "Qwen/Qwen3-8B",
    )
    assert by_id["ibm-granite/granite-4.1-8b"].role == "main_confirmatory"
    assert by_id["mistralai/Ministral-3-8B-Instruct-2512-BF16"].dtype == "bfloat16"
    assert by_id["Qwen/Qwen3.5-9B"].routing_lane == "full_attention_and_deltanet_separate"
    assert "qwen_thinking_off_primary" in by_id["Qwen/Qwen3.5-9B"].boundaries
    assert "qwen_thinking_off_primary" not in by_id["ibm-granite/granite-4.1-8b"].boundaries
    assert by_id["Qwen/Qwen3.8-27B"].tasks == ("MMLU-Pro", "MATH-500")
    assert by_id["microsoft/Phi-4-mini-flash-reasoning"].routing_factorial is False
    assert by_id["Qwen/Qwen3-8B"].role == "historical_bridge"
    assert all(model.retrieved_date == "2026-08-26" for model in panel)
    assert by_id["ibm-granite/granite-4.1-8b"].released_date == "2026-04-29"
    assert (
        by_id["mistralai/Ministral-3-8B-Instruct-2512-BF16"].released_date
        == "2025-12-02"
    )
    assert by_id["Qwen/Qwen3.5-9B"].released_date == "2026-02-27"
    assert by_id["Qwen/Qwen3.8-27B"].released_date == "2026-08-05"
    assert by_id["microsoft/Phi-4-mini-flash-reasoning"].released_date == "2025-06-19"
    assert by_id["Qwen/Qwen3-8B"].released_date == "2025-04-29"
    assert by_id["Qwen/Qwen3.5-9B"].preregistered_sensitivities == (
        "operating_point_dependence",
        "multi_position_multi_token_readout",
        "spectrum_tail_cumulative_decoding",
        "alternative_scoring_and_decoding",
    )
    assert by_id["ibm-granite/granite-4.1-8b"].comparison_arms == (
        "continuous_prompt",
        "prefix_tuning",
        "per_layer_prompt",
        "representation_finetuning",
        "activation_steering",
    )


def test_main_panel_budgets_match_the_archived_protocol() -> None:
    from promptcontrollab.prompt_control_models import build_iclr26_model_panel

    panel = build_iclr26_model_panel(retrieved_date="2026-08-26")
    by_id = {model.model_id: model for model in panel}

    for model_id in (
        "ibm-granite/granite-4.1-8b",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "Qwen/Qwen3.5-9B",
    ):
        model = by_id[model_id]
        assert model.tasks == ("ECQA", "SciQ", "MMLU-Pro", "GPQA Diamond", "MATH-500")
        assert model.training_seeds == 16
        assert model.primary_prompt_length == 8
        assert model.sensitivity_prompt_length == 16
        assert model.sensitivity_tasks == ("ECQA", "MMLU-Pro", "MATH-500")

    assert by_id["Qwen/Qwen3.8-27B"].training_seeds == 6
    assert by_id["microsoft/Phi-4-mini-flash-reasoning"].training_seeds == 8
