from __future__ import annotations

from datetime import date

import pytest


def test_semantic_provenance_round_trips_without_opaque_identity_fields() -> None:
    from promptcontrollab.prompt_control_schema import (
        AnalysisScope,
        DiagnosticCapabilities,
        ModelRelease,
        PromptControlRecord,
        SoftwareEnvironment,
        StructuredIDs,
        TokenizerTemplate,
    )

    record = PromptControlRecord(
        ids=StructuredIDs(
            experiment_id="cf-ped-main",
            model_id="granite-4.1-8b",
            task_id="ecqa",
            item_id="ecqa-0001",
            run_id="seed-0007",
            seed=7,
            intervention_id="routing-both-on",
        ),
        model=ModelRelease(
            official_model_id="ibm-granite/granite-4.1-8b",
            official_release="4.1",
            released_date=date(2026, 8, 1),
            retrieved_date=date(2026, 8, 26),
        ),
        tokenizer=TokenizerTemplate(
            tokenizer_name="Granite tokenizer",
            tokenizer_version="4.1",
            chat_template_name="granite-instruct",
            chat_template_version="4.1",
        ),
        environment=SoftwareEnvironment(
            python="3.11.9",
            pytorch="2.7.1",
            transformers="4.55.0",
            cuda="12.8",
            gpu="NVIDIA H100",
            dtype="bfloat16",
            quantization="none",
        ),
        capabilities=DiagnosticCapabilities(
            supported=("hidden_states", "soft_prompt_gradients"),
            missing=("vision_encoder_control",),
            boundaries=("text_only", "local_stationary_branch"),
        ),
        scope=AnalysisScope(
            operating_point="soft-prompt length 8, thinking disabled",
            calibration_distribution="ECQA calibration split with random soft prompts",
            readout_positions=("pre-answer-token",),
        ),
    )

    payload = record.to_dict()
    assert PromptControlRecord.from_dict(payload) == record
    assert payload["schema"] == "prompt_control_lab.prompt_control_record.v1"
    assert payload["ids"]["seed"] == 7
    assert payload["scope"]["operating_point"].startswith("soft-prompt")
    serialized_keys = {key.lower() for key in _walk_keys(payload)}
    assert not serialized_keys & {
        "hash",
        "digest",
        "checksum",
        "fingerprint",
        "commit",
        "block_anchor",
    }


def test_schema_rejects_empty_or_nonsemantic_identifiers() -> None:
    from promptcontrollab.prompt_control_schema import ModelRelease, StructuredIDs

    with pytest.raises(ValueError, match="experiment_id"):
        StructuredIDs(
            experiment_id=" ",
            model_id="model",
            task_id="task",
            item_id="item",
            run_id="run",
            seed=0,
            intervention_id="none",
        )
    with pytest.raises(ValueError, match="opaque hexadecimal"):
        ModelRelease(
            official_model_id="vendor/model",
            official_release=f"release-{'b' * 40}",
            released_date=date(2026, 1, 1),
            retrieved_date=date(2026, 8, 26),
        )
    with pytest.raises(ValueError, match="opaque hexadecimal"):
        StructuredIDs(
            experiment_id="a" * 40,
            model_id="model",
            task_id="task",
            item_id="item",
            run_id="run",
            seed=0,
            intervention_id="none",
        )


def test_diagnostic_status_is_closed_and_stable() -> None:
    from promptcontrollab.prompt_control_schema import DiagnosticStatus

    assert [status.value for status in DiagnosticStatus] == [
        "INVALID",
        "DESCRIPTIVE_ONLY",
        "INCONCLUSIVE",
        "FALSIFIED",
        "SUPPORTED_WITHIN_SCOPE",
    ]


def _walk_keys(value: object) -> list[str]:
    if isinstance(value, dict):
        keys: list[str] = []
        for key, child in value.items():
            keys.append(str(key))
            keys.extend(_walk_keys(child))
        return keys
    if isinstance(value, list):
        keys = []
        for child in value:
            keys.extend(_walk_keys(child))
        return keys
    return []
