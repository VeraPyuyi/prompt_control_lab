from __future__ import annotations

import json
from pathlib import Path

import pytest


def _semantic_provenance() -> dict[str, object]:
    return {
        "experiment_id": "pcl-iclr26",
        "model_id": "granite-main",
        "task_id": "ecqa",
        "item_id": "item-1",
        "run_id": "run-1",
        "seed": 7,
        "intervention_id": "identity",
        "official_model_id": "ibm-granite/granite-4.1-8b",
        "official_release": "granite-4.1-8b",
        "released_date": None,
        "retrieved_date": "2026-08-26",
        "tokenizer_name": "official tokenizer",
        "tokenizer_version": "model release",
        "chat_template_name": "official text template",
        "chat_template_version": "model release",
        "environment": {
            "python": "3.10",
            "pytorch": "not recorded",
            "transformers": "not recorded",
            "cuda": "not recorded",
            "gpu": "not recorded",
            "dtype": "bfloat16",
            "quantization": "none",
        },
        "capabilities": {
            "supported": ["hidden_states"],
            "missing": ["production_evidence"],
            "boundaries": ["text_only"],
        },
    }


@pytest.mark.parametrize(
    "unsafe_key",
    [
        "prompt_hash",
        "artifact-checksum",
        "requestDigest",
        "revision_commit",
        "modelFingerprint",
        "block_anchor",
    ],
)
def test_submission_export_rejects_forbidden_metadata_keys(unsafe_key: str) -> None:
    from promptcontrollab.prompt_control_reporting import (
        SubmissionMetadataError,
        assert_submission_safe,
    )

    payload = {"status": "INCONCLUSIVE", "nested": [{unsafe_key: "unsafe"}]}

    with pytest.raises(SubmissionMetadataError, match="forbidden metadata field"):
        assert_submission_safe(payload)


@pytest.mark.parametrize("length", [40, 64])
def test_submission_export_rejects_long_hex_identifiers(length: int) -> None:
    from promptcontrollab.prompt_control_reporting import (
        SubmissionMetadataError,
        assert_submission_safe,
    )

    with pytest.raises(SubmissionMetadataError, match="long hexadecimal identifier"):
        assert_submission_safe({"note": "a" * length})


def test_submission_export_allows_doi_model_ids_names_and_publisher_urls() -> None:
    from promptcontrollab.prompt_control_reporting import assert_submission_safe

    assert_submission_safe(
        {
            "doi": "10.5281/zenodo.16745678",
            "official_model_id": "Qwen/Qwen3.5-9B",
            "author": "Khashabi",
            "publisher_url": "https://publisher.example/hash/study-page",
        }
    )


def test_semantic_provenance_has_a_closed_field_set() -> None:
    from promptcontrollab.prompt_control_reporting import (
        SubmissionMetadataError,
        validate_semantic_provenance,
    )

    provenance = _semantic_provenance()
    validate_semantic_provenance(provenance)
    provenance["provider"] = "not part of the paper schema"

    with pytest.raises(SubmissionMetadataError, match="unsupported provenance field"):
        validate_semantic_provenance(provenance)


def test_semantic_provenance_accepts_the_raw_schema_scope() -> None:
    from promptcontrollab.prompt_control_reporting import validate_semantic_provenance

    flat = _semantic_provenance()
    validate_semantic_provenance(
        {
            "schema": "prompt_control_lab.prompt_control_record.v1",
            "ids": {
                key: flat[key]
                for key in (
                    "experiment_id",
                    "model_id",
                    "task_id",
                    "item_id",
                    "run_id",
                    "seed",
                    "intervention_id",
                )
            },
            "model": {
                "official_model_id": flat["official_model_id"],
                "official_release": flat["official_release"],
                "released_date": "2026-04-29",
                "retrieved_date": flat["retrieved_date"],
            },
            "tokenizer": {
                "tokenizer_name": flat["tokenizer_name"],
                "tokenizer_version": flat["tokenizer_version"],
                "chat_template_name": flat["chat_template_name"],
                "chat_template_version": flat["chat_template_version"],
            },
            "environment": flat["environment"],
            "capabilities": flat["capabilities"],
            "scope": {
                "operating_point": "trained_prompt",
                "calibration_distribution": "independent_random_prompts",
                "readout_positions": ["pre_answer", "answer_prefix"],
            },
        }
    )


def test_writer_scans_both_json_and_html_outputs(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_reporting import write_prompt_control_outputs

    documents = {
        "theory_certificate": {"status": "INCONCLUSIVE", "reason": "conditions unverified"},
        "effect_decomposition": {"status": "INCONCLUSIVE", "reason": "no evidence"},
        "stability_transfer": {"status": "INCONCLUSIVE", "reason": "no evidence"},
        "routing_factorial": {"status": "INCONCLUSIVE", "reason": "no evidence"},
        "claim_check": {"status": "INCONCLUSIVE", "reason": "no evidence"},
    }

    written = write_prompt_control_outputs(tmp_path, documents)

    assert {path.name for path in written} == {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert "a" * 40 not in text
    assert json.loads((tmp_path / "claim_check.json").read_text(encoding="utf-8"))[
        "status"
    ] == "INCONCLUSIVE"
    assert "PromptControlLab prompt-control diagnosis" in (
        tmp_path / "report.html"
    ).read_text(encoding="utf-8")


def test_writer_refuses_a_nonempty_output_directory_without_deleting_it(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_reporting import write_prompt_control_outputs

    existing = tmp_path / "unrelated.txt"
    existing.write_text("keep me", encoding="utf-8")
    documents = {
        name: {"status": "INCONCLUSIVE", "reason": "no evidence"}
        for name in (
            "theory_certificate",
            "effect_decomposition",
            "stability_transfer",
            "routing_factorial",
            "claim_check",
        )
    }

    with pytest.raises(ValueError, match="empty output directory"):
        write_prompt_control_outputs(tmp_path, documents)

    assert existing.read_text(encoding="utf-8") == "keep me"
    assert {path.name for path in tmp_path.iterdir()} == {"unrelated.txt"}


def test_writer_publishes_all_six_outputs_as_one_directory(
    tmp_path: Path, monkeypatch: object
) -> None:
    from promptcontrollab.prompt_control_reporting import write_prompt_control_outputs

    documents = {
        name: {"status": "INCONCLUSIVE", "reason": "no evidence"}
        for name in (
            "theory_certificate",
            "effect_decomposition",
            "stability_transfer",
            "routing_factorial",
            "claim_check",
        )
    }
    original = Path.write_text
    calls = [0]

    def fail_mid_publish(path: Path, data: str, **kwargs: object) -> int:
        calls[0] += 1
        if calls[0] == 3:
            raise OSError("simulated write failure")
        return original(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_mid_publish)  # type: ignore[attr-defined]
    out = tmp_path / "bundle"

    with pytest.raises(OSError, match="simulated"):
        write_prompt_control_outputs(out, documents)

    assert not out.exists()
    assert not any(tmp_path.iterdir())
