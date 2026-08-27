"""Fail-closed, submission-safe exporters for prompt-control certificates."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

_DOCUMENT_NAMES = (
    "theory_certificate",
    "effect_decomposition",
    "stability_transfer",
    "routing_factorial",
    "claim_check",
)
_FORBIDDEN_KEY_PARTS = {
    "anchor",
    "checksum",
    "commit",
    "digest",
    "fingerprint",
    "hash",
    "sha",
    "sha256",
}
_LONG_HEX = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{40,}(?![0-9A-Fa-f])")
_ALGORITHM_LABEL = re.compile(r"\b(?:sha[\s_-]*256|checksum|fingerprint)\b", re.IGNORECASE)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

_FLAT_PROVENANCE_FIELDS = {
    "experiment_id",
    "model_id",
    "task_id",
    "item_id",
    "run_id",
    "seed",
    "intervention_id",
    "official_model_id",
    "official_release",
    "released_date",
    "retrieved_date",
    "tokenizer_name",
    "tokenizer_version",
    "chat_template_name",
    "chat_template_version",
    "environment",
    "capabilities",
}
_NESTED_PROVENANCE_FIELDS = {
    "schema",
    "ids",
    "model",
    "tokenizer",
    "environment",
    "capabilities",
    "scope",
}
_ID_FIELDS = {
    "experiment_id",
    "model_id",
    "task_id",
    "item_id",
    "run_id",
    "seed",
    "intervention_id",
}
_MODEL_FIELDS = {
    "official_model_id",
    "official_release",
    "released_date",
    "retrieved_date",
}
_TOKENIZER_FIELDS = {
    "tokenizer_name",
    "tokenizer_version",
    "chat_template_name",
    "chat_template_version",
}
_ENVIRONMENT_FIELDS = {
    "python",
    "pytorch",
    "transformers",
    "cuda",
    "gpu",
    "dtype",
    "quantization",
}
_CAPABILITY_FIELDS = {"supported", "missing", "boundaries"}
_SCOPE_FIELDS = {"operating_point", "calibration_distribution", "readout_positions"}


class SubmissionMetadataError(ValueError):
    """Raised when paper-specific output contains prohibited metadata."""


def assert_submission_safe(value: object, *, location: str = "root") -> None:
    """Recursively reject opaque identifiers and prohibited metadata fields."""

    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            normalized = _normalize_key(key)
            parts = set(normalized.split("_"))
            if parts & _FORBIDDEN_KEY_PARTS:
                msg = f"forbidden metadata field at {location}.{key}"
                raise SubmissionMetadataError(msg)
            assert_submission_safe(child, location=f"{location}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        for index, child in enumerate(value):
            assert_submission_safe(child, location=f"{location}[{index}]")
        return
    if isinstance(value, str):
        if _LONG_HEX.search(value):
            msg = f"long hexadecimal identifier at {location}"
            raise SubmissionMetadataError(msg)
        if _ALGORITHM_LABEL.search(value):
            msg = f"forbidden metadata label at {location}"
            raise SubmissionMetadataError(msg)


def validate_semantic_provenance(value: Mapping[str, object]) -> None:
    """Enforce the paper schema's closed semantic provenance field set."""

    keys = set(value)
    if "ids" in keys:
        _reject_extra_fields(keys, _NESTED_PROVENANCE_FIELDS, "provenance")
        _validate_nested_object(value, "ids", _ID_FIELDS)
        _validate_nested_object(value, "model", _MODEL_FIELDS)
        _validate_nested_object(value, "tokenizer", _TOKENIZER_FIELDS)
        _validate_nested_object(value, "scope", _SCOPE_FIELDS)
    else:
        _reject_extra_fields(keys, _FLAT_PROVENANCE_FIELDS, "provenance")
    _validate_nested_object(value, "environment", _ENVIRONMENT_FIELDS)
    _validate_nested_object(value, "capabilities", _CAPABILITY_FIELDS)
    assert_submission_safe(value, location="provenance")


def write_prompt_control_outputs(
    out_dir: Path,
    documents: Mapping[str, Mapping[str, object]],
) -> tuple[Path, ...]:
    """Write the five fixed JSON documents and their safe HTML report."""

    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("Prompt-control export requires a new or empty output directory")
    expected = set(_DOCUMENT_NAMES)
    actual = set(documents)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        msg = f"Prompt-control documents mismatch; missing={missing}, extra={extra}"
        raise ValueError(msg)

    assert_submission_safe(documents, location="documents")
    serialized: dict[str, str] = {
        name: json.dumps(dict(documents[name]), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n"
        for name in _DOCUMENT_NAMES
    }
    report = _render_report(documents)
    for name, text in [*serialized.items(), ("report", report)]:
        _assert_submission_safe_text(text, location=name)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".staging", dir=out_dir.parent)
    )
    try:
        for name in _DOCUMENT_NAMES:
            (staging / f"{name}.json").write_text(serialized[name], encoding="utf-8")
        (staging / "report.html").write_text(report, encoding="utf-8")
        if out_dir.exists():
            out_dir.rmdir()  # validated empty above
        os.replace(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return tuple(
        [*(out_dir / f"{name}.json" for name in _DOCUMENT_NAMES), out_dir / "report.html"]
    )


def scan_prompt_control_outputs(paths: Sequence[Path]) -> None:
    """Re-scan final JSON and HTML text after export."""

    for path in paths:
        _assert_submission_safe_text(path.read_text(encoding="utf-8"), location=path.name)


def _normalize_key(key: str) -> str:
    with_boundaries = _CAMEL_BOUNDARY.sub("_", key)
    return re.sub(r"[^a-z0-9]+", "_", with_boundaries.lower()).strip("_")


def _reject_extra_fields(actual: set[str], allowed: set[str], location: str) -> None:
    extra = sorted(actual - allowed)
    if extra:
        msg = f"unsupported provenance field at {location}: {extra[0]}"
        raise SubmissionMetadataError(msg)


def _validate_nested_object(
    parent: Mapping[str, object],
    key: str,
    allowed_fields: set[str],
) -> None:
    child = parent.get(key)
    if not isinstance(child, Mapping):
        msg = f"provenance field {key} must be an object"
        raise SubmissionMetadataError(msg)
    _reject_extra_fields(set(str(part) for part in child), allowed_fields, key)


def _assert_submission_safe_text(text: str, *, location: str) -> None:
    if _LONG_HEX.search(text):
        msg = f"long hexadecimal identifier in rendered output {location}"
        raise SubmissionMetadataError(msg)
    if _ALGORITHM_LABEL.search(text):
        msg = f"forbidden metadata label in rendered output {location}"
        raise SubmissionMetadataError(msg)


def _render_report(documents: Mapping[str, Mapping[str, object]]) -> str:
    claim = documents["claim_check"]
    status = html.escape(str(claim.get("status", "INCONCLUSIVE")))
    reason = html.escape(str(claim.get("reason", "No conclusion was recorded.")))
    sections: list[str] = []
    for name in _DOCUMENT_NAMES:
        document = documents[name]
        title = name.replace("_", " ").title()
        body = html.escape(json.dumps(dict(document), indent=2, ensure_ascii=False))
        sections.append(f"<section><h2>{title}</h2><pre>{body}</pre></section>")
    joined = "\n".join(sections)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PromptControlLab prompt-control diagnosis</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 72rem;
            line-height: 1.5; color: #1f2937; padding: 0 1rem; }}
    .status {{ border-left: .35rem solid #d97706; background: #fffbeb; padding: 1rem; }}
    section {{ margin-top: 1.5rem; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f3f4f6; padding: 1rem; }}
  </style>
</head>
<body>
  <h1>PromptControlLab prompt-control diagnosis</h1>
  <div class="status"><strong>{status}</strong><br>{reason}</div>
  <p>Only validated raw prompt-control records can support a mechanism claim.
     Summary-only numeric adapters are excluded from this certificate.</p>
  {joined}
</body>
</html>
"""
