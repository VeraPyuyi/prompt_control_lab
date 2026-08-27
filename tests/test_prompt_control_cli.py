from __future__ import annotations

import json
from pathlib import Path

from promptcontrollab.cli import build_parser, main


def _write_protocol(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "schema: prompt_control_lab.prompt_control_experiment.v1",
                "experiment_id: pcl-iclr26",
                "as_of_date: 2026-08-26",
                "retrieved_date: 2026-08-26",
                "input_mode: text_only",
                "qwen_thinking: off",
                "readout_position: pre_answer",
                "operating_points: trained_prompt, zero_prompt",
                "calibration_distribution: independent_random_prompts",
                "readout_positions: pre_answer, answer_prefix",
                "tail_cumulative_effect_limit: 0.10",
                "production_evidence_dir:",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_nested_prompt_control_command_has_the_exact_research_interface() -> None:
    args = build_parser().parse_args(
        ["diagnose", "prompt-control", "--spec", "experiment.yaml", "--out", "run"]
    )

    assert args.command == "diagnose"
    assert args.diagnose_command == "prompt-control"
    assert args.spec == Path("experiment.yaml")
    assert args.out == Path("run")


def test_nested_prompt_control_command_writes_the_fixed_bundle(
    tmp_path: Path,
    capsys: object,
) -> None:
    spec_path = tmp_path / "experiment.yaml"
    out_dir = tmp_path / "run"
    _write_protocol(spec_path)

    assert (
        main(
            [
                "diagnose",
                "prompt-control",
                "--spec",
                str(spec_path),
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "INCONCLUSIVE" in output
    assert "No production evidence" in output
    assert json.loads((out_dir / "claim_check.json").read_text(encoding="utf-8"))[
        "scientific_validation"
    ] is False


def test_shared_prompt_control_queue_does_not_claim_a_report_exists(
    tmp_path: Path,
    capsys: object,
    monkeypatch: object,
) -> None:
    from promptcontrollab import cli

    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text("placeholder\n", encoding="utf-8")
    out_dir = tmp_path / "run"
    monkeypatch.setattr(  # type: ignore[attr-defined]
        cli,
        "run_prompt_control_diagnosis",
        lambda spec, out: {
            "status": "QUEUED",
            "reason": "Waiting for shared GPU capacity.",
            "outputs": [],
        },
    )

    assert (
        cli.main(
            [
                "diagnose",
                "prompt-control",
                "--spec",
                str(spec_path),
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "QUEUED" in output
    assert "Report:" not in output
