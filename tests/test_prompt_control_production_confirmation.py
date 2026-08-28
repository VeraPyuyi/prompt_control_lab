from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from promptcontrollab.prompt_control_hf import GRANITE_MODEL_ID, MINISTRAL_MODEL_ID


def _records(
    *, prediction_positive: bool = True, repair_positive: bool = True
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for model_id in (GRANITE_MODEL_ID, MINISTRAL_MODEL_ID):
        for task_id in ("ECQA", "MATH-500"):
            records.append(
                {
                    "record_coordinate": [model_id, task_id, "ANALYSIS_CELL_TERMINAL"],
                    "stage": "ANALYSIS_CELL_TERMINAL",
                    "model_id": model_id,
                    "task_id": task_id,
                    "status": "PASS",
                    "heldout_consumed_once": True,
                    "prediction": {
                        "primary_mae": 0.8 if prediction_positive else 1.1,
                        "norm_mae": 1.0,
                        "random_mae": 1.0,
                    },
                }
            )
            estimate = 0.2 if repair_positive else -0.1
            records.append(
                {
                    "record_coordinate": [model_id, task_id, "REPAIR_CELL_TERMINAL"],
                    "stage": "REPAIR_CELL_TERMINAL",
                    "model_id": model_id,
                    "task_id": task_id,
                    "decision": "INCONCLUSIVE",
                    "selection_loss_noninferior": True,
                    "selected_vs_random": {"overall_risk": {"estimate": estimate}},
                    "selected_vs_wrong": {"overall_risk": {"estimate": estimate}},
                }
            )
    return records


def test_confirmation_expands_only_when_all_four_cells_have_positive_points() -> None:
    from promptcontrollab.prompt_control_production_confirmation import (
        decide_confirmation_expansion,
    )

    passing = decide_confirmation_expansion(_records())
    prediction_failure = decide_confirmation_expansion(_records(prediction_positive=False))
    repair_failure = decide_confirmation_expansion(_records(repair_positive=False))

    assert passing.decision == "EXPAND"
    assert passing.passing_cells == 4
    assert prediction_failure.decision == "STOP_FALSIFIED"
    assert repair_failure.decision == "STOP_FALSIFIED"


def test_confirmation_missing_or_noninferior_failure_stops_closed() -> None:
    from promptcontrollab.prompt_control_production_confirmation import (
        decide_confirmation_expansion,
    )

    missing = decide_confirmation_expansion(_records()[:-1])
    loss_failure_records = _records()
    loss_failure_records[-1]["selection_loss_noninferior"] = False
    loss_failure = decide_confirmation_expansion(loss_failure_records)

    assert missing.decision == "STOP_INCONCLUSIVE"
    assert loss_failure.decision == "STOP_FALSIFIED"


def test_terminal_support_requires_four_interval_passes_and_eight_repair_streams() -> None:
    from promptcontrollab.prompt_control_production_confirmation import (
        evaluate_production_terminal,
    )

    records = _records()
    for record in records:
        if record["stage"] == "ANALYSIS_CELL_TERMINAL":
            record["prediction_decision"] = "PASS"
            record["gate_decision"] = "PASS"
            record["ig"] = {"primary_quality_passed": True}
        else:
            record["stage"] = "REPAIR_CONFIRMATION_TERMINAL"
            record["record_coordinate"][2] = "REPAIR_CONFIRMATION_TERMINAL"
            record["decision"] = "PASS"
            record["repair_stream_count"] = 8

    supported = evaluate_production_terminal(records, confirmation_completed=True)
    records[-1]["repair_stream_count"] = 4
    incomplete = evaluate_production_terminal(records, confirmation_completed=True)
    records[-1]["repair_stream_count"] = 8
    records[-1]["decision"] = "FALSIFIED"
    falsified = evaluate_production_terminal(records, confirmation_completed=True)

    assert supported.status == "SUPPORTED_WITHIN_SCOPE"
    assert supported.passing_cells == 4
    assert incomplete.status == "INCONCLUSIVE"
    assert falsified.status == "FALSIFIED"


def test_terminal_publication_emits_supported_six_file_bundle(tmp_path: Path) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore

    source = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "prompt_control_iclr27_minimal_production.yaml"
    )
    evidence = (tmp_path / "evidence").resolve()
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    spec = replace(
        runner.load_prompt_control_spec(spec_path),
        production_evidence_dir=evidence,
    )
    store = ProductionEvidenceStore(evidence)
    store.initialize(spec.protocol_dict())
    records = _records()
    for record in records:
        if record["stage"] == "ANALYSIS_CELL_TERMINAL":
            record.update(
                {
                    "reason": "all_analysis_gates_passed",
                    "full_pair_ids": ["2101:2102", "2103:2104", "2105:2106"],
                    "heldout_prediction_samples": 600,
                    "prediction_decision": "PASS",
                    "gate_decision": "PASS",
                    "prediction": {
                        **record["prediction"],
                        "decision": "PASS",
                        "sample_count": 600,
                        "item_count": 200,
                        "pair_count": 3,
                    },
                    "false_accept_gate": {"decision": "PASS"},
                    "ig": {
                        "primary_quality_passed": True,
                        "primary_sample_count": 96,
                    },
                    "causal_routing_language_enabled": False,
                }
            )
        else:
            record.update(
                {
                    "stage": "REPAIR_CONFIRMATION_TERMINAL",
                    "decision": "PASS",
                    "reason": "selected_repair_passed_both_controls",
                    "repair_stream_count": 8,
                    "heldout_measurement_count": 4800,
                }
            )
            record["record_coordinate"][2] = "REPAIR_CONFIRMATION_TERMINAL"
        coordinate = record.pop("record_coordinate")
        store.append_unique_record(coordinate, record)
    store.update_status(
        lifecycle_status="COMPLETE",
        scientific_status="INCONCLUSIVE",
        reason="required_confirmation_repair_complete",
        phase="PRODUCTION_REQUIRED_COMPLETE",
    )

    out_dir = tmp_path / "reports"
    result = runner._publish_minimal_production_outputs(spec, out_dir)
    claim = json.loads((out_dir / "claim_check.json").read_text(encoding="utf-8"))

    assert result["status"] == "SUPPORTED_WITHIN_SCOPE"
    assert result["scientific_validation"] is True
    assert len(result["outputs"]) == 6
    assert claim["scientific_validation"] is True
    assert claim["missing_evidence"] == []
