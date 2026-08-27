from __future__ import annotations

import json
from pathlib import Path

import pytest


def _write_protocol(path: Path, *, evidence_dir: str = "") -> None:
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
                f"production_evidence_dir: {evidence_dir}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _raw_record() -> dict[str, object]:
    return {
        "schema": "prompt_control_lab.prompt_control_record.v1",
        "ids": {
            "experiment_id": "pcl-iclr26",
            "model_id": "granite-main",
            "task_id": "ecqa",
            "item_id": "item-1",
            "run_id": "run-1",
            "seed": 7,
            "intervention_id": "identity",
        },
        "model": {
            "official_model_id": "ibm-granite/granite-4.1-8b",
            "official_release": "Granite 4.1 8B",
            "released_date": "2026-04-29",
            "retrieved_date": "2026-08-26",
        },
        "tokenizer": {
            "tokenizer_name": "official tokenizer",
            "tokenizer_version": "model release",
            "chat_template_name": "official text template",
            "chat_template_version": "model release",
        },
        "environment": {
            "python": "3.10",
            "pytorch": "2.8",
            "transformers": "5.0",
            "cuda": "13.0",
            "gpu": "test accelerator",
            "dtype": "bfloat16",
            "quantization": "none",
        },
        "capabilities": {
            "supported": ["hidden_states", "gradients", "routing_intervention"],
            "missing": [],
            "boundaries": ["text_only"],
        },
        "scope": {
            "operating_point": "trained_prompt",
            "calibration_distribution": "independent_random_prompts",
            "readout_positions": ["pre_answer", "answer_prefix"],
        },
    }


def _passing_estimator_evidence(
    records: list[dict[str, object]],
    *,
    coverage: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "schema": "prompt_control_lab.prompt_control_estimator_evidence.v1",
        "experiment_id": "pcl-iclr26",
        "record_count": len(records),
        "coverage": coverage
        or {
            "main_cells": [],
            "scale_cells": [],
            "architecture_boundary_cells": [],
            "routing_cells": [],
            "repair_cells": [],
            "gate_cluster_counts": {
                "smoke_pairs_per_main_model": 1,
                "ig_item_clusters": 1,
                "ig_run_clusters": 1,
                "heldout_prediction_item_clusters": 1,
                "heldout_prediction_run_clusters": 1,
                "false_accept_item_clusters": 1,
                "false_accept_run_clusters": 1,
                "repair_item_clusters": 1,
                "repair_run_clusters": 1,
            },
        },
        "theory_conditions": {
            "fixed_dimension": True,
            "smooth_c3": True,
            "continuous_interior_control": True,
            "nonsingular_control_hessian": True,
            "hyperbolic_reduced_state_costate_map": True,
            "consistent_transverse_endpoint_conditions": True,
        },
        "main_gate_evidence": {
            "smoke_test_passed": True,
            "endpoint_kind": "multiple_choice",
            "parseability_rate": None,
            "toy_localization_accuracy": None,
            "ig_reconstruction_pass_fraction": None,
            "heldout_mae_reduction_fraction": 0.12,
            "heldout_mae_improvement_ci_low": 0.01,
            "routing_required": True,
            "routing_controls_passed": None,
            "false_accept_reduction_fraction": 0.60,
            "repair_vs_random_ci_low": 0.02,
            "repair_vs_wrong_ci_low": 0.03,
            "operating_point_stable": True,
            "multi_position_agreement": None,
            "tail_cumulative_effect_fraction": 0.05,
            "tail_cumulative_effect_limit": 0.10,
        },
        "robustness_gates": {
            "centered_sensitivity_passed": True,
            "whitened_sensitivity_passed": True,
            "cross_fit_isolation_passed": True,
            "fully_heldout_isolation_passed": True,
            "alternative_scoring_passed": True,
            "beam_decoding_passed": True,
            "sampling_decoding_passed": True,
            "parse_conditional_separated": True,
            "prompt_length_16_sensitivity_reported": True,
            "qwen_thinking_on_sensitivity_reported": True,
            "norm_baseline_reduction_fraction": 0.15,
            "norm_baseline_ci_low": 0.01,
            "random_subspace_reduction_fraction": 0.12,
            "random_subspace_ci_low": 0.01,
            "comparison_arms_reported": [
                "continuous_prompt",
                "prefix_tuning",
                "per_layer_prompt",
                "representation_finetuning",
                "activation_steering",
            ],
            "comparison_scope_boundary_declared": False,
        },
        "effect_measurements": {
            "calibration_deltas": [
                {"record_index": 0, "split": "calibration", "fold": 0, "delta": [1.0, 0.0]},
                {"record_index": 0, "split": "calibration", "fold": 1, "delta": [-1.0, 0.0]},
                {"record_index": 0, "split": "calibration", "fold": 2, "delta": [2.0, 0.0]},
                {"record_index": 0, "split": "calibration", "fold": 3, "delta": [-2.0, 0.0]},
                {"record_index": 0, "split": "calibration", "fold": 4, "delta": [3.0, 0.0]},
            ],
            "rank": 1,
            "mode": "uncentered",
            "sensitivity_modes": ["centered", "whitened"],
            "operating_point": "trained_prompt",
            "calibration_distribution": "independent_random_prompts",
            "items": [
                {
                    "record_index": 0,
                    "split": "fully_heldout",
                    "fold": None,
                    "state_delta": [1.0, 1.0],
                    "path_gradients": [
                        [[0.5, 0.0], [0.5, 0.0]],
                        [[0.5, 0.0], [0.5, 0.0]],
                    ],
                    "path_positions": [0.0, 1.0],
                    "readout_positions": ["pre_answer", "answer_prefix"],
                    "true_effect": 1.0,
                }
            ],
        },
        "stability_measurements": {
            "total_effects": [1.0],
            "within_effects": [1.0],
            "outside_effects": [0.0],
            "numerical_remainders": [0.0],
            "behavior_endpoint": {
                "parseability_a": 0.99,
                "conditional_correctness_a": 0.90,
                "parseability_b": 0.95,
                "conditional_correctness_b": 0.85,
            },
        },
        "routing_measurements": {
            "model_ids": [
                "ibm-granite/granite-4.1-8b",
                "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            ],
            "m00": 0.0,
            "m10": 0.4,
            "m01": 0.2,
            "m11": 0.7,
            "controls": {
                "identity": True,
                "no_op": True,
                "positive": True,
                "negative": True,
            },
        },
    }


def _write_evidence(directory: Path, *, include_records: bool = True) -> dict[str, object]:
    directory.mkdir(parents=True)
    record = _raw_record()
    if include_records:
        (directory / "prompt_control_records.jsonl").write_text(
            json.dumps(record) + "\n", encoding="utf-8"
        )
    evidence = _passing_estimator_evidence([record])
    (directory / "prompt_control_estimator_evidence.json").write_text(
        json.dumps(evidence), encoding="utf-8"
    )
    return evidence


_MODEL_RELEASES = {
    "ibm-granite/granite-4.1-8b": ("Granite 4.1 8B", "2026-04-29"),
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": (
        "Ministral 3 8B Instruct 2512 BF16",
        "2025-12-02",
    ),
    "Qwen/Qwen3.5-9B": ("Qwen3.5 9B", "2026-02-27"),
    "Qwen/Qwen3.8-27B": ("Qwen3.8 27B", "2026-08-05"),
    "microsoft/Phi-4-mini-flash-reasoning": (
        "Phi 4 mini flash reasoning",
        "2025-06-19",
    ),
}


def _make_record(
    *,
    model_id: str,
    task_id: str,
    item_id: str,
    run_id: str,
    seed: int,
    intervention_id: str,
) -> dict[str, object]:
    record = _raw_record()
    ids = record["ids"]
    model = record["model"]
    assert isinstance(ids, dict)
    assert isinstance(model, dict)
    ids.update(
        {
            "model_id": model_id,
            "task_id": task_id,
            "item_id": item_id,
            "run_id": run_id,
            "seed": seed,
            "intervention_id": intervention_id,
        }
    )
    release, released_date = _MODEL_RELEASES[model_id]
    model.update(
        {
            "official_model_id": model_id,
            "official_release": release,
            "released_date": released_date,
        }
    )
    return record


def _add_panel_cell(
    records: list[dict[str, object]],
    *,
    model_id: str,
    task_id: str,
    seed_count: int,
    split_counts: tuple[int, int, int],
    with_prompt_coverage: bool,
) -> dict[str, object]:
    split_names = ("calibration", "development", "held_out")
    item_ids = [
        f"{split_name}:{index:03d}"
        for split_name, count in zip(split_names, split_counts, strict=True)
        for index in range(count)
    ]
    record_count = max(len(item_ids), 256 if with_prompt_coverage else len(item_ids))
    for index in range(record_count):
        if with_prompt_coverage and index < 128:
            intervention = f"calibration_prompt:{index:03d}"
        elif with_prompt_coverage and index < 256:
            intervention = f"evaluation_prompt:{index - 128:03d}"
        else:
            intervention = "unmodified"
        seed = index % seed_count
        records.append(
            _make_record(
                model_id=model_id,
                task_id=task_id,
                item_id=item_ids[index % len(item_ids)],
                run_id=f"run:{seed:02d}",
                seed=seed,
                intervention_id=intervention,
            )
        )
    cell: dict[str, object] = {
        "official_model_id": model_id,
        "task_id": task_id,
        "seed_count": seed_count,
        "calibration_item_count": split_counts[0],
        "development_item_count": split_counts[1],
        "held_out_item_count": split_counts[2],
    }
    if with_prompt_coverage:
        cell["calibration_prompt_count"] = 128
        cell["evaluation_prompt_count"] = 128
    return cell


def _full_records_and_coverage() -> tuple[list[dict[str, object]], dict[str, object]]:
    records: list[dict[str, object]] = []
    main_cells: list[dict[str, object]] = []
    scale_cells: list[dict[str, object]] = []
    boundary_cells: list[dict[str, object]] = []
    standard_splits = (200, 100, 200)
    gpqa_splits = (79, 40, 79)
    main_models = (
        "ibm-granite/granite-4.1-8b",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "Qwen/Qwen3.5-9B",
    )
    main_tasks = ("ECQA", "SciQ", "MMLU-Pro", "GPQA Diamond", "MATH-500")
    for model_id in main_models:
        for task_id in main_tasks:
            main_cells.append(
                _add_panel_cell(
                    records,
                    model_id=model_id,
                    task_id=task_id,
                    seed_count=16,
                    split_counts=gpqa_splits if task_id == "GPQA Diamond" else standard_splits,
                    with_prompt_coverage=True,
                )
            )
    for task_id in ("MMLU-Pro", "MATH-500"):
        scale_cells.append(
            _add_panel_cell(
                records,
                model_id="Qwen/Qwen3.8-27B",
                task_id=task_id,
                seed_count=6,
                split_counts=standard_splits,
                with_prompt_coverage=False,
            )
        )
    for task_id in ("GPQA Diamond", "MATH-500"):
        boundary_cells.append(
            _add_panel_cell(
                records,
                model_id="microsoft/Phi-4-mini-flash-reasoning",
                task_id=task_id,
                seed_count=8,
                split_counts=gpqa_splits if task_id == "GPQA Diamond" else standard_splits,
                with_prompt_coverage=False,
            )
        )

    routing_cells: list[dict[str, object]] = []
    routing_arms = ("baseline", "direct_only", "propagated_only", "both")
    controls = ("identity", "no_op", "positive", "negative")
    for model_id in (
        "ibm-granite/granite-4.1-8b",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    ):
        for task_id in ("ECQA", "MATH-500"):
            for arm in routing_arms:
                for item_index in range(128):
                    records.append(
                        _make_record(
                            model_id=model_id,
                            task_id=task_id,
                            item_id=f"routing-heldout:{item_index:03d}",
                            run_id=f"routing:{arm}",
                            seed=item_index % 16,
                            intervention_id=f"routing:{arm}",
                        )
                    )
            for control in controls:
                records.append(
                    _make_record(
                        model_id=model_id,
                        task_id=task_id,
                        item_id=f"routing-control:{control}",
                        run_id="routing-control",
                        seed=0,
                        intervention_id=f"control:{control}",
                    )
                )
            routing_cells.append(
                {
                    "official_model_id": model_id,
                    "task_id": task_id,
                    "paired_held_out_item_count": 128,
                    "arms": list(routing_arms),
                    "controls": list(controls),
                }
            )

    repair_cells: list[dict[str, object]] = []
    repair_arms = ("pcl_selected", "random", "wrong")
    for model_id in main_models:
        for task_id in ("MMLU-Pro", "MATH-500"):
            for arm in repair_arms:
                for fresh_seed in range(8):
                    records.append(
                        _make_record(
                            model_id=model_id,
                            task_id=task_id,
                            item_id=f"repair:{arm}:{fresh_seed:02d}",
                            run_id=f"repair:{arm}:{fresh_seed:02d}",
                            seed=100 + fresh_seed,
                            intervention_id=f"repair:{arm}",
                        )
                    )
            repair_cells.append(
                {
                    "official_model_id": model_id,
                    "task_id": task_id,
                    "arms": list(repair_arms),
                    "fresh_seed_count_per_arm": 8,
                }
            )
    coverage: dict[str, object] = {
        "main_cells": main_cells,
        "scale_cells": scale_cells,
        "architecture_boundary_cells": boundary_cells,
        "routing_cells": routing_cells,
        "repair_cells": repair_cells,
        "gate_cluster_counts": {
            "smoke_pairs_per_main_model": 32,
            "ig_item_clusters": 100,
            "ig_run_clusters": 16,
            "heldout_prediction_item_clusters": 200,
            "heldout_prediction_run_clusters": 16,
            "false_accept_item_clusters": 200,
            "false_accept_run_clusters": 16,
            "repair_item_clusters": 8,
            "repair_run_clusters": 8,
        },
    }
    return records, coverage


def _write_full_evidence(directory: Path) -> None:
    directory.mkdir(parents=True)
    records, coverage = _full_records_and_coverage()
    (directory / "prompt_control_records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    evidence = _passing_estimator_evidence(records, coverage=coverage)
    effect = evidence["effect_measurements"]
    assert isinstance(effect, dict)
    effect["calibration_deltas"] = [
        {
            "record_index": index,
            "split": "calibration",
            "fold": index % 5,
            "delta": [1.0 if index % 2 == 0 else -1.0, 0.0],
        }
        for index in range(128)
    ]
    item = effect["items"]
    assert isinstance(item, list)
    effect["items"] = [dict(item[0], record_index=300 + index) for index in range(100)]
    (directory / "prompt_control_estimator_evidence.json").write_text(
        json.dumps(evidence), encoding="utf-8"
    )


def test_protocol_without_production_evidence_fails_closed(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import (
        OUTPUT_FILENAMES,
        load_prompt_control_spec,
        run_prompt_control_diagnosis,
    )

    spec_path = tmp_path / "experiment.yaml"
    out_dir = tmp_path / "run"
    _write_protocol(spec_path)

    summary = run_prompt_control_diagnosis(spec_path, out_dir)

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["scientific_validation"] is False
    assert "production evidence" in str(summary["reason"]).lower()
    assert {path.name for path in out_dir.iterdir()} == set(OUTPUT_FILENAMES)
    for name in OUTPUT_FILENAMES[:-1]:
        payload = json.loads((out_dir / name).read_text(encoding="utf-8"))
        assert payload["status"] == "INCONCLUSIVE"
    theory = json.loads((out_dir / "theory_certificate.json").read_text(encoding="utf-8"))
    assert "nonsingular_control_hessian" in theory["unmet_or_unverified"]
    claim = json.loads((out_dir / "claim_check.json").read_text(encoding="utf-8"))
    assert claim["scientific_validation"] is False
    assert "held_out_prediction" in claim["missing_evidence"]
    assert "diagnosis_guided_repair" in claim["missing_evidence"]
    assert "operating_point_dependence" in claim["missing_evidence"]
    assert "multi_position_multi_token_readout" in claim["missing_evidence"]
    assert "spectrum_tail_cumulative_decoding" in claim["missing_evidence"]
    assert "alternative_scoring_and_decoding" in claim["missing_evidence"]
    assert "parseability_and_conditional_correctness" in claim["missing_evidence"]
    assert "operating_point_stable" in claim["missing_evidence"]
    assert "multi_position_agreement" in claim["missing_evidence"]
    assert "tail_cumulative_effect_fraction" in claim["missing_evidence"]
    assert "tail_cumulative_effect_limit" not in claim["missing_evidence"]
    assert "centered_and_whitened_sensitivity" in claim["missing_evidence"]
    assert "prompt_length_16_sensitivity" in claim["missing_evidence"]
    assert "qwen_thinking_on_sensitivity" in claim["missing_evidence"]
    assert "fixed_toy_recovery" in claim["missing_evidence"]
    assert load_prompt_control_spec(spec_path).tail_cumulative_effect_limit == 0.10


def test_protocol_rejects_non_text_or_thinking_on_main_analysis(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path)
    spec_path.write_text(
        spec_path.read_text(encoding="utf-8").replace(
            "input_mode: text_only", "input_mode: vision"
        ),
        encoding="utf-8",
    )

    try:
        load_prompt_control_spec(spec_path)
    except ValueError as exc:
        assert "text_only" in str(exc)
    else:
        raise AssertionError("non-text main analysis was accepted")


def test_missing_spec_is_rejected_before_creating_output(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    out_dir = tmp_path / "run"

    try:
        run_prompt_control_diagnosis(tmp_path / "missing.yaml", out_dir)
    except ValueError as exc:
        assert "does not exist" in str(exc)
    else:
        raise AssertionError("missing protocol was accepted")

    assert not out_dir.exists()


def test_protocol_requires_scope_before_any_result_is_read(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path)
    spec_path.write_text(
        "\n".join(
            line
            for line in spec_path.read_text(encoding="utf-8").splitlines()
            if not line.startswith("operating_points:")
        )
        + "\n",
        encoding="utf-8",
    )

    try:
        load_prompt_control_spec(spec_path)
    except ValueError as exc:
        assert "operating_points" in str(exc)
    else:
        raise AssertionError("protocol without operating-point scope was accepted")


def test_full_estimator_evidence_stays_fail_closed_without_per_cell_aggregation(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path, evidence_dir="evidence")
    _write_full_evidence(tmp_path / "evidence")

    summary = run_prompt_control_diagnosis(spec_path, tmp_path / "run")

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["scientific_validation"] is False
    claim = json.loads((tmp_path / "run" / "claim_check.json").read_text(encoding="utf-8"))
    assert "per_model_task_production_aggregation" in claim["missing_evidence"]
    assert "raw_cluster_gate_recomputation" in claim["missing_evidence"]
    assert "fixed_toy_recovery" in claim["missing_evidence"]
    effect = json.loads(
        (tmp_path / "run" / "effect_decomposition.json").read_text(encoding="utf-8")
    )
    assert effect["quality_gate"]["passed"] is True
    assert effect["fixed_toy_recovery"]["passed"] is True
    routing = json.loads(
        (tmp_path / "run" / "routing_factorial.json").read_text(encoding="utf-8")
    )
    assert routing["causal_language_enabled"] is False


def test_raw_records_without_estimator_evidence_are_descriptive_only(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path, evidence_dir="evidence")
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    (evidence_dir / "prompt_control_records.jsonl").write_text(
        json.dumps(_raw_record()) + "\n", encoding="utf-8"
    )

    summary = run_prompt_control_diagnosis(spec_path, tmp_path / "run")

    assert summary["status"] == "DESCRIPTIVE_ONLY"
    assert summary["scientific_validation"] is False


def test_estimator_evidence_without_raw_records_is_invalid(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path, evidence_dir="evidence")
    _write_evidence(tmp_path / "evidence", include_records=False)

    summary = run_prompt_control_diagnosis(spec_path, tmp_path / "run")

    assert summary["status"] == "INVALID"
    assert summary["scientific_validation"] is False


def test_tiny_estimator_evidence_cannot_bypass_frozen_coverage(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path, evidence_dir="evidence")
    _write_evidence(tmp_path / "evidence")

    summary = run_prompt_control_diagnosis(spec_path, tmp_path / "run")

    assert summary["status"] == "INCONCLUSIVE"
    assert summary["scientific_validation"] is False
    claim = json.loads((tmp_path / "run" / "claim_check.json").read_text(encoding="utf-8"))
    assert "frozen_protocol_coverage" in claim["missing_evidence"]


@pytest.mark.parametrize("mutation", ["extra", "nonfinite", "record_mismatch", "generic"])
def test_invalid_estimator_evidence_fails_closed(tmp_path: Path, mutation: str) -> None:
    from promptcontrollab.prompt_control_runner import run_prompt_control_diagnosis

    spec_path = tmp_path / "experiment.yaml"
    _write_protocol(spec_path, evidence_dir="evidence")
    evidence_dir = tmp_path / "evidence"
    evidence = _write_evidence(evidence_dir)
    if mutation == "extra":
        evidence["score"] = 1.0
    elif mutation == "nonfinite":
        main_gate = evidence["main_gate_evidence"]
        assert isinstance(main_gate, dict)
        main_gate["false_accept_reduction_fraction"] = float("nan")
    elif mutation == "record_mismatch":
        evidence["record_count"] = 2
    else:
        evidence = {"score": 1.0, "count": 10}
    (evidence_dir / "prompt_control_estimator_evidence.json").write_text(
        json.dumps(evidence), encoding="utf-8"
    )

    summary = run_prompt_control_diagnosis(spec_path, tmp_path / "run")

    assert summary["status"] == "INVALID"
    assert summary["scientific_validation"] is False
    assert {path.name for path in (tmp_path / "run").iterdir()} == {
        "theory_certificate.json",
        "effect_decomposition.json",
        "stability_transfer.json",
        "routing_factorial.json",
        "claim_check.json",
        "report.html",
    }


def test_internal_model_worker_returns_lifecycle_without_writing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_hf import model_slug
    from promptcontrollab.prompt_control_pilot_executor import PilotExecutionResult

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    spec_path.write_text(
        source.read_text(encoding="utf-8").replace(
            "../runs/prompt-control-iclr26-three-model-pilot", "canonical"
        ),
        encoding="utf-8",
    )
    canonical = tmp_path / "canonical"
    model_id = "ibm-granite/granite-4.1-8b"
    shard = Path(f"{canonical}.workers") / model_slug(model_id)
    environment = {
        "PCL_PILOT_MODEL_ID": model_id,
        "PCL_PILOT_EVIDENCE_DIR": str(shard),
        "PCL_PILOT_BUDGET_PATH": str(canonical / "runtime_budget.json"),
        "PCL_PILOT_EXECUTION_ATTEMPT": "1",
        "PCL_PILOT_DEFER_OUTPUTS": "1",
        "PCL_PILOT_GPU_INDEX": "2",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    def fake_execute(spec: object, *, dependencies: object) -> PilotExecutionResult:
        del spec, dependencies
        shard.mkdir(parents=True)
        return PilotExecutionResult(
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            evidence_dir=shard,
            complete_runs=1,
            failed_runs=0,
            preempted_runs=1,
        )

    monkeypatch.setattr(runner, "execute_pilot", fake_execute)
    out_dir = tmp_path / "out"

    summary = runner.run_prompt_control_diagnosis(
        spec_path,
        out_dir,
        pilot_dependencies=object(),
    )

    assert summary == {
        "status": "PREEMPTED",
        "lifecycle_status": "PREEMPTED",
        "scientific_status": "INCONCLUSIVE",
        "scientific_validation": False,
        "reason": "Model worker evidence is retained for terminal single-writer merge.",
        "outputs": [],
    }
    assert not out_dir.exists()


def test_partial_internal_worker_environment_is_rejected_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    spec_path.write_text(
        source.read_text(encoding="utf-8").replace(
            "../runs/prompt-control-iclr26-three-model-pilot", "canonical"
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PCL_PILOT_MODEL_ID", "ibm-granite/granite-4.1-8b")
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="internal worker environment"):
        runner.run_prompt_control_diagnosis(
            spec_path,
            out_dir,
            pilot_dependencies=object(),
        )

    assert not out_dir.exists()


def test_runner_dispatches_explicit_shared_mode_without_entering_exclusive_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_shared_supervisor import SharedSupervisorResult

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    spec_path.write_text(
        source.read_text(encoding="utf-8").replace(
            "../runs/prompt-control-iclr26-three-model-pilot", "canonical"
        ),
        encoding="utf-8",
    )
    called: list[tuple[Path, Path, object]] = []

    def fake_supervisor(
        spec: object,
        *,
        spec_path: Path,
        out_dir: Path,
        dependencies: object,
    ) -> SharedSupervisorResult:
        del spec
        called.append((spec_path, out_dir, dependencies))
        return SharedSupervisorResult(
            terminal=False,
            lifecycle_status="QUEUED",
            scientific_status="INCONCLUSIVE",
            reason="Shared capacity is not currently available.",
        )

    monkeypatch.setattr(runner, "run_shared_prompt_control_supervisor", fake_supervisor)
    monkeypatch.setattr(
        runner,
        "execute_pilot",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exclusive executor")),
    )
    dependency = object()
    out_dir = tmp_path / "out"

    summary = runner.run_prompt_control_diagnosis(
        spec_path,
        out_dir,
        shared_supervisor_dependencies=dependency,
    )

    assert called == [(spec_path, out_dir, dependency)]
    assert summary == {
        "status": "QUEUED",
        "lifecycle_status": "QUEUED",
        "scientific_status": "INCONCLUSIVE",
        "scientific_validation": False,
        "reason": "Shared capacity is not currently available.",
        "outputs": [],
    }
    assert not out_dir.exists()


def test_runner_publishes_six_outputs_once_after_shared_supervisor_is_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_shared_supervisor import SharedSupervisorResult

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    spec_path.write_text(
        source.read_text(encoding="utf-8").replace(
            "../runs/prompt-control-iclr26-three-model-pilot", "canonical"
        ),
        encoding="utf-8",
    )
    supervisor_calls: list[bool] = []
    summary_calls: list[Path] = []

    def fake_supervisor(*args: object, **kwargs: object) -> SharedSupervisorResult:
        del args, kwargs
        supervisor_calls.append(True)
        return SharedSupervisorResult(
            terminal=True,
            lifecycle_status="COMPLETE",
            scientific_status="INCONCLUSIVE",
            reason="All models terminal.",
            merge_summary={
                "lifecycle_status": "COMPLETE",
                "scientific_status": "INCONCLUSIVE",
            },
        )

    def fake_summary(path: Path) -> dict[str, object]:
        summary_calls.append(path)
        return {
            "scientific_status": "INCONCLUSIVE",
            "reason": "Pilot remains non-production.",
            "record_count": 9,
        }

    monkeypatch.setattr(runner, "run_shared_prompt_control_supervisor", fake_supervisor)
    monkeypatch.setattr(runner, "summarize_internal_evidence", fake_summary)
    out_dir = tmp_path / "out"

    result = runner.run_prompt_control_diagnosis(spec_path, out_dir)

    assert supervisor_calls == [True]
    assert summary_calls == [tmp_path / "canonical"]
    assert result["status"] == "INCONCLUSIVE"
    assert set(result["outputs"]) == set(runner.OUTPUT_FILENAMES)
    assert {path.name for path in out_dir.iterdir()} == set(runner.OUTPUT_FILENAMES)


def test_internal_shared_worker_builds_capped_worker_dependencies_not_exclusive_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_hf import model_slug
    from promptcontrollab.prompt_control_pilot_executor import PilotExecutionResult

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    spec_path.write_text(
        source.read_text(encoding="utf-8").replace(
            "../runs/prompt-control-iclr26-three-model-pilot", "canonical"
        ),
        encoding="utf-8",
    )
    canonical = tmp_path / "canonical"
    model_id = "ibm-granite/granite-4.1-8b"
    shard = Path(f"{canonical}.workers") / model_slug(model_id)
    for name, value in {
        "PCL_PILOT_MODEL_ID": model_id,
        "PCL_PILOT_EVIDENCE_DIR": str(shard.resolve()),
        "PCL_PILOT_BUDGET_PATH": str((canonical / "runtime_budget.json").resolve()),
        "PCL_PILOT_EXECUTION_ATTEMPT": "1",
        "PCL_PILOT_DEFER_OUTPUTS": "1",
        "PCL_PILOT_GPU_INDEX": "3",
    }.items():
        monkeypatch.setenv(name, value)
    shared_dependencies = object()
    monkeypatch.setattr(
        runner,
        "build_shared_worker_dependencies",
        lambda spec: shared_dependencies,
    )
    monkeypatch.setattr(
        runner,
        "build_default_pilot_dependencies",
        lambda spec: (_ for _ in ()).throw(AssertionError("exclusive runtime")),
    )

    def fake_execute(spec: object, *, dependencies: object) -> PilotExecutionResult:
        del spec
        assert dependencies is shared_dependencies
        return PilotExecutionResult(
            lifecycle_status="PREEMPTED",
            scientific_status="INCONCLUSIVE",
            evidence_dir=shard,
            complete_runs=0,
            failed_runs=0,
            preempted_runs=1,
        )

    monkeypatch.setattr(runner, "execute_pilot", fake_execute)

    result = runner.run_prompt_control_diagnosis(spec_path, tmp_path / "out")

    assert result["status"] == "PREEMPTED"
    assert result["outputs"] == []
