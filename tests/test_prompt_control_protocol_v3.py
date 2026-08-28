from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/prompt_control_iclr27_minimal_production.yaml"
REQUIRED_MODELS = (
    "ibm-granite/granite-4.1-8b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
)
CONDITIONAL_MODELS = ("Qwen/Qwen3.5-9B",)
MODEL_PANEL = (*REQUIRED_MODELS, *CONDITIONAL_MODELS)
SHARED_CAPACITY_POLICY: dict[str, object] = {
    "mode": "shared_capacity",
    "admission_window_seconds": 600,
    "poll_seconds": 60,
    "minimum_free_memory_mib": 57344,
    "process_memory_cap_mib": 45056,
    "reserve_memory_mib": 12288,
    "maximum_external_growth_mib": 2048,
    "maximum_median_utilization_percent": 40,
    "maximum_peak_utilization_percent": 70,
    "emergency_free_memory_mib": 10240,
    "external_growth_stop_mib": 8192,
    "maximum_parallel_models": 3,
}

V3_TEXT = """schema: prompt_control_lab.prompt_control_experiment.v3
experiment_id: pcl-iclr27-minimal-production
as_of_date: 2026-08-28
retrieved_date: 2026-08-28
execution_mode: production_training
evidence_dir: /root/pcl_iclr27_minprod_20260828/evidence

models:
  required_ids: ibm-granite/granite-4.1-8b, mistralai/Ministral-3-8B-Instruct-2512-BF16
  conditional_ids: Qwen/Qwen3.5-9B
  input_mode: text_only
  qwen_thinking: off
  substitution_policy: none

tasks:
  required_tasks: ECQA, MATH-500
  strict_parser: deterministic_marker
  normalized_parser: deterministic_marker_boxed_terminal_answer
  model_judge: disabled
  math_prompt_final_instruction: "Final Answer:"
  separate_behavior_reports: parseability, conditional_correctness, overall_behavior_risk

data:
  split_seed: 20260828
  optimization_items: 128
  optimization_role: prompt_training_only
  selection_items: 64
  selection_role: checkpoint_selection_only
  analysis_items: 500
  analysis_role: scientific_analysis_only
  calibration_items: 200
  calibration_p0_items: 32
  calibration_core_items: 168
  development_items: 100
  fully_heldout_items: 200
  tost_items: 300
  tost_role: calibration_plus_development

training:
  stage_one_seeds: 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108
  expansion_seeds: 2109, 2110, 2111, 2112, 2113, 2114, 2115, 2116
  prompt_length: 8
  initialization: distinct_non_special_embeddings
  model_dtype: bfloat16
  prompt_dtype: float32
  optimizer: AdamW
  updates: 100
  learning_rate: 0.1
  weight_decay: 0
  effective_batch_size: 8
  gradient_clip_norm: 1
  checkpoint_steps: 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100
  ecqa_generation_limit: 8
  math_generation_limit: 512
  decoding: greedy

cf_ped:
  calibration_random_prompts: 32
  evaluation_random_prompts: 32
  primary_readout: all_scored_answer_positions
  sensitivity_readout: pre_answer
  position_pooling: shared_hidden_observations
  readout_projection: chunked_float32
  moment_estimator: uncentered_second_moment
  scale_grid: 0.0025, 0.005, 0.01, 0.02
  scale_selection: smallest_common_pass
  cross_fitting_folds: 5
  rank_grid: 1, 2, 4, 8, 16, 32
  rank_selection: one_standard_error_smallest
  integration_orders: 8, 16, 32, 64
  integration_relative_tolerance: 0.01
  integration_near_zero_rule: 1e-6_times_max_one_abs_endpoints
  single_position_disagreement_policy: reject_single_position_claim_only
  full_pair_count: 3
  full_pair_selection: lexicographic
  equivalence_margin_paired_sd: 0.10
  tost_confidence: 0.90
  predictor_features:
    - within_first_order
    - outside_first_order
    - state_norm_start
    - state_norm_end
    - prompt_difference_norm
    - spectral_tail
  ridge_alpha_grid: 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000
  ridge_selection: one_standard_error_strongest_regularization
  baseline_families: norm_only, random_subspace
  random_subspace_baselines: 32
  random_subspace_seeds:
    - 4201
    - 4202
    - 4203
    - 4204
    - 4205
    - 4206
    - 4207
    - 4208
    - 4209
    - 4210
    - 4211
    - 4212
    - 4213
    - 4214
    - 4215
    - 4216
    - 4217
    - 4218
    - 4219
    - 4220
    - 4221
    - 4222
    - 4223
    - 4224
    - 4225
    - 4226
    - 4227
    - 4228
    - 4229
    - 4230
    - 4231
    - 4232
  random_subspace_aggregation: per_item_median
  bootstrap_samples: 10000
  bootstrap_seed: 20260828
  bootstrap_degenerate_policy: inconclusive
  score_only_definition: absolute_paired_token_normalized_loss_difference
  gate_threshold_selection: development_balanced_error_deterministic
  gate_tie_break: score_then_item_pair_lexicographic
  gate_recall_matching: exact_stable_accept_count
  heldout_mae_reduction_threshold: 0.10
  gate_false_accept_reduction_threshold: 0.50
  required_models: ibm-granite/granite-4.1-8b, mistralai/Ministral-3-8B-Instruct-2512-BF16
  required_tasks: ECQA, MATH-500
  required_model_task_cells: 4

routing:
  required_models: ibm-granite/granite-4.1-8b, mistralai/Ministral-3-8B-Instruct-2512-BF16
  required_tasks: ECQA, MATH-500
  numerical_p0_items_per_required_model_task: 32
  numerical_p0_required_passes_per_required_model_task: 32
  numerical_p0_prompt_seed: 2101
  heldout_factorial_items: 128
  arms: baseline, direct_only, propagated_only, both
  direct_definition: final_readout_state_intervention
  propagated_definition: first_layer_full_position_tensor_intervention
  controls: identity, no_op, positive, negative
  identity_noop_max_error: 0.00001
  direction_absolute_tolerance_rule: 1e-6_times_max_one_abs_baseline
  central_finite_difference_relative_error_limit: 0.20
  propagated_failure_policy: disable_causal_routing_language_only

repair:
  required_models: ibm-granite/granite-4.1-8b, mistralai/Ministral-3-8B-Instruct-2512-BF16
  conditional_models: Qwen/Qwen3.5-9B
  tasks: ECQA, MATH-500
  arms: selected, random, wrong
  eligible_pair_selection: first_eligible_lexicographic
  selected_member_rule: worse_calibration_behavior_risk
  updates: 25
  learning_rate: 0.03
  batch_size: 8
  initial_auxiliary_gradient_ratio: 0.10
  stage_one_streams: 3101, 3102, 3103, 3104
  expansion_streams: 3101, 3102, 3103, 3104, 3105, 3106, 3107, 3108
  compute_matching: per_arm_equal_updates_batches_and_examples
  selection_loss_noninferiority: required

runtime:
  dtype: bfloat16
  quantization: none
  local_only: true
  max_required_workers: 2
  conditional_worker_profiles: 1
  scheduler_first: true
  download_serial: true
  idle_seconds: 600
  poll_seconds: 60
  max_gpu_memory_mib: 2048
  max_util_percent: 5
  require_known_mps_mig: true
  min_host_memory_gib: 64
  min_free_disk_gib: 100
  disk_estimate_multiplier: 2
  per_job_hours: 8
  stage_one_gpu_hours: 320
  total_gpu_hours: 640
  environment_retries: 1
  stop_on_external_job: true
  preemption_policy: boundary_only
  no_kill: true
  no_auto_migrate: true
  single_writer: true
  gpu_sharing:
    mode: shared_capacity
    admission_window_seconds: 600
    poll_seconds: 60
    minimum_free_memory_mib: 57344
    process_memory_cap_mib: 45056
    reserve_memory_mib: 12288
    maximum_external_growth_mib: 2048
    maximum_median_utilization_percent: 40
    maximum_peak_utilization_percent: 70
    emergency_free_memory_mib: 10240
    external_growth_stop_mib: 8192
    maximum_parallel_models: 3
"""


def _write_v3(path: Path, text: str = V3_TEXT) -> None:
    path.write_text(text, encoding="utf-8")


def test_v3_example_loads_exact_panel_groups_and_boundaries() -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    spec = load_prompt_control_spec(EXAMPLE)
    normalized = spec.protocol_dict()

    assert spec.schema == "prompt_control_lab.prompt_control_experiment.v3"
    assert spec.execution_mode == "production_training"
    assert spec.as_of_date == "2026-08-28"
    assert spec.retrieved_date == "2026-08-28"
    assert spec.evidence_dir == Path("/root/pcl_iclr27_minprod_20260828/evidence")
    assert tuple(model.model_id for model in spec.model_panel) == MODEL_PANEL
    assert tuple(model.role for model in spec.model_panel) == (
        "main_confirmatory",
        "main_confirmatory",
        "main_extension",
    )
    assert tuple(spec.protocol_groups) == (
        "models",
        "tasks",
        "data",
        "training",
        "cf_ped",
        "routing",
        "repair",
        "runtime",
    )
    assert spec.protocol_groups["tasks"]["strict_parser"] == "deterministic_marker"
    assert spec.protocol_groups["tasks"]["normalized_parser"] == (
        "deterministic_marker_boxed_terminal_answer"
    )
    assert spec.protocol_groups["tasks"]["model_judge"] == "disabled"
    assert spec.protocol_groups["tasks"]["math_prompt_final_instruction"] == "Final Answer:"
    assert spec.protocol_groups["data"]["tost_role"] == "calibration_plus_development"
    assert spec.protocol_groups["cf_ped"]["heldout_mae_reduction_threshold"] == 0.10
    assert (
        spec.protocol_groups["routing"]["numerical_p0_required_passes_per_required_model_task"]
        == 32
    )
    assert spec.protocol_groups["repair"]["expansion_streams"] == (
        "3101, 3102, 3103, 3104, 3105, 3106, 3107, 3108"
    )
    assert spec.protocol_groups["models"]["required_ids"] == ", ".join(REQUIRED_MODELS)
    assert spec.protocol_groups["models"]["conditional_ids"] == CONDITIONAL_MODELS[0]
    assert normalized["model_panel"][0]["protocol_role"] == "required"
    assert normalized["model_panel"][1]["protocol_role"] == "required"
    assert normalized["model_panel"][2]["protocol_role"] == "conditional"
    assert normalized["lifecycle"]["stage_a"]["maximum_scientific_status"] == "INCONCLUSIVE"
    assert normalized["lifecycle"]["full_budget"]["required_model_task_cells"] == 4
    assert normalized["lifecycle"]["full_budget"]["prediction_gate"] == "all_pass"
    assert normalized["lifecycle"]["full_budget"]["repair_gate"] == "all_pass"
    assert (
        normalized["lifecycle"]["full_budget"]["eligible_scientific_status"]
        == "SUPPORTED_WITHIN_SCOPE"
    )
    assert normalized["scientific_boundary"]["configuration_only"] is True
    assert normalized["scientific_boundary"]["results_declared"] is False


def test_v3_execution_dispatches_production_supervisor_before_legacy_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_runner as runner
    from promptcontrollab.prompt_control_production_supervisor import (
        ProductionSupervisorResult,
    )

    spec_path = tmp_path / "v3.yaml"
    _write_v3(spec_path)
    out_dir = tmp_path / "out"
    legacy_calls: list[str] = []

    def unexpected_legacy_call(*args: object, **kwargs: object) -> None:
        del args, kwargs
        legacy_calls.append("called")
        raise AssertionError("legacy evidence/report path was called")

    monkeypatch.setattr(runner, "_inspect_production_evidence", unexpected_legacy_call)
    monkeypatch.setattr(runner, "write_prompt_control_outputs", unexpected_legacy_call)
    monkeypatch.setattr(runner, "scan_prompt_control_outputs", unexpected_legacy_call)
    monkeypatch.setattr(
        runner,
        "run_production_p0_supervisor",
        lambda spec, *, spec_path, out_dir, dependencies: ProductionSupervisorResult(
            required_terminal=False,
            conditional_terminal=False,
            lifecycle_status="QUEUED",
            scientific_status="INCONCLUSIVE",
            conditional_status="QUEUED",
            reason="required_p0_waiting_for_shared_capacity",
        ),
    )

    dependency = object()
    summary = runner.run_prompt_control_diagnosis(
        spec_path,
        out_dir,
        production_supervisor_dependencies=dependency,
    )

    assert summary == {
        "status": "QUEUED",
        "lifecycle_status": "QUEUED",
        "scientific_status": "INCONCLUSIVE",
        "scientific_validation": False,
        "reason": "required_p0_waiting_for_shared_capacity",
        "outputs": [],
    }
    assert legacy_calls == []
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_v3_rejects_boolean_inside_numeric_protocol_sequence(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "boolean-rank.yaml"
    text = V3_TEXT.replace(
        "  rank_grid: 1, 2, 4, 8, 16, 32",
        "  rank_grid:\n    - true\n    - 2\n    - 4\n    - 8\n    - 16\n    - 32",
    )
    _write_v3(path, text)

    with pytest.raises(ValueError, match=r"cf_ped\.rank_grid.*boolean"):
        load_prompt_control_spec(path)


@pytest.mark.parametrize(  # type: ignore[misc]
    "raw_value",
    ([True, 2], "true, 2"),
)
def test_numeric_sequence_parser_rejects_boolean_tokens(raw_value: object) -> None:
    from promptcontrollab.prompt_control_schema import _protocol_number_tuple

    with pytest.raises(ValueError, match="boolean"):
        _protocol_number_tuple(raw_value, "test.sequence")


def test_v3_normalization_preserves_every_frozen_group_value(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "v3.yaml"
    _write_v3(path)
    groups = load_prompt_control_spec(path).protocol_dict()["groups"]

    assert groups["data"] == {
        "split_seed": 20260828,
        "optimization_items": 128,
        "optimization_role": "prompt_training_only",
        "selection_items": 64,
        "selection_role": "checkpoint_selection_only",
        "analysis_items": 500,
        "analysis_role": "scientific_analysis_only",
        "calibration_items": 200,
        "calibration_p0_items": 32,
        "calibration_core_items": 168,
        "development_items": 100,
        "fully_heldout_items": 200,
        "tost_items": 300,
        "tost_role": "calibration_plus_development",
    }
    assert groups["tasks"] == {
        "required_tasks": "ECQA, MATH-500",
        "strict_parser": "deterministic_marker",
        "normalized_parser": "deterministic_marker_boxed_terminal_answer",
        "model_judge": "disabled",
        "math_prompt_final_instruction": "Final Answer:",
        "separate_behavior_reports": (
            "parseability, conditional_correctness, overall_behavior_risk"
        ),
    }
    assert groups["training"]["stage_one_seeds"] == "2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108"
    assert groups["training"]["expansion_seeds"] == "2109, 2110, 2111, 2112, 2113, 2114, 2115, 2116"
    assert groups["training"]["checkpoint_steps"] == "0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100"
    assert groups["cf_ped"]["scale_grid"] == "0.0025, 0.005, 0.01, 0.02"
    assert groups["cf_ped"]["predictor_features"] == [
        "within_first_order",
        "outside_first_order",
        "state_norm_start",
        "state_norm_end",
        "prompt_difference_norm",
        "spectral_tail",
    ]
    assert groups["cf_ped"]["readout_projection"] == "chunked_float32"
    assert groups["cf_ped"]["single_position_disagreement_policy"] == (
        "reject_single_position_claim_only"
    )
    assert groups["cf_ped"]["heldout_mae_reduction_threshold"] == 0.10
    assert groups["cf_ped"]["gate_false_accept_reduction_threshold"] == 0.50
    assert groups["cf_ped"]["ridge_selection"] == (
        "one_standard_error_strongest_regularization"
    )
    assert groups["cf_ped"]["bootstrap_samples"] == 10000
    assert groups["cf_ped"]["bootstrap_seed"] == 20260828
    assert groups["cf_ped"]["score_only_definition"] == (
        "absolute_paired_token_normalized_loss_difference"
    )
    assert groups["cf_ped"]["gate_threshold_selection"] == (
        "development_balanced_error_deterministic"
    )
    assert groups["cf_ped"]["gate_tie_break"] == (
        "score_then_item_pair_lexicographic"
    )
    assert groups["cf_ped"]["required_model_task_cells"] == 4
    assert groups["routing"]["heldout_factorial_items"] == 128
    assert groups["routing"]["numerical_p0_items_per_required_model_task"] == 32
    assert groups["routing"]["numerical_p0_required_passes_per_required_model_task"] == 32
    assert groups["routing"]["numerical_p0_prompt_seed"] == 2101
    assert groups["routing"]["direct_definition"] == "final_readout_state_intervention"
    assert groups["routing"]["propagated_definition"] == (
        "first_layer_full_position_tensor_intervention"
    )
    assert groups["routing"]["identity_noop_max_error"] == 0.00001
    assert groups["routing"]["central_finite_difference_relative_error_limit"] == 0.20
    assert groups["repair"]["stage_one_streams"] == "3101, 3102, 3103, 3104"
    assert groups["repair"]["expansion_streams"] == (
        "3101, 3102, 3103, 3104, 3105, 3106, 3107, 3108"
    )
    assert groups["runtime"]["stage_one_gpu_hours"] == 320
    assert groups["runtime"]["gpu_sharing"] == SHARED_CAPACITY_POLICY


@pytest.mark.parametrize(  # type: ignore[misc]
    ("needle", "replacement", "match"),
    [
        (
            "evidence_dir: /root/pcl_iclr27_minprod_20260828/evidence",
            "evidence_dir: /root/pcl_iclr27_minprod_20260828/evidence\nunapproved_root: value",
            "protocol v3.*unknown fields",
        ),
        ("execution_mode: production_training\n", "", "protocol v3.*missing required fields"),
        (
            "  substitution_policy: none",
            "  substitution_policy: none\n  unapproved_model_option: value",
            "models group.*unknown fields",
        ),
        ("  substitution_policy: none\n", "", "models group.*missing required fields"),
        (
            "    maximum_parallel_models: 3",
            "    maximum_parallel_models: 3\n    unapproved_capacity_option: 1",
            "runtime\\.gpu_sharing.*unknown fields",
        ),
        (
            "    emergency_free_memory_mib: 10240\n",
            "",
            "runtime\\.gpu_sharing.*missing required fields",
        ),
    ],
)
def test_v3_rejects_unknown_or_missing_fields_at_each_supported_level(
    tmp_path: Path, needle: str, replacement: str, match: str
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "closed.yaml"
    _write_v3(path, V3_TEXT.replace(needle, replacement))

    with pytest.raises(ValueError, match=match):
        load_prompt_control_spec(path)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("needle", "replacement", "match"),
    [
        ("retrieved_date: 2026-08-28", "retrieved_date: 2026-08-27", "retrieved_date"),
        (
            "conditional_ids: Qwen/Qwen3.5-9B",
            "conditional_ids: vendor/substitute",
            "conditional_ids",
        ),
        ("analysis_items: 500", "analysis_items: 499", "data.analysis_items"),
        (
            "expansion_seeds: 2109, 2110, 2111, 2112, 2113, 2114, 2115, 2116",
            "expansion_seeds: 2109",
            "training.expansion_seeds",
        ),
        (
            "scale_selection: smallest_common_pass",
            "scale_selection: largest_pass",
            "cf_ped.scale_selection",
        ),
        (
            "model_judge: disabled",
            "model_judge: enabled",
            "tasks.model_judge",
        ),
        (
            "normalized_parser: deterministic_marker_boxed_terminal_answer",
            "normalized_parser: model_judge",
            "tasks.normalized_parser",
        ),
        (
            "tost_role: calibration_plus_development",
            "tost_role: development_plus_fully_heldout",
            "data.tost_role",
        ),
        (
            "readout_projection: chunked_float32",
            "readout_projection: full_bfloat16",
            "cf_ped.readout_projection",
        ),
        (
            "gate_false_accept_reduction_threshold: 0.50",
            "gate_false_accept_reduction_threshold: 0.49",
            "cf_ped.gate_false_accept_reduction_threshold",
        ),
        (
            "gate_threshold_selection: development_balanced_error_deterministic",
            "gate_threshold_selection: heldout_best",
            "cf_ped.gate_threshold_selection",
        ),
        (
            "bootstrap_seed: 20260828",
            "bootstrap_seed: 7",
            "cf_ped.bootstrap_seed",
        ),
        (
            "heldout_factorial_items: 128",
            "heldout_factorial_items: 127",
            "routing.heldout_factorial_items",
        ),
        (
            "identity_noop_max_error: 0.00001",
            "identity_noop_max_error: 0.00002",
            "routing.identity_noop_max_error",
        ),
        (
            "direct_definition: final_readout_state_intervention",
            "direct_definition: target_path_effect",
            "routing.direct_definition",
        ),
        (
            "numerical_p0_required_passes_per_required_model_task: 32",
            "numerical_p0_required_passes_per_required_model_task: 31",
            "routing.numerical_p0_required_passes_per_required_model_task",
        ),
        (
            "numerical_p0_prompt_seed: 2101",
            "numerical_p0_prompt_seed: 2102",
            "routing.numerical_p0_prompt_seed",
        ),
        (
            "eligible_pair_selection: first_eligible_lexicographic",
            "eligible_pair_selection: random",
            "repair.eligible_pair_selection",
        ),
        (
            "expansion_streams: 3101, 3102, 3103, 3104, 3105, 3106, 3107, 3108",
            "expansion_streams: 3105, 3106, 3107, 3108",
            "repair.expansion_streams",
        ),
        ("stage_one_gpu_hours: 320", "stage_one_gpu_hours: 319", "runtime.stage_one_gpu_hours"),
    ],
)
def test_v3_rejects_frozen_value_drift(
    tmp_path: Path, needle: str, replacement: str, match: str
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "drift.yaml"
    _write_v3(path, V3_TEXT.replace(needle, replacement))

    with pytest.raises(ValueError, match=match):
        load_prompt_control_spec(path)


def test_v3_rejects_model_role_merging_or_substitution(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "roles.yaml"
    required_line = (
        "  required_ids: ibm-granite/granite-4.1-8b, mistralai/Ministral-3-8B-Instruct-2512-BF16"
    )
    merged = V3_TEXT.replace(
        f"{required_line}\n  conditional_ids: Qwen/Qwen3.5-9B",
        f"{required_line}, Qwen/Qwen3.5-9B\n  conditional_ids: Qwen/Qwen3.5-9B",
    )
    _write_v3(path, merged)

    with pytest.raises(ValueError, match=r"models\.required_ids"):
        load_prompt_control_spec(path)


def test_v1_and_v2_modes_remain_version_scoped(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    v1 = tmp_path / "v1.yaml"
    v1.write_text(
        """schema: prompt_control_lab.prompt_control_experiment.v1
experiment_id: pcl-v1
as_of_date: 2026-08-26
retrieved_date: 2026-08-26
input_mode: text_only
qwen_thinking: off
readout_position: pre_answer
operating_points: trained_prompt, zero_prompt
calibration_distribution: independent_random_prompts
readout_positions: pre_answer, answer_prefix
tail_cumulative_effect_limit: 0.10
production_evidence_dir:
""",
        encoding="utf-8",
    )
    assert load_prompt_control_spec(v1).execution_mode == "diagnose_only"

    v2_text = (ROOT / "examples/prompt_control_iclr26.yaml").read_text(encoding="utf-8")
    v2 = tmp_path / "v2.yaml"
    v2.write_text(v2_text, encoding="utf-8")
    assert load_prompt_control_spec(v2).execution_mode == "pilot_training"

    v2.write_text(
        v2_text.replace("execution_mode: pilot_training", "execution_mode: production_training"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="execution_mode"):
        load_prompt_control_spec(v2)


def test_v3_example_excludes_opaque_submission_metadata() -> None:
    from promptcontrollab.prompt_control_schema import read_prompt_control_spec_yaml

    payload = read_prompt_control_spec_yaml(EXAMPLE)
    keys = {key.lower() for key in _walk_keys(payload)}
    reserved = {
        "".join(parts)
        for parts in (
            ("check", "sum"),
            ("finger", "print"),
            ("di", "gest"),
            ("long", "_hex"),
        )
    }
    assert keys.isdisjoint(reserved)


def _walk_keys(value: object) -> list[str]:
    if isinstance(value, Mapping):
        return [child for key, nested in value.items() for child in (str(key), *_walk_keys(nested))]
    if isinstance(value, list):
        return [child for nested in value for child in _walk_keys(nested)]
    return []
