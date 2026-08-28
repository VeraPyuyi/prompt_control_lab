"""Semantic raw records for the prompt-control research workflow.

The records in this module deliberately describe an experiment in terms a
researcher can read and reproduce.  They do not inherit the summary-only
evidence adapter used by the general PromptControlLab workflow.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import TypeAlias, cast

from promptcontrollab.files import JsonDict


class DiagnosticStatus(str, Enum):
    """Closed set of outcomes emitted by paper-specific diagnostics."""

    INVALID = "INVALID"
    DESCRIPTIVE_ONLY = "DESCRIPTIVE_ONLY"
    INCONCLUSIVE = "INCONCLUSIVE"
    FALSIFIED = "FALSIFIED"
    SUPPORTED_WITHIN_SCOPE = "SUPPORTED_WITHIN_SCOPE"


# Kept as an explicit public alias so runner code can use the domain-oriented
# name without introducing a second, drifting enum.
PromptControlStatus: TypeAlias = DiagnosticStatus


class ExecutionMode(str, Enum):
    """Closed execution modes for the versioned prompt-control protocol."""

    DIAGNOSE_ONLY = "diagnose_only"
    PILOT_SMOKE = "pilot_smoke"
    PILOT_TRAINING = "pilot_training"
    PRODUCTION_TRAINING = "production_training"


PROMPT_CONTROL_SPEC_V1 = "prompt_control_lab.prompt_control_experiment.v1"
PROMPT_CONTROL_SPEC_V2 = "prompt_control_lab.prompt_control_experiment.v2"
PROMPT_CONTROL_SPEC_V3 = "prompt_control_lab.prompt_control_experiment.v3"

V3_REQUIRED_MODEL_IDS = (
    "ibm-granite/granite-4.1-8b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
)
V3_CONDITIONAL_MODEL_IDS = ("Qwen/Qwen3.5-9B",)

_V1_FIELDS = {
    "schema",
    "experiment_id",
    "as_of_date",
    "retrieved_date",
    "execution_mode",
    "input_mode",
    "qwen_thinking",
    "readout_position",
    "operating_points",
    "calibration_distribution",
    "readout_positions",
    "tail_cumulative_effect_limit",
    "models",
    "main_confirmatory_models",
    "main_extension_models",
    "scale_bridge_models",
    "architecture_boundary_models",
    "historical_bridge_models",
    "mechanism_tasks",
    "pressure_tasks",
    "main_training_seeds",
    "primary_prompt_length",
    "sensitivity_prompt_length",
    "sensitivity_tasks",
    "calibration_random_prompts",
    "evaluation_random_prompts",
    "cross_fitting_folds",
    "large_task_calibration_items",
    "large_task_development_items",
    "large_task_held_out_items",
    "gpqa_calibration_percent",
    "gpqa_development_percent",
    "gpqa_held_out_percent",
    "routing_models",
    "routing_tasks",
    "routing_paired_held_out_items",
    "routing_arms",
    "repair_models",
    "repair_tasks",
    "repair_new_seeds_per_arm",
    "repair_arms",
    "preregistered_sensitivities",
    "behavior_endpoints",
    "comparison_arms",
    "production_evidence_dir",
}

_V2_ROOT_FIELDS = {
    "schema",
    "experiment_id",
    "as_of_date",
    "retrieved_date",
    "execution_mode",
    "evidence_dir",
    "models",
    "tasks",
    "data",
    "training",
    "cf_ped",
    "routing",
    "repair",
    "runtime",
}
_V2_GROUP_FIELDS = {
    "models": {"ids", "input_mode", "qwen_thinking"},
    "tasks": {"pilot"},
    "data": {
        "split_seed",
        "optimization_items",
        "selection_items",
        "p0_items",
        "crossfit_items",
        "pseudo_heldout_items",
        "load_development",
        "load_fully_heldout",
        "max_tokens",
    },
    "training": {
        "seeds",
        "prompt_length",
        "initialization",
        "model_dtype",
        "prompt_dtype",
        "optimizer",
        "updates",
        "learning_rate",
        "weight_decay",
        "effective_batch_size",
        "gradient_clip_norm",
        "checkpoint_steps",
        "ecqa_generation_limit",
        "math_generation_limit",
        "greedy_only",
    },
    "cf_ped": {
        "calibration_random_prompts",
        "evaluation_random_prompts",
        "operating_points",
        "calibration_distribution",
        "perturbation_norm",
        "readout_position",
        "readout_positions",
        "scale_grid",
        "equivalence_margin_paired_sd",
        "tost_confidence",
        "rank_grid",
        "rank_selection",
        "integration_orders",
        "integration_relative_tolerance",
        "integration_absolute_rule",
        "random_baselines",
        "random_baseline_aggregation",
        "ridge_feature_schema",
        "ridge_alpha_grid",
        "ridge_selection",
        "operating_subspace_overlap",
        "operating_sign_agreement",
        "operating_mae_degradation",
        "multi_position_sign_agreement",
        "multi_position_within_share_difference",
        "tail_cumulative_effect_limit",
    },
    "routing": {
        "factorial_models",
        "qwen_model",
        "tasks",
        "p0_items",
        "arms",
        "controls",
        "qwen_paths",
        "separate_architecture_summary",
    },
    "repair": {
        "models",
        "tasks",
        "arms",
        "updates",
        "learning_rate",
        "batch_size",
        "auxiliary_gradient_ratio",
        "wrong_cycle",
        "random_policy",
        "eligible_pairs_only",
    },
    "runtime": {
        "dtype",
        "quantization",
        "local_only",
        "max_parallel_runs",
        "scheduler_first",
        "download_serial",
        "idle_seconds",
        "poll_seconds",
        "max_gpu_memory_mib",
        "max_util_percent",
        "require_known_mps_mig",
        "min_host_memory_gib",
        "min_free_disk_gib",
        "disk_estimate_multiplier",
        "per_job_hours",
        "total_gpu_hours",
        "max_retries",
        "stop_on_external_job",
        "no_kill",
        "no_auto_migrate",
    },
}
_V2_RUNTIME_OPTIONAL_FIELDS = {"gpu_sharing"}
_V2_SHARED_CAPACITY_POLICY: dict[str, object] = {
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

_V3_ROOT_FIELDS = set(_V2_ROOT_FIELDS)
_V3_FROZEN_GROUP_VALUES: dict[str, dict[str, object]] = {
    "models": {
        "required_ids": V3_REQUIRED_MODEL_IDS,
        "conditional_ids": V3_CONDITIONAL_MODEL_IDS,
        "input_mode": "text_only",
        "qwen_thinking": "off",
        "substitution_policy": "none",
    },
    "tasks": {
        "required_tasks": ("ECQA", "MATH-500"),
        "strict_parser": "deterministic_marker",
        "normalized_parser": "deterministic_marker_boxed_terminal_answer",
        "model_judge": "disabled",
        "math_prompt_final_instruction": "Final Answer:",
        "separate_behavior_reports": (
            "parseability",
            "conditional_correctness",
            "overall_behavior_risk",
        ),
    },
    "data": {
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
    },
    "training": {
        "stage_one_seeds": tuple(range(2101, 2109)),
        "expansion_seeds": tuple(range(2109, 2117)),
        "prompt_length": 8,
        "initialization": "distinct_non_special_embeddings",
        "model_dtype": "bfloat16",
        "prompt_dtype": "float32",
        "optimizer": "AdamW",
        "updates": 100,
        "learning_rate": 0.1,
        "weight_decay": 0,
        "effective_batch_size": 8,
        "gradient_clip_norm": 1,
        "checkpoint_steps": tuple(range(0, 101, 10)),
        "ecqa_generation_limit": 8,
        "math_generation_limit": 512,
        "decoding": "greedy",
    },
    "cf_ped": {
        "calibration_random_prompts": 32,
        "evaluation_random_prompts": 32,
        "primary_readout": "all_scored_answer_positions",
        "sensitivity_readout": "pre_answer",
        "position_pooling": "shared_hidden_observations",
        "readout_projection": "chunked_float32",
        "moment_estimator": "uncentered_second_moment",
        "scale_grid": (0.0025, 0.005, 0.01, 0.02),
        "scale_selection": "smallest_common_pass",
        "cross_fitting_folds": 5,
        "rank_grid": (1, 2, 4, 8, 16, 32),
        "rank_selection": "one_standard_error_smallest",
        "integration_orders": (8, 16, 32, 64),
        "integration_relative_tolerance": 0.01,
        "integration_near_zero_rule": "1e-6_times_max_one_abs_endpoints",
        "single_position_disagreement_policy": "reject_single_position_claim_only",
        "full_pair_count": 3,
        "full_pair_selection": "lexicographic",
        "equivalence_margin_paired_sd": 0.10,
        "tost_confidence": 0.90,
        "predictor_features": (
            "within_first_order",
            "outside_first_order",
            "state_norm_start",
            "state_norm_end",
            "prompt_difference_norm",
            "spectral_tail",
        ),
        "ridge_alpha_grid": tuple(10.0**power for power in range(-4, 5)),
        "ridge_selection": "one_standard_error_strongest_regularization",
        "baseline_families": ("norm_only", "random_subspace"),
        "random_subspace_baselines": 32,
        "random_subspace_seeds": tuple(range(4201, 4233)),
        "random_subspace_aggregation": "per_item_median",
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260828,
        "bootstrap_degenerate_policy": "inconclusive",
        "score_only_definition": "absolute_paired_token_normalized_loss_difference",
        "gate_threshold_selection": "development_balanced_error_deterministic",
        "gate_tie_break": "score_then_item_pair_lexicographic",
        "gate_recall_matching": "exact_stable_accept_count",
        "heldout_mae_reduction_threshold": 0.10,
        "gate_false_accept_reduction_threshold": 0.50,
        "required_models": V3_REQUIRED_MODEL_IDS,
        "required_tasks": ("ECQA", "MATH-500"),
        "required_model_task_cells": 4,
    },
    "routing": {
        "required_models": V3_REQUIRED_MODEL_IDS,
        "required_tasks": ("ECQA", "MATH-500"),
        "numerical_p0_items_per_required_model_task": 32,
        "numerical_p0_required_passes_per_required_model_task": 32,
        "numerical_p0_prompt_seed": 2101,
        "heldout_factorial_items": 128,
        "arms": ("baseline", "direct_only", "propagated_only", "both"),
        "direct_definition": "final_readout_state_intervention",
        "propagated_definition": "first_layer_full_position_tensor_intervention",
        "controls": ("identity", "no_op", "positive", "negative"),
        "identity_noop_max_error": 0.00001,
        "direction_absolute_tolerance_rule": "1e-6_times_max_one_abs_baseline",
        "central_finite_difference_relative_error_limit": 0.20,
        "propagated_failure_policy": "disable_causal_routing_language_only",
    },
    "repair": {
        "required_models": V3_REQUIRED_MODEL_IDS,
        "conditional_models": V3_CONDITIONAL_MODEL_IDS,
        "tasks": ("ECQA", "MATH-500"),
        "arms": ("selected", "random", "wrong"),
        "eligible_pair_selection": "first_eligible_lexicographic",
        "selected_member_rule": "worse_calibration_behavior_risk",
        "updates": 25,
        "learning_rate": 0.03,
        "batch_size": 8,
        "initial_auxiliary_gradient_ratio": 0.10,
        "stage_one_streams": (3101, 3102, 3103, 3104),
        "expansion_streams": tuple(range(3101, 3109)),
        "compute_matching": "per_arm_equal_updates_batches_and_examples",
        "selection_loss_noninferiority": "required",
    },
    "runtime": {
        "dtype": "bfloat16",
        "quantization": "none",
        "local_only": True,
        "max_required_workers": 2,
        "conditional_worker_profiles": 1,
        "scheduler_first": True,
        "download_serial": True,
        "idle_seconds": 600,
        "poll_seconds": 60,
        "max_gpu_memory_mib": 2048,
        "max_util_percent": 5,
        "require_known_mps_mig": True,
        "min_host_memory_gib": 64,
        "min_free_disk_gib": 100,
        "disk_estimate_multiplier": 2,
        "per_job_hours": 8,
        "stage_one_gpu_hours": 320,
        "total_gpu_hours": 640,
        "environment_retries": 1,
        "stop_on_external_job": True,
        "preemption_policy": "boundary_only",
        "no_kill": True,
        "no_auto_migrate": True,
        "single_writer": True,
    },
}
_V3_GROUP_FIELDS = {
    name: set(values) | ({"gpu_sharing"} if name == "runtime" else set())
    for name, values in _V3_FROZEN_GROUP_VALUES.items()
}


def read_prompt_control_spec_yaml(path: Path) -> JsonDict:
    """Read the deliberately small YAML subset used by grouped protocols.

    Keeping this reader local avoids making a YAML package a core dependency while
    still representing the eight protocol groups as real nested objects.  The only
    supported third level is the closed ``runtime.gpu_sharing`` policy.
    """

    if not path.exists():
        msg = f"Prompt-control spec does not exist: {path}"
        raise ValueError(msg)
    payload: JsonDict = {}
    current_group: dict[str, object] | None = None
    current_group_name: str | None = None
    current_subgroup: dict[str, object] | None = None
    current_list: list[object] | None = None
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip())]:
            message = f"Tabs are not allowed in protocol indentation at {path}:{line_number}"
            raise ValueError(message)
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if stripped.startswith("- "):
            if current_list is None or indent != 4:
                raise ValueError(f"Unexpected list item at {path}:{line_number}")
            current_list.append(_parse_protocol_scalar(stripped[2:].strip()))
            continue
        if ":" not in stripped:
            raise ValueError(f"Expected `key: value` at {path}:{line_number}")
        key, raw_value = stripped.split(":", maxsplit=1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty protocol key at {path}:{line_number}")
        value = raw_value.strip()
        current_list = None
        if indent == 0:
            if key in payload:
                raise ValueError(f"Duplicate protocol field {key!r} at {path}:{line_number}")
            if value:
                payload[key] = _parse_protocol_scalar(value)
                current_group = None
                current_group_name = None
                current_subgroup = None
            elif key not in _V2_GROUP_FIELDS:
                payload[key] = ""
                current_group = None
                current_group_name = None
                current_subgroup = None
            else:
                group: dict[str, object] = {}
                payload[key] = group
                current_group = group
                current_group_name = key
                current_subgroup = None
            continue
        if indent == 4 and current_subgroup is not None:
            if key in current_subgroup:
                location = f"runtime.gpu_sharing.{key}"
                raise ValueError(f"Duplicate protocol field {location!r} at {path}:{line_number}")
            if not value:
                raise ValueError(
                    f"runtime.gpu_sharing values must be scalars at {path}:{line_number}"
                )
            current_subgroup[key] = _parse_protocol_scalar(value)
            continue
        if indent != 2 or current_group is None or current_group_name is None:
            raise ValueError(f"Protocol nesting must use two spaces at {path}:{line_number}")
        current_subgroup = None
        if key in current_group:
            location = f"{current_group_name}.{key}"
            raise ValueError(f"Duplicate protocol field {location!r} at {path}:{line_number}")
        if value:
            current_group[key] = _parse_protocol_scalar(value)
        elif current_group_name == "runtime" and key == "gpu_sharing":
            subgroup: dict[str, object] = {}
            current_group[key] = subgroup
            current_subgroup = subgroup
        else:
            values: list[object] = []
            current_group[key] = values
            current_list = values
    return payload


def validate_prompt_control_spec_shape(payload: Mapping[str, object]) -> ExecutionMode:
    """Validate version, closed fields, groups, and execution-mode boundary."""

    schema = payload.get("schema")
    if schema == PROMPT_CONTROL_SPEC_V1:
        _reject_unknown_fields(payload, _V1_FIELDS, "protocol v1")
        raw_mode = payload.get("execution_mode", ExecutionMode.DIAGNOSE_ONLY.value)
        if raw_mode != ExecutionMode.DIAGNOSE_ONLY.value:
            raise ValueError("protocol v1 supports execution_mode=diagnose_only only")
        return ExecutionMode.DIAGNOSE_ONLY
    if schema not in {PROMPT_CONTROL_SPEC_V2, PROMPT_CONTROL_SPEC_V3}:
        msg = (
            f"Expected schema {PROMPT_CONTROL_SPEC_V1!r} or "
            f"{PROMPT_CONTROL_SPEC_V2!r} or {PROMPT_CONTROL_SPEC_V3!r}, got {schema!r}"
        )
        raise ValueError(msg)

    if schema == PROMPT_CONTROL_SPEC_V2:
        _validate_grouped_protocol_shape(
            payload,
            root_fields=_V2_ROOT_FIELDS,
            group_fields=_V2_GROUP_FIELDS,
            location="protocol v2",
            runtime_optional_fields=_V2_RUNTIME_OPTIONAL_FIELDS,
        )
        runtime = cast(Mapping[str, object], payload["runtime"])
        if "gpu_sharing" in runtime:
            _validate_shared_capacity_group(runtime["gpu_sharing"])
        _validate_frozen_v2_values(payload)
        raw_mode = payload.get("execution_mode")
        allowed_modes = (
            ExecutionMode.DIAGNOSE_ONLY,
            ExecutionMode.PILOT_SMOKE,
            ExecutionMode.PILOT_TRAINING,
        )
        if raw_mode not in {mode.value for mode in allowed_modes}:
            choices = ", ".join(mode.value for mode in allowed_modes)
            raise ValueError(f"execution_mode must be one of: {choices}")
        evidence_dir = payload.get("evidence_dir")
        if not isinstance(evidence_dir, str) or not evidence_dir.strip():
            raise ValueError("evidence_dir must be a non-empty path string")
        return ExecutionMode(str(raw_mode))

    _validate_grouped_protocol_shape(
        payload,
        root_fields=_V3_ROOT_FIELDS,
        group_fields=_V3_GROUP_FIELDS,
        location="protocol v3",
    )
    runtime = cast(Mapping[str, object], payload["runtime"])
    _validate_shared_capacity_group(runtime["gpu_sharing"])
    _validate_frozen_v3_values(payload)
    if payload.get("execution_mode") != ExecutionMode.PRODUCTION_TRAINING.value:
        raise ValueError("protocol v3 supports execution_mode=production_training only")
    evidence_dir = payload.get("evidence_dir")
    expected_evidence_dir = "/root/pcl_iclr27_minprod_20260828/evidence"
    if evidence_dir != expected_evidence_dir:
        raise ValueError(f"evidence_dir must be frozen at {expected_evidence_dir!r}")
    return ExecutionMode.PRODUCTION_TRAINING


def _validate_grouped_protocol_shape(
    payload: Mapping[str, object],
    *,
    root_fields: set[str],
    group_fields: Mapping[str, set[str]],
    location: str,
    runtime_optional_fields: set[str] | None = None,
) -> None:
    _require_exact_fields(payload, root_fields, location)
    for group_name, allowed_fields in group_fields.items():
        raw_group = payload.get(group_name)
        if not isinstance(raw_group, Mapping):
            raise ValueError(f"{group_name} must be an object")
        optional_fields = runtime_optional_fields if group_name == "runtime" else None
        _require_exact_fields(
            raw_group,
            allowed_fields,
            f"{group_name} group",
            optional=optional_fields,
        )


def _validate_shared_capacity_group(raw_value: object) -> None:
    if not isinstance(raw_value, Mapping):
        raise ValueError("runtime.gpu_sharing must be an object")
    _require_exact_fields(
        raw_value,
        set(_V2_SHARED_CAPACITY_POLICY),
        "runtime.gpu_sharing",
    )
    _validate_shared_capacity_policy(raw_value)


def _reject_unknown_fields(value: Mapping[str, object], allowed: set[str], location: str) -> None:
    unknown = sorted(str(key) for key in set(value) - allowed)
    if unknown:
        raise ValueError(f"{location} has unknown fields: {unknown}")


def _require_exact_fields(
    value: Mapping[str, object],
    expected: set[str],
    location: str,
    *,
    optional: set[str] | None = None,
) -> None:
    allowed = expected | (optional or set())
    _reject_unknown_fields(value, allowed, location)
    missing = sorted(expected - set(value))
    if missing:
        raise ValueError(f"{location} is missing required fields: {missing}")


def _validate_shared_capacity_policy(value: Mapping[str, object]) -> None:
    expected_mode = _V2_SHARED_CAPACITY_POLICY["mode"]
    if value["mode"] != expected_mode:
        raise ValueError(f"runtime.gpu_sharing.mode must be frozen at {expected_mode!r}")
    for field_name, expected_value in _V2_SHARED_CAPACITY_POLICY.items():
        if field_name == "mode":
            continue
        raw_value = value[field_name]
        location = f"runtime.gpu_sharing.{field_name}"
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            raise ValueError(f"{location} must be numeric")
        if raw_value != expected_value:
            raise ValueError(f"{location} must be frozen at {expected_value}")


def _parse_protocol_scalar(value: str) -> object:
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _validate_frozen_v2_values(payload: Mapping[str, object]) -> None:
    models = cast(Mapping[str, object], payload["models"])
    tasks = cast(Mapping[str, object], payload["tasks"])
    data = cast(Mapping[str, object], payload["data"])
    training = cast(Mapping[str, object], payload["training"])
    cf_ped = cast(Mapping[str, object], payload["cf_ped"])
    routing = cast(Mapping[str, object], payload["routing"])
    repair = cast(Mapping[str, object], payload["repair"])
    runtime = cast(Mapping[str, object], payload["runtime"])
    expected_sequences = {
        "models.ids": (
            (
                "ibm-granite/granite-4.1-8b",
                "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                "Qwen/Qwen3.5-9B",
            ),
            models["ids"],
        ),
        "tasks.pilot": (("ECQA", "MATH-500"), tasks["pilot"]),
        "training.seeds": ((1101.0, 1102.0, 1103.0, 1104.0), training["seeds"]),
        "training.checkpoint_steps": (
            tuple(float(value) for value in range(0, 101, 10)),
            training["checkpoint_steps"],
        ),
        "cf_ped.scale_grid": ((0.005, 0.01, 0.02, 0.05), cf_ped["scale_grid"]),
        "cf_ped.rank_grid": ((1.0, 2.0, 4.0, 8.0, 16.0, 32.0), cf_ped["rank_grid"]),
        "cf_ped.ridge_feature_schema": (
            (
                "within_first_order",
                "outside_first_order",
                "state_norm_start",
                "state_norm_end",
                "prompt_norm",
                "spectral_tail",
            ),
            cf_ped["ridge_feature_schema"],
        ),
        "cf_ped.operating_points": (
            (
                "trained_prompt",
                "zero_prompt",
                "second_independent_calibration_draw",
            ),
            cf_ped["operating_points"],
        ),
        "cf_ped.readout_positions": (
            ("pre_answer", "all_scored_answer_positions"),
            cf_ped["readout_positions"],
        ),
        "cf_ped.integration_orders": ((8.0, 16.0, 32.0, 64.0), cf_ped["integration_orders"]),
        "cf_ped.ridge_alpha_grid": (
            tuple(10.0**power for power in range(-4, 5)),
            cf_ped["ridge_alpha_grid"],
        ),
        "routing.factorial_models": (
            (
                "ibm-granite/granite-4.1-8b",
                "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            ),
            routing["factorial_models"],
        ),
        "routing.tasks": (("ECQA", "MATH-500"), routing["tasks"]),
        "routing.arms": (
            ("baseline", "direct_only", "propagated_only", "both"),
            routing["arms"],
        ),
        "routing.controls": (
            ("identity", "no_op", "positive", "negative"),
            routing["controls"],
        ),
        "routing.qwen_paths": (("full_attention", "deltanet"), routing["qwen_paths"]),
        "repair.arms": (("selected", "random", "wrong"), repair["arms"]),
        "repair.models": (
            (
                "ibm-granite/granite-4.1-8b",
                "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                "Qwen/Qwen3.5-9B",
            ),
            repair["models"],
        ),
        "repair.tasks": (("ECQA", "MATH-500"), repair["tasks"]),
        "repair.wrong_cycle": (
            ("control", "state", "route", "parse", "control"),
            repair["wrong_cycle"],
        ),
    }
    for location, (expected_sequence, raw_value) in expected_sequences.items():
        if expected_sequence and isinstance(expected_sequence[0], str):
            actual_text = _protocol_text_tuple(raw_value, location)
            if actual_text != expected_sequence:
                raise ValueError(f"{location} must be frozen at {expected_sequence}")
        else:
            actual = _protocol_number_tuple(raw_value, location)
            expected_numbers = cast(tuple[float, ...], expected_sequence)
            if len(actual) != len(expected_numbers) or any(
                not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
                for left, right in zip(actual, expected_numbers, strict=True)
            ):
                raise ValueError(f"{location} must be frozen at {expected_numbers}")
    expected_scalars: tuple[tuple[str, object, float], ...] = (
        ("data.split_seed", data["split_seed"], 20260826.0),
        ("data.optimization_items", data["optimization_items"], 128.0),
        ("data.selection_items", data["selection_items"], 64.0),
        ("data.p0_items", data["p0_items"], 16.0),
        ("data.crossfit_items", data["crossfit_items"], 40.0),
        ("data.pseudo_heldout_items", data["pseudo_heldout_items"], 40.0),
        ("data.max_tokens", data["max_tokens"], 4096.0),
        ("training.prompt_length", training["prompt_length"], 8.0),
        ("training.updates", training["updates"], 100.0),
        ("training.learning_rate", training["learning_rate"], 0.1),
        ("training.weight_decay", training["weight_decay"], 0.0),
        ("training.effective_batch_size", training["effective_batch_size"], 8.0),
        ("training.gradient_clip_norm", training["gradient_clip_norm"], 1.0),
        ("training.ecqa_generation_limit", training["ecqa_generation_limit"], 8.0),
        ("training.math_generation_limit", training["math_generation_limit"], 512.0),
        ("cf_ped.calibration_random_prompts", cf_ped["calibration_random_prompts"], 32.0),
        ("cf_ped.evaluation_random_prompts", cf_ped["evaluation_random_prompts"], 32.0),
        ("cf_ped.equivalence_margin_paired_sd", cf_ped["equivalence_margin_paired_sd"], 0.10),
        ("cf_ped.tost_confidence", cf_ped["tost_confidence"], 0.90),
        (
            "cf_ped.integration_relative_tolerance",
            cf_ped["integration_relative_tolerance"],
            0.01,
        ),
        ("cf_ped.random_baselines", cf_ped["random_baselines"], 32.0),
        ("cf_ped.operating_subspace_overlap", cf_ped["operating_subspace_overlap"], 0.80),
        ("cf_ped.operating_sign_agreement", cf_ped["operating_sign_agreement"], 0.90),
        ("cf_ped.operating_mae_degradation", cf_ped["operating_mae_degradation"], 0.10),
        (
            "cf_ped.multi_position_sign_agreement",
            cf_ped["multi_position_sign_agreement"],
            0.90,
        ),
        (
            "cf_ped.multi_position_within_share_difference",
            cf_ped["multi_position_within_share_difference"],
            0.20,
        ),
        ("cf_ped.tail_cumulative_effect_limit", cf_ped["tail_cumulative_effect_limit"], 0.10),
        ("routing.p0_items", routing["p0_items"], 16.0),
        ("repair.updates", repair["updates"], 25.0),
        ("repair.learning_rate", repair["learning_rate"], 0.03),
        ("repair.batch_size", repair["batch_size"], 8.0),
        (
            "repair.auxiliary_gradient_ratio",
            repair["auxiliary_gradient_ratio"],
            0.10,
        ),
        ("runtime.max_parallel_runs", runtime["max_parallel_runs"], 1.0),
        ("runtime.idle_seconds", runtime["idle_seconds"], 600.0),
        ("runtime.poll_seconds", runtime["poll_seconds"], 60.0),
        ("runtime.max_gpu_memory_mib", runtime["max_gpu_memory_mib"], 2048.0),
        ("runtime.max_util_percent", runtime["max_util_percent"], 5.0),
        ("runtime.min_host_memory_gib", runtime["min_host_memory_gib"], 64.0),
        ("runtime.min_free_disk_gib", runtime["min_free_disk_gib"], 100.0),
        ("runtime.disk_estimate_multiplier", runtime["disk_estimate_multiplier"], 2.0),
        ("runtime.per_job_hours", runtime["per_job_hours"], 8.0),
        ("runtime.total_gpu_hours", runtime["total_gpu_hours"], 72.0),
        ("runtime.max_retries", runtime["max_retries"], 1.0),
    )
    for location, raw_value, expected_scalar in expected_scalars:
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            raise ValueError(f"{location} must be numeric")
        if not math.isclose(float(raw_value), expected_scalar, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{location} must be frozen at {expected_scalar:g}")
    frozen_strings = {
        "models.input_mode": (models["input_mode"], "text_only"),
        "models.qwen_thinking": (models["qwen_thinking"], "off"),
        "training.initialization": (
            training["initialization"],
            "distinct_non_special_embeddings",
        ),
        "training.model_dtype": (training["model_dtype"], "bfloat16"),
        "training.prompt_dtype": (training["prompt_dtype"], "float32"),
        "training.optimizer": (training["optimizer"], "AdamW"),
        "cf_ped.calibration_distribution": (
            cf_ped["calibration_distribution"],
            "isotropic_gaussian",
        ),
        "cf_ped.perturbation_norm": (
            cf_ped["perturbation_norm"],
            "scale_times_median_embedding_norm_times_sqrt_prompt_length",
        ),
        "cf_ped.rank_selection": (
            cf_ped["rank_selection"],
            "nested_crossfit_one_standard_error_smallest",
        ),
        "cf_ped.integration_absolute_rule": (
            cf_ped["integration_absolute_rule"],
            "1e-6_times_max_one_abs_endpoints",
        ),
        "cf_ped.ridge_selection": (cf_ped["ridge_selection"], "one_standard_error"),
        "cf_ped.random_baseline_aggregation": (
            cf_ped["random_baseline_aggregation"],
            "per_item_median",
        ),
        "cf_ped.readout_position": (cf_ped["readout_position"], "pre_answer"),
        "routing.qwen_model": (routing["qwen_model"], "Qwen/Qwen3.5-9B"),
        "repair.random_policy": (repair["random_policy"], "uniform_four_families"),
        "runtime.dtype": (runtime["dtype"], "bfloat16"),
        "runtime.quantization": (runtime["quantization"], "none"),
    }
    for location, (actual_string, expected_string) in frozen_strings.items():
        if actual_string != expected_string:
            raise ValueError(f"{location} must be frozen at {expected_string!r}")
    frozen_true = (
        ("training.greedy_only", training["greedy_only"]),
        ("routing.separate_architecture_summary", routing["separate_architecture_summary"]),
        ("repair.eligible_pairs_only", repair["eligible_pairs_only"]),
        ("runtime.local_only", runtime["local_only"]),
        ("runtime.scheduler_first", runtime["scheduler_first"]),
        ("runtime.download_serial", runtime["download_serial"]),
        ("runtime.require_known_mps_mig", runtime["require_known_mps_mig"]),
        ("runtime.stop_on_external_job", runtime["stop_on_external_job"]),
        ("runtime.no_kill", runtime["no_kill"]),
        ("runtime.no_auto_migrate", runtime["no_auto_migrate"]),
    )
    for location, actual_true in frozen_true:
        if actual_true is not True:
            raise ValueError(f"{location} must be true")
    for location, actual_false in (
        ("data.load_development", data["load_development"]),
        ("data.load_fully_heldout", data["load_fully_heldout"]),
    ):
        if actual_false is not False:
            raise ValueError(f"{location} must be false")


def _validate_frozen_v3_values(payload: Mapping[str, object]) -> None:
    for group_name, expected_values in _V3_FROZEN_GROUP_VALUES.items():
        group = cast(Mapping[str, object], payload[group_name])
        for field_name, expected in expected_values.items():
            location = f"{group_name}.{field_name}"
            raw_value = group[field_name]
            if isinstance(expected, tuple):
                if expected and isinstance(expected[0], str):
                    actual_text = _protocol_text_tuple(raw_value, location)
                    if actual_text != expected:
                        raise ValueError(f"{location} must be frozen at {expected}")
                else:
                    actual_numbers = _protocol_number_tuple(raw_value, location)
                    expected_numbers = tuple(float(item) for item in expected)
                    if actual_numbers != expected_numbers:
                        raise ValueError(f"{location} must be frozen at {expected}")
                continue
            if isinstance(expected, bool):
                if raw_value is not expected:
                    raise ValueError(f"{location} must be {str(expected).lower()}")
                continue
            if isinstance(expected, int | float):
                if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
                    raise ValueError(f"{location} must be numeric")
                if float(raw_value) != float(expected):
                    raise ValueError(f"{location} must be frozen at {expected:g}")
                continue
            if raw_value != expected:
                raise ValueError(f"{location} must be frozen at {expected!r}")

    data = cast(Mapping[str, object], payload["data"])
    calibration_p0_items = cast(int, data["calibration_p0_items"])
    calibration_core_items = cast(int, data["calibration_core_items"])
    calibration_items = cast(int, data["calibration_items"])
    development_items = cast(int, data["development_items"])
    fully_heldout_items = cast(int, data["fully_heldout_items"])
    analysis_items = cast(int, data["analysis_items"])
    tost_items = cast(int, data["tost_items"])
    if calibration_p0_items + calibration_core_items != calibration_items:
        raise ValueError("data calibration counts must close exactly")
    if calibration_items + development_items + fully_heldout_items != analysis_items:
        raise ValueError("data analysis counts must close exactly")
    if calibration_items + development_items != tost_items:
        raise ValueError("data TOST count must equal calibration plus development items")


def _protocol_number_tuple(value: object, location: str) -> tuple[float, ...]:
    raw_items: list[object]
    if isinstance(value, str):
        raw_items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, list):
        raw_items = value
    else:
        raise ValueError(f"{location} must be a list or comma-separated string")
    if any(
        isinstance(item, bool) or (isinstance(item, str) and item.lower() in {"true", "false"})
        for item in raw_items
    ):
        raise ValueError(f"{location} must not contain boolean values")
    try:
        numbers = tuple(float(cast(str | int | float, item)) for item in raw_items)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location} must contain only numbers") from exc
    if not numbers or not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{location} must contain finite numbers")
    return numbers


def _protocol_text_tuple(value: object, location: str) -> tuple[str, ...]:
    if isinstance(value, str):
        items = tuple(item.strip() for item in value.split(",") if item.strip())
    elif isinstance(value, list):
        items = tuple(str(item).strip() for item in value if str(item).strip())
    else:
        raise ValueError(f"{location} must be a list or comma-separated string")
    if not items:
        raise ValueError(f"{location} cannot be empty")
    return items


_OPAQUE_HEX = re.compile(r"[0-9a-fA-F]{40,}")


def _semantic_id(value: str, field_name: str) -> None:
    if not value.strip():
        msg = f"{field_name} must be a non-empty semantic identifier"
        raise ValueError(msg)
    if _OPAQUE_HEX.search(value.strip()):
        msg = f"{field_name} must not be an opaque hexadecimal identifier"
        raise ValueError(msg)


def _non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        msg = f"{field_name} must be non-empty"
        raise ValueError(msg)
    if _OPAQUE_HEX.search(value):
        msg = f"{field_name} must not contain an opaque hexadecimal identifier"
        raise ValueError(msg)


@dataclass(frozen=True)
class StructuredIDs:
    """Human-readable coordinates of one raw experimental observation."""

    experiment_id: str
    model_id: str
    task_id: str
    item_id: str
    run_id: str
    seed: int
    intervention_id: str

    def __post_init__(self) -> None:
        for field_name in (
            "experiment_id",
            "model_id",
            "task_id",
            "item_id",
            "run_id",
            "intervention_id",
        ):
            _semantic_id(str(getattr(self, field_name)), field_name)
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    def to_dict(self) -> JsonDict:
        return {
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "task_id": self.task_id,
            "item_id": self.item_id,
            "run_id": self.run_id,
            "seed": self.seed,
            "intervention_id": self.intervention_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> StructuredIDs:
        return cls(
            experiment_id=_string(value, "experiment_id"),
            model_id=_string(value, "model_id"),
            task_id=_string(value, "task_id"),
            item_id=_string(value, "item_id"),
            run_id=_string(value, "run_id"),
            seed=_integer(value, "seed"),
            intervention_id=_string(value, "intervention_id"),
        )


@dataclass(frozen=True)
class ModelRelease:
    """Official model name and dated release information."""

    official_model_id: str
    official_release: str
    released_date: date
    retrieved_date: date

    def __post_init__(self) -> None:
        _non_empty(self.official_model_id, "official_model_id")
        _non_empty(self.official_release, "official_release")
        if self.retrieved_date < self.released_date:
            raise ValueError("retrieved_date must not precede released_date")

    def to_dict(self) -> JsonDict:
        return {
            "official_model_id": self.official_model_id,
            "official_release": self.official_release,
            "released_date": self.released_date.isoformat(),
            "retrieved_date": self.retrieved_date.isoformat(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ModelRelease:
        return cls(
            official_model_id=_string(value, "official_model_id"),
            official_release=_string(value, "official_release"),
            released_date=_date(value, "released_date"),
            retrieved_date=_date(value, "retrieved_date"),
        )


@dataclass(frozen=True)
class TokenizerTemplate:
    """Tokenizer and chat-template names with semantic versions."""

    tokenizer_name: str
    tokenizer_version: str
    chat_template_name: str
    chat_template_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "tokenizer_name",
            "tokenizer_version",
            "chat_template_name",
            "chat_template_version",
        ):
            _non_empty(str(getattr(self, field_name)), field_name)

    def to_dict(self) -> JsonDict:
        return {
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_version": self.tokenizer_version,
            "chat_template_name": self.chat_template_name,
            "chat_template_version": self.chat_template_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TokenizerTemplate:
        return cls(
            tokenizer_name=_string(value, "tokenizer_name"),
            tokenizer_version=_string(value, "tokenizer_version"),
            chat_template_name=_string(value, "chat_template_name"),
            chat_template_version=_string(value, "chat_template_version"),
        )


@dataclass(frozen=True)
class SoftwareEnvironment:
    """Software and accelerator environment needed to interpret a run."""

    python: str
    pytorch: str
    transformers: str
    cuda: str
    gpu: str
    dtype: str
    quantization: str

    def __post_init__(self) -> None:
        for field_name in (
            "python",
            "pytorch",
            "transformers",
            "cuda",
            "gpu",
            "dtype",
            "quantization",
        ):
            _non_empty(str(getattr(self, field_name)), field_name)

    def to_dict(self) -> JsonDict:
        return {
            "python": self.python,
            "pytorch": self.pytorch,
            "transformers": self.transformers,
            "cuda": self.cuda,
            "gpu": self.gpu,
            "dtype": self.dtype,
            "quantization": self.quantization,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> SoftwareEnvironment:
        return cls(
            python=_string(value, "python"),
            pytorch=_string(value, "pytorch"),
            transformers=_string(value, "transformers"),
            cuda=_string(value, "cuda"),
            gpu=_string(value, "gpu"),
            dtype=_string(value, "dtype"),
            quantization=_string(value, "quantization"),
        )


@dataclass(frozen=True)
class DiagnosticCapabilities:
    """White-box abilities, unavailable abilities, and declared boundaries."""

    supported: tuple[str, ...]
    missing: tuple[str, ...]
    boundaries: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in ("supported", "missing", "boundaries"):
            values = cast(tuple[str, ...], getattr(self, field_name))
            if any(not item.strip() for item in values):
                msg = f"{field_name} must contain only non-empty strings"
                raise ValueError(msg)
            for item in values:
                _non_empty(item, field_name)

    def to_dict(self) -> JsonDict:
        return {
            "supported": list(self.supported),
            "missing": list(self.missing),
            "boundaries": list(self.boundaries),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> DiagnosticCapabilities:
        return cls(
            supported=_string_tuple(value, "supported"),
            missing=_string_tuple(value, "missing"),
            boundaries=_string_tuple(value, "boundaries"),
        )


@dataclass(frozen=True)
class AnalysisScope:
    """Operating point and calibration population delimiting an estimate."""

    operating_point: str
    calibration_distribution: str
    readout_positions: tuple[str, ...]

    def __post_init__(self) -> None:
        _non_empty(self.operating_point, "operating_point")
        _non_empty(self.calibration_distribution, "calibration_distribution")
        if not self.readout_positions or any(not item.strip() for item in self.readout_positions):
            raise ValueError("readout_positions must contain non-empty position names")
        for item in self.readout_positions:
            _non_empty(item, "readout_positions")

    def to_dict(self) -> JsonDict:
        return {
            "operating_point": self.operating_point,
            "calibration_distribution": self.calibration_distribution,
            "readout_positions": list(self.readout_positions),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> AnalysisScope:
        return cls(
            operating_point=_string(value, "operating_point"),
            calibration_distribution=_string(value, "calibration_distribution"),
            readout_positions=_string_tuple(value, "readout_positions"),
        )


@dataclass(frozen=True)
class PromptControlRecord:
    """One paper-specific raw record with semantic provenance."""

    SCHEMA = "prompt_control_lab.prompt_control_record.v1"

    ids: StructuredIDs
    model: ModelRelease
    tokenizer: TokenizerTemplate
    environment: SoftwareEnvironment
    capabilities: DiagnosticCapabilities
    scope: AnalysisScope

    def to_dict(self) -> JsonDict:
        return {
            "schema": self.SCHEMA,
            "ids": self.ids.to_dict(),
            "model": self.model.to_dict(),
            "tokenizer": self.tokenizer.to_dict(),
            "environment": self.environment.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "scope": self.scope.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PromptControlRecord:
        schema = _string(value, "schema")
        if schema != cls.SCHEMA:
            msg = f"Expected schema {cls.SCHEMA!r}, got {schema!r}"
            raise ValueError(msg)
        return cls(
            ids=StructuredIDs.from_dict(_mapping(value, "ids")),
            model=ModelRelease.from_dict(_mapping(value, "model")),
            tokenizer=TokenizerTemplate.from_dict(_mapping(value, "tokenizer")),
            environment=SoftwareEnvironment.from_dict(_mapping(value, "environment")),
            capabilities=DiagnosticCapabilities.from_dict(_mapping(value, "capabilities")),
            scope=AnalysisScope.from_dict(_mapping(value, "scope")),
        )


def parse_prompt_control_record(value: Mapping[str, object]) -> PromptControlRecord:
    """Parse and validate one raw semantic-provenance record."""

    return PromptControlRecord.from_dict(value)


def _mapping(value: Mapping[str, object], field_name: str) -> Mapping[str, object]:
    item = value.get(field_name)
    if not isinstance(item, Mapping):
        msg = f"{field_name} must be an object"
        raise ValueError(msg)
    return cast(Mapping[str, object], item)


def _string(value: Mapping[str, object], field_name: str) -> str:
    item = value.get(field_name)
    if not isinstance(item, str):
        msg = f"{field_name} must be a string"
        raise ValueError(msg)
    return item


def _integer(value: Mapping[str, object], field_name: str) -> int:
    item = value.get(field_name)
    if isinstance(item, bool) or not isinstance(item, int):
        msg = f"{field_name} must be an integer"
        raise ValueError(msg)
    return item


def _date(value: Mapping[str, object], field_name: str) -> date:
    item = _string(value, field_name)
    try:
        return date.fromisoformat(item)
    except ValueError as exc:
        msg = f"{field_name} must be an ISO calendar date"
        raise ValueError(msg) from exc


def _string_tuple(value: Mapping[str, object], field_name: str) -> tuple[str, ...]:
    item = value.get(field_name)
    if not isinstance(item, list) or not all(isinstance(part, str) for part in item):
        msg = f"{field_name} must be a list of strings"
        raise ValueError(msg)
    return tuple(cast(list[str], item))
