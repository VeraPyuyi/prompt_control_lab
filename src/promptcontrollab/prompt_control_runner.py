"""Research runner for the paper-specific prompt-control certificate bundle."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, cast

from promptcontrollab.files import JsonDict
from promptcontrollab.prompt_control_certificate import (
    MainGateEvidence,
    TheoryConditions,
    evaluate_main_claim,
    evaluate_theory_certificate,
)
from promptcontrollab.prompt_control_estimator import (
    IntegratedGradientDecomposition,
    decompose_behavior_endpoint,
    decompose_functional_instability,
    decompose_integrated_gradients,
    decompose_routing_factorial,
    evaluate_ig_quality_gate,
    fit_empirical_subspace,
    localization_accuracy,
)
from promptcontrollab.prompt_control_models import ModelProtocol, build_iclr26_model_panel
from promptcontrollab.prompt_control_pilot_executor import (
    PilotExecutionDependencies,
    assess_equivalence_design,
    build_default_pilot_dependencies,
    execute_pilot,
    resolve_pilot_worker_context,
    summarize_internal_evidence,
)
from promptcontrollab.prompt_control_production_analysis_executor import (
    ProductionAnalysisDependencies,
    build_default_production_analysis_dependencies,
    execute_production_analysis_worker,
)
from promptcontrollab.prompt_control_production_confirmation import (
    decide_confirmation_expansion,
    evaluate_production_terminal,
)
from promptcontrollab.prompt_control_production_executor import (
    ProductionEvidenceStore,
    ProductionP0Dependencies,
    build_default_production_p0_dependencies,
    execute_production_p0_worker,
)
from promptcontrollab.prompt_control_production_repair import EXPANDED_REPAIR_STREAMS
from promptcontrollab.prompt_control_production_repair_executor import (
    ProductionRepairDependencies,
    build_default_production_repair_dependencies,
    execute_production_repair_worker,
)
from promptcontrollab.prompt_control_production_supervisor import (
    ProductionAnalysisSupervisorDependencies,
    ProductionConfirmationRepairSupervisorDependencies,
    ProductionConfirmationTrainingSupervisorDependencies,
    ProductionRepairSupervisorDependencies,
    ProductionSupervisorDependencies,
    ProductionSupervisorResult,
    ProductionTrainingSupervisorDependencies,
    resolve_production_worker_context,
    run_production_analysis_supervisor,
    run_production_confirmation_repair_supervisor,
    run_production_confirmation_training_supervisor,
    run_production_p0_supervisor,
    run_production_repair_supervisor,
    run_production_training_supervisor,
)
from promptcontrollab.prompt_control_production_training import (
    ProductionTrainingDependencies,
    build_default_production_training_dependencies,
    execute_production_confirmation_training_worker,
    execute_production_training_worker,
)
from promptcontrollab.prompt_control_reporting import (
    scan_prompt_control_outputs,
    write_prompt_control_outputs,
)
from promptcontrollab.prompt_control_schema import (
    PROMPT_CONTROL_SPEC_V2,
    PROMPT_CONTROL_SPEC_V3,
    V3_CONDITIONAL_MODEL_IDS,
    V3_REQUIRED_MODEL_IDS,
    PromptControlRecord,
    PromptControlStatus,
    parse_prompt_control_record,
    read_prompt_control_spec_yaml,
    validate_prompt_control_spec_shape,
)
from promptcontrollab.prompt_control_shared_supervisor import (
    SharedSupervisorDependencies,
    build_shared_worker_dependencies,
    run_shared_prompt_control_supervisor,
)

OUTPUT_FILENAMES = (
    "theory_certificate.json",
    "effect_decomposition.json",
    "stability_transfer.json",
    "routing_factorial.json",
    "claim_check.json",
    "report.html",
)

_CURRENT_AS_OF_DATE = "2026-08-26"
_V3_AS_OF_DATE = "2026-08-28"
_EXPECTED_MODEL_IDS = tuple(
    model.model_id for model in build_iclr26_model_panel(retrieved_date=_CURRENT_AS_OF_DATE)
)
_MAIN_MISSING_EVIDENCE = (
    "paired_model_smoke_tests",
    "toy_mechanism_localization",
    "integrated_gradient_reconstruction",
    "held_out_prediction",
    "routing_controls",
    "matched_recall_false_acceptance",
    "diagnosis_guided_repair",
    "operating_point_dependence",
    "multi_position_multi_token_readout",
    "spectrum_tail_cumulative_decoding",
    "alternative_scoring_and_decoding",
    "parseability_and_conditional_correctness",
    "centered_and_whitened_sensitivity",
    "cross_fit_and_fully_heldout_isolation",
    "beam_and_sampling_decoding_sensitivity",
    "comparison_arms_or_scope_boundary",
    "prompt_length_16_sensitivity",
    "qwen_thinking_on_sensitivity",
    "per_model_task_production_aggregation",
    "raw_cluster_gate_recomputation",
    "fixed_toy_recovery",
)
_ESTIMATOR_SCHEMA = "prompt_control_lab.prompt_control_estimator_evidence.v1"
_ESTIMATOR_TOP_FIELDS = {
    "schema",
    "experiment_id",
    "record_count",
    "coverage",
    "theory_conditions",
    "main_gate_evidence",
    "robustness_gates",
    "effect_measurements",
    "stability_measurements",
    "routing_measurements",
}
_THEORY_FIELDS = {
    "fixed_dimension",
    "smooth_c3",
    "continuous_interior_control",
    "nonsingular_control_hessian",
    "hyperbolic_reduced_state_costate_map",
    "consistent_transverse_endpoint_conditions",
}
_MAIN_GATE_FIELDS = {
    "smoke_test_passed",
    "endpoint_kind",
    "parseability_rate",
    "toy_localization_accuracy",
    "ig_reconstruction_pass_fraction",
    "heldout_mae_reduction_fraction",
    "heldout_mae_improvement_ci_low",
    "routing_required",
    "routing_controls_passed",
    "false_accept_reduction_fraction",
    "repair_vs_random_ci_low",
    "repair_vs_wrong_ci_low",
    "operating_point_stable",
    "multi_position_agreement",
    "tail_cumulative_effect_fraction",
    "tail_cumulative_effect_limit",
}
_EFFECT_FIELDS = {
    "calibration_deltas",
    "rank",
    "mode",
    "operating_point",
    "calibration_distribution",
    "items",
}
_EFFECT_ITEM_FIELDS = {
    "record_index",
    "split",
    "fold",
    "state_delta",
    "path_gradients",
    "path_positions",
    "readout_positions",
    "true_effect",
}
_CALIBRATION_DELTA_FIELDS = {"record_index", "split", "fold", "delta"}
_STABILITY_FIELDS = {
    "total_effects",
    "within_effects",
    "outside_effects",
    "numerical_remainders",
    "behavior_endpoint",
}
_BEHAVIOR_FIELDS = {
    "parseability_a",
    "conditional_correctness_a",
    "parseability_b",
    "conditional_correctness_b",
}
_ROUTING_FIELDS = {"model_ids", "m00", "m10", "m01", "m11", "controls"}
_CONTROL_FIELDS = {"identity", "no_op", "positive", "negative"}
_COVERAGE_FIELDS = {
    "main_cells",
    "scale_cells",
    "architecture_boundary_cells",
    "routing_cells",
    "repair_cells",
    "gate_cluster_counts",
}
_MAIN_CELL_FIELDS = {
    "official_model_id",
    "task_id",
    "seed_count",
    "calibration_prompt_count",
    "evaluation_prompt_count",
    "calibration_item_count",
    "development_item_count",
    "held_out_item_count",
}
_OTHER_CELL_FIELDS = {
    "official_model_id",
    "task_id",
    "seed_count",
    "calibration_item_count",
    "development_item_count",
    "held_out_item_count",
}
_ROUTING_CELL_FIELDS = {
    "official_model_id",
    "task_id",
    "paired_held_out_item_count",
    "arms",
    "controls",
}
_REPAIR_CELL_FIELDS = {
    "official_model_id",
    "task_id",
    "arms",
    "fresh_seed_count_per_arm",
}
_GATE_CLUSTER_FIELDS = {
    "smoke_pairs_per_main_model",
    "ig_item_clusters",
    "ig_run_clusters",
    "heldout_prediction_item_clusters",
    "heldout_prediction_run_clusters",
    "false_accept_item_clusters",
    "false_accept_run_clusters",
    "repair_item_clusters",
    "repair_run_clusters",
}
_ROBUSTNESS_FIELDS = {
    "centered_sensitivity_passed",
    "whitened_sensitivity_passed",
    "cross_fit_isolation_passed",
    "fully_heldout_isolation_passed",
    "alternative_scoring_passed",
    "beam_decoding_passed",
    "sampling_decoding_passed",
    "parse_conditional_separated",
    "prompt_length_16_sensitivity_reported",
    "qwen_thinking_on_sensitivity_reported",
    "norm_baseline_reduction_fraction",
    "norm_baseline_ci_low",
    "random_subspace_reduction_fraction",
    "random_subspace_ci_low",
    "comparison_arms_reported",
    "comparison_scope_boundary_declared",
}
_CONFIRMATORY_ROUTING_MODELS = (
    "ibm-granite/granite-4.1-8b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
)
_PILOT_MODEL_IDS = (
    "ibm-granite/granite-4.1-8b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "Qwen/Qwen3.5-9B",
)


@dataclass(frozen=True, slots=True)
class PromptControlExperimentSpec:
    """Validated, protocol-only inputs to the prompt-control runner."""

    schema: str
    execution_mode: str
    experiment_id: str
    as_of_date: str
    retrieved_date: str
    input_mode: str
    qwen_thinking: str
    readout_position: str
    operating_points: tuple[str, ...]
    calibration_distribution: str
    readout_positions: tuple[str, ...]
    tail_cumulative_effect_limit: float
    production_evidence_dir: Path | None
    model_panel: tuple[ModelProtocol, ...]
    protocol_groups: Mapping[str, JsonDict]

    @property
    def evidence_dir(self) -> Path | None:
        """Version-neutral name for the internal evidence directory."""

        return self.production_evidence_dir

    def protocol_dict(self) -> JsonDict:
        """Return the declared protocol without local path metadata."""

        if self.schema in {PROMPT_CONTROL_SPEC_V2, PROMPT_CONTROL_SPEC_V3}:
            required_models = (
                frozenset(_required_mapping_csv(self.protocol_groups["models"], "required_ids"))
                if self.schema == PROMPT_CONTROL_SPEC_V3
                else frozenset()
            )
            model_panel = []
            for model in self.model_panel:
                model_record: JsonDict = {
                    "official_model_id": model.model_id,
                    "official_release": model.official_release,
                    "released_date": model.released_date,
                    "retrieved_date": model.retrieved_date,
                }
                if self.schema == PROMPT_CONTROL_SPEC_V3:
                    model_record["protocol_role"] = (
                        "required" if model.model_id in required_models else "conditional"
                    )
                model_panel.append(model_record)
            grouped_protocol: JsonDict = {
                "schema": self.schema,
                "execution_mode": self.execution_mode,
                "experiment_id": self.experiment_id,
                "as_of_date": self.as_of_date,
                "retrieved_date": self.retrieved_date,
                "model_panel": model_panel,
                "groups": {name: dict(group) for name, group in self.protocol_groups.items()},
            }
            if self.schema == PROMPT_CONTROL_SPEC_V3:
                grouped_protocol["lifecycle"] = {
                    "stage_a": {
                        "scope": "calibration_and_development",
                        "maximum_scientific_status": "INCONCLUSIVE",
                    },
                    "full_budget": {
                        "required_model_task_cells": 4,
                        "prediction_gate": "all_pass",
                        "repair_gate": "all_pass",
                        "eligible_scientific_status": "SUPPORTED_WITHIN_SCOPE",
                    },
                }
                grouped_protocol["scientific_boundary"] = {
                    "configuration_only": True,
                    "results_declared": False,
                    "support_requires_full_budget": True,
                    "support_eligibility": (
                        "all_four_required_model_task_cells_pass_prediction_and_repair"
                    ),
                }
                return grouped_protocol
            grouped_protocol.update(
                {
                    "evidence_boundary": (
                        "White-box Pilot compatibility evidence only; development and fully "
                        "held-out production evidence are not loaded."
                    ),
                    "design_boundary": assess_equivalence_design(40),
                }
            )
            return grouped_protocol
        protocol: JsonDict = {
            "schema": self.schema,
            "execution_mode": self.execution_mode,
            "experiment_id": self.experiment_id,
            "as_of_date": self.as_of_date,
            "retrieved_date": self.retrieved_date,
            "input_mode": self.input_mode,
            "qwen_thinking": self.qwen_thinking,
            "readout_position": self.readout_position,
            "analysis_scope": {
                "operating_points": list(self.operating_points),
                "calibration_distribution": self.calibration_distribution,
                "readout_positions": list(self.readout_positions),
                "tail_cumulative_effect_limit": self.tail_cumulative_effect_limit,
            },
            "model_panel": [model.to_dict() for model in self.model_panel],
            "task_protocol": {
                "mechanism_continuity": ["ECQA", "SciQ"],
                "current_difficulty_pressure": ["MMLU-Pro", "GPQA Diamond", "MATH-500"],
                "calibration_random_prompts": 128,
                "evaluation_random_prompts": 128,
                "item_cross_fitting_folds": 5,
                "large_task_items": {"calibration": 200, "development": 100, "held_out": 200},
                "gpqa_stratified_percent": {"calibration": 40, "development": 20, "held_out": 40},
            },
            "routing_protocol": {
                "models": [
                    "ibm-granite/granite-4.1-8b",
                    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                ],
                "tasks": ["ECQA", "MATH-500"],
                "paired_held_out_items": 128,
                "arms": ["baseline", "direct_only", "propagated_only", "both"],
            },
            "repair_protocol": {
                "models": [
                    "ibm-granite/granite-4.1-8b",
                    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                    "Qwen/Qwen3.5-9B",
                ],
                "tasks": ["MMLU-Pro", "MATH-500"],
                "new_seeds_per_arm": 8,
                "arms": ["pcl_selected", "random", "wrong"],
            },
            "comparison_arms": [
                "continuous_prompt",
                "prefix_tuning",
                "per_layer_prompt",
                "representation_finetuning",
                "activation_steering",
            ],
        }
        return protocol


@dataclass(frozen=True, slots=True)
class _EvidenceInspection:
    status: PromptControlStatus
    reason: str
    records: tuple[PromptControlRecord, ...]
    estimator_payload: JsonDict | None


@dataclass(frozen=True, slots=True)
class _EstimatorEvaluation:
    theory: JsonDict
    main_claim: JsonDict
    effect: JsonDict
    stability: JsonDict
    routing: JsonDict


def load_prompt_control_spec(path: Path) -> PromptControlExperimentSpec:
    """Load a closed v1 diagnosis, v2 Pilot, or v3 production protocol."""

    payload = read_prompt_control_spec_yaml(path)
    schema = _required_string(payload, "schema")
    execution_mode = validate_prompt_control_spec_shape(payload)
    as_of_date = _required_iso_date(payload, "as_of_date")
    expected_date = _V3_AS_OF_DATE if schema == PROMPT_CONTROL_SPEC_V3 else _CURRENT_AS_OF_DATE
    if as_of_date != expected_date:
        msg = f"as_of_date must be {expected_date} for the frozen current-model protocol"
        raise ValueError(msg)
    retrieved_date = _required_iso_date(payload, "retrieved_date")
    if schema == PROMPT_CONTROL_SPEC_V3 and retrieved_date != _V3_AS_OF_DATE:
        raise ValueError(f"retrieved_date must be {_V3_AS_OF_DATE} for protocol v3")
    protocol_groups: dict[str, JsonDict] = {}
    operating_points: tuple[str, ...]
    readout_positions: tuple[str, ...]
    declared_models: tuple[str, ...]
    if schema in {PROMPT_CONTROL_SPEC_V2, PROMPT_CONTROL_SPEC_V3}:
        group_names = (
            "models",
            "tasks",
            "data",
            "training",
            "cf_ped",
            "routing",
            "repair",
            "runtime",
        )
        for name in group_names:
            protocol_groups[name] = dict(_as_mapping(payload[name], name))
        models_group = protocol_groups["models"]
        cf_ped_group = protocol_groups["cf_ped"]
        input_mode = _required_mapping_string(models_group, "input_mode")
        qwen_thinking = _required_mapping_string(models_group, "qwen_thinking")
        if schema == PROMPT_CONTROL_SPEC_V3:
            readout_position = _required_mapping_string(cf_ped_group, "primary_readout")
            sensitivity_readout = _required_mapping_string(cf_ped_group, "sensitivity_readout")
            operating_points = ("trained_prompt", "independent_random_prompts")
            calibration_distribution = "random_soft_prompts"
            readout_positions = (readout_position, sensitivity_readout)
            tail_cumulative_effect_limit = _required_mapping_float(
                cf_ped_group, "equivalence_margin_paired_sd"
            )
            required_models = tuple(_required_mapping_csv(models_group, "required_ids"))
            conditional_models = tuple(_required_mapping_csv(models_group, "conditional_ids"))
            if required_models != V3_REQUIRED_MODEL_IDS:
                raise ValueError("models.required_ids must match the frozen required panel exactly")
            if conditional_models != V3_CONDITIONAL_MODEL_IDS:
                raise ValueError(
                    "models.conditional_ids must match the frozen conditional panel exactly"
                )
            declared_models = (*required_models, *conditional_models)
        else:
            readout_position = _required_mapping_string(cf_ped_group, "readout_position")
            operating_points = tuple(_required_mapping_csv(cf_ped_group, "operating_points"))
            calibration_distribution = _required_mapping_string(
                cf_ped_group, "calibration_distribution"
            )
            readout_positions = tuple(_required_mapping_csv(cf_ped_group, "readout_positions"))
            tail_cumulative_effect_limit = _required_mapping_float(
                cf_ped_group, "tail_cumulative_effect_limit"
            )
            declared_models = tuple(_required_mapping_csv(models_group, "ids"))
            if declared_models != _PILOT_MODEL_IDS:
                raise ValueError("models.ids must match the frozen three-model Pilot panel exactly")
        all_models = build_iclr26_model_panel(retrieved_date=retrieved_date)
        by_id = {model.model_id: model for model in all_models}
        model_panel = tuple(by_id[model_id] for model_id in declared_models)
        evidence_value = payload.get("evidence_dir")
    else:
        input_mode = _required_string(payload, "input_mode")
        qwen_thinking = _required_string(payload, "qwen_thinking")
        readout_position = _required_string(payload, "readout_position")
        operating_points = _required_csv(payload, "operating_points")
        calibration_distribution = _required_string(payload, "calibration_distribution")
        readout_positions = _required_csv(payload, "readout_positions")
        tail_cumulative_effect_limit = _required_float(payload, "tail_cumulative_effect_limit")
        declared_models = _optional_csv(payload, "models")
        if declared_models and declared_models != _EXPECTED_MODEL_IDS:
            raise ValueError(
                "models must match the frozen six-model panel exactly; substitution is disabled"
            )
        model_panel = build_iclr26_model_panel(retrieved_date=retrieved_date)
        evidence_value = payload.get("production_evidence_dir")

    if input_mode != "text_only":
        raise ValueError("input_mode must be text_only; visual encoders are outside this protocol")
    if qwen_thinking != "off":
        raise ValueError("qwen_thinking must be off for the primary analysis")
    expected_readout = (
        "all_scored_answer_positions" if schema == PROMPT_CONTROL_SPEC_V3 else "pre_answer"
    )
    if readout_position != expected_readout:
        raise ValueError(f"readout_position must be {expected_readout} for the primary analysis")

    if readout_position not in readout_positions:
        raise ValueError("readout_positions must include the primary pre_answer position")
    if not 0 <= tail_cumulative_effect_limit <= 1:
        raise ValueError("tail_cumulative_effect_limit must be between zero and one")

    evidence_dir: Path | None = None
    if isinstance(evidence_value, str) and evidence_value.strip():
        candidate = Path(evidence_value)
        if schema == PROMPT_CONTROL_SPEC_V3 and evidence_value.startswith("/"):
            evidence_dir = candidate
        else:
            evidence_dir = candidate if candidate.is_absolute() else path.parent / candidate
    elif evidence_value not in (None, "", []):
        raise ValueError("production_evidence_dir must be a path string or empty")

    return PromptControlExperimentSpec(
        schema=schema,
        execution_mode=execution_mode.value,
        experiment_id=_required_string(payload, "experiment_id"),
        as_of_date=as_of_date,
        retrieved_date=retrieved_date,
        input_mode=input_mode,
        qwen_thinking=qwen_thinking,
        readout_position=readout_position,
        operating_points=operating_points,
        calibration_distribution=calibration_distribution,
        readout_positions=readout_positions,
        tail_cumulative_effect_limit=tail_cumulative_effect_limit,
        production_evidence_dir=evidence_dir,
        model_panel=model_panel,
        protocol_groups=protocol_groups,
    )


def run_prompt_control_diagnosis(
    spec_path: Path,
    out_dir: Path,
    *,
    pilot_dependencies: PilotExecutionDependencies | object | None = None,
    shared_supervisor_dependencies: SharedSupervisorDependencies | object | None = None,
    production_p0_dependencies: ProductionP0Dependencies | object | None = None,
    production_supervisor_dependencies: ProductionSupervisorDependencies | object | None = None,
    production_training_dependencies: ProductionTrainingDependencies | object | None = None,
    production_training_supervisor_dependencies: ProductionTrainingSupervisorDependencies
    | object
    | None = None,
    production_analysis_dependencies: ProductionAnalysisDependencies | object | None = None,
    production_analysis_supervisor_dependencies: ProductionAnalysisSupervisorDependencies
    | object
    | None = None,
    production_repair_dependencies: ProductionRepairDependencies | object | None = None,
    production_repair_supervisor_dependencies: ProductionRepairSupervisorDependencies
    | object
    | None = None,
    production_confirmation_training_supervisor_dependencies: (
        ProductionConfirmationTrainingSupervisorDependencies
    )
    | object
    | None = None,
    production_confirmation_repair_supervisor_dependencies: (
        ProductionConfirmationRepairSupervisorDependencies
    )
    | object
    | None = None,
) -> JsonDict:
    """Run the paper entrypoint, degrading safely when production evidence is absent."""

    spec = load_prompt_control_spec(spec_path)
    if spec.schema == PROMPT_CONTROL_SPEC_V3:
        worker_context = resolve_production_worker_context(spec)
        if worker_context is not None:
            worker_phase = _production_store_phase(worker_context.evidence_dir)
            if worker_phase in {"CONFIRMATION_TRAINING_COMPLETE", "CONFIRMATION_REPAIR"}:
                repair_dependencies = (
                    build_default_production_repair_dependencies(spec)
                    if production_repair_dependencies is None
                    else cast(
                        ProductionRepairDependencies,
                        production_repair_dependencies,
                    )
                )
                repair_result = execute_production_repair_worker(
                    spec,
                    model_id=worker_context.model_id,
                    evidence_dir=worker_context.evidence_dir,
                    dependencies=repair_dependencies,
                    repair_streams=EXPANDED_REPAIR_STREAMS,
                )
                return {
                    "status": repair_result.lifecycle_status,
                    "lifecycle_status": repair_result.lifecycle_status,
                    "scientific_status": repair_result.scientific_status,
                    "scientific_validation": False,
                    "reason": repair_result.reason,
                    "outputs": [],
                }
            if worker_phase in {"REPAIR_COMPLETE", "CONFIRMATION_TRAINING"}:
                training_dependencies = (
                    build_default_production_training_dependencies(spec)
                    if production_training_dependencies is None
                    else cast(
                        ProductionTrainingDependencies,
                        production_training_dependencies,
                    )
                )
                training_result = execute_production_confirmation_training_worker(
                    spec,
                    model_id=worker_context.model_id,
                    evidence_dir=worker_context.evidence_dir,
                    dependencies=training_dependencies,
                )
                return {
                    "status": training_result.lifecycle_status,
                    "lifecycle_status": training_result.lifecycle_status,
                    "scientific_status": training_result.scientific_status,
                    "scientific_validation": False,
                    "reason": training_result.reason,
                    "outputs": [],
                }
            if worker_phase in {"ANALYSIS_COMPLETE", "REPAIR", "REPAIR_COMPLETE"}:
                repair_dependencies = (
                    build_default_production_repair_dependencies(spec)
                    if production_repair_dependencies is None
                    else cast(
                        ProductionRepairDependencies,
                        production_repair_dependencies,
                    )
                )
                repair_result = execute_production_repair_worker(
                    spec,
                    model_id=worker_context.model_id,
                    evidence_dir=worker_context.evidence_dir,
                    dependencies=repair_dependencies,
                )
                return {
                    "status": repair_result.lifecycle_status,
                    "lifecycle_status": repair_result.lifecycle_status,
                    "scientific_status": repair_result.scientific_status,
                    "scientific_validation": False,
                    "reason": repair_result.reason,
                    "outputs": [],
                }
            if worker_phase in {"TRAINING_COMPLETE", "ANALYSIS"}:
                analysis_dependencies = (
                    build_default_production_analysis_dependencies(spec)
                    if production_analysis_dependencies is None
                    else cast(
                        ProductionAnalysisDependencies,
                        production_analysis_dependencies,
                    )
                )
                analysis_result = execute_production_analysis_worker(
                    spec,
                    model_id=worker_context.model_id,
                    evidence_dir=worker_context.evidence_dir,
                    dependencies=analysis_dependencies,
                )
                return {
                    "status": analysis_result.lifecycle_status,
                    "lifecycle_status": analysis_result.lifecycle_status,
                    "scientific_status": analysis_result.scientific_status,
                    "scientific_validation": False,
                    "reason": analysis_result.reason,
                    "outputs": [],
                }
            if worker_phase in {"P0_COMPLETE", "TRAINING"}:
                training_dependencies = (
                    build_default_production_training_dependencies(spec)
                    if production_training_dependencies is None
                    else cast(
                        ProductionTrainingDependencies,
                        production_training_dependencies,
                    )
                )
                training_result = execute_production_training_worker(
                    spec,
                    model_id=worker_context.model_id,
                    evidence_dir=worker_context.evidence_dir,
                    dependencies=training_dependencies,
                )
                return {
                    "status": training_result.lifecycle_status,
                    "lifecycle_status": training_result.lifecycle_status,
                    "scientific_status": training_result.scientific_status,
                    "scientific_validation": False,
                    "reason": training_result.reason,
                    "outputs": [],
                }
            dependencies = (
                build_default_production_p0_dependencies(spec)
                if production_p0_dependencies is None
                else cast(ProductionP0Dependencies, production_p0_dependencies)
            )
            result = execute_production_p0_worker(
                spec,
                model_id=worker_context.model_id,
                evidence_dir=worker_context.evidence_dir,
                dependencies=dependencies,
            )
            return {
                "status": result.lifecycle_status,
                "lifecycle_status": result.lifecycle_status,
                "scientific_status": result.scientific_status,
                "scientific_validation": False,
                "reason": result.reason,
                "outputs": [],
            }
        canonical_phase = _production_store_phase(spec.evidence_dir)
        if canonical_phase == "INVALID_EVIDENCE":
            return _publish_production_p0_outputs(spec, out_dir)
        if canonical_phase in {
            "PRODUCTION_REQUIRED_COMPLETE",
            "PRODUCTION_STOPPED_FALSIFIED",
            "PRODUCTION_STOPPED_INCONCLUSIVE",
        }:
            return _publish_minimal_production_outputs(spec, out_dir)
        if canonical_phase == "CONFIRMATION_TRAINING_REQUIRED_COMPLETE":
            canonical_status = ProductionEvidenceStore.open(
                cast(Path, spec.evidence_dir)
            ).read_status()
            if canonical_status["scientific_status"] == "INVALID":
                return _publish_minimal_production_outputs(spec, out_dir)
            confirmation_repair = run_production_confirmation_repair_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_confirmation_repair_supervisor_dependencies is None
                    else cast(
                        ProductionConfirmationRepairSupervisorDependencies,
                        production_confirmation_repair_supervisor_dependencies,
                    )
                ),
            )
            return _production_supervisor_payload(confirmation_repair)
        if canonical_phase == "CONFIRMATION_REQUESTED":
            confirmation_training = run_production_confirmation_training_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_confirmation_training_supervisor_dependencies is None
                    else cast(
                        ProductionConfirmationTrainingSupervisorDependencies,
                        production_confirmation_training_supervisor_dependencies,
                    )
                ),
            )
            return _production_supervisor_payload(confirmation_training)
        if canonical_phase in {"REPAIR_REQUIRED_COMPLETE", "REPAIR_ALL_COMPLETE"}:
            canonical_store = ProductionEvidenceStore.open(cast(Path, spec.evidence_dir))
            canonical_status = canonical_store.read_status()
            if canonical_status["scientific_status"] == "INVALID":
                return _publish_production_p0_outputs(spec, out_dir)
            confirmation = decide_confirmation_expansion(canonical_store.read_records())
            if confirmation.decision == "EXPAND":
                canonical_store.update_status(
                    lifecycle_status="COMPLETE",
                    scientific_status="INCONCLUSIVE",
                    reason=confirmation.reason,
                    phase="CONFIRMATION_REQUESTED",
                    summary={
                        "confirmation_decision": confirmation.decision,
                        "passing_cells": confirmation.passing_cells,
                        "cells": [asdict(cell) for cell in confirmation.cells],
                    },
                )
                confirmation_training = run_production_confirmation_training_supervisor(
                    spec,
                    spec_path=spec_path,
                    out_dir=out_dir,
                    dependencies=(
                        None
                        if production_confirmation_training_supervisor_dependencies is None
                        else cast(
                            ProductionConfirmationTrainingSupervisorDependencies,
                            production_confirmation_training_supervisor_dependencies,
                        )
                    ),
                )
                return _production_supervisor_payload(confirmation_training)
            canonical_store.update_status(
                lifecycle_status="COMPLETE",
                scientific_status="INCONCLUSIVE",
                reason=confirmation.reason,
                phase=(
                    "PRODUCTION_STOPPED_FALSIFIED"
                    if confirmation.decision == "STOP_FALSIFIED"
                    else "PRODUCTION_STOPPED_INCONCLUSIVE"
                ),
                summary={
                    "confirmation_decision": confirmation.decision,
                    "passing_cells": confirmation.passing_cells,
                    "cells": [asdict(cell) for cell in confirmation.cells],
                },
            )
            return _publish_minimal_production_outputs(spec, out_dir)
        if canonical_phase in {"ANALYSIS_REQUIRED_COMPLETE", "ANALYSIS_ALL_COMPLETE"}:
            canonical_status = ProductionEvidenceStore.open(
                cast(Path, spec.evidence_dir)
            ).read_status()
            if canonical_status["scientific_status"] == "INVALID":
                return _publish_production_p0_outputs(spec, out_dir)
            repair_supervisor = run_production_repair_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_repair_supervisor_dependencies is None
                    else cast(
                        ProductionRepairSupervisorDependencies,
                        production_repair_supervisor_dependencies,
                    )
                ),
            )
            return _production_supervisor_payload(repair_supervisor)
        if canonical_phase in {"TRAINING_REQUIRED_COMPLETE", "TRAINING_ALL_COMPLETE"}:
            canonical_status = ProductionEvidenceStore.open(
                cast(Path, spec.evidence_dir)
            ).read_status()
            if canonical_status["scientific_status"] == "INVALID":
                return _publish_production_p0_outputs(spec, out_dir)
            analysis_supervisor = run_production_analysis_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_analysis_supervisor_dependencies is None
                    else cast(
                        ProductionAnalysisSupervisorDependencies,
                        production_analysis_supervisor_dependencies,
                    )
                ),
            )
            return _production_supervisor_payload(analysis_supervisor)
        if canonical_phase in {"P0_REQUIRED_COMPLETE", "P0_ALL_COMPLETE"}:
            canonical_status = ProductionEvidenceStore.open(
                cast(Path, spec.evidence_dir)
            ).read_status()
            if canonical_status["scientific_status"] == "INVALID":
                return _publish_production_p0_outputs(spec, out_dir)
            training_supervisor = run_production_training_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_training_supervisor_dependencies is None
                    else cast(
                        ProductionTrainingSupervisorDependencies,
                        production_training_supervisor_dependencies,
                    )
                ),
            )
            if not training_supervisor.required_terminal:
                return _production_supervisor_payload(training_supervisor)
            analysis_supervisor = run_production_analysis_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if production_analysis_supervisor_dependencies is None
                    else cast(
                        ProductionAnalysisSupervisorDependencies,
                        production_analysis_supervisor_dependencies,
                    )
                ),
            )
            return _production_supervisor_payload(analysis_supervisor)
        supervisor = run_production_p0_supervisor(
            spec,
            spec_path=spec_path,
            out_dir=out_dir,
            dependencies=(
                None
                if production_supervisor_dependencies is None
                else cast(
                    ProductionSupervisorDependencies,
                    production_supervisor_dependencies,
                )
            ),
        )
        if not supervisor.required_terminal:
            return _production_supervisor_payload(supervisor)
        if supervisor.scientific_status == "INVALID":
            return _publish_production_p0_outputs(spec, out_dir)
        training_supervisor = run_production_training_supervisor(
            spec,
            spec_path=spec_path,
            out_dir=out_dir,
            dependencies=(
                None
                if production_training_supervisor_dependencies is None
                else cast(
                    ProductionTrainingSupervisorDependencies,
                    production_training_supervisor_dependencies,
                )
            ),
        )
        if not training_supervisor.required_terminal:
            return _production_supervisor_payload(training_supervisor)
        analysis_supervisor = run_production_analysis_supervisor(
            spec,
            spec_path=spec_path,
            out_dir=out_dir,
            dependencies=(
                None
                if production_analysis_supervisor_dependencies is None
                else cast(
                    ProductionAnalysisSupervisorDependencies,
                    production_analysis_supervisor_dependencies,
                )
            ),
        )
        return _production_supervisor_payload(analysis_supervisor)
    if spec.execution_mode in {"pilot_smoke", "pilot_training"}:
        worker_context = resolve_pilot_worker_context(spec)
        if worker_context is None and _uses_shared_capacity(spec):
            supervisor_result = run_shared_prompt_control_supervisor(
                spec,
                spec_path=spec_path,
                out_dir=out_dir,
                dependencies=(
                    None
                    if shared_supervisor_dependencies is None
                    else cast(
                        SharedSupervisorDependencies,
                        shared_supervisor_dependencies,
                    )
                ),
            )
            if not supervisor_result.terminal:
                return {
                    "status": supervisor_result.lifecycle_status,
                    "lifecycle_status": supervisor_result.lifecycle_status,
                    "scientific_status": supervisor_result.scientific_status,
                    "scientific_validation": False,
                    "reason": supervisor_result.reason,
                    "outputs": [],
                }
            return _publish_pilot_outputs(spec, out_dir)
        if pilot_dependencies is None:
            dependencies = (
                build_shared_worker_dependencies(spec)
                if worker_context is not None and _uses_shared_capacity(spec)
                else build_default_pilot_dependencies(spec)
            )
        else:
            dependencies = cast(PilotExecutionDependencies, pilot_dependencies)
        result = execute_pilot(spec, dependencies=dependencies)
        if worker_context is not None:
            return {
                "status": result.lifecycle_status,
                "lifecycle_status": result.lifecycle_status,
                "scientific_status": result.scientific_status,
                "scientific_validation": False,
                "reason": ("Model worker evidence is retained for terminal single-writer merge."),
                "outputs": [],
            }
        return _publish_pilot_outputs(spec, out_dir)
    inspection = _inspect_production_evidence(spec.production_evidence_dir)
    if inspection.estimator_payload is not None and inspection.records:
        try:
            evaluation = _evaluate_estimator_evidence(
                spec,
                inspection.records,
                inspection.estimator_payload,
            )
        except (KeyError, TypeError, ValueError, RuntimeError):
            documents = _build_documents(
                spec,
                status=PromptControlStatus.INVALID,
                reason="Estimator evidence failed closed validation.",
                raw_record_count=len(inspection.records),
            )
        else:
            documents = _build_evaluated_documents(spec, evaluation, len(inspection.records))
    else:
        documents = _build_documents(
            spec,
            status=inspection.status,
            reason=inspection.reason,
            raw_record_count=len(inspection.records),
        )
    written = write_prompt_control_outputs(out_dir, documents)
    scan_prompt_control_outputs(written)
    claim = documents["claim_check"]
    return {
        "status": str(claim["status"]),
        "scientific_validation": bool(claim["scientific_validation"]),
        "reason": str(claim["reason"]),
        "outputs": [path.name for path in written],
    }


def _production_supervisor_payload(result: ProductionSupervisorResult) -> JsonDict:
    return {
        "status": result.lifecycle_status,
        "lifecycle_status": result.lifecycle_status,
        "scientific_status": result.scientific_status,
        "scientific_validation": False,
        "reason": result.reason,
        "outputs": [],
    }


def _uses_shared_capacity(spec: PromptControlExperimentSpec) -> bool:
    runtime = spec.protocol_groups.get("runtime", {})
    policy = runtime.get("gpu_sharing")
    return isinstance(policy, Mapping) and policy.get("mode") == "shared_capacity"


def _production_store_phase(evidence_dir: Path | None) -> str | None:
    if evidence_dir is None or not evidence_dir.exists():
        return None
    try:
        status = ProductionEvidenceStore.open(evidence_dir).read_status()
    except (OSError, TypeError, ValueError):
        return "INVALID_EVIDENCE"
    return str(status["phase"])


def _publish_pilot_outputs(
    spec: PromptControlExperimentSpec,
    out_dir: Path,
) -> JsonDict:
    assert spec.evidence_dir is not None
    try:
        aggregate = summarize_internal_evidence(spec.evidence_dir)
        status = PromptControlStatus(str(aggregate["scientific_status"]))
        reason = str(aggregate["reason"])
        raw_record_count = int(aggregate["record_count"])
    except (KeyError, TypeError, ValueError, RuntimeError):
        status = PromptControlStatus.INVALID
        reason = "Pilot internal evidence failed closed consistency validation."
        raw_record_count = 0
    documents = _build_documents(
        spec,
        status=status,
        reason=reason,
        raw_record_count=raw_record_count,
    )
    written = write_prompt_control_outputs(out_dir, documents)
    scan_prompt_control_outputs(written)
    claim = documents["claim_check"]
    return {
        "status": str(claim["status"]),
        "scientific_validation": False,
        "reason": str(claim["reason"]),
        "outputs": [path.name for path in written],
    }


def _publish_production_p0_outputs(
    spec: PromptControlExperimentSpec,
    out_dir: Path,
) -> JsonDict:
    if spec.evidence_dir is None:
        raise ValueError("production publication requires evidence_dir")
    try:
        store = ProductionEvidenceStore.open(spec.evidence_dir)
        status = store.read_status()
        if status["lifecycle_status"] != "COMPLETE":
            raise ValueError("required production P0 is not terminal")
        scientific = PromptControlStatus(str(status["scientific_status"]))
        reason = str(status["reason"])
        raw_record_count = len(store.read_records())
    except (KeyError, OSError, TypeError, ValueError):
        scientific = PromptControlStatus.INVALID
        reason = "Production P0 evidence failed closed consistency validation."
        raw_record_count = 0
    documents = _build_documents(
        spec,
        status=scientific,
        reason=reason,
        raw_record_count=raw_record_count,
    )
    written = write_prompt_control_outputs(out_dir, documents)
    scan_prompt_control_outputs(written)
    claim = documents["claim_check"]
    return {
        "status": str(claim["status"]),
        "lifecycle_status": "COMPLETE",
        "scientific_status": str(claim["status"]),
        "scientific_validation": False,
        "reason": str(claim["reason"]),
        "outputs": [path.name for path in written],
    }


def _publish_minimal_production_outputs(
    spec: PromptControlExperimentSpec,
    out_dir: Path,
) -> JsonDict:
    """Publish only whitelisted summaries from the terminal v3 production panel."""

    if spec.evidence_dir is None:
        raise ValueError("production publication requires evidence_dir")
    try:
        store = ProductionEvidenceStore.open(spec.evidence_dir)
        internal_status = store.read_status()
        phase = str(internal_status["phase"])
        records = store.read_records()
        if internal_status["lifecycle_status"] != "COMPLETE":
            raise ValueError("minimal production panel is not terminal")
        if internal_status["scientific_status"] == "INVALID":
            status = PromptControlStatus.INVALID
            reason = str(internal_status["reason"])
            terminal_cells: list[JsonDict] = []
        else:
            terminal = evaluate_production_terminal(
                records,
                confirmation_completed=phase == "PRODUCTION_REQUIRED_COMPLETE",
            )
            status = PromptControlStatus(terminal.status)
            if phase == "PRODUCTION_STOPPED_FALSIFIED":
                status = PromptControlStatus.FALSIFIED
            elif phase == "PRODUCTION_STOPPED_INCONCLUSIVE":
                status = PromptControlStatus.INCONCLUSIVE
            reason = terminal.reason
            terminal_cells = [cast(JsonDict, asdict(cell)) for cell in terminal.cells]
        analysis = _public_production_analysis(records)
        repairs = _public_production_repairs(
            records,
            confirmation_completed=phase == "PRODUCTION_REQUIRED_COMPLETE",
        )
    except (KeyError, OSError, TypeError, ValueError):
        status = PromptControlStatus.INVALID
        reason = "Minimal production evidence failed closed consistency validation."
        records = ()
        analysis = []
        repairs = []
        terminal_cells = []
        phase = "INVALID_EVIDENCE"
    documents = _build_documents(
        spec,
        status=status,
        reason=reason,
        raw_record_count=len(records),
    )
    documents["theory_certificate"]["status"] = PromptControlStatus.INCONCLUSIVE.value
    documents["effect_decomposition"]["measurements"] = analysis
    documents["effect_decomposition"]["panel"] = "minimal_production_v3"
    documents["stability_transfer"]["measurements"] = analysis
    documents["stability_transfer"]["repair_measurements"] = repairs
    routing_enabled = bool(analysis) and all(
        item.get("causal_routing_language_enabled") is True for item in analysis
    )
    documents["routing_factorial"]["causal_language_enabled"] = routing_enabled
    documents["routing_factorial"]["measurements"] = [
        {
            "model_id": item["model_id"],
            "task_id": item["task_id"],
            "causal_language_enabled": item["causal_routing_language_enabled"],
        }
        for item in analysis
    ]
    claim = documents["claim_check"]
    claim["scientific_validation"] = status is PromptControlStatus.SUPPORTED_WITHIN_SCOPE
    claim["terminal_phase"] = phase
    claim["required_cells"] = terminal_cells
    claim["missing_evidence"] = (
        [] if status is PromptControlStatus.SUPPORTED_WITHIN_SCOPE else [reason]
    )
    claim["failed_gates"] = _terminal_gate_names(terminal_cells, expected=False)
    claim["passed_gates"] = _terminal_gate_names(terminal_cells, expected=True)
    written = write_prompt_control_outputs(out_dir, documents)
    scan_prompt_control_outputs(written)
    return {
        "status": status.value,
        "lifecycle_status": "COMPLETE",
        "scientific_status": status.value,
        "scientific_validation": status is PromptControlStatus.SUPPORTED_WITHIN_SCOPE,
        "reason": reason,
        "outputs": [path.name for path in written],
    }


def _public_production_analysis(records: tuple[JsonDict, ...]) -> list[JsonDict]:
    result: list[JsonDict] = []
    for record in records:
        if record.get("stage") != "ANALYSIS_CELL_TERMINAL":
            continue
        prediction = record.get("prediction")
        gate = record.get("false_accept_gate")
        ig = record.get("ig")
        result.append(
            {
                "model_id": str(record.get("model_id")),
                "task_id": str(record.get("task_id")),
                "status": str(record.get("status")),
                "reason": str(record.get("reason")),
                "full_pair_count": len(cast(list[object], record.get("full_pair_ids", []))),
                "heldout_prediction_samples": int(
                    cast(int, record.get("heldout_prediction_samples", 0))
                ),
                "prediction": _public_fields(
                    prediction,
                    (
                        "decision",
                        "sample_count",
                        "item_count",
                        "pair_count",
                        "primary_mae",
                        "norm_mae",
                        "random_mae",
                        "norm_reduction_fraction",
                        "random_reduction_fraction",
                        "norm_improvement",
                        "random_improvement",
                        "bootstrap_status",
                    ),
                ),
                "false_accept_gate": _public_fields(
                    gate,
                    (
                        "decision",
                        "item_count",
                        "pair_count",
                        "pcl_true_accept_recall",
                        "score_true_accept_recall",
                        "pcl_false_accept_rate",
                        "score_false_accept_rate",
                        "reduction_fraction",
                    ),
                ),
                "integrated_gradients": _public_fields(
                    ig,
                    (
                        "primary_sample_count",
                        "single_position_sample_count",
                        "primary_quality_passed",
                        "primary_quality",
                        "single_position_quality",
                        "single_position_sensitivity",
                    ),
                ),
                "causal_routing_language_enabled": (
                    record.get("causal_routing_language_enabled") is True
                ),
            }
        )
    return result


def _public_production_repairs(
    records: tuple[JsonDict, ...],
    *,
    confirmation_completed: bool,
) -> list[JsonDict]:
    stage = "REPAIR_CONFIRMATION_TERMINAL" if confirmation_completed else "REPAIR_CELL_TERMINAL"
    result: list[JsonDict] = []
    for record in records:
        if record.get("stage") != stage:
            continue
        result.append(
            {
                "model_id": str(record.get("model_id")),
                "task_id": str(record.get("task_id")),
                "decision": str(record.get("decision")),
                "reason": str(record.get("reason")),
                "repair_stream_count": int(cast(int, record.get("repair_stream_count", 0))),
                "heldout_measurement_count": int(
                    cast(int, record.get("heldout_measurement_count", 0))
                ),
                "selection_loss_noninferior": (
                    record.get("selection_loss_noninferior") is True
                ),
                "selected_vs_random": _public_fields(
                    record.get("selected_vs_random"),
                    ("overall_risk", "parse_failure", "conditional_error"),
                ),
                "selected_vs_wrong": _public_fields(
                    record.get("selected_vs_wrong"),
                    ("overall_risk", "parse_failure", "conditional_error"),
                ),
            }
        )
    return result


def _public_fields(value: object, names: tuple[str, ...]) -> JsonDict:
    if not isinstance(value, Mapping):
        return {}
    return {name: cast(Any, value[name]) for name in names if name in value}


def _terminal_gate_names(cells: list[JsonDict], *, expected: bool) -> list[str]:
    names: list[str] = []
    for cell in cells:
        prefix = f"{cell['model_id']}:{cell['task_id']}"
        for field in ("prediction_passed", "gate_passed", "ig_passed", "repair_passed"):
            if cell.get(field) is expected:
                names.append(f"{prefix}:{field.removesuffix('_passed')}")
    return names


def _inspect_production_evidence(
    evidence_dir: Path | None,
) -> _EvidenceInspection:
    if evidence_dir is None:
        return _EvidenceInspection(
            status=PromptControlStatus.INCONCLUSIVE,
            reason=(
                "No production evidence was provided; protocol-only output cannot support "
                "scientific validation."
            ),
            records=(),
            estimator_payload=None,
        )
    if not evidence_dir.is_dir():
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="The declared production evidence directory is unavailable.",
            records=(),
            estimator_payload=None,
        )
    records_path = evidence_dir / "prompt_control_records.jsonl"
    estimator_path = evidence_dir / "prompt_control_estimator_evidence.json"
    if estimator_path.is_file() and not records_path.is_file():
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="Estimator evidence cannot be used without semantic raw records.",
            records=(),
            estimator_payload=None,
        )
    if not records_path.is_file():
        return _EvidenceInspection(
            status=PromptControlStatus.INCONCLUSIVE,
            reason="The evidence directory contains no production evidence.",
            records=(),
            estimator_payload=None,
        )

    records: list[PromptControlRecord] = []
    try:
        for line_number, line in enumerate(
            records_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                msg = f"raw record {line_number} must be an object"
                raise ValueError(msg)
            records.append(parse_prompt_control_record(cast(dict[str, object], value)))
    except (json.JSONDecodeError, ValueError):
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="At least one prompt-control raw record failed semantic validation.",
            records=tuple(records),
            estimator_payload=None,
        )
    if not records:
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="The prompt-control raw record file is empty.",
            records=(),
            estimator_payload=None,
        )
    if not estimator_path.is_file():
        return _EvidenceInspection(
            status=PromptControlStatus.DESCRIPTIVE_ONLY,
            reason=(
                "Semantic raw records are present, but confirmatory estimators and gates were "
                "not supplied."
            ),
            records=tuple(records),
            estimator_payload=None,
        )
    try:
        estimator_value = json.loads(estimator_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="Estimator evidence is not valid JSON.",
            records=tuple(records),
            estimator_payload=None,
        )
    if not isinstance(estimator_value, dict):
        return _EvidenceInspection(
            status=PromptControlStatus.INVALID,
            reason="Estimator evidence must be an object.",
            records=tuple(records),
            estimator_payload=None,
        )
    return _EvidenceInspection(
        status=PromptControlStatus.DESCRIPTIVE_ONLY,
        reason="Estimator evidence is pending closed-schema validation.",
        records=tuple(records),
        estimator_payload=cast(JsonDict, estimator_value),
    )


def _evaluate_estimator_evidence(
    spec: PromptControlExperimentSpec,
    records: tuple[PromptControlRecord, ...],
    payload: JsonDict,
) -> _EstimatorEvaluation:
    _require_exact_keys(payload, _ESTIMATOR_TOP_FIELDS, "estimator evidence")
    if _required_mapping_string(payload, "schema") != _ESTIMATOR_SCHEMA:
        raise ValueError("unsupported estimator evidence schema")
    if _required_mapping_string(payload, "experiment_id") != spec.experiment_id:
        raise ValueError("estimator experiment_id does not match the protocol")
    if _required_mapping_int(payload, "record_count") != len(records):
        raise ValueError("estimator record_count does not match semantic raw records")
    if any(record.ids.experiment_id != spec.experiment_id for record in records):
        raise ValueError("at least one raw record belongs to another experiment")

    theory_mapping = _required_mapping(payload, "theory_conditions")
    _require_exact_keys(theory_mapping, _THEORY_FIELDS, "theory_conditions")
    theory_conditions = TheoryConditions(
        fixed_dimension=_optional_mapping_bool(theory_mapping, "fixed_dimension"),
        smooth_c3=_optional_mapping_bool(theory_mapping, "smooth_c3"),
        continuous_interior_control=_optional_mapping_bool(
            theory_mapping, "continuous_interior_control"
        ),
        nonsingular_control_hessian=_optional_mapping_bool(
            theory_mapping, "nonsingular_control_hessian"
        ),
        hyperbolic_reduced_state_costate_map=_optional_mapping_bool(
            theory_mapping, "hyperbolic_reduced_state_costate_map"
        ),
        consistent_transverse_endpoint_conditions=_optional_mapping_bool(
            theory_mapping, "consistent_transverse_endpoint_conditions"
        ),
    )
    theory_certificate = evaluate_theory_certificate(theory_conditions).to_dict()

    main_mapping = _required_mapping(payload, "main_gate_evidence")
    _require_exact_keys(main_mapping, _MAIN_GATE_FIELDS, "main_gate_evidence")
    main_evidence = _parse_main_gate_evidence(main_mapping)
    if main_evidence.tail_cumulative_effect_limit is None or not math.isclose(
        main_evidence.tail_cumulative_effect_limit,
        spec.tail_cumulative_effect_limit,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("tail cumulative effect limit differs from the frozen protocol")
    computed_fields = {
        "parseability_rate": main_evidence.parseability_rate,
        "toy_localization_accuracy": main_evidence.toy_localization_accuracy,
        "ig_reconstruction_pass_fraction": main_evidence.ig_reconstruction_pass_fraction,
        "routing_controls_passed": main_evidence.routing_controls_passed,
        "multi_position_agreement": main_evidence.multi_position_agreement,
    }
    if any(value is not None for value in computed_fields.values()):
        raise ValueError("runner-computed main gates must be null in estimator evidence")
    fixed_toy = _fixed_toy_recovery()
    main_evidence = replace(
        main_evidence,
        toy_localization_accuracy=_required_mapping_float(fixed_toy, "localization_accuracy"),
    )
    main_certificate = evaluate_main_claim(main_evidence).to_dict()

    robustness = _required_mapping(payload, "robustness_gates")
    _require_exact_keys(robustness, _ROBUSTNESS_FIELDS, "robustness_gates")
    parsed_robustness = _parse_robustness_gates(robustness)
    _validate_prediction_gate_consistency(main_evidence, parsed_robustness)

    coverage = _required_mapping(payload, "coverage")
    coverage_missing = _validate_frozen_coverage(records, coverage)
    if coverage_missing:
        return _incomplete_coverage_evaluation(
            theory_certificate,
            main_certificate,
            parsed_robustness,
            coverage_missing,
        )

    effect, effect_results = _evaluate_effect_measurements(
        spec,
        records,
        _required_mapping(payload, "effect_measurements"),
    )
    quality = effect["quality_gate"]
    if not isinstance(quality, dict):
        raise ValueError("effect quality gate is malformed")
    measured_multi_position_agreement = not any(
        result.position_component_disagreement for result in effect_results
    )

    stability = _evaluate_stability_measurements(
        _required_mapping(payload, "stability_measurements")
    )
    behavior = _required_mapping(stability, "behavior_endpoint")
    routing, controls_passed = _evaluate_routing_measurements(
        _required_mapping(payload, "routing_measurements")
    )
    if not main_evidence.routing_required:
        raise ValueError("confirmatory routing evidence must set routing_required")
    main_evidence = replace(
        main_evidence,
        parseability_rate=_required_mapping_float(behavior, "parseability_a"),
        ig_reconstruction_pass_fraction=_required_mapping_float(quality, "pass_fraction"),
        routing_controls_passed=controls_passed,
        multi_position_agreement=measured_multi_position_agreement,
    )

    gate_counts = _required_mapping(coverage, "gate_cluster_counts")
    if len(effect_results) < _required_mapping_int(gate_counts, "ig_item_clusters"):
        raise ValueError("effect measurements do not cover declared item clusters")
    effect_run_ids = {
        records[_required_mapping_int(item, "record_index")].ids.run_id
        for item in _required_mapping_list(
            _required_mapping(payload, "effect_measurements"), "items"
        )
        if isinstance(item, Mapping)
    }
    if len(effect_run_ids) < _required_mapping_int(gate_counts, "ig_run_clusters"):
        raise ValueError("effect measurements do not cover declared run clusters")

    main_certificate = evaluate_main_claim(main_evidence).to_dict()
    main_certificate = _apply_robustness_gates(main_certificate, parsed_robustness)
    main_certificate = _force_paper_cli_inconclusive(main_certificate)
    routing["causal_language_enabled"] = False
    return _EstimatorEvaluation(
        theory=theory_certificate,
        main_claim=main_certificate,
        effect=effect,
        stability=stability,
        routing=routing,
    )


def _parse_main_gate_evidence(value: Mapping[str, object]) -> MainGateEvidence:
    endpoint = _optional_mapping_string(value, "endpoint_kind")
    return MainGateEvidence(
        smoke_test_passed=_optional_mapping_bool(value, "smoke_test_passed"),
        endpoint_kind=cast(Any, endpoint),
        parseability_rate=_optional_mapping_float(value, "parseability_rate"),
        toy_localization_accuracy=_optional_mapping_float(value, "toy_localization_accuracy"),
        ig_reconstruction_pass_fraction=_optional_mapping_float(
            value, "ig_reconstruction_pass_fraction"
        ),
        heldout_mae_reduction_fraction=_optional_mapping_float(
            value, "heldout_mae_reduction_fraction"
        ),
        heldout_mae_improvement_ci_low=_optional_mapping_float(
            value, "heldout_mae_improvement_ci_low"
        ),
        routing_required=_required_mapping_bool(value, "routing_required"),
        routing_controls_passed=_optional_mapping_bool(value, "routing_controls_passed"),
        false_accept_reduction_fraction=_optional_mapping_float(
            value, "false_accept_reduction_fraction"
        ),
        repair_vs_random_ci_low=_optional_mapping_float(value, "repair_vs_random_ci_low"),
        repair_vs_wrong_ci_low=_optional_mapping_float(value, "repair_vs_wrong_ci_low"),
        operating_point_stable=_optional_mapping_bool(value, "operating_point_stable"),
        multi_position_agreement=_optional_mapping_bool(value, "multi_position_agreement"),
        tail_cumulative_effect_fraction=_optional_mapping_float(
            value, "tail_cumulative_effect_fraction"
        ),
        tail_cumulative_effect_limit=_optional_mapping_float(value, "tail_cumulative_effect_limit"),
    )


def _parse_robustness_gates(value: Mapping[str, object]) -> JsonDict:
    result: JsonDict = {}
    boolean_fields = _ROBUSTNESS_FIELDS - {
        "norm_baseline_reduction_fraction",
        "norm_baseline_ci_low",
        "random_subspace_reduction_fraction",
        "random_subspace_ci_low",
        "comparison_arms_reported",
    }
    for field_name in boolean_fields:
        result[field_name] = _optional_mapping_bool(value, field_name)
    for field_name in (
        "norm_baseline_reduction_fraction",
        "norm_baseline_ci_low",
        "random_subspace_reduction_fraction",
        "random_subspace_ci_low",
    ):
        result[field_name] = _optional_mapping_float(value, field_name)
    result["comparison_arms_reported"] = _required_mapping_string_list(
        value, "comparison_arms_reported"
    )
    return result


def _validate_prediction_gate_consistency(
    main: MainGateEvidence,
    robustness: JsonDict,
) -> None:
    reductions = (
        _optional_json_float(robustness, "norm_baseline_reduction_fraction"),
        _optional_json_float(robustness, "random_subspace_reduction_fraction"),
    )
    intervals = (
        _optional_json_float(robustness, "norm_baseline_ci_low"),
        _optional_json_float(robustness, "random_subspace_ci_low"),
    )
    if None not in reductions:
        _require_close(
            main.heldout_mae_reduction_fraction,
            min(cast(tuple[float, float], reductions)),
            "heldout_mae_reduction_fraction",
        )
    if None not in intervals:
        _require_close(
            main.heldout_mae_improvement_ci_low,
            min(cast(tuple[float, float], intervals)),
            "heldout_mae_improvement_ci_low",
        )


def _evaluate_effect_measurements(
    spec: PromptControlExperimentSpec,
    records: tuple[PromptControlRecord, ...],
    value: Mapping[str, object],
) -> tuple[JsonDict, tuple[IntegratedGradientDecomposition, ...]]:
    _require_exact_keys(value, _EFFECT_FIELDS | {"sensitivity_modes"}, "effect_measurements")
    operating_point = _required_mapping_string(value, "operating_point")
    if operating_point not in spec.operating_points:
        raise ValueError("effect operating point is outside the frozen scope")
    calibration_distribution = _required_mapping_string(value, "calibration_distribution")
    if calibration_distribution != spec.calibration_distribution:
        raise ValueError("effect calibration distribution differs from the frozen scope")
    calibration_entries = _required_mapping_list(value, "calibration_deltas")
    calibration_indices: set[int] = set()
    calibration_matrix: list[Any] = []
    folds: set[int] = set()
    for entry_value in calibration_entries:
        entry = _as_mapping(entry_value, "calibration delta")
        _require_exact_keys(entry, _CALIBRATION_DELTA_FIELDS, "calibration delta")
        index = _required_mapping_int(entry, "record_index")
        record = _record_at(records, index)
        if _required_mapping_string(entry, "split") != "calibration":
            raise ValueError("subspace calibration entry is not in the calibration split")
        if not record.ids.item_id.startswith("calibration:"):
            raise ValueError("calibration entry is not linked to a calibration raw record")
        fold = _required_mapping_int(entry, "fold")
        if not 0 <= fold < 5:
            raise ValueError("cross-fit fold must be between zero and four")
        if index in calibration_indices:
            raise ValueError("calibration record indices must be unique")
        calibration_indices.add(index)
        folds.add(fold)
        calibration_matrix.append(entry.get("delta"))
    if folds != {0, 1, 2, 3, 4}:
        raise ValueError("all five calibration folds must be present")
    rank = _required_mapping_int(value, "rank")
    mode = _required_mapping_string(value, "mode")
    if mode != "uncentered":
        raise ValueError("the primary effect mode must be uncentered")
    subspace = fit_empirical_subspace(
        calibration_matrix,
        rank=rank,
        operating_point=operating_point,
        calibration_distribution=calibration_distribution,
        mode=cast(Any, mode),
    )
    sensitivity_modes = _required_mapping_string_list(value, "sensitivity_modes")
    if tuple(sensitivity_modes) != ("centered", "whitened"):
        raise ValueError("centered and whitened sensitivity modes are both required")
    sensitivity_summaries: list[JsonDict] = []
    for sensitivity_mode in sensitivity_modes:
        fitted = fit_empirical_subspace(
            calibration_matrix,
            rank=rank,
            operating_point=operating_point,
            calibration_distribution=calibration_distribution,
            mode=cast(Any, sensitivity_mode),
        )
        sensitivity_summaries.append(
            {
                "mode": sensitivity_mode,
                "rank": fitted.rank,
                "cumulative_energy_fraction": fitted.cumulative_energy_fraction,
            }
        )

    results: list[IntegratedGradientDecomposition] = []
    measurements: list[JsonDict] = []
    evaluation_indices: set[int] = set()
    items = _required_mapping_list(value, "items")
    for item_value in items:
        item = _as_mapping(item_value, "effect item")
        _require_exact_keys(item, _EFFECT_ITEM_FIELDS, "effect item")
        index = _required_mapping_int(item, "record_index")
        record = _record_at(records, index)
        if index in calibration_indices:
            raise ValueError("fully-heldout effect item overlaps calibration")
        if index in evaluation_indices:
            raise ValueError("effect item record indices must be unique")
        evaluation_indices.add(index)
        if _required_mapping_string(item, "split") != "fully_heldout":
            raise ValueError("effect item must be explicitly fully held out")
        if item.get("fold") is not None:
            raise ValueError("fully-heldout effect items must not have a calibration fold")
        if not record.ids.item_id.startswith("held_out:"):
            raise ValueError("effect item is not linked to a held-out raw record")
        readout_positions = _required_mapping_string_list(item, "readout_positions")
        if tuple(readout_positions) != spec.readout_positions:
            raise ValueError("effect item readout positions differ from the frozen scope")
        result = decompose_integrated_gradients(
            state_delta=cast(Any, item.get("state_delta")),
            path_gradients=cast(Any, item.get("path_gradients")),
            subspace=subspace,
            true_effect=_required_mapping_float(item, "true_effect"),
            path_positions=cast(Any, item.get("path_positions")),
            readout_positions=readout_positions,
        )
        results.append(result)
        measurements.append(
            {
                "record_index": index,
                "true_effect": result.true_effect,
                "within_effect": result.within_effect,
                "outside_effect": result.outside_effect,
                "numerical_remainder": result.numerical_remainder,
                "relative_reconstruction_error": result.relative_reconstruction_error,
                "dominant_component": result.dominant_component,
                "readout_positions": list(result.readout_positions),
                "position_within_effects": list(result.position_within_effects),
                "position_outside_effects": list(result.position_outside_effects),
            }
        )
    quality = evaluate_ig_quality_gate(results)
    toy_recovery = _fixed_toy_recovery()
    return (
        {
            "subspace": {
                "method": subspace.method,
                "rank": subspace.rank,
                "state_dimension": subspace.state_dimension,
                "calibration_sample_count": subspace.calibration_sample_count,
                "operating_point": subspace.operating_point,
                "calibration_distribution": subspace.calibration_distribution,
                "leading_energy": subspace.leading_energy,
                "tail_energy": subspace.tail_energy,
                "cumulative_energy_fraction": subspace.cumulative_energy_fraction,
                "participation_ratio": subspace.participation_ratio,
            },
            "sensitivity_subspaces": sensitivity_summaries,
            "quality_gate": {
                "sample_count": quality.sample_count,
                "passing_count": quality.passing_count,
                "pass_fraction": quality.pass_fraction,
                "relative_error_limit": quality.relative_error_limit,
                "required_pass_fraction": quality.required_pass_fraction,
                "passed": quality.passed,
            },
            "fixed_toy_recovery": toy_recovery,
            "measurements": measurements,
        },
        tuple(results),
    )


def _evaluate_stability_measurements(value: Mapping[str, object]) -> JsonDict:
    _require_exact_keys(value, _STABILITY_FIELDS, "stability_measurements")
    decomposition = decompose_functional_instability(
        total_effects=_required_mapping_float_list(value, "total_effects"),
        within_effects=_required_mapping_float_list(value, "within_effects"),
        outside_effects=_required_mapping_float_list(value, "outside_effects"),
        numerical_remainders=_required_mapping_float_list(value, "numerical_remainders"),
    )
    behavior_value = _required_mapping(value, "behavior_endpoint")
    _require_exact_keys(behavior_value, _BEHAVIOR_FIELDS, "behavior_endpoint")
    behavior = decompose_behavior_endpoint(
        parseability_a=_required_mapping_float(behavior_value, "parseability_a"),
        conditional_correctness_a=_required_mapping_float(
            behavior_value, "conditional_correctness_a"
        ),
        parseability_b=_required_mapping_float(behavior_value, "parseability_b"),
        conditional_correctness_b=_required_mapping_float(
            behavior_value, "conditional_correctness_b"
        ),
    )
    return {
        "functional_instability": {
            "total_energy": decomposition.total_energy,
            "within_signed_energy": decomposition.within_signed_energy,
            "outside_signed_energy": decomposition.outside_signed_energy,
            "numerical_signed_energy": decomposition.numerical_signed_energy,
            "item_within_contributions": list(decomposition.item_within_contributions),
            "item_outside_contributions": list(decomposition.item_outside_contributions),
            "item_numerical_contributions": list(decomposition.item_numerical_contributions),
        },
        "behavior_endpoint": {
            "parseability_a": _required_mapping_float(behavior_value, "parseability_a"),
            "conditional_correctness_a": _required_mapping_float(
                behavior_value, "conditional_correctness_a"
            ),
            "parseability_b": _required_mapping_float(behavior_value, "parseability_b"),
            "conditional_correctness_b": _required_mapping_float(
                behavior_value, "conditional_correctness_b"
            ),
            "accuracy_delta": behavior.accuracy_delta,
            "parseability_contribution": behavior.parseability_contribution,
            "conditional_correctness_contribution": (behavior.conditional_correctness_contribution),
            "residual": behavior.residual,
        },
    }


def _fixed_toy_recovery() -> JsonDict:
    subspace = fit_empirical_subspace(
        [[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0], [-2.0, 0.0]],
        rank=1,
        operating_point="fixed_linear_toy",
        calibration_distribution="deterministic_dual_path_fixture",
        mode="uncentered",
    )
    within = decompose_integrated_gradients(
        state_delta=[1.0, 0.0],
        path_gradients=[[1.0, 0.0]],
        subspace=subspace,
        true_effect=1.0,
    )
    outside = decompose_integrated_gradients(
        state_delta=[0.0, 1.0],
        path_gradients=[[0.0, 1.0]],
        subspace=subspace,
        true_effect=1.0,
    )
    accuracy = localization_accuracy((within, outside), ("within", "outside"))
    return {
        "fixture": "deterministic_linear_dual_path",
        "sample_count": 2,
        "localization_accuracy": accuracy,
        "required_accuracy": 0.95,
        "passed": accuracy >= 0.95,
    }


def _evaluate_routing_measurements(
    value: Mapping[str, object],
) -> tuple[JsonDict, bool]:
    _require_exact_keys(value, _ROUTING_FIELDS, "routing_measurements")
    model_ids = _required_mapping_string_list(value, "model_ids")
    if tuple(model_ids) != _CONFIRMATORY_ROUTING_MODELS:
        raise ValueError("routing measurements must contain only the two confirmatory models")
    controls = _required_mapping(value, "controls")
    _require_exact_keys(controls, _CONTROL_FIELDS, "routing controls")
    control_results = {
        name: _required_mapping_bool(controls, name) for name in sorted(_CONTROL_FIELDS)
    }
    controls_passed = all(control_results.values())
    routing = decompose_routing_factorial(
        m00=_required_mapping_float(value, "m00"),
        m10=_required_mapping_float(value, "m10"),
        m01=_required_mapping_float(value, "m01"),
        m11=_required_mapping_float(value, "m11"),
    )
    return (
        {
            "confirmatory_models": model_ids,
            "arms": {
                "baseline": routing.m00,
                "direct_only": routing.m10,
                "propagated_only": routing.m01,
                "both": routing.m11,
            },
            "direct_main_effect": routing.direct_main_effect,
            "intermediate_main_effect": routing.intermediate_main_effect,
            "interaction": routing.interaction,
            "controls": control_results,
            "causal_language_enabled": controls_passed,
            "architecture_specific_results_are_separate": True,
        },
        controls_passed,
    )


def _validate_frozen_coverage(
    records: tuple[PromptControlRecord, ...],
    value: Mapping[str, object],
) -> list[str]:
    _require_exact_keys(value, _COVERAGE_FIELDS, "coverage")
    missing: list[str] = []
    standard_splits = (200, 100, 200)
    gpqa_splits = (79, 40, 79)
    main_expected = {
        (model_id, task_id): (
            16,
            *(gpqa_splits if task_id == "GPQA Diamond" else standard_splits),
            128,
            128,
        )
        for model_id in (
            "ibm-granite/granite-4.1-8b",
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "Qwen/Qwen3.5-9B",
        )
        for task_id in ("ECQA", "SciQ", "MMLU-Pro", "GPQA Diamond", "MATH-500")
    }
    scale_expected = {
        ("Qwen/Qwen3.8-27B", task_id): (6, *standard_splits) for task_id in ("MMLU-Pro", "MATH-500")
    }
    boundary_expected = {
        ("microsoft/Phi-4-mini-flash-reasoning", task_id): (
            8,
            *(gpqa_splits if task_id == "GPQA Diamond" else standard_splits),
        )
        for task_id in ("GPQA Diamond", "MATH-500")
    }
    main_declared = _coverage_cells(value, "main_cells", _MAIN_CELL_FIELDS)
    other_declared = _coverage_cells(value, "scale_cells", _OTHER_CELL_FIELDS)
    boundary_declared = _coverage_cells(value, "architecture_boundary_cells", _OTHER_CELL_FIELDS)
    if set(main_declared) != set(main_expected):
        missing.append("main_model_task_cells")
    if set(other_declared) != set(scale_expected):
        missing.append("scale_bridge_cells")
    if set(boundary_declared) != set(boundary_expected):
        missing.append("architecture_boundary_cells")

    for key, expected in main_expected.items():
        cell = main_declared.get(key)
        if cell is None:
            continue
        declared = (
            _required_mapping_int(cell, "seed_count"),
            _required_mapping_int(cell, "calibration_item_count"),
            _required_mapping_int(cell, "development_item_count"),
            _required_mapping_int(cell, "held_out_item_count"),
            _required_mapping_int(cell, "calibration_prompt_count"),
            _required_mapping_int(cell, "evaluation_prompt_count"),
        )
        actual = _actual_panel_cell_counts(records, *key, include_prompts=True)
        if declared != expected or any(a < e for a, e in zip(actual, expected, strict=True)):
            missing.append(f"main_cell:{key[0]}:{key[1]}")
    for label, declared_cells, expected_cells in (
        ("scale", other_declared, scale_expected),
        ("boundary", boundary_declared, boundary_expected),
    ):
        for key, expected_other in expected_cells.items():
            cell = declared_cells.get(key)
            if cell is None:
                continue
            declared_other = (
                _required_mapping_int(cell, "seed_count"),
                _required_mapping_int(cell, "calibration_item_count"),
                _required_mapping_int(cell, "development_item_count"),
                _required_mapping_int(cell, "held_out_item_count"),
            )
            actual_other = _actual_panel_cell_counts(records, *key, include_prompts=False)
            if declared_other != expected_other or any(
                a < e for a, e in zip(actual_other, expected_other, strict=True)
            ):
                missing.append(f"{label}_cell:{key[0]}:{key[1]}")

    routing_cells = _coverage_cells(value, "routing_cells", _ROUTING_CELL_FIELDS)
    expected_routing = {
        (model_id, task_id)
        for model_id in _CONFIRMATORY_ROUTING_MODELS
        for task_id in ("ECQA", "MATH-500")
    }
    if set(routing_cells) != expected_routing:
        missing.append("confirmatory_routing_cells")
    required_arms = ("baseline", "direct_only", "propagated_only", "both")
    required_controls = ("identity", "no_op", "positive", "negative")
    for key in expected_routing:
        cell = routing_cells.get(key)
        if cell is None:
            continue
        if (
            _required_mapping_int(cell, "paired_held_out_item_count") != 128
            or tuple(_required_mapping_string_list(cell, "arms")) != required_arms
            or tuple(_required_mapping_string_list(cell, "controls")) != required_controls
        ):
            missing.append(f"routing_protocol:{key[0]}:{key[1]}")
            continue
        cell_records = _records_for_cell(records, *key)
        for arm in required_arms:
            items = {
                record.ids.item_id
                for record in cell_records
                if record.ids.intervention_id == f"routing:{arm}"
                and record.ids.item_id.startswith("routing-heldout:")
            }
            if len(items) < 128:
                missing.append(f"routing_arm:{key[0]}:{key[1]}:{arm}")
        observed_controls = {
            record.ids.intervention_id.removeprefix("control:")
            for record in cell_records
            if record.ids.intervention_id.startswith("control:")
        }
        if not set(required_controls).issubset(observed_controls):
            missing.append(f"routing_controls:{key[0]}:{key[1]}")

    repair_cells = _coverage_cells(value, "repair_cells", _REPAIR_CELL_FIELDS)
    expected_repair = {
        (model_id, task_id)
        for model_id in (
            "ibm-granite/granite-4.1-8b",
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "Qwen/Qwen3.5-9B",
        )
        for task_id in ("MMLU-Pro", "MATH-500")
    }
    if set(repair_cells) != expected_repair:
        missing.append("diagnosis_guided_repair_cells")
    required_repair_arms = ("pcl_selected", "random", "wrong")
    for key in expected_repair:
        cell = repair_cells.get(key)
        if cell is None:
            continue
        if (
            tuple(_required_mapping_string_list(cell, "arms")) != required_repair_arms
            or _required_mapping_int(cell, "fresh_seed_count_per_arm") != 8
        ):
            missing.append(f"repair_protocol:{key[0]}:{key[1]}")
            continue
        cell_records = _records_for_cell(records, *key)
        for arm in required_repair_arms:
            seeds = {
                record.ids.seed
                for record in cell_records
                if record.ids.intervention_id == f"repair:{arm}" and record.ids.seed >= 100
            }
            if len(seeds) < 8:
                missing.append(f"repair_arm:{key[0]}:{key[1]}:{arm}")

    gate_counts = _required_mapping(value, "gate_cluster_counts")
    _require_exact_keys(gate_counts, _GATE_CLUSTER_FIELDS, "gate_cluster_counts")
    minimum_counts = {
        "smoke_pairs_per_main_model": 32,
        "ig_item_clusters": 100,
        "ig_run_clusters": 16,
        "heldout_prediction_item_clusters": 200,
        "heldout_prediction_run_clusters": 16,
        "false_accept_item_clusters": 200,
        "false_accept_run_clusters": 16,
        "repair_item_clusters": 8,
        "repair_run_clusters": 8,
    }
    for field_name, minimum in minimum_counts.items():
        if _required_mapping_int(gate_counts, field_name) < minimum:
            missing.append(f"gate_clusters:{field_name}")
    return list(dict.fromkeys(missing))


def _coverage_cells(
    parent: Mapping[str, object],
    key: str,
    fields: set[str],
) -> dict[tuple[str, str], Mapping[str, object]]:
    result: dict[tuple[str, str], Mapping[str, object]] = {}
    for value in _required_mapping_list(parent, key):
        cell = _as_mapping(value, key)
        _require_exact_keys(cell, fields, key)
        cell_key = (
            _required_mapping_string(cell, "official_model_id"),
            _required_mapping_string(cell, "task_id"),
        )
        if cell_key in result:
            raise ValueError(f"duplicate coverage cell in {key}")
        result[cell_key] = cell
    return result


def _records_for_cell(
    records: tuple[PromptControlRecord, ...],
    model_id: str,
    task_id: str,
) -> tuple[PromptControlRecord, ...]:
    return tuple(
        record
        for record in records
        if record.model.official_model_id == model_id and record.ids.task_id == task_id
    )


def _actual_panel_cell_counts(
    records: tuple[PromptControlRecord, ...],
    model_id: str,
    task_id: str,
    *,
    include_prompts: bool,
) -> tuple[int, ...]:
    cell_records = _records_for_cell(records, model_id, task_id)
    panel_records = tuple(
        record
        for record in cell_records
        if record.ids.item_id.startswith(("calibration:", "development:", "held_out:"))
    )
    base = (
        len({record.ids.seed for record in panel_records}),
        len(
            {
                record.ids.item_id
                for record in panel_records
                if record.ids.item_id.startswith("calibration:")
            }
        ),
        len(
            {
                record.ids.item_id
                for record in panel_records
                if record.ids.item_id.startswith("development:")
            }
        ),
        len(
            {
                record.ids.item_id
                for record in panel_records
                if record.ids.item_id.startswith("held_out:")
            }
        ),
    )
    if not include_prompts:
        return base
    return (
        *base,
        len(
            {
                record.ids.intervention_id
                for record in panel_records
                if record.ids.intervention_id.startswith("calibration_prompt:")
            }
        ),
        len(
            {
                record.ids.intervention_id
                for record in panel_records
                if record.ids.intervention_id.startswith("evaluation_prompt:")
            }
        ),
    )


def _apply_robustness_gates(main_claim: JsonDict, robustness: JsonDict) -> JsonDict:
    result = dict(main_claim)
    passed = list(cast(list[str], result.get("passed_gates", [])))
    failed = list(cast(list[str], result.get("failed_gates", [])))
    missing = list(cast(list[str], result.get("missing_evidence", [])))
    invalid: list[str] = []
    isolation_fields = (
        "cross_fit_isolation_passed",
        "fully_heldout_isolation_passed",
        "parse_conditional_separated",
    )
    sensitivity_fields = (
        "centered_sensitivity_passed",
        "whitened_sensitivity_passed",
        "alternative_scoring_passed",
        "beam_decoding_passed",
        "sampling_decoding_passed",
        "prompt_length_16_sensitivity_reported",
        "qwen_thinking_on_sensitivity_reported",
    )
    for field_name in isolation_fields:
        value = robustness[field_name]
        if value is None:
            missing.append(field_name)
        elif value is True:
            passed.append(field_name)
        else:
            invalid.append(field_name)
    for field_name in sensitivity_fields:
        value = robustness[field_name]
        if value is None:
            missing.append(field_name)
        elif value is True:
            passed.append(field_name)
        else:
            failed.append(field_name)
    for field_name, threshold, above_zero in (
        ("norm_baseline_reduction_fraction", 0.10, False),
        ("norm_baseline_ci_low", 0.0, True),
        ("random_subspace_reduction_fraction", 0.10, False),
        ("random_subspace_ci_low", 0.0, True),
    ):
        value = _optional_json_float(robustness, field_name)
        if value is None:
            missing.append(field_name)
        elif value > threshold if above_zero else value >= threshold:
            passed.append(field_name)
        else:
            failed.append(field_name)
    reported = set(cast(list[str], robustness["comparison_arms_reported"]))
    required = {
        "continuous_prompt",
        "prefix_tuning",
        "per_layer_prompt",
        "representation_finetuning",
        "activation_steering",
    }
    boundary = robustness["comparison_scope_boundary_declared"]
    if required.issubset(reported):
        passed.append("comparison_arms_reported")
    elif boundary is True:
        passed.append("comparison_scope_boundary_declared")
    elif boundary is None:
        missing.append("comparison_scope_boundary_declared")
    else:
        missing.append("comparison_arms_or_scope_boundary")

    current = PromptControlStatus(str(result["status"]))
    if invalid:
        current = PromptControlStatus.INVALID
    elif current is PromptControlStatus.SUPPORTED_WITHIN_SCOPE:
        if missing:
            current = PromptControlStatus.INCONCLUSIVE
        elif failed:
            current = PromptControlStatus.FALSIFIED
    result["status"] = current.value
    result["supported"] = current is PromptControlStatus.SUPPORTED_WITHIN_SCOPE
    result["passed_gates"] = list(dict.fromkeys(passed))
    result["failed_gates"] = list(dict.fromkeys((*failed, *invalid)))
    result["missing_evidence"] = list(dict.fromkeys(missing))
    result["robustness_gates"] = robustness
    if current is PromptControlStatus.INVALID:
        result["rationale"] = ("A required isolation or endpoint-separation gate is invalid.",)
    elif current is PromptControlStatus.FALSIFIED and failed:
        result["rationale"] = ("At least one predeclared robustness or baseline gate failed.",)
    elif current is PromptControlStatus.INCONCLUSIVE and missing:
        result["rationale"] = ("Required robustness or comparison evidence is missing.",)
    return result


def _force_paper_cli_inconclusive(main_claim: JsonDict) -> JsonDict:
    result = dict(main_claim)
    current = PromptControlStatus(str(result["status"]))
    if current is PromptControlStatus.INVALID:
        result["supported"] = False
        return result
    missing = list(cast(list[str], result.get("missing_evidence", [])))
    missing.extend(
        (
            "per_model_task_production_aggregation",
            "raw_cluster_gate_recomputation",
            "fixed_toy_recovery",
            "per_cell_routing_estimation",
            "per_cell_repair_estimation",
        )
    )
    result["status"] = PromptControlStatus.INCONCLUSIVE.value
    result["supported"] = False
    result["missing_evidence"] = list(dict.fromkeys(missing))
    result["rationale"] = (
        "Paper CLI support remains disabled until trusted per-model-task aggregation and "
        "raw cluster gate recomputation are implemented.",
    )
    return result


def _incomplete_coverage_evaluation(
    theory: JsonDict,
    main_claim: JsonDict,
    robustness: JsonDict,
    coverage_missing: list[str],
) -> _EstimatorEvaluation:
    gated = _apply_robustness_gates(main_claim, robustness)
    gated = _force_paper_cli_inconclusive(gated)
    missing = list(cast(list[str], gated.get("missing_evidence", [])))
    gated["missing_evidence"] = list(
        dict.fromkeys((*missing, "frozen_protocol_coverage", *coverage_missing))
    )
    return _EstimatorEvaluation(
        theory=theory,
        main_claim=gated,
        effect={"measurements": [], "coverage_status": "insufficient"},
        stability={"measurements": [], "coverage_status": "insufficient"},
        routing={
            "measurements": [],
            "coverage_status": "insufficient",
            "causal_language_enabled": False,
        },
    )


def _build_evaluated_documents(
    spec: PromptControlExperimentSpec,
    evaluation: _EstimatorEvaluation,
    raw_record_count: int,
) -> dict[str, JsonDict]:
    main = evaluation.main_claim
    status = str(main["status"])
    rationale = cast(list[str], main.get("rationale", []))
    reason = rationale[0] if rationale else "Paper-specific estimator evidence was evaluated."
    theory = {
        "schema": "prompt_control_lab.theory_certificate.v1",
        **evaluation.theory,
        "reason": "Conditional theory assumptions were evaluated without extrapolation.",
    }
    effect = {
        "schema": "prompt_control_lab.effect_decomposition.v1",
        "status": status,
        "reason": reason,
        "raw_record_count": raw_record_count,
        "method": "cross_fitted_prompt_effect_decomposition",
        **evaluation.effect,
    }
    stability = {
        "schema": "prompt_control_lab.stability_transfer.v1",
        "status": status,
        "reason": reason,
        "raw_record_count": raw_record_count,
        "bootstrap": "item_by_run_two_way_cluster",
        **evaluation.stability,
    }
    routing = {
        "schema": "prompt_control_lab.routing_factorial.v1",
        "status": status,
        "reason": reason,
        "raw_record_count": raw_record_count,
        **evaluation.routing,
    }
    claim = {
        "schema": "prompt_control_lab.claim_check.v1",
        **main,
        "reason": reason,
        "scientific_validation": bool(main["supported"]),
        "raw_record_count": raw_record_count,
        "protocol": spec.protocol_dict(),
        "downgrade_rule": (
            "If held-out prediction or diagnosis-guided repair fails, describe PromptControlLab "
            "as a reproducible experimental tool rather than a scientifically validated method."
        ),
    }
    return {
        "theory_certificate": theory,
        "effect_decomposition": effect,
        "stability_transfer": stability,
        "routing_factorial": routing,
        "claim_check": claim,
    }


def _build_documents(
    spec: PromptControlExperimentSpec,
    *,
    status: PromptControlStatus,
    reason: str,
    raw_record_count: int,
) -> dict[str, JsonDict]:
    status_value = status.value
    protocol = spec.protocol_dict()
    theory_evaluation = evaluate_theory_certificate(TheoryConditions()).to_dict()
    theory = {
        "schema": "prompt_control_lab.theory_certificate.v1",
        **theory_evaluation,
        "status": status_value,
        "reason": "Conditional theory requirements were not verified for production evidence.",
        "conditions": {
            "fixed_dimension": "unverified",
            "smooth_interior_control": "unverified",
            "control_hessian_nonsingular": "unverified",
            "reduced_map_hyperbolic": "unverified",
            "endpoint_transversality": "unverified",
        },
    }
    effect = {
        "schema": "prompt_control_lab.effect_decomposition.v1",
        "status": status_value,
        "reason": reason,
        "raw_record_count": raw_record_count,
        "method": "cross_fitted_prompt_effect_decomposition",
        "primary_subspace": "uncentered_second_moment",
        "sensitivity_subspaces": ["centered", "whitened"],
        "components": ["empirical_subspace", "outside_subspace", "integration_remainder"],
        "operating_points": list(spec.operating_points),
        "readout_positions": list(spec.readout_positions),
        "cumulative_readout_required": True,
        "spectrum_tail_cumulative_decoding_required": True,
        "tail_cumulative_effect_limit": spec.tail_cumulative_effect_limit,
        "alternative_scoring_and_decoding_required": True,
        "measurements": [],
    }
    stability = {
        "schema": "prompt_control_lab.stability_transfer.v1",
        "status": status_value,
        "reason": reason,
        "raw_record_count": raw_record_count,
        "behavior_endpoints": ["parseability", "conditional_correctness"],
        "prediction_gate": {
            "minimum_mae_reduction_percent": 10,
            "paired_interval_must_exceed_zero": True,
            "baselines": ["norm_only", "matched_rank_random_subspace"],
        },
        "bootstrap": "item_by_run_two_way_cluster",
        "measurements": [],
    }
    routing = {
        "schema": "prompt_control_lab.routing_factorial.v1",
        "status": status_value,
        "reason": reason,
        "raw_record_count": raw_record_count,
        "confirmatory_models": [
            "ibm-granite/granite-4.1-8b",
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        ],
        "confirmatory_tasks": ["ECQA", "MATH-500"],
        "arms": ["baseline", "direct_only", "propagated_only", "both"],
        "required_controls": ["identity", "no_op", "positive", "negative"],
        "causal_language_enabled": False,
        "architecture_specific_results_are_separate": True,
        "measurements": [],
    }
    main_evaluation = evaluate_main_claim(
        MainGateEvidence(tail_cumulative_effect_limit=spec.tail_cumulative_effect_limit)
    ).to_dict()
    evaluated_missing = cast(list[str], main_evaluation["missing_evidence"])
    missing_evidence = list(dict.fromkeys((*_MAIN_MISSING_EVIDENCE, *evaluated_missing)))
    claim = {
        "schema": "prompt_control_lab.claim_check.v1",
        "status": status_value,
        "reason": reason,
        "scientific_validation": False,
        "raw_record_count": raw_record_count,
        "missing_evidence": missing_evidence,
        "failed_gates": main_evaluation["failed_gates"],
        "passed_gates": main_evaluation["passed_gates"],
        "comparison_arms": [
            "continuous_prompt",
            "prefix_tuning",
            "per_layer_prompt",
            "representation_finetuning",
            "activation_steering",
        ],
        "protocol": protocol,
        "downgrade_rule": (
            "If held-out prediction or diagnosis-guided repair fails, describe PromptControlLab "
            "as a reproducible experimental tool rather than a scientifically validated method."
        ),
    }
    return {
        "theory_certificate": theory,
        "effect_decomposition": effect,
        "stability_transfer": stability,
        "routing_factorial": routing,
        "claim_check": claim,
    }


def _required_string(payload: JsonDict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _required_iso_date(payload: JsonDict, key: str) -> str:
    value = _required_string(payload, key)
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an ISO calendar date") from exc
    return value


def _required_float(payload: JsonDict, key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric")
    return float(value)


def _required_csv(payload: JsonDict, key: str) -> tuple[str, ...]:
    values = _optional_csv(payload, key)
    if not values:
        raise ValueError(f"{key} must contain at least one value")
    return values


def _optional_csv(payload: JsonDict, key: str) -> tuple[str, ...]:
    value = payload.get(key)
    if value is None:
        return ()
    if isinstance(value, list):
        parts = [str(item).strip() for item in value]
    elif isinstance(value, str):
        parts = [item.strip() for item in value.split(",")]
    else:
        raise ValueError(f"{key} must be a comma-separated string or YAML list")
    return tuple(part for part in parts if part)


def _require_exact_keys(
    value: Mapping[str, object],
    expected: set[str],
    location: str,
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{location} fields mismatch; missing={missing}, extra={extra}")


def _as_mapping(value: object, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{location} must be an object with string keys")
    return cast(Mapping[str, object], value)


def _required_mapping(parent: Mapping[str, object], key: str) -> Mapping[str, object]:
    return _as_mapping(parent.get(key), key)


def _required_mapping_list(parent: Mapping[str, object], key: str) -> list[object]:
    value = parent.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return cast(list[object], value)


def _required_mapping_string(parent: Mapping[str, object], key: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _required_mapping_csv(parent: Mapping[str, object], key: str) -> list[str]:
    value = parent.get(key)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        parts = [str(item).strip() for item in value]
    elif isinstance(value, str):
        parts = [item.strip() for item in value.split(",")]
    else:
        raise ValueError(f"{key} must be a list or comma-separated string")
    items = [item for item in parts if item]
    if not items:
        raise ValueError(f"{key} must be non-empty")
    return items


def _optional_mapping_string(parent: Mapping[str, object], key: str) -> str | None:
    value = parent.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string or null")
    return value.strip()


def _required_mapping_string_list(parent: Mapping[str, object], key: str) -> list[str]:
    values = _required_mapping_list(parent, key)
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError(f"{key} must contain only non-empty strings")
    return [cast(str, value).strip() for value in values]


def _required_mapping_int(parent: Mapping[str, object], key: str) -> int:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _required_mapping_bool(parent: Mapping[str, object], key: str) -> bool:
    value = parent.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false")
    return value


def _optional_mapping_bool(parent: Mapping[str, object], key: str) -> bool | None:
    value = parent.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true, false, or null")
    return value


def _required_mapping_float(parent: Mapping[str, object], key: str) -> float:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric")
    return float(value)


def _optional_mapping_float(parent: Mapping[str, object], key: str) -> float | None:
    value = parent.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric or null")
    return float(value)


def _optional_json_float(parent: JsonDict, key: str) -> float | None:
    value = parent.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric or null")
    return float(value)


def _required_mapping_float_list(parent: Mapping[str, object], key: str) -> list[float]:
    values = _required_mapping_list(parent, key)
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key} must contain only numbers")
        result.append(float(value))
    return result


def _require_close(actual: float | None, expected: float, field_name: str) -> None:
    if actual is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{field_name} differs from estimator measurements")


def _record_at(
    records: tuple[PromptControlRecord, ...],
    index: int,
) -> PromptControlRecord:
    if not 0 <= index < len(records):
        raise ValueError("record_index is outside semantic raw records")
    return records[index]
