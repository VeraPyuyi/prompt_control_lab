"""Frozen model roles and budgets for the 2026-08-26 prompt-control protocol."""

from __future__ import annotations

from dataclasses import dataclass

from promptcontrollab.files import JsonDict

_MAIN_TASKS = ("ECQA", "SciQ", "MMLU-Pro", "GPQA Diamond", "MATH-500")
_SENSITIVITY_TASKS = ("ECQA", "MMLU-Pro", "MATH-500")
_PREREGISTERED_SENSITIVITIES = (
    "operating_point_dependence",
    "multi_position_multi_token_readout",
    "spectrum_tail_cumulative_decoding",
    "alternative_scoring_and_decoding",
)
_COMPARISON_ARMS = (
    "continuous_prompt",
    "prefix_tuning",
    "per_layer_prompt",
    "representation_finetuning",
    "activation_steering",
)


@dataclass(frozen=True, slots=True)
class ModelProtocol:
    """One model's allowed role, white-box lane, and fixed experiment budget."""

    model_id: str
    display_name: str
    official_release: str
    released_date: str | None
    retrieved_date: str
    role: str
    architecture_lane: str
    routing_lane: str
    routing_factorial: bool
    tasks: tuple[str, ...]
    training_seeds: int
    primary_prompt_length: int | None
    sensitivity_prompt_length: int | None
    sensitivity_tasks: tuple[str, ...]
    dtype: str
    supported_diagnostics: tuple[str, ...]
    missing_diagnostics: tuple[str, ...]
    boundaries: tuple[str, ...]
    preregistered_sensitivities: tuple[str, ...]
    comparison_arms: tuple[str, ...]
    conclusion_scope: str

    def to_dict(self) -> JsonDict:
        """Return semantic protocol metadata suitable for paper export."""

        return {
            "official_model_id": self.model_id,
            "display_name": self.display_name,
            "official_release": self.official_release,
            "released_date": self.released_date,
            "retrieved_date": self.retrieved_date,
            "role": self.role,
            "architecture_lane": self.architecture_lane,
            "routing_lane": self.routing_lane,
            "routing_factorial": self.routing_factorial,
            "tasks": list(self.tasks),
            "training_seeds": self.training_seeds,
            "primary_prompt_length": self.primary_prompt_length,
            "sensitivity_prompt_length": self.sensitivity_prompt_length,
            "sensitivity_tasks": list(self.sensitivity_tasks),
            "dtype": self.dtype,
            "supported_diagnostics": list(self.supported_diagnostics),
            "missing_diagnostics": list(self.missing_diagnostics),
            "boundaries": list(self.boundaries),
            "preregistered_sensitivities": list(self.preregistered_sensitivities),
            "comparison_arms": list(self.comparison_arms),
            "conclusion_scope": self.conclusion_scope,
        }


def build_iclr26_model_panel(*, retrieved_date: str) -> tuple[ModelProtocol, ...]:
    """Build the frozen as-of-date panel without substituting unavailable models.

    Release dates deliberately remain null until an official dated release source
    is recorded.  Missing provenance is visible and cannot be converted into a
    supported certificate by this catalog.
    """

    common_supported = (
        "soft_prompt_gradients",
        "layerwise_hidden_states",
        "cf_ped",
        "parseability_and_conditional_correctness",
        "diagnosis_guided_repair",
    )
    common_boundaries = (
        "text_only",
        "single_position_gradient_primary_only",
        "comparison_arms_reported_separately",
    )
    return (
        ModelProtocol(
            model_id="ibm-granite/granite-4.1-8b",
            display_name="Granite-4.1-8B",
            official_release="Granite 4.1 8B",
            released_date="2026-04-29",
            retrieved_date=retrieved_date,
            role="main_confirmatory",
            architecture_lane="dense_transformer",
            routing_lane="direct_by_propagated_factorial",
            routing_factorial=True,
            tasks=_MAIN_TASKS,
            training_seeds=16,
            primary_prompt_length=8,
            sensitivity_prompt_length=16,
            sensitivity_tasks=_SENSITIVITY_TASKS,
            dtype="bfloat16",
            supported_diagnostics=(
                *common_supported,
                "attention_path_factorial",
                "identity_and_directional_controls",
            ),
            missing_diagnostics=("production_evidence",),
            boundaries=common_boundaries,
            preregistered_sensitivities=_PREREGISTERED_SENSITIVITIES,
            comparison_arms=_COMPARISON_ARMS,
            conclusion_scope="full_confirmatory_with_passed_controls_only",
        ),
        ModelProtocol(
            model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
            display_name="Ministral-3-8B-Instruct-2512-BF16",
            official_release="Ministral 3 8B Instruct 2512 BF16",
            released_date="2025-12-02",
            retrieved_date=retrieved_date,
            role="main_confirmatory",
            architecture_lane="dense_transformer",
            routing_lane="direct_by_propagated_factorial",
            routing_factorial=True,
            tasks=_MAIN_TASKS,
            training_seeds=16,
            primary_prompt_length=8,
            sensitivity_prompt_length=16,
            sensitivity_tasks=_SENSITIVITY_TASKS,
            dtype="bfloat16",
            supported_diagnostics=(
                *common_supported,
                "attention_path_factorial",
                "identity_and_directional_controls",
            ),
            missing_diagnostics=("production_evidence",),
            boundaries=(*common_boundaries, "bf16_weights_only"),
            preregistered_sensitivities=_PREREGISTERED_SENSITIVITIES,
            comparison_arms=_COMPARISON_ARMS,
            conclusion_scope="independent_confirmatory_replication_with_passed_controls_only",
        ),
        ModelProtocol(
            model_id="Qwen/Qwen3.5-9B",
            display_name="Qwen3.5-9B",
            official_release="Qwen3.5 9B",
            released_date="2026-02-27",
            retrieved_date=retrieved_date,
            role="main_extension",
            architecture_lane="hybrid_attention_deltanet",
            routing_lane="full_attention_and_deltanet_separate",
            routing_factorial=False,
            tasks=_MAIN_TASKS,
            training_seeds=16,
            primary_prompt_length=8,
            sensitivity_prompt_length=16,
            sensitivity_tasks=_SENSITIVITY_TASKS,
            dtype="bfloat16",
            supported_diagnostics=(*common_supported, "architecture_specific_state_intervention"),
            missing_diagnostics=(
                "unified_attention_routing_factorial",
                "production_evidence",
            ),
            boundaries=(
                *common_boundaries,
                "qwen_thinking_off_primary",
                "attention_and_deltanet_results_separate",
            ),
            preregistered_sensitivities=_PREREGISTERED_SENSITIVITIES,
            comparison_arms=_COMPARISON_ARMS,
            conclusion_scope="architecture_specific_extension_not_pooled_with_dense_routing",
        ),
        ModelProtocol(
            model_id="Qwen/Qwen3.8-27B",
            display_name="Qwen3.8-27B",
            official_release="Qwen3.8 27B",
            released_date="2026-08-05",
            retrieved_date=retrieved_date,
            role="scale_bridge",
            architecture_lane="hybrid_scale_bridge",
            routing_lane="not_in_confirmatory_routing",
            routing_factorial=False,
            tasks=("MMLU-Pro", "MATH-500"),
            training_seeds=6,
            primary_prompt_length=8,
            sensitivity_prompt_length=None,
            sensitivity_tasks=(),
            dtype="bfloat16",
            supported_diagnostics=("state_geometry", "readout_decomposition", "behavior_endpoint"),
            missing_diagnostics=(
                "routing_factorial",
                "diagnosis_guided_repair",
                "production_evidence",
            ),
            boundaries=(
                "scale_and_generation_bridge_only",
                "text_only",
                "qwen_thinking_off_primary",
            ),
            preregistered_sensitivities=_PREREGISTERED_SENSITIVITIES,
            comparison_arms=(),
            conclusion_scope="cross_scale_and_generation_transfer_only",
        ),
        ModelProtocol(
            model_id="microsoft/Phi-4-mini-flash-reasoning",
            display_name="Phi-4-mini-flash-reasoning",
            official_release="Phi 4 mini flash reasoning",
            # Official repository directory publication date; the model card
            # describes the release at month granularity as June 2025.
            released_date="2025-06-19",
            retrieved_date=retrieved_date,
            role="architecture_boundary",
            architecture_lane="shared_memory_state_space_hybrid",
            routing_lane="state_space_boundary_only",
            routing_factorial=False,
            tasks=("GPQA Diamond", "MATH-500"),
            training_seeds=8,
            primary_prompt_length=8,
            sensitivity_prompt_length=None,
            sensitivity_tasks=(),
            dtype="bfloat16",
            supported_diagnostics=("state_space_certificate", "failure_boundary"),
            missing_diagnostics=(
                "unified_attention_routing_factorial",
                "diagnosis_guided_repair",
                "production_evidence",
            ),
            boundaries=("tool_downgrade_expected", "not_in_pooled_routing", "text_only"),
            preregistered_sensitivities=_PREREGISTERED_SENSITIVITIES,
            comparison_arms=(),
            conclusion_scope="architecture_boundary_and_tool_downgrade_only",
        ),
        ModelProtocol(
            model_id="Qwen/Qwen3-8B",
            display_name="Qwen3-8B",
            official_release="Qwen3 8B",
            released_date="2025-04-29",
            retrieved_date=retrieved_date,
            role="historical_bridge",
            architecture_lane="historical_transformer",
            routing_lane="appendix_only",
            routing_factorial=False,
            tasks=(),
            training_seeds=0,
            primary_prompt_length=None,
            sensitivity_prompt_length=None,
            sensitivity_tasks=(),
            dtype="not_fixed_by_current_protocol",
            supported_diagnostics=("historical_continuity",),
            missing_diagnostics=("current_model_confirmation",),
            boundaries=("appendix_only", "not_current_evidence"),
            preregistered_sensitivities=(),
            comparison_arms=(),
            conclusion_scope="historical_bridge_only",
        ),
    )
