"""Fail-closed white-box adapters for the three prompt-control pilot models.

The module deliberately contains no generic model fallback.  Every accepted
model id, wrapper class, backbone path, layer collection, embedding table, and
language-model head is listed below.  Multimodal wrappers are entered through
their text backbones so a pure-text pilot cannot accidentally invoke a vision
encoder.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from promptcontrollab.optional import require_module

GRANITE_MODEL_ID = "ibm-granite/granite-4.1-8b"
MINISTRAL_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
QWEN_MODEL_ID = "Qwen/Qwen3.5-9B"
PILOT_TRANSFORMERS_VERSION = "5.15.1"

ReadoutKind = Literal["choice_log_odds", "gold_log_likelihood"]
PromptPlacement = Literal["prefix", "pre_answer", "split_4_4"]


@dataclass(frozen=True)
class ModelSpec:
    """One exact model registry record."""

    model_id: str
    family: Literal["granite", "ministral", "qwen3_5"]
    loader_class: str
    architectures: tuple[str, ...]


@dataclass(frozen=True)
class Capabilities:
    """Capabilities declared by an explicit adapter, never inferred silently."""

    soft_prompt_gradient: bool
    state_readout_gradients: bool
    named_layer_states: bool
    identity_and_noop_checks: bool
    intervention_paths: tuple[str, ...]
    state_semantics: Mapping[str, str]


@dataclass(frozen=True)
class SupervisedBatch:
    """One batch with exact prompt insertion and assistant-only supervision spans."""

    input_ids: Any
    attention_mask: Any
    labels: Any
    insert_index: int
    target_start: int
    target_end: int
    pre_answer_index: int


@dataclass(frozen=True)
class ReadoutSpec:
    """Definition of the differentiable scalar readout."""

    kind: ReadoutKind
    gold_token_id: int | None = None
    contrast_token_ids: tuple[int, ...] = ()

    @classmethod
    def choice_log_odds(
        cls,
        gold_token_id: int,
        contrast_token_ids: Sequence[int],
    ) -> ReadoutSpec:
        contrasts = tuple(int(value) for value in contrast_token_ids)
        if not contrasts:
            raise ValueError("choice log-odds needs at least one contrast token")
        if gold_token_id in contrasts:
            raise ValueError("gold token cannot also be a contrast token")
        return cls(
            kind="choice_log_odds",
            gold_token_id=int(gold_token_id),
            contrast_token_ids=contrasts,
        )

    @classmethod
    def gold_log_likelihood(cls) -> ReadoutSpec:
        return cls(kind="gold_log_likelihood")


@dataclass(frozen=True)
class Intervention:
    """An explicit residual-output intervention at one validated layer."""

    layer_index: int
    state_group: str
    vector: Any | None
    scale: float = 1.0


@dataclass(frozen=True)
class WhiteBoxResult:
    """A differentiable readout plus named white-box observations.

    ``loss`` is the mean assistant-token cross entropy, not a summed item NLL.
    ``logits`` contains only the assistant prediction positions named by the
    absolute sequence indices in ``logit_positions``; it is never a silent
    full-sequence tensor.
    """

    readout_value: float
    prompt_gradient: Any
    logits: Any
    logit_positions: tuple[int, ...]
    states: Mapping[str, Any]
    state_gradients: Mapping[str, Any]
    loss: float | None
    shifted_pre_answer_index: int


@dataclass(frozen=True)
class InterventionControls:
    """Controls over aligned assistant-prediction logits and scalar readouts."""

    identity_max_error: float
    noop_max_error: float
    positive_readout_delta: float
    negative_readout_delta: float


_MODEL_REGISTRY: Mapping[str, ModelSpec] = {
    GRANITE_MODEL_ID: ModelSpec(
        model_id=GRANITE_MODEL_ID,
        family="granite",
        loader_class="GraniteForCausalLM",
        architectures=("GraniteForCausalLM",),
    ),
    MINISTRAL_MODEL_ID: ModelSpec(
        model_id=MINISTRAL_MODEL_ID,
        family="ministral",
        loader_class="Mistral3ForConditionalGeneration",
        architectures=("Mistral3ForConditionalGeneration", "Ministral3ForCausalLM"),
    ),
    QWEN_MODEL_ID: ModelSpec(
        model_id=QWEN_MODEL_ID,
        family="qwen3_5",
        loader_class="Qwen3_5ForConditionalGeneration",
        architectures=("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"),
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Resolve one exact official model id or fail closed."""

    spec = _MODEL_REGISTRY.get(model_id)
    if spec is None:
        supported = ", ".join(_MODEL_REGISTRY)
        raise ValueError(f"unsupported model id {model_id!r}; expected one of: {supported}")
    return spec


def supported_model_ids() -> tuple[str, ...]:
    """Return the closed pilot model-id set."""

    return tuple(_MODEL_REGISTRY)


def model_slug(model_id: str) -> str:
    """Return the fixed filesystem-safe name for one registered Pilot model."""

    family = get_model_spec(model_id).family
    return {"granite": "granite", "ministral": "ministral", "qwen3_5": "qwen35"}[family]


def supervised_sequence_length(batch: SupervisedBatch) -> int:
    """Return the full token length consumed by one supervised adapter forward."""

    shape = getattr(batch.input_ids, "shape", None)
    if shape is None or len(shape) != 1:
        raise ValueError("supervised input_ids must be a one-dimensional sequence")
    length = int(shape[0])
    if length <= 0:
        raise ValueError("supervised sequence length must be positive")
    return length


class WhiteBoxAdapter:
    """Explicit text-only adapter over one recognized Hugging Face architecture."""

    def __init__(self, model_id: str, model: Any, tokenizer: Any) -> None:
        self.spec = get_model_spec(model_id)
        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.architecture = type(model).__name__
        if self.architecture not in self.spec.architectures:
            raise ValueError(
                f"unsupported architecture {self.architecture!r} for {self.model_id}; "
                f"expected one of {self.spec.architectures}"
            )
        declared_architectures = getattr(self.model.config, "architectures", None)
        if (
            not isinstance(declared_architectures, Sequence)
            or isinstance(declared_architectures, (str, bytes))
            or self.architecture not in declared_architectures
        ):
            raise ValueError(
                "model config.architectures must explicitly contain the recognized runtime class"
            )

        layout = _architecture_layout(self.architecture)
        self._backbone = _resolve_path(model, layout.backbone_path)
        self.backbone_architecture = type(self._backbone).__name__
        if self.backbone_architecture not in layout.backbone_architectures:
            raise ValueError(
                f"unsupported text backbone {self.backbone_architecture!r} for "
                f"{self.architecture}; expected one of {layout.backbone_architectures}"
            )
        resolved_layers = _resolve_path(model, layout.layers_path)
        if (
            isinstance(resolved_layers, (str, bytes))
            or not hasattr(resolved_layers, "__len__")
            or not hasattr(resolved_layers, "__getitem__")
        ):
            raise ValueError(f"{layout.layers_path} must be an indexed layer sequence")
        self.layer_handles = tuple(resolved_layers)
        if not self.layer_handles:
            raise ValueError(f"{layout.layers_path} cannot be empty")
        self.input_embeddings = _resolve_path(model, layout.embedding_path)
        if not hasattr(self.input_embeddings, "weight"):
            raise ValueError(f"{layout.embedding_path} must expose an embedding weight")
        self.lm_head = _resolve_path(model, layout.lm_head_path)
        if not callable(self.lm_head):
            raise ValueError(f"{layout.lm_head_path} must be callable")
        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        if not isinstance(self.lm_head, torch.nn.Linear):
            raise ValueError(
                f"{layout.lm_head_path} must be a pointwise torch.nn.Linear for compact "
                "readout projection"
            )
        self._logits_scaling = 1.0
        if self.spec.family == "granite":
            raw_scaling = getattr(self.model.config, "logits_scaling", None)
            if not isinstance(raw_scaling, (int, float)):
                raise ValueError("Granite config.logits_scaling must be explicitly numeric")
            self._logits_scaling = float(raw_scaling)
            if not math.isfinite(self._logits_scaling) or self._logits_scaling <= 0:
                raise ValueError("Granite config.logits_scaling must be finite and positive")

        self.state_groups = self._resolve_state_groups()
        self.capabilities = self._capabilities()
        self._freeze_model()

    def _freeze_model(self) -> None:
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None

    def _resolve_state_groups(self) -> tuple[str, ...]:
        if self.spec.family != "qwen3_5":
            return ("residual",) * len(self.layer_handles)
        config = self.model.config
        if self.architecture == "Qwen3_5ForConditionalGeneration":
            config = _resolve_path(config, "text_config")
        layer_types = getattr(config, "layer_types", None)
        if not isinstance(layer_types, Sequence) or isinstance(layer_types, (str, bytes)):
            raise ValueError("Qwen config.layer_types must be an explicit sequence")
        if len(layer_types) != len(self.layer_handles):
            raise ValueError(
                "Qwen config.layer_types length must equal the explicit layer collection"
            )
        mapping = {"full_attention": "full_attention", "linear_attention": "deltanet"}
        groups: list[str] = []
        for index, layer_type in enumerate(layer_types):
            group = mapping.get(str(layer_type))
            if group is None:
                raise ValueError(f"unsupported Qwen layer type at index {index}: {layer_type!r}")
            groups.append(group)
        return tuple(groups)

    def _capabilities(self) -> Capabilities:
        if self.spec.family == "qwen3_5":
            semantics = {
                "full_attention": "residual/module output of an explicit full-attention layer",
                "deltanet": (
                    "residual/module output of a linear-attention DeltaNet layer; "
                    "not recurrent internal state"
                ),
            }
            paths = ("full_attention", "deltanet")
        else:
            semantics = {"residual": "residual/module output of the named decoder layer"}
            paths = ("direct_path", "propagated_path")
        return Capabilities(
            soft_prompt_gradient=True,
            state_readout_gradients=True,
            named_layer_states=True,
            identity_and_noop_checks=True,
            intervention_paths=paths,
            state_semantics=semantics,
        )

    def encode_supervised(self, user_text: str, assistant_gold: str) -> SupervisedBatch:
        """Apply the official template and identify both content spans exactly."""

        if not user_text:
            raise ValueError("user text cannot be empty")
        if not assistant_gold:
            raise ValueError("assistant gold cannot be empty")
        messages = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_gold},
        ]
        rendered = self._render(messages, add_generation_prompt=False)
        input_ids, offsets = _tokenize_rendered(self.tokenizer, rendered)
        official_ids = self._template_ids(messages, add_generation_prompt=False)
        if input_ids != official_ids:
            raise ValueError(
                "tokenizing the rendered official chat template did not reproduce template ids"
            )
        user_chars = self._content_character_span(messages, role_index=0)
        target_chars = self._content_character_span(messages, role_index=1)
        insert_index, _ = _character_to_token_span(
            rendered,
            input_ids,
            offsets,
            user_chars,
            tokenizer=self.tokenizer,
        )
        target_start, target_end = _character_to_token_span(
            rendered,
            input_ids,
            offsets,
            target_chars,
            tokenizer=self.tokenizer,
        )
        if target_start <= insert_index:
            raise ValueError("assistant target must follow the user insertion boundary")
        if target_start == 0:
            raise ValueError("assistant target has no pre-answer token")

        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        ids_tensor = torch.tensor(input_ids, dtype=torch.long)
        attention = torch.ones_like(ids_tensor)
        labels = torch.full_like(ids_tensor, -100)
        labels[target_start:target_end] = ids_tensor[target_start:target_end]
        return SupervisedBatch(
            input_ids=ids_tensor,
            attention_mask=attention,
            labels=labels,
            insert_index=insert_index,
            target_start=target_start,
            target_end=target_end,
            pre_answer_index=target_start - 1,
        )

    def _render(self, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if self.spec.family == "qwen3_5":
            kwargs["enable_thinking"] = False
        rendered = self.tokenizer.apply_chat_template(messages, **kwargs)
        if not isinstance(rendered, str):
            raise ValueError("official chat template must return text when tokenize=False")
        return rendered

    def _template_ids(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
    ) -> list[int]:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
        }
        if self.spec.family == "qwen3_5":
            kwargs["enable_thinking"] = False
        raw = self.tokenizer.apply_chat_template(messages, **kwargs)
        return _as_token_ids(raw)

    def _content_character_span(
        self,
        messages: list[dict[str, str]],
        *,
        role_index: int,
    ) -> tuple[int, int]:
        # The markers intentionally share neither a leading nor trailing
        # character, so common-prefix/suffix discovery isolates the complete
        # content slot rather than a marker substring.
        marker_a = "ALPHA1937BOUNDARY"
        marker_b = "zeta2846markerQ"
        variants: list[str] = []
        for marker in (marker_a, marker_b):
            changed = [dict(message) for message in messages]
            changed[role_index]["content"] = marker
            variants.append(self._render(changed, add_generation_prompt=False))
        prefix_length = _common_prefix_length(variants[0], variants[1])
        suffix_length = _common_suffix_length(
            variants[0],
            variants[1],
            prefix_length=prefix_length,
        )
        suffix_a = len(variants[0]) - suffix_length if suffix_length else len(variants[0])
        suffix_b = len(variants[1]) - suffix_length if suffix_length else len(variants[1])
        if variants[0][prefix_length:suffix_a] != marker_a:
            raise ValueError("chat template did not preserve the first boundary marker exactly")
        if variants[1][prefix_length:suffix_b] != marker_b:
            raise ValueError("chat template did not preserve the second boundary marker exactly")
        prefix = variants[0][:prefix_length]
        suffix = variants[0][suffix_a:]
        content = messages[role_index]["content"]
        rendered = self._render(messages, add_generation_prompt=False)
        if rendered != prefix + content + suffix:
            raise ValueError("chat template content boundary is not a stable substitution point")
        return (len(prefix), len(prefix) + len(content))

    def initialize_soft_prompt(self, *, prompt_length: int, seed: int) -> Any:
        """Initialize FP32 prompt rows from distinct non-special vocabulary entries."""

        if prompt_length <= 0:
            raise ValueError("prompt length must be positive")
        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        vocab_size = int(self.input_embeddings.weight.shape[0])
        special = {int(value) for value in getattr(self.tokenizer, "all_special_ids", ())}
        candidates = [index for index in range(vocab_size) if index not in special]
        if len(candidates) < prompt_length:
            raise ValueError("not enough non-special vocabulary entries for prompt initialization")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        order = torch.randperm(len(candidates), generator=generator).tolist()
        selected = [candidates[index] for index in order[:prompt_length]]
        indices = torch.tensor(selected, device=self.input_embeddings.weight.device)
        rows = self.input_embeddings.weight.index_select(0, indices)
        return rows.detach().to(dtype=torch.float32).clone()

    def forward_soft_prompt(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        intervention: Intervention | Sequence[Intervention] | None = None,
        compute_prompt_gradient: bool = True,
        compute_state_gradients: bool = False,
        state_gradient_indices: Sequence[int] | None = None,
        prompt_placement: PromptPlacement = "prefix",
    ) -> WhiteBoxResult:
        """Run a pure-text ``inputs_embeds`` forward and return explicit white-box state."""

        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        if soft_prompt.ndim != 2:
            raise ValueError("soft prompt must have shape [prompt_length, hidden_size]")
        hidden_size = int(self.input_embeddings.weight.shape[1])
        if int(soft_prompt.shape[1]) != hidden_size:
            raise ValueError("soft prompt hidden size does not match the model embedding")
        if not torch.isfinite(soft_prompt).all():
            raise ValueError("soft prompt contains non-finite values")
        if intervention is None:
            raw_interventions: tuple[Intervention, ...] = ()
        elif isinstance(intervention, Intervention):
            raw_interventions = (intervention,)
        elif isinstance(intervention, Sequence):
            raw_interventions = tuple(intervention)
        else:
            raise ValueError("intervention must be one intervention or an ordered sequence")
        prepared_interventions = tuple(
            self._validate_intervention(item, hidden_size=hidden_size) for item in raw_interventions
        )
        layer_indices = [item.layer_index for item in prepared_interventions if item is not None]
        if len(layer_indices) != len(set(layer_indices)):
            raise ValueError("at most one intervention may target each layer")

        device = self.input_embeddings.weight.device
        input_ids = batch.input_ids.to(device=device)
        base_embeddings = self.input_embeddings(input_ids.unsqueeze(0)).detach()
        prompt_variable = soft_prompt.detach().to(device=device, dtype=torch.float32).clone()
        if state_gradient_indices is not None:
            if not compute_state_gradients:
                raise ValueError("state_gradient_indices requires compute_state_gradients=True")
            selected_state_indices = tuple(int(index) for index in state_gradient_indices)
            if len(set(selected_state_indices)) != len(selected_state_indices) or any(
                index < 0 or index >= len(self.layer_handles) for index in selected_state_indices
            ):
                raise ValueError("state gradient indices are invalid or duplicated")
        else:
            selected_state_indices = tuple(range(len(self.layer_handles)))
        prompt_variable.requires_grad_(compute_prompt_gradient or compute_state_gradients)
        model_dtype = base_embeddings.dtype
        prompt_for_model = prompt_variable.to(dtype=model_dtype).unsqueeze(0)
        insert = batch.insert_index
        inputs_embeds = _place_prompt_rows(
            torch,
            base_embeddings,
            prompt_for_model,
            insert_index=insert,
            target_start=batch.target_start,
            placement=prompt_placement,
        )
        prompt_length = int(prompt_for_model.shape[1])
        attention = batch.attention_mask.to(device=device).unsqueeze(0)
        prompt_attention = torch.ones(
            (1, prompt_length),
            dtype=attention.dtype,
            device=device,
        )
        attention = _place_prompt_rows(
            torch,
            attention,
            prompt_attention,
            insert_index=insert,
            target_start=batch.target_start,
            placement=prompt_placement,
        )
        labels = batch.labels.to(device=device).unsqueeze(0)
        prompt_labels = torch.full(
            (1, prompt_length),
            -100,
            dtype=labels.dtype,
            device=device,
        )
        labels = _place_prompt_rows(
            torch,
            labels,
            prompt_labels,
            insert_index=insert,
            target_start=batch.target_start,
            placement=prompt_placement,
        )

        handles: list[Any] = []
        for prepared_intervention in prepared_interventions:
            if prepared_intervention is not None:
                handles.append(
                    self.layer_handles[prepared_intervention.layer_index].register_forward_hook(
                        self._intervention_hook(prepared_intervention)
                    )
                )
        try:
            outputs = self._backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        finally:
            for handle in reversed(handles):
                handle.remove()

        hidden_states = getattr(outputs, "hidden_states", None)
        if not isinstance(hidden_states, (tuple, list)):
            raise ValueError("text backbone did not return hidden_states")
        if len(hidden_states) != len(self.layer_handles) + 1:
            raise ValueError(
                "hidden_states must contain the embedding state plus one state per named layer"
            )
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if last_hidden is None:
            last_hidden = hidden_states[-1]
        shifted_target_start = batch.target_start + prompt_length
        shifted_target_end = batch.target_end + prompt_length
        shifted_pre_answer = shifted_target_start - 1
        logit_positions = tuple(range(shifted_pre_answer, shifted_target_end - 1))
        if not logit_positions:
            raise ValueError("assistant supervision produced no prediction positions")
        if logit_positions[-1] >= int(last_hidden.shape[1]):
            raise ValueError("assistant prediction position exceeds the returned hidden sequence")
        prediction_indices = torch.tensor(
            logit_positions,
            dtype=torch.long,
            device=last_hidden.device,
        )
        readout_hidden = last_hidden.index_select(1, prediction_indices)
        logits = self.lm_head(readout_hidden) / self._logits_scaling
        if not torch.isfinite(logits).all():
            raise ValueError("model returned non-finite logits")

        scalar = _scalar_readout(
            torch,
            logits,
            labels,
            readout,
            logit_positions=logit_positions,
            target_start=shifted_target_start,
            target_end=shifted_target_end,
            pre_answer_index=shifted_pre_answer,
        )
        if not torch.isfinite(scalar):
            raise ValueError("scalar readout is non-finite")
        states_with_graph = {
            self._state_name(index): hidden_states[index + 1]
            for index in range(len(self.layer_handles))
        }
        requested: list[Any] = []
        if compute_prompt_gradient:
            requested.append(prompt_variable)
        requested_state_names = tuple(self._state_name(index) for index in selected_state_indices)
        if compute_state_gradients:
            requested.extend(states_with_graph[name] for name in requested_state_names)
        computed = (
            torch.autograd.grad(
                scalar,
                requested,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
            if requested
            else ()
        )
        cursor = 0
        if compute_prompt_gradient:
            gradient = computed[cursor]
            cursor += 1
            if not torch.isfinite(gradient).all():
                raise ValueError("soft-prompt gradient is non-finite")
        else:
            gradient = torch.zeros_like(prompt_variable)
        state_gradients: dict[str, Any] = {}
        if compute_state_gradients:
            for name in requested_state_names:
                state_gradient = computed[cursor]
                cursor += 1
                if not torch.isfinite(state_gradient).all():
                    raise ValueError("state-readout gradient is non-finite")
                state_gradients[name] = state_gradient.detach()

        states = {
            self._state_name(index): hidden_states[index + 1].detach()
            for index in range(len(self.layer_handles))
        }
        loss_value = _supervised_loss(
            torch,
            logits,
            labels,
            logit_positions=logit_positions,
            target_start=shifted_target_start,
            target_end=shifted_target_end,
        )
        return WhiteBoxResult(
            readout_value=float(scalar.detach().cpu().item()),
            prompt_gradient=gradient.detach(),
            logits=logits.detach(),
            logit_positions=logit_positions,
            states=states,
            state_gradients=state_gradients,
            loss=loss_value,
            shifted_pre_answer_index=shifted_pre_answer,
        )

    def _state_name(self, index: int) -> str:
        group = self.state_groups[index]
        if group == "residual":
            return f"layer.{index:03d}.residual_output"
        return f"layer.{index:03d}.{group}_residual_output"

    def greedy_answer(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        max_new_tokens: int,
        *,
        prompt_placement: PromptPlacement = "prefix",
    ) -> str:
        """Greedily decode from the pre-answer prefix using the text backbone only."""

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        device = self.input_embeddings.weight.device
        prefix_ids = batch.input_ids[: batch.target_start].to(device=device)
        base = self.input_embeddings(prefix_ids.unsqueeze(0)).detach()
        prompt = soft_prompt.detach().to(device=device, dtype=torch.float32)
        if prompt.ndim != 2 or int(prompt.shape[1]) != int(base.shape[2]):
            raise ValueError("soft prompt shape does not match greedy decoder hidden size")
        prompt_for_model = prompt.to(dtype=base.dtype).unsqueeze(0)
        insert = batch.insert_index
        embeddings = _place_prompt_rows(
            torch,
            base,
            prompt_for_model,
            insert_index=insert,
            target_start=batch.target_start,
            placement=prompt_placement,
        )
        generated: list[int] = []
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = {raw_eos}
        elif isinstance(raw_eos, Sequence) and not isinstance(raw_eos, (str, bytes)):
            eos_ids = {int(value) for value in raw_eos}
        else:
            eos_ids = set()
        attention = torch.ones(
            embeddings.shape[:2],
            dtype=torch.long,
            device=device,
        )
        past_key_values: Any | None = None
        next_token: Any | None = None
        with torch.no_grad():
            for step in range(int(max_new_tokens)):
                forward_kwargs: dict[str, Any] = {
                    "attention_mask": attention,
                    "output_hidden_states": False,
                    "use_cache": True,
                    "return_dict": True,
                }
                if step == 0:
                    forward_kwargs["inputs_embeds"] = embeddings
                    submitted_length = int(embeddings.shape[1])
                else:
                    if past_key_values is None or next_token is None:
                        raise ValueError("incremental KV cache state was lost during decoding")
                    forward_kwargs["input_ids"] = next_token
                    forward_kwargs["past_key_values"] = past_key_values
                    submitted_length = 1
                outputs = self._backbone(**forward_kwargs)
                hidden = getattr(outputs, "last_hidden_state", None)
                if hidden is None:
                    raise ValueError("text backbone did not return last_hidden_state for decoding")
                if int(hidden.shape[1]) != submitted_length:
                    raise ValueError(
                        "text backbone did not preserve incremental decoding sequence length"
                    )
                past_key_values = getattr(outputs, "past_key_values", None)
                _validate_incremental_cache(
                    past_key_values,
                    expected_length=int(attention.shape[1]),
                )
                logits = self.lm_head(hidden[:, -1]) / self._logits_scaling
                if not torch.isfinite(logits).all():
                    raise ValueError("greedy decoder returned non-finite logits")
                token_id = int(logits.argmax(dim=-1).item())
                generated.append(token_id)
                if token_id in eos_ids:
                    break
                next_token = torch.tensor([[token_id]], dtype=torch.long, device=device)
                attention = torch.cat(
                    [
                        attention,
                        torch.ones((1, 1), dtype=attention.dtype, device=device),
                    ],
                    dim=1,
                )
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
        if not isinstance(decoded, str):
            raise ValueError("tokenizer.decode must return text")
        return decoded

    def _validate_intervention(
        self,
        intervention: Intervention | None,
        *,
        hidden_size: int,
    ) -> Intervention | None:
        if intervention is None:
            return None
        if not 0 <= intervention.layer_index < len(self.layer_handles):
            raise ValueError("intervention layer index is out of range")
        expected_group = self.state_groups[intervention.layer_index]
        if intervention.state_group != expected_group:
            raise ValueError(
                f"intervention state group {intervention.state_group!r} does not match "
                f"layer group {expected_group!r}"
            )
        if not math.isfinite(intervention.scale):
            raise ValueError("intervention scale must be finite")
        vector = intervention.vector
        if vector is not None and (
            getattr(vector, "ndim", None) != 1 or int(vector.shape[0]) != hidden_size
        ):
            raise ValueError("intervention vector hidden size does not match the model")
        return intervention

    @staticmethod
    def _intervention_hook(intervention: Intervention) -> Any:
        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if intervention.vector is None:
                return output
            if isinstance(output, tuple):
                changed = _add_intervention(output[0], intervention)
                return (changed, *output[1:])
            return _add_intervention(output, intervention)

        return hook

    def check_intervention_controls(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        state_group: str,
        layer_index: int,
    ) -> InterventionControls:
        """Compare baseline, identity, zero-scale, and positive residual controls."""

        torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
        baseline = self.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            compute_prompt_gradient=False,
            compute_state_gradients=True,
            state_gradient_indices=(layer_index,),
        )
        identity = self.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(layer_index, state_group, None, 1.0),
            compute_prompt_gradient=False,
        )
        state_name = self._state_name(layer_index)
        state_gradient = baseline.state_gradients.get(state_name)
        if state_gradient is None or getattr(state_gradient, "ndim", 0) < 1:
            raise ValueError("readout-aligned intervention direction is unavailable")
        reduction_dims = tuple(range(int(state_gradient.ndim) - 1))
        vector = state_gradient.float()
        if reduction_dims:
            vector = vector.sum(dim=reduction_dims)
        norm = vector.norm()
        if not torch.isfinite(norm) or float(norm.item()) <= 0.0:
            raise ValueError("readout-aligned intervention direction is degenerate")
        vector = (vector / norm).to(
            device=self.input_embeddings.weight.device,
            dtype=self.input_embeddings.weight.dtype,
        )
        noop = self.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(layer_index, state_group, vector, 0.0),
            compute_prompt_gradient=False,
        )
        positive = self.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(layer_index, state_group, vector, 1.0),
            compute_prompt_gradient=False,
        )
        negative = self.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(layer_index, state_group, vector, -1.0),
            compute_prompt_gradient=False,
        )
        return InterventionControls(
            identity_max_error=float((baseline.logits - identity.logits).abs().max().item()),
            noop_max_error=float((baseline.logits - noop.logits).abs().max().item()),
            positive_readout_delta=positive.readout_value - baseline.readout_value,
            negative_readout_delta=negative.readout_value - baseline.readout_value,
        )


def _place_prompt_rows(
    torch: Any,
    base: Any,
    prompt: Any,
    *,
    insert_index: int,
    target_start: int,
    placement: PromptPlacement,
) -> Any:
    """Insert all eight repair rows at the frozen protocol positions."""

    if placement not in {"prefix", "pre_answer", "split_4_4"}:
        raise ValueError("prompt placement is outside the frozen repair protocol")
    if base.ndim != 2 and base.ndim != 3:
        raise ValueError("prompt placement expects a batched sequence tensor")
    if prompt.ndim != base.ndim or int(prompt.shape[0]) != int(base.shape[0]):
        raise ValueError("prompt placement batch dimensions do not align")
    if not 0 <= insert_index < target_start <= int(base.shape[1]):
        raise ValueError("prompt placement boundaries are invalid")
    pieces: tuple[Any, ...]
    if placement == "prefix":
        pieces = (base[:, :insert_index], prompt, base[:, insert_index:])
    elif placement == "pre_answer":
        pieces = (base[:, :target_start], prompt, base[:, target_start:])
    else:
        if int(prompt.shape[1]) != 8:
            raise ValueError("split repair placement requires exactly eight prompt rows")
        pieces = (
            base[:, :insert_index],
            prompt[:, :4],
            base[:, insert_index:target_start],
            prompt[:, 4:],
            base[:, target_start:],
        )
    return torch.cat(pieces, dim=1)


@dataclass(frozen=True)
class _ArchitectureLayout:
    backbone_path: str
    backbone_architectures: tuple[str, ...]
    layers_path: str
    embedding_path: str
    lm_head_path: str


_ARCHITECTURE_LAYOUTS: Mapping[str, _ArchitectureLayout] = {
    "GraniteForCausalLM": _ArchitectureLayout(
        backbone_path="model",
        backbone_architectures=("GraniteModel",),
        layers_path="model.layers",
        embedding_path="model.embed_tokens",
        lm_head_path="lm_head",
    ),
    "Ministral3ForCausalLM": _ArchitectureLayout(
        backbone_path="model",
        backbone_architectures=("Ministral3Model",),
        layers_path="model.layers",
        embedding_path="model.embed_tokens",
        lm_head_path="lm_head",
    ),
    "Mistral3ForConditionalGeneration": _ArchitectureLayout(
        backbone_path="model.language_model",
        backbone_architectures=("MistralModel", "Ministral3Model"),
        layers_path="model.language_model.layers",
        embedding_path="model.language_model.embed_tokens",
        lm_head_path="lm_head",
    ),
    "Qwen3_5ForCausalLM": _ArchitectureLayout(
        backbone_path="model",
        backbone_architectures=("Qwen3_5TextModel",),
        layers_path="model.layers",
        embedding_path="model.embed_tokens",
        lm_head_path="lm_head",
    ),
    "Qwen3_5ForConditionalGeneration": _ArchitectureLayout(
        backbone_path="model.language_model",
        backbone_architectures=("Qwen3_5TextModel",),
        layers_path="model.language_model.layers",
        embedding_path="model.language_model.embed_tokens",
        lm_head_path="lm_head",
    ),
}


def _architecture_layout(architecture: str) -> _ArchitectureLayout:
    layout = _ARCHITECTURE_LAYOUTS.get(architecture)
    if layout is None:
        raise ValueError(f"unsupported architecture {architecture!r}")
    return layout


def create_whitebox_adapter(model_id: str, model: Any, tokenizer: Any) -> WhiteBoxAdapter:
    """Create an adapter after exact id, class, and structural validation."""

    return WhiteBoxAdapter(model_id, model, tokenizer)


def pad_supervised_batch(
    batch: SupervisedBatch,
    *,
    total_length: int,
    pad_token_id: int,
) -> SupervisedBatch:
    """Right-pad one encoded sample while keeping every padding label masked."""

    torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
    current_length = int(batch.input_ids.shape[0])
    if total_length < current_length:
        raise ValueError("padded total length cannot be shorter than the encoded sample")
    if pad_token_id < 0:
        raise ValueError("pad token id must be non-negative")
    padding = total_length - current_length
    if padding == 0:
        return batch
    pad_ids = torch.full(
        (padding,),
        int(pad_token_id),
        dtype=batch.input_ids.dtype,
        device=batch.input_ids.device,
    )
    pad_attention = torch.zeros(
        (padding,),
        dtype=batch.attention_mask.dtype,
        device=batch.attention_mask.device,
    )
    pad_labels = torch.full(
        (padding,),
        -100,
        dtype=batch.labels.dtype,
        device=batch.labels.device,
    )
    return SupervisedBatch(
        input_ids=torch.cat([batch.input_ids, pad_ids]),
        attention_mask=torch.cat([batch.attention_mask, pad_attention]),
        labels=torch.cat([batch.labels, pad_labels]),
        insert_index=batch.insert_index,
        target_start=batch.target_start,
        target_end=batch.target_end,
        pre_answer_index=batch.pre_answer_index,
    )


def loader_kwargs(
    *,
    transformers_version: str,
    torch_module: Any,
    dtype: str,
    local_files_only: bool,
) -> dict[str, Any]:
    """Build the dependency-pinned, BF16, unquantized model loader arguments."""

    if transformers_version != PILOT_TRANSFORMERS_VERSION:
        raise ValueError(
            f"white-box Pilot requires Transformers {PILOT_TRANSFORMERS_VERSION}; "
            f"found {transformers_version}"
        )
    if dtype != "bfloat16":
        raise ValueError("white-box Pilot requires BF16 model weights")
    return {
        "dtype": torch_module.bfloat16,
        "local_files_only": bool(local_files_only),
        "trust_remote_code": False,
    }


def load_whitebox_adapter(
    model_id: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    local_files_only: bool = False,
    quantization: str | None = None,
) -> WhiteBoxAdapter:
    """Load one explicit model class without AutoModel or quantization fallback."""

    if quantization is not None:
        raise ValueError("white-box Pilot forbids quantization")
    spec = get_model_spec(model_id)
    torch = require_module("torch", feature="prompt-control white-box pilot", extra="pilot")
    transformers = require_module(
        "transformers",
        feature="prompt-control white-box pilot",
        extra="pilot",
    )
    kwargs = loader_kwargs(
        transformers_version=str(transformers.__version__),
        torch_module=torch,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    model_class = getattr(transformers, spec.loader_class, None)
    if model_class is None:
        raise ValueError(
            f"Transformers {PILOT_TRANSFORMERS_VERSION} does not expose "
            f"the required class {spec.loader_class}"
        )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    model = model_class.from_pretrained(model_id, **kwargs)
    if device is not None:
        model.to(device)
    return create_whitebox_adapter(model_id, model, tokenizer)


def render_user_prompt(tokenizer: Any, model_id: str, prompt: str) -> str:
    """Render one user prompt with the official model template and no answer."""

    spec = get_model_spec(model_id)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if spec.family == "qwen3_5":
        kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        **kwargs,
    )
    if not isinstance(rendered, str):
        raise ValueError("official chat template did not render text")
    return rendered


def render_supervised_prompt(
    tokenizer: Any,
    model_id: str,
    prompt: str,
    gold: str,
) -> str:
    """Render user plus assistant gold under the official model template."""

    spec = get_model_spec(model_id)
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if spec.family == "qwen3_5":
        kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": gold},
        ],
        **kwargs,
    )
    if not isinstance(rendered, str):
        raise ValueError("official chat template did not render text")
    return rendered


def _resolve_path(root: Any, path: str) -> Any:
    current = root
    traversed: list[str] = []
    for name in path.split("."):
        traversed.append(name)
        if not hasattr(current, name):
            raise ValueError(f"required model path {'.'.join(traversed)} is missing")
        current = getattr(current, name)
    return current


def _as_token_ids(raw: Any) -> list[int]:
    if isinstance(raw, Mapping):
        if "input_ids" not in raw:
            raise ValueError("tokenizer mapping must contain input_ids")
        raw = raw["input_ids"]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("chat template tokenize=True must return integer token ids")
    if any(isinstance(value, (list, tuple)) for value in raw):
        raise ValueError("chat template must encode one one-dimensional sequence")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in raw):
        raise ValueError("chat template tokenize=True must return integer token ids")
    return [int(value) for value in raw]


def _tokenize_rendered(tokenizer: Any, rendered: str) -> tuple[list[int], list[Any] | None]:
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise ValueError("tokenizer must return input_ids for rendered chat text")
    ids = _as_token_ids(encoded["input_ids"])
    raw_offsets = encoded.get("offset_mapping")
    if raw_offsets is None:
        return ids, None
    if hasattr(raw_offsets, "tolist"):
        raw_offsets = raw_offsets.tolist()
    if isinstance(raw_offsets, list) and raw_offsets and isinstance(raw_offsets[0], list):
        first = raw_offsets[0]
        if first and isinstance(first[0], (list, tuple)):
            if len(raw_offsets) != 1:
                raise ValueError("offset mapping must describe one sequence")
            raw_offsets = first
    if not isinstance(raw_offsets, list) or len(raw_offsets) != len(ids):
        raise ValueError("offset mapping must align one-to-one with token ids")
    return ids, raw_offsets


def _character_to_token_span(
    rendered: str,
    input_ids: list[int],
    offsets: list[Any] | None,
    character_span: tuple[int, int],
    *,
    tokenizer: Any,
) -> tuple[int, int]:
    start_char, end_char = character_span
    if offsets is not None:
        normalized: list[tuple[int, int]] = []
        for offset in offsets:
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                raise ValueError("token offset must be a start/end pair")
            normalized.append((int(offset[0]), int(offset[1])))
        starts = [index for index, value in enumerate(normalized) if value[0] == start_char]
        ends = [index + 1 for index, value in enumerate(normalized) if value[1] == end_char]
        if not starts or not ends or starts[0] >= ends[-1]:
            raise ValueError("content character boundary is not an exact token boundary")
        start, end = starts[0], ends[-1]
        if any(
            token_start < start_char < token_end or token_start < end_char < token_end
            for token_start, token_end in normalized
        ):
            raise ValueError("content boundary cuts through a tokenizer token")
        return start, end

    prefix_ids = _as_token_ids(
        tokenizer(rendered[:start_char], add_special_tokens=False)["input_ids"]
    )
    through_ids = _as_token_ids(
        tokenizer(rendered[:end_char], add_special_tokens=False)["input_ids"]
    )
    if input_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("token-prefix fallback could not prove the insertion boundary")
    if input_ids[: len(through_ids)] != through_ids:
        raise ValueError("token-prefix fallback could not prove the target boundary")
    return len(prefix_ids), len(through_ids)


def _common_prefix_length(left: str, right: str) -> int:
    length = 0
    for left_char, right_char in zip(left, right, strict=False):
        if left_char != right_char:
            break
        length += 1
    return length


def _common_suffix_length(left: str, right: str, *, prefix_length: int) -> int:
    maximum = min(len(left), len(right)) - prefix_length
    length = 0
    while length < maximum and left[-(length + 1)] == right[-(length + 1)]:
        length += 1
    return length


def _add_intervention(output: Any, intervention: Intervention) -> Any:
    if intervention.vector is None:
        return output
    vector = intervention.vector.to(device=output.device, dtype=output.dtype)
    return output + vector * intervention.scale


def _scalar_readout(
    torch: Any,
    logits: Any,
    labels: Any,
    readout: ReadoutSpec,
    *,
    logit_positions: tuple[int, ...],
    target_start: int,
    target_end: int,
    pre_answer_index: int,
) -> Any:
    expected_positions = tuple(range(target_start - 1, target_end - 1))
    if logit_positions != expected_positions:
        raise ValueError("compact logits do not align with assistant prediction positions")
    if readout.kind == "choice_log_odds":
        if readout.gold_token_id is None:
            raise ValueError("choice log-odds readout is missing the gold token id")
        try:
            local_pre_answer = logit_positions.index(pre_answer_index)
        except ValueError as error:
            raise ValueError("compact logits omit the pre-answer prediction position") from error
        scores = logits[0, local_pre_answer]
        contrasts = torch.tensor(
            readout.contrast_token_ids,
            dtype=torch.long,
            device=scores.device,
        )
        return scores[readout.gold_token_id] - torch.logsumexp(
            scores.index_select(0, contrasts),
            dim=0,
        )
    if readout.kind == "gold_log_likelihood":
        target_tokens = labels[0, target_start:target_end]
        if target_tokens.numel() == 0 or (target_tokens < 0).any():
            raise ValueError("gold log-likelihood readout requires labeled assistant tokens")
        log_probs = torch.log_softmax(logits[0], dim=-1)
        return log_probs.gather(1, target_tokens.unsqueeze(1)).mean()
    raise ValueError(f"unsupported readout kind: {readout.kind}")


def _supervised_loss(
    torch: Any,
    logits: Any,
    labels: Any,
    *,
    logit_positions: tuple[int, ...],
    target_start: int,
    target_end: int,
) -> float | None:
    expected_positions = tuple(range(target_start - 1, target_end - 1))
    if logit_positions != expected_positions:
        raise ValueError("compact logits do not align with supervised loss positions")
    target_tokens = labels[:, target_start:target_end].contiguous()
    if target_tokens.numel() == 0:
        return None
    if (target_tokens < 0).any():
        raise ValueError("supervised loss positions contain ignored labels")
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_tokens.reshape(-1),
    )
    return float(loss.detach().cpu().item())


def _validate_incremental_cache(cache: Any, *, expected_length: int) -> None:
    if cache is None:
        raise ValueError("text backbone did not return an incremental KV cache")
    get_seq_length = getattr(cache, "get_seq_length", None)
    if not callable(get_seq_length):
        raise ValueError("incremental KV cache does not expose get_seq_length()")
    try:
        actual_length = int(get_seq_length())
    except (TypeError, ValueError) as error:
        raise ValueError("incremental KV cache returned an invalid sequence length") from error
    if actual_length != expected_length:
        raise ValueError(
            "incremental KV cache length does not match the submitted text sequence: "
            f"expected {expected_length}, found {actual_length}"
        )
