from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    Intervention,
    ReadoutSpec,
    _as_token_ids,
    create_whitebox_adapter,
    get_model_spec,
    loader_kwargs,
    model_slug,
    pad_supervised_batch,
    supervised_sequence_length,
)

torch = pytest.importorskip("torch")


class FakeTokenizer:
    """Character tokenizer with a transparent official-template stand-in."""

    all_special_ids: ClassVar[list[int]] = [0, 1, 2, 3]
    vocab_size = 257
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        **_: Any,
    ) -> Any:
        if enable_thinking is True:
            raise AssertionError("thinking must be disabled in the Qwen pilot")
        rendered = "<B>"
        for message in messages:
            if message["role"] == "user":
                rendered += "<U>" + message["content"] + "</U>"
            elif message["role"] == "assistant":
                rendered += "<A>" + message["content"] + "</A>"
            else:
                raise AssertionError("unexpected role")
        if add_generation_prompt:
            rendered += "<A>"
        return self(rendered, add_special_tokens=False)["input_ids"] if tokenize else rendered

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids = [4 + (ord(char) % 253) for char in text]
        result: dict[str, Any] = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def get_vocab(self) -> dict[str, int]:
        return {f"t{index}": index for index in range(self.vocab_size)}

    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(str(value) for value in ids)


class FakeBatchEncoding(dict[str, Any]):
    """Minimal stand-in for the mapping returned by Transformers 5 chat templates."""


class MappingTemplateTokenizer(FakeTokenizer):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        rendered_or_ids = super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **kwargs,
        )
        if not tokenize:
            return rendered_or_ids
        return FakeBatchEncoding(
            input_ids=rendered_or_ids,
            attention_mask=[1] * len(rendered_or_ids),
        )


class FakeLayer(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(hidden_size))

    def forward(self, hidden: Any, **_: Any) -> Any:
        positions = torch.arange(
            1,
            hidden.shape[1] + 1,
            dtype=hidden.dtype,
            device=hidden.device,
        ).view(1, -1, 1)
        causal_mean = hidden.cumsum(dim=1) / positions
        return torch.tanh(self.linear(hidden + 0.2 * causal_mean) + 0.05)


class FakeCache:
    def __init__(self, length: int = 0) -> None:
        self.length = length
        self.input_history: Any | None = None

    def get_seq_length(self) -> int:
        return self.length


class FakeBackbone(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, *, layers: int = 4, hidden_size: int = 6) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(257, hidden_size)
        self.layers = torch.nn.ModuleList([FakeLayer(hidden_size) for _ in range(layers)])
        self.forward_calls: list[dict[str, Any]] = []
        self.last_inputs_embeds: Any | None = None
        self.cache_enabled = True

    def forward(
        self,
        *,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        attention_mask: Any,
        output_hidden_states: bool,
        use_cache: bool,
        return_dict: bool,
        past_key_values: FakeCache | None = None,
    ) -> Any:
        assert return_dict is True
        assert (input_ids is None) != (inputs_embeds is None)
        input_kind = "input_ids" if input_ids is not None else "inputs_embeds"
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        elif past_key_values is None:
            self.last_inputs_embeds = inputs_embeds.detach().clone()
        previous_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        sequence_length = int(inputs_embeds.shape[1])
        expected_attention_length = previous_length + sequence_length
        assert int(attention_mask.shape[1]) == expected_attention_length
        self.forward_calls.append(
            {
                "input_kind": input_kind,
                "input_length": sequence_length,
                "attention_length": int(attention_mask.shape[1]),
                "past_length": previous_length,
                "output_hidden_states": output_hidden_states,
                "use_cache": use_cache,
            }
        )
        computation_inputs = inputs_embeds
        if past_key_values is not None and past_key_values.input_history is not None:
            computation_inputs = torch.cat(
                [past_key_values.input_history, inputs_embeds],
                dim=1,
            )
        states = [computation_inputs]
        hidden = computation_inputs
        for layer in self.layers:
            hidden = layer(hidden)
            states.append(hidden)
        returned_hidden = hidden[:, -sequence_length:]
        returned_states = (
            tuple(state[:, -sequence_length:] for state in states) if use_cache else tuple(states)
        )
        cache = past_key_values
        if use_cache and self.cache_enabled:
            if cache is None:
                cache = FakeCache()
            cache.input_history = computation_inputs.detach()
            cache.length = int(computation_inputs.shape[1])
        else:
            cache = None
        return SimpleNamespace(
            last_hidden_state=returned_hidden,
            hidden_states=returned_states if output_hidden_states else None,
            past_key_values=cache,
        )


class GraniteModel(FakeBackbone):
    pass


class MistralModel(FakeBackbone):
    pass


class Ministral3Model(FakeBackbone):
    pass


class Qwen3_5TextModel(FakeBackbone):  # noqa: N801 - exact upstream class name
    pass


class RecordingLMHead(torch.nn.Linear):  # type: ignore[name-defined,misc]
    def __init__(self, hidden_size: int = 6, vocab_size: int = 257) -> None:
        super().__init__(hidden_size, vocab_size, bias=False)
        self.forward_shapes: list[tuple[int, ...]] = []

    def forward(self, hidden: Any) -> Any:
        self.forward_shapes.append(tuple(int(value) for value in hidden.shape))
        return super().forward(hidden)


class GraniteForCausalLM(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, *, logits_scaling: float = 1.0) -> None:
        super().__init__()
        self.model = GraniteModel()
        self.lm_head = RecordingLMHead()
        self.config = SimpleNamespace(
            architectures=[type(self).__name__],
            logits_scaling=logits_scaling,
        )


class Ministral3ForCausalLM(GraniteForCausalLM):
    def __init__(self) -> None:
        super().__init__()
        self.model = Ministral3Model()


class Mistral3ForConditionalGeneration(
    torch.nn.Module  # type: ignore[name-defined,misc]
):
    def __init__(self, language_model_type: type[FakeBackbone] = Ministral3Model) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = language_model_type()
        self.lm_head = RecordingLMHead()
        self.config = SimpleNamespace(architectures=[type(self).__name__])

    def forward(self, *_: Any, **__: Any) -> Any:  # pragma: no cover - must never run
        raise AssertionError("the multimodal outer model must not be invoked for text-only pilot")


class Qwen3_5ForCausalLM(GraniteForCausalLM):  # noqa: N801 - exact upstream class name
    def __init__(self) -> None:
        super().__init__()
        layer_types = ["linear_attention"] * 3 + ["full_attention"]
        self.model = Qwen3_5TextModel(layers=32)
        self.config = SimpleNamespace(
            architectures=[type(self).__name__],
            layer_types=layer_types * 8,
        )


class Qwen3_5ForConditionalGeneration(  # noqa: N801 - exact upstream class name
    torch.nn.Module  # type: ignore[name-defined,misc]
):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = Qwen3_5TextModel(layers=32)
        layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 8
        self.config = SimpleNamespace(
            architectures=[type(self).__name__],
            text_config=SimpleNamespace(layer_types=layer_types),
        )
        self.lm_head = RecordingLMHead()

    def forward(self, *_: Any, **__: Any) -> Any:  # pragma: no cover - must never run
        raise AssertionError("vision path invoked")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_id", "model_type"),
    [
        (GRANITE_MODEL_ID, GraniteForCausalLM),
        (MINISTRAL_MODEL_ID, Ministral3ForCausalLM),
        (MINISTRAL_MODEL_ID, Mistral3ForConditionalGeneration),
        (QWEN_MODEL_ID, Qwen3_5ForCausalLM),
        (QWEN_MODEL_ID, Qwen3_5ForConditionalGeneration),
    ],
)
def test_explicit_model_structures_are_accepted(model_id: str, model_type: type[Any]) -> None:
    adapter = create_whitebox_adapter(model_id, model_type(), FakeTokenizer())

    assert len(adapter.layer_handles) in {4, 32}
    assert adapter.input_embeddings.weight.shape[1] == 6
    assert adapter.lm_head is not None


def test_registry_and_architecture_fail_closed() -> None:
    with pytest.raises(ValueError, match="unsupported model id"):
        get_model_spec("some/other-model")

    class UnknownWrapper(GraniteForCausalLM):
        pass

    with pytest.raises(ValueError, match="unsupported architecture"):
        create_whitebox_adapter(GRANITE_MODEL_ID, UnknownWrapper(), FakeTokenizer())

    malformed = GraniteForCausalLM()
    del malformed.model.layers
    with pytest.raises(ValueError, match=r"model\.layers"):
        create_whitebox_adapter(GRANITE_MODEL_ID, malformed, FakeTokenizer())

    mismatched_config = GraniteForCausalLM()
    mismatched_config.config.architectures = ["OtherForCausalLM"]
    with pytest.raises(ValueError, match=r"config\.architectures"):
        create_whitebox_adapter(GRANITE_MODEL_ID, mismatched_config, FakeTokenizer())

    class UnsupportedTextBackbone(FakeBackbone):
        pass

    unsupported_text = Mistral3ForConditionalGeneration(language_model_type=UnsupportedTextBackbone)
    with pytest.raises(ValueError, match="unsupported text backbone"):
        create_whitebox_adapter(MINISTRAL_MODEL_ID, unsupported_text, FakeTokenizer())


def test_qwen_states_are_split_24_deltanet_and_8_full_attention() -> None:
    adapter = create_whitebox_adapter(QWEN_MODEL_ID, Qwen3_5ForCausalLM(), FakeTokenizer())

    assert adapter.state_groups.count("deltanet") == 24
    assert adapter.state_groups.count("full_attention") == 8
    assert "not recurrent internal state" in adapter.capabilities.state_semantics["deltanet"]


def test_template_boundary_labels_and_pre_answer_are_exact() -> None:
    adapter = create_whitebox_adapter(QWEN_MODEL_ID, Qwen3_5ForCausalLM(), FakeTokenizer())
    batch = adapter.encode_supervised("Question?", "A")
    rendered = adapter.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Question?"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    expected_insert = rendered.index("Question?")

    assert batch.insert_index == expected_insert
    assert batch.pre_answer_index == batch.target_start - 1
    supervised = (batch.labels != -100).nonzero(as_tuple=False).flatten().tolist()
    assert supervised == list(range(batch.target_start, batch.target_end))
    assert batch.labels[: batch.target_start].eq(-100).all()
    assert batch.labels[batch.target_end :].eq(-100).all()

    padded = pad_supervised_batch(batch, total_length=len(batch.input_ids) + 3, pad_token_id=0)
    assert padded.attention_mask[-3:].eq(0).all()
    assert padded.labels[-3:].eq(-100).all()


def test_template_ids_accept_transformers_5_batch_encoding_mapping() -> None:
    adapter = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        GraniteForCausalLM(),
        MappingTemplateTokenizer(),
    )

    batch = adapter.encode_supervised("Question?", "A")

    assert batch.input_ids.ndim == 1
    assert batch.target_start < batch.target_end
    assert batch.labels[batch.target_start : batch.target_end].ne(-100).all()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"attention_mask": [1]}, "must contain input_ids"),
        ({"input_ids": [[1, 2]]}, "one one-dimensional sequence"),
        ({"input_ids": [1.0, 2.0]}, "must return integer token ids"),
        ({"input_ids": [True, 2]}, "must return integer token ids"),
    ],
)
def test_template_id_normalization_rejects_ambiguous_or_noninteger_data(
    raw: Any,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _as_token_ids(raw)


def test_official_template_target_spans_define_ecqa_choice_readout() -> None:
    from promptcontrollab.prompt_control_pilot_executor import build_item_readout

    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, GraniteForCausalLM(), FakeTokenizer())
    item = SimpleNamespace(prompt="choose one", gold="D")

    readout = build_item_readout(adapter, item, task="ecqa")
    expected = {
        label: int(
            adapter.encode_supervised("choose one", label)
            .input_ids[adapter.encode_supervised("choose one", label).target_start]
            .item()
        )
        for label in "ABCDE"
    }

    assert readout.kind == "choice_log_odds"
    assert readout.gold_token_id == expected["D"]
    assert readout.contrast_token_ids == tuple(expected[label] for label in "ABCE")


def test_hidden_state_count_failure_still_cleans_intervention_hook() -> None:
    model = GraniteForCausalLM()
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())
    original_forward = model.model.forward

    def missing_state_forward(**kwargs: Any) -> Any:
        output = original_forward(**kwargs)
        output.hidden_states = output.hidden_states[:-1]
        return output

    model.model.forward = missing_state_forward  # type: ignore[method-assign]
    batch = adapter.encode_supervised("Pick", "A")
    soft_prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)
    target_id = int(batch.input_ids[batch.target_start].item())
    readout = ReadoutSpec.choice_log_odds(target_id, (target_id + 1,))
    before_hooks = len(adapter.layer_handles[0]._forward_hooks)

    with pytest.raises(ValueError, match="embedding state plus one state"):
        adapter.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(0, "residual", torch.ones(6), 0.1),
        )
    assert len(adapter.layer_handles[0]._forward_hooks) == before_hooks


def test_hidden_mapping_gradient_freeze_controls_and_hook_cleanup() -> None:
    torch.manual_seed(4)
    model = GraniteForCausalLM()
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())
    batch = adapter.encode_supervised("Pick one", "A")
    soft_prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)
    target_id = int(batch.input_ids[batch.target_start].item())
    spec = ReadoutSpec.choice_log_odds(target_id, (target_id + 1, target_id + 2))

    result = adapter.forward_soft_prompt(batch, soft_prompt, readout=spec)

    assert len(result.states) == len(adapter.layer_handles)
    assert next(iter(result.states)) == "layer.000.residual_output"
    assert torch.isfinite(result.prompt_gradient).all()
    assert result.prompt_gradient.abs().sum().item() > 0
    assert not any(parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())

    path_result = adapter.forward_soft_prompt(
        batch,
        soft_prompt,
        readout=spec,
        compute_prompt_gradient=False,
        compute_state_gradients=True,
    )
    assert tuple(path_result.state_gradients) == tuple(path_result.states)
    assert all(torch.isfinite(value).all() for value in path_result.state_gradients.values())

    before_hooks = len(adapter.layer_handles[0]._forward_hooks)
    controls = adapter.check_intervention_controls(
        batch,
        soft_prompt,
        readout=spec,
        state_group="residual",
        layer_index=0,
    )
    assert controls.identity_max_error == pytest.approx(0.0)
    assert controls.noop_max_error == pytest.approx(0.0)
    assert controls.positive_readout_delta != pytest.approx(0.0)
    assert controls.negative_readout_delta != pytest.approx(0.0)
    assert controls.positive_readout_delta * controls.negative_readout_delta < 0
    assert len(adapter.layer_handles[0]._forward_hooks) == before_hooks


def test_granite_preserves_official_logits_scaling() -> None:
    torch.manual_seed(8)
    unit_model = GraniteForCausalLM(logits_scaling=1.0)
    scaled_model = GraniteForCausalLM(logits_scaling=2.0)
    scaled_model.load_state_dict(unit_model.state_dict())
    unit = create_whitebox_adapter(GRANITE_MODEL_ID, unit_model, FakeTokenizer())
    scaled = create_whitebox_adapter(GRANITE_MODEL_ID, scaled_model, FakeTokenizer())
    batch = unit.encode_supervised("Pick", "A")
    soft_prompt = unit.initialize_soft_prompt(prompt_length=2, seed=1101)
    target_id = int(batch.input_ids[batch.target_start].item())
    readout = ReadoutSpec.choice_log_odds(target_id, (target_id + 1, target_id + 2))

    unit_result = unit.forward_soft_prompt(
        batch,
        soft_prompt,
        readout=readout,
        compute_prompt_gradient=False,
    )
    scaled_result = scaled.forward_soft_prompt(
        batch,
        soft_prompt,
        readout=readout,
        compute_prompt_gradient=False,
    )

    assert scaled_result.logits == pytest.approx(unit_result.logits / 2.0)
    assert scaled_result.logit_positions == unit_result.logit_positions
    local_pre_answer = scaled_result.logit_positions.index(scaled_result.shifted_pre_answer_index)
    scores = scaled_result.logits[0, local_pre_answer]
    expected_readout = scores[target_id] - torch.logsumexp(
        scores[torch.tensor([target_id + 1, target_id + 2])],
        dim=0,
    )
    assert scaled_result.readout_value == pytest.approx(expected_readout.item())


def test_forward_projects_only_supervised_prediction_positions() -> None:
    model = GraniteForCausalLM()
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "ABC")
    batch = pad_supervised_batch(
        batch,
        total_length=int(batch.input_ids.shape[0]) + 40,
        pad_token_id=0,
    )
    prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)

    result = adapter.forward_soft_prompt(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
        compute_prompt_gradient=False,
    )

    expected_positions = tuple(range(batch.target_start + 1, batch.target_end + 1))
    assert model.lm_head.forward_shapes == [(1, len(expected_positions), 6)]
    assert result.logits.shape == (1, len(expected_positions), 257)
    assert result.logit_positions == expected_positions
    assert result.shifted_pre_answer_index == batch.pre_answer_index + 2
    assert result.logit_positions[0] == result.shifted_pre_answer_index
    assert result.loss == pytest.approx(-result.readout_value)

    final_state = tuple(result.states.values())[-1]
    full_logits = torch.nn.functional.linear(final_state, model.lm_head.weight)
    indices = torch.tensor(expected_positions, dtype=torch.long)
    torch.testing.assert_close(
        result.logits,
        full_logits.index_select(1, indices),
        rtol=1e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("placement", "first_prompt_index", "second_prompt_index"),
    [
        ("prefix", "insert", None),
        ("pre_answer", "target", None),
        ("split_4_4", "insert", "target_plus_four"),
    ],
)
def test_repair_prompt_placement_preserves_rows_and_supervision_alignment(
    placement: str,
    first_prompt_index: str,
    second_prompt_index: str | None,
) -> None:
    model = GraniteForCausalLM()
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "ABC")
    prompt = torch.arange(48, dtype=torch.float32).reshape(8, 6)

    result = adapter.forward_soft_prompt(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
        prompt_placement=placement,
    )

    captured = model.model.last_inputs_embeds
    assert captured is not None
    first_index = batch.insert_index if first_prompt_index == "insert" else batch.target_start
    torch.testing.assert_close(captured[0, first_index : first_index + 4], prompt[:4])
    if second_prompt_index == "target_plus_four":
        second_index = batch.target_start + 4
        torch.testing.assert_close(captured[0, second_index : second_index + 4], prompt[4:])
    else:
        torch.testing.assert_close(captured[0, first_index : first_index + 8], prompt)
    assert result.shifted_pre_answer_index == batch.pre_answer_index + 8
    assert result.prompt_gradient.shape == prompt.shape


def test_split_repair_placement_requires_eight_prompt_rows() -> None:
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, GraniteForCausalLM(), FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "A")
    prompt = adapter.initialize_soft_prompt(prompt_length=4, seed=1101)

    with pytest.raises(ValueError, match="exactly eight"):
        adapter.forward_soft_prompt(
            batch,
            prompt,
            readout=ReadoutSpec.gold_log_likelihood(),
            prompt_placement="split_4_4",
        )


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_id", "model"),
    [
        (GRANITE_MODEL_ID, GraniteForCausalLM()),
        (MINISTRAL_MODEL_ID, Ministral3ForCausalLM()),
        (
            MINISTRAL_MODEL_ID,
            Mistral3ForConditionalGeneration(language_model_type=MistralModel),
        ),
        (
            MINISTRAL_MODEL_ID,
            Mistral3ForConditionalGeneration(language_model_type=Ministral3Model),
        ),
        (QWEN_MODEL_ID, Qwen3_5ForCausalLM()),
        (QWEN_MODEL_ID, Qwen3_5ForConditionalGeneration()),
    ],
    ids=(
        "granite-model",
        "ministral-language-model",
        "mistral-language-model",
        "ministral-multimodal-language-model",
        "qwen-text-model",
        "qwen-multimodal-text-model",
    ),
)
def test_manual_greedy_decode_uses_incremental_cache(
    model_id: str,
    model: Any,
) -> None:
    adapter = create_whitebox_adapter(model_id, model, FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "A")
    prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)

    generated = adapter.greedy_answer(batch, prompt, max_new_tokens=3)
    cached_calls = list(adapter._backbone.forward_calls)
    reference = _uncached_greedy_answer(adapter, batch, prompt, max_new_tokens=3)

    assert len(generated.split()) == 3
    assert generated == reference
    prefix_length = batch.target_start + 2
    assert cached_calls == [
        {
            "input_kind": "inputs_embeds",
            "input_length": prefix_length,
            "attention_length": prefix_length,
            "past_length": 0,
            "output_hidden_states": False,
            "use_cache": True,
        },
        {
            "input_kind": "input_ids",
            "input_length": 1,
            "attention_length": prefix_length + 1,
            "past_length": prefix_length,
            "output_hidden_states": False,
            "use_cache": True,
        },
        {
            "input_kind": "input_ids",
            "input_length": 1,
            "attention_length": prefix_length + 2,
            "past_length": prefix_length + 1,
            "output_hidden_states": False,
            "use_cache": True,
        },
    ]


def test_manual_greedy_decode_fails_closed_without_incremental_cache() -> None:
    model = GraniteForCausalLM()
    model.model.cache_enabled = False
    adapter = create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "A")
    prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)

    with pytest.raises(ValueError, match="incremental KV cache"):
        adapter.greedy_answer(batch, prompt, max_new_tokens=2)


def _uncached_greedy_answer(
    adapter: Any,
    batch: Any,
    soft_prompt: Any,
    *,
    max_new_tokens: int,
) -> str:
    device = adapter.input_embeddings.weight.device
    prefix_ids = batch.input_ids[: batch.target_start].to(device=device)
    base = adapter.input_embeddings(prefix_ids.unsqueeze(0)).detach()
    prompt = soft_prompt.detach().to(device=device, dtype=torch.float32)
    prompt_for_model = prompt.to(dtype=base.dtype).unsqueeze(0)
    insert = batch.insert_index
    embeddings = torch.cat(
        [base[:, :insert], prompt_for_model, base[:, insert:]],
        dim=1,
    )
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            attention = torch.ones(
                embeddings.shape[:2],
                dtype=torch.long,
                device=device,
            )
            outputs = adapter._backbone(
                inputs_embeds=embeddings,
                attention_mask=attention,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            logits = adapter.lm_head(outputs.last_hidden_state[:, -1])
            logits = logits / adapter._logits_scaling
            token_id = int(logits.argmax(dim=-1).item())
            generated.append(token_id)
            token = torch.tensor([[token_id]], dtype=torch.long, device=device)
            embeddings = torch.cat(
                [embeddings, adapter.input_embeddings(token).detach()],
                dim=1,
            )
    decoded = adapter.tokenizer.decode(generated, skip_special_tokens=True)
    if not isinstance(decoded, str):
        raise AssertionError("fake tokenizer must decode to text")
    return decoded


def test_invalid_intervention_group_and_shape_are_rejected() -> None:
    adapter = create_whitebox_adapter(QWEN_MODEL_ID, Qwen3_5ForCausalLM(), FakeTokenizer())
    batch = adapter.encode_supervised("Pick", "A")
    soft_prompt = adapter.initialize_soft_prompt(prompt_length=2, seed=1101)
    target_id = int(batch.input_ids[batch.target_start].item())
    readout = ReadoutSpec.choice_log_odds(target_id, (target_id + 1,))

    with pytest.raises(ValueError, match="state group"):
        adapter.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(0, "full_attention", torch.ones(6), 1.0),
        )
    with pytest.raises(ValueError, match="hidden size"):
        adapter.forward_soft_prompt(
            batch,
            soft_prompt,
            readout=readout,
            intervention=Intervention(0, "deltanet", torch.ones(7), 1.0),
        )


def test_adapter_rejects_sequence_aware_lm_head_for_compact_projection() -> None:
    class SequenceAwareHead(torch.nn.Module):  # type: ignore[name-defined,misc]
        def forward(self, hidden: Any) -> Any:
            return hidden.mean(dim=1, keepdim=True)

    model = GraniteForCausalLM()
    model.lm_head = SequenceAwareHead()

    with pytest.raises(ValueError, match=r"pointwise torch\.nn\.Linear"):
        create_whitebox_adapter(GRANITE_MODEL_ID, model, FakeTokenizer())


def test_loader_kwargs_are_bf16_unquantized_and_version_pinned() -> None:
    kwargs = loader_kwargs(
        transformers_version="5.15.1",
        torch_module=torch,
        dtype="bfloat16",
        local_files_only=True,
    )
    assert kwargs["dtype"] is torch.bfloat16
    assert kwargs["local_files_only"] is True
    assert "torch_dtype" not in kwargs
    assert "quantization_config" not in kwargs

    with pytest.raises(ValueError, match=r"5\.15\.1"):
        loader_kwargs(
            transformers_version="5.14.0",
            torch_module=torch,
            dtype="bfloat16",
            local_files_only=True,
        )
    with pytest.raises(ValueError, match="BF16"):
        loader_kwargs(
            transformers_version="5.15.1",
            torch_module=torch,
            dtype="float16",
            local_files_only=True,
        )


def test_supervised_sequence_length_and_model_slugs_are_closed() -> None:
    adapter = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        GraniteForCausalLM(),
        FakeTokenizer(),
    )
    batch = adapter.encode_supervised("question", "A")

    assert supervised_sequence_length(batch) == int(batch.input_ids.shape[0])
    assert model_slug(GRANITE_MODEL_ID) == "granite"
    assert model_slug(MINISTRAL_MODEL_ID) == "ministral"
    assert model_slug(QWEN_MODEL_ID) == "qwen35"
    with pytest.raises(ValueError, match="unsupported model id"):
        model_slug("example/unknown-model")
