from __future__ import annotations

import importlib
import json
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    ReadoutSpec,
    SupervisedBatch,
    create_whitebox_adapter,
)
from promptcontrollab.prompt_control_production_data import (
    ECQA_DATASET,
    ProductionManifest,
    ProductionSourceRows,
    build_production_manifest,
)
from promptcontrollab.prompt_control_production_p0 import (
    PRODUCTION_P0_SCALE_GRID,
    ExactTensorIntervention,
    P0PathCheck,
    ProductionP0Adapter,
    aggregate_required_task_p0,
    chunked_fp32_gold_log_likelihood,
    coerce_exact_tensor_delta,
    intervention_norm,
    select_minimum_common_scale,
    summarize_item_paths,
)

torch = pytest.importorskip("torch")
checkpoint_module = importlib.import_module("torch.utils.checkpoint")


class TinyTokenizer:
    all_special_ids: ClassVar[tuple[int, ...]] = (0, 1, 2, 3)
    vocab_size = 311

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
            raise AssertionError("thinking must remain disabled")
        rendered = "<B>"
        for message in messages:
            if message["role"] == "user":
                rendered += "<U>" + message["content"] + "</U>"
            elif message["role"] == "assistant":
                rendered += "<A>" + message["content"] + "</A>"
            else:
                raise AssertionError("unexpected chat role")
        if add_generation_prompt:
            rendered += "<A>"
        if tokenize:
            return self(rendered, add_special_tokens=False)["input_ids"]
        return rendered

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids = [4 + (ord(character) % 307) for character in text]
        result: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (index, index + 1) for index in range(len(text))
            ]
        return result

    def get_vocab(self) -> dict[str, int]:
        return {f"t{index}": index for index in range(self.vocab_size)}

    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(str(value) for value in ids)


def _ecqa_row(index: int, *, split: str) -> dict[str, Any]:
    options = [f"option-{split}-{index}-{label}" for label in "ABCDE"]
    answer_index = index % len(options)
    return {
        "q_text": f"question {split} {index}",
        "q_op1": options[0],
        "q_op2": options[1],
        "q_op3": options[2],
        "q_op4": options[3],
        "q_op5": options[4],
        "q_ans": options[answer_index],
        "_pcl_dataset_id": ECQA_DATASET,
        "_pcl_configuration": None,
        "_pcl_split": split,
        "_pcl_row_index": index,
    }


@lru_cache(maxsize=1)
def _ecqa_manifest() -> ProductionManifest:
    tokenizers = {
        GRANITE_MODEL_ID: TinyTokenizer(),
        MINISTRAL_MODEL_ID: TinyTokenizer(),
        QWEN_MODEL_ID: TinyTokenizer(),
    }
    return build_production_manifest(
        "ecqa",
        ProductionSourceRows(
            optimization=tuple(_ecqa_row(index, split="train") for index in range(192)),
            analysis=tuple(
                [
                    *(
                        _ecqa_row(index, split="validation")
                        for index in range(250)
                    ),
                    *(_ecqa_row(index, split="test") for index in range(250)),
                ]
            ),
        ),
        tokenizers,
    )


class TinyLayer(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(hidden_size))
        self.dropout = torch.nn.Dropout(p=0.5)
        self.forward_count = 0
        self.training_observations: list[tuple[bool, bool]] = []

    def forward(self, hidden: Any, **_: Any) -> Any:
        self.forward_count += 1
        self.training_observations.append((self.training, self.dropout.training))
        positions = torch.arange(
            1,
            hidden.shape[1] + 1,
            dtype=hidden.dtype,
            device=hidden.device,
        ).view(1, -1, 1)
        causal_mean = hidden.cumsum(dim=1) / positions
        return torch.tanh(self.linear(hidden + 0.1 * causal_mean) + 0.02)


class GraniteModel(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, *, layer_count: int = 3, hidden_size: int = 7) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(311, hidden_size)
        self.layers = torch.nn.ModuleList(
            [TinyLayer(hidden_size) for _ in range(layer_count)]
        )
        self.forward_flags: list[bool] = []
        self.gradient_checkpointing = False
        self.checkpoint_enable_calls = 0
        self.checkpoint_disable_calls = 0
        self._gradient_checkpointing_func: Any | None = None

    def gradient_checkpointing_enable(self, **_: Any) -> None:
        self.checkpoint_enable_calls += 1
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = lambda function, *args: checkpoint_module.checkpoint(
            function,
            *args,
            use_reentrant=False,
        )

    def gradient_checkpointing_disable(self) -> None:
        self.checkpoint_disable_calls += 1
        self.gradient_checkpointing = False

    def forward(
        self,
        *,
        inputs_embeds: Any,
        attention_mask: Any,
        output_hidden_states: bool,
        use_cache: bool,
        return_dict: bool,
    ) -> Any:
        assert return_dict is True
        assert use_cache is False
        assert inputs_embeds.shape[:2] == attention_mask.shape
        self.forward_flags.append(output_hidden_states)
        hidden = inputs_embeds
        states = [hidden]
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                if not callable(self._gradient_checkpointing_func):
                    raise AssertionError("checkpoint callable is unavailable")
                hidden = self._gradient_checkpointing_func(layer, hidden)
            else:
                hidden = layer(hidden)
            states.append(hidden)
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=tuple(states) if output_hidden_states else None,
        )


class Qwen3_5TextModel(GraniteModel):  # noqa: N801
    pass


class TrackingHead(torch.nn.Linear):  # type: ignore[name-defined,misc]
    def __init__(self, hidden_size: int = 7, vocab_size: int = 311) -> None:
        super().__init__(hidden_size, vocab_size, bias=True)
        self.forward_calls = 0

    def forward(self, hidden: Any) -> Any:
        self.forward_calls += 1
        return super().forward(hidden)


class GraniteForCausalLM(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self, *, vocab_size: int = 311) -> None:
        super().__init__()
        self.model = GraniteModel()
        self.lm_head = TrackingHead(vocab_size=vocab_size)
        self.config = SimpleNamespace(
            architectures=[type(self).__name__],
            logits_scaling=1.0,
        )


class Qwen3_5ForCausalLM(torch.nn.Module):  # type: ignore[name-defined,misc]  # noqa: N801
    def __init__(self) -> None:
        super().__init__()
        self.model = Qwen3_5TextModel(layer_count=4)
        self.lm_head = TrackingHead()
        self.config = SimpleNamespace(
            architectures=[type(self).__name__],
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        )


def _batch(*, answer_tokens: tuple[int, ...] = (41, 42, 43)) -> SupervisedBatch:
    prefix = (8, 9, 10, 11)
    suffix = (12,)
    values = prefix + answer_tokens + suffix
    input_ids = torch.tensor(values, dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    labels[len(prefix) : len(prefix) + len(answer_tokens)] = torch.tensor(answer_tokens)
    return SupervisedBatch(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=labels,
        insert_index=2,
        target_start=len(prefix),
        target_end=len(prefix) + len(answer_tokens),
        pre_answer_index=len(prefix) - 1,
    )


def _production_adapter(
    *,
    qwen: bool = False,
    chunk_size: int = 53,
    checkpointing: bool = False,
) -> tuple[ProductionP0Adapter, Any, Any]:
    torch.manual_seed(82)
    model: Any = Qwen3_5ForCausalLM() if qwen else GraniteForCausalLM()
    model.to(dtype=torch.bfloat16)
    model_id = QWEN_MODEL_ID if qwen else GRANITE_MODEL_ID
    whitebox = create_whitebox_adapter(model_id, model, TinyTokenizer())
    prompt = whitebox.initialize_soft_prompt(prompt_length=2, seed=2101)
    return (
        ProductionP0Adapter(
            whitebox,
            projection_chunk_size=chunk_size,
            qwen_gradient_checkpointing=checkpointing,
        ),
        model,
        prompt,
    )


def test_chunked_fp32_gold_ll_and_state_gradient_match_full_projection() -> None:
    production, model, prompt = _production_adapter(chunk_size=37)
    batch = _batch()

    result = production.forward(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )
    states = result.final_readout_states.detach().clone().requires_grad_(True)
    logits = torch.nn.functional.linear(
        states.float(),
        model.lm_head.weight.float(),
        model.lm_head.bias.float(),
    )
    targets = torch.tensor(result.target_token_ids, dtype=torch.long)
    reference = (
        logits.gather(1, targets[:, None]).squeeze(1) - torch.logsumexp(logits, dim=1)
    ).mean()
    (reference_gradient,) = torch.autograd.grad(reference, states)

    assert result.readout_value == pytest.approx(float(reference.item()), rel=1e-6, abs=1e-7)
    assert result.loss == pytest.approx(-float(reference.item()), rel=1e-6, abs=1e-7)
    torch.testing.assert_close(
        result.readout_state_gradients,
        reference_gradient,
        rtol=1e-5,
        atol=1e-7,
    )
    assert result.finite_projection is True
    assert model.lm_head.forward_calls == 0


def test_chunked_projection_never_submits_the_full_fp32_vocabulary(monkeypatch: Any) -> None:
    torch.manual_seed(7)
    hidden = torch.randn(5, 9, requires_grad=True)
    head = torch.nn.Linear(9, 1031, bias=True).to(torch.bfloat16)
    head.requires_grad_(False)
    targets = torch.tensor([1, 220, 510, 777, 1030])
    observed_rows: list[int] = []
    original = torch.nn.functional.linear

    def recording_linear(input_tensor: Any, weight: Any, bias: Any = None) -> Any:
        observed_rows.append(int(weight.shape[0]))
        return original(input_tensor, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", recording_linear)
    readout, token_log_probs = chunked_fp32_gold_log_likelihood(
        hidden,
        head,
        targets,
        chunk_size=64,
        logits_scaling=1.0,
    )

    assert torch.isfinite(readout)
    assert token_log_probs.shape == (5,)
    assert max(observed_rows) <= 64
    assert 1031 not in observed_rows


def test_chunked_projection_rejects_non_bf16_or_trainable_head() -> None:
    hidden = torch.randn(2, 5, requires_grad=True)
    targets = torch.tensor([1, 2])
    fp32_head = torch.nn.Linear(5, 17).requires_grad_(False)
    with pytest.raises(ValueError, match="BF16"):
        chunked_fp32_gold_log_likelihood(
            hidden,
            fp32_head,
            targets,
            chunk_size=8,
            logits_scaling=1.0,
        )

    trainable_head = torch.nn.Linear(5, 17).to(torch.bfloat16)
    with pytest.raises(ValueError, match="frozen"):
        chunked_fp32_gold_log_likelihood(
            hidden,
            trainable_head,
            targets,
            chunk_size=8,
            logits_scaling=1.0,
        )


def test_chunked_projection_autograd_saves_only_position_sized_fp32_tensors() -> None:
    def saved_fp32_sizes(vocab_size: int) -> list[int]:
        torch.manual_seed(vocab_size)
        positions = 4
        hidden_size = 11
        hidden = torch.randn(positions, hidden_size, requires_grad=True)
        head = torch.nn.Linear(hidden_size, vocab_size, bias=True).to(torch.bfloat16)
        head.requires_grad_(False)
        targets = torch.tensor([1, 7, vocab_size // 2, vocab_size - 1])
        saved: list[int] = []

        def pack(tensor: Any) -> Any:
            if tensor.dtype is torch.float32:
                saved.append(int(tensor.numel()))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            readout, _token_log_probs = chunked_fp32_gold_log_likelihood(
                hidden,
                head,
                targets,
                chunk_size=64,
                logits_scaling=1.0,
            )
            readout.backward()
        assert hidden.grad is not None
        return saved

    small = saved_fp32_sizes(257)
    large = saved_fp32_sizes(4097)
    position_budget = 4 * 11 + 4

    assert sum(small) <= 3 * position_budget
    assert sum(large) <= 3 * position_budget
    assert sum(large) == sum(small)
    assert max(large) <= 4 * 11


def test_gold_prediction_positions_and_target_ids_are_exactly_aligned() -> None:
    production, _model, prompt = _production_adapter()
    batch = _batch(answer_tokens=(51, 52, 53, 54))

    result = production.forward(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )

    assert result.scored_position_indices == (5, 6, 7, 8)
    assert result.target_token_ids == (51, 52, 53, 54)
    assert result.final_readout_states.shape == (4, 7)
    assert result.readout_state_gradients.shape == (4, 7)
    assert result.first_layer_state.shape == (1, 11, 7)
    assert result.first_layer_gradient.shape == (1, 11, 7)
    assert result.prompt_gradient.dtype is torch.float32
    assert result.final_readout_states.dtype is torch.float32
    assert result.readout_state_gradients.dtype is torch.float32
    assert result.prompt_gradient.abs().sum().item() > 0
    assert len(result.layer_summaries) == 3
    assert all(summary.finite for summary in result.layer_summaries)


def test_observation_forward_returns_states_without_building_gradient_graph() -> None:
    production, _model, prompt = _production_adapter()
    batch = _batch(answer_tokens=(51, 52, 53))

    result = production.observe(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )

    assert result.final_readout_states.shape == (3, 7)
    assert result.prompt_gradient.abs().sum().item() == 0
    assert result.readout_state_gradients.abs().sum().item() == 0
    assert result.first_layer_gradient.abs().sum().item() == 0


def test_readout_state_replay_matches_forward_scalar_and_gradient() -> None:
    production, _model, prompt = _production_adapter()
    batch = _batch(answer_tokens=(51, 52, 53))
    result = production.forward(
        batch,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )

    value, gradient = production.evaluate_readout_states(
        result.final_readout_states,
        target_token_ids=result.target_token_ids,
        readout=ReadoutSpec.gold_log_likelihood(),
    )

    assert value == pytest.approx(result.readout_value, rel=1e-6, abs=1e-7)
    torch.testing.assert_close(gradient, result.readout_state_gradients)


def test_identity_projected_state_direction_recovers_readout_prompt_gradient() -> None:
    production, _model, prompt = _production_adapter()
    batch = _batch(answer_tokens=(51, 52, 53))
    readout = ReadoutSpec.gold_log_likelihood()

    baseline = production.forward(batch, prompt, readout=readout)
    projected = production.forward(
        batch,
        prompt,
        readout=readout,
        state_projector=torch.eye(7, dtype=torch.float32),
    )

    torch.testing.assert_close(projected.prompt_gradient, baseline.prompt_gradient)


@pytest.mark.parametrize(
    "bad_shape",
    [
        (7,),
        (1, 1, 7),
        (2, 4, 7),
        (1, 4, 8),
    ],
)
def test_exact_tensor_intervention_rejects_broadcastable_or_wrong_shapes(
    bad_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly match"):
        coerce_exact_tensor_delta(torch.zeros(bad_shape), expected_shape=(1, 4, 7))


def test_exact_tensor_intervention_accepts_only_unbatched_or_exact_batched_tensor() -> None:
    unbatched = coerce_exact_tensor_delta(torch.ones(4, 7), expected_shape=(1, 4, 7))
    batched = coerce_exact_tensor_delta(torch.ones(1, 4, 7), expected_shape=(1, 4, 7))

    assert unbatched.shape == (1, 4, 7)
    assert batched.shape == (1, 4, 7)
    torch.testing.assert_close(unbatched, batched)


def test_direct_and_propagated_checks_preserve_positions_and_pass_central_difference() -> None:
    production, _model, prompt = _production_adapter()
    manifest = _ecqa_manifest()
    production_item = manifest.pools["calibration_p0"][0]
    result = production.evaluate_item(
        manifest,
        production_item,
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
        scale=0.005,
    )

    assert result.identity.item_id == production_item.item_id
    assert result.identity.source == production_item.source
    assert result.identity.task == production_item.task
    assert result.direct_numerical_pass is True
    assert result.propagated_routing_pass is True
    for path in (result.direct, result.propagated):
        assert path.identity_max_error <= 1e-5
        assert path.noop_max_error <= 1e-5
        assert path.positive_readout_delta > path.absolute_tolerance
        assert path.negative_readout_delta < -path.absolute_tolerance
        assert path.relative_error <= 0.20
        assert path.perturbation_norm > 0
    assert result.diagnostic_status == "INCONCLUSIVE"
    assert result.causal_routing_language_enabled is True


def test_intervention_norm_uses_median_token_norm_and_scored_position_count() -> None:
    states = torch.tensor([[3.0, 4.0], [0.0, 2.0], [0.0, 8.0]])

    value = intervention_norm(states, scale=0.01, scored_positions=9)

    assert value == pytest.approx(0.01 * 5.0 * 3.0)


def _path(path: str, *, passed: bool, scale: float = 0.005) -> P0PathCheck:
    return P0PathCheck(
        path=path,  # type: ignore[arg-type]
        scale=scale,
        perturbation_norm=0.1,
        effective_positive_displacement_norm=0.1,
        effective_negative_displacement_norm=0.1,
        effective_central_displacement_norm=0.1,
        identity_max_error=0.0,
        noop_max_error=0.0,
        positive_readout_delta=0.1 if passed else 0.0,
        negative_readout_delta=-0.1 if passed else 0.0,
        absolute_tolerance=1e-6,
        predicted_directional_change=0.1,
        central_difference_change=0.1 if passed else 0.0,
        relative_error=0.0 if passed else float("inf"),
        passed=passed,
        failure_reasons=() if passed else ("direction_control_failed",),
    )


def test_propagated_failure_only_disables_causal_routing_language() -> None:
    production, _model, _prompt = _production_adapter()
    manifest = _ecqa_manifest()
    identity = production.bind_calibration_p0_item(
        manifest,
        manifest.pools["calibration_p0"][0],
    )
    item = summarize_item_paths(
        identity=identity,
        model_id=GRANITE_MODEL_ID,
        scale=0.005,
        direct=_path("direct", passed=True),
        propagated=_path("propagated", passed=False),
        finite_signals=True,
        prompt_gradient_nonzero=True,
    )

    assert item.direct_numerical_pass is True
    assert item.propagated_routing_pass is False
    assert item.state_readout_analysis_available is True
    assert item.causal_routing_language_enabled is False
    assert item.diagnostic_status == "INCONCLUSIVE"


def test_required_task_p0_is_32_of_32_or_not_passed() -> None:
    production, _model, _prompt = _production_adapter()
    manifest = _ecqa_manifest()

    def manifest_item(index: int, *, direct_passed: bool = True) -> Any:
        identity = production.bind_calibration_p0_item(
            manifest,
            manifest.pools["calibration_p0"][index],
        )
        return summarize_item_paths(
            identity=identity,
            model_id=GRANITE_MODEL_ID,
            scale=0.005,
            direct=_path("direct", passed=direct_passed),
            propagated=_path("propagated", passed=True),
            finite_signals=True,
            prompt_gradient_nonzero=True,
        )

    passing_items = [manifest_item(index) for index in range(32)]
    all_pass = aggregate_required_task_p0(manifest, production, passing_items)
    one_failed = aggregate_required_task_p0(
        manifest,
        production,
        [
            *passing_items[:31],
            manifest_item(31, direct_passed=False),
        ],
    )

    assert all_pass.direct_numerical_pass is True
    assert all_pass.propagated_routing_pass is True
    assert all_pass.diagnostic_status == "INCONCLUSIVE"
    assert one_failed.direct_numerical_pass is False
    assert one_failed.diagnostic_status == "INVALID"
    assert "SUPPORTED_WITHIN_SCOPE" not in {
        all_pass.diagnostic_status,
        one_failed.diagnostic_status,
    }


def test_required_task_p0_rejects_replay_mixed_identity_or_smaller_budget() -> None:
    production, _model, _prompt = _production_adapter()
    manifest = _ecqa_manifest()

    def item(index: int) -> Any:
        identity = production.bind_calibration_p0_item(
            manifest,
            manifest.pools["calibration_p0"][index],
        )
        return summarize_item_paths(
            identity=identity,
            model_id=GRANITE_MODEL_ID,
            scale=0.01,
            direct=_path("direct", passed=True, scale=0.01),
            propagated=_path("propagated", passed=True, scale=0.01),
            finite_signals=True,
            prompt_gradient_nonzero=True,
        )

    items = [item(index) for index in range(32)]
    with pytest.raises(ValueError, match="exactly 32"):
        aggregate_required_task_p0(manifest, production, items[:31])
    with pytest.raises(TypeError):
        aggregate_required_task_p0(  # type: ignore[call-arg]
            manifest,
            production,
            items,
            expected_items=1,
        )
    with pytest.raises(ValueError, match="calibration_p0 identities"):
        aggregate_required_task_p0(manifest, production, [*items[:31], items[0]])

    replayed_identity = items[0].identity
    renamed_replays = [
        replace(
            items[0],
            identity=replace(replayed_identity, item_id=f"renamed-{index:02d}"),
        )
        for index in range(32)
    ]
    with pytest.raises(ValueError, match="calibration_p0 identities"):
        aggregate_required_task_p0(manifest, production, renamed_replays)

    arbitrary_ids = [
        replace(
            result,
            identity=replace(result.identity, item_id=f"arbitrary-{index:02d}"),
        )
        for index, result in enumerate(items)
    ]
    with pytest.raises(ValueError, match="calibration_p0 identities"):
        aggregate_required_task_p0(manifest, production, arbitrary_ids)

    with pytest.raises(ValueError, match="calibration_p0 identities"):
        aggregate_required_task_p0(
            manifest,
            production,
            [
                *items[:31],
                replace(
                    items[31],
                    identity=replace(items[31].identity, task="math"),
                ),
            ],
        )
    with pytest.raises(ValueError, match="single required model"):
        aggregate_required_task_p0(
            manifest,
            production,
            [*items[:31], replace(items[31], model_id=MINISTRAL_MODEL_ID)]
        )
    with pytest.raises(ValueError, match="single frozen scale"):
        aggregate_required_task_p0(
            manifest,
            production,
            [
                *items[:31],
                replace(
                    items[31],
                    scale=0.02,
                    direct=_path("direct", passed=True, scale=0.02),
                    propagated=_path("propagated", passed=True, scale=0.02),
                ),
            ]
        )
    with pytest.raises(ValueError, match="required production model"):
        aggregate_required_task_p0(
            manifest,
            production,
            [replace(value, model_id=QWEN_MODEL_ID) for value in items]
        )


def test_item_identity_is_manifest_bound_to_actual_encoded_batch_and_serializable() -> None:
    production, _model, prompt = _production_adapter()
    manifest = _ecqa_manifest()
    production_item = manifest.pools["calibration_p0"][0]
    readout = ReadoutSpec.gold_log_likelihood()
    result = production.evaluate_item(
        manifest,
        production_item,
        prompt,
        readout=readout,
        scale=0.005,
    )
    encoded = production.whitebox.encode_supervised(
        production_item.prompt,
        production_item.gold,
    )

    assert result.identity.batch.input_ids == tuple(encoded.input_ids.tolist())
    assert result.identity.batch.labels == tuple(encoded.labels.tolist())
    assert result.identity.batch.attention_mask == tuple(encoded.attention_mask.tolist())
    assert result.identity.batch.insert_index == encoded.insert_index
    assert result.identity.batch.target_start == encoded.target_start
    assert result.identity.batch.target_end == encoded.target_end
    assert result.identity.batch.pre_answer_index == encoded.pre_answer_index
    internal = result.identity.to_internal_record()
    assert json.loads(json.dumps(internal))["batch"]["input_ids"] == list(
        result.identity.batch.input_ids
    )
    public = result.identity.to_public_record()
    assert "batch" not in public
    assert "input_ids" not in json.dumps(public)

    external = replace(production_item, item_id="manifest-external")
    with pytest.raises(ValueError, match="calibration_p0"):
        production.evaluate_item(
            manifest,
            external,
            prompt,
            readout=readout,
            scale=0.005,
        )

    with pytest.raises((TypeError, ValueError), match=r"ProductionItem|calibration_p0"):
        production.evaluate_item(
            manifest,
            _batch(),  # type: ignore[arg-type]
            prompt,
            readout=readout,
            scale=0.005,
        )

    with pytest.raises(ValueError, match="path scales"):
        summarize_item_paths(
            identity=result.identity,
            model_id=GRANITE_MODEL_ID,
            scale=0.005,
            direct=_path("direct", passed=True, scale=0.01),
            propagated=_path("propagated", passed=True, scale=0.005),
            finite_signals=True,
            prompt_gradient_nonzero=True,
        )


def test_minimum_scale_must_pass_both_tasks_at_32_of_32() -> None:
    assert PRODUCTION_P0_SCALE_GRID == (0.0025, 0.005, 0.01, 0.02)
    outcomes = {
        0.0025: {"ECQA": (32, 32), "MATH-500": (31, 32)},
        0.005: {"ECQA": (32, 32), "MATH-500": (32, 32)},
        0.01: {"ECQA": (32, 32), "MATH-500": (32, 32)},
        0.02: {"ECQA": (32, 32), "MATH-500": (32, 32)},
    }

    assert (
        select_minimum_common_scale(outcomes, required_tasks=("ECQA", "MATH-500"))
        == 0.005
    )
    with pytest.raises(ValueError, match="no common production P0 scale"):
        select_minimum_common_scale(
            {
                scale: {"ECQA": (32, 32), "MATH-500": (31, 32)}
                for scale in outcomes
            },
            required_tasks=("ECQA", "MATH-500"),
        )


@pytest.mark.parametrize(
    "outcomes",
    [
        {
            0.005: {"ECQA": (32, 32), "MATH-500": (32, 32)},
            0.01: {"ECQA": (32, 32), "MATH-500": (32, 32)},
            0.02: {"ECQA": (32, 32), "MATH-500": (32, 32)},
        },
        {
            scale: {"ECQA": (32, 32)}
            for scale in PRODUCTION_P0_SCALE_GRID
        },
        {
            scale: {
                "ECQA": (32, 32),
                "MATH-500": (32, 32),
                "unknown": (32, 32),
            }
            for scale in PRODUCTION_P0_SCALE_GRID
        },
        {
            **{
                scale: {"ECQA": (32, 32), "MATH-500": (32, 32)}
                for scale in PRODUCTION_P0_SCALE_GRID
            },
            0.03: {"ECQA": (32, 32), "MATH-500": (32, 32)},
        },
        {
            scale: {"ECQA": (True, 32), "MATH-500": (32, 32)}
            for scale in PRODUCTION_P0_SCALE_GRID
        },
    ],
)
def test_scale_selection_rejects_incomplete_extra_or_malformed_protocol(
    outcomes: dict[float, dict[str, tuple[int, int]]],
) -> None:
    with pytest.raises(ValueError, match="frozen production P0"):
        select_minimum_common_scale(outcomes, required_tasks=("ECQA", "MATH-500"))


def test_scale_selection_rejects_missing_or_unknown_required_task() -> None:
    outcomes = {
        scale: {"ECQA": (32, 32), "MATH-500": (32, 32)}
        for scale in PRODUCTION_P0_SCALE_GRID
    }

    with pytest.raises(ValueError, match="exactly ECQA and MATH-500"):
        select_minimum_common_scale(outcomes, required_tasks=("ECQA",))
    with pytest.raises(ValueError, match="exactly ECQA and MATH-500"):
        select_minimum_common_scale(outcomes, required_tasks=("ECQA", "other"))


def test_scale_selection_rejects_non_mapping_task_outcomes() -> None:
    outcomes: Any = {
        scale: {"ECQA": (32, 32), "MATH-500": (32, 32)}
        for scale in PRODUCTION_P0_SCALE_GRID
    }
    outcomes[0.0025] = []

    with pytest.raises(ValueError, match="frozen production P0"):
        select_minimum_common_scale(outcomes, required_tasks=("ECQA", "MATH-500"))


def test_choice_readout_is_exact_fp32_gold_vs_contrasts() -> None:
    production, model, prompt = _production_adapter(chunk_size=41)
    batch = _batch(answer_tokens=(71,))
    readout = ReadoutSpec.choice_log_odds(71, (72, 73, 74, 75))

    result = production.forward(batch, prompt, readout=readout)
    states = result.final_readout_states.float()
    indices = torch.tensor([71, 72, 73, 74, 75])
    scores = torch.nn.functional.linear(
        states,
        model.lm_head.weight.index_select(0, indices).float(),
        model.lm_head.bias.index_select(0, indices).float(),
    )[0]
    expected = scores[0] - torch.logsumexp(scores[1:], dim=0)

    assert result.readout_value == pytest.approx(float(expected.item()), rel=1e-6, abs=1e-7)


def test_qwen_uses_selective_hooks_and_scoped_gradient_checkpointing() -> None:
    production, model, prompt = _production_adapter(qwen=True, checkpointing=True)

    result = production.forward(
        _batch(),
        prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )

    assert model.model.forward_flags == [False]
    assert model.model.checkpoint_enable_calls == 1
    assert model.model.checkpoint_disable_calls == 1
    assert model.model.gradient_checkpointing is False
    assert model.model._gradient_checkpointing_func is None
    assert model.model.training is False
    assert len(result.layer_summaries) == 4
    assert any(layer.forward_count > 1 for layer in model.model.layers)
    assert all(
        observation == (False, False)
        for layer in model.model.layers
        for observation in layer.training_observations
    )
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_qwen_checkpoint_scope_restores_flags_and_eval_state_after_exception() -> None:
    production, model, prompt = _production_adapter(qwen=True, checkpointing=True)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite logits"):
        production.forward(
            _batch(),
            prompt,
            readout=ReadoutSpec.gold_log_likelihood(),
        )

    assert model.model.gradient_checkpointing is False
    assert model.model._gradient_checkpointing_func is None
    assert model.model.training is False
    assert all(layer.training is False for layer in model.model.layers)
    assert all(layer.dropout.training is False for layer in model.model.layers)
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_qwen_checkpointing_fails_closed_without_hf_checkpoint_callable() -> None:
    production, model, prompt = _production_adapter(qwen=True, checkpointing=True)

    def incomplete_enable(**_: Any) -> None:
        model.model.gradient_checkpointing = True
        model.model._gradient_checkpointing_func = None

    model.model.gradient_checkpointing_enable = incomplete_enable
    with pytest.raises(ValueError, match="checkpoint contract"):
        production.forward(
            _batch(),
            prompt,
            readout=ReadoutSpec.gold_log_likelihood(),
        )
    assert model.model.gradient_checkpointing is False
    assert model.model.training is False


def test_qwen_checkpoint_scope_restores_absent_or_existing_callable_identity() -> None:
    absent_production, absent_model, absent_prompt = _production_adapter(
        qwen=True,
        checkpointing=True,
    )
    del absent_model.model._gradient_checkpointing_func
    absent_production.forward(
        _batch(),
        absent_prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )
    assert not hasattr(absent_model.model, "_gradient_checkpointing_func")

    existing_production, existing_model, existing_prompt = _production_adapter(
        qwen=True,
        checkpointing=True,
    )
    def original_callable(function: Any, *args: Any) -> Any:
        return function(*args)

    existing_model.model._gradient_checkpointing_func = original_callable
    existing_production.forward(
        _batch(),
        existing_prompt,
        readout=ReadoutSpec.gold_log_likelihood(),
    )
    assert existing_model.model._gradient_checkpointing_func is original_callable


def test_production_requires_bf16_weights_but_keeps_prompt_fp32() -> None:
    fp32_model = GraniteForCausalLM()
    fp32_whitebox = create_whitebox_adapter(GRANITE_MODEL_ID, fp32_model, TinyTokenizer())
    with pytest.raises(ValueError, match="BF16"):
        ProductionP0Adapter(fp32_whitebox)

    mixed_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    mixed_model.model.layers[0].linear.weight.data = (
        mixed_model.model.layers[0].linear.weight.data.float()
    )
    mixed_whitebox = create_whitebox_adapter(GRANITE_MODEL_ID, mixed_model, TinyTokenizer())
    with pytest.raises(ValueError, match="BF16"):
        ProductionP0Adapter(mixed_whitebox)

    quantized_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    quantized_model.model.register_parameter(
        "quantized_weight",
        torch.nn.Parameter(torch.ones(2, dtype=torch.int8), requires_grad=False),
    )
    quantized_whitebox = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        quantized_model,
        TinyTokenizer(),
    )
    with pytest.raises(ValueError, match="unquantized"):
        ProductionP0Adapter(quantized_whitebox)

    production, _model, prompt = _production_adapter()
    with pytest.raises(ValueError, match="soft prompt must use FP32"):
        production.forward(
            _batch(),
            prompt.to(dtype=torch.bfloat16),
            readout=ReadoutSpec.gold_log_likelihood(),
        )


def test_production_rejects_explicit_quantization_markers_and_packed_weights() -> None:
    marked_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    marked_model.is_quantized = True
    marked_whitebox = create_whitebox_adapter(GRANITE_MODEL_ID, marked_model, TinyTokenizer())
    with pytest.raises(ValueError, match="quantized"):
        ProductionP0Adapter(marked_whitebox)

    quantizer_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    quantizer_model.quantizer = object()
    quantizer_whitebox = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        quantizer_model,
        TinyTokenizer(),
    )
    with pytest.raises(ValueError, match="quantized"):
        ProductionP0Adapter(quantizer_whitebox)

    configured_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    configured_model.config.quantization_config = {"bits": 8}
    configured_whitebox = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        configured_model,
        TinyTokenizer(),
    )
    with pytest.raises(ValueError, match="quantized"):
        ProductionP0Adapter(configured_whitebox)

    packed_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    packed_model.model.layers[0].register_buffer(
        "qweight",
        torch.ones(7, 7, dtype=torch.int8),
    )
    packed_whitebox = create_whitebox_adapter(GRANITE_MODEL_ID, packed_model, TinyTokenizer())
    with pytest.raises(ValueError, match="packed quantization buffer"):
        ProductionP0Adapter(packed_whitebox)


def test_production_allows_ordinary_nonfloating_buffers_but_rejects_quantized_module() -> None:
    ordinary_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    ordinary_model.model.register_buffer("position_ids", torch.arange(8, dtype=torch.long))
    ordinary_whitebox = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        ordinary_model,
        TinyTokenizer(),
    )
    ProductionP0Adapter(ordinary_whitebox)

    class Linear8bitLt(torch.nn.Module):  # type: ignore[name-defined,misc]
        def forward(self, hidden: Any) -> Any:
            return hidden

    quantized_model = GraniteForCausalLM().to(dtype=torch.bfloat16)
    quantized_model.model.quantized_projection = Linear8bitLt()
    quantized_whitebox = create_whitebox_adapter(
        GRANITE_MODEL_ID,
        quantized_model,
        TinyTokenizer(),
    )
    with pytest.raises(ValueError, match="quantized module"):
        ProductionP0Adapter(quantized_whitebox)


def test_production_rechecks_bf16_contract_before_every_forward() -> None:
    production, model, prompt = _production_adapter()
    model.model.layers[-1].linear.weight.data = (
        model.model.layers[-1].linear.weight.data.float()
    )

    with pytest.raises(ValueError, match="BF16"):
        production.forward(
            _batch(),
            prompt,
            readout=ReadoutSpec.gold_log_likelihood(),
        )


def test_effective_central_prediction_uses_actual_bf16_rounding() -> None:
    from promptcontrollab.prompt_control_production_p0 import (
        effective_model_dtype_central_displacement,
    )

    state = torch.tensor([[1.0]], dtype=torch.bfloat16)
    nominal_delta = torch.tensor([[0.003]], dtype=torch.float32)
    gradient = torch.tensor([[2.0]], dtype=torch.float32)

    effective = effective_model_dtype_central_displacement(
        state,
        nominal_delta,
        gradient,
    )

    assert effective.positive.item() == 0.0
    assert effective.negative.item() == pytest.approx(-0.00390625)
    assert effective.central.item() == pytest.approx(0.001953125)
    assert effective.predicted_change == pytest.approx(0.00390625)
    assert effective.predicted_change != pytest.approx(
        float((gradient * nominal_delta).sum().item())
    )


def test_production_forward_does_not_change_legacy_whitebox_behavior() -> None:
    production, model, prompt = _production_adapter()
    batch = _batch(answer_tokens=(81,))
    readout = ReadoutSpec.choice_log_odds(81, (82, 83))
    legacy_before = production.whitebox.forward_soft_prompt(batch, prompt, readout=readout)

    production.forward(batch, prompt, readout=readout)
    legacy_after = production.whitebox.forward_soft_prompt(batch, prompt, readout=readout)

    assert legacy_after.readout_value == pytest.approx(legacy_before.readout_value)
    torch.testing.assert_close(legacy_after.logits, legacy_before.logits)
    assert model.model.forward_flags == [True, False, True]
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_direct_intervention_rejects_sequence_length_mismatch_before_projection() -> None:
    production, _model, prompt = _production_adapter()

    with pytest.raises(ValueError, match="exactly match"):
        production.forward(
            _batch(),
            prompt,
            readout=ReadoutSpec.gold_log_likelihood(),
            intervention=ExactTensorIntervention(
                path="direct",
                tensor=torch.zeros(1, 1, 7),
            ),
        )


def test_path_summary_rejects_nonfinite_signals_even_when_controls_are_marked_passed() -> None:
    production, _model, _prompt = _production_adapter()
    manifest = _ecqa_manifest()
    identity = production.bind_calibration_p0_item(
        manifest,
        manifest.pools["calibration_p0"][0],
    )
    passing = _path("direct", passed=True)
    item = summarize_item_paths(
        identity=identity,
        model_id=GRANITE_MODEL_ID,
        scale=0.005,
        direct=replace(passing, positive_readout_delta=float("nan")),
        propagated=_path("propagated", passed=True),
        finite_signals=True,
        prompt_gradient_nonzero=True,
    )

    assert item.direct_numerical_pass is False
    assert item.diagnostic_status == "INVALID"
