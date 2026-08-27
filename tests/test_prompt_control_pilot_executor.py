from __future__ import annotations

import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_to_numpy_converts_bfloat16_tensors_before_numpy() -> None:
    torch = pytest.importorskip("torch")
    from promptcontrollab.prompt_control_pilot_executor import _to_numpy

    converted = _to_numpy(torch.tensor([1.5, -2.0], dtype=torch.bfloat16))

    assert converted.dtype == np.float32
    np.testing.assert_allclose(converted, np.asarray([1.5, -2.0], dtype=np.float32))


@dataclass
class _Result:
    readout_value: float
    prompt_gradient: np.ndarray
    logits: np.ndarray
    states: dict[str, np.ndarray]
    state_gradients: dict[str, np.ndarray]
    loss: float
    shifted_pre_answer_index: int = 0


@dataclass
class _Batch:
    user_text: str
    assistant_gold: str
    input_ids: np.ndarray
    labels: np.ndarray
    target_start: int
    target_end: int


class _FakeAdapter:
    def __init__(
        self,
        model_id: str,
        *,
        routing: tuple[str, ...] = ("direct_path", "propagated_path"),
    ):
        self.model_id = model_id
        self.capabilities = type(
            "Capabilities",
            (),
            {
                "soft_prompt_gradient": True,
                "named_layer_states": True,
                "identity_and_noop_checks": True,
                "intervention_paths": routing,
            },
        )()
        self.state_groups = (
            ("full_attention", "deltanet") if "Qwen" in model_id else ("residual", "residual")
        )
        self.steps: list[dict[str, Any]] = []
        self.encoded: list[tuple[str, str]] = []

    def initialize_soft_prompt(self, *, prompt_length: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.normal(size=(prompt_length, 3)).astype(np.float32)

    def encode_supervised(self, user_text: str, assistant_gold: str) -> _Batch:
        self.encoded.append((user_text, assistant_gold))
        if assistant_gold in "ABCDE" and len(assistant_gold) == 1:
            target_ids = [101 + "ABCDE".index(assistant_gold)]
        else:
            target_ids = list(range(201, 201 + max(1, len(assistant_gold.split()))))
        input_ids = np.asarray([1, *target_ids], dtype=np.int64)
        labels = np.asarray([-100, *target_ids], dtype=np.int64)
        return _Batch(user_text, assistant_gold, input_ids, labels, 1, len(input_ids))

    def forward_soft_prompt(
        self,
        batch: _Batch,
        soft_prompt: np.ndarray,
        *,
        readout: object,
        intervention: object | None = None,
        compute_prompt_gradient: bool = True,
        compute_state_gradients: bool = False,
    ) -> _Result:
        self.steps.append({"batch": batch, "intervention": intervention, "readout": readout})
        value = float(np.mean(soft_prompt))
        gradient = np.ones_like(soft_prompt) * 0.01
        state = np.asarray([[[value, value * 0.5, -value]]])
        state_gradient = np.asarray([[[1.0, 0.0, 0.0]]])
        return _Result(
            value,
            gradient,
            np.asarray([[value, value + 1.0]]),
            {"layer.000": state, "layer.001": state + 0.1},
            (
                {"layer.000": state_gradient, "layer.001": state_gradient}
                if compute_state_gradients
                else {}
            ),
            loss=1.0 - value,
        )

    def check_intervention_controls(self, *args: object, **kwargs: object) -> object:
        return type(
            "Controls",
            (),
            {
                "identity_max_error": 0.0,
                "noop_max_error": 0.0,
                "positive_readout_delta": 0.1,
                "negative_readout_delta": -0.1,
            },
        )()


@dataclass(frozen=True)
class _Item:
    item_id: str
    prompt: str
    gold: str
    answer: str


def _manifest() -> object:
    pools = {
        "optimization": tuple(_Item(f"o{i}", f"q{i}", "A", "A") for i in range(16)),
        "selection": tuple(_Item(f"s{i}", f"q{i}", "A", "A") for i in range(8)),
        "p0": tuple(_Item(f"p{i}", f"q{i}", "A", "A") for i in range(2)),
        "crossfit": tuple(_Item(f"c{i}", f"q{i}", "A", "A") for i in range(4)),
        "pseudo_heldout": tuple(_Item(f"h{i}", f"q{i}", "A", "A") for i in range(4)),
    }
    return type(
        "Manifest",
        (),
        {"pools": pools, "generation": type("G", (), {"max_new_tokens": 8})()},
    )()


def _set_worker_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    canonical_evidence_dir: Path,
    model_id: str,
    attempt: int = 1,
    gpu_index: int = 2,
) -> tuple[Path, Path]:
    from promptcontrollab.prompt_control_hf import model_slug

    shard = Path(f"{canonical_evidence_dir}.workers") / model_slug(model_id)
    budget = canonical_evidence_dir / "runtime_budget.json"
    values = {
        "PCL_PILOT_MODEL_ID": model_id,
        "PCL_PILOT_EVIDENCE_DIR": str(shard),
        "PCL_PILOT_BUDGET_PATH": str(budget),
        "PCL_PILOT_EXECUTION_ATTEMPT": str(attempt),
        "PCL_PILOT_DEFER_OUTPUTS": "1",
        "PCL_PILOT_GPU_INDEX": str(gpu_index),
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return shard, budget


def test_checkpoint_selection_uses_earliest_exact_tie() -> None:
    from promptcontrollab.prompt_control_pilot_executor import select_best_checkpoint

    assert select_best_checkpoint({0: 2.0, 10: 1.0, 20: 1.0}) == 10


def _profile_spec(model_ids: str = "ibm-granite/granite-4.1-8b") -> Any:
    from dataclasses import asdict

    from promptcontrollab.prompt_control_pilot_runtime import FROZEN_SHARED_GPU_POLICY

    policy = {"mode": "shared_capacity", **asdict(FROZEN_SHARED_GPU_POLICY)}
    return type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "profile-only-pilot",
            "evidence_dir": None,
            "protocol_groups": {
                "models": {"ids": model_ids},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"prompt_length": 8, "seeds": "1101, 1102, 1103, 1104"},
                "runtime": {
                    "dtype": "bfloat16",
                    "quantization": "none",
                    "gpu_sharing": policy,
                },
            },
            "protocol_dict": lambda self: {"experiment_id": "profile-only-pilot"},
        },
    )()


def _profile_manifest(task: str) -> object:
    gold = "A" if task == "ecqa" else "solution\nFinal Answer: 1"
    pools = {
        "optimization": (
            _Item("short", "q", gold, "1"),
            _Item("first-longest", "longest-question", gold, "1"),
        ),
        "selection": (_Item("later-tie", "same-length-here", gold, "1"),),
        "p0": (),
        "crossfit": (),
        "pseudo_heldout": (),
    }
    return type("Manifest", (), {"pools": pools})()


class _ProfileAdapter(_FakeAdapter):
    def __init__(self, model_id: str) -> None:
        super().__init__(model_id)
        self.initializations: list[tuple[int, int]] = []
        self.forward_users: list[str] = []
        self.identity_error = 0.0
        self.noop_error = 0.0

    def initialize_soft_prompt(self, *, prompt_length: int, seed: int) -> np.ndarray:
        self.initializations.append((prompt_length, seed))
        return super().initialize_soft_prompt(prompt_length=prompt_length, seed=seed)

    def encode_supervised(self, user_text: str, assistant_gold: str) -> _Batch:
        self.encoded.append((user_text, assistant_gold))
        target_ids = (
            [101 + "ABCDE".index(assistant_gold)]
            if assistant_gold in "ABCDE" and len(assistant_gold) == 1
            else list(range(201, 201 + max(1, len(assistant_gold.split()))))
        )
        prefix = [1] * max(1, len(user_text))
        input_ids = np.asarray([*prefix, *target_ids], dtype=np.int64)
        labels = np.asarray([-100] * len(prefix) + target_ids, dtype=np.int64)
        return _Batch(
            user_text,
            assistant_gold,
            input_ids,
            labels,
            len(prefix),
            len(input_ids),
        )

    def forward_soft_prompt(self, batch: _Batch, *args: Any, **kwargs: Any) -> _Result:
        self.forward_users.append(batch.user_text)
        return super().forward_soft_prompt(batch, *args, **kwargs)

    def check_intervention_controls(self, *args: object, **kwargs: object) -> object:
        return type(
            "Controls",
            (),
            {
                "identity_max_error": self.identity_error,
                "noop_max_error": self.noop_error,
                "positive_readout_delta": 0.1,
                "negative_readout_delta": -0.1,
            },
        )()


def _tokenizer_profile_manifest(task: str) -> object:
    gold = "A" if task == "ecqa" else "solution\nFinal Answer: 1"
    return type(
        "Manifest",
        (),
        {
            "pools": {
                "optimization": (_Item("first", f"{task}-first", gold, "1"),),
                "selection": (_Item("second", f"{task}-second", gold, "1"),),
                "p0": (),
                "crossfit": (),
                "pseudo_heldout": (),
            }
        },
    )()


class _TokenizerSpecificProfileAdapter(_ProfileAdapter):
    def __init__(self, model_id: str, sequence_lengths: dict[str, int]) -> None:
        super().__init__(model_id)
        self.sequence_lengths = sequence_lengths

    def encode_supervised(self, user_text: str, assistant_gold: str) -> _Batch:
        self.encoded.append((user_text, assistant_gold))
        target_ids = (
            [101 + "ABCDE".index(assistant_gold)]
            if assistant_gold in "ABCDE" and len(assistant_gold) == 1
            else list(range(201, 201 + max(1, len(assistant_gold.split()))))
        )
        total_length = self.sequence_lengths.get(user_text, max(2, len(user_text)))
        prefix_length = max(1, total_length - len(target_ids))
        input_ids = np.asarray([*([1] * prefix_length), *target_ids], dtype=np.int64)
        labels = np.asarray([-100] * prefix_length + target_ids, dtype=np.int64)
        return _Batch(
            user_text,
            assistant_gold,
            input_ids,
            labels,
            prefix_length,
            len(input_ids),
        )


def test_runtime_profile_is_real_isolated_allowlisted_and_deterministic(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_executor import profile_model_runtime

    mib = 1024 * 1024
    spec = _profile_spec()
    before = deepcopy(spec.protocol_groups)
    adapter = _ProfileAdapter("ibm-granite/granite-4.1-8b")
    reset_calls: list[int] = []
    sync_calls: list[int] = []
    allocated = iter((10 * mib, 20 * mib))
    reserved = iter((12 * mib, 24 * mib))
    clock = iter((10.0, 12.0, 20.0, 23.5))

    result = profile_model_runtime(
        spec,
        "ibm-granite/granite-4.1-8b",
        adapter_session_factory=lambda _: nullcontext(adapter),
        manifests={"ecqa": _profile_manifest("ecqa"), "math": _profile_manifest("math")},
        gpu_index=2,
        runtime_profile_root=tmp_path / "runtime_profiles",
        reset_peak_memory=lambda index: reset_calls.append(index),
        synchronize=lambda index: sync_calls.append(index),
        peak_allocated_bytes=lambda index: next(allocated),
        peak_reserved_bytes=lambda index: next(reserved),
        clock=lambda: next(clock),
    )

    profile_path = tmp_path / "runtime_profiles" / "granite" / "profile.json"
    assert profile_path.is_file()
    assert result == json.loads(profile_path.read_text(encoding="utf-8"))
    assert set(result) == {
        "model_id",
        "software_environment",
        "gpu_index",
        "memory_policy",
        "tasks",
        "peak_allocated_mib",
        "peak_reserved_mib",
        "elapsed_seconds",
        "identity_max_error",
        "finite",
        "eligible",
        "reason",
    }
    assert set(result["software_environment"]) == {
        "python",
        "pytorch",
        "transformers",
        "cuda",
        "dtype",
        "quantization",
    }
    assert [row["task"] for row in result["tasks"]] == ["ecqa", "math"]
    assert all(
        set(row)
        == {
            "task",
            "peak_allocated_mib",
            "peak_reserved_mib",
            "elapsed_seconds",
            "identity_max_error",
            "finite",
            "eligible",
            "reason",
        }
        for row in result["tasks"]
    )
    assert result["peak_allocated_mib"] == 20.0
    assert result["peak_reserved_mib"] == 24.0
    assert result["elapsed_seconds"] == 5.5
    assert result["identity_max_error"] == 0.0
    assert result["finite"] is True
    assert result["eligible"] is True
    assert result["reason"] == "eligible"
    assert adapter.initializations == [(8, 1101), (8, 1101)]
    assert adapter.forward_users == ["longest-question", "longest-question"]
    assert reset_calls == [2, 2]
    assert sync_calls == [2, 2]
    assert spec.protocol_groups == before
    assert not (tmp_path / "records.jsonl").exists()
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "evidence").exists()
    serialized = json.dumps(result)
    for forbidden in (
        "first-longest",
        "longest-question",
        "answer",
        "loss",
        "readout",
        "gradient",
        "hidden_state",
        "process_handle",
        "attempt",
    ):
        assert forbidden not in serialized


def test_runtime_profile_selects_longest_items_per_model_tokenizer_and_task(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_hf import (
        GRANITE_MODEL_ID,
        MINISTRAL_MODEL_ID,
        QWEN_MODEL_ID,
    )
    from promptcontrollab.prompt_control_pilot_executor import profile_model_runtime

    models = (GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID)
    lengths = {
        GRANITE_MODEL_ID: {
            "ecqa-first": 60,
            "ecqa-second": 30,
            "math-first": 20,
            "math-second": 70,
        },
        MINISTRAL_MODEL_ID: {
            "ecqa-first": 25,
            "ecqa-second": 55,
            "math-first": 65,
            "math-second": 35,
        },
        QWEN_MODEL_ID: {
            "ecqa-first": 50,
            "ecqa-second": 50,
            "math-first": 20,
            "math-second": 40,
        },
    }
    expected = {
        GRANITE_MODEL_ID: ["ecqa-first", "math-second"],
        MINISTRAL_MODEL_ID: ["ecqa-second", "math-first"],
        QWEN_MODEL_ID: ["ecqa-first", "math-second"],
    }
    spec = _profile_spec(", ".join(models))

    for gpu_index, model_id in enumerate(models):
        adapter = _TokenizerSpecificProfileAdapter(model_id, lengths[model_id])
        clock = iter((0.0, 1.0, 2.0, 3.0))
        result = profile_model_runtime(
            spec,
            model_id,
            adapter_session_factory=lambda _, current=adapter: nullcontext(current),
            manifests={
                "ecqa": _tokenizer_profile_manifest("ecqa"),
                "math": _tokenizer_profile_manifest("math"),
            },
            gpu_index=gpu_index,
            runtime_profile_root=tmp_path / "runtime_profiles",
            reset_peak_memory=lambda index: None,
            synchronize=lambda index: None,
            peak_allocated_bytes=lambda index: 1024 * 1024,
            peak_reserved_bytes=lambda index: 1024 * 1024,
            clock=clock.__next__,
        )

        assert result["eligible"] is True
        assert adapter.forward_users == expected[model_id]


@pytest.mark.parametrize(
    ("failure", "expected_reason"),
    [
        ("memory_cap", "memory_cap_exceeded"),
        ("nonfinite", "non_finite_values"),
        ("zero_gradient", "zero_prompt_gradient"),
        ("missing_states", "missing_named_states"),
        ("identity", "identity_or_noop_failed"),
        ("noop", "identity_or_noop_failed"),
    ],
)
def test_runtime_profile_fails_closed_without_changing_configuration(
    tmp_path: Path,
    failure: str,
    expected_reason: str,
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import profile_model_runtime

    class FailingAdapter(_ProfileAdapter):
        def forward_soft_prompt(self, *args: Any, **kwargs: Any) -> _Result:
            result = super().forward_soft_prompt(*args, **kwargs)
            if failure == "nonfinite":
                result.logits[:] = np.nan
            elif failure == "zero_gradient":
                result.prompt_gradient[:] = 0.0
            elif failure == "missing_states":
                result.states.pop("layer.001")
            return result

    mib = 1024 * 1024
    spec = _profile_spec()
    before = deepcopy(spec.protocol_groups)
    adapter = FailingAdapter("ibm-granite/granite-4.1-8b")
    if failure == "identity":
        adapter.identity_error = 2e-5
    if failure == "noop":
        adapter.noop_error = 2e-5
    peak_reserved = 45057 if failure == "memory_cap" else 1024

    result = profile_model_runtime(
        spec,
        "ibm-granite/granite-4.1-8b",
        adapter_session_factory=lambda _: nullcontext(adapter),
        manifests={"ecqa": _profile_manifest("ecqa"), "math": _profile_manifest("math")},
        gpu_index=1,
        runtime_profile_root=tmp_path / "runtime_profiles",
        reset_peak_memory=lambda index: None,
        synchronize=lambda index: None,
        peak_allocated_bytes=lambda index: 512 * mib,
        peak_reserved_bytes=lambda index: peak_reserved * mib,
        clock=iter((0.0, 1.0, 2.0, 3.0)).__next__,
    )

    assert result["eligible"] is False
    assert result["reason"] == expected_reason
    assert spec.protocol_groups == before
    assert adapter.initializations == [(8, 1101), (8, 1101)]
    assert not (tmp_path / "records.jsonl").exists()
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("exception_type", "failure_message", "expected_reason"),
    [
        (
            RuntimeError,
            "the public Torch process memory-cap getter is unavailable",
            "memory_cap_unavailable",
        ),
        (RuntimeError, "model loader failed before adapter creation", "adapter_session_failed"),
        (OSError, "local model files became unreadable", "adapter_session_failed"),
        (ImportError, "optional loader dependency is unavailable", "adapter_session_failed"),
    ],
)
def test_runtime_profile_records_session_failure_without_adapter_evidence(
    tmp_path: Path,
    exception_type: type[Exception],
    failure_message: str,
    expected_reason: str,
) -> None:
    from contextlib import contextmanager

    from promptcontrollab.prompt_control_pilot_executor import profile_model_runtime

    @contextmanager
    def rejected_session(_model_id: str) -> Any:
        raise exception_type(f"{failure_message}; external handle 123")
        yield  # pragma: no cover - context-manager typing only

    result = profile_model_runtime(
        _profile_spec(),
        "ibm-granite/granite-4.1-8b",
        adapter_session_factory=rejected_session,
        manifests={"ecqa": _profile_manifest("ecqa"), "math": _profile_manifest("math")},
        gpu_index=3,
        runtime_profile_root=tmp_path / "runtime_profiles",
        reset_peak_memory=lambda index: pytest.fail("probe must not start"),
        synchronize=lambda index: pytest.fail("probe must not start"),
        peak_allocated_bytes=lambda index: pytest.fail("probe must not start"),
        peak_reserved_bytes=lambda index: pytest.fail("probe must not start"),
    )

    assert result["eligible"] is False
    assert result["finite"] is False
    assert result["reason"] == expected_reason
    assert result["peak_allocated_mib"] is None
    assert result["peak_reserved_mib"] is None
    assert result["identity_max_error"] is None
    assert [row["task"] for row in result["tasks"]] == ["ecqa", "math"]
    assert all(row["reason"] == expected_reason for row in result["tasks"])
    assert "external handle" not in json.dumps(result)
    assert (tmp_path / "runtime_profiles" / "granite" / "profile.json").is_file()
    assert not (tmp_path / "records.jsonl").exists()
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("exception_type", [AssertionError, KeyboardInterrupt, SystemExit])
def test_runtime_profile_does_not_swallow_programming_errors_or_interrupts(
    tmp_path: Path,
    exception_type: type[BaseException],
) -> None:
    from contextlib import contextmanager

    from promptcontrollab.prompt_control_pilot_executor import profile_model_runtime

    @contextmanager
    def rejected_session(_model_id: str) -> Any:
        raise exception_type("must propagate")
        yield  # pragma: no cover - context-manager typing only

    with pytest.raises(exception_type, match="must propagate"):
        profile_model_runtime(
            _profile_spec(),
            "ibm-granite/granite-4.1-8b",
            adapter_session_factory=rejected_session,
            manifests={"ecqa": _profile_manifest("ecqa"), "math": _profile_manifest("math")},
            gpu_index=3,
            runtime_profile_root=tmp_path / "runtime_profiles",
            reset_peak_memory=lambda index: pytest.fail("probe must not start"),
            synchronize=lambda index: pytest.fail("probe must not start"),
            peak_allocated_bytes=lambda index: pytest.fail("probe must not start"),
            peak_reserved_bytes=lambda index: pytest.fail("probe must not start"),
        )

    assert not (tmp_path / "runtime_profiles").exists()


def test_ecqa_readout_uses_item_gold_against_all_other_template_target_tokens() -> None:
    from promptcontrollab.prompt_control_pilot_executor import build_item_readout

    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    item = _Item("choice", "which option?", "C", "C")

    readout = build_item_readout(adapter, item, task="ecqa")

    assert readout.kind == "choice_log_odds"
    assert readout.gold_token_id == 103
    assert readout.contrast_token_ids == (101, 102, 104, 105)
    assert adapter.encoded == [("which option?", label) for label in "ABCDE"]


def test_ecqa_readout_fails_if_any_official_template_target_is_not_one_token() -> None:
    from promptcontrollab.prompt_control_pilot_executor import build_item_readout

    class SplitLabelAdapter(_FakeAdapter):
        def encode_supervised(self, user_text: str, assistant_gold: str) -> _Batch:
            batch = super().encode_supervised(user_text, assistant_gold)
            if assistant_gold != "B":
                return batch
            return _Batch(
                user_text,
                assistant_gold,
                np.asarray([1, 102, 202]),
                np.asarray([-100, 102, 202]),
                1,
                3,
            )

    with pytest.raises(ValueError, match="single official-template target token"):
        build_item_readout(
            SplitLabelAdapter("ibm-granite/granite-4.1-8b"),
            _Item("choice", "which option?", "A", "A"),
            task="ecqa",
        )


def test_training_recipe_runs_frozen_updates_and_can_resume(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        FrozenTrainingRecipe,
        train_soft_prompt,
    )

    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    recipe = FrozenTrainingRecipe(updates=4, checkpoint_steps=(0, 2, 4), effective_batch_size=2)
    checkpoint = tmp_path / "resume.json"
    first = train_soft_prompt(
        adapter, _manifest(), seed=1101, recipe=recipe, resume_path=checkpoint
    )
    second = train_soft_prompt(
        adapter, _manifest(), seed=1101, recipe=recipe, resume_path=checkpoint
    )

    assert first.best_step in {0, 2, 4}
    assert second.resumed is True
    assert second.updates_completed == 4
    assert first.prompt.dtype == np.float32


def test_training_parallel_microbatches_preserve_the_frozen_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        FrozenTrainingRecipe,
        train_soft_prompt,
    )

    recipe = FrozenTrainingRecipe(
        updates=2,
        checkpoint_steps=(0, 1, 2),
        effective_batch_size=4,
    )
    monkeypatch.setenv("PCL_PILOT_MICROBATCH_PARALLELISM", "1")
    serial = train_soft_prompt(
        _FakeAdapter("ibm-granite/granite-4.1-8b"),
        _manifest(),
        seed=1101,
        recipe=recipe,
    )
    monkeypatch.setenv("PCL_PILOT_MICROBATCH_PARALLELISM", "2")
    parallel = train_soft_prompt(
        _FakeAdapter("ibm-granite/granite-4.1-8b"),
        _manifest(),
        seed=1101,
        recipe=recipe,
    )

    np.testing.assert_allclose(parallel.prompt, serial.prompt)
    assert parallel.best_step == serial.best_step
    assert parallel.selection_losses == serial.selection_losses


def test_item_loss_contract_stores_total_nll_and_mean_loss_normalizes_once() -> None:
    from promptcontrollab.prompt_control_hf import ReadoutSpec
    from promptcontrollab.prompt_control_pilot_executor import _item_losses, _mean_loss

    class VariableLossAdapter(_FakeAdapter):
        def forward_soft_prompt(self, batch: _Batch, *args: Any, **kwargs: Any) -> _Result:
            result = super().forward_soft_prompt(batch, *args, **kwargs)
            token_count = int((batch.labels != -100).sum())
            result.loss = 2.0 if token_count == 1 else 4.0
            return result

    adapter = VariableLossAdapter("ibm-granite/granite-4.1-8b")
    items = (
        _Item("one", "q1", "answer", "answer"),
        _Item("three", "q2", "answer with three", "answer with three"),
    )
    prompt = adapter.initialize_soft_prompt(prompt_length=8, seed=1101)
    readout = ReadoutSpec.gold_log_likelihood()

    total_nll, counts = _item_losses(adapter, items, prompt, readout)

    assert counts == (1, 3)
    assert total_nll == (2.0, 12.0)
    assert _mean_loss(adapter, items, prompt, readout) == 3.0


def test_completed_run_requires_explicit_total_nll_unit(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from promptcontrollab.prompt_control_pilot_executor import _read_completed_losses

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "result.json").write_text(
        json.dumps({"item_losses": [2.0], "token_counts": [2]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="assistant_total_nll"):
        _read_completed_losses(SimpleNamespace(root=tmp_path), "run")


def test_failed_run_has_one_retry_while_preempted_run_resumes() -> None:
    from promptcontrollab.prompt_control_evidence import RunLifecycleStatus
    from promptcontrollab.prompt_control_pilot_executor import should_attempt_run

    assert should_attempt_run(RunLifecycleStatus.FAILED, attempts=1)
    assert not should_attempt_run(RunLifecycleStatus.FAILED, attempts=2)
    assert should_attempt_run(RunLifecycleStatus.PREEMPTED, attempts=2)
    assert not should_attempt_run(RunLifecycleStatus.COMPLETE, attempts=0)


def test_p0_gate_and_qwen_routing_are_separate() -> None:
    from promptcontrollab.prompt_control_pilot_executor import run_p0

    granite_adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    granite = run_p0(granite_adapter, _manifest(), task="ecqa")
    qwen = run_p0(
        _FakeAdapter("Qwen/Qwen3.5-9B", routing=("full_attention", "deltanet")),
        _manifest(),
        task="math",
    )

    assert granite.valid
    assert set(granite.routing) == {"factorial", "controls"}
    assert any(
        isinstance(step["intervention"], tuple) and len(step["intervention"]) == 2
        for step in granite_adapter.steps
    )
    assert {step["readout"].kind for step in granite_adapter.steps} == {"choice_log_odds"}
    assert {row["item_id"] for row in granite.routing["factorial"]["measurements"]} == {"p0", "p1"}
    assert {row["item_id"] for row in granite.routing["controls"]} == {"p0", "p1"}
    assert set(qwen.routing) == {"full_attention", "deltanet"}
    assert "factorial" not in qwen.routing
    assert {row["item_id"] for row in qwen.routing["full_attention"]["readouts"]} == {"p0", "p1"}


def test_scale_probe_selects_one_scale_jointly_across_both_tasks() -> None:
    from promptcontrollab.prompt_control_pilot_executor import select_joint_p0_scale

    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    selected = select_joint_p0_scale(
        adapter,
        {"ecqa": _manifest(), "math": _manifest()},
        seed=1101,
    )
    assert selected == 0.05
    assert {step["readout"].kind for step in adapter.steps} == {
        "choice_log_odds",
        "gold_log_likelihood",
    }


def test_all_unordered_eligible_pairs_are_kept() -> None:
    from promptcontrollab.prompt_control_pilot_executor import eligible_run_pairs

    baseline = [1.0] * 400
    close = [1.0 + (0.01 if index % 2 else -0.01) for index in range(400)]
    far = [2.0 + (0.01 if index % 2 else -0.01) for index in range(400)]
    losses = {
        1101: (baseline, [2] * 400),
        1102: (close, [2] * 400),
        1103: (far, [2] * 400),
    }
    pairs = eligible_run_pairs(losses)
    assert pairs == ((1101, 1102),)


def test_frozen_40_item_tost_is_marked_structurally_underpowered() -> None:
    from promptcontrollab.prompt_control_pilot_executor import assess_equivalence_design

    boundary = assess_equivalence_design(40)

    assert boundary["structurally_underpowered_equivalence_gate"] is True
    assert int(boundary["minimum_possible_item_count"]) > 250
    assert boundary["pair_dependent_analysis_enabled"] is False


def test_repair_arms_call_real_steps_with_matched_budget() -> None:
    from promptcontrollab.prompt_control_pilot_executor import run_repair_arms

    calls: list[tuple[str, int, float, float]] = []

    def train(arm: str, updates: int, learning_rate: float, strength: float) -> dict[str, object]:
        calls.append((arm, updates, learning_rate, strength))
        return {"arm": arm, "updates": updates}

    output = run_repair_arms(
        failure_outcomes={"control": False},
        random_draw=0.6,
        train=train,
    )
    assert set(output) == {"selected", "random", "wrong"}
    assert {call[1] for call in calls} == {25}
    assert {call[2] for call in calls} == {0.03}
    assert {call[3] for call in calls} == {0.10}


def test_cf_ped_analysis_runs_frozen_prompt_counts_and_fail_closed_gates() -> None:
    from promptcontrollab.prompt_control_pilot_executor import run_cf_ped_analysis

    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    prompt = adapter.initialize_soft_prompt(prompt_length=8, seed=1101)
    result = run_cf_ped_analysis(
        adapter,
        _manifest(),
        trained_prompt=prompt,
        scale=0.01,
        seed=1101,
        task="ecqa",
    )

    assert result["calibration_prompt_count"] == 32
    assert result["evaluation_prompt_count"] == 32
    assert result["selected_rank"] in {1, 2, 3}
    assert result["ig"]["orders"] == [8, 16, 32, 64]
    assert result["scientific_status"] == "INCONCLUSIVE"
    assert result["operating_point_gate"] in {"PASS", "FAIL", "UNCERTAIN"}
    assert result["multi_position_gate"] == "UNCERTAIN"
    assert result["rank_selection"]["method"] == "nested_calibration_crossfit_one_se"
    assert result["rank_selection"]["folds"] == 5
    assert result["prediction"]["training_prompt_count"] == 16
    assert result["prediction"]["heldout_prompt_count"] == 16
    assert result["prediction"]["alpha_selection_folds"] == 5
    assert result["prediction"]["norm_only_selected_alpha"] in {
        10.0**power for power in range(-4, 5)
    }
    assert len(result["prediction"]["matched_rank_random_selected_alphas"]) == 32
    assert result["prediction"]["matched_rank_random_aggregation"] == "per_item_median"
    assert set(result["operating_point_metrics"]) == {
        "minimum_subspace_overlap",
        "minimum_readout_change_sign_agreement",
        "maximum_transfer_mae_degradation",
    }
    assert all(value is not None for value in result["operating_point_metrics"].values())
    assert result["multi_position_metrics"]["availability"] == "UNCERTAIN"
    assert {step["readout"].kind for step in adapter.steps} == {"choice_log_odds"}


def test_rank_selection_crossfits_only_inside_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from promptcontrollab import prompt_control_pilot_executor as executor

    rng = np.random.default_rng(7)
    calibration = rng.normal(size=(32, 6))
    original = executor.fit_empirical_subspace
    fitted_row_counts: list[int] = []

    def traced_fit(matrix: object, **kwargs: object) -> object:
        fitted_row_counts.append(int(np.asarray(matrix).shape[0]))
        return original(matrix, **kwargs)

    monkeypatch.setattr(executor, "fit_empirical_subspace", traced_fit)

    selection = executor._select_rank_nested_crossfit(calibration)

    assert selection.fold_count == 5
    assert selection.selected_rank in {1, 2, 4}
    assert {candidate.rank for candidate in selection.candidates} == {1, 2, 4}
    assert fitted_row_counts
    assert set(fitted_row_counts) <= {25, 26}
    assert 32 not in fitted_row_counts


def test_ridge_alpha_selection_never_reads_the_report_half() -> None:
    from promptcontrollab.prompt_control_pilot_executor import _fit_train_half_predictor

    rows = []
    for index in range(32):
        value = float(index)
        rows.append(
            {
                "within_first_order": value,
                "outside_first_order": float(index % 3),
                "state_norm_start": value + 1.0,
                "state_norm_end": 2.0 * value + 1.0,
                "prompt_norm": float(index % 5),
                "spectral_tail": float(index % 7),
            }
        )
    training_targets = [2.0 + 0.5 * float(index) for index in range(16)]
    ordinary_report = [10.0 + float(index) for index in range(16)]
    adversarial_report = [10_000.0 * (-1.0 if index % 2 else 1.0) for index in range(16)]

    ordinary = _fit_train_half_predictor(
        rows,
        [*training_targets, *ordinary_report],
        rank=4,
    )
    adversarial = _fit_train_half_predictor(
        rows,
        [*training_targets, *adversarial_report],
        rank=4,
    )

    assert ordinary.selected_alpha == adversarial.selected_alpha
    assert ordinary.heldout_predictions == pytest.approx(adversarial.heldout_predictions)
    assert ordinary.training_count == ordinary.heldout_count == 16
    assert ordinary.fold_count == 5


def test_norm_only_baseline_is_a_fitted_train_half_predictor() -> None:
    from promptcontrollab.prompt_control_pilot_executor import _fit_train_half_predictor

    rows = [{"prompt_norm": float(index)} for index in range(32)]
    targets = [3.0 + 2.0 * row["prompt_norm"] for row in rows]

    fitted = _fit_train_half_predictor(
        rows,
        targets,
        rank=1,
        feature_names=("prompt_norm",),
    )

    assert fitted.heldout_predictions == pytest.approx(targets[16:], abs=0.01)
    assert fitted.heldout_predictions != pytest.approx(
        tuple(row["prompt_norm"] for row in rows[16:])
    )


def test_complete_scored_position_gradients_enable_multi_position_gate() -> None:
    from promptcontrollab.prompt_control_pilot_executor import run_cf_ped_analysis

    class CompletePositionAdapter(_FakeAdapter):
        def forward_soft_prompt(self, *args: Any, **kwargs: Any) -> _Result:
            result = super().forward_soft_prompt(*args, **kwargs)
            first = next(iter(result.states.values()))
            second = next(reversed(result.states.values()))
            result.states = {
                "layer.000": np.repeat(first, 2, axis=1),
                "layer.001": np.repeat(second, 2, axis=1),
            }
            aggregate = np.asarray([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
            result.state_gradients = {"layer.000": aggregate, "layer.001": aggregate}
            tokenwise = np.zeros((2, 1, 2, 3), dtype=float)
            tokenwise[0, 0, 0, 0] = 0.5
            tokenwise[1, 0, 1, 0] = 0.5
            result.scored_position_indices = (0, 1)  # type: ignore[attr-defined]
            result.scored_position_state_gradients = {  # type: ignore[attr-defined]
                "layer.000": tokenwise,
                "layer.001": tokenwise,
            }
            return result

    adapter = CompletePositionAdapter("ibm-granite/granite-4.1-8b")
    prompt = adapter.initialize_soft_prompt(prompt_length=8, seed=1101)

    result = run_cf_ped_analysis(
        adapter,
        _manifest(),
        trained_prompt=prompt,
        scale=0.01,
        seed=1101,
        task="math",
    )

    assert result["multi_position_metrics"]["availability"] == "AVAILABLE"
    assert result["multi_position_metrics"]["sign_agreement"] is not None
    assert result["multi_position_metrics"]["median_within_share_difference"] is not None
    assert result["multi_position_metrics"]["cumulative_outside_fraction"] is not None
    assert result["multi_position_gate"] in {"PASS", "FAIL"}


def test_executor_writes_internal_store_and_keeps_pilot_inconclusive(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "fake-pilot",
            "evidence_dir": tmp_path / "evidence",
            "protocol_groups": {
                "models": {"ids": "ibm-granite/granite-4.1-8b"},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "fake-pilot"},
        },
    )()
    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    dependencies = PilotExecutionDependencies(
        prepare_model=lambda model_id: None,
        acquire_adapter=lambda model_id: adapter,
        load_manifest=lambda task: _manifest(),
    )

    result = execute_pilot(spec, dependencies=dependencies)

    assert result.scientific_status == "INCONCLUSIVE"
    protocol = json.loads((tmp_path / "evidence" / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["pilot_manifests"]["ecqa"]["pools"]["p0"][0]["item_id"] == "p0"
    assert protocol["pilot_manifests"]["math"]["pools"]["pseudo_heldout"][0]["item_id"] == "h0"
    assert protocol["random_streams"] == {
        "data_split_seed": None,
        "training_seeds": [1101],
        "p0_seed": 1101,
        "scale_direction_seed": 6101,
        "cf_ped_seed_source": "left_run_seed",
        "operating_point_seed_offsets": [10000, 20000],
        "repair_draw_rule": "deterministic_model_task_arithmetic",
    }
    status = json.loads((tmp_path / "evidence" / "pilot_status.json").read_text(encoding="utf-8"))
    assert status["scientific_status"] == "INCONCLUSIVE"
    records_text = (tmp_path / "evidence" / "records.jsonl").read_text(encoding="utf-8")
    assert records_text.strip()
    records = [json.loads(line) for line in records_text.splitlines() if line.strip()]
    metadata = [record["payload"] for record in records if record["event"] == "RUNTIME_METADATA"]
    assert len(metadata) == 1
    assert set(metadata[0]) == {
        "model_id",
        "tokenizer_name",
        "tokenizer_version",
        "chat_template_name",
        "chat_template_version",
        "environment",
        "capabilities",
    }
    assert set(metadata[0]["environment"]) == {
        "python",
        "pytorch",
        "transformers",
        "cuda",
        "gpu",
        "dtype",
        "quantization",
    }
    from promptcontrollab.prompt_control_pilot_executor import summarize_internal_evidence

    aggregate = summarize_internal_evidence(tmp_path / "evidence")
    assert aggregate["model_environments"] == metadata
    assert str(tmp_path) not in json.dumps(aggregate)


def test_single_model_worker_writes_only_its_private_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    granite = "ibm-granite/granite-4.1-8b"
    qwen = "Qwen/Qwen3.5-9B"
    evidence_dir = tmp_path / "canonical-evidence"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "isolated-worker-pilot",
            "evidence_dir": evidence_dir,
            "protocol_groups": {
                "models": {"ids": f"{granite}, {qwen}"},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "isolated-worker-pilot"},
        },
    )()
    prepared: list[str] = []
    dependencies = PilotExecutionDependencies(
        prepare_model=prepared.append,
        acquire_adapter=lambda model_id: _FakeAdapter(model_id),
        load_manifest=lambda task: _manifest(),
    )

    shard, budget = _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=evidence_dir,
        model_id=granite,
        attempt=1,
    )
    result = execute_pilot(spec, dependencies=dependencies)

    shard_status = json.loads((shard / "pilot_status.json").read_text(encoding="utf-8"))
    assert prepared == [granite]
    assert result.lifecycle_status == "COMPLETE"
    assert result.evidence_dir == shard
    assert shard_status["lifecycle_status"] == "COMPLETE"
    assert {(run["model_id"], run["lifecycle_status"]) for run in shard_status["runs"]} == {
        (granite, "COMPLETE")
    }
    assert not evidence_dir.joinpath("protocol.json").exists()
    assert not budget.exists()

    records = [
        json.loads(line)
        for line in (shard / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {record["model_id"] for record in records} == {granite}
    runtime = [record for record in records if record["event"] == "RUNTIME_METADATA"]
    p0 = [record for record in records if record["event"] == "P0"]
    assert {record["execution_attempt"] for record in runtime} == {1}
    assert all("execution_attempt" not in record for record in p0)
    protocol = json.loads((shard / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["worker_scope"]["model_id"] == granite
    assert "execution_attempt" not in protocol["worker_scope"]


def test_single_model_worker_rejects_model_outside_frozen_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    evidence_dir = tmp_path / "evidence"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "invalid-worker-pilot",
            "evidence_dir": evidence_dir,
            "protocol_groups": {
                "models": {"ids": "ibm-granite/granite-4.1-8b"},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "invalid-worker-pilot"},
        },
    )()
    _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=evidence_dir,
        model_id="ibm-granite/granite-4.1-8b",
    )
    monkeypatch.setenv("PCL_PILOT_MODEL_ID", "unknown/model")

    with pytest.raises(ValueError, match="PCL_PILOT_MODEL_ID"):
        execute_pilot(
            spec,
            dependencies=PilotExecutionDependencies(
                prepare_model=lambda model_id: None,
                acquire_adapter=lambda model_id: _FakeAdapter(model_id),
                load_manifest=lambda task: _manifest(),
            ),
        )

    assert not evidence_dir.exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("PCL_PILOT_EXECUTION_ATTEMPT", "2", "EXECUTION_ATTEMPT"),
        ("PCL_PILOT_EXECUTION_ATTEMPT", "-1", "EXECUTION_ATTEMPT"),
        ("PCL_PILOT_DEFER_OUTPUTS", "0", "DEFER_OUTPUTS"),
        ("PCL_PILOT_GPU_INDEX", "gpu-2", "GPU_INDEX"),
        ("PCL_PILOT_GPU_INDEX", "-1", "GPU_INDEX"),
    ],
)
def test_worker_rejects_invalid_internal_scalar_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
    message: str,
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    model_id = "ibm-granite/granite-4.1-8b"
    canonical = tmp_path / "canonical"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "invalid-worker-overrides",
            "evidence_dir": canonical,
            "protocol_groups": {
                "models": {"ids": model_id},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "invalid-worker-overrides"},
        },
    )()
    _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=canonical,
        model_id=model_id,
    )
    monkeypatch.setenv(field, value)

    with pytest.raises(ValueError, match=message):
        execute_pilot(
            spec,
            dependencies=PilotExecutionDependencies(
                prepare_model=lambda selected: None,
                acquire_adapter=lambda selected: _FakeAdapter(selected),
                load_manifest=lambda task: _manifest(),
            ),
        )

    assert not canonical.exists()
    assert not Path(f"{canonical}.workers").exists()


@pytest.mark.parametrize("override", ["evidence", "budget"])
def test_worker_rejects_paths_outside_supervisor_owned_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: str,
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    model_id = "ibm-granite/granite-4.1-8b"
    canonical = tmp_path / "canonical"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "invalid-worker-paths",
            "evidence_dir": canonical,
            "protocol_groups": {
                "models": {"ids": model_id},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "invalid-worker-paths"},
        },
    )()
    _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=canonical,
        model_id=model_id,
    )
    if override == "evidence":
        monkeypatch.setenv("PCL_PILOT_EVIDENCE_DIR", str(tmp_path / "foreign" / "granite"))
    else:
        monkeypatch.setenv("PCL_PILOT_BUDGET_PATH", str(tmp_path / "foreign-budget.json"))

    with pytest.raises(ValueError, match=r"EVIDENCE_DIR|BUDGET_PATH"):
        execute_pilot(
            spec,
            dependencies=PilotExecutionDependencies(
                prepare_model=lambda selected: None,
                acquire_adapter=lambda selected: _FakeAdapter(selected),
                load_manifest=lambda task: _manifest(),
            ),
        )


def test_worker_lock_is_model_scoped_and_never_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_pilot_executor as executor

    model_id = "ibm-granite/granite-4.1-8b"
    canonical = tmp_path / "canonical"
    shard, _ = _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=canonical,
        model_id=model_id,
    )
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "worker-lock",
            "evidence_dir": canonical,
            "protocol_groups": {
                "models": {"ids": model_id},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "worker-lock"},
        },
    )()
    observed: list[Path] = []
    real_lock = executor.ExclusiveFileLock

    def recording_lock(path: Path) -> object:
        observed.append(path)
        return real_lock(path)

    monkeypatch.setattr(executor, "ExclusiveFileLock", recording_lock)
    executor.execute_pilot(
        spec,
        dependencies=executor.PilotExecutionDependencies(
            prepare_model=lambda selected: None,
            acquire_adapter=lambda selected: _FakeAdapter(selected),
            load_manifest=lambda task: _manifest(),
        ),
    )

    assert observed == [shard.parent / f".{shard.name}.writer.lock"]
    assert canonical.parent / f".{canonical.name}.writer.lock" not in observed


def test_worker_attempt_one_cannot_erase_attempt_zero_invalid_science(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    granite = "ibm-granite/granite-4.1-8b"
    evidence_dir = tmp_path / "canonical-evidence"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_smoke",
            "experiment_id": "worker-invalid-aggregation",
            "evidence_dir": evidence_dir,
            "protocol_groups": {
                "models": {"ids": granite},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101"},
            },
            "protocol_dict": lambda self: {"experiment_id": "worker-invalid-aggregation"},
        },
    )()

    class InvalidAdapter(_FakeAdapter):
        def forward_soft_prompt(self, *args: Any, **kwargs: Any) -> _Result:
            result = super().forward_soft_prompt(*args, **kwargs)
            result.logits[:] = np.nan
            return result

    invalid_dependencies = PilotExecutionDependencies(
        prepare_model=lambda model_id: None,
        acquire_adapter=lambda model_id: InvalidAdapter(model_id),
        load_manifest=lambda task: _manifest(),
    )
    shard, _ = _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=evidence_dir,
        model_id=granite,
        attempt=0,
    )
    execute_pilot(spec, dependencies=invalid_dependencies)
    assert (
        json.loads((shard / "pilot_status.json").read_text(encoding="utf-8"))["scientific_status"]
        == "INVALID"
    )

    _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=evidence_dir,
        model_id=granite,
        attempt=1,
    )
    execute_pilot(
        spec,
        dependencies=PilotExecutionDependencies(
            prepare_model=lambda model_id: None,
            acquire_adapter=lambda model_id: _FakeAdapter(model_id),
            load_manifest=lambda task: _manifest(),
        ),
    )

    assert (
        json.loads((shard / "pilot_status.json").read_text(encoding="utf-8"))["scientific_status"]
        == "INVALID"
    )


def test_default_runtime_persists_total_gpu_budget_across_worker_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_pilot_executor as executor

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    spec = type("Spec", (), {"evidence_dir": evidence_dir})()
    model_id = "ibm-granite/granite-4.1-8b"
    clock = iter((0.0, 72.0 * 60.0 * 60.0))
    monkeypatch.setenv("SLURM_JOB_ID", "allocated")
    monkeypatch.setattr(executor, "detect_scheduler", lambda: "srun")
    monkeypatch.setattr(executor.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        executor._DefaultPilotRuntime,
        "acquire_adapter",
        lambda self, selected_model_id: object(),
    )

    first = executor._DefaultPilotRuntime(spec)
    with first.adapter_session(model_id):
        pass

    recovered = executor._DefaultPilotRuntime(spec)
    with pytest.raises(RuntimeError, match="72 GPU-hour"), recovered.adapter_session(model_id):
        pass


def test_worker_default_runtime_uses_shared_canonical_budget_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from promptcontrollab import prompt_control_pilot_executor as executor

    model_id = "ibm-granite/granite-4.1-8b"
    canonical = tmp_path / "canonical"
    _, budget = _set_worker_environment(
        monkeypatch,
        canonical_evidence_dir=canonical,
        model_id=model_id,
    )
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_training",
            "evidence_dir": canonical,
            "protocol_groups": {"models": {"ids": model_id}},
        },
    )()

    runtime = executor._DefaultPilotRuntime(spec)

    assert runtime._budget_ledger.path == budget


def test_training_status_exposes_structurally_underpowered_pair_gate(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_training",
            "experiment_id": "fake-training-pilot",
            "evidence_dir": tmp_path / "evidence",
            "protocol_groups": {
                "models": {"ids": "ibm-granite/granite-4.1-8b"},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101, 1102, 1103, 1104"},
            },
            "protocol_dict": lambda self: {"experiment_id": "fake-training-pilot"},
        },
    )()
    adapter = _FakeAdapter("ibm-granite/granite-4.1-8b")
    execute_pilot(
        spec,
        dependencies=PilotExecutionDependencies(
            prepare_model=lambda model_id: None,
            acquire_adapter=lambda model_id: adapter,
            load_manifest=lambda task: _manifest(),
        ),
    )

    status = json.loads((tmp_path / "evidence" / "pilot_status.json").read_text(encoding="utf-8"))
    assert "structurally_underpowered_equivalence_gate" in status["scientific_reason"]
    records = (tmp_path / "evidence" / "records.jsonl").read_text(encoding="utf-8")
    assert "pair_dependent_analysis_enabled" in records


def test_failed_p0_gate_is_terminal_without_creating_training_runs(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_pilot_executor import (
        PilotExecutionDependencies,
        execute_pilot,
    )

    model_id = "ibm-granite/granite-4.1-8b"
    spec = type(
        "Spec",
        (),
        {
            "execution_mode": "pilot_training",
            "experiment_id": "failed-p0-pilot",
            "evidence_dir": tmp_path / "evidence",
            "protocol_groups": {
                "models": {"ids": model_id},
                "tasks": {"pilot": "ECQA, MATH-500"},
                "training": {"seeds": "1101, 1102, 1103, 1104"},
            },
            "protocol_dict": lambda self: {"experiment_id": "failed-p0-pilot"},
        },
    )()
    adapter = _FakeAdapter(model_id)

    def failed_direction_controls(*args: object, **kwargs: object) -> object:
        del args, kwargs
        return type(
            "Controls",
            (),
            {
                "identity_max_error": 0.0,
                "noop_max_error": 0.0,
                "positive_readout_delta": 0.0,
                "negative_readout_delta": -0.1,
            },
        )()

    adapter.check_intervention_controls = failed_direction_controls  # type: ignore[method-assign]
    result = execute_pilot(
        spec,
        dependencies=PilotExecutionDependencies(
            prepare_model=lambda selected_model_id: None,
            acquire_adapter=lambda selected_model_id: adapter,
            load_manifest=lambda task: _manifest(),
        ),
    )

    status = json.loads((tmp_path / "evidence" / "pilot_status.json").read_text())
    assert result.lifecycle_status == "COMPLETE"
    assert status["lifecycle_status"] == "COMPLETE"
    assert status["scientific_status"] == "INVALID"
    assert status["runs"] == []
    assert "direction-control" in status["scientific_reason"]


def test_runner_dispatches_pilot_mode_before_fixed_export(
    tmp_path: Path, monkeypatch: object
) -> None:
    from promptcontrollab import prompt_control_runner as runner

    source = Path(__file__).resolve().parents[1] / "examples/prompt_control_iclr26.yaml"
    spec_path = tmp_path / "pilot.yaml"
    exclusive_protocol = (
        source.read_text(encoding="utf-8")
        .replace("../runs/prompt-control-iclr26-three-model-pilot", "evidence")
        .split("  gpu_sharing:\n", maxsplit=1)[0]
    )
    spec_path.write_text(
        exclusive_protocol,
        encoding="utf-8",
    )
    called: list[str] = []

    def fake_execute(spec: object, *, dependencies: object) -> object:
        del dependencies
        called.append(spec.execution_mode)
        evidence_dir = spec.evidence_dir
        evidence_dir.mkdir()
        (evidence_dir / "protocol.json").write_text("{}", encoding="utf-8")
        (evidence_dir / "records.jsonl").write_text("{}\n", encoding="utf-8")
        (evidence_dir / "runtime_budget.json").write_text(
            json.dumps(
                {
                    "schema": "prompt_control_lab.internal_gpu_budget.v1",
                    "completed_gpu_seconds": 12.0,
                }
            ),
            encoding="utf-8",
        )
        (evidence_dir / "tensor_shards").mkdir()
        (evidence_dir / "runs").mkdir()
        (evidence_dir / "pilot_status.json").write_text(
            json.dumps(
                {
                    "schema": "prompt_control_lab.prompt_control_pilot_status.v1",
                    "lifecycle_status": "COMPLETE",
                    "scientific_status": "INCONCLUSIVE",
                    "scientific_reason": "Pilot only.",
                    "runs": [],
                }
            ),
            encoding="utf-8",
        )
        return object()

    monkeypatch.setattr(runner, "execute_pilot", fake_execute)  # type: ignore[attr-defined]
    summary = runner.run_prompt_control_diagnosis(
        spec_path,
        tmp_path / "out",
        pilot_dependencies=object(),
    )

    assert called == ["pilot_training"]
    assert summary["status"] == "INCONCLUSIVE"
    assert {path.name for path in (tmp_path / "out").iterdir()} == set(runner.OUTPUT_FILENAMES)
    exported = "\n".join(path.read_text(encoding="utf-8") for path in (tmp_path / "out").iterdir())
    assert "records.jsonl" not in exported
    assert "tensor_shards" not in exported
    assert "runtime_budget.json" not in exported
    assert str(tmp_path) not in exported
