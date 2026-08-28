"""Production-only numerical P0 diagnostics for prompt-control experiments.

This module is deliberately separate from the v2 Pilot adapter.  It keeps the
legacy full-hidden-state path unchanged while providing the position-preserving
readout and intervention semantics required by the v3 production protocol.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from promptcontrollab.optional import require_module
from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
    PromptPlacement,
    ReadoutSpec,
    SupervisedBatch,
    WhiteBoxAdapter,
    _place_prompt_rows,
)
from promptcontrollab.prompt_control_production_data import (
    ProductionItem,
    ProductionManifest,
    SourceCoordinate,
    TaskName,
)

PRODUCTION_P0_SCALE_GRID = (0.0025, 0.005, 0.01, 0.02)
P0_IDENTITY_TOLERANCE = 1e-5
P0_FINITE_DIFFERENCE_RELATIVE_TOLERANCE = 0.20

InterventionPath = Literal["direct", "propagated"]
ProductionP0DiagnosticStatus = Literal["INVALID", "INCONCLUSIVE"]


@dataclass(frozen=True)
class ExactTensorIntervention:
    """One exact, position-preserving production intervention.

    ``None`` installs an explicit identity path.  Every non-null tensor must
    match the complete target state tensor; singleton broadcasting is never
    accepted.
    """

    path: InterventionPath
    tensor: Any | None


@dataclass(frozen=True)
class LayerStateSummary:
    """Compact diagnostics for one named layer output."""

    layer_index: int
    name: str
    state_group: str
    token_count: int
    finite: bool
    median_token_norm: float
    max_abs: float


@dataclass(frozen=True)
class ProductionForwardResult:
    """One production readout with only the tensors required by P0."""

    readout_value: float
    loss: float
    finite_projection: bool
    scored_position_indices: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    final_readout_states: Any
    readout_state_gradients: Any
    prompt_gradient: Any
    first_layer_state: Any
    first_layer_gradient: Any
    layer_summaries: tuple[LayerStateSummary, ...]


@dataclass(frozen=True)
class P0PathCheck:
    """Numerical controls for one exact intervention path."""

    path: InterventionPath
    scale: float
    perturbation_norm: float
    effective_positive_displacement_norm: float
    effective_negative_displacement_norm: float
    effective_central_displacement_norm: float
    identity_max_error: float
    noop_max_error: float
    positive_readout_delta: float
    negative_readout_delta: float
    absolute_tolerance: float
    predicted_directional_change: float
    central_difference_change: float
    relative_error: float
    passed: bool
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True)
class EffectiveCentralDisplacement:
    """Actual model-dtype positive, negative, and central state displacements."""

    positive: Any
    negative: Any
    central: Any
    predicted_change: float


@dataclass(frozen=True)
class P0BatchBinding:
    """Exact immutable tokenizer output used to evaluate one production item."""

    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    insert_index: int
    target_start: int
    target_end: int
    pre_answer_index: int

    def to_internal_record(self) -> dict[str, Any]:
        """Return the full JSON-ready binding for the private evidence store."""

        return {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
            "insert_index": self.insert_index,
            "target_start": self.target_start,
            "target_end": self.target_end,
            "pre_answer_index": self.pre_answer_index,
        }


@dataclass(frozen=True)
class P0ItemIdentity:
    """Manifest-derived source identity bound to exact tokenized supervision."""

    item_id: str
    source: SourceCoordinate
    task: TaskName
    batch: P0BatchBinding

    def to_internal_record(self) -> dict[str, Any]:
        """Return the complete identity for internal, non-public evidence."""

        return {
            "item_id": self.item_id,
            "source": {
                "dataset_id": self.source.dataset_id,
                "configuration": self.source.configuration,
                "split": self.source.split,
                "row_index": self.source.row_index,
            },
            "task": self.task,
            "batch": self.batch.to_internal_record(),
        }

    def to_public_record(self) -> dict[str, Any]:
        """Return public-safe coordinates without private token-level binding."""

        return {
            "item_id": self.item_id,
            "source": {
                "dataset_id": self.source.dataset_id,
                "configuration": self.source.configuration,
                "split": self.source.split,
                "row_index": self.source.row_index,
            },
            "task": self.task,
        }


@dataclass(frozen=True)
class P0ItemResult:
    """Fail-closed P0 result with direct and routing validity separated."""

    identity: P0ItemIdentity
    model_id: str
    scale: float
    direct: P0PathCheck
    propagated: P0PathCheck
    finite_signals: bool
    prompt_gradient_nonzero: bool
    direct_numerical_pass: bool
    propagated_routing_pass: bool
    state_readout_analysis_available: bool
    causal_routing_language_enabled: bool
    diagnostic_status: ProductionP0DiagnosticStatus

    @property
    def item_id(self) -> str:
        """Expose the manifest-derived item id without accepting it at construction."""

        return self.identity.item_id

    @property
    def task_id(self) -> str:
        """Expose the public task label derived from the bound identity."""

        return _public_task_id(self.identity.task)


@dataclass(frozen=True)
class RequiredTaskP0Result:
    """All-or-none required model-task P0 aggregation."""

    model_id: str
    task_id: str
    scale: float
    item_count: int
    expected_items: int
    direct_pass_count: int
    propagated_pass_count: int
    direct_numerical_pass: bool
    propagated_routing_pass: bool
    diagnostic_status: ProductionP0DiagnosticStatus


def _validate_pointwise_linear_head(head: Any) -> Any:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    if not isinstance(head, torch.nn.Linear):
        raise ValueError("production output head must be a pointwise torch.nn.Linear")
    weight = getattr(head, "weight", None)
    if weight is None or getattr(weight, "ndim", None) != 2:
        raise ValueError("production output head must expose a two-dimensional weight")
    if not torch.is_floating_point(weight):
        raise ValueError("production output head weight must use an unquantized floating dtype")
    if bool(weight.requires_grad):
        raise ValueError("production output head must remain frozen during diagnostic readout")
    bias = getattr(head, "bias", None)
    if bias is not None and (
        getattr(bias, "ndim", None) != 1 or int(bias.shape[0]) != int(weight.shape[0])
    ):
        raise ValueError("production output head bias does not match its vocabulary dimension")
    if bias is not None and bool(bias.requires_grad):
        raise ValueError("production output head bias must remain frozen during diagnostic readout")
    return head


def _validate_production_bf16_contract(whitebox: WhiteBoxAdapter) -> None:
    """Require one unquantized BF16 parameter set without trusting ``model.dtype``."""

    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    model = whitebox.model
    if any(
        bool(getattr(model, marker, False))
        for marker in ("is_quantized", "is_loaded_in_4bit", "is_loaded_in_8bit")
    ):
        raise ValueError("production model declares a quantized loading state")
    if any(
        getattr(model, marker, None) is not None
        for marker in ("quantizer", "hf_quantizer", "quantization_method")
    ):
        raise ValueError("production model exposes a quantized model controller")
    configs = [getattr(model, "config", None)]
    root_config = configs[0]
    if root_config is not None:
        configs.append(getattr(root_config, "text_config", None))
    if any(
        config is not None and getattr(config, "quantization_config", None) is not None
        for config in configs
    ):
        raise ValueError("production model config declares quantized weights")

    quantized_class_markers = (
        "linear8bit",
        "linear4bit",
        "quantlinear",
        "awqlinear",
        "gptqlinear",
        "bnblinear",
        "compressedtensor",
    )
    for module_name, module in model.named_modules():
        class_name = type(module).__name__.casefold()
        if any(marker in class_name for marker in quantized_class_markers):
            raise ValueError(
                "production model contains a known quantized module: "
                f"{module_name or '<root>'} ({type(module).__name__})"
            )
        if (
            bool(getattr(module, "is_quantized", False))
            or getattr(
                module,
                "quant_state",
                None,
            )
            is not None
        ):
            raise ValueError(
                f"production model contains a quantized module marker: {module_name or '<root>'}"
            )

    packed_buffer_names = {
        "qweight",
        "qzeros",
        "packed_qweight",
        "packed_weight",
        "weight_packed",
    }
    try:
        named_buffers = model.named_buffers(recurse=True, remove_duplicate=False)
    except TypeError:  # pragma: no cover - torch>=2.1 has remove_duplicate
        named_buffers = model.named_buffers(recurse=True)
    seen_buffers: set[int] = set()
    for name, buffer in named_buffers:
        if id(buffer) in seen_buffers:
            continue
        seen_buffers.add(id(buffer))
        if name.rsplit(".", 1)[-1].casefold() in packed_buffer_names:
            raise ValueError(f"production model contains packed quantization buffer {name!r}")

    try:
        named_parameters = model.named_parameters(
            recurse=True,
            remove_duplicate=False,
        )
    except TypeError:  # pragma: no cover - torch>=2.1 has remove_duplicate
        named_parameters = model.named_parameters(recurse=True)
    seen_parameters: set[int] = set()
    parameter_count = 0
    for name, parameter in named_parameters:
        identity = id(parameter)
        if identity in seen_parameters:
            continue
        seen_parameters.add(identity)
        parameter_count += 1
        if not torch.is_floating_point(parameter):
            raise ValueError(
                "production model must be unquantized; "
                f"parameter {name!r} has non-floating dtype {parameter.dtype}"
            )
        if parameter.dtype is not torch.bfloat16:
            raise ValueError(
                "production model floating weights must all use BF16; "
                f"parameter {name!r} uses {parameter.dtype}"
            )
    if parameter_count == 0:
        raise ValueError("production model exposes no parameters to validate as BF16")
    for name, weight in (
        ("input embeddings", whitebox.input_embeddings.weight),
        ("output head", whitebox.lm_head.weight),
    ):
        if not torch.is_floating_point(weight) or weight.dtype is not torch.bfloat16:
            raise ValueError(f"production {name} weight must be unquantized BF16")


def _validate_projection_inputs(
    hidden: Any,
    head: Any,
    target_ids: Any,
    *,
    chunk_size: int,
    logits_scaling: float,
) -> tuple[Any, Any, Any, Any | None]:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    linear_head = _validate_pointwise_linear_head(head)
    if linear_head.weight.dtype is not torch.bfloat16 or (
        linear_head.bias is not None and linear_head.bias.dtype is not torch.bfloat16
    ):
        raise ValueError("chunked production output projection requires a BF16 frozen head")
    if getattr(hidden, "ndim", None) != 2:
        raise ValueError("production readout states must have shape [positions, hidden_size]")
    if int(hidden.shape[1]) != int(linear_head.weight.shape[1]):
        raise ValueError("production readout hidden size does not match the output head")
    if getattr(target_ids, "ndim", None) != 1 or int(target_ids.shape[0]) != int(hidden.shape[0]):
        raise ValueError("target ids must align one-to-one with scored readout positions")
    if target_ids.dtype != torch.long:
        raise ValueError("target ids must use torch.long")
    if chunk_size <= 0:
        raise ValueError("projection chunk size must be positive")
    if not math.isfinite(logits_scaling) or logits_scaling <= 0:
        raise ValueError("logits scaling must be finite and positive")
    vocab_size = int(linear_head.weight.shape[0])
    if int(target_ids.min().item()) < 0 or int(target_ids.max().item()) >= vocab_size:
        raise ValueError("target token id is outside the output vocabulary")
    hidden_fp32 = hidden.to(dtype=torch.float32)
    if not torch.isfinite(hidden_fp32).all():
        raise ValueError("production readout states contain non-finite values")
    return hidden_fp32, linear_head, linear_head.weight, linear_head.bias


def chunked_fp32_gold_log_likelihood(
    hidden: Any,
    head: Any,
    target_ids: Any,
    *,
    chunk_size: int,
    logits_scaling: float,
) -> tuple[Any, Any]:
    """Return mean gold LL with chunk-recomputed hidden-state gradients."""

    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    hidden_fp32, _linear_head, weight, bias = _validate_projection_inputs(
        hidden,
        head,
        target_ids,
        chunk_size=chunk_size,
        logits_scaling=logits_scaling,
    )
    target_ids = target_ids.to(device=weight.device)
    token_log_probabilities = _chunked_gold_log_probs_with_recomputation(
        torch,
        hidden_fp32,
        weight,
        bias,
        target_ids,
        chunk_size=int(chunk_size),
        logits_scaling=float(logits_scaling),
    )
    if not torch.isfinite(token_log_probabilities).all():
        raise ValueError("gold log-likelihood contains non-finite values")
    return token_log_probabilities.mean(), token_log_probabilities


def _chunked_gold_log_probs_with_recomputation(
    torch: Any,
    hidden_fp32: Any,
    weight: Any,
    bias: Any | None,
    target_ids: Any,
    *,
    chunk_size: int,
    logits_scaling: float,
) -> Any:
    """Custom autograd that retains no vocabulary-sized FP32 tensor."""

    class _ChunkedGoldLogProb(torch.autograd.Function):  # type: ignore[misc]
        @staticmethod
        def forward(
            ctx: Any,
            hidden: Any,
            frozen_weight: Any,
            frozen_bias: Any | None,
            targets: Any,
            chunk: int,
            scaling: float,
        ) -> Any:
            selected_weight = frozen_weight.index_select(0, targets).to(dtype=torch.float32)
            gold_logits = (hidden * selected_weight).sum(dim=-1)
            if frozen_bias is not None:
                selected_bias = frozen_bias.index_select(0, targets).to(dtype=torch.float32)
                gold_logits = gold_logits + selected_bias
            gold_logits = gold_logits / scaling

            running_logsumexp: Any | None = None
            vocab_size = int(frozen_weight.shape[0])
            for start in range(0, vocab_size, chunk):
                stop = min(start + chunk, vocab_size)
                weight_chunk = frozen_weight[start:stop].to(dtype=torch.float32)
                bias_chunk = None
                if frozen_bias is not None:
                    bias_chunk = frozen_bias[start:stop].to(dtype=torch.float32)
                logits_chunk = torch.nn.functional.linear(hidden, weight_chunk, bias_chunk)
                logits_chunk = logits_chunk / scaling
                if not torch.isfinite(logits_chunk).all():
                    raise ValueError("chunked FP32 output projection produced non-finite logits")
                chunk_logsumexp = torch.logsumexp(logits_chunk, dim=-1)
                running_logsumexp = (
                    chunk_logsumexp
                    if running_logsumexp is None
                    else torch.logaddexp(running_logsumexp, chunk_logsumexp)
                )
            if running_logsumexp is None:
                raise ValueError("production output vocabulary cannot be empty")
            ctx.save_for_backward(hidden, targets, running_logsumexp)
            ctx.frozen_weight = frozen_weight
            ctx.frozen_bias = frozen_bias
            ctx.chunk_size = chunk
            ctx.logits_scaling = scaling
            return gold_logits - running_logsumexp

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, None, None, None, None, None]:
            hidden, targets, logsumexp = ctx.saved_tensors
            frozen_weight = ctx.frozen_weight
            frozen_bias = ctx.frozen_bias
            chunk = int(ctx.chunk_size)
            scaling = float(ctx.logits_scaling)
            gold_direction = frozen_weight.index_select(0, targets).to(dtype=torch.float32)
            gold_direction = gold_direction / scaling
            expected_direction = torch.zeros_like(hidden)
            vocab_size = int(frozen_weight.shape[0])
            for start in range(0, vocab_size, chunk):
                stop = min(start + chunk, vocab_size)
                weight_chunk = frozen_weight[start:stop].to(dtype=torch.float32)
                bias_chunk = None
                if frozen_bias is not None:
                    bias_chunk = frozen_bias[start:stop].to(dtype=torch.float32)
                logits_chunk = torch.nn.functional.linear(hidden, weight_chunk, bias_chunk)
                logits_chunk = logits_chunk / scaling
                probabilities = torch.exp(logits_chunk - logsumexp.unsqueeze(-1))
                expected_direction.add_(probabilities @ (weight_chunk / scaling))
            hidden_gradient = (gold_direction - expected_direction) * grad_output.unsqueeze(-1)
            if not torch.isfinite(hidden_gradient).all():
                raise ValueError("chunked FP32 output projection backward is non-finite")
            return hidden_gradient, None, None, None, None, None

    return _ChunkedGoldLogProb.apply(
        hidden_fp32,
        weight,
        bias,
        target_ids,
        chunk_size,
        logits_scaling,
    )


def _choice_log_odds_fp32(
    hidden: Any,
    head: Any,
    readout: ReadoutSpec,
    *,
    logits_scaling: float,
) -> Any:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    linear_head = _validate_pointwise_linear_head(head)
    if int(hidden.shape[0]) != 1:
        raise ValueError("choice readout requires exactly one scored answer position")
    if readout.gold_token_id is None or not readout.contrast_token_ids:
        raise ValueError("choice readout is missing gold or contrast token ids")
    token_ids = (int(readout.gold_token_id), *readout.contrast_token_ids)
    if min(token_ids) < 0 or max(token_ids) >= int(linear_head.weight.shape[0]):
        raise ValueError("choice readout token id is outside the output vocabulary")
    index = torch.tensor(token_ids, dtype=torch.long, device=linear_head.weight.device)
    selected_weight = linear_head.weight.index_select(0, index).to(dtype=torch.float32)
    selected_bias = None
    if linear_head.bias is not None:
        selected_bias = linear_head.bias.index_select(0, index).to(dtype=torch.float32)
    scores = torch.nn.functional.linear(
        hidden.to(dtype=torch.float32),
        selected_weight,
        selected_bias,
    )
    scores = scores / float(logits_scaling)
    if not torch.isfinite(scores).all():
        raise ValueError("choice FP32 output projection produced non-finite logits")
    return scores[0, 0] - torch.logsumexp(scores[0, 1:], dim=0)


def coerce_exact_tensor_delta(tensor: Any, *, expected_shape: tuple[int, int, int]) -> Any:
    """Normalize only exact [S,H] or [1,S,H] tensors; never broadcast."""

    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    if len(expected_shape) != 3 or expected_shape[0] != 1:
        raise ValueError("expected production state shape must be [1, positions, hidden_size]")
    shape = tuple(int(value) for value in getattr(tensor, "shape", ()))
    unbatched_shape = expected_shape[1:]
    if shape == unbatched_shape:
        normalized = tensor.unsqueeze(0)
    elif shape == expected_shape:
        normalized = tensor
    else:
        raise ValueError(
            "production intervention tensor must exactly match [S,H] or [1,S,H]; "
            f"received {shape}, expected {unbatched_shape} or {expected_shape}"
        )
    if not torch.isfinite(normalized).all():
        raise ValueError("production intervention tensor contains non-finite values")
    return normalized


def intervention_norm(states: Any, *, scale: float, scored_positions: int) -> float:
    """Compute the fixed position-aware perturbation norm from token states."""

    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("production intervention scale must be finite and positive")
    if scored_positions <= 0:
        raise ValueError("scored position count must be positive")
    if getattr(states, "ndim", None) == 3 and int(states.shape[0]) == 1:
        token_states = states[0]
    elif getattr(states, "ndim", None) == 2:
        token_states = states
    else:
        raise ValueError("token states must have shape [S,H] or [1,S,H]")
    norms = torch.linalg.vector_norm(token_states.to(dtype=torch.float32), dim=-1)
    if int(norms.numel()) == 0 or not torch.isfinite(norms).all():
        raise ValueError("token-state norms are empty or non-finite")
    median_norm = float(torch.median(norms).item())
    value = float(scale) * median_norm * math.sqrt(int(scored_positions))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("production intervention norm is degenerate")
    return value


def effective_model_dtype_central_displacement(
    baseline_state: Any,
    nominal_delta: Any,
    readout_gradient: Any,
) -> EffectiveCentralDisplacement:
    """Simulate the exact BF16 +/- additions used by both intervention paths."""

    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    shapes = {
        tuple(int(value) for value in getattr(tensor, "shape", ()))
        for tensor in (baseline_state, nominal_delta, readout_gradient)
    }
    if len(shapes) != 1:
        raise ValueError("effective displacement state, delta, and gradient shapes must match")
    if baseline_state.dtype is not torch.bfloat16:
        raise ValueError("effective production displacement requires a BF16 baseline state")
    if not all(
        bool(torch.isfinite(tensor).all().item())
        for tensor in (baseline_state, nominal_delta, readout_gradient)
    ):
        raise ValueError("effective production displacement inputs must be finite")
    delta_bf16 = nominal_delta.to(device=baseline_state.device, dtype=torch.bfloat16)
    baseline_fp32 = baseline_state.to(dtype=torch.float32)
    positive_state = baseline_state + delta_bf16
    negative_state = baseline_state - delta_bf16
    positive = positive_state.to(dtype=torch.float32) - baseline_fp32
    negative = negative_state.to(dtype=torch.float32) - baseline_fp32
    central = (positive - negative) / 2.0
    predicted_change = float(
        (readout_gradient.to(device=central.device, dtype=torch.float32) * central).sum().item()
    )
    return EffectiveCentralDisplacement(
        positive=positive.detach(),
        negative=negative.detach(),
        central=central.detach(),
        predicted_change=predicted_change,
    )


def _layer_tensor(output: Any) -> Any:
    tensor = output[0] if isinstance(output, tuple) else output
    if getattr(tensor, "ndim", None) != 3 or int(tensor.shape[0]) != 1:
        raise ValueError("named layer output must have exact shape [1,S,H]")
    return tensor


def _replace_layer_tensor(output: Any, changed: Any) -> Any:
    if isinstance(output, tuple):
        return (changed, *output[1:])
    return changed


class ProductionP0Adapter:
    """Production-only selective-hook adapter over a recognized white-box model."""

    def __init__(
        self,
        whitebox: WhiteBoxAdapter,
        *,
        projection_chunk_size: int = 4096,
        qwen_gradient_checkpointing: bool = False,
    ) -> None:
        if projection_chunk_size <= 0:
            raise ValueError("projection chunk size must be positive")
        if qwen_gradient_checkpointing and whitebox.model_id != QWEN_MODEL_ID:
            raise ValueError("production gradient checkpointing is only defined for Qwen3.5")
        _validate_pointwise_linear_head(whitebox.lm_head)
        _validate_production_bf16_contract(whitebox)
        self.whitebox = whitebox
        self.projection_chunk_size = int(projection_chunk_size)
        self.qwen_gradient_checkpointing = bool(qwen_gradient_checkpointing)

    def _bind_calibration_p0_item(
        self,
        manifest: ProductionManifest,
        item: ProductionItem,
    ) -> tuple[P0ItemIdentity, SupervisedBatch]:
        if not isinstance(manifest, ProductionManifest):
            raise TypeError("production P0 requires a verified ProductionManifest")
        if not isinstance(item, ProductionItem):
            raise TypeError("production P0 requires a ProductionItem")
        if self.whitebox.model_id not in manifest.model_ids:
            raise ValueError("bound adapter model is outside the production manifest")
        calibration_items = manifest.pools["calibration_p0"]
        matches = tuple(
            expected for expected in calibration_items if expected.item_id == item.item_id
        )
        if len(matches) != 1 or item != matches[0]:
            raise ValueError(
                "production item must exactly match one calibration_p0 manifest member"
            )
        batch = self.whitebox.encode_supervised(item.prompt, item.gold)
        identity = P0ItemIdentity(
            item_id=item.item_id,
            source=item.source,
            task=item.task,
            batch=_batch_binding_from_supervised(batch),
        )
        _validate_bound_identity(identity)
        return identity, batch

    def bind_calibration_p0_item(
        self,
        manifest: ProductionManifest,
        item: ProductionItem,
    ) -> P0ItemIdentity:
        """Bind one verified calibration-P0 item to this adapter's tokenizer output."""

        identity, _batch = self._bind_calibration_p0_item(manifest, item)
        return identity

    @contextmanager
    def _checkpoint_scope(self) -> Any:
        if not self.qwen_gradient_checkpointing:
            yield
            return
        target = None
        for candidate in (self.whitebox.model, self.whitebox._backbone):
            if callable(getattr(candidate, "gradient_checkpointing_enable", None)) and callable(
                getattr(candidate, "gradient_checkpointing_disable", None)
            ):
                target = candidate
                break
        if target is None:
            raise ValueError("Qwen text backbone does not expose gradient checkpoint controls")
        enable = target.gradient_checkpointing_enable
        disable = target.gradient_checkpointing_disable
        managed_modules = tuple(target.modules())
        backbone_module_ids = {id(module) for module in self.whitebox._backbone.modules()}
        missing = object()
        training_snapshot = {id(module): bool(module.training) for module in managed_modules}
        flag_snapshot = {
            id(module): getattr(module, "gradient_checkpointing", missing)
            for module in managed_modules
        }
        function_snapshot = {
            id(module): getattr(module, "_gradient_checkpointing_func", missing)
            for module in managed_modules
        }
        already_enabled = any(
            value is not missing and bool(value) for value in flag_snapshot.values()
        )
        enable_attempted = False
        try:
            if not already_enabled:
                enable_attempted = True
                enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            checkpoint_modules = tuple(
                module
                for module in managed_modules
                if id(module) in backbone_module_ids
                and getattr(module, "gradient_checkpointing", False) is True
            )
            if not checkpoint_modules or any(
                not callable(getattr(module, "_gradient_checkpointing_func", None))
                for module in checkpoint_modules
            ):
                raise ValueError(
                    "Qwen checkpoint contract did not expose an active checkpoint callable"
                )
            for module in checkpoint_modules:
                module.training = True
            yield
        finally:
            try:
                if enable_attempted:
                    disable()
            finally:
                for module in managed_modules:
                    module.training = training_snapshot[id(module)]
                    original_flag = flag_snapshot[id(module)]
                    if original_flag is missing:
                        if hasattr(module, "gradient_checkpointing"):
                            delattr(module, "gradient_checkpointing")
                    else:
                        module.gradient_checkpointing = original_flag
                    original_function = function_snapshot[id(module)]
                    if original_function is missing:
                        if hasattr(module, "_gradient_checkpointing_func"):
                            delattr(module, "_gradient_checkpointing_func")
                    else:
                        module._gradient_checkpointing_func = original_function

    def forward(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        intervention: ExactTensorIntervention | None = None,
        state_projector: Any | None = None,
        prompt_placement: PromptPlacement = "prefix",
    ) -> ProductionForwardResult:
        """Run one selective production forward and return both state gradients."""

        return self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=intervention,
            compute_gradients=True,
            state_projector=state_projector,
            prompt_placement=prompt_placement,
        )

    def observe(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        prompt_placement: PromptPlacement = "prefix",
    ) -> ProductionForwardResult:
        """Measure the production state and readout without retaining gradients."""

        return self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=None,
            compute_gradients=False,
            state_projector=None,
            prompt_placement=prompt_placement,
        )

    def evaluate_readout_states(
        self,
        states: Any,
        *,
        target_token_ids: tuple[int, ...],
        readout: ReadoutSpec,
    ) -> tuple[float, Any]:
        """Replay the frozen FP32 output readout on supplied final states.

        This is the production IG/prediction path: it never reruns or mutates the
        Transformer and returns the exact gradient with respect to every supplied
        scored position.
        """

        torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
        raw = torch.as_tensor(
            states,
            device=self.whitebox.input_embeddings.weight.device,
        )
        if raw.dtype is not torch.float32 or raw.ndim != 2:
            raise ValueError("production replay states must be a two-dimensional FP32 tensor")
        if not bool(torch.isfinite(raw).all().item()) or int(raw.shape[0]) < 1:
            raise ValueError("production replay states must be non-empty and finite")
        if len(target_token_ids) != int(raw.shape[0]) or not target_token_ids:
            raise ValueError("production replay targets must align with scored positions")
        targets = torch.tensor(
            target_token_ids,
            dtype=torch.long,
            device=self.whitebox.input_embeddings.weight.device,
        )
        variable = raw.detach().clone().requires_grad_(True)
        mean_gold_ll, _token_values = chunked_fp32_gold_log_likelihood(
            variable,
            self.whitebox.lm_head,
            targets,
            chunk_size=self.projection_chunk_size,
            logits_scaling=self.whitebox._logits_scaling,
        )
        if readout.kind == "gold_log_likelihood":
            scalar = mean_gold_ll
        elif readout.kind == "choice_log_odds":
            if len(target_token_ids) != 1 or target_token_ids[0] != readout.gold_token_id:
                raise ValueError("choice replay target does not match the declared gold token")
            scalar = _choice_log_odds_fp32(
                variable,
                self.whitebox.lm_head,
                readout,
                logits_scaling=self.whitebox._logits_scaling,
            )
        else:
            raise ValueError(f"unsupported production readout kind {readout.kind!r}")
        (gradient,) = torch.autograd.grad(
            scalar,
            variable,
            retain_graph=False,
            create_graph=False,
        )
        if not bool(torch.isfinite(scalar).item()) or not bool(
            torch.isfinite(gradient).all().item()
        ):
            raise ValueError("production replay readout or gradient is non-finite")
        return float(scalar.detach().cpu().item()), gradient.detach()

    def _forward_impl(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        intervention: ExactTensorIntervention | None,
        compute_gradients: bool,
        state_projector: Any | None,
        prompt_placement: PromptPlacement,
    ) -> ProductionForwardResult:
        torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
        _validate_production_bf16_contract(self.whitebox)
        hidden_size = int(self.whitebox.input_embeddings.weight.shape[1])
        if getattr(soft_prompt, "ndim", None) != 2 or int(soft_prompt.shape[1]) != hidden_size:
            raise ValueError("soft prompt must have shape [prompt_length, hidden_size]")
        if not torch.isfinite(soft_prompt).all():
            raise ValueError("soft prompt contains non-finite values")
        if soft_prompt.dtype is not torch.float32:
            raise ValueError("production soft prompt must use FP32")
        if intervention is not None and intervention.path not in {"direct", "propagated"}:
            raise ValueError("production intervention path is unsupported")
        if state_projector is not None and not compute_gradients:
            raise ValueError("state projector requires production gradients")

        device = self.whitebox.input_embeddings.weight.device
        input_ids = batch.input_ids.to(device=device)
        base_embeddings = self.whitebox.input_embeddings(input_ids.unsqueeze(0)).detach()
        prompt_variable = soft_prompt.detach().to(device=device, dtype=torch.float32).clone()
        prompt_variable.requires_grad_(compute_gradients)
        prompt_for_model = prompt_variable.to(dtype=base_embeddings.dtype).unsqueeze(0)
        insert = int(batch.insert_index)
        inputs_embeds = _place_prompt_rows(
            torch,
            base_embeddings,
            prompt_for_model,
            insert_index=insert,
            target_start=int(batch.target_start),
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
            target_start=int(batch.target_start),
            placement=prompt_placement,
        )

        first_layer: dict[str, Any] = {}
        summaries: dict[int, LayerStateSummary] = {}
        handles: list[Any] = []

        def make_hook(index: int) -> Any:
            def hook(_module: Any, _inputs: Any, output: Any) -> Any:
                state = _layer_tensor(output)
                changed_output = output
                if (
                    index == 0
                    and intervention is not None
                    and intervention.path == "propagated"
                    and intervention.tensor is not None
                ):
                    state_shape = (
                        int(state.shape[0]),
                        int(state.shape[1]),
                        int(state.shape[2]),
                    )
                    delta = coerce_exact_tensor_delta(
                        intervention.tensor,
                        expected_shape=state_shape,
                    ).to(device=state.device, dtype=state.dtype)
                    state = state + delta
                    changed_output = _replace_layer_tensor(output, state)
                if index == 0:
                    first_layer["state"] = state
                with torch.no_grad():
                    token_norms = torch.linalg.vector_norm(state.detach().float()[0], dim=-1)
                    finite = bool(torch.isfinite(state.detach()).all().item())
                    median_norm = (
                        float(torch.median(token_norms).item()) if int(token_norms.numel()) else 0.0
                    )
                    max_abs = (
                        float(state.detach().float().abs().max().item())
                        if int(state.numel())
                        else 0.0
                    )
                    summaries[index] = LayerStateSummary(
                        layer_index=index,
                        name=self.whitebox._state_name(index),
                        state_group=self.whitebox.state_groups[index],
                        token_count=int(state.shape[1]),
                        finite=finite,
                        median_token_norm=median_norm,
                        max_abs=max_abs,
                    )
                return changed_output

            return hook

        for layer_index, layer in enumerate(self.whitebox.layer_handles):
            handles.append(layer.register_forward_hook(make_hook(layer_index)))
        try:
            with self._checkpoint_scope():
                outputs = self.whitebox._backbone(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
                return self._finish_forward(
                    torch,
                    outputs=outputs,
                    batch=batch,
                    prompt_length=prompt_length,
                    device=device,
                    readout=readout,
                    intervention=intervention,
                    compute_gradients=compute_gradients,
                    prompt_variable=prompt_variable,
                    first_layer=first_layer,
                    summaries=summaries,
                    state_projector=state_projector,
                )
        finally:
            for handle in reversed(handles):
                handle.remove()

    def _finish_forward(
        self,
        torch: Any,
        *,
        outputs: Any,
        batch: SupervisedBatch,
        prompt_length: int,
        device: Any,
        readout: ReadoutSpec,
        intervention: ExactTensorIntervention | None,
        compute_gradients: bool,
        prompt_variable: Any,
        first_layer: dict[str, Any],
        summaries: dict[int, LayerStateSummary],
        state_projector: Any | None,
    ) -> ProductionForwardResult:
        if len(summaries) != len(self.whitebox.layer_handles):
            raise ValueError("selective layer hooks did not observe every named layer")
        if any(not summary.finite for summary in summaries.values()):
            raise ValueError("named layer state summary contains non-finite values")
        first_state = first_layer.get("state")
        if first_state is None:
            raise ValueError("selective first-layer state hook did not run")
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if last_hidden is None or getattr(last_hidden, "ndim", None) != 3:
            raise ValueError("text backbone did not return final normalized hidden states")
        if not torch.isfinite(last_hidden).all():
            raise ValueError("final normalized hidden states contain non-finite values")

        shifted_target_start = int(batch.target_start) + prompt_length
        shifted_target_end = int(batch.target_end) + prompt_length
        scored_positions = tuple(range(shifted_target_start - 1, shifted_target_end - 1))
        if not scored_positions:
            raise ValueError("assistant supervision produced no scored answer positions")
        if scored_positions[-1] >= int(last_hidden.shape[1]):
            raise ValueError("scored answer position exceeds the returned sequence")
        target_ids = batch.input_ids[batch.target_start : batch.target_end].to(
            device=device,
            dtype=torch.long,
        )
        indices = torch.tensor(scored_positions, dtype=torch.long, device=device)
        readout_states_model_dtype = last_hidden[0].index_select(0, indices)
        if (
            intervention is not None
            and intervention.path == "direct"
            and intervention.tensor is not None
        ):
            delta = coerce_exact_tensor_delta(
                intervention.tensor,
                expected_shape=(
                    1,
                    int(readout_states_model_dtype.shape[0]),
                    int(readout_states_model_dtype.shape[1]),
                ),
            ).to(
                device=readout_states_model_dtype.device,
                dtype=readout_states_model_dtype.dtype,
            )
            readout_states_model_dtype = readout_states_model_dtype + delta[0]
        readout_states = readout_states_model_dtype.to(dtype=torch.float32)

        mean_gold_ll, _token_log_probabilities = chunked_fp32_gold_log_likelihood(
            readout_states,
            self.whitebox.lm_head,
            target_ids,
            chunk_size=self.projection_chunk_size,
            logits_scaling=self.whitebox._logits_scaling,
        )
        if readout.kind == "gold_log_likelihood":
            scalar = mean_gold_ll
        elif readout.kind == "choice_log_odds":
            if int(target_ids.shape[0]) != 1 or int(target_ids[0].item()) != int(
                readout.gold_token_id if readout.gold_token_id is not None else -1
            ):
                raise ValueError("choice readout gold token must match the sole supervised token")
            scalar = _choice_log_odds_fp32(
                readout_states,
                self.whitebox.lm_head,
                readout,
                logits_scaling=self.whitebox._logits_scaling,
            )
        else:
            raise ValueError(f"unsupported production readout kind {readout.kind!r}")
        if not torch.isfinite(scalar) or not torch.isfinite(mean_gold_ll):
            raise ValueError("production scalar readout or supervised loss is non-finite")

        if compute_gradients and state_projector is None:
            prompt_gradient, readout_gradient, first_gradient = torch.autograd.grad(
                scalar,
                (prompt_variable, readout_states, first_state),
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
        elif compute_gradients:
            readout_gradient, first_gradient = torch.autograd.grad(
                scalar,
                (readout_states, first_state),
                retain_graph=True,
                create_graph=False,
                allow_unused=False,
            )
            projector = torch.as_tensor(
                state_projector,
                dtype=torch.float32,
                device=readout_states.device,
            )
            hidden_size = int(readout_states.shape[1])
            if tuple(int(value) for value in projector.shape) != (
                hidden_size,
                hidden_size,
            ) or not bool(torch.isfinite(projector).all().item()):
                raise ValueError("state projector must be a finite hidden-size square matrix")
            projected_direction = readout_gradient.detach().to(dtype=torch.float32) @ projector
            auxiliary_scalar = (readout_states * projected_direction).sum()
            (prompt_gradient,) = torch.autograd.grad(
                auxiliary_scalar,
                prompt_variable,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
        if compute_gradients:
            for name, gradient in (
                ("prompt", prompt_gradient),
                ("readout-state", readout_gradient),
                ("first-layer", first_gradient),
            ):
                if not torch.isfinite(gradient).all():
                    raise ValueError(f"production {name} gradient contains non-finite values")
        else:
            prompt_gradient = torch.zeros_like(prompt_variable)
            readout_gradient = torch.zeros_like(readout_states)
            first_gradient = torch.zeros_like(first_state)

        return ProductionForwardResult(
            readout_value=float(scalar.detach().cpu().item()),
            loss=-float(mean_gold_ll.detach().cpu().item()),
            finite_projection=True,
            scored_position_indices=scored_positions,
            target_token_ids=tuple(int(value) for value in target_ids.detach().cpu().tolist()),
            final_readout_states=readout_states.detach(),
            readout_state_gradients=readout_gradient.detach(),
            prompt_gradient=prompt_gradient.detach(),
            first_layer_state=first_state.detach(),
            first_layer_gradient=first_gradient.detach(),
            layer_summaries=tuple(summaries[index] for index in range(len(summaries))),
        )

    def evaluate_item(
        self,
        manifest: ProductionManifest,
        item: ProductionItem,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        scale: float,
    ) -> P0ItemResult:
        """Evaluate direct and propagated numerical controls for one item."""

        _validate_p0_model_and_scale(model_id=self.whitebox.model_id, scale=scale)
        identity, batch = self._bind_calibration_p0_item(manifest, item)
        baseline = self.forward(batch, soft_prompt, readout=readout)
        direct = self._evaluate_path(
            batch,
            soft_prompt,
            readout=readout,
            baseline=baseline,
            path="direct",
            scale=float(scale),
        )
        propagated = self._evaluate_path(
            batch,
            soft_prompt,
            readout=readout,
            baseline=baseline,
            path="propagated",
            scale=float(scale),
        )
        finite_signals = _forward_result_is_finite(baseline)
        prompt_nonzero = bool(baseline.prompt_gradient.float().norm().item() > 0.0)
        return summarize_item_paths(
            identity=identity,
            model_id=self.whitebox.model_id,
            scale=scale,
            direct=direct,
            propagated=propagated,
            finite_signals=finite_signals,
            prompt_gradient_nonzero=prompt_nonzero,
        )

    def _evaluate_path(
        self,
        batch: SupervisedBatch,
        soft_prompt: Any,
        *,
        readout: ReadoutSpec,
        baseline: ProductionForwardResult,
        path: InterventionPath,
        scale: float,
    ) -> P0PathCheck:
        torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
        if path == "direct":
            states = baseline.final_readout_states
            gradient = baseline.readout_state_gradients
        else:
            states = baseline.first_layer_state
            gradient = baseline.first_layer_gradient
        absolute_tolerance = 1e-6 * max(1.0, abs(baseline.readout_value))
        reasons: list[str] = []
        gradient_fp32 = gradient.float()
        gradient_norm = gradient_fp32.norm()
        if not torch.isfinite(gradient_norm) or float(gradient_norm.item()) <= 0.0:
            return P0PathCheck(
                path=path,
                scale=scale,
                perturbation_norm=0.0,
                effective_positive_displacement_norm=0.0,
                effective_negative_displacement_norm=0.0,
                effective_central_displacement_norm=0.0,
                identity_max_error=float("inf"),
                noop_max_error=float("inf"),
                positive_readout_delta=0.0,
                negative_readout_delta=0.0,
                absolute_tolerance=absolute_tolerance,
                predicted_directional_change=0.0,
                central_difference_change=0.0,
                relative_error=float("inf"),
                passed=False,
                failure_reasons=("degenerate_state_gradient",),
            )
        perturbation_size = intervention_norm(
            states,
            scale=scale,
            scored_positions=len(baseline.scored_position_indices),
        )
        delta = gradient_fp32 / gradient_norm * perturbation_size
        model_dtype_states = states.to(dtype=self.whitebox.input_embeddings.weight.dtype)
        effective = effective_model_dtype_central_displacement(
            model_dtype_states,
            delta,
            gradient_fp32,
        )
        predicted_change = effective.predicted_change
        effective_positive_norm = float(effective.positive.norm().item())
        effective_negative_norm = float(effective.negative.norm().item())
        effective_central_norm = float(effective.central.norm().item())
        identity = self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=ExactTensorIntervention(path=path, tensor=None),
            compute_gradients=False,
            state_projector=None,
            prompt_placement="prefix",
        )
        noop = self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=ExactTensorIntervention(path=path, tensor=torch.zeros_like(delta)),
            compute_gradients=False,
            state_projector=None,
            prompt_placement="prefix",
        )
        positive = self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=ExactTensorIntervention(path=path, tensor=delta),
            compute_gradients=False,
            state_projector=None,
            prompt_placement="prefix",
        )
        negative = self._forward_impl(
            batch,
            soft_prompt,
            readout=readout,
            intervention=ExactTensorIntervention(path=path, tensor=-delta),
            compute_gradients=False,
            state_projector=None,
            prompt_placement="prefix",
        )
        identity_error = _forward_max_error(baseline, identity)
        noop_error = _forward_max_error(baseline, noop)
        positive_delta = positive.readout_value - baseline.readout_value
        negative_delta = negative.readout_value - baseline.readout_value
        central_change = (positive.readout_value - negative.readout_value) / 2.0
        relative_error = abs(central_change - predicted_change) / max(
            abs(predicted_change),
            absolute_tolerance,
        )
        if identity_error > P0_IDENTITY_TOLERANCE:
            reasons.append("identity_control_failed")
        if noop_error > P0_IDENTITY_TOLERANCE:
            reasons.append("noop_control_failed")
        if not (positive_delta > absolute_tolerance and negative_delta < -absolute_tolerance):
            reasons.append("direction_control_failed")
        if not math.isfinite(relative_error) or (
            relative_error > P0_FINITE_DIFFERENCE_RELATIVE_TOLERANCE
        ):
            reasons.append("central_finite_difference_failed")
        numeric_values = (
            identity_error,
            noop_error,
            positive_delta,
            negative_delta,
            predicted_change,
            central_change,
            relative_error,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            reasons.append("nonfinite_path_signal")
        return P0PathCheck(
            path=path,
            scale=scale,
            perturbation_norm=perturbation_size,
            effective_positive_displacement_norm=effective_positive_norm,
            effective_negative_displacement_norm=effective_negative_norm,
            effective_central_displacement_norm=effective_central_norm,
            identity_max_error=identity_error,
            noop_max_error=noop_error,
            positive_readout_delta=positive_delta,
            negative_readout_delta=negative_delta,
            absolute_tolerance=absolute_tolerance,
            predicted_directional_change=predicted_change,
            central_difference_change=central_change,
            relative_error=relative_error,
            passed=not reasons,
            failure_reasons=tuple(dict.fromkeys(reasons)),
        )


def _forward_max_error(
    reference: ProductionForwardResult,
    candidate: ProductionForwardResult,
) -> float:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    if reference.scored_position_indices != candidate.scored_position_indices:
        return float("inf")
    if reference.target_token_ids != candidate.target_token_ids:
        return float("inf")
    errors = [
        abs(reference.readout_value - candidate.readout_value),
        abs(reference.loss - candidate.loss),
        float(
            (reference.final_readout_states.float() - candidate.final_readout_states.float())
            .abs()
            .max()
            .item()
        ),
        float(
            (reference.first_layer_state.float() - candidate.first_layer_state.float())
            .abs()
            .max()
            .item()
        ),
    ]
    value = max(errors)
    return value if torch.isfinite(torch.tensor(value)) else float("inf")


def _forward_result_is_finite(result: ProductionForwardResult) -> bool:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    scalars = (result.readout_value, result.loss)
    tensors = (
        result.final_readout_states,
        result.readout_state_gradients,
        result.prompt_gradient,
        result.first_layer_state,
        result.first_layer_gradient,
    )
    return (
        result.finite_projection
        and all(math.isfinite(value) for value in scalars)
        and all(bool(torch.isfinite(tensor).all().item()) for tensor in tensors)
        and all(
            summary.finite
            and math.isfinite(summary.median_token_norm)
            and math.isfinite(summary.max_abs)
            for summary in result.layer_summaries
        )
    )


def _path_numerically_valid(path: P0PathCheck) -> bool:
    values = (
        path.scale,
        path.perturbation_norm,
        path.effective_positive_displacement_norm,
        path.effective_negative_displacement_norm,
        path.effective_central_displacement_norm,
        path.identity_max_error,
        path.noop_max_error,
        path.positive_readout_delta,
        path.negative_readout_delta,
        path.absolute_tolerance,
        path.predicted_directional_change,
        path.central_difference_change,
        path.relative_error,
    )
    return bool(path.passed and all(math.isfinite(value) for value in values))


def summarize_item_paths(
    *,
    identity: P0ItemIdentity,
    model_id: str,
    scale: float,
    direct: P0PathCheck,
    propagated: P0PathCheck,
    finite_signals: bool,
    prompt_gradient_nonzero: bool,
) -> P0ItemResult:
    """Apply fail-closed item semantics without conflating route and readout validity."""

    _validate_bound_identity(identity)
    _validate_p0_model_and_scale(model_id=model_id, scale=scale)
    if direct.path != "direct" or propagated.path != "propagated":
        raise ValueError("P0 item paths must be direct then propagated")
    if direct.scale != float(scale) or propagated.scale != float(scale):
        raise ValueError("P0 path scales must equal the item scale")
    direct_pass = bool(
        finite_signals and prompt_gradient_nonzero and _path_numerically_valid(direct)
    )
    propagated_pass = bool(direct_pass and _path_numerically_valid(propagated))
    return P0ItemResult(
        identity=identity,
        model_id=model_id,
        scale=float(scale),
        direct=direct,
        propagated=propagated,
        finite_signals=bool(finite_signals),
        prompt_gradient_nonzero=bool(prompt_gradient_nonzero),
        direct_numerical_pass=direct_pass,
        propagated_routing_pass=propagated_pass,
        state_readout_analysis_available=direct_pass,
        causal_routing_language_enabled=propagated_pass,
        diagnostic_status="INCONCLUSIVE" if direct_pass else "INVALID",
    )


def _public_task_id(task: TaskName) -> str:
    return "ECQA" if task == "ecqa" else "MATH-500"


def _validate_p0_model_and_scale(
    *,
    model_id: str,
    scale: float,
) -> None:
    if model_id not in {GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID}:
        raise ValueError("P0 result model_id is not an official production model")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError("P0 result scale must be a frozen numeric scale")
    if float(scale) not in PRODUCTION_P0_SCALE_GRID:
        raise ValueError("P0 result scale must belong to the frozen scale grid")


def _integer_tensor_values(tensor: Any, *, name: str) -> tuple[int, ...]:
    torch = require_module("torch", feature="production prompt-control P0", extra="pilot")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
        raise ValueError(f"production {name} must be a one-dimensional tensor")
    if torch.is_floating_point(tensor) or tensor.dtype is torch.bool:
        raise ValueError(f"production {name} must use an integer dtype")
    values = tensor.detach().cpu().tolist()
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise ValueError(f"production {name} must contain integer values")
    return tuple(int(value) for value in values)


def _batch_binding_from_supervised(batch: SupervisedBatch) -> P0BatchBinding:
    if not isinstance(batch, SupervisedBatch):
        raise TypeError("production item encoding must return SupervisedBatch")
    input_ids = _integer_tensor_values(batch.input_ids, name="input_ids")
    attention_mask = _integer_tensor_values(batch.attention_mask, name="attention_mask")
    labels = _integer_tensor_values(batch.labels, name="labels")
    length = len(input_ids)
    if length == 0 or len(attention_mask) != length or len(labels) != length:
        raise ValueError("production batch tensors must have one equal non-zero length")
    if any(value != 1 for value in attention_mask):
        raise ValueError("unbatched production item attention_mask must contain only ones")
    boundaries = (
        batch.insert_index,
        batch.target_start,
        batch.target_end,
        batch.pre_answer_index,
    )
    if any(isinstance(value, bool) or not isinstance(value, int) for value in boundaries):
        raise ValueError("production batch boundaries must be integers")
    if not 0 <= batch.insert_index < batch.target_start < batch.target_end <= length:
        raise ValueError("production batch boundaries are inconsistent")
    if batch.pre_answer_index != batch.target_start - 1:
        raise ValueError("production pre-answer boundary is inconsistent")
    for index, (input_id, label) in enumerate(zip(input_ids, labels, strict=True)):
        if batch.target_start <= index < batch.target_end:
            if label != input_id:
                raise ValueError("production target labels must equal supervised token ids")
        elif label != -100:
            raise ValueError("production non-target labels must remain masked")
    return P0BatchBinding(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        insert_index=batch.insert_index,
        target_start=batch.target_start,
        target_end=batch.target_end,
        pre_answer_index=batch.pre_answer_index,
    )


def _validate_bound_identity(identity: P0ItemIdentity) -> None:
    if not isinstance(identity, P0ItemIdentity):
        raise TypeError("production P0 result requires a bound P0ItemIdentity")
    if not isinstance(identity.item_id, str) or not identity.item_id.strip():
        raise ValueError("bound P0 identity requires a non-empty item_id")
    if identity.item_id != identity.item_id.strip():
        raise ValueError("bound P0 identity item_id must be canonical")
    if identity.task not in {"ecqa", "math"}:
        raise ValueError("bound P0 identity task must be ecqa or math")
    source = identity.source
    if not isinstance(source, SourceCoordinate):
        raise TypeError("bound P0 identity requires a complete SourceCoordinate")
    if not source.dataset_id or not source.split:
        raise ValueError("bound P0 source coordinate is incomplete")
    if source.configuration is not None and not isinstance(source.configuration, str):
        raise ValueError("bound P0 source configuration must be text or null")
    if (
        isinstance(source.row_index, bool)
        or not isinstance(source.row_index, int)
        or source.row_index < 0
    ):
        raise ValueError("bound P0 source row index must be non-negative")
    if not isinstance(identity.batch, P0BatchBinding):
        raise TypeError("bound P0 identity requires an immutable batch binding")
    binding = identity.batch
    length = len(binding.input_ids)
    if length == 0 or len(binding.attention_mask) != length or len(binding.labels) != length:
        raise ValueError("bound P0 batch sequences must have one equal non-zero length")
    if any(value != 1 for value in binding.attention_mask):
        raise ValueError("bound P0 attention mask must contain only ones")
    if not (0 <= binding.insert_index < binding.target_start < binding.target_end <= length):
        raise ValueError("bound P0 batch boundaries are inconsistent")
    if binding.pre_answer_index != binding.target_start - 1:
        raise ValueError("bound P0 pre-answer boundary is inconsistent")
    for index, (input_id, label) in enumerate(zip(binding.input_ids, binding.labels, strict=True)):
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (input_id, binding.attention_mask[index], label)
        ):
            raise ValueError("bound P0 batch sequences must contain integers")
        if binding.target_start <= index < binding.target_end:
            if label != input_id:
                raise ValueError("bound P0 target labels must equal input ids")
        elif label != -100:
            raise ValueError("bound P0 non-target labels must remain masked")


def aggregate_required_task_p0(
    manifest: ProductionManifest,
    adapter: ProductionP0Adapter,
    items: list[P0ItemResult] | tuple[P0ItemResult, ...],
) -> RequiredTaskP0Result:
    """Require exactly 32/32 direct passes for a required model-task cell."""

    expected_items = 32
    if not isinstance(manifest, ProductionManifest):
        raise TypeError("required P0 aggregation needs a verified ProductionManifest")
    if not isinstance(adapter, ProductionP0Adapter):
        raise TypeError("required P0 aggregation needs a ProductionP0Adapter")
    if len(items) != expected_items:
        raise ValueError("required model-task P0 aggregation requires exactly 32 items")
    models = {item.model_id for item in items}
    if len(models) != 1:
        raise ValueError("required P0 aggregation needs a single required model")
    model_id = next(iter(models))
    if model_id not in {GRANITE_MODEL_ID, MINISTRAL_MODEL_ID}:
        raise ValueError("required production model must be Granite or Ministral")
    if model_id != adapter.whitebox.model_id:
        raise ValueError("required P0 results must match the bound production adapter")
    scales = {float(item.scale) for item in items}
    if len(scales) != 1:
        raise ValueError("required P0 aggregation needs a single frozen scale")
    scale = next(iter(scales))
    if scale not in PRODUCTION_P0_SCALE_GRID:
        raise ValueError("required P0 aggregation scale is outside the frozen grid")
    expected_identities = tuple(
        adapter.bind_calibration_p0_item(manifest, manifest_item)
        for manifest_item in manifest.pools["calibration_p0"]
    )
    if len(expected_identities) != expected_items:
        raise ValueError("verified calibration_p0 manifest must contain exactly 32 items")
    actual_identities = tuple(item.identity for item in items)
    for identity in actual_identities:
        _validate_bound_identity(identity)
    if (
        len(set(actual_identities)) != expected_items
        or set(actual_identities) != set(expected_identities)
        or {identity.item_id for identity in actual_identities}
        != {identity.item_id for identity in expected_identities}
    ):
        raise ValueError("required P0 results must exactly match the 32 calibration_p0 identities")
    for item in items:
        if item.direct.path != "direct" or item.propagated.path != "propagated":
            raise ValueError("required P0 aggregation found invalid path identities")
        if item.direct.scale != scale or item.propagated.scale != scale:
            raise ValueError("required P0 aggregation found path scale mismatch")
    direct_count = sum(int(item.direct_numerical_pass) for item in items)
    propagated_count = sum(int(item.propagated_routing_pass) for item in items)
    complete = len(items) == expected_items
    direct_pass = complete and direct_count == expected_items
    propagated_pass = direct_pass and propagated_count == expected_items
    if not complete:
        status: ProductionP0DiagnosticStatus = "INCONCLUSIVE"
    elif direct_pass:
        status = "INCONCLUSIVE"
    else:
        status = "INVALID"
    return RequiredTaskP0Result(
        model_id=model_id,
        task_id=_public_task_id(manifest.task),
        scale=scale,
        item_count=len(items),
        expected_items=expected_items,
        direct_pass_count=direct_count,
        propagated_pass_count=propagated_count,
        direct_numerical_pass=direct_pass,
        propagated_routing_pass=propagated_pass,
        diagnostic_status=status,
    )


def select_minimum_common_scale(
    outcomes: dict[float, dict[str, tuple[int, int]]],
    *,
    required_tasks: tuple[str, ...],
) -> float:
    """Select the smallest frozen scale with 32/32 passes on every task."""

    def canonical_task(value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("required production P0 tasks must be exactly ECQA and MATH-500")
        collapsed = value.strip().upper().replace("_", "").replace("-", "")
        mapping = {"ECQA": "ECQA", "MATH500": "MATH-500"}
        canonical = mapping.get(collapsed)
        if canonical is None:
            raise ValueError("required production P0 tasks must be exactly ECQA and MATH-500")
        return canonical

    canonical_required = tuple(canonical_task(task) for task in required_tasks)
    if len(canonical_required) != 2 or set(canonical_required) != {"ECQA", "MATH-500"}:
        raise ValueError("required production P0 tasks must be exactly ECQA and MATH-500")
    if set(outcomes) != set(PRODUCTION_P0_SCALE_GRID):
        raise ValueError("frozen production P0 outcomes must contain the complete four-scale grid")

    validated: dict[float, dict[str, tuple[int, int]]] = {}
    for scale in PRODUCTION_P0_SCALE_GRID:
        task_outcomes = outcomes[scale]
        if not isinstance(task_outcomes, Mapping):
            raise ValueError("frozen production P0 task outcomes must be a mapping")
        canonical_outcomes: dict[str, tuple[int, int]] = {}
        for task, raw_counts in task_outcomes.items():
            try:
                canonical = canonical_task(task)
            except ValueError as exc:
                raise ValueError("frozen production P0 outcomes contain an unknown task") from exc
            if canonical in canonical_outcomes:
                raise ValueError("frozen production P0 outcomes contain duplicate task aliases")
            if not isinstance(raw_counts, tuple) or len(raw_counts) != 2:
                raise ValueError("frozen production P0 outcome counts must be integer pairs")
            passed, total = raw_counts
            if (
                isinstance(passed, bool)
                or isinstance(total, bool)
                or not isinstance(passed, int)
                or not isinstance(total, int)
                or total != 32
                or passed < 0
                or passed > total
            ):
                raise ValueError(
                    "frozen production P0 outcome counts must satisfy 0 <= passed <= 32"
                )
            canonical_outcomes[canonical] = (passed, total)
        if set(canonical_outcomes) != {"ECQA", "MATH-500"}:
            raise ValueError("frozen production P0 outcomes must contain exactly ECQA and MATH-500")
        validated[scale] = canonical_outcomes

    for scale in PRODUCTION_P0_SCALE_GRID:
        if all(validated[scale][task] == (32, 32) for task in canonical_required):
            return scale
    raise ValueError("no common production P0 scale passed every required task at 32/32")
