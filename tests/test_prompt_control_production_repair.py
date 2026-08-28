from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_analysis import (
    ProductionAnalysisPlan,
    RunItemObservation,
    VerifiedProductionRun,
    build_analysis_plan,
    build_verified_run,
    observe_run_item,
)
from promptcontrollab.prompt_control_production_data import (
    ECQA_DATASET,
    GenerationProtocol,
    ProductionItem,
    ProductionManifest,
    SourceCoordinate,
    dataset_requests,
)
from promptcontrollab.prompt_control_production_repair import (
    EXPANDED_REPAIR_STREAMS,
    ProductionRepairEvaluationRequest,
    ProductionRepairTrainingCompletion,
    ProductionRepairTrainingRequest,
    RepairHeldoutMeasurement,
    build_production_repair_plan,
    complete_repair_training,
    decide_repair_gate,
    execute_production_repairs,
    observe_repair_heldout,
)

_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}


def _plan() -> ProductionAnalysisPlan:
    pools: dict[str, tuple[ProductionItem, ...]] = {}
    row = 0
    for pool, count in _POOL_COUNTS.items():
        items = []
        for index in range(count):
            items.append(
                ProductionItem(
                    item_id=f"ecqa:{pool}:{index:03d}",
                    task="ecqa",
                    source=SourceCoordinate(ECQA_DATASET, None, "validation", row),
                    prompt=f"question {row}",
                    gold="A",
                    canonical_answer="A",
                    stratum="A",
                )
            )
            row += 1
        pools[pool] = tuple(items)
    return build_analysis_plan(
        ProductionManifest(
            task="ecqa",
            split_seed=20260828,
            source_requests=dataset_requests("ecqa"),
            pools=pools,
            exclusions={},
            generation=GenerationProtocol(max_new_tokens=8),
            model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
        )
    )


def _run(
    plan: ProductionAnalysisPlan,
    seed: int,
    *,
    calibration_risk: float | None = None,
) -> VerifiedProductionRun:
    coefficient = (seed - 2100) * 0.001
    risk = float((seed - 2101) % 4) / 10.0 if calibration_risk is None else calibration_risk
    records: list[RunItemObservation] = []
    for index, handle in enumerate(plan.handles):
        sign = 1.0 if index % 2 == 0 else -1.0
        item_risk = risk if handle.role in {"calibration_p0", "calibration_core"} else 0.0
        records.append(
            observe_run_item(
                handle,
                token_normalized_loss=1.0 + coefficient * sign,
                readout_value=coefficient,
                final_readout_states=np.asarray([[coefficient, sign]], dtype=np.float32),
                strict_parseable=True,
                normalized_parseable=True,
                conditional_correctness=1.0 - item_risk,
                overall_behavior_risk=item_risk,
            )
        )
    return build_verified_run(
        plan,
        model_id=GRANITE_MODEL_ID,
        seed=seed,
        prompt=np.full((8, 2), coefficient, dtype=np.float32),
        observations=records,
    )


def _runs(plan: ProductionAnalysisPlan, count: int = 8) -> tuple[VerifiedProductionRun, ...]:
    records = []
    for seed in range(2101, 2101 + count):
        risk = 0.8 if seed == 2101 else (0.2 if seed == 2102 else 0.3)
        records.append(_run(plan, seed, calibration_risk=risk))
    return tuple(records)


def _selection_losses(runs: Sequence[VerifiedProductionRun]) -> dict[int, float]:
    return {run.seed: 1.0 + (run.seed - 2101) * 1e-4 for run in runs}


def test_repair_plan_reselects_first_pair_and_uses_calibration_only_for_start() -> None:
    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    repair_plan = build_production_repair_plan(
        analysis_plan,
        runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"control": True, "state": False},
    )

    assert repair_plan.pair_id == "2101-2102"
    assert repair_plan.start_seed == 2101
    assert repair_plan.reference_seed == 2102
    assert repair_plan.calibration_risk_by_seed == ((2101, 0.8), (2102, 0.2))
    assert len(repair_plan.training_handles) == 200
    assert {handle.role for handle in repair_plan.training_handles} == {
        "calibration_p0",
        "calibration_core",
    }
    assert len(repair_plan.heldout_handles) == 200
    assert {handle.role for handle in repair_plan.heldout_handles} == {"fully_heldout"}
    assert tuple(stream.stream for stream in repair_plan.streams) == (3101, 3102, 3103, 3104)
    for stream in repair_plan.streams:
        selected, random, wrong = stream.arms
        assert selected.arm == "selected" and selected.family.value == "state"
        assert random.arm == "random"
        assert wrong.arm == "wrong" and wrong.family.value == "route"
        if random.family.value == "route":
            assert random.objective == "direct_pre_answer"
        assert wrong.objective == "direct_pre_answer"

    tied_runs = tuple(_run(analysis_plan, seed, calibration_risk=0.4) for seed in range(2101, 2109))
    tied = build_production_repair_plan(
        analysis_plan,
        tied_runs,
        selection_losses=_selection_losses(tied_runs),
        diagnostic_outcomes={"parse": False},
    )
    assert tied.start_seed == 2101


def test_repair_stream_budget_is_explicit_and_not_inferred_from_training_seed_count() -> None:
    analysis_plan = _plan()
    expanded_runs = _runs(analysis_plan, count=16)

    first_stage = build_production_repair_plan(
        analysis_plan,
        expanded_runs,
        selection_losses=_selection_losses(expanded_runs),
        diagnostic_outcomes={"state": False},
    )
    confirmation = build_production_repair_plan(
        analysis_plan,
        expanded_runs,
        selection_losses=_selection_losses(expanded_runs),
        diagnostic_outcomes={"state": False},
        repair_streams=EXPANDED_REPAIR_STREAMS,
    )

    assert tuple(stream.stream for stream in first_stage.streams) == (3101, 3102, 3103, 3104)
    assert tuple(stream.stream for stream in confirmation.streams) == tuple(range(3101, 3109))
    with pytest.raises(ValueError, match="repair streams must equal"):
        build_production_repair_plan(
            analysis_plan,
            expanded_runs,
            selection_losses=_selection_losses(expanded_runs),
            diagnostic_outcomes={"state": False},
            repair_streams=(3101, 3103),
        )


class _Backend:
    def __init__(self, *, selected_loss_failure: bool = False) -> None:
        self.events: list[tuple[str, int, str]] = []
        self.selected_loss_failure = selected_loss_failure

    def train(self, request: ProductionRepairTrainingRequest) -> ProductionRepairTrainingCompletion:
        self.events.append(("train", request.stream, request.arm))
        margin_multiplier = 2.0 if self.selected_loss_failure and request.arm == "selected" else 0.5
        return complete_repair_training(
            request,
            final_prompt=np.asarray(request.start_prompt, dtype=np.float32) + np.float32(1e-4),
            selection_loss_after=request.selection_loss_start
            + margin_multiplier * request.equivalence_margin,
            completed_updates=25,
            training_example_count=200,
            effective_batch_size=8,
            learning_rate=0.03,
            task_gradient_norm_first_step=2.0,
            auxiliary_gradient_norm_first_step=0.2,
        )

    def evaluate(
        self, request: ProductionRepairEvaluationRequest
    ) -> tuple[RepairHeldoutMeasurement, ...]:
        assert self.events[-1] == ("train", request.stream, request.arm)
        self.events.append(("evaluate", request.stream, request.arm))
        base_risk = {"selected": 0.1, "random": 0.4, "wrong": 0.6}[request.arm]
        records = []
        for index, handle in enumerate(request.heldout_handles):
            parse_failure = request.arm != "selected" and index % 10 == 0
            conditional_error = None if parse_failure else base_risk
            overall = 1.0 if parse_failure else base_risk
            records.append(
                observe_repair_heldout(
                    request,
                    handle,
                    overall_behavior_risk=overall,
                    parse_failure=parse_failure,
                    conditional_error=conditional_error,
                )
            )
        return tuple(records)


def test_executor_calls_real_backend_then_exact_heldout_and_reports_pass() -> None:
    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    repair_plan = build_production_repair_plan(
        analysis_plan,
        runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"control": False},
    )
    backend = _Backend()

    result = execute_production_repairs(
        repair_plan,
        backend,
        bootstrap_samples=200,
        bootstrap_seed=20260828,
    )

    assert len(backend.events) == 4 * 3 * 2
    assert all(
        backend.events[index][0:1] == ("train",) and backend.events[index + 1][0:1] == ("evaluate",)
        for index in range(0, len(backend.events), 2)
    )
    assert len(result.arm_runs) == 12
    assert all(len(run.measurements) == 200 for run in result.arm_runs)
    assert all(run.training.final_prompt.flags.writeable is False for run in result.arm_runs)
    assert result.selected_vs_random.overall_risk.estimate > 0.0
    assert result.selected_vs_wrong.overall_risk.estimate > 0.0
    assert result.decision == "PASS"
    assert result.scientific_status == "INCONCLUSIVE"


def test_training_completion_rejects_unmatched_budget_and_precomputed_measurements() -> None:
    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    repair_plan = build_production_repair_plan(
        analysis_plan,
        runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"control": False},
    )
    request = repair_plan.training_request(repair_plan.streams[0], "selected")

    with pytest.raises(ValueError, match="first-step auxiliary-to-task norm ratio"):
        complete_repair_training(
            request,
            final_prompt=request.start_prompt,
            selection_loss_after=request.selection_loss_start,
            completed_updates=25,
            training_example_count=200,
            effective_batch_size=8,
            learning_rate=0.03,
            task_gradient_norm_first_step=2.0,
            auxiliary_gradient_norm_first_step=0.3,
        )
    with pytest.raises(ValueError, match="exactly 25 updates"):
        complete_repair_training(
            request,
            final_prompt=request.start_prompt,
            selection_loss_after=request.selection_loss_start,
            completed_updates=24,
            training_example_count=200,
            effective_batch_size=8,
            learning_rate=0.03,
            task_gradient_norm_first_step=2.0,
            auxiliary_gradient_norm_first_step=0.2,
        )

    class PrecomputedBackend:
        def train(self, _request: ProductionRepairTrainingRequest) -> dict[str, Any]:
            return {"simulated": True}

        def evaluate(self, _request: ProductionRepairEvaluationRequest) -> tuple[()]:
            return ()

    with pytest.raises(TypeError, match="bound training completion"):
        execute_production_repairs(
            repair_plan,
            cast(Any, PrecomputedBackend()),
            bootstrap_samples=50,
            bootstrap_seed=1,
        )


def test_repair_gate_falsifies_nonpositive_or_noninferior_and_keeps_ci_uncertain() -> None:
    assert (
        decide_repair_gate(
            selected_noninferior=True,
            random_estimate=0.1,
            random_ci_low=0.01,
            wrong_estimate=0.2,
            wrong_ci_low=0.02,
        )
        == "PASS"
    )
    assert (
        decide_repair_gate(
            selected_noninferior=True,
            random_estimate=0.1,
            random_ci_low=-0.01,
            wrong_estimate=0.2,
            wrong_ci_low=0.02,
        )
        == "INCONCLUSIVE"
    )
    assert (
        decide_repair_gate(
            selected_noninferior=True,
            random_estimate=0.0,
            random_ci_low=-0.01,
            wrong_estimate=0.2,
            wrong_ci_low=0.02,
        )
        == "FALSIFIED"
    )
    assert (
        decide_repair_gate(
            selected_noninferior=False,
            random_estimate=0.2,
            random_ci_low=0.1,
            wrong_estimate=0.2,
            wrong_ci_low=0.1,
        )
        == "FALSIFIED"
    )

    backend = _Backend(selected_loss_failure=True)
    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    repair_plan = build_production_repair_plan(
        analysis_plan,
        runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"parse": False},
    )
    result = execute_production_repairs(
        repair_plan,
        backend,
        bootstrap_samples=100,
        bootstrap_seed=9,
    )
    assert result.decision == "FALSIFIED"
    assert result.scientific_status == "FALSIFIED"


def test_resumable_repair_backend_runs_exact_budget_and_reuses_completed_evidence(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_production_repair_executor import (
        ProductionRepairIO,
        ResumableProductionRepairBackend,
    )

    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    repair_plan = build_production_repair_plan(
        analysis_plan,
        runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"state": False},
    )
    arrays: dict[str, dict[str, np.ndarray[Any, Any]]] = {}

    class Engine:
        gradient_calls = 0
        behavior_calls = 0

        def gradients(
            self,
            request: ProductionRepairTrainingRequest,
            handle: Any,
            prompt: np.ndarray[Any, Any],
        ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
            del handle
            self.gradient_calls += 1
            task = np.full_like(prompt, 0.02, dtype=np.float32)
            auxiliary = np.asarray(prompt - request.reference_prompt, dtype=np.float32)
            if not np.any(auxiliary):
                auxiliary = np.full_like(prompt, 0.01, dtype=np.float32)
            return task, auxiliary

        def selection_loss(
            self,
            request: ProductionRepairTrainingRequest,
            prompt: np.ndarray[Any, Any],
        ) -> float:
            del prompt
            return request.selection_loss_start

        def behavior(
            self,
            request: ProductionRepairEvaluationRequest,
            handle: Any,
        ) -> tuple[float, bool, float | None]:
            del handle
            self.behavior_calls += 1
            risk = {"selected": 0.1, "random": 0.4, "wrong": 0.6}[request.arm]
            return risk, False, risk

    engine = Engine()
    io = ProductionRepairIO(
        root=tmp_path.resolve(),
        pre_item_boundary=lambda: None,
        write_tensors=lambda path, values: arrays.__setitem__(
            path.as_posix(),
            {name: np.asarray(value).copy() for name, value in values.items()},
        ),
        read_tensors=lambda path: arrays[path.as_posix()],
        tensor_exists=lambda path: path.as_posix() in arrays,
    )
    backend = ResumableProductionRepairBackend(engine, io=io)

    first = execute_production_repairs(
        repair_plan,
        backend,
        bootstrap_samples=100,
        bootstrap_seed=20260828,
    )
    gradient_calls = engine.gradient_calls
    behavior_calls = engine.behavior_calls
    second = execute_production_repairs(
        repair_plan,
        backend,
        bootstrap_samples=100,
        bootstrap_seed=20260828,
    )

    assert first.decision == second.decision == "PASS"
    assert gradient_calls == 4 * 3 * 25 * 8
    assert behavior_calls == 4 * 3 * 200
    assert engine.gradient_calls == gradient_calls
    assert engine.behavior_calls == behavior_calls
    assert all(
        run.training.auxiliary_gradient_norm_first_step
        == pytest.approx(0.1 * run.training.task_gradient_norm_first_step)
        for run in first.arm_runs
    )


def test_repair_cell_records_one_terminal_result_and_is_idempotent(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore
    from promptcontrollab.prompt_control_production_repair_executor import (
        ProductionRepairCell,
        execute_production_repair_cell,
    )

    analysis_plan = _plan()
    runs = _runs(analysis_plan)
    store = ProductionEvidenceStore((tmp_path / "evidence").resolve())
    store.initialize({"schema": "test.production.repair"})
    cell = ProductionRepairCell(
        model_id=GRANITE_MODEL_ID,
        task_id="ECQA",
        analysis_plan=analysis_plan,
        runs=runs,
        selection_losses=_selection_losses(runs),
        diagnostic_outcomes={"control": True, "state": False},
    )
    backend = _Backend()

    first = execute_production_repair_cell(
        store,
        cell=cell,
        backend=backend,
        bootstrap_samples=100,
    )
    events = tuple(backend.events)
    second = execute_production_repair_cell(
        store,
        cell=cell,
        backend=backend,
        bootstrap_samples=100,
    )

    assert first == second
    assert first.decision == "PASS"
    assert tuple(backend.events) == events
    terminal = [row for row in store.read_records() if row.get("stage") == "REPAIR_CELL_TERMINAL"]
    assert len(terminal) == 1
    assert terminal[0]["repair_stream_count"] == 4
    assert terminal[0]["heldout_measurement_count"] == 4 * 3 * 200
