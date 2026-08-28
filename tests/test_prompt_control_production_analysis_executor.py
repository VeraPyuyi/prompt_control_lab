from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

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
from promptcontrollab.prompt_control_production_executor import ProductionEvidenceStore

_HIDDEN = 40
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
        items: list[ProductionItem] = []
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
    manifest = ProductionManifest(
        task="ecqa",
        split_seed=20260828,
        source_requests=dataset_requests("ecqa"),
        pools=pools,
        exclusions={},
        generation=GenerationProtocol(max_new_tokens=8),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )
    return build_analysis_plan(manifest)


def _runs(plan: ProductionAnalysisPlan) -> tuple[VerifiedProductionRun, ...]:
    runs: list[VerifiedProductionRun] = []
    for seed in range(2101, 2109):
        run_index = seed - 2101
        prompt = np.full((8, _HIDDEN), run_index * 0.001, dtype=np.float32)
        observations: list[RunItemObservation] = []
        for item_index, handle in enumerate(plan.handles):
            sign = 1.0 if item_index % 2 == 0 else -1.0
            states = np.full(
                (1, _HIDDEN),
                run_index * 0.001 + item_index * 1e-6,
                dtype=np.float32,
            )
            risk = float(run_index > 0 and item_index % 5 in {0, 1})
            observations.append(
                observe_run_item(
                    handle,
                    token_normalized_loss=1.0 + seed * 1e-8 * sign,
                    readout_value=float(states.sum()),
                    final_readout_states=states,
                    strict_parseable=True,
                    normalized_parseable=True,
                    conditional_correctness=1.0 - risk,
                    overall_behavior_risk=risk,
                )
            )
        runs.append(
            build_verified_run(
                plan,
                model_id=GRANITE_MODEL_ID,
                seed=seed,
                prompt=prompt,
                observations=observations,
            )
        )
    return tuple(runs)


class _Session:
    def median_embedding_norm(self) -> float:
        return 2.0

    def measure_states(
        self,
        task_id: str,
        prompt: np.ndarray[Any, Any],
        item_ordinal: int,
    ) -> np.ndarray[Any, Any]:
        assert task_id == "ECQA"
        return np.asarray(
            [prompt.mean(axis=0) + item_ordinal * 1e-6],
            dtype=np.float32,
        )

    def readout_and_gradient(
        self,
        task_id: str,
        item_ordinal: int,
        states: np.ndarray[Any, Any],
        readout_view: str,
    ) -> tuple[float, np.ndarray[Any, Any]]:
        assert task_id == "ECQA"
        assert readout_view in {"multi_position", "pre_answer"}
        gradient = np.zeros_like(states, dtype=np.float64)
        gradient[:, 0] = float(item_ordinal % 5 in {0, 1})
        gradient[:, 1] = float(((item_ordinal * 17) % 11) - 5) / 5.0
        return float(np.sum(states * gradient)), gradient


def _spec() -> Any:
    return type(
        "Spec",
        (),
        {
            "schema": "prompt_control_lab.prompt_control_experiment.v3",
            "execution_mode": "production_training",
            "experiment_id": "pcl-iclr27-minimal-production",
            "protocol_groups": {},
            "protocol_dict": lambda self: {
                "schema": "prompt_control_lab.prompt_control_experiment.v3",
                "experiment_id": "pcl-iclr27-minimal-production",
            },
        },
    )()


def test_analysis_cell_runs_resumably_and_seals_heldout_prediction(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_analysis_executor import (
        ProductionAnalysisCell,
        ProductionAnalysisIO,
        execute_production_analysis_cell,
    )

    root = (tmp_path / "evidence").resolve()
    store = ProductionEvidenceStore(root)
    store.initialize(_spec().protocol_dict())
    plan = _plan()
    arrays: dict[str, dict[str, np.ndarray[Any, Any]]] = {}

    def write(path: Path, values: dict[str, np.ndarray[Any, Any]]) -> None:
        arrays[path.as_posix()] = {name: np.asarray(value).copy() for name, value in values.items()}

    io = ProductionAnalysisIO(
        pre_item_boundary=lambda: None,
        write_tensors=write,
        read_tensors=lambda path: arrays[path.as_posix()],
        tensor_exists=lambda path: path.as_posix() in arrays,
    )
    cell = ProductionAnalysisCell(
        model_id=GRANITE_MODEL_ID,
        task_id="ECQA",
        plan=plan,
        runs=_runs(plan),
        selected_scale=0.0025,
        causal_routing_language_enabled=False,
    )

    first = execute_production_analysis_cell(
        store,
        session=_Session(),
        cell=cell,
        io=io,
    )
    second = execute_production_analysis_cell(
        store,
        session=_Session(),
        cell=cell,
        io=io,
    )

    assert first == second
    assert first.status in {"PASS", "FALSIFIED", "INCONCLUSIVE"}
    assert first.full_pair_ids == ("2101-2102", "2101-2103", "2101-2104")
    assert first.heldout_prediction_samples == 600
    terminal = [row for row in store.read_records() if row.get("stage") == "ANALYSIS_CELL_TERMINAL"]
    assert len(terminal) == 1
    assert terminal[0]["heldout_prediction_samples"] == 600
    assert terminal[0]["heldout_consumed_once"] is True
    assert terminal[0]["ig_primary_samples"] == 96


def test_analysis_worker_keeps_missing_pair_cell_inconclusive(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_production_analysis_executor import (
        ProductionAnalysisCell,
        ProductionAnalysisIO,
        execute_production_analysis_cell,
    )

    root = (tmp_path / "evidence").resolve()
    store = ProductionEvidenceStore(root)
    store.initialize(_spec().protocol_dict())
    plan = _plan()
    io = ProductionAnalysisIO(
        pre_item_boundary=lambda: None,
        write_tensors=lambda path, values: None,
        read_tensors=lambda path: {},
        tensor_exists=lambda path: False,
    )

    result = execute_production_analysis_cell(
        store,
        session=_Session(),
        cell=ProductionAnalysisCell(
            model_id=GRANITE_MODEL_ID,
            task_id="ECQA",
            plan=plan,
            runs=_runs(plan)[:8],
            selected_scale=0.0025,
            causal_routing_language_enabled=False,
        ),
        io=io,
        pair_selector=lambda plan, runs: type(
            "Selection",
            (),
            {"full_pairs": (), "eligible_pairs": ()},
        )(),
    )

    assert result.status == "INCONCLUSIVE"
    assert result.reason == "fewer_than_three_eligible_pairs_after_frozen_budget"
