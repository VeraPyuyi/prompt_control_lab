from __future__ import annotations

from dataclasses import replace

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
from promptcontrollab.prompt_control_production_prediction import (
    RANDOM_SUBSPACE_COUNT,
    build_production_prediction_plan,
    calibrate_matched_recall_gate,
    evaluate_false_accept_gate,
    evaluate_heldout_prediction,
    fit_production_predictors,
    observe_prediction_sample,
)
from promptcontrollab.prompt_control_production_subspace import (
    CrossFittedProductionSubspace,
)

_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}
_HIDDEN = 4


def _manifest() -> ProductionManifest:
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
    return ProductionManifest(
        task="ecqa",
        split_seed=20260828,
        source_requests=dataset_requests("ecqa"),
        pools=pools,
        exclusions={},
        generation=GenerationProtocol(max_new_tokens=8),
        model_ids=(GRANITE_MODEL_ID, MINISTRAL_MODEL_ID, QWEN_MODEL_ID),
    )


def _run(plan: ProductionAnalysisPlan, seed: int) -> VerifiedProductionRun:
    run_index = seed - 2101
    loss_coefficient = (seed - 2100) * 0.001
    observations: list[RunItemObservation] = []
    for item_index, handle in enumerate(plan.handles):
        sign = 1.0 if item_index % 2 == 0 else -1.0
        state_direction = np.asarray(
            [1.0, sign, 0.5, -0.5],
            dtype=np.float32,
        )
        state = np.asarray([run_index * 0.01 * state_direction], dtype=np.float32)
        behavior_risk = float(run_index > 0 and item_index % 5 in {0, 1})
        observations.append(
            observe_run_item(
                handle,
                token_normalized_loss=1.0 + loss_coefficient * sign,
                readout_value=float(run_index) * 0.01,
                final_readout_states=state,
                strict_parseable=True,
                normalized_parseable=True,
                conditional_correctness=1.0 - behavior_risk,
                overall_behavior_risk=behavior_risk,
            )
        )
    return build_verified_run(
        plan,
        model_id=GRANITE_MODEL_ID,
        seed=seed,
        prompt=np.full((8, _HIDDEN), run_index * 0.001, dtype=np.float32),
        observations=observations,
    )


def _subspace() -> CrossFittedProductionSubspace:
    basis = np.zeros((_HIDDEN, 1), dtype=np.float64)
    basis[0, 0] = 1.0
    projector = basis @ basis.T
    second_moment = np.diag([4.0, 1.0, 0.5, 0.25])
    return CrossFittedProductionSubspace(
        rank=1,
        state_dimension=_HIDDEN,
        observation_count=32 * 168,
        basis=basis,
        projector=projector,
        second_moment=second_moment,
        spectrum=np.asarray([4.0, 1.0, 0.5, 0.25]),
        spectral_tail=np.asarray([1.0, 0.5, 0.25]),
        tail_energy=1.75,
        candidates=(),
        folds=(),
    )


def _evidence():
    plan = build_analysis_plan(_manifest())
    runs = tuple(_run(plan, seed) for seed in range(2101, 2109))
    prediction_plan = build_production_prediction_plan(plan, runs)
    records = []
    for sample in prediction_plan.sample_handles:
        target_signal = float(sample.item_handle.ordinal % 5 in {0, 1})
        nuisance = float(((sample.item_handle.ordinal * 17) % 11) - 5) / 5.0
        gradient = np.asarray([[target_signal, nuisance, 0.0, 0.0]], dtype=np.float32)
        records.append(observe_prediction_sample(sample, reference_gradients=gradient))
    return prediction_plan, tuple(records)


def test_prediction_plan_binds_exact_real_pairs_and_immutable_sample_evidence() -> None:
    prediction_plan, records = _evidence()

    assert prediction_plan.pair_ids == ("2101-2102", "2101-2103", "2101-2104")
    assert len(prediction_plan.selection_sample_handles) == 3 * 300
    assert len(prediction_plan.development_sample_handles) == 3 * 100
    assert len(prediction_plan.heldout_sample_handles) == 3 * 200
    assert len(records) == 3 * 500
    first = records[0]
    assert first.target_behavior_instability in {0.0, 1.0}
    assert first.score_only >= 0.0
    with pytest.raises(ValueError):
        first.reference_gradients.setflags(write=True)
    with pytest.raises(TypeError):
        replace(first.sample_handle, item_handle=prediction_plan.analysis_plan.handles[1])
    with pytest.raises(TypeError):
        replace(first, score_only=999.0)


def test_predictor_fit_is_selection_only_and_freezes_all_baselines() -> None:
    prediction_plan, records = _evidence()
    selection_records = tuple(record for record in records if record.role != "fully_heldout")
    bundle = fit_production_predictors(
        prediction_plan,
        _subspace(),
        selection_records,
    )

    assert bundle.training_sample_count == 3 * 300
    assert bundle.cross_validation_folds == 5
    assert len(bundle.random_models) == RANDOM_SUBSPACE_COUNT == 32
    assert len(bundle.random_projectors) == 32
    assert bundle.primary_model.feature_names == (
        "within_first_order",
        "outside_first_order",
        "state_norm_start",
        "state_norm_end",
        "prompt_difference_norm",
        "spectral_tail",
    )
    assert bundle.norm_only_model.feature_names == (
        "state_norm_start",
        "state_norm_end",
        "prompt_difference_norm",
    )
    with pytest.raises(ValueError, match="selection sample set"):
        fit_production_predictors(
            prediction_plan,
            _subspace(),
            (*selection_records[:-1], next(r for r in records if r.role == "fully_heldout")),
        )


def test_heldout_prediction_uses_per_item_random_median_and_two_way_bootstrap() -> None:
    prediction_plan, records = _evidence()
    selection_records = tuple(record for record in records if record.role != "fully_heldout")
    heldout_records = tuple(record for record in records if record.role == "fully_heldout")
    bundle = fit_production_predictors(prediction_plan, _subspace(), selection_records)
    result = evaluate_heldout_prediction(
        bundle,
        heldout_records,
        bootstrap_samples=300,
        bootstrap_seed=20260828,
    )

    assert result.sample_count == 3 * 200
    assert result.item_count == 200
    assert result.pair_count == 3
    assert result.random_baseline_aggregation == "per_item_median_of_32"
    first = result.rows[0]
    assert first.random_prediction == pytest.approx(float(np.median(first.random_predictions)))
    assert len(first.random_predictions) == 32
    assert result.norm_improvement.n_items == 200
    assert result.norm_improvement.n_runs == 3
    assert result.random_improvement.n_items == 200
    assert result.random_improvement.n_runs == 3
    assert result.decision in {"PASS", "FALSIFIED", "INCONCLUSIVE"}


def test_matched_recall_gate_uses_development_then_fixed_heldout_thresholds() -> None:
    prediction_plan, records = _evidence()
    selection_records = tuple(record for record in records if record.role != "fully_heldout")
    development_records = tuple(record for record in records if record.role == "development")
    heldout_records = tuple(record for record in records if record.role == "fully_heldout")
    bundle = fit_production_predictors(prediction_plan, _subspace(), selection_records)
    thresholds = calibrate_matched_recall_gate(bundle, development_records)

    assert thresholds.development_item_count == 100
    assert thresholds.development_pair_count == 3
    assert thresholds.pcl_true_accept_recall == pytest.approx(thresholds.score_true_accept_recall)
    result = evaluate_false_accept_gate(bundle, thresholds, heldout_records)
    assert result.item_count == 200
    assert result.pair_count == 3
    assert 0.0 <= result.pcl_true_accept_recall <= 1.0
    assert 0.0 <= result.score_true_accept_recall <= 1.0
    assert result.decision in {"PASS", "FALSIFIED", "INCONCLUSIVE"}
    if result.score_false_accept_rate == 0.0:
        assert result.reduction_fraction is None
        assert result.decision == "INCONCLUSIVE"
    else:
        assert result.reduction_fraction == pytest.approx(
            1.0 - result.pcl_false_accept_rate / result.score_false_accept_rate
        )
