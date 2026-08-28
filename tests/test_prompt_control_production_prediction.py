from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

from promptcontrollab.prompt_control_hf import (
    GRANITE_MODEL_ID,
    MINISTRAL_MODEL_ID,
    QWEN_MODEL_ID,
)
from promptcontrollab.prompt_control_production_analysis import (
    CalibrationDeltaObservation,
    ProductionAnalysisPlan,
    RunItemObservation,
    VerifiedProductionRun,
    build_analysis_plan,
    build_verified_run,
    observe_calibration_delta,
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
    PREDICTION_BOOTSTRAP_SAMPLES,
    RANDOM_SUBSPACE_COUNT,
    RIDGE_ALPHA_GRID,
    GradientExecutionRequest,
    RidgeSelectionCandidate,
    build_production_prediction_plan,
    calibrate_matched_recall_gate,
    collect_prediction_gradient_receipts,
    evaluate_production_prediction_terminal,
    fit_production_predictors,
    join_prediction_evidence,
    select_one_se_ridge_candidate,
)
from promptcontrollab.prompt_control_production_subspace import (
    CrossFittedProductionSubspace,
    fit_cross_fitted_production_subspace,
)

_POOL_COUNTS = {
    "optimization": 128,
    "selection": 64,
    "calibration_p0": 32,
    "calibration_core": 168,
    "development": 100,
    "fully_heldout": 200,
}
_HIDDEN = 40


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
        state_direction = np.zeros(_HIDDEN, dtype=np.float32)
        state_direction[:4] = (1.0, sign, 0.5, -0.5)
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


def _calibration_deltas(
    plan: ProductionAnalysisPlan,
) -> Iterator[CalibrationDeltaObservation]:
    core = tuple(handle for handle in plan.handles if handle.role == "calibration_core")
    for draw_id in range(32):
        for item_index, handle in enumerate(core):
            delta = np.zeros(_HIDDEN, dtype=np.float32)
            coordinate = (draw_id + item_index) % _HIDDEN
            delta[coordinate] = np.float32(1.0 + (item_index % 7) * 0.05)
            yield observe_calibration_delta(
                handle,
                draw_id=draw_id,
                position_index=0,
                delta=delta,
            )


def _evidence():
    plan = build_analysis_plan(_manifest())
    runs = tuple(_run(plan, seed) for seed in range(2101, 2109))
    prediction_plan = build_production_prediction_plan(plan, runs)
    seen_requests: list[GradientExecutionRequest] = []

    def gradient_executor(request: GradientExecutionRequest) -> np.ndarray:
        seen_requests.append(request)
        assert not hasattr(request, "comparison_observation")
        assert not hasattr(request, "right_observation")
        assert not hasattr(request, "target_behavior_instability")
        assert not hasattr(request, "score_only")
        target_signal = float(request.item_handle.ordinal % 5 in {0, 1})
        nuisance = float(((request.item_handle.ordinal * 17) % 11) - 5) / 5.0
        gradient = np.zeros(request.reference_states.shape, dtype=np.float32)
        gradient[:, 0] = target_signal
        gradient[:, 1] = nuisance
        return gradient

    receipts = collect_prediction_gradient_receipts(prediction_plan, gradient_executor)
    evidence = join_prediction_evidence(prediction_plan, receipts)
    subspace = fit_cross_fitted_production_subspace(
        plan,
        _calibration_deltas(plan),
        hidden_dimension=_HIDDEN,
    )
    return prediction_plan, runs, receipts, evidence, subspace, tuple(seen_requests)


def test_gradient_capability_hides_outcomes_and_seals_collection_and_join() -> None:
    prediction_plan, runs, receipts, evidence, _subspace, seen_requests = _evidence()

    assert prediction_plan.pair_ids == ("2101-2102", "2101-2103", "2101-2104")
    assert len(prediction_plan.selection_sample_handles) == 3 * 300
    assert len(prediction_plan.development_sample_handles) == 3 * 100
    assert prediction_plan.heldout_sample_count == 3 * 200
    assert len(receipts.receipts) == len(seen_requests) == 3 * 500
    assert not hasattr(prediction_plan.sample_handles[0], "left_observation")
    assert not hasattr(prediction_plan.sample_handles[0], "right_observation")
    assert not hasattr(evidence, "heldout_observations")
    first = evidence.selection_observations[0]
    assert first.target_behavior_instability in {0.0, 1.0}
    assert first.score_only >= 0.0
    with pytest.raises(ValueError):
        first.reference_gradients.setflags(write=True)
    with pytest.raises(TypeError):
        replace(first.sample_handle, item_handle=prediction_plan.analysis_plan.handles[1])
    with pytest.raises(TypeError):
        replace(first, score_only=999.0)
    with pytest.raises(RuntimeError, match="already been collected"):
        collect_prediction_gradient_receipts(
            prediction_plan,
            lambda request: np.zeros(request.reference_states.shape, dtype=np.float32),
        )
    with pytest.raises(RuntimeError, match="already been joined"):
        join_prediction_evidence(prediction_plan, receipts)
    with pytest.raises(RuntimeError, match="already exists"):
        build_production_prediction_plan(prediction_plan.analysis_plan, runs)


def test_predictor_requires_factory_bound_subspace_and_freezes_all_baselines() -> None:
    prediction_plan, _runs, _receipts, evidence, subspace, _requests = _evidence()
    bundle = fit_production_predictors(prediction_plan, subspace, evidence)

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
    with pytest.raises(TypeError, match="must be fitted"):
        CrossFittedProductionSubspace()


def test_ridge_one_se_uses_strongest_regularization_for_equal_errors() -> None:
    candidates = tuple(
        RidgeSelectionCandidate(alpha, 0.25, 0.0) for alpha in RIDGE_ALPHA_GRID
    )

    selected = select_one_se_ridge_candidate(candidates)

    assert selected.alpha == max(RIDGE_ALPHA_GRID) == 10000.0


def test_terminal_combines_prediction_and_gate_and_consumes_heldout_once() -> None:
    prediction_plan, _runs, _receipts, evidence, subspace, _requests = _evidence()
    bundle = fit_production_predictors(prediction_plan, subspace, evidence)
    thresholds = calibrate_matched_recall_gate(bundle, evidence)

    assert thresholds.development_item_count == 100
    assert thresholds.development_pair_count == 3
    assert thresholds.pcl_true_accept_recall == pytest.approx(
        thresholds.score_true_accept_recall
    )
    terminal = evaluate_production_prediction_terminal(bundle, thresholds, evidence)
    result = terminal.prediction
    assert result.sample_count == 3 * 200
    assert result.item_count == 200
    assert result.pair_count == 3
    assert result.random_baseline_aggregation == "per_item_median_of_32"
    assert result.norm_improvement is not None
    assert result.random_improvement is not None
    assert result.norm_improvement.requested_samples == PREDICTION_BOOTSTRAP_SAMPLES
    first = result.rows[0]
    assert first.random_prediction == pytest.approx(float(np.median(first.random_predictions)))
    assert len(first.random_predictions) == 32
    assert result.norm_improvement.n_items == 200
    assert result.norm_improvement.n_runs == 3
    assert result.random_improvement.n_items == 200
    assert result.random_improvement.n_runs == 3
    assert result.decision in {"PASS", "FALSIFIED", "INCONCLUSIVE"}

    gate = terminal.false_accept_gate
    assert gate.item_count == 200
    assert gate.pair_count == 3
    assert 0.0 <= gate.pcl_true_accept_recall <= 1.0
    assert 0.0 <= gate.score_true_accept_recall <= 1.0
    assert gate.decision in {"PASS", "FALSIFIED", "INCONCLUSIVE"}
    if gate.score_false_accept_rate == 0.0:
        assert gate.reduction_fraction is None
        assert gate.decision == "INCONCLUSIVE"
    else:
        assert gate.reduction_fraction == pytest.approx(
            1.0 - gate.pcl_false_accept_rate / gate.score_false_accept_rate
        )
    with pytest.raises(RuntimeError, match="already been consumed"):
        evaluate_production_prediction_terminal(bundle, thresholds, evidence)


def test_degenerate_bootstrap_returns_inconclusive_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction_plan, _runs, _receipts, evidence, subspace, _requests = _evidence()
    bundle = fit_production_predictors(prediction_plan, subspace, evidence)
    thresholds = calibrate_matched_recall_gate(bundle, evidence)

    def fail_bootstrap(*_args: object, **_kwargs: object) -> object:
        raise ValueError(
            "too few successful two-way bootstrap draws; the item-by-run panel is too sparse"
        )

    monkeypatch.setattr(
        "promptcontrollab.prompt_control_production_prediction.two_way_cluster_bootstrap",
        fail_bootstrap,
    )
    terminal = evaluate_production_prediction_terminal(bundle, thresholds, evidence)

    assert terminal.prediction.decision == "INCONCLUSIVE"
    assert terminal.prediction.bootstrap_status == "inconclusive"
    assert terminal.prediction.bootstrap_reason == (
        "insufficient_successful_two_way_bootstrap_draws"
    )
    assert terminal.prediction.norm_improvement is None
    assert terminal.prediction.random_improvement is None
