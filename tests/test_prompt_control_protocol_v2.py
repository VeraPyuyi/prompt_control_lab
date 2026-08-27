from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

MODEL_IDS = (
    "ibm-granite/granite-4.1-8b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "Qwen/Qwen3.5-9B",
)
ROOT = Path(__file__).resolve().parents[1]

APPROVED_SHARED_CAPACITY_POLICY: dict[str, object] = {
    "mode": "shared_capacity",
    "admission_window_seconds": 600,
    "poll_seconds": 60,
    "minimum_free_memory_mib": 57344,
    "process_memory_cap_mib": 45056,
    "reserve_memory_mib": 12288,
    "maximum_external_growth_mib": 2048,
    "maximum_median_utilization_percent": 40,
    "maximum_peak_utilization_percent": 70,
    "emergency_free_memory_mib": 10240,
    "external_growth_stop_mib": 8192,
    "maximum_parallel_models": 3,
}


def _without_gpu_sharing(text: str) -> str:
    lines: list[str] = []
    skipping = False
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip(" "))
        if line.strip() == "gpu_sharing:" and indent == 2:
            skipping = True
            continue
        if skipping and (not line.strip() or indent > 2):
            continue
        skipping = False
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


def _write_v2(path: Path, *, mode: str = "pilot_training") -> None:
    text = (ROOT / "examples/prompt_control_iclr26.yaml").read_text(encoding="utf-8")
    text = _without_gpu_sharing(text)
    text = text.replace("execution_mode: pilot_training", f"execution_mode: {mode}")
    text = text.replace(
        "evidence_dir: ../runs/prompt-control-iclr26-three-model-pilot",
        "evidence_dir: evidence/pcl-three-model-pilot",
    )
    path.write_text(text, encoding="utf-8")


def _write_v2_with_gpu_sharing(path: Path, policy: object) -> None:
    _write_v2(path)
    text = path.read_text(encoding="utf-8").rstrip()
    if isinstance(policy, Mapping):
        policy_lines = ["  gpu_sharing:"]
        policy_lines.extend(
            f"    {key}: {_yaml_scalar(value)}" for key, value in policy.items()
        )
    else:
        policy_lines = [f"  gpu_sharing: {_yaml_scalar(policy)}"]
    policy_text = "\n".join(policy_lines)
    path.write_text(f"{text}\n{policy_text}\n", encoding="utf-8")


def _yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def test_v2_without_gpu_sharing_remains_valid_and_exclusive_by_default(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "exclusive.yaml"
    _write_v2(path)

    spec = load_prompt_control_spec(path)

    assert "gpu_sharing" not in spec.protocol_groups["runtime"]


def test_v2_accepts_and_normalizes_frozen_shared_capacity_policy(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "shared.yaml"
    _write_v2_with_gpu_sharing(path, APPROVED_SHARED_CAPACITY_POLICY)

    spec = load_prompt_control_spec(path)

    runtime_policy = spec.protocol_groups["runtime"]["gpu_sharing"]
    assert runtime_policy == APPROVED_SHARED_CAPACITY_POLICY
    assert spec.protocol_dict()["groups"]["runtime"]["gpu_sharing"] == (
        APPROVED_SHARED_CAPACITY_POLICY
    )


def test_v2_rejects_unknown_shared_capacity_field(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    policy["unapproved_limit"] = 1
    path = tmp_path / "unknown-shared-field.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(ValueError, match=r"runtime\.gpu_sharing.*unknown fields"):
        load_prompt_control_spec(path)


def test_v2_rejects_missing_shared_capacity_field(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    del policy["emergency_free_memory_mib"]
    path = tmp_path / "missing-shared-field.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(ValueError, match=r"runtime\.gpu_sharing.*missing required fields"):
        load_prompt_control_spec(path)


@pytest.mark.parametrize(
    "field_name",
    [
        "admission_window_seconds",
        "poll_seconds",
        "minimum_free_memory_mib",
        "process_memory_cap_mib",
        "reserve_memory_mib",
        "maximum_external_growth_mib",
        "maximum_median_utilization_percent",
        "maximum_peak_utilization_percent",
        "emergency_free_memory_mib",
        "external_growth_stop_mib",
        "maximum_parallel_models",
    ],
)
def test_v2_rejects_drift_from_frozen_shared_capacity_numbers(
    tmp_path: Path, field_name: str
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    approved = policy[field_name]
    assert isinstance(approved, int)
    policy[field_name] = approved + 1
    path = tmp_path / f"wrong-{field_name}.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(ValueError, match=rf"runtime\.gpu_sharing\.{field_name}"):
        load_prompt_control_spec(path)


def test_v2_rejects_near_but_distinct_shared_capacity_number(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    policy["admission_window_seconds"] = 600.0000000000001
    path = tmp_path / "near-shared-threshold.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(
        ValueError,
        match=r"runtime\.gpu_sharing\.admission_window_seconds",
    ):
        load_prompt_control_spec(path)


def test_v2_rejects_boolean_inside_numeric_protocol_sequence(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "boolean-rank.yaml"
    _write_v2(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "  rank_grid: 1, 2, 4, 8, 16, 32",
            "  rank_grid:\n    - true\n    - 2\n    - 4\n    - 8\n    - 16\n    - 32",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"cf_ped\.rank_grid.*boolean"):
        load_prompt_control_spec(path)


@pytest.mark.parametrize(
    "field_name",
    [
        "admission_window_seconds",
        "poll_seconds",
        "minimum_free_memory_mib",
        "process_memory_cap_mib",
        "reserve_memory_mib",
        "maximum_external_growth_mib",
        "maximum_median_utilization_percent",
        "maximum_peak_utilization_percent",
        "emergency_free_memory_mib",
        "external_growth_stop_mib",
        "maximum_parallel_models",
    ],
)
def test_v2_rejects_booleans_for_shared_capacity_numbers(
    tmp_path: Path, field_name: str
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    policy[field_name] = True
    path = tmp_path / f"boolean-{field_name}.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(ValueError, match=rf"runtime\.gpu_sharing\.{field_name}.*numeric"):
        load_prompt_control_spec(path)


def test_v2_rejects_wrong_shared_capacity_mode(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    policy = dict(APPROVED_SHARED_CAPACITY_POLICY)
    policy["mode"] = "exclusive"
    path = tmp_path / "wrong-shared-mode.yaml"
    _write_v2_with_gpu_sharing(path, policy)

    with pytest.raises(ValueError, match=r"runtime\.gpu_sharing\.mode"):
        load_prompt_control_spec(path)


def test_v2_rejects_non_mapping_gpu_sharing_value(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "scalar-shared-policy.yaml"
    _write_v2_with_gpu_sharing(path, "shared_capacity")

    with pytest.raises(ValueError, match=r"runtime\.gpu_sharing must be an object"):
        load_prompt_control_spec(path)


def test_v2_keeps_third_level_nesting_closed_outside_gpu_sharing(
    tmp_path: Path,
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "nested-models.yaml"
    _write_v2(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "  qwen_thinking: off",
            "  qwen_thinking:\n    mode: off",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Protocol nesting"):
        load_prompt_control_spec(path)


@pytest.mark.parametrize("mode", ["diagnose_only", "pilot_smoke", "pilot_training"])
def test_v2_protocol_closes_grouped_pilot_spec(tmp_path: Path, mode: str) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "pilot.yaml"
    _write_v2(path, mode=mode)

    spec = load_prompt_control_spec(path)

    assert spec.schema == "prompt_control_lab.prompt_control_experiment.v2"
    assert spec.execution_mode == mode
    assert spec.evidence_dir == tmp_path / "evidence/pcl-three-model-pilot"
    assert tuple(model.model_id for model in spec.model_panel) == MODEL_IDS
    assert set(spec.protocol_groups) == {
        "models",
        "tasks",
        "data",
        "training",
        "cf_ped",
        "routing",
        "repair",
        "runtime",
    }
    assert spec.protocol_groups["repair"]["updates"] == 25
    assert spec.protocol_groups["data"] == {
        "split_seed": 20260826,
        "optimization_items": 128,
        "selection_items": 64,
        "p0_items": 16,
        "crossfit_items": 40,
        "pseudo_heldout_items": 40,
        "load_development": False,
        "load_fully_heldout": False,
        "max_tokens": 4096,
    }
    assert spec.protocol_groups["training"]["seeds"] == "1101, 1102, 1103, 1104"
    assert spec.protocol_groups["training"]["checkpoint_steps"] == (
        "0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100"
    )
    assert spec.protocol_groups["runtime"]["idle_seconds"] == 600
    assert spec.protocol_groups["runtime"]["total_gpu_hours"] == 72
    normalized = spec.protocol_dict()
    assert normalized["groups"]["tasks"] == {"pilot": "ECQA, MATH-500"}
    assert "SciQ" not in str(normalized)
    assert "MMLU-Pro" not in str(normalized)
    assert normalized["design_boundary"]["structurally_underpowered_equivalence_gate"] is True


@pytest.mark.parametrize(
    ("needle", "replacement", "match"),
    [
        ("execution_mode: pilot_training", "execution_mode: production", "execution_mode"),
        (
            "evidence_dir: evidence/pcl-three-model-pilot",
            "evidence_dir: evidence/pcl-three-model-pilot\nopaque_metadata: forbidden",
            "unknown fields",
        ),
        (
            "  qwen_thinking: off",
            "  qwen_thinking: off\n  provider_revision: forbidden",
            "models.*unknown fields",
        ),
    ],
)
def test_v2_protocol_rejects_invalid_modes_and_unknown_fields(
    tmp_path: Path,
    needle: str,
    replacement: str,
    match: str,
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "pilot.yaml"
    _write_v2(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(needle, replacement),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=match):
        load_prompt_control_spec(path)


def test_v1_is_diagnose_only_and_rejects_unknown_fields(tmp_path: Path) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    base = """schema: prompt_control_lab.prompt_control_experiment.v1
experiment_id: pcl-v1
as_of_date: 2026-08-26
retrieved_date: 2026-08-26
input_mode: text_only
qwen_thinking: off
readout_position: pre_answer
operating_points: trained_prompt, zero_prompt
calibration_distribution: independent_random_prompts
readout_positions: pre_answer, answer_prefix
tail_cumulative_effect_limit: 0.10
production_evidence_dir:
"""
    path = tmp_path / "v1.yaml"
    path.write_text(base, encoding="utf-8")
    assert load_prompt_control_spec(path).execution_mode == "diagnose_only"

    path.write_text(base + "execution_mode: pilot_smoke\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"v1.*diagnose_only"):
        load_prompt_control_spec(path)

    path.write_text(base + "mystery_field: value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        load_prompt_control_spec(path)


@pytest.mark.parametrize(
    ("needle", "replacement", "match"),
    [
        ("scale_grid: 0.005, 0.01, 0.02, 0.05", "scale_grid: 0.005, 0.01", "scale_grid"),
        ("integration_orders: 8, 16, 32, 64", "integration_orders: 8, 16", "integration_orders"),
        ("random_baselines: 32", "random_baselines: 31", "random_baselines"),
        ("updates: 25", "updates: 24", "repair.updates"),
        ("local_only: true", "local_only: false", "runtime.local_only"),
        ("idle_seconds: 600", "idle_seconds: 599", "runtime.idle_seconds"),
        ("seeds: 1101, 1102, 1103, 1104", "seeds: 1101", "training.seeds"),
        ("load_development: false", "load_development: true", "data.load_development"),
    ],
)
def test_v2_rejects_drift_from_frozen_pilot_values(
    tmp_path: Path, needle: str, replacement: str, match: str
) -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = tmp_path / "pilot.yaml"
    _write_v2(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(needle, replacement), encoding="utf-8"
    )

    with pytest.raises(ValueError, match=match):
        load_prompt_control_spec(path)


def test_bundled_example_is_complete_v2_pilot_without_forbidden_metadata() -> None:
    from promptcontrollab.prompt_control_runner import load_prompt_control_spec

    path = ROOT / "examples/prompt_control_iclr26.yaml"
    spec = load_prompt_control_spec(path)
    text = path.read_text(encoding="utf-8").lower()

    assert spec.schema == "prompt_control_lab.prompt_control_experiment.v2"
    assert spec.execution_mode == "pilot_training"
    assert len(spec.model_panel) == 3
    assert spec.evidence_dir is not None
    assert spec.protocol_groups["tasks"]["pilot"] == "ECQA, MATH-500"
    assert spec.protocol_groups["cf_ped"]["rank_grid"] == "1, 2, 4, 8, 16, 32"
    assert spec.protocol_groups["repair"]["arms"] == "selected, random, wrong"
    assert spec.protocol_groups["runtime"]["max_parallel_runs"] == 1
    assert spec.protocol_groups["runtime"]["gpu_sharing"] == (
        APPROVED_SHARED_CAPACITY_POLICY
    )
    assert not any(
        forbidden in text
        for forbidden in ("hash:", "digest:", "checksum:", "fingerprint:", "disabled:")
    )
