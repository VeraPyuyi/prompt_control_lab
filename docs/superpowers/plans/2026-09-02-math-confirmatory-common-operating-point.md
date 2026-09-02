# MATH Confirmatory Second Task and Common Operating Point Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a fresh v9 MATH-500 confirmatory lane for Granite and Ministral, compare PCL and score-only screening at an exactly shared stable-item recall, and propagate only admissible results into PromptControlLab reports and the ICLR submission package.

**Architecture:** Add a closed v9 protocol that never calls v6--v8 migration code, a pure common-operating-point statistics module, a model-scoped transactional evidence journal, and a dedicated MATH confirmatory worker/queue. Reuse the frozen production P0, training, CF-PED, prediction, parser, shared-GPU, and report engines through explicit adapters; keep retrospective common-recall ranking separate from development-frozen deployment calibration.

**Tech Stack:** Python 3.11, dataclasses, pathlib, JSON/JSONL/NPZ, NumPy/SciPy, PyTorch/Transformers, pytest, Ruff, mypy, PowerShell locally, Bash on the GPU server, LaTeX/latexmk for the manuscript.

---

## Frozen invariants

- The v9 evidence root is `/root/pcl_iclr27_math_confirmatory_20260902/evidence` and is fresh.
- v6--v8 MATH roots are read-only and supply no numeric evidence, prompts, checkpoints, tensors, pairs, or thresholds.
- Models remain Granite-4.1-8B and Ministral-3-8B BF16, without substitution, quantization, or dtype changes.
- Data roles, prompt length eight, 100 training updates, optimizer, effective batch, P0 scale, parser rules, rank grid, integration tolerance, and pair equivalence are frozen by the approved design.
- Fully held-out outcomes are inaccessible before predictor and `r_star` selection are committed.
- Common-recall evaluation is retrospective ranking capacity; frozen-threshold evaluation is deployment calibration transfer.
- No MATH repair or routing factorial is run.
- GPU0 is not used while the external high-memory process remains. No external process is signalled or modified.
- Public reports and the manuscript receive only terminal, admissible v9 evidence.

## File map

| Path | Responsibility |
| --- | --- |
| `src/promptcontrollab/prompt_control_schema.py` | Closed v9 schema and frozen-value validation. |
| `examples/prompt_control_iclr27_math_confirmatory.yaml` | Exact v9 experiment protocol. |
| `src/promptcontrollab/prompt_control_common_operating_point.py` | Pure exact-recall selection, FAR, curves, and two-way bootstrap inputs. |
| `src/promptcontrollab/prompt_control_transaction.py` | Model-scoped owner and artifact/record transaction journal. |
| `src/promptcontrollab/prompt_control_math_confirmatory.py` | Fresh-root initialization and P0 → training → analysis orchestration. |
| `src/promptcontrollab/prompt_control_math_confirmatory_queue.py` | Shared-GPU admission, two-worker lifecycle, retry, and terminal status. |
| `src/promptcontrollab/prompt_control_production_prediction.py` | Bind strict common-op and deployment-transfer results to frozen prediction evidence. |
| `src/promptcontrollab/prompt_control_runner.py` | v9 dispatch and terminal six-report publication. |
| `src/promptcontrollab/prompt_control_reporting.py` | Submission-safe v9 report fields. |
| `scripts/deploy_math_confirmatory.sh` | Idempotent remote deployment and launch. |
| `tests/test_prompt_control_protocol_v9.py` | Closed schema, frozen constants, backward compatibility. |
| `tests/test_prompt_control_common_operating_point.py` | Exact recall, ties, curves, and degenerate cases. |
| `tests/test_prompt_control_transaction.py` | Commit/recovery/foreign/duplicate/missing evidence. |
| `tests/test_prompt_control_math_confirmatory.py` | Fresh orchestration, leakage barriers, expansion, terminal states. |
| `tests/test_prompt_control_math_confirmatory_queue.py` | Shared-GPU queue and retry behavior. |
| `tests/test_prompt_control_reporting.py` | v9 public reports and excluded internal metadata. |
| `AI/iclr_work/main.tex` | Main claims and strict operating-point results. |
| `AI/iclr_work/appendix.tex` | Protocol, curves, counts, and negative/invalid boundaries. |
| `AI/iclr_work/figures/paper_results.json` | Admissible figure values only. |
| `AI/iclr_work/new/claim_evidence_ledger.md` | Final model-task claim states. |

### Task 1: Add the closed v9 protocol

**Files:**

- Modify: `src/promptcontrollab/prompt_control_schema.py`
- Create: `examples/prompt_control_iclr27_math_confirmatory.yaml`
- Create: `tests/test_prompt_control_protocol_v9.py`

- [ ] **Step 1: Write failing v9 schema tests.**

```python
def test_v9_accepts_only_the_frozen_confirmatory_protocol(tmp_path: Path) -> None:
    spec = load_prompt_control_spec(_write_v9_spec(tmp_path))
    assert spec.execution_mode == "second_task_confirmation"
    assert spec.experiment_id == "pcl-iclr27-math-confirmatory-20260902"


def test_v9_rejects_unknown_nested_field(tmp_path: Path) -> None:
    payload = _v9_payload()
    payload["common_operating_point"]["unreviewed"] = True
    with pytest.raises(ValueError, match="common_operating_point"):
        load_prompt_control_spec(_write_yaml(tmp_path, payload))


def test_v8_behavior_is_unchanged() -> None:
    spec = load_prompt_control_spec(Path("examples/prompt_control_iclr27_math_recovery_r2.yaml"))
    assert spec.schema == "prompt_control_lab.prompt_control_experiment.v8"
```

- [ ] **Step 2: Run the new test and confirm a red failure.**

```powershell
python -m pytest tests/test_prompt_control_protocol_v9.py -q
```

Expected: v9 is rejected as an unknown schema; the v8 compatibility test passes.

- [ ] **Step 3: Implement the minimal schema extension.** Add `SECOND_TASK_CONFIRMATION`, `PROMPT_CONTROL_SPEC_V9`, the exact top-level and nested key sets, and `_validate_frozen_v9_values`. Reject booleans where integers/floats are required. Include these exact groups:

```python
V9_GROUPS = (
    "models", "tasks", "data", "training", "p0", "cf_ped",
    "common_operating_point", "isolation", "runtime",
)
```

- [ ] **Step 4: Create the exact example YAML** using the approved paths and streams: split `20260828`, training `5101--5116`, calibration directions `6101--6132`, evaluation directions `6201--6232`, random subspaces `7201--7232`, magnitude bootstrap `20260902`, and operating-point bootstrap `20260903`.
- [ ] **Step 5: Run v9 and all protocol compatibility tests.**

```powershell
python -m pytest tests/test_prompt_control_protocol_v9.py tests/test_prompt_control_protocol_v8.py tests/test_prompt_control_protocol_v7.py tests/test_prompt_control_protocol_v6.py tests/test_prompt_control_protocol_v3.py -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit only schema, example, and tests.**

```powershell
git add src/promptcontrollab/prompt_control_schema.py examples/prompt_control_iclr27_math_confirmatory.yaml tests/test_prompt_control_protocol_v9.py
git commit -m "Add clean MATH confirmatory protocol"
```

### Task 2: Implement strict common-recall evaluation

**Files:**

- Create: `src/promptcontrollab/prompt_control_common_operating_point.py`
- Create: `tests/test_prompt_control_common_operating_point.py`

- [ ] **Step 1: Write failing pure-statistics tests** for exact recall equality, symmetric development selection, score ties, half rounding, zero unstable rows, zero baseline FAR, common recall curves, and bootstrap replay.

```python
def test_common_point_has_identical_realized_recall() -> None:
    development = _panel(stable=10, unstable=8)
    frozen = select_common_recall(development)
    heldout = _heldout_panel(stable=13, unstable=11)
    result = evaluate_common_recall(frozen, heldout)
    assert result.pcl_recall == result.score_recall
    assert result.stable_accept_count == floor(frozen.r_star * 13 + 0.5)


def test_objective_is_symmetric_under_score_swap() -> None:
    panel = _panel(stable=12, unstable=12)
    a = select_common_recall(panel)
    b = select_common_recall(panel.swap_methods())
    assert a.stable_accept_count == b.stable_accept_count


def test_zero_score_far_is_inconclusive() -> None:
    point = evaluate_common_recall(_frozen_point(), _zero_baseline_far_panel())
    result = summarize_common_recall(point, interval=None)
    assert point.relative_reduction is None
    assert result.decision == "INCONCLUSIVE"
```

- [ ] **Step 2: Verify red tests.**

```powershell
python -m pytest tests/test_prompt_control_common_operating_point.py -q
```

- [ ] **Step 3: Implement immutable public types and functions.**

```python
@dataclass(frozen=True, slots=True)
class ScreeningRow:
    item_id: str
    pair_id: str
    stable: bool
    pcl_score: float
    score_only: float


@dataclass(frozen=True, slots=True)
class FrozenCommonRecall:
    stable_accept_count: int
    stable_count: int
    r_star: float
    selection_rule: str


@dataclass(frozen=True, slots=True)
class CommonRecallPoint:
    stable_accept_count: int
    pcl_recall: float
    score_recall: float
    pcl_far: float
    score_far: float
    delta_far: float
    relative_reduction: float | None


def _point(rows: tuple[ScreeningRow, ...], score_name: str, k: int) -> tuple[float, float]:
    stable_count = sum(row.stable for row in rows)
    unstable_count = len(rows) - stable_count
    ordered = sorted(rows, key=lambda row: (getattr(row, score_name), row.item_id, row.pair_id))
    accepted_stable = 0
    accepted_unstable = 0
    for row in ordered:
        if row.stable:
            accepted_stable += 1
            if accepted_stable == k:
                break
        else:
            accepted_unstable += 1
    return accepted_stable / stable_count, accepted_unstable / unstable_count


def select_common_recall(rows: Sequence[ScreeningRow]) -> FrozenCommonRecall:
    panel = tuple(rows)
    stable_count = sum(row.stable for row in panel)
    if stable_count < 2 or len(panel) - stable_count < 1:
        raise ValueError("common recall selection requires both classes and two stable rows")
    candidates: list[tuple[float, int]] = []
    for k in range(1, stable_count):
        pcl_recall, pcl_far = _point(panel, "pcl_score", k)
        score_recall, score_far = _point(panel, "score_only", k)
        mean_balanced_error = 0.25 * (
            (1.0 - pcl_recall) + pcl_far + (1.0 - score_recall) + score_far
        )
        candidates.append((mean_balanced_error, -k))
    _, negative_k = min(candidates)
    k = -negative_k
    return FrozenCommonRecall(k, stable_count, k / stable_count, "symmetric_mean_balanced_error")


def evaluate_common_recall(
    frozen: FrozenCommonRecall, rows: Sequence[ScreeningRow]
) -> CommonRecallPoint:
    panel = tuple(rows)
    stable_count = sum(row.stable for row in panel)
    k = min(stable_count - 1, max(1, floor(frozen.r_star * stable_count + 0.5)))
    pcl_recall, pcl_far = _point(panel, "pcl_score", k)
    score_recall, score_far = _point(panel, "score_only", k)
    relative = None if score_far == 0.0 else 1.0 - pcl_far / score_far
    return CommonRecallPoint(
        stable_accept_count=k,
        pcl_recall=pcl_recall,
        score_recall=score_recall,
        pcl_far=pcl_far,
        score_far=score_far,
        delta_far=score_far - pcl_far,
        relative_reduction=relative,
    )


def common_recall_curve(
    rows: Sequence[ScreeningRow], recalls: Sequence[float]
) -> tuple[CommonRecallPoint, ...]:
    stable_count = sum(row.stable for row in rows)
    return tuple(
        evaluate_common_recall(
            FrozenCommonRecall(0, stable_count, recall, "predeclared_common_grid"), rows
        )
        for recall in recalls
    )
```

Sort by `(score, item_id, pair_id)`, choose `k` by mean balanced error across methods, break objective ties toward larger recall, and compute held-out `k` as `floor(r_star * n_stable + 0.5)` clamped to `[1, n_stable - 1]`.

- [ ] **Step 4: Add two-way item-by-pair bootstrap** using the existing bootstrap primitive, keeping `r_star` fixed and reconstructing the same `k` for both methods in each resample. Expose the terminal decision through these exact types and rule:

```python
@dataclass(frozen=True, slots=True)
class CommonRecallInterval:
    lower: float
    upper: float
    successful_resamples: int


@dataclass(frozen=True, slots=True)
class CommonRecallResult:
    point: CommonRecallPoint
    interval: CommonRecallInterval | None
    decision: Literal["PASS", "FALSIFIED", "INCONCLUSIVE"]


def summarize_common_recall(
    point: CommonRecallPoint,
    interval: CommonRecallInterval | None,
) -> CommonRecallResult:
    if interval is None or point.relative_reduction is None:
        decision = "INCONCLUSIVE"
    elif interval.lower > 0.0 and point.relative_reduction >= 0.50:
        decision = "PASS"
    else:
        decision = "FALSIFIED"
    return CommonRecallResult(point=point, interval=interval, decision=decision)
```
- [ ] **Step 5: Run focused tests and Ruff.**

```powershell
python -m pytest tests/test_prompt_control_common_operating_point.py -q
python -m ruff check src/promptcontrollab/prompt_control_common_operating_point.py tests/test_prompt_control_common_operating_point.py
```

- [ ] **Step 6: Commit the pure module and tests.**

### Task 3: Add model-scoped evidence transactions

**Files:**

- Create: `src/promptcontrollab/prompt_control_transaction.py`
- Create: `tests/test_prompt_control_transaction.py`

- [ ] **Step 1: Write failing tests** for an empty fresh root, immutable owner, committed coordinate, crash after pending artifact publication, duplicate coordinate, record-without-file, foreign owner, unexplained final artifact, and idempotent resume.

```python
def test_pending_self_owned_transaction_is_quarantined_and_recomputed(tmp_path: Path) -> None:
    store = TransactionalEvidenceStore.create(tmp_path / "evidence", owner=_owner())
    txn = store.begin(_coordinate(), files=("tensor_shards/x.npz",))
    txn.write_npz("tensor_shards/x.npz", x=np.ones((2, 2), dtype=np.float32))
    txn.publish_files()
    recovered = TransactionalEvidenceStore.resume(tmp_path / "evidence", owner=_owner())
    assert recovered.coordinate_state(_coordinate()) == "RECOMPUTE"
    assert not recovered.committed_records()


def test_committed_record_with_missing_file_is_invalid(tmp_path: Path) -> None:
    store = _committed_store(tmp_path)
    (store.root / "tensor_shards/x.npz").unlink()
    with pytest.raises(ValueError, match="missing committed artifact"):
        TransactionalEvidenceStore.resume(store.root, owner=_owner())
```

- [ ] **Step 2: Run red tests.**
- [ ] **Step 3: Implement `EvidenceOwner`, `EvidenceCoordinate`, `EvidenceTransaction`, and `TransactionalEvidenceStore`.** Keep pending files under `.transactions/<coordinate>/pending`, final arrays under `tensor_shards/`, records in `records.jsonl`, journals under `transactions/`, and recoverable copies under `quarantine/`.
- [ ] **Step 4: Ensure the module never scans or mutates a path outside its exact v9 shard.** All relative paths reject absolute paths and `..`.
- [ ] **Step 5: Run focused tests.**

```powershell
python -m pytest tests/test_prompt_control_transaction.py -q
```

- [ ] **Step 6: Commit the transaction module and tests.**

### Task 4: Build the fresh MATH confirmatory coordinator

**Files:**

- Create: `src/promptcontrollab/prompt_control_math_confirmatory.py`
- Create: `tests/test_prompt_control_math_confirmatory.py`

- [ ] **Step 1: Write failing coordinator tests** with fake P0, training, analysis, and publication dependencies. Cover stage order, no old-root reads, eight-to-sixteen seed expansion, fixed three-pair order, behavior-floor degradation, state-evidence preservation, retry exhaustion, and valid terminal completion.

```python
def test_confirmatory_lane_never_initializes_from_prior_math_roots(tmp_path: Path) -> None:
    deps = _fake_dependencies()
    result = execute_math_confirmatory(
        _v9_spec(tmp_path), GRANITE, tmp_path / "evidence", dependencies=deps
    )
    assert result.lifecycle_status == "COMPLETE"
    assert deps.read_paths == {tmp_path / "assets" / "split_manifest.json"}


def test_expands_only_when_first_eight_have_fewer_than_three_pairs(tmp_path: Path) -> None:
    deps = _fake_dependencies(first_stage_pairs=2, expanded_pairs=3)
    execute_math_confirmatory(_v9_spec(tmp_path), GRANITE, tmp_path / "evidence", dependencies=deps)
    assert deps.training_seed_batches == [(5101, 5102, 5103, 5104, 5105, 5106, 5107, 5108),
                                          (5109, 5110, 5111, 5112, 5113, 5114, 5115, 5116)]
```

- [ ] **Step 2: Verify red tests.**
- [ ] **Step 3: Define exact dependency and result contracts.**

```python
@dataclass(frozen=True)
class MathConfirmatoryDependencies:
    p0: StageBinding
    training: StageBinding
    analysis: StageBinding
    publish: Callable[[Path, str], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class MathConfirmatoryResult:
    model_id: str
    lifecycle_status: str
    scientific_status: str
    phase: str
    reason: str | None
```

- [ ] **Step 4: Implement fresh initialization** from the v9 YAML and split-coordinate manifest only. Construct one owner without a stage field and pass it through P0, training, pair selection, CF-PED, prediction, and terminal publication.
- [ ] **Step 5: Bind existing production stage engines** through narrow adapters. Every stage output must be committed through `TransactionalEvidenceStore`; do not invoke `initialize_math_recovery_correction_root` or any v6--v8 validator.
- [ ] **Step 6: Run focused tests plus existing production P0/training/analysis tests.**

```powershell
python -m pytest tests/test_prompt_control_math_confirmatory.py tests/test_prompt_control_production_p0.py tests/test_prompt_control_production_training.py tests/test_prompt_control_production_analysis.py -q
```

- [ ] **Step 7: Commit the coordinator and tests.**

### Task 5: Integrate common-op and deployment-transfer results

**Files:**

- Modify: `src/promptcontrollab/prompt_control_production_prediction.py`
- Modify: `src/promptcontrollab/prompt_control_production_analysis_executor.py`
- Modify: `tests/test_prompt_control_production_prediction.py`
- Modify: `tests/test_prompt_control_production_analysis_executor.py`

- [ ] **Step 1: Write failing tests** proving held-out access occurs only after predictor and `r_star` freeze, common recall is exact, deployment thresholds remain development-frozen, and the two results cannot be mislabeled.

```python
def test_terminal_separates_common_recall_from_deployment_transfer() -> None:
    terminal = _terminal_evaluation()
    assert terminal.common_recall.pcl_recall == terminal.common_recall.score_recall
    assert terminal.deployment_transfer.pcl_recall != terminal.deployment_transfer.score_recall
    assert terminal.common_recall.estimand == "retrospective_ranking_capacity"
    assert terminal.deployment_transfer.estimand == "development_frozen_calibration_transfer"
```

- [ ] **Step 2: Run red tests.**
- [ ] **Step 3: Add `FrozenScreeningEvaluationPlan`, `DeploymentTransferResult`, and the two bound terminal results.** Use `prompt_control_common_operating_point` for the common point and retain existing score cutoffs only for deployment transfer.
- [ ] **Step 4: Persist development selection before `FrozenHeldoutPredictionEvidence` can be constructed.** Reject held-out evidence bound to any other plan token.
- [ ] **Step 5: Run prediction and analysis tests.**

```powershell
python -m pytest tests/test_prompt_control_common_operating_point.py tests/test_prompt_control_production_prediction.py tests/test_prompt_control_production_analysis_executor.py -q
```

- [ ] **Step 6: Commit prediction integration and tests.**

### Task 6: Add the confirmatory shared-GPU queue

**Files:**

- Create: `src/promptcontrollab/prompt_control_math_confirmatory_queue.py`
- Create: `tests/test_prompt_control_math_confirmatory_queue.py`

- [ ] **Step 1: Write failing queue tests** for two model workers, GPU0 exclusion while externally occupied, GPU2/GPU3 preference, ten-minute admission, GPU1 fallback, one retry, stale queue correction, external growth boundary stop, and no external process control.
- [ ] **Step 2: Run red tests.**
- [ ] **Step 3: Implement the queue** by reusing the existing shared-capacity admission and lease APIs. Verify a worker by process identity, lease, fresh status, and new record activity; a queue JSON alone is insufficient.
- [ ] **Step 4: Add batch-boundary stop and exact-configuration retry.** The queue writes `QUEUED`, `RUNNING`, `PREEMPTED`, `FAILED`, or `COMPLETE` separately from the scientific state.
- [ ] **Step 5: Run focused queue/shared-GPU tests and search for process-control calls.**

```powershell
python -m pytest tests/test_prompt_control_math_confirmatory_queue.py tests/test_prompt_control_shared_gpu.py -q
rg -n "kill|terminate|renice|migrate" src/promptcontrollab/prompt_control_math_confirmatory_queue.py
```

Expected: tests pass; no external-process mutation path exists.

- [ ] **Step 6: Commit the queue and tests.**

### Task 7: Dispatch and publish six safe reports

**Files:**

- Modify: `src/promptcontrollab/prompt_control_runner.py`
- Modify: `src/promptcontrollab/prompt_control_reporting.py`
- Modify: `tests/test_prompt_control_runner.py`
- Modify: `tests/test_prompt_control_reporting.py`

- [ ] **Step 1: Write failing tests** for v9 CLI dispatch, nonterminal fail-closed output, two-model terminal merge, strict/deployment estimand labels, theory/routing/repair not-run scope, and exact six-file atomic publication.
- [ ] **Step 2: Run red tests.**
- [ ] **Step 3: Add a dedicated v9 branch** in `run_prompt_control_diagnosis`; do not route v9 through the recovery-correction branch.
- [ ] **Step 4: Extend report schemas** with `common_operating_point`, `deployment_calibration_transfer`, endpoint channels, and per-model scientific states. Keep public keys semantic and apply the existing submission-output exclusion rules.
- [ ] **Step 5: Run runner/reporting tests.**

```powershell
python -m pytest tests/test_prompt_control_runner.py tests/test_prompt_control_reporting.py -q
```

- [ ] **Step 6: Commit dispatch/report changes.**

### Task 8: Concentrated pre-deployment validation

**Files:**

- Modify only files required by failures from Tasks 1--7.

- [ ] **Step 1: Run the v9-focused suite once.**

```powershell
python -m pytest tests/test_prompt_control_protocol_v9.py tests/test_prompt_control_common_operating_point.py tests/test_prompt_control_transaction.py tests/test_prompt_control_math_confirmatory.py tests/test_prompt_control_math_confirmatory_queue.py tests/test_prompt_control_production_prediction.py tests/test_prompt_control_reporting.py -q
python -m ruff check src tests
```

- [ ] **Step 2: Run the CLI against fake dependencies** and assert the exact six outputs plus an untouched held-out sentinel before terminal evaluation.
- [ ] **Step 3: Fix only reproducible failures, rerun the affected focused test, and commit the fixes.**

### Task 9: Deploy the fresh v9 lane

**Files:**

- Create: `scripts/deploy_math_confirmatory.sh`

- [ ] **Step 1: Implement an idempotent deploy script** that creates only `/root/pcl_iclr27_math_confirmatory_20260902`, copies the current repository snapshot and v9 YAML, links the existing model environment and caches read-only, and refuses a nonempty foreign root.
- [ ] **Step 2: Run a remote schema/data/asset smoke test** without opening held-out outcomes or requesting a GPU.
- [ ] **Step 3: Inspect GPU process/memory state once, then start the queue.** Prefer GPU2/GPU3 after the ten-minute admission window; allow GPU1 under the same policy; exclude GPU0 while occupied.
- [ ] **Step 4: Verify actual launch** through process identity, GPU lease, fresh model status, and new P0 records. Report queueing as queueing, not running.
- [ ] **Step 5: Commit the deploy script.**

### Task 10: Run P0, training, and full analysis

**Files:** server evidence only; no local source edits unless a reproducible implementation defect is found.

- [ ] **Step 1: Let both 32-item P0 panels reach terminal states.** Any numerical failure invalidates only the affected model bundle.
- [ ] **Step 2: Run seeds `5101--5108` per model.** Expand to `5109--5116` only when the first-stage pair count is below three.
- [ ] **Step 3: Freeze three lexicographic pairs, predictors, and `r_star` before held-out access.**
- [ ] **Step 4: Execute CF-PED, adaptive IG, endpoint channels, held-out magnitude prediction, strict common-recall ranking, common-grid curves, and deployment calibration transfer.**
- [ ] **Step 5: When both models are terminal, perform one evidence consistency pass** covering owners, transactions, record counts, pair bindings, held-out timing, and statistical replay.
- [ ] **Step 6: Copy only terminal public reports and aggregate result tables to the local paper workspace.**

### Task 11: Recompute ECQA robustness and update claims

**Files:**

- Create or modify: `AI/iclr_work/new/explanatory_evidence_20260902.md`
- Modify: `AI/iclr_work/new/claim_evidence_ledger.md`
- Modify: `AI/iclr_work/figures/paper_results.json`

- [ ] **Step 1: Recompute ECQA strict common-recall values** from the already-opened stored rows. Label this analysis post-hoc and never overwrite the original frozen-threshold result.
- [ ] **Step 2: Analyze MATH only from admissible v9 bundles.** Produce model-task rows for reconstruction, residual energy, outside influence, endpoint channel counts, magnitude MAE, common-op FAR, and deployment transfer.
- [ ] **Step 3: Apply the result decision matrix.** Valid negative results become explicit claim-level separations; inconclusive/invalid cells have no directional interpretation.
- [ ] **Step 4: Update the evidence memo, ledger, and figure JSON with exact provenance and scope labels.**

### Task 12: Rewrite and rebuild the submission package

**Files:**

- Modify: `AI/iclr_work/main.tex`
- Modify: `AI/iclr_work/appendix.tex`
- Modify: `AI/iclr_work/references_2026.bib`
- Modify: `AI/iclr_work/figures/gen_fig_results_summary.py`
- Replace: `AI/iclr_work/submission_20260902_endpoint_conditioned/` with a newly dated clean package after preserving the old package.

- [ ] **Step 1: Remove the old 71.2% headline** unless it survives strict-common-recall recomputation. Distinguish post-hoc ECQA common-op robustness from confirmatory MATH v9.
- [ ] **Step 2: Add a two-model by two-task claim-hierarchy table** and separate magnitude prediction, common-recall ranking, and deployment calibration.
- [ ] **Step 3: Add primary citations** for fixed operating points/risk-coverage evaluation, causal abstraction, MIB, localization versus editing, and long-horizon attribution.
- [ ] **Step 4: Regenerate figures and compile.**

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

- [ ] **Step 5: Inspect the PDF** for page limit, figure legibility, undefined references, overflow, and embedded fonts.
- [ ] **Step 6: Build a new whitelist-only submission directory and archive.** Include the manuscript source/PDF, styles, cited bibliography, final figures, README, and six PCL reports only.
- [ ] **Step 7: Run the established submission-output exclusion scan** over source, PDF text, figure text, report content, filenames, and archive entries.
- [ ] **Step 8: Run one final focused repository check** plus clean archive recompilation, then report scientific states, remaining limits, and exact artifact paths.

## Completion condition

The plan is complete only when both v9 model lanes are terminal, valid evidence has been analyzed without leakage, the strict common operating point and deployment transfer are reported as different estimands, the paper reflects the actual model-task decision matrix, and a clean reproducible submission package has been built. If one model is invalid or inconclusive, complete the paper update with that cell explicitly excluded rather than changing the frozen protocol.
