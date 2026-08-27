# Shared-GPU Parallel Prompt-Control Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an explicit shared-capacity runtime that can run the three frozen white-box Pilot model workers concurrently on distinct GPUs without changing any scientific protocol field, interfering with co-tenants, or weakening evidence and claim gates.

**Architecture:** Keep exclusive execution as the default. Add a closed `runtime.gpu_sharing` policy, a pure shared-admission engine, a model memory profiler that cannot write scientific evidence, model-scoped evidence shards, and a deterministic single-writer merge. A supervisor profiles sequentially, admits at most one PromptControlLab worker per GPU, launches at most three model workers, enforces the existing aggregate GPU-time budget, and publishes the six paper outputs only after every model shard is terminal and the canonical merge succeeds.

**Tech Stack:** Python 3.11+, dataclasses, pathlib, JSON/JSONL/NPZ evidence, PyTorch CUDA runtime, NVIDIA command-line telemetry, pytest, Hypothesis-free deterministic unit tests, Ruff, mypy, existing `pcl diagnose prompt-control` CLI.

---

## Frozen invariants

- Official models, task manifests, prompt length, dtype, seeds, optimizer, update counts, decoding, equivalence tests, CF-PED, routing, and repair rules are unchanged.
- The existing one-retry allowance is not enlarged. Historical Granite execution is attempt `0`; the approved shared-runtime execution is attempt `1`.
- Shared execution never promotes Pilot evidence above `INCONCLUSIVE` and cannot produce production scientific support.
- PromptControlLab never signals, pauses, migrates, or reconfigures an external process.
- Process identities may be used only ephemerally for admission and must not enter evidence, public reports, or manuscript artifacts.
- No worker writes the canonical six paper outputs. They are generated once after a successful canonical merge.
- The server transition is permitted only while the old worker is still waiting before GPU acquisition and has no child model process or scientific run attempt.

## File map

| Path | Responsibility |
| --- | --- |
| `src/promptcontrollab/prompt_control_schema.py` | Closed v2 `runtime.gpu_sharing` parsing and frozen-value validation. |
| `src/promptcontrollab/prompt_control_shared_gpu.py` | Pure policy, admission-window state, capacity calculation, execution boundary checks, and safe profile schema. |
| `src/promptcontrollab/prompt_control_pilot_runtime.py` | Rich GPU snapshots, per-GPU leases, allocation cap application, and concurrency-safe aggregate budget integration. |
| `src/promptcontrollab/prompt_control_pilot_executor.py` | Worker-root overrides, attempt-scoped lifecycle records, profile-only adapter exercise, and boundary preemption hooks. |
| `src/promptcontrollab/prompt_control_evidence.py` | Attempt metadata validation and model-scoped shard helpers. |
| `src/promptcontrollab/prompt_control_evidence_merge.py` | Deterministic validation, migration, idempotent merge, and atomic canonical publication. |
| `src/promptcontrollab/prompt_control_shared_supervisor.py` | Sequential profiling, dynamic GPU assignment, parallel worker lifecycle, resume, and final merge orchestration. |
| `src/promptcontrollab/prompt_control_runner.py` | Worker defer-output mode and canonical-only public export. |
| `examples/prompt_control_iclr26.yaml` | Explicit approved shared-capacity runtime amendment. |
| `tests/test_prompt_control_schema.py` | Closed-schema and exact-policy tests. |
| `tests/test_prompt_control_shared_gpu.py` | Admission, cap, and preemption tests. |
| `tests/test_prompt_control_pilot_runtime.py` | Snapshot, distinct lease, budget, and backward-compatibility tests. |
| `tests/test_prompt_control_pilot_executor.py` | Profile isolation, attempt records, worker-root, and boundary tests. |
| `tests/test_prompt_control_evidence.py` | Attempt and shard-store tests. |
| `tests/test_prompt_control_evidence_merge.py` | Merge validation, atomicity, conflict, and idempotence tests. |
| `tests/test_prompt_control_shared_supervisor.py` | Three-worker concurrency, partial preemption, resume, and final publication tests. |
| `tests/test_prompt_control_runner.py` | Deferred worker output and canonical export tests. |

## Task 1: Extend the closed protocol schema

**Files:**

- Modify: `src/promptcontrollab/prompt_control_schema.py`
- Modify: `examples/prompt_control_iclr26.yaml`
- Test: `tests/test_prompt_control_schema.py`
- Test: `tests/test_prompt_control_protocol_v2.py`

- [ ] Add failing tests proving that exclusive mode remains valid without `gpu_sharing`, shared mode accepts exactly the approved fields, and unknown nested fields fail immediately.

```python
def test_v2_accepts_frozen_shared_capacity_policy(tmp_path: Path) -> None:
    spec_path = _write_v2_spec(tmp_path, gpu_sharing=_approved_shared_policy())
    spec = load_prompt_control_spec(spec_path)
    assert spec.protocol_groups["runtime"]["gpu_sharing"]["mode"] == "shared_capacity"


def test_v2_rejects_unknown_shared_capacity_field(tmp_path: Path) -> None:
    policy = _approved_shared_policy()
    policy["unreviewed"] = 1
    with pytest.raises(ValueError, match="runtime.gpu_sharing"):
        load_prompt_control_spec(_write_v2_spec(tmp_path, gpu_sharing=policy))
```

- [ ] Run the focused tests and confirm they fail because nested sharing is not yet recognized.

```powershell
python -m pytest tests/test_prompt_control_schema.py tests/test_prompt_control_protocol_v2.py -q
```

Expected: the new shared-policy tests fail; existing exclusive-mode tests pass.

- [ ] Add the exact nested key set and frozen values from the approved design. The parser must support one additional mapping level only for `runtime.gpu_sharing`; all other groups retain their current shape.
- [ ] Validate numeric types without accepting booleans, validate `mode == "shared_capacity"`, and require all approved keys when the object is present.
- [ ] Update the example spec with the approved values while leaving all scientific groups byte-for-byte unchanged.
- [ ] Re-run the focused tests and inspect the normalized protocol object.

```powershell
python -m pytest tests/test_prompt_control_schema.py tests/test_prompt_control_protocol_v2.py -q
python -c "from pathlib import Path; from promptcontrollab.prompt_control_schema import load_prompt_control_spec; s=load_prompt_control_spec(Path('examples/prompt_control_iclr26.yaml')); print(s.protocol_groups['runtime']['gpu_sharing'])"
```

Expected: all focused tests pass and the printed object contains only semantic policy fields.

- [ ] Commit only schema, example, and their tests.

```powershell
git add src/promptcontrollab/prompt_control_schema.py examples/prompt_control_iclr26.yaml tests/test_prompt_control_schema.py tests/test_prompt_control_protocol_v2.py
git commit -m "Add closed shared GPU policy schema"
```

## Task 2: Implement pure shared-capacity admission

**Files:**

- Create: `src/promptcontrollab/prompt_control_shared_gpu.py`
- Create: `tests/test_prompt_control_shared_gpu.py`

- [ ] Write failing deterministic tests for stable co-tenants, free-memory rejection, external-memory growth reset, median and peak utilization rejection, unknown device state, competing PCL lease, capacity calculation, new-process detection, emergency floor, and no process-control API.

The public pure API consists of these exact data fields and callable signatures:

```python
SharedGpuPolicy(
    admission_window_seconds: int,
    poll_seconds: int,
    minimum_free_memory_mib: int,
    process_memory_cap_mib: int,
    reserve_memory_mib: int,
    maximum_external_growth_mib: int,
    maximum_median_utilization_percent: int,
    maximum_peak_utilization_percent: int,
    emergency_free_memory_mib: int,
    external_growth_stop_mib: int,
    maximum_parallel_models: int,
)

SharedGpuReading(
    index: int,
    total_memory_mib: int,
    free_memory_mib: int,
    gpu_util_percent: int,
    memory_util_percent: int,
    external_memory_mib: int,
    external_process_handles: frozenset[str],
    mps_mode: str,
    mig_mode: str,
    compute_mode: str,
    health: str,
    pcl_lease_held: bool,
)

SharedAdmission(
    gpu_index: int,
    admitted_at: float,
    launch_free_memory_mib: int,
    baseline_external_memory_mib: int,
    baseline_external_process_handles: frozenset[str],
    process_cap_mib: int,
    utilization_median_percent: float,
    utilization_peak_percent: int,
)

SharedAdmissionTracker.observe(
    readings: Sequence[SharedGpuReading], now: float
) -> tuple[SharedAdmission, ...]

process_cap_mib(reading: SharedGpuReading, policy: SharedGpuPolicy) -> int
boundary_stop_reason(
    admission: SharedAdmission,
    reading: SharedGpuReading,
    policy: SharedGpuPolicy,
) -> str | None
```

- [ ] Confirm red tests.

```powershell
python -m pytest tests/test_prompt_control_shared_gpu.py -q
```

- [ ] Implement the smallest pure module. Keep external process handles as frozensets held in memory; expose only aggregate counts and memory in serializable profile payloads.
- [ ] Select eligible devices by descending free memory, then ascending utilization, then ascending device index. Never special-case GPU 0.
- [ ] Confirm all tests pass and no function can send a signal or invoke process-management commands.

```powershell
python -m pytest tests/test_prompt_control_shared_gpu.py -q
rg -n "kill|terminate|signal|renice|migrate" src/promptcontrollab/prompt_control_shared_gpu.py
```

Expected: tests pass; the search returns documentation only or no matches.

- [ ] Commit the pure admission module and tests.

## Task 3: Integrate snapshots, leases, allocation caps, and concurrent budget accounting

**Files:**

- Modify: `src/promptcontrollab/prompt_control_pilot_runtime.py`
- Modify: `tests/test_prompt_control_pilot_runtime.py`

- [ ] Add failing tests for total/free memory, aggregate external memory, ephemeral handle separation, distinct per-GPU leases, stale lease recovery, allocation-cap verification, concurrent sessions consuming additive GPU time, and unchanged exclusive admission.
- [ ] Extend `GpuReading` compatibly: existing tests may omit new values through safe defaults; exclusive `gpu_is_idle` behavior must not change.
- [ ] Add `acquire_shared_gpu_lease` with explicit lock root, snapshot, clock, sleep, deadline, and policy arguments, using the pure admission tracker and the existing atomic per-GPU lock. Recheck the selected GPU after the lock is acquired.
- [ ] Add an injectable `apply_process_memory_cap` boundary with device total memory, cap, setter, and verifier arguments. It must compute the fraction from device total memory, apply it before model loading, and fail if the effective cap cannot be verified.
- [ ] Keep one shared `runtime_budget.json` at the canonical Pilot root. Account each active worker independently and atomically.
- [ ] Run focused and backward-compatibility tests.

```powershell
python -m pytest tests/test_prompt_control_pilot_runtime.py tests/test_prompt_control_shared_gpu.py -q
```

Expected: all tests pass, including original exclusive-idle cases.

- [ ] Commit runtime integration and tests.

## Task 4: Add a non-evidence model memory profile

**Files:**

- Modify: `src/promptcontrollab/prompt_control_pilot_executor.py`
- Modify: `src/promptcontrollab/prompt_control_pilot_data.py`
- Modify: `src/promptcontrollab/prompt_control_hf.py`
- Modify: `tests/test_prompt_control_pilot_executor.py`
- Modify: `tests/test_prompt_control_pilot_data.py`
- Modify: `tests/test_prompt_control_hf.py`

- [ ] Add failing tests that select the longest supervised-token ECQA and MATH items per tokenizer with manifest-order tie breaking.
- [ ] Add a `profile_model_runtime` entry taking the loaded spec, model ID, adapter-session factory, both frozen manifests, selected GPU index, runtime-profile root, CUDA memory callbacks, and clock. It executes the real adapter readout, named state collection, soft-prompt gradient, and identity/no-op checks for both tasks.
- [ ] Inject CUDA peak-memory reset, synchronize, and measurement functions so unit tests remain CPU-only.
- [ ] Write profile data only to `<pilot-root>/runtime_profiles/<model-slug>/profile.json`. The schema may contain model ID, software versions, device index, policy, peak allocated/reserved memory, elapsed time, identity error, finite/eligible booleans, and reason. It must not contain answers, losses, readouts, gradients, hidden states, item text, or external process handles.
- [ ] Prove the profile creates neither `records.jsonl`, run-state directories, nor an execution-attempt event.
- [ ] Make cap failure or non-finite/identity failure ineligible without altering prompt length, dtype, batch, task items, or training recipe.
- [ ] Run focused tests.

```powershell
python -m pytest tests/test_prompt_control_pilot_data.py tests/test_prompt_control_hf.py tests/test_prompt_control_pilot_executor.py -q
```

Expected: all profile-isolation and existing executor tests pass.

- [ ] Commit profiler changes and tests.

## Task 5: Isolate model-worker evidence and defer outputs

**Files:**

- Modify: `src/promptcontrollab/prompt_control_evidence.py`
- Modify: `src/promptcontrollab/prompt_control_pilot_executor.py`
- Modify: `src/promptcontrollab/prompt_control_runner.py`
- Modify: `tests/test_prompt_control_evidence.py`
- Modify: `tests/test_prompt_control_pilot_executor.py`
- Modify: `tests/test_prompt_control_runner.py`

- [ ] Add failing tests for a model-scoped evidence root, model-only record validation, attempt indices `0` and `1`, a shared canonical budget path, and a worker mode that returns lifecycle status without writing any of the six outputs.
- [ ] Introduce explicit internal environment values:

```text
PCL_PILOT_MODEL_ID=<official model ID>
PCL_PILOT_EVIDENCE_DIR=<model shard>
PCL_PILOT_BUDGET_PATH=<canonical runtime budget>
PCL_PILOT_EXECUTION_ATTEMPT=1
PCL_PILOT_DEFER_OUTPUTS=1
PCL_PILOT_GPU_INDEX=<leased device>
```

- [ ] Validate every override against the loaded spec and approved supervisor-owned paths. Reject arbitrary model IDs, attempt values outside `{0,1}`, or evidence roots outside the configured worker root.
- [ ] Move the long-lived writer lock from the canonical evidence root to the worker shard. A worker must never acquire the canonical writer lock.
- [ ] Add attempt indices only to runtime/availability lifecycle records; do not change scientific run identities.
- [ ] Preserve default CLI behavior when no internal worker variables exist.
- [ ] Run focused tests.

```powershell
python -m pytest tests/test_prompt_control_evidence.py tests/test_prompt_control_pilot_executor.py tests/test_prompt_control_runner.py -q
```

Expected: all tests pass; worker-mode output directory remains absent or empty.

- [ ] Commit shard and defer-output changes.

## Task 6: Implement deterministic atomic evidence merge

**Files:**

- Create: `src/promptcontrollab/prompt_control_evidence_merge.py`
- Create: `tests/test_prompt_control_evidence_merge.py`
- Modify: `src/promptcontrollab/prompt_control_evidence.py`

- [ ] Write failing tests for three disjoint model shards, protocol mismatch, wrong-model record, overlapping run identity, conflicting same-attempt record, invalid tensor reference, historical Granite migration to attempt `0`, new shared attempt `1`, semantic deduplication, repeated merge, and failure-before-publish preservation.
- [ ] Implement `merge_worker_shards` with canonical evidence root, worker root, declared model-to-shard mapping, and expected protocol arguments. It validates first, builds in a temporary sibling, flushes, then atomically replaces while holding the canonical writer lock.
- [ ] Preserve the original canonical tree as immutable input until the complete replacement validates.
- [ ] Sort merged records by semantic tuple `(model, task, run, seed, intervention, execution_attempt, record_kind)` and tensor shards by stable semantic target path.
- [ ] Reject conflicts; never pick a winner. Deduplicate only equal parsed records inside the same attempt.
- [ ] Return a merge summary containing counts and statuses only; do not expose machine-specific identifiers.
- [ ] Run focused tests twice to prove idempotence.

```powershell
python -m pytest tests/test_prompt_control_evidence_merge.py -q
python -m pytest tests/test_prompt_control_evidence_merge.py -q
```

Expected: both runs pass and the canonical semantic output is unchanged on the second merge.

- [ ] Commit merger and tests.

## Task 7: Build and test the shared supervisor

**Files:**

- Create: `src/promptcontrollab/prompt_control_shared_supervisor.py`
- Create: `tests/test_prompt_control_shared_supervisor.py`
- Modify: `src/promptcontrollab/prompt_control_runner.py`
- Modify: `src/promptcontrollab/cli.py`

- [ ] Add failing tests with three fake model processes on three simulated GPUs. Assert concurrent progress, distinct visibility, one shard per model, additive GPU time, one worker preemption without corrupting the other shards, resume without repeating completed runs, and no public outputs before all terminal.
- [ ] Implement an internal supervisor command reached through the existing public entrypoint when `runtime.gpu_sharing.mode` is selected. Do not add a second public research command.
- [ ] Profile models sequentially, admit eligible devices dynamically, launch up to `maximum_parallel_models`, and bind one model process to one device.
- [ ] At declared batch boundaries, translate shared pressure to checkpointed `PREEMPTED`. Never catch scientific non-finite or identity failures as resource preemption.
- [ ] Wait/queue on admission failure; use the existing one-retry rule only for an actual environment or resource attempt failure.
- [ ] After all declared models are terminal, validate and merge shards, summarize canonical evidence, generate the six outputs once, and scan the output whitelist.
- [ ] Run supervisor, runner, CLI, and executor tests.

```powershell
python -m pytest tests/test_prompt_control_shared_supervisor.py tests/test_prompt_control_runner.py tests/test_prompt_control_cli.py tests/test_prompt_control_pilot_executor.py -q
```

Expected: all tests pass and fake workers overlap in simulated time while their evidence does not.

- [ ] Commit supervisor integration and tests.

## Task 8: Consolidated local verification and review

**Files:** all changed implementation and tests.

- [ ] Run the complete PromptControlLab suite, style checks, strict type checks, and whitespace validation only after the whole module is implemented.

```powershell
python -m pytest -q
python -m ruff check .
python -m mypy src
git diff --check
git status --short
```

Expected: tests, Ruff, mypy, and diff check pass. Status contains only intentional Pilot work and the pre-existing local source bundle pending cleanup.

- [ ] Review the implementation against every approved acceptance criterion and search for accidental public process identifiers, scientific-value profile fields, unreviewed runtime thresholds, or output-generation calls in workers.
- [ ] Fix findings with focused regression tests, then repeat the full checks once.
- [ ] Create one consolidated implementation commit without staging the local source bundle.

## Task 9: Deploy safely and transition the waiting server queue

**Files:** reviewed package source, tests, and example spec deployed under `/root/pcl_iclr26_pilot_20260826/work/repo`.

- [ ] Inspect the server's current supervisor, worker ancestry, run-state directories, GPU processes, evidence records, available host memory, disk, device mode, and scheduler. Do not mutate anything during this check.
- [ ] Require all transition preconditions:

```text
old PCL worker has no GPU process
old PCL worker has no child model process
no scientific run attempt has started
canonical evidence is readable
all external GPU jobs remain untouched
```

- [ ] If any precondition fails, stop deployment and report the exact blocker. Otherwise, stop only the waiting PromptControlLab worker and supervisor, verify they exited, and preserve their logs and canonical evidence.
- [ ] Transfer only reviewed files, install into the three existing isolated environments, and run focused schema/runtime/merge/supervisor tests in each relevant environment.
- [ ] Verify normalized scientific protocol groups are unchanged and only the explicit runtime sharing object differs.
- [ ] Run the three model profiles sequentially on the most capacious eligible GPU. Confirm profile files contain operational fields only.
- [ ] Admit and launch only models whose real profiles fit the fixed cap and reserve. Verify distinct GPU visibility, one model per GPU, canonical budget sharing, and shard-only writers.
- [ ] Keep the monitor active while workers are queued or running. Do not claim Pilot completion from process exit alone.

## Task 10: Terminal merge, experiment audit, and manuscript handoff

**Files:**

- Canonical server evidence and six exports.
- `D:\Vibe Research Projects\02-Prompt-Engineering-Optimal-Control\AI\iclr_work\main.tex`
- `D:\Vibe Research Projects\02-Prompt-Engineering-Optimal-Control\AI\iclr_work\appendix.tex`

- [ ] When and only when all three model workers reach terminal states, run one consolidated integrity audit: protocol consistency, item/seed invariants, attempts, run states, tensor references, numerical gates, output whitelist, and status downgrade logic.
- [ ] Merge terminal shards with the single writer and regenerate the six outputs once.
- [ ] Analyze only real Pilot evidence. Keep the scientific status `INCONCLUSIVE`; explicitly distinguish runtime compatibility from prediction, repair, and mechanism support.
- [ ] Update the paper and appendix only with verified compatibility findings and transparent failures. Decide whether “discovery engine” belongs in title/abstract only after real held-out prediction and diagnosis-guided repair results exist; the Pilot alone is insufficient.
- [ ] Compile the manuscript, inspect rendered pages and extracted text, scan the paper/output package for prohibited metadata classes, and exclude build by-products and backup drafts.
- [ ] Repeat repository tests and final artifact checks. Disable the monitoring heartbeat only after the verified terminal report is delivered.

## Completion definition

This implementation is complete only when shared mode is explicit, exclusive mode is unchanged, real model profiles prove fixed-cap eligibility, model workers remain isolated and non-interfering, the aggregate budget is correct under concurrency, pressure self-preempts at declared boundaries, canonical merge is validated/idempotent/atomic, all checks pass, all three models have terminal Pilot states, and the paper reports no claim stronger than the real evidence permits.
