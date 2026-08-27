# Shared-GPU Parallel Prompt-Control Pilot

Status: Design approved in conversation; written specification awaiting review.

Date: 2026-08-27

## Context

The three-model PromptControlLab white-box Pilot currently uses one isolated
model worker at a time. The worker waits for a GPU with no compute process,
at most 2 GiB of allocated memory, and at most 5 percent compute and memory
utilization for ten continuous minutes. It also holds the canonical evidence
writer lock for the complete model session. These choices are conservative,
but together they prevent the Pilot from using spare capacity on a shared
four-GPU server.

The server has four NVIDIA A800 80GB PCIe GPUs. GPU 0 is currently unavailable
because nearly all of its memory is allocated. GPUs 1--3 have external
compute tenants but retain substantial memory capacity. The user has
explicitly authorized PromptControlLab to share those GPUs with the external
jobs.

This design changes only operational scheduling and evidence assembly. It does
not change the official model IDs, weights, data, item lists, seeds, prompt
length, optimizer, learning rates, update counts, decoding, statistical gates,
or scientific status rules. It is an explicit amendment to the runtime portion
of the frozen Pilot protocol; the unchanged scientific groups and the amended
runtime group are both preserved in `protocol.json`.

## Problem

Three constraints prevent safe shared-GPU parallelism:

1. The current admission rule rejects every GPU that contains an external
   compute process, even when sufficient memory remains.
2. The canonical evidence writer lock spans GPU waiting, model loading,
   training, analysis, and report generation, so isolated model workers cannot
   make progress concurrently.
3. The runtime has no model-specific memory probe or shared-capacity
   preemption rule, so immediately launching an 8B white-box gradient workload
   beside an external job would expose both workloads to avoidable memory risk.

## Goals

1. Use safe spare capacity on GPUs that already host external jobs.
2. Run up to three model workers concurrently, one PromptControlLab worker per
   GPU.
3. Protect external jobs with a fixed memory reserve, bounded PromptControlLab
   allocation, continuous admission window, and batch-boundary self-preemption.
4. Keep every model's evidence isolated while it is running.
5. Merge terminal model evidence deterministically through one writer and
   publish the six paper-specific outputs only after that merge.
6. Preserve the existing 72 GPU-hour aggregate budget and eight-hour active
   model-session limit.
7. Preserve fail-closed scientific interpretation: a runtime pass is not a
   mechanism, prediction, or repair result.

## Non-goals

- Terminating, pausing, renicing, migrating, or reconfiguring an external job.
- Launching on GPU 0 while its current memory allocation remains.
- Placing two PromptControlLab model workers on one GPU.
- Changing scientific hyperparameters to make a model fit shared capacity.
- Reducing precision, quantizing weights, shortening examples, or lowering the
  effective batch size.
- Writing model results concurrently into the canonical evidence directory.
- Treating a resource probe as Pilot evidence.
- Publishing external process identifiers or other machine-specific opaque
  identifiers.

## Selected Design

The implementation uses staged parallel workers with isolated evidence shards
and a deterministic single-writer merge.

```text
shared-capacity admission
        |
        v
non-evidence memory probe
        |
        +---- unsafe ----> wait or retain sequential fallback
        |
        v
one model worker per admitted GPU
        |
        v
model-scoped evidence shard
        |
        v
terminal-shard validation
        |
        v
single-writer atomic merge
        |
        v
six submission-safe outputs
```

The existing scientific protocol remains the authority. A separate operational
sharing policy controls admission, memory caps, worker concurrency, and merge
paths. The normalized protocol records the sharing policy semantically so that
the execution environment is not hidden, but the policy cannot change a
scientific gate.

## Shared-Capacity Admission

### Default policy

The shared runtime uses the following fixed defaults:

| Setting | Value |
| --- | ---: |
| Continuous admission window | 600 seconds |
| Poll interval | 60 seconds |
| Minimum free memory at admission | 56 GiB |
| Maximum PromptControlLab process allocation | 44 GiB |
| Guaranteed launch-time reserve | 12 GiB |
| Maximum external-memory growth during admission | 2 GiB |
| Maximum median total GPU utilization during admission | 40 percent |
| Maximum observed utilization during admission | 70 percent |
| Emergency free-memory floor during execution | 10 GiB |
| External-memory growth stop threshold | 8 GiB |
| Maximum concurrent model workers | 3 |

The process allocation cap is additionally bounded by
`free_memory_at_launch - 12 GiB`. A device that cannot grant the complete cap
required by a model's successful probe is not admitted for that model.

### Observation semantics

During the admission window, the runtime samples:

- total and free memory;
- total compute and memory utilization;
- the aggregate memory attributed to non-PromptControlLab compute processes;
- the number of external compute processes;
- MPS, MIG, compute-mode, and device-health state.

External process handles may be held ephemerally in memory to distinguish the
Pilot worker from co-tenants. They are never written to evidence, logs intended
for publication, reports, or the manuscript.

The admission window resets when:

- free memory falls below 56 GiB;
- external memory grows by more than 2 GiB from the window baseline;
- median or peak utilization exceeds its limit;
- a device mode or health field becomes unknown;
- another PromptControlLab worker holds the per-GPU lease.

GPU 0 is evaluated by exactly the same policy. It is not special-cased by
index, but its current memory state makes it ineligible.

## Non-evidence Memory Probe

Before a model is first admitted to a shared GPU, a probe executes the exact
adapter, dtype, prompt length, and gradient path used by the Pilot. The probe:

1. uses the longest supervised-token sequence in the predeclared ECQA and MATH
   compatibility pools under that model's tokenizer, breaking ties by frozen
   manifest order;
2. performs the same forward, readout, state collection, and soft-prompt
   gradient operations required by P0;
3. measures allocated and reserved peak memory after synchronizing the device;
4. runs under the same per-process allocation cap proposed for training;
5. emits only runtime measurements and pass/fail reasons;
6. does not write readouts, answers, losses, states, gradients, or behavior
   outcomes to scientific evidence;
7. does not create or increment a training-attempt record.

The model is eligible for shared execution only when both task probes are
finite, the identity operation remains numerically consistent, and measured
peak reserved memory leaves at least the 12 GiB launch reserve. A probe memory
failure makes that model unsafe for co-tenancy under the fixed policy. It does
not authorize a smaller scientific configuration.

Probe artifacts live under:

```text
<pilot-root>/runtime_profiles/<model-slug>/profile.json
```

They contain the official model ID, software environment, selected GPU index,
memory policy, peak allocated and reserved memory, elapsed time, and status.
They contain no scientific result values or external process identities.

## Parallel Worker Architecture

### Model assignment

The scheduler sorts eligible GPUs by free memory, then by lower utilization.
It assigns one model to each device and holds one per-GPU lease. Before any
training batch executes, the worker repeats the complete admission check.

Assignments are dynamic before the first scientific batch. Once a model starts
training, its run remains bound to that GPU. An interrupted run is not silently
migrated. Resume requires a fresh admission window on the same device unless a
future explicitly reviewed protocol changes this rule.

### Process memory control

Each worker configures a per-process allocation fraction corresponding to its
fixed cap before loading weights. Model loading and every training stage fail
closed if the runtime cannot apply or verify the cap. The scheduler never uses
environment-level visibility to expose more than the assigned device to a
worker.

### Aggregate budget

All workers share one concurrency-safe GPU-time ledger at the Pilot root.
Every active model session contributes wall time independently. Three models
running for one hour consume three GPU-hours. The scheduler stops launching new
stages when the aggregate reaches the existing 72 GPU-hour ceiling.

## Evidence Isolation and Merge

### Worker shards

Each model writes to a private directory:

```text
<evidence-root>.workers/
  granite/
  ministral/
  qwen35/
```

Every shard contains its own protocol, records, tensor shards, run states, and
Pilot status. A shard writer owns only its directory. Workers never write the
six paper-specific outputs.

The shard protocol contains:

- the complete canonical scientific protocol;
- the selected worker model ID;
- the semantic shared-execution policy;
- the model-specific runtime profile status.

No shard may reinterpret the item manifest, seed list, task list, or analysis
settings.

### Canonical merge

After all model workers are terminal, one merger:

1. opens the existing canonical evidence as the immutable historical base;
2. verifies that each shard uses the same canonical scientific protocol;
3. verifies that every shard contains records for exactly its assigned model;
4. verifies that run identities are disjoint across shards;
5. validates every record and tensor reference before copying it;
6. assigns an execution-attempt index to runtime metadata and model-level
   availability events, migrating the existing Granite history to attempt 0
   and the reviewed shared retry to attempt 1;
7. deduplicates only semantically identical records within the same execution
   attempt;
8. preserves earlier implementation-failure events as audit history and uses
   the latest terminal attempt for the model-environment summary;
9. rejects conflicting records within one attempt rather than choosing one;
10. builds the combined tree in a temporary sibling directory;
11. atomically publishes the validated combined evidence;
12. regenerates the six public outputs once from the combined evidence.

The merger is idempotent. Re-running it with unchanged shards produces the
same semantic records and cannot duplicate events. A crash before publication
leaves the previous canonical evidence intact.

Execution-attempt indices are small structured integers, not machine or
request identifiers. They exist only to keep the initial Granite compatibility
failure distinct from its authorized implementation retry. They do not reset
or enlarge the one-retry allowance.

### Scientific status

The combined Pilot remains no stronger than the weakest mandatory gate. It can
never produce `SUPPORTED_WITHIN_SCOPE`. Model unavailability, numerical
failure, missing capabilities, or the structurally underpowered equivalence
gate remain visible. A successful shared runtime changes only operational
compatibility.

## Batch-Boundary Protection

While a worker is active, the runtime checks shared capacity before every
training microbatch, selection evaluation block, CF-PED block, route
intervention block, and repair block.

The worker checkpoints and self-preempts when:

- free memory falls below 10 GiB;
- external memory grows more than 8 GiB above the admitted baseline;
- a new external compute process appears after admission;
- device health becomes unknown or degraded;
- the eight-hour active-session limit is reached;
- the aggregate 72 GPU-hour budget is exhausted.

Self-preemption never signals an external process. It saves only at a declared
batch boundary, releases the GPU lease, records `PREEMPTED`, and waits for a
fresh admission window. Non-finite values, intervention identity failures, or
evidence corruption remain scientific or evidence failures rather than being
misclassified as resource preemption.

## Current Queue Transition

The current Granite retry process is waiting before model admission and has no
run state. Transition to the shared scheduler follows this sequence:

1. verify again that the worker owns no GPU process, has no child model process,
   and has created no training attempt;
2. stop only the PromptControlLab waiting worker and its supervisor;
3. preserve the existing canonical evidence and logs unchanged;
4. deploy the reviewed shared-capacity runtime;
5. run the model memory probes sequentially, starting with the GPU that has the
   most free memory;
6. launch only models whose probes and admission windows pass;
7. treat the transition as an operational reschedule, not a scientific retry.

If any precondition in step 1 is false, the transition stops for review. No
running training stage is terminated merely to enable parallelism.

## Configuration and Interfaces

The public research entry point remains:

```text
pcl diagnose prompt-control --spec experiment.yaml --out <run-directory>
```

The closed v2 schema gains the following exact runtime sharing object. Unknown
fields remain errors:

```yaml
runtime:
  gpu_sharing:
    mode: shared_capacity
    admission_window_seconds: 600
    poll_seconds: 60
    minimum_free_memory_mib: 57344
    process_memory_cap_mib: 45056
    reserve_memory_mib: 12288
    maximum_external_growth_mib: 2048
    maximum_median_utilization_percent: 40
    maximum_peak_utilization_percent: 70
    emergency_free_memory_mib: 10240
    external_growth_stop_mib: 8192
    maximum_parallel_models: 3
```

The default remains exclusive-GPU execution. Shared execution occurs only when
the spec explicitly selects `shared_capacity`.

Existing runtime fields retain precise meanings:

- `max_parallel_runs: 1` remains the maximum number of scientific runs inside
  each model worker; `maximum_parallel_models` controls model-process
  concurrency only.
- `stop_on_external_job: true` still stops for a new or unbaselined external
  process. Stable co-tenants present throughout the reviewed admission window
  are the only exception.
- `max_gpu_memory_mib` and `max_util_percent` continue to govern exclusive mode;
  the explicit `gpu_sharing` thresholds govern shared mode.

Internal orchestration adds:

- model-scoped evidence-root selection;
- a shared aggregate-budget path;
- a profile-only adapter session;
- a worker-shard merger;
- a shared-capacity supervisor that launches up to three isolated workers.

## Failure Handling

- Memory probe failure: model remains queued for exclusive execution or becomes
  operationally inconclusive when no exclusive GPU becomes available.
- Admission timeout: worker remains queued; this is not a model failure.
- Shared-runtime memory pressure: checkpoint and `PREEMPTED` at a boundary.
- Allocation-cap verification failure: affected model is unavailable for shared
  execution.
- Worker crash before a terminal shard: shard remains recoverable and is not
  merged.
- Conflicting shard record: merge fails closed; canonical evidence remains
  unchanged.
- Partial model completion: terminal shards may be audited internally, but the
  combined public report is not published until every declared model has a
  terminal operational state.
- Resource OOM after a successful probe: use the existing one-retry environment
  policy without changing the scientific configuration. A second resource OOM
  leaves the affected model `INCONCLUSIVE`.

## Testing

### Runtime unit tests

- shared admission accepts a stable external tenant with sufficient headroom;
- admission resets on memory growth, utilization burst, unknown device state,
  or a competing PromptControlLab lease;
- allocation cap is computed from both the fixed cap and launch reserve;
- GPU 0 is rejected by policy because of capacity, not index;
- concurrent model workers receive distinct GPU leases;
- aggregate GPU time is correct under concurrent sessions;
- external processes are never signaled;
- batch-boundary pressure produces `PREEMPTED` and a recoverable checkpoint;
- an active run remains bound to its admitted device.

### Probe tests

- probe uses the exact adapter, dtype, and gradient path;
- probe records only operational measurements;
- probe cannot create run attempts or scientific records;
- finite and identity checks remain fail closed;
- a cap failure cannot trigger an automatic scientific-configuration change.

### Evidence tests

- three disjoint shards merge deterministically;
- equivalent runtime metadata is deduplicated;
- conflicting protocol, model, run, or record data rejects the merge;
- earlier implementation-failure history is retained;
- a crash before atomic publication preserves canonical evidence;
- repeated merge is idempotent;
- the six outputs are generated only after the canonical merge;
- public outputs contain only the established semantic whitelist.

### Integration tests

- three fake model workers train concurrently on distinct simulated GPUs;
- one worker preempts while the other two complete without evidence corruption;
- restart resumes a preempted shard and does not repeat complete runs;
- total concurrent runtime enforces the 72 GPU-hour budget;
- the existing exclusive-GPU configuration behaves unchanged.

### Server rollout checks

1. run the full local unit suite, lint, and strict type checks;
2. deploy only reviewed runtime, schema, executor, evidence, and test changes;
3. confirm the current waiting worker is still before GPU admission;
4. run all three non-evidence memory probes;
5. inspect peak memory and external-job stability before parallel launch;
6. launch eligible workers and verify distinct device visibility;
7. verify one shard writer per model and no canonical public-output writer;
8. leave the existing heartbeat active for progress and terminal review.

## Claim and Reporting Boundaries

Shared execution is a resource-management condition, not a scientific
contribution. The manuscript may report that the Pilot used shared A800 GPUs
with bounded per-process allocation and batch-boundary self-preemption. It may
not imply that shared execution validates CF-PED, predicts instability, or
improves repair outcomes.

No result enters the manuscript until the final canonical merge, evidence
audit, and result-to-claim gate. The Pilot remains compatibility evidence only.

## Acceptance Criteria

The implementation is acceptable when:

1. shared mode is explicit and exclusive mode remains the default;
2. a stable co-tenant can coexist only when all headroom and utilization rules
   pass for ten continuous minutes;
3. PromptControlLab never signals an external process;
4. a model probe proves the configured cap is sufficient before training;
5. up to three model workers can run on distinct GPUs;
6. each worker writes only its model-scoped evidence shard;
7. the aggregate 72 GPU-hour budget remains correct under concurrency;
8. pressure causes checkpointed self-preemption rather than external impact;
9. the single-writer merge is validated, idempotent, and atomic;
10. the scientific protocol and fail-closed status rules are unchanged;
11. local and server rollout checks pass;
12. no production or paper claim is promoted from runtime completion alone.
