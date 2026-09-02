# MATH Confirmatory Second Task and Strict Common Operating Point

Date: 2026-09-02  
Target: PromptControlLab ICLR 2027 evidence and submission package  
Status: user-approved design

## 1. Objective

Create an independent, admissible MATH-500 second-task evidence lane for Granite-4.1-8B
and Ministral-3-8B BF16. The lane must test the same claim hierarchy used for ECQA:

1. numerical reconstruction of the selected multi-position readout;
2. geometric coverage and outside-subspace readout influence;
3. endpoint-resolved behavior transfer;
4. held-out magnitude prediction;
5. selective screening at a strictly common stable-item recall;
6. deployment calibration transfer under development-frozen thresholds.

The experiment does not run repair or routing factorials. Its purpose is to establish a
credible second task and to distinguish accounting, explanation, ranking, and deployment
calibration. Results are admitted regardless of direction when the evidence bundle is valid.

## 2. Evidence isolation and protocol identity

Add a closed v9 protocol with:

- schema: `prompt_control_lab.prompt_control_experiment.v9`;
- execution mode: `second_task_confirmation`;
- experiment id: `pcl-iclr27-math-confirmatory-20260902`;
- evidence root: `/root/pcl_iclr27_math_confirmatory_20260902/evidence`;
- output root: `/root/pcl_iclr27_math_confirmatory_20260902/output`.

All previous MATH roots remain read-only. The v9 lane may reuse only installed model and
dataset assets plus the frozen item-split definition. It must not copy or read prior prompts,
checkpoints, tensor values, run outputs, pair decisions, thresholds, or scientific statistics.
Training seeds are `5101--5108`, with `5109--5116` reserved for pre-specified expansion.
Calibration directions, reporting resamples, and other stochastic procedures use new,
explicit v9 streams.

The v9 root must be absent or empty on first start. Resume is allowed only when the root has
the exact v9 experiment owner and an exact model-scoped owner. No compatibility or migration
logic for v6--v8 runs is called by v9.

## 3. Stable evidence ownership and transactions

Each model shard has one immutable owner throughout all stages:

```text
experiment_id | model_id | task_id=MATH-500 | execution_mode | evidence_scope=model_only
```

Stage names are record attributes, not part of the owner. This prevents P0, training, pair
selection, and analysis from manufacturing mutually incompatible owners.

Every evidence coordinate is published through a small transaction journal:

1. create a model-scoped pending transaction with its intended record coordinate and files;
2. write arrays and state into a pending directory;
3. atomically publish the files under the owned shard;
4. append and flush the record that references those files;
5. atomically mark the transaction committed.

On resume, a committed record with missing evidence is `INVALID`. A pending transaction with
complete self-owned files is resumed or quarantined and recomputed without admitting either
copy as scientific evidence. Foreign files, foreign records, duplicate committed coordinates,
and unexplained final-path artifacts are `INVALID`. This reconciliation is local to the new
v9 root and never mutates an earlier experiment.

Operational states and scientific states remain separate. A stale process id or queue label
cannot establish that a worker is active. Terminal publication requires model status, queue
status, transaction journal, record coordinates, and referenced files to agree.

## 4. Frozen task, models, and training

Models:

- `ibm-granite/granite-4.1-8b`;
- `mistralai/Ministral-3-8B-Instruct-2512-BF16`.

Both run with local BF16 weights, no quantization, FP32 soft prompts and optimizer state, and
the official chat template. The task uses `EleutherAI/hendrycks_math` for optimization and
`HuggingFaceH4/MATH-500` for analysis.

The frozen data roles remain 128 optimization items, 64 checkpoint-selection items, 200
calibration items, 100 development items, and 200 fully held-out items. The existing split
definition is reused only as a list of source coordinates; v9 reconstructs and records its own
manifest. Fully held-out labels and outputs are unavailable to prompt training, checkpoint
selection, scale/rank selection, pair selection, predictor fitting, and operating-point
selection.

Training retains prompt length eight, 100 AdamW updates, learning rate 0.1, effective batch
eight, clipping at 1.0, the existing checkpoint schedule, greedy decoding, and the deterministic
MATH instruction ending in `Final Answer:`. Each model first runs eight seeds. It expands to
16 seeds only when fewer than three TOST-equivalent pairs exist after the first eight.

The split seed remains `20260828` so that the second task follows the frozen data-role design.
All new stochastic streams are disjoint from earlier attempts: training uses `5101--5116`,
calibration prompt directions use `6101--6132`, evaluation prompt directions use
`6201--6232`, matched-rank random subspaces use `7201--7232`, the magnitude bootstrap uses
`20260902`, and the strict-operating-point bootstrap uses `20260903`. Pair equivalence retains
the 90% paired interval inside `0.10` paired standard deviations.

## 5. P0 and endpoint measurability

Each model runs 32 frozen P0 items at direct intervention scale 0.0025. All 32 must pass finite
logits, expected state summaries, finite non-zero prompt gradient, identity/no-op tolerance,
opposed positive/negative direction effects, and the finite-difference agreement rule.
Propagation failure only disables causal routing language.

The strict marker parser must be a subset of a frozen deterministic normalized parser that
supports the marker, a boxed final answer, and an unambiguous terminal answer. No model judge
or prompt repair is permitted. Parseability, conditional correctness, and overall behavior
risk are stored separately. If normalized parseability is below 80%, the behavior endpoints
are `INCONCLUSIVE`; valid state and readout evidence remains admissible.

Endpoint channels use exclusive, pre-specified labels:

- parse-mediated: overall risk changes and parseability differs;
- conditional-correctness-mediated: both outputs parse and correctness differs;
- unchanged risk with a parse-status difference: silent parse change;
- all other changes: explicitly reported residual category.

## 6. CF-PED and held-out prediction

The first three lexicographically sorted TOST-equivalent pairs receive full analysis. CF-PED
uses all scored gold-answer positions, a shared hidden dimension, a cross-fitted uncentered
second moment, the frozen rank grid, one-standard-error rank selection, and adaptive
Gauss--Legendre integration from 8 to 64 nodes. The pre-answer position is a sensitivity
analysis, not the primary readout.

The predictor uses only the frozen within/outside first-order terms, state norms, prompt
difference norm, and spectral tail. It is fitted on calibration/development data and compared
on fully held-out data with norm-only and the median of 32 matched-rank random-subspace
predictors. Magnitude prediction retains the pre-specified 10% MAE improvement and two-way
item-by-pair interval requirements.

## 7. Strict common operating point

Lower scores indicate safer prompt pairs and therefore acceptance.

### 7.1 Selecting the common recall

Development data determines one common stable-item recall without favoring either scoring
method. For every non-degenerate stable-accept count `k`, compute each method's balanced error
at exactly `k` accepted stable rows. Select the `k` minimizing the mean balanced error of the
PCL and score-only methods. Objective ties choose the larger stable recall. Store only the resulting
`r_star = k / n_stable_development` before opening held-out outcomes.

### 7.2 Held-out common-recall comparison

For each method independently, order held-out rows by score and then by the frozen
`item_id, pair_id` tie key. Let `k_hold` be the nearest admissible integer to
`r_star * n_stable_heldout`, computed as `floor(x + 0.5)` and clamped to
`[1, n_stable_heldout - 1]`. Stop each ordering when exactly
`k_hold` stable rows have been accepted. Both methods therefore have exactly the same realized
stable recall `k_hold / n_stable_heldout`.

The primary effect is:

```text
delta_far = FAR_score_only(r_common) - FAR_PCL(r_common)
```

The item-by-pair two-way bootstrap keeps `r_star` fixed and reconstructs the identical stable
accept count within every valid resample. It reports the absolute difference, relative FAR
reduction, and a 95% interval. The selective gate passes only when the interval lower bound is
positive and relative reduction is at least 50%. Zero unstable rows, zero score-only FAR, or
too few valid resamples yields `INCONCLUSIVE`.

This is a retrospective ranking-capacity estimand because held-out labels locate the point on
each empirical ROC curve. It is not presented as a deployable threshold.

### 7.3 Deployment calibration transfer

Separately, fit a score threshold for each method on development data at `r_star`, freeze it,
and apply it unchanged to held-out rows. Report achieved recall, recall drift, FAR, and
coverage for both methods. Because realized recalls can differ, this result is called
development-to-held-out calibration transfer and is never described as matched-recall FAR.

As secondary summaries, report the common-grid FAR--recall curve, AUROC, and risk--coverage
area. These are robustness summaries rather than substitutes for the primary frozen test.

## 8. Implementation boundaries and tests

The public command remains:

```text
pcl diagnose prompt-control --spec <v9-spec> --out <run-directory>
```

The v9 schema is closed and v1--v8 behavior remains unchanged. Tests must cover:

- fresh-root and exact-owner requirements;
- transaction commit, crash recovery, duplicate coordinate, missing artifact, and foreign
  evidence rejection;
- data-role disjointness and the held-out access sentinel;
- P0 and parser inclusion/measurability boundaries;
- seed expansion and fixed pair ordering;
- exact equality of common held-out recall, score ties, degenerate classes, zero baseline FAR,
  and two-way bootstrap replay;
- separation of retrospective common-recall evaluation from frozen-threshold transfer;
- model-worker concurrency, resume, terminal publication, and the six public reports.

Run focused tests before deployment. Run one consolidated repository and submission check only
after both model lanes reach terminal states.

## 9. Server execution

Use at most two model workers concurrently. GPU2 and GPU3 are preferred for training; GPU1 can
take a worker or later analysis after the existing shared-capacity admission window passes.
GPU0 remains excluded while the external high-memory job is present. Never terminate or alter
an external process.

Admission retains the ten-minute stability window, device lease, single evidence writer,
capacity reserve, batch-boundary self-stop, eight-hour per-job limit, and one exact-configuration
environment retry. Queue state alone is not a launch or completion signal.

## 10. Result-to-claim and submission update

The existing ECQA strict-common-recall calculation is recomputed from its already-opened stored
held-out rows and labeled explicitly as a post-hoc robustness reanalysis. The MATH v9
common-operating-point test is confirmatory because its rule is frozen before held-out access.
The previous 71.2% headline is removed until the strict comparison is recomputed.

After both MATH model lanes are terminal:

1. admit only valid model-task bundles;
2. update the claim/evidence ledger and explanatory evidence memo;
3. add a two-model by two-task claim-hierarchy table;
4. state separately numerical accounting, endpoint channels, magnitude prediction,
   common-recall ranking, and deployment calibration transfer;
5. update all six PromptControlLab reports;
6. rebuild the paper and a new clean submission package;
7. run the established submission-output exclusion scan.

No title, abstract, or conclusion is upgraded merely because a worker completes. Cross-task
claims require admissible evidence in both tasks. A negative valid result is written as a
separation between claim levels; an invalid or inconclusive bundle supplies no directional
scientific conclusion.

## 11. Success criteria

The second task is scientifically valid when at least one model has an admissible three-pair
MATH analysis with valid numerical reconstruction and measurable behavior endpoints. Strong
cross-task support requires both models. The manuscript can claim selective utility only for
the named model-task cells whose strict-common-recall interval and effect threshold pass.

The strongest intended contribution is not a universal PCL predictor. It is a reproducible,
endpoint-conditioned test of where a soft-prompt explanation remains numerically valid, where
it transfers to behavior, and whether that information has ranking or deployment utility.
