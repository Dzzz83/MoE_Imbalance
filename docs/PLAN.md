# Project redesign roadmap

## Current checkpoint

**Phase 8 · Validation · Local implementation complete, live validation pending**

The [validation review](research/phase8-validation.md) records evidence and
published reference points. Both real-data checks passed. The
[screening workflow](../README.md#validate-the-screening-workflow) documents
the launcher and budget comparison. Use a fresh name after publishing the
tested source to master. No separate short training run is required.
Keep Phase 9 deferred until the acceptance criteria below are reviewed.

The retired OT workflows are [archived](#previous-experiments). Moving
stratification into the shared data module changed the source digest for
fit reuse. Start screening from the published cleanup revision.

### 1. Exercise actual screening on Kaggle

1. Ensure the tested revision is on GitHub master and use a fresh experiment
   name with the [managed launcher](../README.md#run-a-matched-experiment).
   Run the isolated benchmark. Select only CIFAR-100-LT CE, seed 0, from
   the screening plan with the one-time pause enabled.
2. Check the GitHub log at epochs 1, 3 and 5. Relaunch CE in the same
   session with unchanged settings and pause disabled. Verify epoch 6
   resumes from local state and final history contains epochs 1–50 once
   each. Check published metrics and assets.
3. In a fresh session launch the same experiment name without filters.
   Verify CE is reused without training, LA uses restored CE predictions
   and ROS, WCE and BS run sequentially. Verify each published result
   before the next fit. Unfinished work still requires a local checkpoint.
4. Review learning curves, Head/Medium/Tail recall and costs. Compare with
   cited published baselines, documenting differences in data, imbalance,
   training recipe, evaluation split and metrics. Investigate unexplained
   gaps without requiring a published score or fixed ranking.
5. Run the [matched budget comparison](#training-protocol). Record rankings
   and gains over CE in percentage points for both metrics, by seed and
   averaged over common seeds. Document any reversals that would change
   which methods advance.

### 2. Acceptance and screening decisions

Record evidence and limitations in a compact Phase 8 review linked from
the handoff. Require passing correctness checks, reproducible matched
settings, successful training and evaluation of all five baselines,
verified recovery and incremental publication, no unexplained substantial
overhead, credible baseline behaviour and a documented budget assessment.
Resolve failures before marking Phase 8 complete.

Keep 50 epochs for exploration even if the rankings change. Advance
promising or uncertain methods to 200 epochs, including slow learners.
Do not eliminate a candidate solely on its early score. If repeated
comparisons reveal missed improvements, evaluate 100 epochs before
changing the screening budget. Baseline agreement alone cannot establish
how future methods will learn.

## Training protocol

Use the [shared runner](../README.md#train-one-redesigned-cifar-fit).
Match data, architecture, initialization, augmentation policy, optimizer,
schedule, final checkpoint and evaluation metrics. Match optimizer updates
even when oversampling. Report compute costs separately. Keep preparation,
split and fold seeds fixed at 42. Start each fit from scratch and use the
same training seed across the five fresh fold fits for each repetition.

| Stage | Reference epochs | Training seeds | Data |
| --- | ---: | --- | --- |
| Screening | 50 | 0 | Fixed 80/20 split |
| Verification | 50 | 0, 1, 2 | Same split, reuse matching screening run |
| Confirmation | 200 | 0, 1, 2 | Five stratified folds, fresh fit per fold |
| Final evaluation | 200 | 3–5 matched seeds | Full retained pool, frozen recipe, official test |

In Phase 8, reuse CIFAR-100-LT screening results for seed 0. Run fresh
200-epoch fits on the same validation split using the [custom configuration](../configs/experiments/custom.yaml)
filtered to seed 0. Compare all five baselines on balanced accuracy and
macro Tail recall, including rankings and gains over CE. Treat one seed
as preliminary evidence. If rankings change substantially or differences
are hard to interpret, add matched seeds 1 and 2 at both budgets using
verification and custom runs. Preserve seed 0 results. Revisit 50 epochs
if misleading.

## Research goal

Develop a publishable method for imbalanced image classification. Aim to
improve both balanced accuracy and macro Tail recall by at least **one
percentage point** over fundamental baselines with the same candidate
on CIFAR-100-LT. Use CIFAR-10-LT to assess generalization separately.

Compare one candidate configuration against each baseline using paired
differences. For the joint target, use the same matched seeds across all
six methods within a dataset, budget and evaluation stage. Pool held-out
fold predictions per seed first. Average each metric over seeds, then take
the best baseline mean separately for each metric. Never combine results
from different candidate configurations or select a winner per seed.

- **Promising** means gains over some baselines or a meaningful trade-off.
- **Competitive** means matching or exceeding the best baseline on one
  metric while remaining close on the other. Review the trade-off directly.
- **Target achieved** requires at least +1 percentage point on both metrics
  above their respective best baseline means. Development results guide
  selection. Reserve the final claim for the frozen official test comparison.

Build and verify the shared experimental framework first. Start with
fundamental baselines. Expand comparisons to more advanced methods only
after a candidate beats the fundamental baselines. Leave oversampling,
distribution optimization and synthesis open for Phase 9. Ridge and
Sinkhorn are optional tools.

## Roadmap

| Phase | Topic | Decisions and deliverables | Status |
| --- | --- | --- | --- |
| 1 | [Data pipeline](../README.md#prepare-the-redesigned-cifar-datasets) | Dataset preparation, imbalance, splitting and augmentation | Complete |
| 2 | [Evaluation](../README.md#evaluate-the-redesigned-experiments) | Metrics, statistical reliability and success criteria | Complete |
| 3 | [Model architecture](../README.md#initialize-the-shared-resnet-32) | ResNet-32 | Complete |
| 4 | [Training pipeline](../README.md#train-one-redesigned-cifar-fit) | Shared runner, recovery and measurements | Complete |
| 5 | [Fundamental baselines](../README.md#compare-the-five-fundamental-baselines) | CE, ROS, WCE, LA, BS and joint comparisons | Complete |
| 6 | [Debugging and diagnostics](../README.md#diagnose-a-training-run) | Stability, sampling, gaps and on-demand checks | Complete |
| 7 | Experiment management | [Matched runs and publication](../README.md#run-a-matched-experiment) | Complete |
| 8 | Validation | End-to-end correctness and baseline reproducibility | Live checks pending |
| 9 | Research methods | Literature review, hypotheses, candidate methods and ablations | Deferred until phases 1–8 are verified |

## How to work through each phase

1. Inspect the existing implementation and discuss one decision at a time.
2. Record agreed choices, their rationale and remaining questions here.
3. Write the detailed plan for the agreed scope only. Include affected
   files, ordered changes, tests and observable completion criteria.
4. Implement the agreed plan, reusing working components. Update affected
   configurations, tests and documentation together.
5. Verify the result against the criteria. Record evidence and limitations.
   Resolve blockers before marking the phase complete and moving on.

If a phase spans multiple chats, update the checkpoint before stopping.
Keep the current phase, agreed decisions, outstanding work and next action
clear enough to resume from this file alone. Keep lasting decisions in the
roadmap or link to their authoritative documentation. Replace stale tasks
and move completed implementation details out of the active plan.

## Previous experiments

The [frozen OT ablation protocol](https://github.com/Dzzz83/MoE_Imbalance/blob/4b7df64abd8b4f5bc945a7f29b703887b51b81c7/docs/OT_ABLATION.md) preserves the earlier
data split, decision rules and recovery commands. C2 completed all 30 fits.
C1 is unverified and paused during the redesign. Do not resume either
study as part of the shared infrastructure work.
