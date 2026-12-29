# Project redesign roadmap

## Current checkpoint

**Phase 8 accepted · Phase 9 ready for Kaggle screening**

The [validation review](research/phase8-validation.md) records the local
checks, live recovery and publication, costs, baseline comparisons and
screening decision. Keep 50 epochs exploratory. Carry promising and
uncertain methods forward, including slow learners. Revisit 100 epochs
if comparisons repeatedly miss improvements.

## Phase 9 work plan

The [diagnosis, literature and locked experiment](research/phase9-reverse.md)
motivate testing reverse confusion with a fixed margin budget. Local tests
and development smoke checks passed. No matched Phase 9 scores yet.

1. Run the [Kaggle screen](../README.md#phase-9-screen) on the new revision.
   Refit all controls because the training digest changed. Check the plan,
   common seeds, completed reports and costs before interpreting scores.
2. Follow the [decision rules](research/phase9-reverse.md#locked-first-experiment).
   Review phase9-verify before phase9-long. Reuse matching seed 0 at 50,
   then start fresh 200-epoch schedules on the fixed split. Update the
   research record with trial costs, negative evidence and result links.
3. If a simpler control explains the gains, retire the added complexity.
   Otherwise test the role of rival identity. Compare advanced methods
   after beating the fundamentals. Confirm a selected recipe across folds,
   evaluate CIFAR-10-LT separately and freeze before official scoring.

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

The Phase 8 [custom configuration](../configs/experiments/custom.yaml)
compared 200 epochs against 50 on the same validation split with seeds
0–2. Five-fold confirmation remains a separate stage.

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
| 8 | Validation | End-to-end correctness and baseline reproducibility | Complete |
| 9 | Research methods | Literature review, hypotheses, candidate methods and ablations | In progress |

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
