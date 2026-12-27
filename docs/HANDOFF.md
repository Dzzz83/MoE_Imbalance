# Research handoff

## Resume here

**Phase 8 — Live validation pending.**
Review the [evidence](research/phase8-validation.md), then follow the
[first Kaggle screening sequence](../README.md#validate-the-screening-workflow)
and [acceptance criteria](PLAN.md#current-checkpoint). The local checks are complete.
Live GPU training and results publication remain unverified.

Start with CE only on CIFAR-100-LT, seed 0. Use the optional diagnostic
benchmark and controlled pause after epoch 5. Resume in the same session
and verify published CE reuse in a fresh one. Progress is in training.log
on the results branch. The current launcher publishes session timings and
reused fit names under `managed/experiments/<name>/timings/` there.

Keep 50 epochs exploratory. Compare matched budgets with seed 0 first,
adding seeds 1 and 2 if unclear. Promote promising and uncertain methods
even if early scores are weak. Record evidence before moving to Phase 9.

## Current state

The [Kaggle launcher](../scripts/kaggle_experiment.py)
fetches source from GitHub. Use a new experiment name for updated code.
The same name pins the initial source. Completed results publish
incrementally. Interrupted checkpoints stay local.

The [baseline workflow](../README.md#compare-the-five-fundamental-baselines)
uses four independent fits per seed and partition. Derive LA from the
matching CE predictions before pooling folds. The report compares one
candidate with the strongest baseline mean per metric on common seeds. The
[architecture map](ARCHITECTURE.md) traces these steps.

All 103 tests in the redesigned suite passed after cleanup, including
both multi-worker cases with normal CPU scheduling. Historical study
tests remain in Git history. See [local checks](research/phase8-validation.md#local-test-evidence)
if the intermittent PyTorch clock assertion returns.

## Preserve

- Use CIFAR-100-LT as the primary dataset and CIFAR-10-LT for generalization.
  The [research goal](PLAN.md#research-goal) covers the joint accuracy target
  and the training protocol lists the stages. Smaller gains and trade-offs
  merit review.
- Start small by shortening training. Keep the matched data, backbone and
  initial state consistent across methods. Match optimizer updates
  across samplers. Keep held-out rows and official test data
  outside fitting. The older OT study remains paused.
- CPU checks used both synthetic and real development data. Full training,
  GPU performance and Kaggle execution remain unverified. Full training
  belongs on Kaggle.
- Keep [diagnostic reports](../README.md#diagnose-a-training-run) concise.
  Plots and the optional validation feature probe run on demand.
