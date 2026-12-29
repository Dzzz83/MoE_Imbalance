# Research handoff

## Resume here

**Phase 8 accepted. Phase 9 is planned.** Read the
[research goal](PLAN.md#research-goal) and
[matched validation results](research/phase8-validation.md#matched-validation-results).
Follow the [Phase 9 work plan](PLAN.md#phase-9-work-plan), starting with error analysis and prior work.
No candidate has been chosen. The previous OT study remains paused.

## Resume on another machine

From a fresh clone on `master`, open the reviewed results in a separate
directory beside the source checkout. Run these commands once from the
repository root.

```bash
git fetch origin results
git worktree add --detach ../phase8-results 39909f95ce938f11818a1b7cc876762b79c4be76
```

In `../phase8-results/managed/`, use the `phase8-verification` and
`phase8-long` summaries under `experiments/` for the three-seed means.
Under `runs/`, each fit's `identity.json` identifies the method, budget
and seed. Its `reports/` subtree contains `metrics.json` with the confusion
matrix and `per_class.csv`. These files suffice for class-level diagnosis.
For paired example errors, use the prediction assets referenced in
`published.json` and verify their hashes and row alignment first.

For development, create a Python 3.11+ virtual environment and follow
the [setup instructions](../README.md#prepare-the-redesigned-cifar-datasets).
Dataset downloads are unnecessary for the initial report analysis or
[synthetic tests](../README.md#test-the-redesigned-workflow).

## Decisions to preserve

- Keep CIFAR-100-LT primary and evaluate generalization on CIFAR-10-LT
  separately. Use the [training protocol](PLAN.md#training-protocol).
  The 200-epoch baseline comparison used the fixed development split.
  Five-fold confirmation and frozen official test evaluation remain separate.
- Keep 50 epochs exploratory. Advance promising and uncertain methods,
  including slow learners. BS and LA led both metrics at both budgets,
  with small differences at 200 epochs. WCE's early mean Tail gain over
  CE reversed. Early results cannot reliably predict the size of a gain.
- Compare one candidate against the strongest baseline mean for each
  metric on common seeds. Preserve matched initialization, split, backbone,
  augmentation, optimizer updates and final checkpoint policy. Keep
  validation and official test rows outside fitting.
- Use the [managed launcher](../README.md#run-a-matched-experiment)
  with a fresh experiment name for changed source. Existing names pin
  their revision. Completed fits can be reused from GitHub. Resuming
  an interrupted fit requires its local checkpoint.
