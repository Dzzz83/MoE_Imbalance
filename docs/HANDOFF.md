# Research handoff

## Resume here

**Phase 8 — Discuss validation before running any experiments.**
Start with the scope of a small Kaggle end-to-end check. Read the
[checkpoint](PLAN.md#current-checkpoint), [training protocol](PLAN.md#training-protocol)
and [managed runner instructions](../README.md#run-a-matched-experiment).
Discuss one question at a time, record agreements and write a detailed
plan before implementing. Keep research method design for Phase 9.

The [Kaggle launcher](../scripts/kaggle_experiment.py) fetches source
from GitHub. The redesign must be committed and published before live
use. No repository push, live Kaggle job or GitHub release has been made
as part of this implementation. Use a new experiment name for updated
code. The same name pins the initial source. Completed results publish
incrementally. Interrupted checkpoints stay local.

## Current state

On `master` at `49c4650`, the working tree contains uncommitted redesign
work. Preserve tracked changes and untracked YAML, launcher, pipeline
and test files. A checkout of HEAD alone lacks these changes. Check `git status --short`.

The [baseline workflow](../README.md#compare-the-five-fundamental-baselines)
uses four independent fits per seed and partition. Derive LA from the
matching CE predictions before pooling folds. The report compares one
candidate with the strongest baseline mean per metric on common seeds. See the
[architecture map](ARCHITECTURE.md) to distinguish this path from the
historical CLI.

All 30 Phase 7 tests passed. The full CPU suite had 481 passes and one
pre-existing failure. The paused Stage B source check rejects the Phase 3 model
file because its digest differs from the archived version.

## Preserve

- Use CIFAR-100-LT as the primary dataset and CIFAR-10-LT for generalization.
  The [research goal](PLAN.md#research-goal) covers the joint accuracy target
  and the training protocol lists the stages. Smaller gains and trade-offs
  merit review.
- Start small by shortening training. Keep the matched data, backbone and
  initial state consistent across methods. Match optimizer updates
  across samplers. Keep held-out rows and official test data
  outside fitting. The older OT study remains paused.
- Focused CPU checks used artificial data. Real-data training,
  GPU performance and Kaggle execution remain unverified. Full training
  belongs on Kaggle.
- Keep [diagnostic reports](../README.md#diagnose-a-training-run) concise.
  Plots and the optional validation feature probe run on demand.
