# Research handoff

Start at the [roadmap checkpoint](PLAN.md#current-checkpoint). Discuss and
agree on one part at a time before planning and implementing it. Keep
method design deferred until the shared framework is verified.

## Previous OT study (paused)

The [C2 results](https://github.com/Dzzz83/MoE_Imbalance/blob/bfe976ed08c30c691f45c386cfb83c6fc036a18b/reports/study_status.json)
record 30 of 30 feature-space SMOTE fits complete. The
[manifest](https://github.com/Dzzz83/MoE_Imbalance/blob/bfe976ed08c30c691f45c386cfb83c6fc036a18b/manifest.json)
pins source `b7152c8`, before the refactor. Use that commit's script for
C2 recovery. Review the paired results against the
[decision rules](OT_ABLATION.md#measurements-and-decision-rules) before drawing
conclusions.

### Run C1 only if the study resumes

Use the [Kaggle script](../scripts/kaggle_ablation_study.py) from `master`
in a fresh GPU notebook. Enable Internet and the existing `GITHUB_TOKEN`
secret. Attach CIFAR-100 training images or set `ALLOW_DOWNLOAD = True`.
The default `STAGES = ("ot_contribution",)` runs 18 image continuations with
trainable backbone parameters and frozen batch normalization statistics.

Set `FOLLOWUP_PREFLIGHT_ONLY = True` to check inputs without fitting or
publishing. Set it back to `False` for training. Both Stage C preparations
matched the pre-refactor code on pinned inputs locally. C1 training and
CUDA execution remain unverified.

The runner publishes to `ablation-ot-contribution-results`. Preserve the
notebook workspace and resume with the source pinned in the results manifest.
See [Stage C delivery](OT_ABLATION.md#implemented-stage-c-commands-and-kaggle-delivery)
for recovery and the [architecture map](ARCHITECTURE.md) for code ownership.

### Interpretation and scope

Use the [frozen protocol and decision criteria](OT_ABLATION.md#stage-c-two-bounded-follow-up-experiments).
Verify the audit archive checksum before reuse. Compare matched seeds 0, 1
and 2 within each experiment. C1 and C2 share baselines but use different
training protocols. Keep split 43's 2,131 development examples out of all
fitting. Reserve the official test set until the recipe is frozen.

Only a promising route warrants confirmation on split 44 with three fresh
fitting-only baselines. Keep the separate controlled-bias diagnostic stopped
at Gate 1. Discuss experimental changes before implementation. DeepSMOTE,
parameter searches, learned full-pool OT and final evaluation remain outside
the current scope.
