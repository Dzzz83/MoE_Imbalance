# Research handoff

**Next experiment: C1 on Kaggle.** The [C2 results](https://github.com/Dzzz83/MoE_Imbalance/blob/bfe976ed08c30c691f45c386cfb83c6fc036a18b/reports/study_status.json)
record 30 of 30 feature-space SMOTE fits complete. The
[manifest](https://github.com/Dzzz83/MoE_Imbalance/blob/bfe976ed08c30c691f45c386cfb83c6fc036a18b/manifest.json)
pins source `b7152c8`, before the refactor. Use that commit's script for
C2 recovery. Review the paired results against the
[decision rules](PLAN.md#measurements-and-decision-rules) before drawing
conclusions. C1 proceeds independently.

## Run C1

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
See [Stage C delivery](PLAN.md#implemented-stage-c-commands-and-kaggle-delivery)
for recovery and the [architecture map](ARCHITECTURE.md) for code ownership.

## Interpretation and scope

Use the [frozen protocol and decision criteria](PLAN.md#stage-c-two-bounded-follow-up-experiments).
Verify the audit archive checksum before reuse. Compare matched seeds 0, 1
and 2 within each experiment. C1 and C2 share baselines but use different
training protocols. Keep split 43's 2,131 development examples out of all
fitting. Reserve the official test set until the recipe is frozen.

Only a promising route warrants confirmation on split 44 with three fresh
fitting-only baselines. Keep the separate controlled-bias diagnostic stopped
at Gate 1. Discuss experimental changes before implementation. DeepSMOTE,
parameter searches, learned full-pool OT and final evaluation remain outside
the current scope.
