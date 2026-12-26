# Research handoff

**Next step**

Review and publish the local refactor on `ablation_study`
before the user runs **C2, then C1 on Kaggle**. The refactor is uncommitted.
Include the new packages, grouped recipes, classifier symlinks and moved
tests when preparing the commit. Review unrelated local changes separately.
The [architecture map](ARCHITECTURE.md) explains the new locations.

Both Stage C preflights passed with the pinned audit inputs. Preparation
identities matched the pre-refactor code for both matrices. No scientific
fits ran. Live Kaggle execution and CUDA remain unverified.

Stage C asks whether prototype optimal transport (OT) reweighting improves
balanced accuracy on long-tailed CIFAR-100 when we add synthetic features
or let the backbone adapt. Run both experiments regardless of C2's outcome.

## Kaggle runs

The notebook checks out GitHub code. For a new study, verify the checkout
matches the published refactor. Resume existing studies with the source
commit recorded in their results manifest and the script from that commit.

Use the [Kaggle script](../scripts/kaggle_ablation_study.py) in a fresh
notebook for each experiment with Internet and the existing `GITHUB_TOKEN`
secret. The script restores pinned audit inputs and publishes results and
reusable assets to GitHub. Set `FOLLOWUP_PREFLIGHT_ONLY = True` to check
inputs without fitting or publishing. Leave it `False` for training.

1. **C2** uses the default `STAGES = ("synthetic_reweighting",)`. Run 30 CPU
   classifier fits without a CIFAR attachment. Compare feature-space SMOTE
   with real-only and duplicate-anchor controls, keeping prototype geometry
   fixed from real examples. Results go to `ablation-synthetic-reweighting-results`.
2. **C1** uses `STAGES = ("ot_contribution",)`. Enable a GPU and attach
   CIFAR-100 training images or set `ALLOW_DOWNLOAD = True`. Run 18 image
   continuations with trainable backbone parameters and frozen batch
   normalization running statistics. Results go to `ablation-ot-contribution-results`.

See [Stage C delivery](PLAN.md#implemented-stage-c-commands-and-kaggle-delivery)
for commands and recovery.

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
