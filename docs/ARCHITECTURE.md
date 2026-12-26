# Architecture

This project compares ways to train a ResNet-32 on long-tailed CIFAR-100.
The methods share a model and evaluation format. The entry point depends on
whether you are training from images, generating features, or running a
controlled experiment.

See the [README](../README.md) for commands, the [research handoff](HANDOFF.md)
for current work and the [study plan](PLAN.md) for the experimental protocol.

## Data and model boundaries

[Data preparation](../pipeline/data.py) subsamples the original training set
once and saves the retained images, labels, real class counts and preparation
settings. For development studies, [split preparation](../pipeline/ablation_data.py)
separates fitting and development rows before baseline training. Only fitting
rows may influence prototypes, weights, synthetic examples or model parameters.

[ResNet-32](../pipeline/model.py) exposes a backbone producing 64 features per
image and a linear classifier, `fc`, producing 100 logits. A final checkpoint
contains the complete model state, including batch normalization buffers.
The [official evaluator](../pipeline/evaluate.py) loads it without training
data or method-specific objects. Head, Medium and Tail recall use the original
retained class counts even when a method adds examples.

## Training paths

**Image training.** [run_training](../pipeline/train.py) resolves the recipe,
seeds randomness, creates the model and calls the method registered in
`METHODS`. Each entry pairs a training function with its option validator.
The method owns its loaders, optimization, auxiliary state and any baseline
restoration. It updates the supplied model and returns history. The runner
writes the resolved config, history and final checkpoint through
[runtime helpers](../pipeline/runtime.py). Start with the
[baseline](../pipeline/methods/baseline.py) when adding an image method.

**Optimal transport (OT) synthesis.** [Feature extraction](../pipeline/extract_features.py)
caches deterministic backbone outputs in retained row order.
[Generation](../pipeline/methods/synthesis.py) works in scaled coordinates
and writes synthetic features in the original coordinates.
[Classifier training](../pipeline/train_classifier.py) fits the head while
keeping the backbone and its running statistics fixed.
[Comparison runs](../pipeline/run_comparison.py) coordinate real-only,
duplication and synthesis controls. Generation resumes by class and classifier
training by epoch after checking compatibility.

## Controlled experiments

Study runners own the condition schedule, progress, recovery and reports.
Shared [experiment utilities](../pipeline/experiments/common/) cover geometry
replay, environment metadata, tensor identities, evaluation and completion
receipts. [Training functions](../pipeline/training/) own the fitting loops.

| Study | Where to look |
|---|---|
| Development split and pilot | [Original ablation runner](../pipeline/run_ablation.py) prepares baselines, selects a schedule and runs comparisons. |
| Assignment and simple controls | [Stage A](../pipeline/run_weight_study.py) and [Stage B](../pipeline/run_simple_controls.py) share a [frozen-backbone continuation](../pipeline/training/continuation.py). [Reference checks](../pipeline/ablation_references.py) validate Stage A results before Stage B reuses them. |
| Controlled bias | [Diagnostic runner](../pipeline/run_controlled_bias.py) owns sampling and gate decisions. Its [linear head solver](../pipeline/training/linear_head.py) is also used by C2. |
| Stage C | [Follow-up runner](../pipeline/run_ot_followups.py) restores [pinned inputs](../pipeline/ablation_inputs.py), replays real-only geometry and prepares [condition weights](../pipeline/experiments/followups/weights.py) before fitting. |

Stage C has two independent paths from the same baseline for each seed.

- **C2** builds [feature-space SMOTE banks](../pipeline/experiments/followups/feature_smote.py)
  and fits fresh linear heads. The float64 predictions determine the primary
  metrics. Predictions from the exported classifier are checked separately.
- **C1** verifies [image and label alignment](../pipeline/experiments/followups/images.py)
  against the audit, then [fine-tunes the model](../pipeline/training/image_finetuning.py)
  with trainable backbone parameters and frozen batch normalization statistics.

[Reporting](../pipeline/experiments/followups/reporting.py) computes paired
contrasts within each study. The two paths have different controls and budgets.

## Publication and recovery

The [Kaggle script](../scripts/kaggle_ablation_study.py) selects the source
commit and workspace, restores inputs, launches the study and publishes
progress. JSON reports go to GitHub results branches. Binary assets go to
releases. [Archive handling](../pipeline/publishing/artifacts.py) restricts
which files can be restored and checks their contents before installation.

Source files participate in study identity. When moving shared code, check
the runner's implementation manifest and any historical reference checks.
Use the original source for interrupted studies. Stage C reuses verified
completed fits and archives incomplete attempts before restarting them.

[Experiment tests](../tests/experiments/) share synthetic audit inputs through
[conftest.py](../tests/experiments/conftest.py). They exercise the study
workflows without downloading CIFAR-100.
