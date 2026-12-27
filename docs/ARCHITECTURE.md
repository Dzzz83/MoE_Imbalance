# Architecture

The shared framework compares ResNet-32 training methods on long-tailed
CIFAR-100 and CIFAR-10. See the [README](../README.md) for commands and
the [handoff](HANDOFF.md) for the current decision.

## Shared framework

1. [Preparation](../pipeline/prepare.py) verifies the retained population,
   fixed split and five-fold assignments. The dataset views carry source
   indices, original retained counts, partition identity and file hashes.
   Training views apply weak augmentation. Validation and test views are
   deterministic. Only the separate test loader reads official test images
   during evaluation.
2. [Model construction](../pipeline/model.py) uses
   `create_experiment_model(dataset, seed)` to initialize a CPU model
   independently of the training RNG. A 64-feature backbone feeds a
   dataset-specific linear head.
3. [The training runner](../pipeline/training/experiment.py) resolves one
   fit, its update budget and evaluation partition. [Epoch execution](../pipeline/training/epochs.py)
   owns batching, step schedules and measurements.
   [Training diagnostics](../pipeline/training/diagnostics.py) measure
   stability, exposure and deterministic fit versus held-out gaps.
   [Baseline functions](../pipeline/training/baselines.py) prepare ROS
   sampling and WCE or Balanced Softmax loss from unsampled fit counts.
   [Recovery](../pipeline/training/recovery.py)
   restores model, optimizer, history, draw counters and random streams at epoch boundaries.
   Full-pool fitting uses the combined development data. A separate test
   invocation checks the completed full-pool checkpoint before test access.
4. [Run storage](../pipeline/evaluation/runs.py) accepts a fitted model or
   aligned logits. [Metrics](../pipeline/evaluation/metrics.py) use frequency
   ranks from the retained pool. [Logit adjustment](../pipeline/evaluation/adjust.py)
   derives a separate LA record from saved CE predictions per partition.
   [Comparisons](../pipeline/evaluation/compare.py)
   align saved rows by source index and pool held-out folds per seed.
   Joint margins use a common seed set across all six methods. The
   [report command](../pipeline/evaluation/report.py) regenerates comparisons,
   optional figures and [diagnostic tables](../pipeline/evaluation/diagnostics.py)
   from saved records. The [representation probe](../pipeline/evaluation/representation.py)
   separately reads a fixed-split checkpoint and matching development images.

### Fit and report storage

The [single-fit CLI](../README.md#train-one-redesigned-cifar-fit) builds
paths from the dataset, budget, method, seed and partition. Under a
shared output root, these paths have different lifecycles.

- `fits/<dataset>/<budget>/<method>/seed<seed>/<partition>/` holds the
  resolved `config.json`, replaceable `latest.pt` and completed `final.pt`.
  Resume checks the configuration, data identity and environment before
  restoring an interrupted fit. A completed validation or fold checkpoint
  can also supply a missing report without retraining.
- `reports/<dataset>/<budget>/<method>/seed<seed>/<partition>/` holds
  an immutable evaluation record. Validation and fold names match the
  fit. An explicit test invocation reads a `full` fit and writes a `test`
  record. LA reads the corresponding CE record and writes its own record
  without creating a fit.
- The [comparison command](../README.md#regenerate-reports-without-training)
  reads the reports tree and writes summaries to a separate new directory.
  It needs neither checkpoints nor prepared images.

### Managed experiments

The [managed runner](../pipeline/run.py) expands [YAML settings](../pipeline/experiments/config.py)
by seed, partition and variant. It delegates each fit to the same training
runner. [Storage](../pipeline/experiments/storage.py) wraps the preceding
layout in a versioned directory. It separates the source revision of
the experiment from the identity of a reusable fit. The latter includes
the resolved recipe, data hashes, variant, seed, partition and relevant
source contents. The [status command](../pipeline/status.py) and execution
inspect the same saved files. [Local cleanup](../pipeline/cleanup.py)
checks other experiments' references before removing a fit.

[Summaries](../pipeline/experiments/summary.py) read only the records
referenced by that experiment, with aliases mapped to their variant names.
Individual reports remain immutable. Aggregates refresh as coverage grows.
[Explicit final scoring](../pipeline/score.py) requires completed full-pool
fits and writes a separate experiment.

The [Kaggle bootstrap](../scripts/kaggle_experiment.py) reads the results
branch before checking out pinned source. The [worker](../pipeline/experiments/kaggle.py)
runs in a fresh interpreter. [Publication](../pipeline/experiments/publication.py)
stores small records in Git and selected binaries as release assets.
A pending publication blocks subsequent work. Local recovery files remain
session-specific. See [the workflow](../README.md#run-a-matched-experiment).

[Training progress](../pipeline/experiments/progress.py) runs after each
local recovery checkpoint. It controls sparse log pushes and the optional
CE pause. Only publication of completed records enables reuse after
losing the local session. The [real-data checker](../scripts/check_cifar.py)
and [diagnostic benchmark](../scripts/benchmark_diagnostics.py) run
outside the managed fits. The [budget comparison](../scripts/compare_budgets.py)
reads matched experiment plans and summaries without loading models.

The [CLI smoke test](../tests/test_pipeline.py) exercises the screening and
verification recipes with [synthetic inputs](../tests/conftest.py).
[Publication tests](../tests/test_phase7_publication.py) use temporary Git
repositories and simulated release assets.

## Historical CIFAR-100 pipeline

The remaining sections describe the original CLI and the
[paused OT study](OT_ABLATION.md). These use the original checkpoint
format and absolute group thresholds.

### Data and model boundaries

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

### Training paths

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

### Controlled experiments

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

### Publication and recovery

The [Kaggle script](../scripts/kaggle_ablation_study.py) selects the source
commit and workspace, restores inputs, launches the study and publishes
progress. JSON reports go to GitHub results branches. Binary assets go to
releases. [Archive handling](../pipeline/publishing/artifacts.py) restricts
which files can be restored and checks their contents before installation.

Source files participate in study identity. When moving shared code, check
the runner's implementation manifest and any historical reference checks.
Use the original source for interrupted studies. Stage C reuses verified
completed fits and archives incomplete attempts before restarting them.
