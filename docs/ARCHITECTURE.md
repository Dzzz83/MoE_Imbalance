# Architecture

The shared framework compares ResNet-32 training methods on long-tailed
CIFAR-100 and CIFAR-10. See the [README](../README.md) for commands and
the [handoff](HANDOFF.md) for the current decision.

## Shared framework

1. [Preparation](../pipeline/prepare.py) uses [sampling and transforms](../pipeline/data.py)
   and verifies the retained population,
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
