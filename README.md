# Long-tailed CIFAR experiments

The shared framework compares training methods on CIFAR-100-LT and
CIFAR-10-LT. Both datasets support preparation, seeded ResNet-32 training
with four training recipes, checkpoint recovery and five baseline evaluations.

## Current work

Start with the [project roadmap](docs/PLAN.md) and its current checkpoint.
The [previous Stage C instructions](docs/OT_ABLATION.md#implemented-stage-c-commands-and-kaggle-delivery)
remain available for reproducing the earlier OT study.

Development now uses `master`. Archived branch tips are available as
`archive/2026-12-26/<original-branch-name>` tags. For example, fetch the
original development results with
`git fetch origin refs/tags/archive/2026-12-26/ablation-study-results`.
The [results guide](results/README.md) describes the historical comparisons.

### Test the redesigned workflow

After installing the project, run `python -m pytest -q` from the repository
root. The suite uses synthetic data and local Git repositories. For a
quick check of training, checkpointing, evaluation and reuse, run

```bash
python -m pytest -q tests/test_pipeline.py::test_baseline_cli_checkpoint_and_evaluation
```

The [real-data and Kaggle checks](#validate-the-screening-workflow) run
separately. Historical study tests remain available in Git history.

### Prepare the redesigned CIFAR datasets

Install the project with Python 3.11+ and run from the repository root.

```bash
python -m pip install -e '.[dev]'
python -m pipeline.prepare cifar10 --download
python -m pipeline.prepare cifar100 --download
```

Omit `--download` to require existing torchvision data in
`data/raw/cifar10` or `data/raw/cifar100`. Use `--root /kaggle/working/data`
on Kaggle to change the parent of both raw and prepared directories.
Existing prepared directories are never replaced.

| Dataset | Retained | Train | Validation | Official test |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 12,406 | 9,928 | 2,478 | 10,000 |
| CIFAR-100 | 10,847 | 8,716 | 2,131 | 10,000 |

For K classes, class c retains floor((50000/K) × 0.01^(c/(K−1))) images
in original class order. Independent generators seeded with 42 select the
retained images and then reserve floor(count/5) per class for validation,
with a minimum of one. Test indices refer to the separate official test set.

Each `data/prepared/<dataset>_if0.01/` contains `train.npz`, `validation.npz`
and `test.npz` with uint8 images, int64 labels and source indices.
`metadata.json` records the protocol, counts, fixed per-dataset RGB
normalization and SHA-256 hashes. Inspect `retention.png`, `split.png`
and `augmentation.png` before running experiments.

```python
from pipeline.prepare import load_train_validation

train, validation = load_train_validation("data/prepared/cifar10_if0.01", "cifar10")
```

The loader verifies both partitions and applies a random 32×32 crop with
4 pixels of padding and a 50% horizontal flip to training images on access.
Validation and the separate `load_test` loader use deterministic normalization.
Reserve test evaluation for a frozen recipe. These datasets are for the
redesigned pipeline. The existing full-pool training commands below continue
to use their original CIFAR-100 file format.

### Run a matched experiment

After preparation, use the [screening YAML](configs/experiments/screening.yaml)
to run the four fits and derive LA from CE. These local commands never
publish results. Use the Kaggle launcher below for full training.

```bash
python -m pipeline.run configs/experiments/screening.yaml --device cuda
python -m pipeline.status screening
python -m pipeline.run configs/experiments/verification.yaml --methods ce la --seeds 0 1 --device cuda
python -m pipeline.status verification --summarize
```

The filename stem names the experiment. Use `--name` for a new experiment
when changing the configuration or revision. A saved plan freezes all
settings, including the training seeds. Filters select a subset for the
current session. Selecting LA alone requires a completed matching CE report.
The runner groups work by seed and fold. Repeat the command to skip verified
completions, resume compatible local work or reconstruct missing reports.
Keep device and workers unchanged on resume. Use `--quiet` to disable the
live terminal line or `--verbose` for epoch output. Non-interactive logs
normally contain one line per result. Investigate blocked or failed entries
before continuing. A numerical failure blocks the variant for remaining
seeds and folds. Unexpected errors stop the queue.

| Example | Epochs | Seeds | Evaluation during training |
| --- | ---: | --- | --- |
| [Screening](configs/experiments/screening.yaml) | 50 | 0 | Validation |
| [Verification](configs/experiments/verification.yaml) | 50 | 0, 1, 2 | Validation |
| [Confirmation](configs/experiments/confirmation.yaml) | 200 | 0, 1, 2 | Five folds |
| [Final](configs/experiments/final.yaml) | 200 | 0, 1, 2 by default | None |

Use `cifar10` or `cifar100`. The final YAML accepts three to five distinct
seeds. The separate `python -m pipeline.score final --device cuda` command
requires a frozen final experiment with all checkpoints available. It
creates `final-test` and derives LA from CE test predictions. Reserve it
for the final comparison.

[Training settings](configs/training.yaml) apply equally to every method.
The current runner supports ResNet-32, weak augmentation, SGD and the
agreed warmup/cosine schedule. Baselines have no tunable method options.
A named method YAML such as [ce_reference](configs/methods/ce_reference.yaml)
gives a separate identity to a configured algorithm. This example is a CE
alias for checking the pipeline, not a new research method.

For a short debugging run, save a file under `configs/experiments/`.
Only custom stages allow shared overrides for batch size, learning rate,
momentum or weight decay. Specify a fitting partition of `validation`,
`fold0` through `fold4`, `cv` or `full`. The [custom example](configs/experiments/custom.yaml)
uses 200 epochs on the validation split for the Phase 8 budget comparison.

```yaml
dataset: cifar10
stage: custom
methods: [ce, la, bs]
epochs: 5
partition: validation
seeds: [0]
overrides: {batch_size: 64, learning_rate: 0.05}
```

#### Inspect and manage results

Local commands share `--output` (default `outputs/managed`). Under this root,
`experiments/<name>/` contains the resolved plan, events, summary JSON and
CSV tables for runs, methods and applicable paired and joint comparisons.
Summary scores are fractions, changes are percentage points and times are
seconds. Only common seeds enter comparisons. Incomplete results remain
preliminary and CV requires all five folds per seed. Individual results
remain in `runs.csv`. Status is read-only unless `--summarize` is supplied.

`runs/<variant>/<id>/` contains the producing revision and environment in
`identity.json` plus the [single-fit output layout](docs/ARCHITECTURE.md#fit-and-report-storage).
Identical fits can be shared by several experiments. A successful managed
fit keeps its final checkpoint and removes its recovery checkpoint after
verification. Use the following commands with the experiment name.

```bash
python -m pipeline.cleanup screening
python -m pipeline.cleanup screening --action prune
python -m pipeline.cleanup screening --action delete
```

The default action lists local storage use. Pruning removes unshared
completed or failed checkpoints, predictions and detailed files, retaining
the summary and settings. Pruned summaries become read-only. Deletion
removes the named local experiment and its unshared runs, including
interruptions. Neither command removes published GitHub records or assets.

#### Launch on Kaggle

The redesigned files must be committed and available on the repository's
`master` branch first. Use a GPU notebook with Internet access, compatible
PyTorch and torchvision, and a Kaggle secret named `GITHUB_TOKEN` for the
trusted repository. Publication needs permission to push to `results` and
manage release assets. Load [the bootstrap script](scripts/kaggle_experiment.py)
from a trusted checkout or paste its contents into a cell. Then call

```python
launch("OWNER/REPOSITORY", "screening")
launch("OWNER/REPOSITORY", "verification", methods=["ce", "la"], seeds=[0, 1])
```

Each call is independent. For an unpublished smoke run use a fresh name
and `publish=False`. Keep debug outputs separate. New published experiments
resolve the current master commit. Subsequent sessions use the commit in
`results:managed/experiments/<name>/plan.json`. Use a new `name=` to adopt
new code. The launcher checks out that source in isolation, prepares or
reuses data in `/kaggle/working/data` and runs under `/kaggle/working/managed`.
Only an explicit `launch("OWNER/REPOSITORY", "final", score_final=True)`
scores the frozen official test experiment.

The launcher publishes each result before advancing. Compact files and
summaries go to the results branch. Predictions and selected final
checkpoints go to GitHub prereleases with checksums and asset IDs in
`published.json`. Baselines, confirmation and full-pool fits retain models.
Use `keep=["variant_name"]` when first publishing other models you need.
Restoring development results downloads predictions, leaving optional
checkpoints on GitHub. Local `latest.pt` files never go to GitHub.

If publication fails, retain the working directory and rerun the same
launcher. It retries transient failures three times and stops for denied
access or a branch conflict. Avoid concurrent pushes. If local storage
disappears, only published work can be recovered. A run that never reached
GitHub may need to start over.

#### Validate the screening workflow

After [preparing both datasets](#prepare-the-redesigned-cifar-datasets),
run `python scripts/check_cifar.py` locally. The checker uses original
training inputs and prepared development partitions. It leaves no model
artifacts. Use `--dataset cifar100` or `--dataset cifar10` for one dataset.

Follow the [Kaggle setup](#launch-on-kaggle) above. Use fresh names on a
single code revision. Run the following calls **separately**. First run
the isolated GPU benchmark and the first five epochs of the actual
50-epoch CE schedule.

```python
launch("OWNER/REPOSITORY", "screening", name="phase8-screen",
       methods=["ce"], pause_ce=True, benchmark=True)
```

Check `managed/experiments/phase8-screen/training.log` on the results
branch for epochs 1, 3 and 5 and the pause. Inspect `benchmark.json`
for the median timings of four warmed runs per mode on identical cached
batches. This measures routine diagnostics and excludes validation,
checkpointing, loading and GitHub transfers. Continue in the **same
session** with the same GPU and local files.

```python
launch("OWNER/REPOSITORY", "screening", name="phase8-screen", methods=["ce"])
```

Verify the resume message and CE history covering epochs 1–50 exactly
once. Check the published CE report and asset references. After success,
start a **fresh session**, load the launcher again and run

```python
launch("OWNER/REPOSITORY", "screening", name="phase8-screen")
```

Verify CE reuse, LA from restored CE predictions and sequential ROS,
WCE and BS results. Kaggle suppresses routine output. Progress pushes
occur after epochs 1, 3, 5 and every tenth epoch. The same log records
completion and failures. A log alone cannot restore weights. On worker
errors inspect local `/kaggle/working/managed/experiments/<name>/error.log`.
Before leaving a session, review local `timings.jsonl` in the experiment
directory for publication and in each fit directory for checkpoint writes.

For the 200-epoch comparison, use a separate experiment on the same split.

```python
launch("OWNER/REPOSITORY", "custom", name="phase8-long", seeds=[0])
```

On a checkout of the results branch, use the two published experiment
directories as inputs to the comparison script from the code checkout.

```bash
python scripts/compare_budgets.py ../results/managed/experiments/phase8-screen ../results/managed/experiments/phase8-long
```

If rankings shift substantially or results are unclear, run verification
with all seeds to reuse CE and the other matching screening records, then
extend the same long experiment. Compare `phase8-verify` with `phase8-long`
and check that common seeds are 0, 1 and 2.

```python
launch("OWNER/REPOSITORY", "verification", name="phase8-verify")
launch("OWNER/REPOSITORY", "custom", name="phase8-long", seeds=[1, 2])
```

Record findings in the [validation review](docs/research/phase8-validation.md).
None of these calls score the official test set.

### Initialize the shared ResNet-32

Use the same backbone for screening, confirmation and final training.
For each method, create a fresh CPU model with the matched training seed
(an integer from 0 through 2³² − 1), then move it to the training device.

```python
from pipeline.model import create_experiment_model

model = create_experiment_model("cifar100", seed=0).to("cpu")
```

The backbone produces 64 pooled features. A biased linear layer returns
10 raw logits for `cifar10` or 100 for `cifar100`. Convolutions use Kaiming
normal initialization (fan-out, ReLU). Batch normalization starts at unit
scale and zero offset. Classifier weights have a normal distribution with
mean 0 and standard deviation 0.01, and biases start at zero.

Initialization leaves the caller's RNG stream unchanged. Seed data loading
and augmentation separately. Historical `create_model()` callers keep
the CIFAR-100 Kaiming classifier initialization and caller RNG behavior.
The CIFAR-100 state dictionary keys and dimensions are unchanged.

### Train one redesigned CIFAR fit

Run from the repository root on Kaggle with prepared data. For example,
screen ordinary cross-entropy on the fixed CIFAR-100 split with seed 0.

```bash
python -m pipeline.training.experiment cifar100 data/prepared/cifar100_if0.01 outputs/shared --budget short --partition validation --seed 0 --device cuda
```

Omitting `--method` selects `ce`. Specify the same method when resuming
or scoring its final checkpoint. Use the corresponding dataset and folder
for CIFAR-10. The default device
is CPU. Set `--workers N` for multiprocessing (default 0). Use `--strict`
to require deterministic PyTorch algorithms for debugging. The default
seeds independent streams without guaranteeing identical GPU results.

| Partition | Budget | Evaluation |
| --- | --- | --- |
| `validation` | `short` (50 epochs) or `full` (200) | Every epoch, report final predictions |
| `fold0` through `fold4` | `full` | Fit each separately, score its held-out rows once |
| `full` | `full` | Fit all retained images without validation |

One epoch uses the number of updates needed to cover the fit partition
in batches of 128 including the partial batch. SGD uses momentum 0.9,
weight decay 0.0005 and no Nesterov. Linear warmup reaches 0.1 over
5% of updates (rounded up, capped at five epochs), then cosine decay
reaches zero on the last update. Evaluation uses batches of 256.

In this example, mutable files live in
`outputs/shared/fits/cifar100/short/ce/seed0/validation/`. The runner
records settings and environment in `config.json`, replaces `latest.pt`
after each completed epoch and writes `final.pt`, `history.json` and
`costs.json` at completion. Repeat an interrupted command with `--resume`
using the same settings, prepared inputs and environment. It restores the
last completed epoch or finishes missing report publication. If interrupted
before the first checkpoint, use a fresh output path. Nonfinite training
loss stops the fit and produces `failure.json`. Existing reports are protected.

Use `outputs/shared/reports` as the report root below. Only after freezing
the recipe and completing a full-pool fit, repeat that fit's command with
`--test` to score the official test set from its final checkpoint. This step needs
prepared metadata and test images only.

```bash
python -m pipeline.training.experiment cifar100 data/prepared/cifar100_if0.01 outputs/shared --budget full --partition full --seed 0 --device cuda
python -m pipeline.training.experiment cifar100 data/prepared/cifar100_if0.01 outputs/shared --budget full --partition full --seed 0 --device cuda --test
```

### Compare the five fundamental baselines

Train four models per dataset, budget, partition and seed. Run this
example in a fresh output directory. If CE already completed above, omit
`ce` from the loop. Keep the same output root to reuse its predictions.

```bash
for method in ce ros wce bs
do
  python -m pipeline.training.experiment cifar100 data/prepared/cifar100_if0.01 outputs/shared \
    --method "$method" --budget short --partition validation --seed 0 --device cuda
done
python -m pipeline.evaluation.adjust outputs/shared/reports \
  --dataset cifar100 --budget short --partition validation --seed 0
python -m pipeline.evaluation.report outputs/shared/reports outputs/baselines-01 \
  --dataset cifar100 --budget short --split validation \
  --candidate bs --baselines ce ros wce la --no-figures
```

The last command uses BS as the reference for differences while showing
all five absolute scores in `methods.csv`. No research candidate is needed.
Each method gets its own directory under the budget in `fits` and `reports`,
except LA which has only a report.

Let N denote the fit size before sampling and n_c the real count of class
c in that fit. The retained population still determines Head, Medium and
Tail groups. All choices below are fixed without tuning.

| Method | Difference from ordinary CE |
| --- | --- |
| `ce` | Shuffle once without replacement, use unweighted mean cross-entropy and predict from raw logits. |
| `ros` | Draw N times with replacement, weighting each image by 1/n_c. Apply fresh weak augmentation per draw. |
| `wce` | Use weights 1/n_c and divide each minibatch's weighted loss sum by its target weight sum. |
| `bs` | Add log(n_c) before training cross-entropy only. Use raw logits for accuracy and evaluation. |
| `la` | Subtract log(n_c/N) from saved CE logits at inference with strength 1. |

Training history averages minibatch losses by batch size. Validation
loss always uses ordinary cross-entropy on unadjusted model outputs.
Compare evaluation scores across methods since training objectives differ.

For confirmation, run the adjustment on each full-budget CE fold report
(`--partition fold0` through `fold4`) before pooling. For frozen final
evaluation, derive LA from the explicit CE test report with
`--partition test --budget full`. Neither adjustment needs image data.
The command checks the CE identity, prediction checksum and fit counts
against the held-out complement or full retained counts for test. Original
CE files are preserved. LA's `run.json` links CE hashes and shared costs
under `ce_source`. Only `adjustment_seconds` is charged to LA, measuring
the logit calculation. Its history is empty. Older reports without
`fit_counts` remain readable, but cannot supply LA. Checkpoints without
these counts require a fresh fit for the new runner.

### Evaluate the redesigned experiments

Use the prepared datasets above. Install the reporting extra with
`python -m pip install -e '.[dev,reporting]'` for PNG and PDF output.
Phase 2 accepts a fitted PyTorch model or saved logits. Training and
checkpoint selection are separate. The example assumes a supplied CPU
model with one output per class, fitted on the matching training partition.

```python
from pipeline.prepare import load_train_validation
from pipeline.evaluation.runs import save_run

folder = "data/prepared/cifar100_if0.01"
train, validation = load_train_validation(folder, "cifar100")
save_run("outputs/runs", validation, method="ce", budget="short", seed=0,
         model=model, device="cpu", batch_size=256)
```

Use a common budget name for matching schedules. Put the model on the
requested device first. For an external NPZ, replace `model=model` with
`logits=load_logits(path, validation)` using `pipeline.evaluation.runs.load_logits`.
It checks labels and reorders rows by source index. Direct logit arrays must
already be in dataset order. Use `failure="reason"` instead of a model or
logits to preserve a failed run without assigning it a score.

For five-fold confirmation, use `train, held = load_fold(folder, "cifar100", i)`
from `pipeline.prepare` for i from 0 to 4. The seed-42 fold assignment
is in `folds.npz` alongside the prepared data. Older folders require write
access on first use. Fit the entire method afresh on each training partition,
save scores on its held-out rows and use the same training seed across all
five fits per repetition. Only after freezing the recipe and fitting on the
full retained population, use `load_test(folder, "cifar100")` for final scores.

Each run writes to `root/dataset/budget/method/seedN/partition`. Existing
directories are protected. Partitions are validation, fold0 through fold4,
and test. Keep generated files under ignored output directories.

- `run.json` records identity, source checksums, retained counts and costs.
  Costs include preparation, training, their sum, validation and inference
  in seconds, peak allocated GPU bytes, trainable parameters, optimizer
  updates and samples processed. Missing measurements are null. Ordinary
  CE has zero method preparation. Training includes batch loading and
  excludes validation and checkpoint writes. When final validation logits
  are reused, the run attributes that prediction time to inference only.
- `history.json` holds one-based epochs and mean training losses. The runner
  adds cumulative updates, last learning rate, accuracy on consumed draws,
  epoch timings and sample counts. The `sampling` arrays count draws, unique
  original images and repeats per class in label order. Validation rows
  include cross-entropy, overall and balanced accuracy, group recalls and
  full validation time. No test scores enter training curves.
- `predictions.npz` stores source_indices, labels, predictions and logits.
  `metrics.json` includes raw confusion counts (true rows, predicted
  columns). `per_class.csv` includes retained count, support, prediction
  count, group, precision, recall, F1 and a never-predicted flag.

Classes are sorted by decreasing retained frequency, breaking ties by
ascending class index. Head and Tail each take floor(K/3) classes.
Scores are fractions except mean cross-entropy in nats. Balanced accuracy
and group recall weight classes equally. Tail precision is also a macro
mean. A supported class with no predictions has zero precision and F1.
Missing true classes invalidate affected macro scores and block comparisons.

#### Regenerate reports without training

After saving matched runs, choose a new output directory for each report.

```bash
python -m pipeline.evaluation.report outputs/runs outputs/validation-01 \
  --dataset cifar100 --budget short --split validation \
  --candidate trial --baselines ce ros wce la bs
```

Use `--split cv` to pool one held-out prediction per retained image per
seed, or `--split test` for final evaluation. The command uses saved records
only. Tables are the default. `--no-figures` remains supported. Each comparison uses its available
matched seeds. Multi-method plots use seeds shared by all displayed methods.
Inspect omissions in `summary.md` before interpreting gains.

- `runs.csv` and `methods.csv` give absolute scores and costs. For CV,
  costs describe individual fits. `gains.csv` shows per-seed and per-fold
  differences, including the contribution of one-image classes at fixed
  denominators. `contributions.csv` breaks changes down by class.
- `paired.csv` reports candidate minus baseline in percentage points
  (cross-entropy in nats), number of positive differences and sample SD
  across paired seeds. Lower loss is better. Blank SD means one seed.
  `comparisons.csv` flags improvements in both primary scores and the
  one-point CIFAR-100 target separately for each baseline.
- With a separate candidate and all five baselines, `joint.csv` names
  the strongest baseline mean for each primary score, including ties.
  It uses the same seeds across all six methods after pooling folds.
  Means are fractions and candidate margins are percentage points.
  Both margins must reach +1 pp on CIFAR-100. Missing matches suppress
  the joint decision. CV requires seeds 0–2 and test requires 3–5 seeds.
  Validation and CV results guide development. Only the frozen test
  comparison supports a final claim. CIFAR-10 reports margins only.
- Test intervals are percentile intervals from paired image resampling
  within each class. The same draws apply across methods and training
  seeds (defaults `--draws 2000 --bootstrap-seed 42`). These intervals
  condition on the fitted models. Seed SD describes training variability.

### Diagnose a training run

Start with `summary.md`. Training health summarizes completed fits. The
3×3 matrix shows true groups in rows and predicted groups in columns.
Each true class contributes equally within its group, even in a skewed
validation set. A correct group can include a wrong class. Prediction
summaries average available seeds per method, so check coverage before
comparing them. For CV, predictions are pooled per seed and training
measurements describe individual fits.

- `group_confusion.csv` gives per-seed group fractions and counts of classes
  never predicted. Full class counts remain in each run's `metrics.json`.
- `stability.csv` gives pre-step gradient norms (mean, peak and population
  SD), end-of-epoch model, backbone and classifier norms, and the actual
  relative parameter change on the first update of each epoch. Nonfinite
  losses, gradients or parameters stop the run. Check `failure.json` for
  the epoch and update. The previous good checkpoint is preserved.
- `sampling_groups.csv` summarizes epoch and cumulative draws per class.
  `history.json` retains the individual class arrays. Exposure and coverage
  divide draws and unique images by fit class size. Repetition rate divides
  repeat draws by all draws. ESS equals squared total draws divided by the
  sum of squared per-image counts. Normalized ESS divides by class size.
  No draws means zero exposure and coverage, with undefined repetition
  and ESS excluded from group means. Cumulative counts survive resume.
- `classifier.csv` gives final weight norms and biases by class and group.
  `classifier.json` is also saved with the fit. LA has no additional
  learned classifier, fit evaluation or training history.

Every five epochs for short validation fits and every 20 for full
validation fits, the runner scores the unaugmented original fitting images
once. `stability.csv` includes fit scores and fit minus held-out gaps in
percentage points. Folds measure gaps once at completion. Full-pool fits
skip them. Large gaps warrant investigation, especially alongside high
repetition. Small validation counts can also produce unstable gaps.

Inline norm and sampling checks count toward training time. The additional
evaluation is timed separately in `fit_evaluation_seconds`. No gradient
clipping or performance-based stopping is applied. Older reports remain
readable. Start a fresh fit for diagnostics if the checkpoint predates
the sampling counters.

Use a new report path to request plots from saved records. For example:

```bash
python -m pipeline.evaluation.report outputs/shared/reports outputs/debug-01 \
  --dataset cifar100 --budget short --split validation \
  --candidate bs --baselines ce ros wce la --plots gradients gaps sampling
```

Other selections include `loss`, `scores`, `classifier` and `confusion`
(full heatmaps). Use `--figures` for all plots. New diagnostic curves
use PNG only. Legacy plots retain PNG and PDF.

To investigate feature quality separately, use a completed fixed-split
validation fit and the matching prepared folder. This extra inference
reads the original fit and validation images only.

```bash
python -m pipeline.evaluation.representation \
  outputs/shared/fits/cifar100/short/ce/seed0/validation/final.pt \
  data/prepared/cifar100_if0.01 outputs/ce-probe.json --device cuda
```

Keep the adjacent `config.json`. The probe reports feature norms, linear
scores and cosine nearest-class-mean scores outside the official results.
It averages normalized fit features per class and normalizes the prototypes
before comparison. Zero or nonfinite norms stop the probe.

## Historical CIFAR-100 training

| Method | What it does | Status |
|---|---|---|
| Baseline | Ordinary cross-entropy training | Implemented |
| Uniform fine-tuning | Continues a saved baseline classifier with equal example weights | Implemented |
| OT reweighting | Learns how much each real example contributes | Implemented |
| OT synthesis | Creates extra features for underrepresented classes | Implemented |

### Full-pool baseline

Use the following commands for a standalone baseline. Skip them for Stage C.

Use Python 3.11+ and run these commands from the repository root.

**1. Install**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

**2. Prepare the training data**

```bash
python -m pipeline.data --download
```

**3. Train the baseline**

```bash
python -m pipeline.train \
  --config configs/baseline/baseline.json \
  --output-dir outputs/baseline_seed0 \
  --device cuda
```

**4. Evaluate**

```bash
python -m pipeline.evaluate \
  --checkpoint outputs/baseline_seed0/final.pt \
  --output outputs/baseline_seed0/metrics.json \
  --device cuda
```

- **No GPU?** Replace `--device cuda` with `--device cpu`.
- **Change training settings:** edit [configs/baseline/baseline.json](configs/baseline/baseline.json).
- **Train OT reweighting** with `configs/reweighting/reweighting.json`.
- **Compare fine-tuning methods** with `configs/reweighting/uniform_finetuning.json` and
  `configs/reweighting/ot_finetuning.json`. Both load `outputs/baseline_seed0/final.pt`.
- **Outputs:** configuration, training history, final checkpoint, and metrics.
- **Another training run:** choose a new output folder to avoid overwriting results.

Evaluation reports overall accuracy, balanced accuracy, and per-class and
Head/Medium/Tail recall.

### Extract features for OT synthesis

After baseline pretraining, freeze the backbone and cache the retained training
features using deterministic preprocessing:

```bash
python -m pipeline.extract_features \
  --checkpoint outputs/baseline_seed0/final.pt \
  --train-data data/prepared/train.npz \
  --output outputs/baseline_seed0/train_features.pt \
  --device cuda
```

The cache contains raw features `(10847, 64)`, aligned labels, real class counts,
data settings, the synthesis coordinate scale, and input file SHA-256 hashes.
Load it with `torch.load(path, map_location="cpu", weights_only=True)`.
Extraction does not modify the pretrained checkpoint or use test images.
Existing caches are not overwritten. Loading the checkpoint in a new process
requires freezing the backbone again before any further classifier training.

Generate synthetic features, continue classifier training, and evaluate:

```bash
python -m pipeline.methods.synthesis --config configs/synthesis/synthesis_matched_seed0.json --device cuda
python -m pipeline.train_classifier --config configs/synthesis/classifier_synthesis_matched_seed0.json --device cuda
python -m pipeline.evaluate --checkpoint outputs/classifier_synthesis_matched_seed0/final.pt --output outputs/classifier_synthesis_matched_seed0/metrics.json --device cuda
```

Both OT paths can start from the baseline above. For earlier experiments,
see [historical recipes](results/README.md#interpretation-and-provenance).

## Project structure

See the [architecture map](docs/ARCHITECTURE.md) for training paths, experiment
runners, shared code and recovery. The [research handoff](docs/HANDOFF.md)
identifies the next design decision and the working state.

Existing CLI commands using `configs/<name>.json` still work from the repository
root. Use the grouped paths for new commands. The original classifier paths
are symlinks so the classifier source hash remains valid for resume.

## Results

See the [historical results](results/README.md) and the
[paused OT study](docs/PLAN.md#previous-experiments).

## References

- [CIFAR-100 dataset](https://cave.cs.toronto.edu/kriz/cifar.html).
- He et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Guo et al. [Learning to Re-weight Examples with Optimal Transport for Imbalanced Classification](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a39a9aceda771cded859ae7560530e09-Abstract-Conference.html). NeurIPS 2022.
- Yan et al. [Oversampling for Imbalanced Data via Optimal Transport](https://tanmingkui.github.io/files/publications/Oversampling.pdf). AAAI 2019.
