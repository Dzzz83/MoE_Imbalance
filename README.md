# Shared CIFAR-100-LT pipeline

## Project overview

Compare training methods for imbalanced image classification using the same
**data, ResNet-32 model, and evaluation**.

| Method | What it does | Status |
|---|---|---|
| Baseline | Ordinary cross-entropy training | Implemented |
| Uniform fine-tuning | Continues a saved baseline classifier with equal example weights | Implemented |
| OT reweighting | Learns how much each real example contributes | Implemented |
| OT synthesis | Creates extra features for underrepresented classes | Implemented |

CIFAR-100 preparation retains **10,847 training images** at imbalance factor
**0.01**. Full-pool runs can use all of them. The development ablation holds
out examples from this pool for validation. The original **10,000 test images**
are reserved for final evaluation and never enter training.

### Current work

Start with the [project roadmap](docs/PLAN.md) and its current checkpoint.
The [previous Stage C instructions](docs/OT_ABLATION.md#implemented-stage-c-commands-and-kaggle-delivery)
remain available for reproducing the earlier OT study.

Development now uses `master`. Archived branch tips are available as
`archive/2026-12-26/<original-branch-name>` tags. For example, fetch the
original development results with
`git fetch origin refs/tags/archive/2026-12-26/ablation-study-results`.
The [results guide](results/README.md) describes the historical comparisons.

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
identifies the next experiment and its prerequisites.

Existing CLI commands using `configs/<name>.json` still work from the repository
root. Use the grouped paths for new commands. The original classifier paths
are symlinks so the classifier source hash remains valid for resume.

Run `python -m pytest` for the full suite or `python -m pytest tests/experiments`
for the study checks. Neither requires a dataset download.

## Results

See the [historical results](results/README.md) and the
[current ablation status](docs/HANDOFF.md).

## References

- [CIFAR-100 dataset](https://cave.cs.toronto.edu/kriz/cifar.html).
- He et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Guo et al. [Learning to Re-weight Examples with Optimal Transport for Imbalanced Classification](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a39a9aceda771cded859ae7560530e09-Abstract-Conference.html). NeurIPS 2022.
- Yan et al. [Oversampling for Imbalanced Data via Optimal Transport](https://tanmingkui.github.io/files/publications/Oversampling.pdf). AAAI 2019.
