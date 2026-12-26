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

### Current experiment

Start with the [research handoff](docs/HANDOFF.md) and
[Stage C Kaggle instructions](docs/PLAN.md#implemented-stage-c-commands-and-kaggle-delivery).
Feature-space SMOTE (C2) is complete. Image fine-tuning (C1) is next.
Both use pinned baselines with a fixed development split.

Development now uses `master`. Archived branch tips are available as
`archive/2026-12-26/<original-branch-name>` tags. For example, fetch the
original development results with
`git fetch origin refs/tags/archive/2026-12-26/ablation-study-results`.
The [results guide](results/README.md) describes the historical comparisons.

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
