"""Read-only measurements for the shared training loop."""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from pipeline.data import evaluation_transform, make_dataset
from pipeline.evaluation.metrics import group_means

GAP_METRICS = ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall")


class NumericalFailure(FloatingPointError):
    def __init__(self, quantity, epoch, step):
        self.details = dict(quantity=quantity, epoch=epoch, update=step)
        super().__init__(f"Nonfinite {quantity} at epoch {epoch}, update {step}")


def checked_norm(vector, quantity, epoch, step):
    norm = torch.linalg.vector_norm(vector)
    if not torch.isfinite(norm):
        raise NumericalFailure(quantity, epoch, step)
    return norm


class Stability:
    """Measure the actual first SGD update, including momentum and weight decay."""

    def __init__(self, model, epoch):
        self.parameters = list(model.parameters())
        self.epoch = epoch
        self.gradients = []
        self.stats = {}

    @torch.no_grad()
    def before_step(self, step, rate):
        gradients = parameters_to_vector(p.grad for p in self.parameters if p.grad is not None)
        norm = checked_norm(gradients, "gradient norm", self.epoch, step)
        if not self.gradients:
            self.before = parameters_to_vector(self.parameters)
            self.stats.update(sampled_update=step, sampled_lr=rate)
        self.gradients.append(norm)

    @torch.no_grad()
    def after_step(self, step):
        vector = parameters_to_vector(self.parameters)
        norm = checked_norm(vector, "parameter norm", self.epoch, step)
        if len(self.gradients) == 1:
            change = (vector - self.before).norm() / (self.before.norm() + 1e-12)
            self.stats["relative_update"] = change.item()
            del self.before
        self.norm = norm

    @torch.no_grad()
    def summary(self, model):
        gradients = torch.stack(self.gradients)
        self.stats.update(gradient_mean=gradients.mean().item(), gradient_max=gradients.max().item(),
                          gradient_std=gradients.std(unbiased=False).item(), model_norm=self.norm.item())
        for key in ("backbone", "fc"):
            module = getattr(model, key, None)
            if module is not None:
                self.stats[key + "_norm"] = parameters_to_vector(module.parameters()).norm().item()
        return self.stats


@torch.no_grad()
def classifier_stats(model):
    return dict(weight_norm=model.fc.weight.norm(dim=1).tolist(), bias=model.fc.bias.tolist())


def sampling_stats(labels, frequencies, classes):
    """Use original image frequencies, including zeros for images never drawn."""
    sizes = np.bincount(labels, minlength=classes)
    draws = np.bincount(labels, weights=frequencies, minlength=classes).astype(np.int64)
    unique = np.bincount(labels[frequencies > 0], minlength=classes)
    squares = np.bincount(labels, weights=frequencies.astype(float)**2, minlength=classes)
    ess = draws.astype(float)**2 / np.maximum(squares, 1)

    def observed(values):
        return [float(v) if n else None for v, n in zip(values, draws)]

    return dict(draws=draws.tolist(), unique=unique.tolist(), repeats=(draws - unique).tolist(),
                exposure=(draws / sizes).tolist(), coverage=(unique / sizes).tolist(),
                repetition_rate=observed((draws - unique) / np.maximum(draws, 1)),
                ess=observed(ess), normalized_ess=observed(ess / sizes))


def record_sampling(row, train, source, cumulative):
    # Counters follow the fit view, even when the source indices are sparse.
    lookup = np.full(train.source_indices.max() + 1, -1, dtype=np.int64)
    lookup[train.source_indices] = np.arange(len(train))
    positions = lookup[source]
    if np.any(positions < 0):
        raise ValueError("Draw outside fitting partition")
    draws = np.bincount(positions, minlength=len(train))
    cumulative.add_(torch.from_numpy(draws))
    for key, counts in (("sampling", draws), ("cumulative_sampling", cumulative.numpy())):
        row[key] = sampling_stats(train.labels, counts, len(train.retained_counts))
        row[key + "_groups"] = group_means(row[key], train.retained_counts)


def fit_view(train):
    view = make_dataset(train, evaluation_transform(train.dataset_name))
    view.partition = "fit_evaluation"
    view.retained_counts = train.retained_counts
    return view


def measure_gap(partition, epoch, total):
    if partition == "full":
        return False
    return epoch == total or (partition == "validation" and epoch % max(1, total // 10) == 0)


def generalization(fit, held):
    return {key: 100 * (fit[key] - held[key]) for key in GAP_METRICS}
