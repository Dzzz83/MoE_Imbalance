"""Fixed training choices for independent fits."""

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import WeightedRandomSampler

from pipeline.training.reverse import ReverseSoftmax

METHODS = ("ce", "ros", "wce", "bs", "bs125", "reverse")


def fit_counts(labels, classes):
    counts = np.bincount(labels, minlength=classes)
    if len(counts) != classes or np.any(counts == 0):
        raise ValueError("Every fitting class needs at least one image")
    return counts.tolist()


def prepare(method, labels, counts, generator, device):
    """Return an optional sampler and loss. Reuse the shared CE defaults otherwise."""
    if method == "ce":
        return None, None
    if method == "ros":
        weights = 1.0 / np.asarray(counts)[labels]
        return WeightedRandomSampler(weights, len(labels), replacement=True, generator=generator), None
    frequencies = torch.tensor(counts, device=device, dtype=torch.float32)
    if method == "wce":
        return None, torch.nn.CrossEntropyLoss(weight=frequencies.reciprocal())
    if method == "reverse":
        return None, ReverseSoftmax(frequencies)
    if method in ("bs", "bs125"):
        log_counts = frequencies.log()
        if method == "bs125":
            log_counts = 1.25 * log_counts

        def balanced_softmax(logits, targets):
            return cross_entropy(logits + log_counts, targets)

        return None, balanced_softmax
    raise ValueError(f"Unknown training method: {method}")
