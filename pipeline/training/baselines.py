"""Fixed training choices for the four independent baseline fits."""

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import WeightedRandomSampler

METHODS = ("ce", "ros", "wce", "bs")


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
    if method == "bs":
        log_counts = frequencies.log()

        def balanced_softmax(logits, targets):
            return cross_entropy(logits + log_counts, targets)

        return None, balanced_softmax
    raise ValueError(f"Unknown training method: {method}")
