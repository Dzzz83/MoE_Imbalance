"""Redistribute Balanced Softmax margins using the previous training epoch."""

import torch
from torch.nn.functional import cross_entropy


def rival_probabilities(logits, targets):
    """Condition on a wrong class, even for nearly memorized training images."""
    rivals = logits.detach().scatter(1, targets[:, None], -torch.inf)
    return rivals.softmax(dim=1)


def reverse_margin(log_counts, probabilities, strength=0.5):
    """Rows are targets. Column j uses evidence from images labelled j."""
    gaps = (log_counts[None, :] - log_counts[:, None]).clamp_min(0)
    eligible = gaps > 0
    reverse = probabilities.T
    mean = (reverse * eligible).sum(1, keepdim=True) / eligible.sum(1, keepdim=True).clamp_min(1)
    affinity = reverse / (reverse + mean).clamp_min(torch.finfo(reverse.dtype).tiny)

    # Center by log gap so every target keeps its total BS margin.
    total = gaps.sum(1, keepdim=True)
    center = (gaps * affinity).sum(1, keepdim=True) / total.masked_fill(total == 0, 1)
    return strength * gaps * (affinity - center)


class ReverseSoftmax:
    def __init__(self, counts):
        self.counts = counts
        self.log_counts = counts.log()
        self.sums = counts.new_zeros(len(counts), len(counts))
        self.margin = torch.zeros_like(self.sums)

    def __call__(self, logits, targets):
        # Natural sampling visits each fitting image once per epoch.
        self.sums.index_add_(0, targets, rival_probabilities(logits, targets))
        return cross_entropy(logits + self.log_counts + self.margin[targets], targets)

    def finish_epoch(self):
        self.margin = reverse_margin(self.log_counts, self.sums / self.counts[:, None])
        self.sums.zero_()

    def restore(self, margin):
        if (not isinstance(margin, torch.Tensor) or margin.shape != self.margin.shape
                or margin.dtype != self.margin.dtype or not torch.isfinite(margin).all()):
            raise ValueError("Invalid reverse margin")
        self.margin = margin.to(self.counts.device)
