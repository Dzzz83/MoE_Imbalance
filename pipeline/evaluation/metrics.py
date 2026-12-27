"""Class-balanced scores from one aligned set of logits."""

import numpy as np
import torch
from torch.utils.data import DataLoader

PRIMARY = ("balanced_accuracy", "tail_recall")
SCORES = (*PRIMARY, "accuracy", "head_recall", "medium_recall", "macro_f1",
          "tail_precision", "top5_accuracy", "cross_entropy")


def class_groups(counts):
    counts = np.asarray(counts)
    if (counts.ndim != 1 or counts.size not in (10, 100)
            or counts.dtype.kind not in "iu" or np.any(counts <= 0)):
        raise ValueError("Expected 10 or 100 positive retained counts")
    order = np.argsort(-counts.astype(np.int64), kind="stable")
    third = counts.size // 3
    groups = np.full(counts.size, "medium")
    groups[order[:third]] = "head"
    groups[order[-third:]] = "tail"
    return groups


def compute_metrics(logits, labels, counts):
    groups = class_groups(counts)
    k = len(groups)
    labels = np.asarray(labels)
    logits = np.asarray(logits)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= k)):
        raise ValueError("Expected nonempty integer class labels in range")
    if (logits.shape != (len(labels), k) or logits.dtype.kind not in "fiu"
            or not np.isfinite(logits).all()):
        raise ValueError("Expected finite logits aligned with labels and class count")
    logits = logits.astype(np.float64)
    rank = np.argsort(-logits, axis=1, kind="stable")
    matrix = np.zeros((k, k), dtype=np.int64)
    np.add.at(matrix, (labels, rank[:, 0]), 1)
    support, predicted = matrix.sum(1), matrix.sum(0)
    correct = matrix.diagonal()
    recall = correct / np.maximum(support, 1)
    precision = correct / np.maximum(predicted, 1)
    f1 = 2 * correct / np.maximum(support + predicted, 1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(labels)), labels]

    def macro(values, mask):
        return float(values[mask].mean()) if support[mask].all() else None

    rows = [
        dict(class_index=i, group=str(groups[i]), retained=int(counts[i]),
             support=int(support[i]), predicted=int(predicted[i]),
             precision=float(precision[i]) if support[i] or predicted[i] else None,
             recall=float(recall[i]) if support[i] else None,
             f1=float(f1[i]) if support[i] else None,
             never_predicted=bool(predicted[i] == 0))
        for i in range(k)
    ]
    return {
        "complete": bool(support.all()),
        "accuracy": float(correct.sum() / len(labels)),
        "balanced_accuracy": macro(recall, slice(None)),
        "head_recall": macro(recall, groups == "head"),
        "medium_recall": macro(recall, groups == "medium"),
        "tail_recall": macro(recall, groups == "tail"),
        "tail_precision": macro(precision, groups == "tail"),
        "macro_f1": macro(f1, slice(None)),
        "top5_accuracy": float((rank[:, :5] == labels[:, None]).any(1).mean()),
        "cross_entropy": float(losses.mean()),
        "confusion": matrix.tolist(), "per_class": rows,
    }


@torch.inference_mode()
def predict(model, dataset, device="cpu", batch_size=256):
    if dataset.partition == "train":
        raise ValueError("Use a deterministic evaluation partition")
    modes = [(module, module.training) for module in model.modules()]
    outputs = []
    try:
        model.eval()
        offset = 0
        for images, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            logits = model(images.to(device))
            if logits.shape != (len(labels), len(dataset.retained_counts)):
                raise ValueError("Invalid model logits")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite evaluation logits")
            if not np.array_equal(labels.numpy(), dataset.labels[offset:offset + len(labels)]):
                raise ValueError("Evaluation label order changed")
            outputs.append(logits.cpu().numpy())
            offset += len(labels)
    finally:
        for module, mode in modes:
            module.training = mode
    if not outputs or offset != len(dataset.labels):
        raise ValueError("Incomplete evaluation loader")
    return np.concatenate(outputs)


GROUPS = ("head", "medium", "tail")


def group_means(values, retained):
    groups = class_groups(retained)
    result = {}
    for group in GROUPS:
        result[group] = {}
        for name, array in values.items():
            valid = [v for v, g in zip(array, groups, strict=True) if g == group and v is not None]
            result[group][name] = float(np.mean(valid)) if valid else None
    return result
