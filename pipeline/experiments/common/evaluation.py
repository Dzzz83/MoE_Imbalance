"""Feature evaluation and paired summaries for the ablation studies."""

import numpy as np
import torch
import torch.nn.functional as functional

from pipeline.evaluate import compute_metrics


@torch.inference_mode()
def evaluate_features(model, features, labels, original_counts, device, batch_size, active_classes):
    """Use one common loss and original-count reporting groups for every condition."""
    predictions = []
    total_loss = 0.0
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for start in range(0, len(labels), batch_size):
            logits = model.fc(features[start:start + batch_size].to(device))
            targets = labels[start:start + batch_size].to(device)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite development logits")
            total_loss += functional.cross_entropy(logits, targets, reduction="sum").item()
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    finally:
        for module, training in states:
            module.training = training
    metrics = compute_metrics(np.asarray(predictions), labels.numpy(), np.asarray(original_counts))
    metrics["development_support"] = metrics.pop("test_support")
    metrics["cross_entropy"] = total_loss / len(labels)
    recalls = metrics["per_class_recall"]
    for name, members in (
        ("ot_active", active_classes),
        ("fallback", [c for c in range(100) if c not in active_classes]),
    ):
        values = [recalls[c] for c in members]
        metrics[f"{name}_class_count"] = len(members)
        metrics[f"{name}_recall"] = float(np.mean(values)) if values and None not in values else None
    return metrics


def summarize_results(records, reference_condition="class_balanced"):
    """Average shuffles within training seed before calculating paired effects."""
    metric_names = ("balanced_accuracy", "accuracy", "head_recall", "medium_recall", "tail_recall")
    by_condition = {}
    for row in records:
        by_condition.setdefault(row["condition"], {}).setdefault(row["seed"], []).append(row["metrics"])
    references = by_condition[reference_condition]
    summary = {}
    for condition, seeds in by_condition.items():
        summary[condition] = {}
        for metric in metric_names:
            means, differences, per_seed = [], [], []
            for seed, metrics in sorted(seeds.items()):
                values = [m[metric] for m in metrics]
                reference_values = [m[metric] for m in references[seed]]
                if None in reference_values or None in values:
                    per_seed.append({"seed": seed, "mean": None, "paired_difference": None})
                    continue
                mean = float(np.mean(values))
                means.append(mean)
                difference = mean - float(np.mean(reference_values))
                differences.append(difference)
                per_seed.append({
                    "seed": seed, "mean": mean, "paired_difference": difference,
                    "shuffle_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "individual_values": values,
                })
            complete = len(means) == len(seeds)
            summary[condition][metric] = {
                "mean": float(np.mean(means)) if complete else None,
                "sample_sd": float(np.std(means, ddof=1)) if complete and len(means) > 1 else None,
                "paired_difference_mean": float(np.mean(differences)) if complete else None,
                "paired_difference_sd": float(np.std(differences, ddof=1)) if complete and len(means) > 1 else None,
                "training_seed_count": len(seeds), "per_seed": per_seed,
            }
    return summary
