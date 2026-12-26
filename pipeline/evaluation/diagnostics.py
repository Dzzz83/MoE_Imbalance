"""Summaries from saved fit and prediction records. No inference required."""

import numpy as np

from pipeline.evaluation.metrics import GROUPS, class_groups, group_means
from pipeline.evaluation.runs import write_csv

STABILITY = ("gradient_mean", "gradient_max", "gradient_std", "sampled_update", "sampled_lr",
             "relative_update", "model_norm", "backbone_norm", "fc_norm", "fit_evaluation_seconds")


def group_confusion(matrix, counts):
    """Give each true class equal weight, including within-group mistakes."""
    groups = class_groups(counts)
    matrix = np.asarray(matrix)
    support = matrix.sum(axis=1, keepdims=True)
    if not support.all():
        raise ValueError("Group confusion requires every true class")
    fractions = matrix / support
    collapsed = np.stack([fractions[:, groups == g].sum(axis=1) for g in GROUPS], axis=1)
    return np.stack([collapsed[groups == g].mean(axis=0) for g in GROUPS])


def prediction_rows(study):
    for (method, seed, part), result in study.results.items():
        if part != study.split:
            continue
        metrics = result.metrics
        matrix = group_confusion(metrics["confusion"], study.counts)
        for group, values in zip(GROUPS, matrix):
            missing = sum(c["never_predicted"] for c in metrics["per_class"] if c["group"] == group)
            yield dict(method=method, seed=seed, partition=part, actual=group,
                       never_predicted=missing, **dict(zip(GROUPS, values)))


def fit_tables(study, folder):
    groups = class_groups(study.counts)
    classifier, sampling, stability = [], [], []
    metrics = ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall")
    for (method, seed, part), rows in study.histories.items():
        identity = dict(method=method, seed=seed, partition=part)
        for row in rows:
            if "gradient_mean" not in row:
                continue
            point = dict(**identity, epoch=row["epoch"])
            values = {key: row.get(key) for key in STABILITY}
            for key in metrics:
                values["fit_" + key] = row.get("fit_scores", {}).get(key)
                values[key + "_gap_pp"] = row.get("gap_pp", {}).get(key)
            stability.append(dict(**point, **values))
            for window in ("sampling", "cumulative_sampling"):
                for group, stats in row[window + "_groups"].items():
                    sampling.append(dict(**point, window=window, group=group, **stats))
        params = study.classifiers.get((method, seed, part))
        if params:
            for i, group in enumerate(groups):
                classifier.append(dict(**identity, group=group, class_index=i,
                                       **{name: v[i] for name, v in params.items()}))
            for group, stats in group_means(params, study.counts).items():
                classifier.append(dict(**identity, group=group, class_index="mean", **stats))
    write_csv(folder / "classifier.csv", classifier)
    write_csv(folder / "sampling_groups.csv", sampling)
    write_csv(folder / "stability.csv", stability)


def average(values, fmt):
    available = [v for v in values if v is not None]
    return format(np.mean(available), fmt) if available else "—"


def training_summary(study, text):
    """Summarize fit-level measurements separately from pooled prediction scores."""
    by_method = {}
    for (method, seed, part), history in study.histories.items():
        if (method, seed, part) not in study.results or "gradient_max" not in history[-1]:
            continue
        by_method.setdefault(method, []).append(history)
    if not by_method:
        return
    text += ["", "## Training health", "",
             "Peak gradient across completed fits. Other columns average final measurements per fit.",
             "", "| Method | Fits | Peak gradient | Head coverage | Tail normalized ESS | Tail gap (pp) |",
             "|---|---:|---:|---:|---:|---:|"]
    for method, histories in sorted(by_method.items()):
        peak = max(r["gradient_max"] for h in histories for r in h)
        last = [h[-1] for h in histories]
        coverage = average([r["sampling_groups"]["head"]["coverage"] for r in last], ".1%")
        ess = average([r["sampling_groups"]["tail"]["normalized_ess"] for r in last], ".1%")
        gap = average([r.get("gap_pp", {}).get("tail_recall") for r in last], "+.2f")
        text.append(f"| {method} | {len(last)} | {peak:.3g} | {coverage} | {ess} | {gap} |")


def summarize(study, folder, text):
    fit_tables(study, folder)
    training_summary(study, text)
    rows = list(prediction_rows(study))
    write_csv(folder / "group_confusion.csv", rows)
    if not rows:
        return
    text += ["", "## Prediction diagnostics", "",
             "Means over available seeds per method. Rows are true groups. "
             "The diagonal includes errors within the group. Never predicted is a mean count.",
             "", "| Method | Seeds | Tail precision | Tail recall | Actual | Head | Medium | Tail | Never predicted |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for method in sorted({row["method"] for row in rows}):
        scores = [r.metrics for (m, _, p), r in study.results.items() if m == method and p == study.split]
        precision = np.mean([m["tail_precision"] for m in scores])
        recall = np.mean([m["tail_recall"] for m in scores])
        for group in GROUPS:
            subset = [r for r in rows if r["method"] == method and r["actual"] == group]
            cells = " | ".join(f"{np.mean([r[g] for r in subset]):.1%}" for g in GROUPS)
            missing = np.mean([r["never_predicted"] for r in subset])
            label = f"{method} | {len(scores)} | {precision:.1%} | {recall:.1%}" if group == "head" else " | | | "
            text.append(f"| {label} | {group} | {cells} | {missing:.1f} |")
