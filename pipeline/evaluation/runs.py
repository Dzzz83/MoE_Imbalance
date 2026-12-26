"""Write self-contained evaluation records and reload them without a model."""

import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pipeline.evaluation.metrics import compute_metrics, predict
from pipeline.prepare import CLASSES
from pipeline.runtime import file_sha256, write_json

COSTS = ("training_seconds", "preparation_seconds", "peak_gpu_bytes",
         "trainable_parameters", "inference_seconds", "validation_seconds",
         "preparation_and_training_seconds", "optimizer_updates", "samples_processed",
         "adjustment_seconds", "fit_evaluation_seconds")
FOLDS = tuple(f"fold{i}" for i in range(5))
PARTITIONS = ("validation", "test", *FOLDS)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _validate_inputs(history, costs):
    if costs.keys() - set(COSTS):
        raise ValueError(f"Use resource keys {COSTS}")
    for value in costs.values():
        if value is not None and (type(value) not in (int, float) or not np.isfinite(value) or value < 0):
            raise ValueError("Invalid resource measurement")
    for epoch, row in enumerate(history, 1):
        if row.get("epoch") != epoch or row.get("loss") is None:
            raise ValueError("Expected consecutive one-based epochs with training loss")
        scores = ("training_accuracy", "validation_accuracy", "balanced_accuracy",
                  "head_recall", "medium_recall", "tail_recall")
        for key in ("loss", "validation_loss", *scores):
            value = row.get(key)
            if value is not None and (not np.isfinite(value) or value < 0
                                      or (key in scores and value > 1)):
                raise ValueError(f"Invalid history value for {key}")


def validate_indices(indices, labels, partition):
    limit = 10_000 if partition == "test" else 50_000
    if (indices.dtype.kind not in "iu" or indices.shape != labels.shape
            or np.any(indices < 0) or np.any(indices >= limit)
            or len(np.unique(indices)) != len(indices)):
        raise ValueError("Invalid or duplicate source indices")


def load_logits(path, dataset):
    """Realign an imported NPZ to the verified partition before scoring."""
    with np.load(path, allow_pickle=False) as saved:
        indices, labels, logits = saved["source_indices"], saved["labels"], saved["logits"]
    validate_indices(indices, labels, dataset.partition)
    if labels.dtype.kind not in "iu" or labels.ndim != 1 or logits.shape[:1] != labels.shape:
        raise ValueError("Invalid imported label or logit rows")
    source = indices.argsort()
    target = dataset.source_indices.argsort()
    if (not np.array_equal(indices[source], dataset.source_indices[target])
            or not np.array_equal(labels[source], dataset.labels[target])):
        raise ValueError("Imported indices or labels disagree with the requested split")
    return logits[source[target.argsort()]]


def verify_fit_counts(counts, retained, labels, partition):
    """The held-out rows complement the fit, except on the official test set."""
    expected = np.asarray(retained)
    if partition != "test":
        expected = expected - np.bincount(labels, minlength=len(expected))
    if (not isinstance(counts, list) or any(type(n) is not int or n <= 0 for n in counts)
            or not np.array_equal(counts, expected)):
        raise ValueError("Missing or incompatible fitting class counts")


def save_run(root, dataset, *, method, budget, seed, logits=None, model=None,
             device="cpu", batch_size=256, history=(), costs=None, failure=None,
             fit_counts=None, ce_source=None, classifier=None):
    """Save one immutable run. Supplied logits must follow dataset order."""
    name, part = dataset.dataset_name, dataset.partition
    if name not in CLASSES or part not in PARTITIONS or len(dataset.retained_counts) != CLASSES[name]:
        raise ValueError("Invalid dataset or evaluation partition")
    for key in (method, budget):
        if not key or key in (".", "..") or Path(key).name != key:
            raise ValueError("Expected a single method or budget directory name")
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid training seed")
    output = Path(root) / name / budget / method / f"seed{seed}" / part
    if output.exists():
        raise FileExistsError(output)
    if sum(x is not None for x in (model, logits, failure)) != 1:
        raise ValueError("Supply exactly one model, logits array or failure reason")
    if failure is not None and (not isinstance(failure, str) or not failure.strip()):
        raise ValueError("Supply a nonempty failure reason")
    costs = costs or {}
    _validate_inputs(history, costs)
    if model is not None:
        logits = predict(model, dataset, device, batch_size)
    counts = dataset.retained_counts
    info = dict(dataset=name, method=method, budget=budget, seed=seed, partition=part,
                retained_counts=counts.tolist(), source_hashes=dataset.source_hashes,
                failure=failure, costs={key: costs.get(key) for key in COSTS},
                score_units="fractions, cross-entropy in nats")
    if fit_counts is not None:
        verify_fit_counts(fit_counts, counts, dataset.labels, part)
        info["fit_counts"] = fit_counts
    if classifier is not None:
        info["classifier"] = classifier
    if ce_source is not None:
        info["ce_source"] = ce_source
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        write_json(folder / "history.json", history)
        if failure is None:
            labels, indices = dataset.labels, dataset.source_indices
            validate_indices(indices, labels, part)
            metrics = compute_metrics(logits, labels, counts)
            write_json(folder / "metrics.json", metrics)
            write_csv(folder / "per_class.csv", metrics["per_class"])
            path = folder / "predictions.npz"
            np.savez_compressed(path, source_indices=indices, labels=labels,
                                predictions=np.argmax(logits, 1), logits=logits)
            info["predictions_sha256"] = file_sha256(path)
        write_json(folder / "run.json", info)
        folder.rename(output)
    return output


@dataclass
class Result:
    indices: np.ndarray
    labels: np.ndarray
    logits: np.ndarray
    metrics: dict

    @classmethod
    def aligned(cls, indices, labels, logits, counts):
        order = indices.argsort()
        scores = compute_metrics(logits, labels, counts)
        return cls(indices[order], labels[order], logits[order], scores)

    @property
    def correct(self):
        return self.logits.argmax(1) == self.labels


def read_result(folder, info):
    path = folder / "predictions.npz"
    if file_sha256(path) != info["predictions_sha256"]:
        raise ValueError(f"Predictions changed in {folder}")
    with np.load(path, allow_pickle=False) as saved:
        indices, labels = saved["source_indices"], saved["labels"]
        validate_indices(indices, labels, info["partition"])
        logits = saved["logits"]
        result = Result.aligned(indices, labels, logits, info["retained_counts"])
        if not np.array_equal(logits.argmax(1), saved["predictions"]):
            raise ValueError(f"Prediction mismatch in {folder}")
    if not result.metrics["complete"]:
        raise ValueError(f"Incomplete evaluation in {folder}")
    return result
