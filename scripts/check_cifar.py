"""Check prepared CIFAR development data and short CPU updates without writing fits."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

from pipeline import prepare
from pipeline.data import NORMALIZATION, select_long_tail
from pipeline.evaluation.adjust import adjust_logits
from pipeline.evaluation.metrics import compute_metrics, predict
from pipeline.model import create_experiment_model
from pipeline.training import baselines, epochs, recovery


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_data(root, name):
    k = prepare.CLASSES[name]
    train, held = prepare.load_train_validation(root / "prepared" / f"{name}_if0.01", name)
    source = datasets.CIFAR10 if k == 10 else datasets.CIFAR100
    original = source(str(root / "raw" / name), train=True, download=False)
    labels = np.asarray(original.targets)
    retained = select_long_tail(labels, 0.01, 42, num_classes=k)
    ids = np.concatenate([train.source_indices, held.source_indices])
    np.testing.assert_array_equal(np.sort(ids), np.sort(retained))
    counts = np.floor((50000 // k) * 0.01 ** (np.arange(k) / (k - 1))).astype(int)
    np.testing.assert_array_equal(train.retained_counts, counts)
    np.testing.assert_array_equal(np.bincount(held.labels), np.maximum(1, counts // 5))
    for view in (train, held):
        np.testing.assert_array_equal(view.labels, labels[view.source_indices])
        np.testing.assert_array_equal(view.images, original.data[view.source_indices])

    crop, flip, tensor, normalize = train.transform.transforms
    require(isinstance(crop, transforms.RandomCrop) and crop.padding == 4 and crop.size == (32, 32)
            and isinstance(flip, transforms.RandomHorizontalFlip) and flip.p == 0.5
            and isinstance(tensor, transforms.ToTensor) and isinstance(normalize, transforms.Normalize)
            and (normalize.mean, normalize.std) == NORMALIZATION[name], "Unexpected training transform")
    mean, std = NORMALIZATION[name]
    expected = (held.images[0] / 255.0 - mean) / std
    np.testing.assert_allclose(held[0][0].numpy(), expected.transpose(2, 0, 1), atol=1e-6)
    require(torch.equal(held[0][0], held[0][0]), "Evaluation transform is random")
    return train, held


def check_metrics(logits, held):
    scores = compute_metrics(logits, held.labels, held.retained_counts)
    correct = logits.argmax(1) == held.labels
    k = len(held.retained_counts)
    recall = np.array([correct[held.labels == c].mean() for c in range(k)])
    # CIFAR-LT classes were retained in decreasing frequency order.
    np.testing.assert_allclose([scores["balanced_accuracy"], scores["tail_recall"]],
                               [recall.mean(), recall[-(k // 3):].mean()])


def check_loss(method, loss_fn, logits, targets, counts):
    freq = torch.tensor(counts, dtype=torch.float64)
    probability = logits.double().softmax(1)
    if method in ("bs", "bs125", "reverse"):
        # Reverse starts from BS before the first training epoch.
        probability *= freq.pow(1.25 if method == "bs125" else 1)
        probability /= probability.sum(1, keepdim=True)
    losses = -probability[torch.arange(len(targets)), targets].log()
    weights = 1 / freq[targets] if method == "wce" else torch.ones_like(losses)
    expected = (losses * weights).sum() / weights.sum()
    actual = (loss_fn or torch.nn.functional.cross_entropy)(logits, targets)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-6)


def check_training(train, held):
    name = train.dataset_name
    counts = np.bincount(train.labels)
    initial = create_experiment_model(name, 0).state_dict()
    updates = math.ceil(len(train) / epochs.BATCH_SIZE)
    total = updates * 50
    peak = min(math.ceil(total / 20), 5 * updates)
    require(epochs.learning_rate(peak, updates, total) == 0.1
            and epochs.learning_rate(total, updates, total) == 0, "Unexpected schedule")
    for method in baselines.METHODS:
        model = create_experiment_model(name, 0)
        torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
        streams = recovery.make_streams(0)
        sampler, loss_fn = baselines.prepare(method, train.labels, counts,
                                             streams["sampling"], "cpu")
        if method == "ros":
            require(sampler.replacement and len(sampler) == len(train), "Wrong ROS budget")
            mass = np.bincount(train.labels, weights=sampler.weights.numpy())
            np.testing.assert_allclose(mass, np.ones(len(counts)))
        else:
            require(sampler is None, "Unexpected resampling")
            order = list(torch.utils.data.RandomSampler(train, generator=recovery.make_streams(0)["sampling"]))
            np.testing.assert_array_equal(sorted(order), np.arange(len(train)))

        images, targets, _ = next(epochs.batches(train, 0, streams, sampler))
        with torch.no_grad():
            model.eval()
            logits = model(images)
            require(logits.shape == (len(images), len(counts)), "Unexpected model output")
            check_loss(method, loss_fn, logits, targets, counts)
        # Discard any state accumulated by the arithmetic check.
        _, loss_fn = baselines.prepare(method, train.labels, counts, streams["sampling"], "cpu")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005)
        steps = min(3, updates)
        config = dict(classes=len(counts), updates_per_epoch=steps, epochs=50)
        row = epochs.train_epoch(model, optimizer, epochs.batches(train, 0, recovery.make_streams(0), sampler),
                                 torch.device("cpu"), 1, config, loss_fn)
        require(row["optimizer_updates"] == steps and math.isfinite(row["loss"])
                and row["learning_rate"] == epochs.learning_rate(steps, steps, steps * 50)
                and not torch.equal(model.fc.weight, initial["fc.weight"]), "No valid SGD update")
        if method == "ce":
            logits = predict(model, held)
            adjusted = adjust_logits(logits, counts)
            np.testing.assert_allclose(adjusted, logits + np.log(counts.sum() / counts), atol=1e-7)
            check_metrics(logits, held)
            check_metrics(adjusted, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=prepare.CLASSES)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    failed = False
    for name in [args.dataset] if args.dataset else prepare.CLASSES:
        try:
            train, held = check_data(args.root, name)
            check_training(train, held)
            print(f"PASS {name} fit={len(train)} validation={len(held)} CE ROS WCE BS LA BS125 REVERSE")
        except (AssertionError, ValueError, RuntimeError, OSError) as exc:
            failed = True
            print(f"FAIL {name} {str(exc).strip()[:300]}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
