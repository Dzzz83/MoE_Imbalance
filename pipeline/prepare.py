"""Prepare and verify the three CIFAR splits for the shared benchmark."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torchvision import datasets

from pipeline.ablation_data import split_positions
from pipeline.data import (
    NORMALIZATION, TrainingData, evaluation_transform, make_dataset,
    retention_counts, select_long_tail, training_transform,
)
from pipeline.data_figures import save_figures
from pipeline.runtime import file_sha256, write_json

CLASSES = {"cifar10": 10, "cifar100": 100}
FACTOR = 0.01
DATA_SEED = 42
SPLIT_SEED = 42


def _metadata(name):
    classes = CLASSES[name]
    retained = retention_counts(classes, FACTOR)
    validation = np.maximum(1, retained // 5)
    counts = {
        "original": [50_000 // classes] * classes,
        "retained": retained.tolist(),
        "train": (retained - validation).tolist(),
        "validation": validation.tolist(),
        "test": [10_000 // classes] * classes,
    }
    mean, std = NORMALIZATION[name]
    return {
        "dataset": name, "num_classes": classes, "imbalance_factor": FACTOR,
        "data_seed": DATA_SEED, "split_seed": SPLIT_SEED,
        "mean": list(mean), "std": list(std),
        "class_counts": counts, "sizes": {key: sum(values) for key, values in counts.items()},
    }


def _validate_arrays(images, labels, counts, split):
    size = sum(counts)
    if images.shape != (size, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError(f"Invalid {split} images")
    if labels.shape != (size,) or labels.dtype != np.int64:
        raise ValueError(f"Invalid {split} label shape or dtype")
    if np.any((labels < 0) | (labels >= len(counts))):
        raise ValueError(f"Invalid {split} label range")
    if not np.array_equal(np.bincount(labels), counts):
        raise ValueError(f"Unexpected {split} class counts")


def _read_split(folder, metadata, split):
    path = folder / f"{split}.npz"
    if file_sha256(path) != metadata["sha256"][split]:
        raise ValueError(f"Checksum mismatch for {split}")
    with np.load(path, allow_pickle=False) as archive:
        images, labels = archive["images"], archive["labels"]
        indices = archive["source_indices"]
    counts = metadata["class_counts"][split]
    _validate_arrays(images, labels, counts, split)
    if indices.dtype != np.int64 or indices.shape != labels.shape:
        raise ValueError(f"Invalid {split} indices")
    if split == "test":
        if not np.array_equal(indices, np.arange(10_000)):
            raise ValueError("Test order changed")
    elif indices[0] < 0 or indices[-1] >= 50_000 or np.any(np.diff(indices) <= 0):
        raise ValueError(f"Invalid {split} source order or range")
    settings = {key: metadata[key] for key in ("dataset", "imbalance_factor", "data_seed", "split_seed")}
    return TrainingData(images, labels, np.asarray(counts), settings), indices


def _read_metadata(folder, name):
    metadata = json.loads((folder / "metadata.json").read_text())
    if any(metadata.get(k) != v for k, v in _metadata(name).items()):
        raise ValueError(f"Metadata does not match the {name} protocol")
    return metadata


def load_train_validation(folder, name):
    """Validate both partitions without opening the official test file."""
    folder = Path(folder)
    metadata = _read_metadata(folder, name)
    train, train_ids = _read_split(folder, metadata, "train")
    validation, val_ids = _read_split(folder, metadata, "validation")
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Training and validation indices overlap")
    # Reconstruct retained order so even a count-preserving split change is detected.
    indices = np.concatenate((train_ids, val_ids))
    order = indices.argsort()
    labels = np.concatenate((train.labels, validation.labels))[order]
    _, expected = split_positions(labels, SPLIT_SEED, num_classes=CLASSES[name])
    if not np.array_equal(indices[order[expected]], val_ids):
        raise ValueError("Validation indices do not match the split seed")
    return (make_dataset(train, training_transform(name)),
            make_dataset(validation, evaluation_transform(name)))


def load_test(folder, name):
    folder = Path(folder)
    data, _ = _read_split(folder, _read_metadata(folder, name), "test")
    return make_dataset(data, evaluation_transform(name))


def prepare(name, root, download=False):
    root = Path(root)
    output = root / "prepared" / f"{name}_if{FACTOR}"
    if output.exists():
        raise FileExistsError(f"Prepared directory already exists: {output}")
    metadata = _metadata(name)
    counts = metadata["class_counts"]
    source = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    raw = str(root / "raw" / name)
    original = source(raw, train=True, download=download)
    labels = np.asarray(original.targets, dtype=np.int64)
    _validate_arrays(original.data, labels, counts["original"], "original")
    retained = select_long_tail(labels, FACTOR, DATA_SEED, num_classes=CLASSES[name])
    train, validation = split_positions(labels[retained], SPLIT_SEED, num_classes=CLASSES[name])
    test = source(raw, train=False, download=download)
    test_labels = np.asarray(test.targets, dtype=np.int64)
    _validate_arrays(test.data, test_labels, counts["test"], "test")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        hashes = {}
        for split, images, targets, indices in (
            ("train", original.data, labels, retained[train]),
            ("validation", original.data, labels, retained[validation]),
            ("test", test.data, test_labels, np.arange(10_000, dtype=np.int64)),
        ):
            path = folder / f"{split}.npz"
            np.savez_compressed(path, images=images[indices], labels=targets[indices],
                                source_indices=indices)
            hashes[split] = file_sha256(path)
        write_json(folder / "metadata.json", {**metadata, "sha256": hashes})
        training, _ = load_train_validation(folder, name)
        load_test(folder, name)
        save_figures(folder, training, metadata)
        folder.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CLASSES)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    try:
        print(prepare(args.dataset, args.root, args.download))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
