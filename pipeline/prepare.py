"""Prepare and verify the three CIFAR splits for the shared benchmark."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torchvision import datasets

from pipeline.ablation_data import split_positions
from pipeline.data import (
    CLASSES, NORMALIZATION, TrainingData, evaluation_transform, make_dataset,
    retention_counts, select_long_tail, training_transform,
)
from pipeline.data_figures import save_figures
from pipeline.runtime import file_sha256, write_json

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


def retained_identity(folder, name):
    """Verify protocol metadata for test-only evaluation without fitting images."""
    metadata = _read_metadata(folder, name)
    hashes = {key: metadata["sha256"][key] for key in ("train", "validation")}
    return metadata["sizes"]["retained"], hashes


def fold_membership(labels, classes):
    """Assign source-ordered retained rows, rotating extras to balance fold sizes."""
    rng = np.random.default_rng(SPLIT_SEED)
    folds = np.empty(len(labels), dtype=np.int64)
    offset = 0
    for c in range(classes):
        rows = rng.permutation(np.flatnonzero(labels == c))
        if len(rows) < 5:
            raise ValueError("Five folds require five examples per class")
        folds[rows] = (np.arange(len(rows)) + offset) % 5
        offset += len(rows)
    if offset != len(labels):
        raise ValueError("Unexpected class in retained population")
    return folds


def _view(data, indices, metadata, partition):
    name = metadata["dataset"]
    transform = training_transform(name) if partition == "train" else evaluation_transform(name)
    view = make_dataset(data, transform)
    view.source_indices = indices
    view.retained_counts = np.asarray(metadata["class_counts"]["retained"])
    view.dataset_name = name
    view.partition = partition
    view.source_hashes = {k: metadata["sha256"][k] for k in ("train", "validation")}
    if partition == "test":
        view.source_hashes["test"] = metadata["sha256"]["test"]
    return view


def load_retained(folder, name):
    """Reassemble both development partitions in source order for final fitting."""
    train, validation = load_train_validation(folder, name)
    metadata = _read_metadata(folder, name)
    indices = np.concatenate((train.source_indices, validation.source_indices))
    order = indices.argsort()
    indices = indices[order]
    labels = np.concatenate((train.labels, validation.labels))[order]
    images = np.concatenate((train.images, validation.images))[order]
    data = TrainingData(images, labels, np.bincount(labels), {})
    return _view(data, indices, metadata, "train")


def load_fold(folder, name, fold):
    """Read one of five complementary splits without accessing the test partition."""
    if type(fold) is not int or not 0 <= fold < 5:
        raise ValueError("fold must be an integer from 0 to 4")
    folder = Path(folder)
    retained = load_retained(folder, name)
    images, labels = retained.images, retained.labels
    indices = retained.source_indices
    metadata = _read_metadata(folder, name)
    folds = fold_membership(labels, CLASSES[name])
    path = folder / "folds.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not (np.array_equal(saved["source_indices"], indices)
                    and np.array_equal(saved["folds"], folds)):
                raise ValueError("Saved folds do not match retained data")
    else:
        # Allow reuse of datasets prepared before fold support.
        with path.open("xb") as stream:
            np.savez(stream, source_indices=indices, folds=folds)

    def subset(mask, partition):
        data = TrainingData(images[mask], labels[mask], np.bincount(labels[mask]), {})
        return _view(data, indices[mask], metadata, partition)

    return subset(folds != fold, "train"), subset(folds == fold, f"fold{fold}")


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
    return (_view(train, train_ids, metadata, "train"),
            _view(validation, val_ids, metadata, "validation"))


def load_test(folder, name):
    folder = Path(folder)
    metadata = _read_metadata(folder, name)
    data, indices = _read_split(folder, metadata, "test")
    return _view(data, indices, metadata, "test")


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
        np.savez(folder / "folds.npz", source_indices=retained,
                 folds=fold_membership(labels[retained], CLASSES[name]))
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
