"""Prepare the retained training pool and expose ordinary image datasets."""

from dataclasses import dataclass

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

NUM_CLASSES = 100
CLASSES = {"cifar10": 10, "cifar100": NUM_CLASSES}
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


NORMALIZATION = {
    "cifar100": (CIFAR100_MEAN, CIFAR100_STD),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


@dataclass
class TrainingData:
    images: np.ndarray
    labels: np.ndarray
    class_counts: np.ndarray
    data_settings: dict


def _validate_preparation_settings(imbalance_factor, seed):
    if (
        type(imbalance_factor) not in (int, float)
        or not np.isfinite(imbalance_factor)
        or not 0 < imbalance_factor <= 1
    ):
        raise ValueError("imbalance_factor must be in (0, 1]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("data seed must be an integer in [0, 2**32)")


def retention_counts(num_classes, imbalance_factor):
    exponent = np.arange(num_classes) / (num_classes - 1)
    counts = (50_000 // num_classes) * imbalance_factor ** exponent
    return np.maximum(counts.astype(np.int64), 1)


def select_long_tail(labels, imbalance_factor=0.01, seed=42, *, num_classes=NUM_CLASSES):
    """Select from the original balanced training labels, in source order."""
    _validate_preparation_settings(imbalance_factor, seed)
    labels = np.asarray(labels)
    per_class = 50_000 // num_classes
    if (
        labels.shape != (50_000,)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= num_classes))
        or not np.all(np.bincount(labels, minlength=num_classes) == per_class)
    ):
        raise ValueError(f"Expected the original 50,000 labels, {per_class} per class")

    counts = retention_counts(num_classes, imbalance_factor)
    generator = np.random.default_rng(seed)
    selected = [
        generator.choice(np.flatnonzero(labels == label), count, replace=False)
        for label, count in enumerate(counts)
    ]
    return np.sort(np.concatenate(selected))


def split_positions(labels, seed=43, *, num_classes=NUM_CLASSES):
    """Return sorted fit and validation indices within the retained pool."""
    labels = np.asarray(labels)
    if (
        labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= num_classes))
    ):
        raise ValueError(f"Split labels must be an integer vector in [0, {num_classes - 1}]")
    counts = np.bincount(labels, minlength=num_classes)
    if (counts < 5).any():
        raise ValueError("The validation split requires at least five retained examples per class")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("split_seed must be an integer in [0, 2**32)")
    generator = np.random.default_rng(seed)
    development = np.sort(np.concatenate([
        generator.choice(np.flatnonzero(labels == c), max(1, int(count // 5)), replace=False)
        for c, count in enumerate(counts)
    ]))
    fitting = np.setdiff1d(np.arange(len(labels)), development)
    return fitting, development


def training_transform(dataset="cifar100"):
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*NORMALIZATION[dataset]),
    ])


def evaluation_transform(dataset="cifar100"):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(*NORMALIZATION[dataset]),
    ])


class ImageDataset(Dataset):
    def __init__(self, data, transform):
        self.images = data.images
        self.labels = data.labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = to_pil_image(self.images[index])
        return self.transform(image), int(self.labels[index])


def make_dataset(data, transform) -> Dataset:
    """Create a view; transforms receive a PIL image, as in torchvision CIFAR."""
    return ImageDataset(data, transform)
