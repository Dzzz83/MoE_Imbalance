import numpy as np
import pytest
import torch

from pipeline import prepare
from pipeline.data import TrainingData
from pipeline.training import epochs, experiment


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    # Tiny images and batches are slower with a large CPU thread pool.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def training_data():
    labels = np.array([0, 0, 1, 1, 2, 3, 99], dtype=np.int64)
    images = np.random.default_rng(0).integers(0, 256, (7, 32, 32, 3), dtype=np.uint8)
    return TrainingData(
        images=images,
        labels=labels,
        class_counts=np.bincount(labels, minlength=100),
        data_settings={"imbalance_factor": 0.01, "data_seed": 42},
    )


@pytest.fixture
def all_class_training_data():
    labels = np.concatenate([np.array([0, 0, 5], dtype=np.int64), np.arange(100, dtype=np.int64)])
    images = np.random.default_rng(2).integers(0, 256, (len(labels), 32, 32, 3), dtype=np.uint8)
    return TrainingData(
        images=images, labels=labels, class_counts=np.bincount(labels, minlength=100),
        data_settings={"imbalance_factor": 0.01, "data_seed": 42},
    )


def artificial_images(k, part):
    labels = np.arange(k) if part != "train" else np.arange(k + 3) % k
    pixels = np.random.default_rng(0).integers(256, size=(len(labels), 32, 32, 3), dtype=np.uint8)
    data = TrainingData(pixels, labels, np.bincount(labels), {})
    retained = np.bincount(np.arange(k + 3) % k) + (0 if part == "test" else 1)
    metadata = dict(dataset=f"cifar{k}", class_counts=dict(retained=retained.tolist()),
                    sha256=dict(train="train", validation="validation", test="test"))
    ids = np.arange(len(labels)) + (0 if part == "train" else 200)
    return prepare._view(data, ids, metadata, part)


@pytest.fixture
def images():
    return artificial_images


@pytest.fixture
def small_fit(monkeypatch, tmp_path, images):
    monkeypatch.setattr(experiment, "BUDGETS", {"short": 2, "full": 3})
    monkeypatch.setattr(epochs, "BATCH_SIZE", 8)
    monkeypatch.setattr(prepare, "load_train_validation",
                        lambda *args: (images(10, "train"), images(10, "validation")))
    monkeypatch.setattr(prepare, "load_test", lambda *args: pytest.fail("Unexpected test access"))
    return dict(folder=tmp_path, output=tmp_path / "out", dataset="cifar10", seed=0,
                budget="short", partition="validation", strict=True)
