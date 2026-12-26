import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pipeline import prepare
from pipeline.runtime import file_sha256


def fake_cifar(classes):
    def source(root, train, download):
        assert not download
        size = 50_000 if train else 10_000
        labels = np.arange(size) % classes
        pixels = (np.arange(size) % 256).astype(np.uint8)
        images = np.broadcast_to(pixels[:, None, None, None], (size, 32, 32, 3))
        return SimpleNamespace(data=images, targets=labels)
    return source


@pytest.mark.parametrize("classes, fitting, validation", [(10, 9928, 2478), (100, 8716, 2131)])
def test_prepared_splits(tmp_path, monkeypatch, classes, fitting, validation):
    name = f"cifar{classes}"
    monkeypatch.setattr(prepare.datasets, name.upper(), fake_cifar(classes))
    rng = torch.get_rng_state()
    folder = prepare.prepare(name, tmp_path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert folder == tmp_path / "prepared" / f"{name}_if0.01"
    for figure in ("augmentation", "retention", "split"):
        with Image.open(folder / f"{figure}.png") as image:
            image.verify()
    test = prepare.load_test(folder, name)
    assert len(test) == 10_000
    np.testing.assert_array_equal(test.labels, np.arange(10_000) % classes)
    np.testing.assert_array_equal(test.images[:, 0, 0, 0], np.arange(10_000) % 256)
    (folder / "test.npz").rename(folder / "hidden.npz")
    train, val = prepare.load_train_validation(folder, name)
    assert (len(train), len(val)) == (fitting, validation)
    assert train[0][0].shape == (3, 32, 32)
    assert torch.equal(val[0][0], val[0][0])
    assert np.bincount(val.labels)[-1] == (10 if classes == 10 else 1)
    with pytest.raises(FileExistsError):
        prepare.prepare(name, tmp_path)

    with np.load(folder / "train.npz") as data:
        train_ids = data["source_indices"]
    with np.load(folder / "validation.npz") as data:
        val_ids = data["source_indices"]
    assert not np.intersect1d(train_ids, val_ids).size
    np.testing.assert_array_equal(train.labels, train_ids % classes)
    np.testing.assert_array_equal(val.labels, val_ids % classes)

    with (folder / "train.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        prepare.load_train_validation(folder, name)


def test_reproducible_and_rejects_overlap_even_with_updated_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare.datasets, "CIFAR10", fake_cifar(10))
    first = prepare.prepare("cifar10", tmp_path)
    second = prepare.prepare("cifar10", tmp_path / "other")
    assert (first / "metadata.json").read_bytes() == (second / "metadata.json").read_bytes()
    path = first / "validation.npz"
    with np.load(path) as data:
        rows = dict(data)
    with np.load(first / "train.npz") as data:
        train_ids = data["source_indices"]
    rows["source_indices"][0] = train_ids[train_ids < rows["source_indices"][1]][0]
    np.savez_compressed(path, **rows)
    metadata = json.loads((first / "metadata.json").read_text())
    metadata["sha256"]["validation"] = file_sha256(path)
    (first / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="overlap"):
        prepare.load_train_validation(first, "cifar10")


def test_invalid_source_rejected(tmp_path, monkeypatch):
    source = fake_cifar(10)("", True, False)
    source.targets[0] = 10
    monkeypatch.setattr(prepare.datasets, "CIFAR10", lambda *args, **kwargs: source)
    with pytest.raises(ValueError, match="label range"):
        prepare.prepare("cifar10", tmp_path)


@pytest.mark.parametrize("classes", [10, 100])
def test_folds_are_complementary_and_isolated(tmp_path, monkeypatch, classes):
    name = f"cifar{classes}"
    monkeypatch.setattr(prepare.datasets, name.upper(), fake_cifar(classes))
    folder = prepare.prepare(name, tmp_path)
    (folder / "test.npz").unlink()
    train, val = prepare.load_train_validation(folder, name)
    expected = np.union1d(train.source_indices, val.source_indices)
    retained = prepare.load_retained(folder, name)
    np.testing.assert_array_equal(retained.source_indices, expected)
    np.testing.assert_array_equal(retained.labels, expected % classes)
    assert retained.partition == "train"
    assert prepare.retained_identity(folder, name) == (len(expected), retained.source_hashes)
    held, counts = [], []
    for i in range(5):
        fitting, validation = prepare.load_fold(folder, name, i)
        assert not np.intersect1d(fitting.source_indices, validation.source_indices).size
        assert np.array_equal(np.union1d(fitting.source_indices, validation.source_indices), expected)
        assert validation.partition == f"fold{i}"
        assert fitting.partition == "train"
        assert np.array_equal(validation.labels, validation.source_indices % classes)
        assert np.array_equal(validation.retained_counts, train.retained_counts)
        held.extend(validation.source_indices)
        counts.append(np.bincount(validation.labels))
    np.testing.assert_array_equal(sorted(held), expected)
    assert np.ptp(counts, axis=0).max() <= 1 and np.min(counts) >= 1
    np.savez(folder / "folds.npz", source_indices=expected, folds=np.zeros(len(expected)))
    with pytest.raises(ValueError, match="Saved folds"):
        prepare.load_fold(folder, name, 0)
