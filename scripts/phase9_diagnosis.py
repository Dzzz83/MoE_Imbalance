"""Audit the fixed Phase 8 reports and optionally replay the reverse-confusion probe."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline.model import create_experiment_model
from pipeline.prepare import load_train_validation
from pipeline.runtime import file_sha256
from pipeline.training.diagnostics import fit_view
from pipeline.training.recovery import read_checkpoint
from pipeline.training.reverse import rival_probabilities


def verified(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Digest mismatch for {path}")
    return path


def reports(root):
    runs = {}
    for manifest in root.glob("*/*/published.json"):
        folder = manifest.parent
        record = json.loads(manifest.read_text())
        hashes = record["records"]
        identity = verified(folder / "identity.json", hashes["identity.json"])
        settings = json.loads(identity.read_text())["settings"]
        key = settings["epochs"], settings["seed"], settings["method"]
        if key in runs or settings["partition"] != "validation" or settings["dataset"] != "cifar100":
            raise ValueError(f"Unexpected Phase 8 run {folder}")
        name, = [name for name in hashes if name.endswith("/metrics.json")]
        scores = json.loads(verified(folder / name, hashes[name]).read_text())
        matrix = np.array(scores["confusion"])
        support = np.array([c["support"] for c in scores["per_class"]])
        np.testing.assert_array_equal(matrix.sum(1), support)
        runs[key] = folder, matrix
    return runs


def breakdown(matrix):
    # Phase 8 retained counts descend in class order, with ties broken by index.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    rates = errors / matrix.sum(1, keepdims=True)
    destinations = np.split(rates[67:], [33, 67], axis=1)
    return [*(100 * group.sum(1).mean() for group in destinations),
            errors[:, 67:].sum(), 100 * rates[:67, 67:].sum(1).mean()]


def predictions(run, held):
    folder, matrix = run
    assets = json.loads((folder / "published.json").read_text())["assets"]
    path = verified(folder / "predictions.npz", assets["predictions"]["sha256"])
    with np.load(path) as data:
        np.testing.assert_array_equal(data["source_indices"], held.source_indices)
        np.testing.assert_array_equal(data["labels"], held.labels)
        pred = data["predictions"]
        np.testing.assert_array_equal(pred, data["logits"].argmax(1))
        check = np.zeros_like(matrix)
        np.add.at(check, (held.labels, pred), 1)
        np.testing.assert_array_equal(check, matrix)
        return pred


@torch.inference_mode()
def probe(folder, train, labels, pred):
    record = json.loads((folder / "published.json").read_text())
    name, = [k for k in record["records"] if k.endswith("/config.json")]
    config = json.loads(verified(folder / name, record["records"][name]).read_text())["config"]
    if train.source_hashes != config["source_hashes"]:
        raise ValueError("Prepared development split differs from the checkpoint")
    path = verified((folder / name).with_name("final.pt"),
                    record["assets"]["checkpoint"]["sha256"])
    model = create_experiment_model("cifar100", config["seed"])
    model.load_state_dict(read_checkpoint(path, config, complete=True)["model_state_dict"])
    model.eval()
    batches = DataLoader(fit_view(train), batch_size=128)
    rivals = torch.cat([rival_probabilities(model(x), y) for x, y in batches])
    scores = torch.stack([rivals[train.labels == j].mean(0) for j in range(33)])
    mask = (labels >= 67) & (pred < 33)
    ranks = scores.T.argsort(1, descending=True).argsort(1)
    hits = (ranks[labels[mask], pred[mask]] < 8).sum().item()
    print("reverse, frequency, total", hits, int((pred[mask] < 8).sum()), int(mask.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--prepared", type=Path, help="also check local prediction and checkpoint assets")
    args = parser.parse_args()
    runs = reports(args.runs)
    if args.prepared:
        torch.set_num_threads(min(6, torch.get_num_threads()))
        train, held = load_train_validation(args.prepared, "cifar100")
    print("epochs seed method to_head% to_medium% to_tail% tail_FP non_tail_to_tail%")
    for epochs in (50, 200):
        for seed in range(3):
            for method in ("ce", "ros", "wce", "la", "bs"):
                key = epochs, seed, method
                print(*key, *np.round(breakdown(runs[key][1]), 2))
            if args.prepared:
                bs, la = [predictions(runs[epochs, seed, m], held) for m in ("bs", "la")]
                tail = held.labels >= 67
                missed = tail & (bs != held.labels) & (la != held.labels)
                print("both missed, same wrong", missed.sum(), (missed & (bs == la)).sum())
                if epochs == 200:
                    probe(runs[epochs, seed, "bs"][0], train, held.labels, bs)


if __name__ == "__main__":
    main()
