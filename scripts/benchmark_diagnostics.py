"""Measure the cost of routine training diagnostics on identical CE batches."""

import argparse
import json
from itertools import islice
from pathlib import Path
from statistics import median

import torch

from pipeline import prepare
from pipeline.model import create_experiment_model
from pipeline.runtime import resolve_device
from pipeline.training import epochs, recovery


def benchmark(train, device, steps=10):
    batches = list(islice(epochs.batches(train, 0, recovery.make_streams(0)), steps))
    settings = dict(classes=len(train.retained_counts), updates_per_epoch=len(batches), epochs=50)

    def measure(enabled):
        model = create_experiment_model(train.dataset_name, 0).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005)
        row = epochs.train_epoch(model, optimizer, iter(batches), device, 1,
                                 dict(settings, diagnostics=enabled), train=train,
                                 cumulative=torch.zeros(len(train), dtype=torch.long))
        return row["training_seconds"]

    # Warm both paths, then alternate order to limit clock and temperature effects.
    measure(False)
    measure(True)
    times = {True: [], False: []}
    for first in (False, True, False, True):
        for enabled in (first, not first):
            times[enabled].append(measure(enabled))
    off, on = median(times[False]), median(times[True])
    return dict(dataset=train.dataset_name, batches=len(batches), device=str(device),
                without_seconds=off, with_seconds=on, overhead_percent=100 * (on / off - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train, _ = prepare.load_train_validation(args.root / "prepared/cifar100_if0.01", "cifar100")
    print(json.dumps(benchmark(train, resolve_device(args.device))))
