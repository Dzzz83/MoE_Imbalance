"""Derive fixed post-hoc logit adjustment from one saved CE evaluation."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from pipeline.evaluation.runs import PARTITIONS, read_result, save_run, verify_fit_counts
from pipeline.prepare import CLASSES
from pipeline.runtime import file_sha256


def adjust_logits(logits, counts):
    counts = np.asarray(counts, dtype=np.float64)
    return logits - np.log(counts / counts.sum())


def derive_la(root, dataset, budget, seed, partition, *, destination=None):
    custom = destination is not None and budget.startswith("custom-") and budget[7:].isdigit()
    if dataset not in CLASSES or partition not in PARTITIONS or (budget not in ("short", "full") and not custom):
        raise ValueError("Invalid CE evaluation identity")
    if type(seed) is not int or seed < 0 or (partition != "validation" and budget == "short"):
        raise ValueError("Invalid CE seed or budget")
    folder = Path(root) / dataset / budget / "ce" / f"seed{seed}" / partition
    path = folder / "run.json"
    info = json.loads(path.read_text())
    expected = dict(dataset=dataset, method="ce", budget=budget, seed=seed, partition=partition)
    if info["failure"] is not None or any(info[k] != v for k, v in expected.items()):
        raise ValueError("Expected a successful matching CE report")
    result = read_result(folder, info)
    retained = np.asarray(info["retained_counts"])
    counts = info.get("fit_counts")
    verify_fit_counts(counts, retained, result.labels, partition)
    view = SimpleNamespace(dataset_name=dataset, partition=partition, retained_counts=retained,
                           labels=result.labels, source_indices=result.indices,
                           source_hashes=info["source_hashes"])
    source = dict(run_sha256=file_sha256(path), predictions_sha256=info["predictions_sha256"],
                  costs=info["costs"])
    start = perf_counter()
    logits = adjust_logits(result.logits, counts)
    elapsed = perf_counter() - start
    return save_run(destination or root, view, method="la", budget=budget, seed=seed, logits=logits,
                    fit_counts=counts, ce_source=source, costs={"adjustment_seconds": elapsed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", choices=CLASSES, required=True)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--partition", choices=PARTITIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    print(derive_la(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
