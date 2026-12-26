"""Explicitly evaluate a completed frozen final experiment on the official test set."""

import argparse
from pathlib import Path

from pipeline import prepare, run
from pipeline.experiments import config, storage


def score(label, output, folder=None, device="cpu", remote=None):
    out = storage.experiment_dir(output, label)
    plan = storage.load(out / "plan.json")
    if plan["stage"] != "final" or plan["partitions"] != ["full"] or plan["code"] != config.code_identity():
        raise ValueError("A frozen final experiment and matching code are required")
    folder = folder or Path("data/prepared") / f"{plan['dataset']}_if{prepare.FACTOR}"
    _, hashes = prepare.retained_identity(folder, plan["dataset"])
    if hashes != plan["source_hashes"]:
        raise ValueError("Incompatible prepared dataset")
    frozen = storage.jobs(output, plan)
    if remote:
        remote.start(label, plan, frozen, out)
    for job in frozen.values():
        if job.inspect()[0] != "completed":
            raise ValueError(f"Missing valid frozen checkpoint for {job.label}")
    test = prepare.load_test(folder, plan["dataset"])
    evaluation = dict(plan, partitions=["test"], source_hashes=test.source_hashes)
    return run.execute(evaluation, folder, output, label + "-test", device=device,
                       remote=remote, frozen=frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--output", type=Path, default=Path("outputs/managed"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--device", default="cpu")
    score(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
