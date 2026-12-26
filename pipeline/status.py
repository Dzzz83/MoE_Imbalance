"""Inspect a saved experiment without starting training."""

import argparse
from collections import Counter
from pathlib import Path

from pipeline.experiments import storage, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--output", type=Path, default=Path("outputs/managed"))
    parser.add_argument("--summarize", action="store_true", help="Regenerate CSV and JSON from retained reports")
    args = parser.parse_args(argv)
    out = storage.experiment_dir(args.output, args.name)
    plan = storage.load(out / "plan.json")
    jobs = storage.jobs(args.output, plan)
    statuses = {k: j.inspect() for k, j in jobs.items()}
    counts = Counter()
    for key, job in jobs.items():
        state, reason = statuses[key]
        print(job.label, state, reason)
        if key[0] != "la" and key[2] != "test":
            counts[state] += 1
    print("Training fits", dict(counts), "remaining", counts["pending"] + counts["interrupted"])
    if args.summarize:
        if any(state == "pruned" for state, _ in statuses.values()):
            raise ValueError("Cannot regenerate from pruned records")
        summary.display(summary.summarize(plan, jobs, statuses, out))
    return statuses


if __name__ == "__main__":
    main()
