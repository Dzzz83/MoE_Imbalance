"""Compare matched baseline summaries from two managed experiment directories."""

import argparse
from pathlib import Path
from statistics import mean

from pipeline.evaluation.compare import FUNDAMENTAL
from pipeline.evaluation.metrics import PRIMARY
from pipeline.experiments.storage import load


def compare(short, long):
    plans = [load(path / "plan.json") for path in (short, long)]
    summaries = [load(path / "summary.json") for path in (short, long)]
    for field in ("dataset", "source_hashes", "recipe", "code", "workers", "strict", "variants"):
        if plans[0][field] != plans[1][field]:
            raise ValueError(f"Unmatched {field}")
    if [p["epochs"] for p in plans] != [50, 200]:
        raise ValueError("Expected 50 and 200 epochs in that order")
    if any(p["partitions"] != ["validation"] or s["split"] != "validation"
           or set(p["methods"]) != set(FUNDAMENTAL) for p, s in zip(plans, summaries)):
        raise ValueError("Expected five baseline methods on fixed validation data")
    seeds = sorted(set(summaries[0]["matched"]) & set(summaries[1]["matched"]))
    if not seeds:
        raise ValueError("No common complete training seed")
    yield f"Common seeds {seeds}. Scores in %, gains over CE in percentage points."
    for plan, summary in zip(plans, summaries):
        rows = {(r["method"], r["seed"]): r for r in summary["runs"]}
        for label, group in [(str(s), [s]) for s in seeds] + [("mean", seeds)]:
            for metric in PRIMARY:
                scores = {m: 100 * mean(rows[m, s][metric] for s in group) for m in FUNDAMENTAL}
                ranked = sorted(scores, key=scores.get, reverse=True)
                values = [f"{m} {scores[m]:.2f} ({scores[m]-scores['ce']:+.2f})" for m in ranked]
                yield f"{plan['epochs']} {label} {metric} | " + " | ".join(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("long", type=Path)
    args = parser.parse_args()
    for line in compare(args.short, args.long):
        print(line)
