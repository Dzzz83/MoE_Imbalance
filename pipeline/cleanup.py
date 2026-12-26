"""Inspect, prune or delete a named local experiment without deleting shared fits."""

import argparse
import shutil
from pathlib import Path

from pipeline.experiments import storage
from pipeline.runtime import atomic_write_json


def clean(root, label, action="inspect"):
    out = storage.experiment_dir(root, label)
    if out.resolve() != root.resolve() / "experiments" / label:
        raise ValueError("Unsafe experiment directory")
    if action != "inspect" and (out / "pending.json").exists():
        raise ValueError("Finish pending publication before cleanup")
    plan = storage.load(out / "plan.json")
    shared = set()
    for other in out.parent.glob("*/plan.json"):
        if other.parent != out:
            shared.update(j.key for j in storage.jobs(root, storage.load(other)).values())
    for job in storage.jobs(root, plan).values():
        if not job.folder.exists():
            continue
        size = sum(p.stat().st_size for p in job.folder.rglob("*") if p.is_file())
        print(job.label, size, "bytes", "shared" if job.key in shared else "")
        if job.key in shared or action == "inspect":
            continue
        if job.folder.resolve() != root.resolve() / "runs" / job.key:
            raise ValueError("Unsafe run directory")
        if storage.load(job.folder / "identity.json")["settings"] != job.settings:
            raise ValueError("Cannot clean mismatched run")
        if action == "delete":
            shutil.rmtree(job.folder)
        elif action == "prune" and job.inspect()[0] in ("completed", "failed", "pruned"):
            atomic_write_json(job.folder / "pruned.json", {"pruned": True})
            for path in job.folder.rglob("*"):
                if path.suffix in (".pt", ".npz") or path.name in ("history.json", "classifier.json", "per_class.csv"):
                    path.unlink()
    if action == "delete":
        shutil.rmtree(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--output", type=Path, default=Path("outputs/managed"))
    parser.add_argument("--action", choices=("inspect", "prune", "delete"), default="inspect")
    args = parser.parse_args()
    clean(args.output, args.name, args.action)


if __name__ == "__main__":
    main()
