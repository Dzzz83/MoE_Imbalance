"""Run inside the checked-out source tree, isolated from notebook imports."""

import json
import os
from pathlib import Path
import sys

from pipeline import prepare, run, score
from pipeline.experiments import config, storage
from pipeline.experiments.publication import Assets, Publisher
from pipeline.runtime import resolve_device


def main(options):
    resolve_device("cuda")
    token = os.environ.pop("EXPERIMENT_TOKEN")
    path = Path("configs/experiments") / (options["experiment"] + ".yaml")
    plan = config.resolve(path)
    config.expand(plan, options["methods"] or None, options["seeds"] or None)
    root = Path("/kaggle/working")
    folder = root / "data/prepared" / f"{plan['dataset']}_if{prepare.FACTOR}"
    if not folder.exists():
        prepare.prepare(plan["dataset"], root / "data", download=True)
    remote = None
    if options["publish"]:
        assets = Assets(options["repository"], token, storage.revision())
        remote = Publisher(options["results"], assets, options["keep"])
    if options["score_final"]:
        if options["methods"] or options["seeds"] or plan["stage"] != "final":
            raise ValueError("Score a complete final experiment without filters")
        out = storage.experiment_dir(root / "managed", options["name"])
        if remote:
            pin = remote.checkout / "managed" / "experiments" / options["name"] / "plan.json"
            storage.save_once(out / "plan.json", storage.load(pin))
        score.score(options["name"], root / "managed", folder, "cuda", remote)
        return
    args = [str(path), "--output", str(root / "managed"), "--name", options["name"],
            "--folder", str(folder), "--device", "cuda"]
    for flag in ("methods", "seeds"):
        if options[flag]:
            args += ["--" + flag, *map(str, options[flag])]
    run.main(args, remote=remote)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
