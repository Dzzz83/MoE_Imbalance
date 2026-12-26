"""File-backed experiment identities, shared across execution and inspection."""

import json
import pickle
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from pipeline.evaluation.runs import read_result
from pipeline.experiments.config import digest, expand, name
from pipeline.runtime import atomic_write_json, file_sha256
from pipeline.training import recovery


def load(path):
    return json.loads(path.read_text())


def revision(repo="."):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def save_once(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Conflicting identity in {path}. Choose a new experiment name.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, value)


@dataclass
class Job:
    root: Path
    settings: dict

    @property
    def label(self):
        s = self.settings
        return f"{s['variant']} seed{s['seed']} {s['partition']}"

    @property
    def key(self):
        return self.settings["variant"] + "/" + digest(self.settings)[:16]

    @property
    def folder(self):
        return self.root / "runs" / self.key

    @property
    def identity(self):
        s = self.settings
        return Path(s["dataset"]) / s["budget"] / s["method"] / f"seed{s['seed']}"

    @property
    def work(self):
        return self.folder / "fits" / self.identity / self.settings["partition"]

    @property
    def report(self):
        return self.folder / "reports" / self.identity / self.settings["partition"]

    def verify_published(self):
        manifest = load(self.folder / "published.json")
        for key, checksum in manifest["records"].items():
            if Path(key).is_absolute() or ".." in Path(key).parts or file_sha256(self.folder / key) != checksum:
                raise ValueError("Published record mismatch")

    def check_report(self):
        info = load(self.report / "run.json")
        for k in ("dataset", "method", "budget", "seed", "source_hashes", "partition"):
            if info[k] != self.settings[k]:
                raise ValueError(f"Report mismatch in {k}")
        result = read_result(self.report, info)
        if load(self.report / "metrics.json") != result.metrics:
            raise ValueError("Inconsistent metrics")
        load(self.report / "history.json")
        if not (self.report / "per_class.csv").is_file():
            raise ValueError("Missing class report")

    def inspect(self):
        try:
            return self._inspect()
        except (OSError, ValueError, RuntimeError, IndexError, KeyError, TypeError, EOFError,
                pickle.UnpicklingError, BadZipFile) as exc:
            # Corruption is confined to this run. Never overwrite an unreadable record.
            return "blocked", str(exc)

    def _inspect(self):
        if not self.folder.exists():
            return "pending", ""
        identity = load(self.folder / "identity.json")
        if identity["settings"] != self.settings:
            raise ValueError("Incompatible settings or identifier collision")
        if (self.folder / "pruned.json").exists():
            return "pruned", "intentionally removed"
        if (self.folder / "published.json").exists():
            self.verify_published()
        for path in [self.folder / "failure.json", self.work / "failure.json"]:
            if path.exists():
                return "failed", load(path)["failure"]
        if self.settings["method"] == "la" or self.settings["partition"] == "test":
            if not self.report.exists():
                return "pending", ""
            self.check_report()
            return "completed", ""
        if not self.work.exists():
            if self.report.exists():
                raise ValueError("Orphaned report without training configuration")
            return "pending", ""
        config = load(self.work / "config.json")["config"]
        for k in ("dataset", "method", "budget", "seed", "source_hashes", "partition",
                  "epochs", "workers", "strict"):
            if config[k] != self.settings[k]:
                raise ValueError(f"Configuration mismatch in {k}")
        recipe = self.settings["recipe"]
        if (config["batch_size"] != recipe["batch_size"]
                or config["optimizer"]["lr"] != recipe["learning_rate"]
                or any(config["optimizer"][k] != recipe[k] for k in ("momentum", "weight_decay"))):
            raise ValueError("Incompatible training recipe")
        final = self.work / "final.pt"
        if final.exists():
            seal = self.folder / "final.json"
            if seal.exists() and load(seal)["sha256"] != file_sha256(final):
                raise ValueError("Final checkpoint changed")
            saved = recovery.read_checkpoint(final, config, complete=True)
            if not saved["model_state_dict"] or load(self.work / "history.json") != saved["history"]:
                raise ValueError("Incomplete final checkpoint or history")
            load(self.work / "costs.json")
            load(self.work / "classifier.json")
            if self.settings["partition"] != "full" and not self.report.exists():
                return "report", "missing report"
        elif (self.folder / "published.json").exists():
            if self.settings["partition"] == "full":
                raise ValueError("Missing final model")
        else:
            if not (self.work / "latest.pt").exists() and not self.report.exists():
                return "interrupted", "before first epoch"
            checkpoint = recovery.read_checkpoint(self.work / "latest.pt", config)
            return "interrupted", f"epoch {checkpoint['epoch']}"
        if self.settings["partition"] != "full":
            self.check_report()
        return "completed", ""


def jobs(root, plan):
    shared = {k: plan[k] for k in ("dataset", "budget", "recipe", "epochs", "workers",
                                   "strict", "source_hashes", "code")}
    result = {}
    name(plan["dataset"])
    name(plan["budget"])
    for variant, seed, partition in expand(plan):
        name(plan["variants"][variant])
        name(partition)
        if type(seed) != int or seed < 0:
            raise ValueError("Invalid seed")
        settings = dict(shared, variant=name(variant), method=plan["variants"][variant],
                        seed=seed, partition=partition)
        result[variant, seed, partition] = Job(Path(root), settings)
    return result


def experiment_dir(root, label):
    return Path(root) / "experiments" / name(label)
