"""Resolve one YAML experiment before any work starts."""

import hashlib
import json
import math
import re
from pathlib import Path

import yaml

from pipeline.evaluation.compare import FUNDAMENTAL
from pipeline.evaluation.runs import FOLDS
from pipeline.prepare import CLASSES
from pipeline.training import baselines, experiment

STAGES = {
    "screening": ("short", [0], ["validation"]),
    "verification": ("short", [0, 1, 2], ["validation"]),
    "confirmation": ("full", [0, 1, 2], list(FOLDS)),
    "final": ("full", [0, 1, 2], ["full"]),
}
FIXED = dict(model="resnet32", augmentation="weak", optimizer="sgd",
             schedule="linear_5pct_max5epochs_cosine")
NUMERIC = {"batch_size", "learning_rate", "weight_decay", "momentum"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_identity():
    package = Path(__file__).resolve().parents[1]
    paths = ["run.py", "score.py", "ablation_data.py", "model.py", "data.py", "prepare.py", "runtime.py",
             "training/experiment.py", "training/epochs.py", "training/baselines.py",
             "training/recovery.py", "training/diagnostics.py", "evaluation/metrics.py",
             "evaluation/runs.py", "evaluation/adjust.py", "experiments/config.py"]
    return digest({p: (package / p).read_text() for p in paths})


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return result


def read(path, required, optional=()):
    with path.open() as stream:
        data = yaml.load(stream, Loader=Loader)
    if not isinstance(data, dict) or not required <= data.keys() or data.keys() - required - set(optional):
        raise ValueError(f"Missing or unexpected settings in {path}")
    return data


def recipe(root, overrides):
    values = read(root / "training.yaml", NUMERIC | FIXED.keys())
    if not isinstance(overrides, dict) or overrides.keys() - NUMERIC:
        raise ValueError("Unknown training overrides")
    values.update(overrides)
    if any(values[k] != v for k, v in FIXED.items()):
        raise ValueError("Unsupported shared training recipe")
    for key in NUMERIC:
        value = values[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if type(values["batch_size"]) != int or values["batch_size"] < 1:
        raise ValueError("Expected a positive integer batch size")
    if not values["learning_rate"] or values["momentum"] >= 1:
        raise ValueError("Invalid SGD settings")
    return values


def variant(root, key):
    if name(key) in FUNDAMENTAL:
        return key
    settings = read(root / "methods" / f"{key}.yaml", {"method"})
    # The four baseline algorithms have no tunable method parameters.
    if settings["method"] not in baselines.METHODS:
        raise ValueError(f"Unknown training method for {key}")
    return settings["method"]


def resolve(path, workers=0, strict=False):
    path = Path(path)
    root = path.parent.parent
    raw = read(path, {"dataset", "stage", "methods"}, {"epochs", "partition", "seeds", "overrides"})
    stage = raw["stage"]
    if not isinstance(stage, str) or not isinstance(raw["dataset"], str):
        raise ValueError("Expected dataset and stage names")
    if raw["dataset"] not in CLASSES or type(workers) != int or workers < 0:
        raise ValueError("Invalid dataset or worker count")
    if stage == "custom":
        epochs = raw.get("epochs")
        if type(epochs) != int or epochs < 1 or raw.get("partition") not in ("validation", *FOLDS, "full", "cv"):
            raise ValueError("Custom stage requires positive epochs and a fitting partition")
        parts = list(FOLDS) if raw["partition"] == "cv" else [raw["partition"]]
        budget, seeds = f"custom-{epochs}", raw.get("seeds")
    else:
        if stage not in STAGES or {"epochs", "partition", "overrides"} & raw.keys():
            raise ValueError("Invalid stage or override")
        budget, seeds, parts = STAGES[stage]
        epochs = experiment.BUDGETS[budget]
        if "seeds" in raw:
            requested = raw["seeds"]
            if stage == "final":
                if not isinstance(requested, list) or not 3 <= len(requested) <= 5:
                    raise ValueError("Use three to five final seeds")
            elif requested != seeds:
                raise ValueError("Invalid standard seeds")
            seeds = requested
    if (not isinstance(seeds, list) or not seeds or any(type(s) != int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct training seeds")
    methods = raw["methods"]
    if not isinstance(methods, list) or not methods:
        raise ValueError("Missing methods")
    variants = {name(key): variant(root, key) for key in methods}
    if len(variants) != len(methods) or ("la" in variants and "ce" not in variants):
        raise ValueError("Require distinct variants and matching CE for LA")
    if "la" in variants:
        methods.remove("la")
        methods.insert(methods.index("ce") + 1, "la")
    return dict(dataset=raw["dataset"], stage=stage, budget=budget, seeds=seeds, partitions=parts,
                methods=methods, variants=variants, recipe=recipe(root, raw.get("overrides", {})),
                epochs=epochs, workers=workers, strict=strict, code=code_identity())


def expand(plan, methods=None, seeds=None):
    for requested, key in [(methods, "methods"), (seeds, "seeds")]:
        if requested is not None and (not requested or set(requested) - set(plan[key])):
            raise ValueError(f"Filter outside configured {key}")
    return [
        (method, seed, part)
        for seed in plan["seeds"] if seeds is None or seed in seeds
        for part in plan["partitions"]
        for method in plan["methods"] if methods is None or method in methods
        if part != "full" or method != "la"
    ]
