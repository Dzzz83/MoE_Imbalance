"""Stage A recipe and contrasts used by the study and its reference checks."""

import math

from pipeline.ablation_inputs import ARCHIVE_SHA256, AUDIT_COMMIT
from pipeline.experiments.common.evaluation import summarize_results
from pipeline.methods import reweighting


PRIMARY_REFERENCES = ("strong_ot", "class_balanced", "shuffled_strong_ot")


def resolve_config(config):
    defaults = {
        "stage": "assignment", "input_results_commit": AUDIT_COMMIT, "archive_sha256": ARCHIVE_SHA256,
        "seeds": [0, 1, 2], "shuffle_seeds": [0, 1, 2], "tie_seed": 0,
        "batch_size": 128, "weight_exponent": 3, "classifier": {"learning_rate": 0.002},
        "practical_gain": 0.005,
    }
    if not isinstance(config, dict) or config.keys() - defaults.keys():
        raise ValueError("Unknown assignment-study configuration settings")
    resolved = defaults | config
    if (resolved["stage"] != "assignment" or type(resolved["weight_exponent"]) is not int
            or resolved["weight_exponent"] != 3):
        raise ValueError("This runner implements the exponent-3 assignment stage only")
    if resolved["input_results_commit"] != AUDIT_COMMIT or resolved["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Use the pinned rebuilt audit commit and archive checksum")
    for name in ("seeds", "shuffle_seeds"):
        if resolved[name] != [0, 1, 2] or any(type(s) is not int for s in resolved[name]):
            raise ValueError(f"{name} must be [0, 1, 2] for the matched study")
    for name in ("tie_seed", "batch_size"):
        value = resolved[name]
        if type(value) is not int or not (0 if name == "tie_seed" else 1) <= value < 2**32:
            raise ValueError(f"Invalid {name}")
    gain = resolved["practical_gain"]
    if type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0:
        raise ValueError("practical_gain must be finite and positive")
    if not isinstance(resolved["classifier"], dict):
        raise ValueError("classifier must be an object")
    resolved["classifier"] = reweighting.prepare_classifier_options(defaults["classifier"] | resolved["classifier"])
    return resolved


def conditions(config):
    return [(name, None) for name in ("class_balanced", "ot", "strong_ot")] + [
        ("shuffled_strong_ot", seed) for seed in config["shuffle_seeds"]
    ] + [(name, None) for name in ("easy_strong", "boundary_strong", "hard_strong")]


def summarize_assignment(records, config):
    expected = {(seed, condition, shuffle) for seed in config["seeds"] for condition, shuffle in conditions(config)}
    identities = [(r["seed"], r["condition"], r["shuffle_seed"]) for r in records]
    context = {(seed, "baseline", None) for seed in config["seeds"]}
    actual = [(r["seed"], r["condition"], r["shuffle_seed"]) for r in records if r["condition"] != "baseline"]
    if len(identities) != len(set(identities)) or not set(identities) <= expected | context:
        raise ValueError("Unexpected or duplicate assignment results")
    if set(identities) != expected | context:
        return {"status": "incomplete", "completed_runs": len(actual), "expected_runs": len(expected),
                "decision": {"status": "incomplete"}}
    summary = summarize_results(records)
    contrasts = {}
    for reference in PRIMARY_REFERENCES:
        result = summarize_results(records, reference)["boundary_strong"]["balanced_accuracy"]
        contrasts[f"boundary_strong_minus_{reference}"] = result
    secondary = {}
    for reference in PRIMARY_REFERENCES:
        paired = summarize_results(records, reference)
        for condition in ("ot", "easy_strong", "hard_strong"):
            secondary[f"{condition}_minus_{reference}"] = paired[condition]["balanced_accuracy"]
    complete = all(r["paired_difference_mean"] is not None for r in contrasts.values())
    target_met = complete and all(
        r["paired_difference_mean"] >= config["practical_gain"]
        and sum(p["paired_difference"] > 0 for p in r["per_seed"]) >= 2 for r in contrasts.values()
    )
    return {
        "status": "complete", "completed_runs": len(actual), "expected_runs": len(expected),
        "conditions": summary, "primary_contrasts": contrasts, "secondary_contrasts": secondary,
        "decision": {
            "status": ("target_met" if target_met else "target_not_met") if complete else "incomplete",
            "practical_gain": config["practical_gain"],
            "interpretation": "Research budget criterion only; not significance, equivalence, or proof of mechanism.",
            "secondary_conditions": ["ot", "easy_strong", "hard_strong"],
        },
    }
