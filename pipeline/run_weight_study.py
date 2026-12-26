"""Matched assignment ablation on published, frozen fitting/development features."""

import argparse
import json
from pathlib import Path

import torch

from pipeline.config_paths import config_path
from pipeline.ablation_inputs import load_audit_inputs
from pipeline.ablation_weights import assignment_audit, baseline_scores, reassign_weights, transform_weights
from pipeline.experiments.assignment import (
    PRIMARY_REFERENCES, conditions, resolve_config as resolve_assignment, summarize_assignment,
)
from pipeline.experiments.common.evaluation import evaluate_features
from pipeline.model import create_model
from pipeline.experiments.common.environment import environment
from pipeline.runtime import atomic_torch_save, atomic_write_json, file_sha256, resolve_device
from pipeline.training.continuation import _continuation as train_continuation


def resolve_config(config):
    if isinstance(config, dict) and config.get("stage") == "simple_controls":
        from pipeline.run_simple_controls import resolve_config as resolve_controls

        return resolve_controls(config)
    return resolve_assignment(config)


def run_study(config, input_root, output_root, device, on_progress=None, *, parent_root=None):
    if config.get("stage") == "simple_controls":
        from pipeline.run_simple_controls import run_study as run_controls

        if parent_root is None:
            raise ValueError("Stage B requires the pinned Stage A --parent directory")
        return run_controls(config, input_root, parent_root, output_root, device, on_progress)
    config = resolve_config(config)
    inputs = load_audit_inputs(input_root, config)
    root, device = Path(output_root), torch.device(device)
    source_root = Path(__file__).parent
    implementation = {name: file_sha256(source_root / name) for name in (
        "experiments/common/receipts.py", "experiments/common/environment.py", "experiments/common/identity.py",
        "experiments/common/evaluation.py", "training/continuation.py", "experiments/assignment.py",
        "run_weight_study.py", "ablation_inputs.py", "ablation_weights.py",
        "runtime.py", "model.py", "evaluate.py", "extract_features.py", "methods/reweighting.py",
    )}
    manifest = {"config": config, "inputs": inputs["provenance"], "implementation": implementation,
                "environment": environment(device),
                "primary_contrasts": [f"boundary_strong_minus_{r}" for r in PRIMARY_REFERENCES],
                "expected_runs": [{"seed": s, "condition": c, "shuffle_seed": t}
                                  for s in config["seeds"] for c, t in conditions(config)]}
    manifest_path = root / "study_config.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Study inputs, implementation, or environment changed; choose a new output folder")
    elif root.exists():
        raise FileExistsError("Incomplete study initialization; preserve it and choose a new output folder")
    else:
        root.mkdir(parents=True)
        atomic_write_json(manifest_path, manifest)
    atomic_write_json(root / "inputs.json", inputs["provenance"])
    atomic_write_json(root / "implementation.json", implementation)
    records = []

    def publish_state(status, error=None):
        atomic_write_json(root / "study_results.json", records)
        summary = summarize_assignment(records, config)
        if status == "failed":
            summary["status"], summary["decision"] = "failed", {"status": "incomplete"}
        atomic_write_json(root / "study_summary.json", summary)
        atomic_write_json(root / "study_status.json", {"status": status, "error": error,
                                                       "completed_runs": summary["completed_runs"]})

    try:
        publish_state("running")
        for seed in config["seeds"]:
            bundle, checkpoint = inputs["bundles"][seed], inputs["checkpoints"][seed]
            margins, correct = baseline_scores(bundle["features"], bundle["labels"], checkpoint["model_state_dict"])
            tie_order = torch.randperm(len(margins), generator=torch.Generator().manual_seed(config["tie_seed"]))
            scores = {"margins": margins, "correct": correct, "tie_order": tie_order}
            score_dir = root / f"diagnostics/seed{seed}"
            score_dir.mkdir(parents=True, exist_ok=True)
            score_path = score_dir / "scores.pt"
            if score_path.exists():
                saved = torch.load(score_path, map_location="cpu", weights_only=True)
                if saved.keys() != scores.keys() or any(not torch.equal(saved[k], v) for k, v in scores.items()):
                    raise ValueError("Saved assignment scores or tie order changed")
            else:
                atomic_torch_save(scores, score_path)
            atomic_write_json(score_dir / "assignment_audit.json", assignment_audit(
                bundle["ot_weights"], bundle["labels"], margins, correct, bundle["prototype_diagnostics"],
            ))
            baseline_model = create_model().to(device)
            baseline_model.load_state_dict(checkpoint["model_state_dict"])
            active = [d["class_index"] for d in bundle["prototype_diagnostics"] if d["used_ot"]]
            baseline_metrics = evaluate_features(baseline_model, bundle["development_features"],
                bundle["development_labels"], inputs["split"]["original_class_counts"], device,
                config["batch_size"], active)
            del baseline_model
            records.append({"seed": seed, "condition": "baseline", "shuffle_seed": None, "metrics": baseline_metrics})
            strong = transform_weights(bundle["ot_weights"], bundle["labels"], "strong_ot")
            for condition, shuffle in conditions(config):
                if condition in ("easy_strong", "boundary_strong", "hard_strong"):
                    weights = reassign_weights(strong, bundle["labels"], margins, condition, tie_order)
                elif condition == "strong_ot":
                    weights = strong.clone()
                elif condition == "shuffled_strong_ot":
                    weights = transform_weights(strong, bundle["labels"], "shuffled_ot", shuffle)
                else:
                    weights = transform_weights(bundle["ot_weights"], bundle["labels"], condition, shuffle)
                if not torch.isfinite(weights).all() or (weights <= 0).any():
                    raise ValueError("Invalid or underflowed assignment weights")
                name = condition if shuffle is None else f"{condition}_shuffle{shuffle}"
                run_root = root / f"runs/seed{seed}" / name
                metrics = train_continuation(config, inputs, seed, condition, shuffle, weights, scores, run_root, device)
                records.append({"seed": seed, "condition": condition, "shuffle_seed": shuffle, "metrics": metrics,
                                "output_dir": run_root.relative_to(root).as_posix()})
                publish_state("running")
                if on_progress is not None:
                    on_progress(root, seed, f"save assignment seed {seed} {name}")
        publish_state("complete")
        if on_progress is not None:
            on_progress(root, None, "complete assignment study")
    except Exception as error:
        publish_state("failed", f"{type(error).__name__}: {error}")
        raise
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run"))
    parser.add_argument("--config", default="configs/experiments/weight_assignment.json")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--parent", help="Stage A directory containing manifest.json and reports/")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = resolve_config(json.loads(config_path(args.config).read_text()))
    if args.command == "validate":
        if config["stage"] == "simple_controls":
            from pipeline.run_simple_controls import prepare_study

            if args.parent is None:
                parser.error("Stage B requires --parent")
            inputs, _, _ = prepare_study(config, args.inputs, args.parent)
        else:
            inputs = load_audit_inputs(args.inputs, config)
        print(json.dumps(inputs["provenance"], indent=2))
    else:
        output = args.output_dir or f"outputs/weight_{config['stage']}"
        run_study(config, args.inputs, output, resolve_device(args.device), parent_root=args.parent)


if __name__ == "__main__":
    main()
