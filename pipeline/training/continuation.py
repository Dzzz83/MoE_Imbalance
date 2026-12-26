"""Matched, frozen-backbone continuations for assignment and simple controls."""

import json
import math

import torch

from pipeline.ablation_weights import assignment_audit, weight_diagnostics
from pipeline.experiments.common.identity import _tensor_hash
from pipeline.experiments.common.evaluation import evaluate_features
from pipeline.experiments.common.receipts import completed_run as _completed_run, finish_run as _finish_run
from pipeline.methods import reweighting
from pipeline.model import create_model
from pipeline.runtime import atomic_torch_save, atomic_write_json, save_checkpoint_with_metadata, seed_everything


def _continuation(config, inputs, seed, condition, shuffle, weights, scores, root, device):
    bundle, checkpoint = inputs["bundles"][seed], inputs["checkpoints"][seed]
    split = inputs["split"]
    identity = {
        "seed": seed, "condition": condition, "shuffle_seed": shuffle, "config": config,
        "files": inputs["provenance"]["seed_files"][str(seed)],
        "weights_sha256": _tensor_hash(weights), "margins_sha256": _tensor_hash(scores["margins"]),
        "original_class_counts": split["original_class_counts"],
    }
    if _completed_run(root, identity):
        return json.loads((root / "metrics.json").read_text())
    root.mkdir(parents=True)
    seed_everything(seed)
    model = create_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    training_config = {
        "method": "assignment_finetuning", "seed": seed, "batch_size": config["batch_size"],
        "num_workers": 0, "input_results_commit": config["input_results_commit"],
        "baseline_sha256": identity["files"]["baseline"],
        "method_options": {"condition": condition, "shuffle_seed": shuffle,
                           "classifier": config["classifier"]},
    }
    atomic_write_json(root / "config.json", training_config)
    atomic_torch_save({"weights": weights, "labels": bundle["labels"], "inputs": identity}, root / "weights.pt")
    diagnostics = weight_diagnostics(weights, bundle["labels"], split["original_class_counts"],
                                     bundle["prototype_diagnostics"])
    diagnostics["assignment"] = assignment_audit(
        weights, bundle["labels"], scores["margins"], scores["correct"], bundle["prototype_diagnostics"],
    )
    atomic_write_json(root / "weight_diagnostics.json", diagnostics)
    active = [d["class_index"] for d in bundle["prototype_diagnostics"] if d["used_ot"]]

    def evaluate(current):
        return evaluate_features(current, bundle["development_features"], bundle["development_labels"],
                                 split["original_class_counts"], device, config["batch_size"], active)

    atomic_write_json(root / "starting_metrics.json", evaluate(model))
    history = []

    def record_epoch(current, record):
        if not math.isfinite(record["loss"]) or any(not torch.isfinite(p).all() for p in current.fc.parameters()):
            raise RuntimeError("Nonfinite classifier state")
        record["development"] = evaluate(current)
        history.append(record.copy())
        atomic_write_json(root / "history.json", history)

    reweighting.train_classifier_from_features(
        model, bundle["features"], bundle["labels"], training_config, root, device,
        epoch_offset=checkpoint["config"]["method_options"]["epochs"], use_ot=False,
        weight_builder=lambda *args: (weights.to(device), bundle["prototype_diagnostics"]),
        epoch_callback=record_epoch,
    )
    # A frozen backbone includes every buffer, not only trainable parameters.
    for name, value in model.state_dict().items():
        if not name.startswith("fc.") and not torch.equal(value.cpu(), checkpoint["model_state_dict"][name]):
            raise RuntimeError(f"Frozen backbone changed: {name}")
    save_checkpoint_with_metadata(root / "final.pt", model, training_config,
                                  checkpoint["class_counts"], checkpoint["data_settings"])
    metrics = history[-1]["development"]
    atomic_write_json(root / "metrics.json", metrics)
    _finish_run(root, identity)
    return metrics
