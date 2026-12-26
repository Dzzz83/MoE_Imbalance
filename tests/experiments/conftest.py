"""Shared synthetic audit inputs for matched experiment tests."""

import json

import pytest
import torch

from pipeline import ablation_inputs, ablation_references as references
from pipeline.experiments import assignment
from pipeline.methods import baseline, prototype_weights
from pipeline.model import create_model
from pipeline.runtime import file_sha256, save_checkpoint_with_metadata, write_json


@pytest.fixture
def audit_inputs(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    labels = torch.cat((torch.zeros(12, dtype=torch.int64), torch.arange(1, 100).repeat(4)))
    development_labels = torch.cat((torch.zeros(3, dtype=torch.int64), torch.arange(1, 100)))
    counts = torch.bincount(labels, minlength=100)
    dev_counts = torch.bincount(development_labels, minlength=100)
    options = baseline.prepare_method_options({})
    settings = {"imbalance_factor": 0.01, "data_seed": 42}
    split = {
        "split_seed": 43, "original_class_counts": (counts + dev_counts).tolist(),
        "fitting_class_counts": counts.tolist(), "development_class_counts": dev_counts.tolist(),
        "fitting_positions": list(range(len(labels))),
        "development_positions": list(range(len(labels), len(labels) + len(development_labels))),
        "file_hashes": {"fitting": "a" * 64, "development": "b" * 64},
    }
    audit = {"feature_caches": {}}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = create_model()
        checkpoint = root / f"baselines/seed{seed}/final.pt"
        checkpoint.parent.mkdir(parents=True)
        save_checkpoint_with_metadata(checkpoint, model, {
            "method": "baseline", "seed": seed, "method_options": options,
        }, counts, settings)
        weights = (1 / (100 * counts[labels].double())).float()
        weights[:12] = torch.arange(1, 13).float() / 78 / 100
        diagnostics = [{"class_index": c, "used_ot": c == 0,
                        "fallback_reason": None if c == 0 else "too_few_examples",
                        "cluster_sizes": [6, 6] if c == 0 else None} for c in range(100)]
        bundle = {
            "inputs": {"seed": seed, "baseline_sha256": file_sha256(checkpoint),
                       "fitting_sha256": "a" * 64, "development_sha256": "b" * 64,
                       "prototype_options": prototype_weights.prepare_options({"weighting": "sinkhorn"})},
            "features": torch.randn(len(labels), 64), "labels": labels,
            "development_features": torch.randn(len(development_labels), 64),
            "development_labels": development_labels, "ot_weights": weights,
            "prototype_diagnostics": diagnostics,
        }
        cache = root / f"caches/seed{seed}/features_weights.pt"
        cache.parent.mkdir(parents=True)
        torch.save(bundle, cache)
        audit["feature_caches"][str(seed)] = file_sha256(cache)
    reports = {
        "weight_audit.json": audit,
        "weight_artifacts.json": {"sha256": ablation_inputs.ARCHIVE_SHA256, "asset_id": 1},
        "study_config.json": {"baseline": options, "split_seed": 43, "seeds": [0, 1, 2]},
        "split/split.json": split, "implementation.json": {"synthetic": "fixture"},
    }
    hashes = {}
    for name, value in reports.items():
        write_json(root / "audit" / name, value)
        hashes[name] = file_sha256(root / "audit" / name)
    monkeypatch.setattr(ablation_inputs, "AUDIT_REPORT_HASHES", hashes)
    return root


@pytest.fixture
def stage_b_inputs(audit_inputs, monkeypatch):
    audit_path = audit_inputs / "audit/weight_audit.json"
    audit = json.loads(audit_path.read_text())
    for seed in (0, 1, 2):
        cache = audit_inputs / f"caches/seed{seed}/features_weights.pt"
        bundle = torch.load(cache, weights_only=True)
        generator = torch.Generator().manual_seed(seed)
        bundle["features"][:12] = torch.randn(12, 64, generator=generator) * 0.01
        bundle["features"][:5, 0] += 1
        bundle["features"][5:12, 1] += 1
        bundle["ot_weights"], bundle["prototype_diagnostics"] = prototype_weights.build_weights(
            bundle["features"], bundle["labels"],
            {"seed": seed, "method_options": bundle["inputs"]["prototype_options"]}, torch.device("cpu"))
        assert bundle["prototype_diagnostics"][0]["used_ot"]
        torch.save(bundle, cache)
        audit["feature_caches"][str(seed)] = file_sha256(cache)
    write_json(audit_path, audit)
    monkeypatch.setitem(ablation_inputs.AUDIT_REPORT_HASHES, "weight_audit.json", file_sha256(audit_path))
    # Artificial integration uses one epoch; production settings have no override.
    monkeypatch.setattr(references, "ASSIGNMENT_CONFIG", assignment.resolve_config({"classifier": {"epochs": 1}}))
    return audit_inputs
