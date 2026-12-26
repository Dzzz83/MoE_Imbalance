"""Verify and recover the fitting-only prototype geometry for Stages B and C."""

import torch

from pipeline.methods import prototype_weights


def replay_geometry(bundle, seed):
    """Replay the original RNG sequence and solver before accepting any geometry."""
    geometry = []
    replayed, diagnostics = prototype_weights.build_weights(
        bundle["features"], bundle["labels"],
        {"seed": seed, "method_options": bundle["inputs"]["prototype_options"]},
        torch.device("cpu"), geometry=geometry,
    )
    for original, current in zip(bundle["prototype_diagnostics"], diagnostics):
        for key in ("class_index", "used_ot", "cluster_sizes", "fallback_reason"):
            if original[key] != current[key]:
                raise ValueError(f"Prototype geometry replay mismatch: class {current['class_index']} {key}")
    if not torch.allclose(replayed, bundle["ot_weights"], rtol=1e-5, atol=1e-8):
        raise ValueError("Replayed original OT weights disagree with the published cache")
    return geometry
