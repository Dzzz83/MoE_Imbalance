"""Mass checks for K-class linear heads and 100-class image training."""

import torch


def validate_weights(weights, labels, class_count):
    if (weights.dtype != torch.float64 or weights.shape != labels.shape
            or not torch.isfinite(weights).all() or (weights <= 0).any()
            or labels.dtype != torch.int64 or (labels < 0).any() or (labels >= class_count).any()):
        raise ValueError("Invalid diagnostic weights or labels")
    masses = torch.zeros(class_count, dtype=torch.float64).scatter_add_(0, labels, weights)
    if not torch.allclose(masses, torch.full_like(masses, 1 / class_count), rtol=1e-10, atol=1e-12):
        raise ValueError("Diagnostic class masses must equal 1/K")
    if not torch.isclose(weights.sum(), weights.new_tensor(1.), rtol=1e-10, atol=1e-12):
        raise ValueError("Diagnostic total mass must equal one")


def validate_image_weights(weights, labels):
    if (weights.dtype != torch.float64 or weights.shape != labels.shape
            or not torch.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("Weights must be positive finite float64 values aligned with labels")
    masses = torch.zeros(100, dtype=torch.float64).scatter_add_(0, labels, weights)
    if (not torch.allclose(masses, torch.full_like(masses, .01), rtol=1e-10, atol=1e-12)
            or not torch.isclose(weights.sum(), weights.new_tensor(1.), rtol=1e-10, atol=1e-12)):
        raise ValueError("Weights must give every class mass 1/100 and total mass one")
