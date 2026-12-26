"""Stable experiment identities independent of tensor storage and serialization."""

import hashlib

import torch


def _tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def content_identity(value):
    """Stable nested tensor identities independent of torch.save container metadata."""
    if isinstance(value, torch.Tensor):
        return {"sha256": _tensor_hash(value),
                "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): content_identity(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [content_identity(v) for v in value]
    return value
