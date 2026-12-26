"""Epoch-boundary recovery for the shared CIFAR runner."""

import platform
import random

import numpy as np
import torch
import torchvision

from pipeline.runtime import atomic_torch_save


class InvalidCheckpoint(ValueError):
    """A single fit cannot be restored safely."""


def environment(device):
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                torchvision=str(torchvision.__version__), numpy=str(np.__version__),
                device=str(device), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)


def make_streams(seed):
    names = ("sampling", "workers", "augmentation", "method")
    seeds = np.random.SeedSequence(seed).generate_state(len(names), dtype=np.uint64)
    return {name: torch.Generator().manual_seed(int(value)) for name, value in zip(names, seeds)}


def random_state(streams, device):
    # Store the NumPy keys as plain integers for weights-only checkpoint loading.
    kind, keys, *rest = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), *rest),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                streams={k: g.get_state() for k, g in streams.items()})


def save_epoch(path, model, optimizer, streams, device, state):
    atomic_torch_save(dict(**state, model_state_dict=model.state_dict(),
                           optimizer=optimizer.state_dict(), rng=random_state(streams, device)), path)


def read_checkpoint(path, config, *, complete=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if complete and config["partition"] == "full" and "fit_counts" not in config:
        # Test-only evaluation has no access to training labels.
        counts = saved["config"].get("fit_counts")
        if (not isinstance(counts, list) or len(counts) != config["classes"]
                or any(type(n) is not int or n <= 0 for n in counts)
                or sum(counts) != config["training_size"]):
            raise ValueError("Invalid full-pool checkpoint counts")
        config = dict(config, fit_counts=counts)
    if saved["config"] != config:
        raise ValueError("Incompatible training settings or prepared data")
    epoch = saved["epoch"]
    history = saved["history"]
    if (not 1 <= epoch <= config["epochs"] or len(history) != epoch
            or history[-1]["epoch"] != epoch
            or history[-1]["optimizer_updates"] != epoch * config["updates_per_epoch"]
            or (complete and epoch != config["epochs"])):
        raise ValueError("Invalid checkpoint progress")
    return saved


def restore(path, config, model, optimizer, streams, device):
    saved = read_checkpoint(path, config)
    counts = saved.get("draw_counts")
    if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.int64
            or counts.shape != (config["training_size"],) or (counts < 0).any()
            or counts.sum().item() != sum(row["samples_processed"] for row in saved["history"])):
        raise ValueError("Invalid cumulative draw counters")
    if saved["environment"] != environment(device):
        raise ValueError("Incompatible resume environment")
    model.load_state_dict(saved.pop("model_state_dict"))
    optimizer.load_state_dict(saved.pop("optimizer"))
    rng = saved.pop("rng")
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    if rng["gpu"] is not None:
        torch.cuda.set_rng_state(rng["gpu"], device)
    for name, generator in streams.items():
        generator.set_state(rng["streams"][name])
    return saved
