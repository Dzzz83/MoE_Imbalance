"""Step budget, repeatable CIFAR batches and measurements for one epoch."""

import math
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, RandomSampler

from pipeline.evaluation.metrics import compute_metrics, predict
from pipeline.runtime import seed_worker
from pipeline.training import diagnostics
from pipeline.training.reverse import ReverseSoftmax

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
BASE_LR = 0.1


def learning_rate(step, updates, total, peak=BASE_LR):
    """One-based update number. Finish warmup at the peak and decay to zero."""
    warmup = min(math.ceil(total / 20), 5 * updates)
    if step <= warmup:
        return peak * (step / warmup)
    progress = (step - warmup) / (total - warmup)
    return peak * (1 + math.cos(math.pi * progress)) / 2


class IndexedImages:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return (*self.dataset[index], int(self.dataset.source_indices[index]))


def batches(dataset, workers, streams, sampler=None, batch_size=None):
    if sampler is None:
        sampler = RandomSampler(dataset, generator=streams["sampling"])
    loader = DataLoader(IndexedImages(dataset), batch_size=batch_size or BATCH_SIZE, sampler=sampler,
                        num_workers=workers, worker_init_fn=seed_worker,
                        generator=streams["workers"])
    if workers:
        yield from loader
        return

    # Torchvision's crop and flip use the default CPU generator. With no
    # worker process, swap in the augmentation stream only while fetching.
    augmentation = streams["augmentation"]
    iterator = iter(loader)
    for _ in range(len(loader)):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(augmentation.get_state())
            batch = next(iterator)
            augmentation.set_state(torch.get_rng_state())
        yield batch


def sampling_counts(labels, indices, classes):
    draws = np.bincount(labels, minlength=classes)
    _, first = np.unique(indices, return_index=True)
    unique = np.bincount(labels[first], minlength=classes)
    return dict(draws=draws.tolist(), unique=unique.tolist(), repeats=(draws - unique).tolist())


def timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def train_epoch(model, optimizer, loader, device, epoch, config, loss_fn=None, train=None, cumulative=None):
    start = timestamp(device)
    model.train()
    if loss_fn is None:
        loss_fn = cross_entropy
    updates = config["updates_per_epoch"]
    offset = (epoch - 1) * updates
    total = updates * config["epochs"]
    labels, indices = [], []
    monitor = diagnostics.Stability(model, epoch) if config.get("diagnostics", True) else None
    loss_sum = correct = 0
    for step in range(offset + 1, offset + updates + 1):
        images, targets, source = next(loader)
        labels.append(targets)
        indices.append(source)
        images, targets = images.to(device), targets.to(device)
        rate = learning_rate(step, updates, total, config.get("optimizer", {}).get("lr", BASE_LR))
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if not torch.isfinite(logits).all():
            raise diagnostics.NumericalFailure("training logits", epoch, step)
        loss = loss_fn(logits, targets)
        if not torch.isfinite(loss):
            raise diagnostics.NumericalFailure("training loss", epoch, step)
        loss.backward()
        if monitor:
            monitor.before_step(step, rate)
        optimizer.step()
        if monitor:
            monitor.after_step(step)
        loss_sum += loss.item() * len(targets)
        correct += (logits.detach().argmax(1) == targets).sum().item()

    if isinstance(loss_fn, ReverseSoftmax):
        loss_fn.finish_epoch()
    labels = torch.cat(labels).numpy()
    source = torch.cat(indices).numpy()
    row = dict(epoch=epoch, optimizer_updates=offset + updates, learning_rate=rate,
               loss=loss_sum / len(labels), training_accuracy=correct / len(labels),
               samples_processed=len(labels))
    if monitor:
        row.update(monitor.summary(model))
    if monitor and train is not None:
        diagnostics.record_sampling(row, train, source, cumulative)
    else:
        row["sampling"] = sampling_counts(labels, source, config["classes"])
    row["training_seconds"] = timestamp(device) - start
    return row


def inference(model, dataset, device):
    start = timestamp(device)
    with torch.random.fork_rng(devices=[]):
        logits = predict(model, dataset, device, EVAL_BATCH_SIZE)
    return logits, timestamp(device) - start


def validate(model, dataset, device, row):
    start = timestamp(device)
    logits, seconds = inference(model, dataset, device)
    scores = compute_metrics(logits, dataset.labels, dataset.retained_counts)
    row.update(validation_loss=scores["cross_entropy"], validation_accuracy=scores["accuracy"],
               validation_seconds=timestamp(device) - start)
    for key in ("balanced_accuracy", "head_recall", "medium_recall", "tail_recall"):
        row[key] = scores[key]
    return logits, seconds

def record_gap(model, train, held_scores, device, row):
    start = timestamp(device)
    view = diagnostics.fit_view(train)
    logits, _ = inference(model, view, device)
    scores = compute_metrics(logits, view.labels, view.retained_counts)
    row["fit_scores"] = {key: scores[key] for key in diagnostics.GAP_METRICS}
    row["gap_pp"] = diagnostics.generalization(scores, held_scores)
    row["fit_evaluation_seconds"] = timestamp(device) - start
