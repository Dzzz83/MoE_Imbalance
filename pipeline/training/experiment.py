"""Train one redesigned CIFAR fit or explicitly score a frozen full-pool fit."""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import torch

from pipeline import prepare
from pipeline.evaluation.runs import FOLDS, save_run
from pipeline.experiments.progress import timed
from pipeline.model import create_experiment_model
from pipeline.runtime import atomic_write_json, resolve_device, seed_everything
from pipeline.training.reverse import ReverseSoftmax
from pipeline.training import baselines, diagnostics, epochs, recovery

BUDGETS = {"short": 50, "full": 200}
PARTITIONS = ("validation", *FOLDS, "full")


def partitions(folder, dataset, partition):
    if partition == "validation":
        return prepare.load_train_validation(folder, dataset)
    if partition in FOLDS:
        return prepare.load_fold(folder, dataset, FOLDS.index(partition))
    return prepare.load_retained(folder, dataset), None


def costs(state):
    history = state["history"]
    training = sum(row["training_seconds"] for row in history)
    preparation = state["preparation_seconds"]
    return dict(training_seconds=training, preparation_seconds=preparation,
                preparation_and_training_seconds=preparation + training,
                validation_seconds=sum(row.get("validation_seconds", 0) - row.get("inference_seconds", 0)
                                       for row in history),
                fit_evaluation_seconds=sum(r.get("fit_evaluation_seconds", 0) for r in history),
                inference_seconds=state.get("inference_seconds"),
                peak_gpu_bytes=state["peak_gpu_bytes"], trainable_parameters=state["parameters"],
                optimizer_updates=history[-1]["optimizer_updates"] if history else 0,
                samples_processed=sum(row["samples_processed"] for row in history))


def report(root, held, state, logits=None, failure=None):
    config = state["config"]
    return save_run(root, held, method=config["method"], budget=config["budget"],
                    seed=config["seed"], logits=logits, failure=failure,
                    classifier=state.get("classifier"),
                    history=state["history"], costs=costs(state), fit_counts=config["fit_counts"])


def fit(work, root, train, held, config, device, resume, progress=None):
    if resume:
        if (work / "failure.json").exists():
            raise FileExistsError("Cannot resume a failed fit")
        if (work / "final.pt").exists():
            if held is None:
                raise FileExistsError("Full-pool fit already complete")
            # Reporting can be interrupted after the final checkpoint commits.
            state = recovery.read_checkpoint(work / "final.pt", config, complete=True)
            report(root, held, state, state["logits"].numpy())
            return work / "final.pt"
    else:
        work.mkdir(parents=True, exist_ok=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed = config["seed"]
    seed_everything(seed)
    streams = recovery.make_streams(seed)
    model = create_experiment_model(config["dataset"], seed).to(device)
    optimizer = torch.optim.SGD(model.parameters(), **config["optimizer"])
    latest = work / "latest.pt"
    start = epochs.timestamp(device)
    sampler, loss_fn = baselines.prepare(config["method"], train.labels, config["fit_counts"],
                                         streams["sampling"], device)
    prep_seconds = epochs.timestamp(device) - start if config["method"] != "ce" else 0.0
    if resume and latest.exists():
        try:
            state = recovery.restore(latest, config, model, optimizer, streams, device)
            if isinstance(loss_fn, ReverseSoftmax):
                loss_fn.restore(state["reverse_margin"])
        except torch.cuda.OutOfMemoryError:
            raise
        except (KeyError, TypeError, IndexError, ValueError, RuntimeError) as exc:
            raise recovery.InvalidCheckpoint(str(exc)) from exc
    else:
        if resume:
            # A session can stop before epoch one has committed.
            if json.loads((work / "config.json").read_text())["config"] != config:
                raise recovery.InvalidCheckpoint("Incompatible settings before first epoch")
        state = dict(config=config, environment=recovery.environment(device), epoch=0,
                     parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     preparation_seconds=prep_seconds, peak_gpu_bytes=None, history=[])
        state["draw_counts"] = torch.zeros(len(train), dtype=torch.int64)
        atomic_write_json(work / "config.json", dict(config=config, environment=state["environment"]))

    try:
        for epoch in range(state["epoch"] + 1, config["epochs"] + 1):
            loader = epochs.batches(train, config["workers"], streams, sampler, config["batch_size"])
            with closing(loader):
                row = epochs.train_epoch(model, optimizer, loader, device, epoch, config, loss_fn,
                                         train, state["draw_counts"])
            if isinstance(loss_fn, ReverseSoftmax):
                state["reverse_margin"] = loss_fn.margin
            if config["partition"] == "validation":
                logits, seconds = epochs.validate(model, held, device, row)
                if epoch == config["epochs"]:
                    # Reuse this pass for reporting, including after interruption.
                    state["logits"] = torch.from_numpy(logits)
                    state["inference_seconds"] = seconds
                    row["inference_seconds"] = seconds
            if config["partition"] in FOLDS and epoch == config["epochs"]:
                logits, state["inference_seconds"] = epochs.inference(model, held, device)
                state["logits"] = torch.from_numpy(logits)
            if diagnostics.measure_gap(config["partition"], epoch, config["epochs"]):
                held_scores = row if config["partition"] == "validation" else epochs.compute_metrics(
                    logits, held.labels, held.retained_counts)
                epochs.record_gap(model, train, held_scores, device, row)
            if device.type == "cuda":
                state["peak_gpu_bytes"] = max(state["peak_gpu_bytes"] or 0,
                                              torch.cuda.max_memory_allocated(device))
            state["epoch"] = epoch
            state["history"].append(row)
            with timed(work, "checkpoint"):
                recovery.save_epoch(latest, model, optimizer, streams, device, state)
            if progress is not None:
                progress(row)
            else:
                print(f"Epoch {epoch}/{config['epochs']} loss={row['loss']:.4f}", flush=True)
    except FloatingPointError as exc:
        atomic_write_json(work / "failure.json", dict(failure=str(exc), history=state["history"],
                                                          **getattr(exc, "details", {})))
        if held is not None:
            report(root, held, state, failure=str(exc))
        raise

    state["classifier"] = diagnostics.classifier_stats(model)
    atomic_write_json(work / "classifier.json", state["classifier"])
    atomic_write_json(work / "history.json", state["history"])
    atomic_write_json(work / "costs.json", costs(state))
    with timed(work, "checkpoint"):
        recovery.save_epoch(work / "final.pt", model, optimizer, streams, device, state)
    if held is not None:
        report(root, held, state, state["logits"].numpy())
    return work / "final.pt"


def evaluate_test(work, root, folder, config, device):
    state = recovery.read_checkpoint(work / "final.pt", config, complete=True)
    model = create_experiment_model(config["dataset"], config["seed"])
    model.load_state_dict(state["model_state_dict"])
    test = prepare.load_test(folder, config["dataset"])
    if state["config"]["fit_counts"] != test.retained_counts.tolist():
        raise ValueError("Full-pool counts disagree with prepared metadata")
    logits, state["inference_seconds"] = epochs.inference(model.to(device), test, device)
    return report(root, test, state, logits)


def run(folder, output, dataset, *, budget, partition, seed, workers=0,
        device="cpu", strict=False, resume=False, test=False, method="ce",
        recipe=None, epoch_count=None, progress=None):
    if method not in baselines.METHODS:
        raise ValueError("Choose a training method. Derive LA from saved CE predictions.")
    custom = epoch_count is not None and budget == f"custom-{epoch_count}"
    if dataset not in prepare.CLASSES or partition not in PARTITIONS or (budget not in BUDGETS and not custom):
        raise ValueError("Unknown dataset, partition or budget")
    if epoch_count is not None and (type(epoch_count) != int or epoch_count < 1):
        raise ValueError("Invalid epoch count")
    if partition != "validation" and budget == "short":
        raise ValueError("Folds and full-pool fits require the full budget")
    if test and (partition != "full" or resume):
        raise ValueError("Test evaluation requires a completed full-pool fit")
    if type(seed) is not int or not 0 <= seed < 2**32 or type(workers) is not int or workers < 0:
        raise ValueError("Invalid seed or worker count")
    device = resolve_device(device)
    root = Path(output) / "reports"
    identity = Path(dataset) / budget / method / f"seed{seed}"
    work = Path(output) / "fits" / identity / partition
    result = root / identity / ("test" if test else partition)
    if result.exists():
        raise FileExistsError(result)
    if test:
        size, hashes = prepare.retained_identity(folder, dataset)
    else:
        train, held = partitions(folder, dataset, partition)
        size, hashes = len(train), train.source_hashes
    recipe = recipe or {}
    batch_size = recipe.get("batch_size", epochs.BATCH_SIZE)
    config = dict(diagnostics=True, dataset=dataset, classes=prepare.CLASSES[dataset], method=method,
                  partition=partition, budget=budget, epochs=epoch_count or BUDGETS[budget],
                  seed=seed, workers=workers, strict=strict, source_hashes=hashes,
                  training_size=size, batch_size=batch_size, evaluation_batch_size=epochs.EVAL_BATCH_SIZE,
                  updates_per_epoch=math.ceil(size / batch_size),
                  optimizer=dict(lr=recipe.get("learning_rate", epochs.BASE_LR),
                                 momentum=recipe.get("momentum", 0.9), weight_decay=recipe.get("weight_decay", 0.0005),
                                 dampening=0, nesterov=False),
                  schedule="linear_5pct_max5epochs_cosine")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(strict)
        if test:
            return evaluate_test(work, root, folder, config, device)
        config["fit_counts"] = baselines.fit_counts(train.labels, config["classes"])
        return fit(work, root, train, held, config, device, resume, progress)
    finally:
        torch.set_deterministic_debug_mode(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=prepare.CLASSES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=baselines.METHODS, default="ce")
    parser.add_argument("--budget", required=True, choices=BUDGETS)
    parser.add_argument("--partition", required=True, choices=PARTITIONS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strict", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--test", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
