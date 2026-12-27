"""Run a matched experiment locally or through the Kaggle launcher."""

import argparse
import gc
import json
import sys
from pathlib import Path
from time import monotonic

import torch

from pipeline import prepare
from pipeline.evaluation.adjust import derive_la
from pipeline.experiments import config, storage, summary
from pipeline.experiments.progress import Paused, TrainingLog
from pipeline.runtime import atomic_write_json, file_sha256, resolve_device
from pipeline.training import experiment, recovery


def train(job, folder, device, resume, verbosity, log=None):
    s = job.settings
    start = monotonic()

    def progress(row):
        nonlocal first
        epoch = row["epoch"]
        if first is None:
            first = epoch - 1
        remaining = (monotonic() - start) * (s["epochs"] - epoch) / (epoch - first)
        if log:
            log.epoch(job, row, remaining)
            return
        if verbosity == "quiet" or (verbosity != "verbose" and not sys.stdout.isatty()):
            return
        print(f"\r{job.label} {epoch}/{s['epochs']} loss {row['loss']:.4f} ETA {remaining:.0f}s",
              end="\n" if verbosity == "verbose" else "\r", flush=True)

    first = None
    experiment.run(folder, job.folder, s["dataset"], budget=s["budget"], partition=s["partition"],
                   seed=s["seed"], workers=s["workers"], strict=s["strict"], device=device,
                   method=s["method"], resume=resume, recipe=s["recipe"], epoch_count=s["epochs"],
                   progress=progress)


def process(job, ce, state, folder, device, verbosity, revision, frozen=None, log=None):
    if state in ("completed", "blocked", "failed", "pruned"):
        return
    if not (job.folder / "identity.json").exists():
        storage.save_once(job.folder / "identity.json",
                          dict(settings=job.settings, revision=revision, environment=recovery.environment(device)))
    if ce:
        s = job.settings
        derive_la(ce.folder / "reports", s["dataset"], s["budget"], s["seed"], s["partition"],
                  destination=job.folder / "reports")
        return
    if frozen:
        settings = storage.load(frozen.work / "config.json")["config"]
        experiment.evaluate_test(frozen.work, job.folder / "reports", folder, settings, device)
        return
    try:
        train(job, folder, device, state != "pending", verbosity, log)
        return
    except FloatingPointError as exc:
        reason = str(exc)
    except torch.cuda.OutOfMemoryError:
        reason = "CUDA out of memory"
    atomic_write_json(job.folder / "failure.json", {"failure": reason})
    if reason == "CUDA out of memory":
        gc.collect()
        torch.cuda.empty_cache()
        torch.empty(1, device=device)
        torch.cuda.synchronize(device)


def record(out, job, status, elapsed, previous):
    state, reason = status
    event = dict(job=job.label, state=state, reason=reason, elapsed=elapsed, previous=previous)
    with (out / "events.jsonl").open("a") as stream:
        print(json.dumps(event), file=stream)
    text = "skipped" if state == previous == "completed" else state
    if state == "completed" and job.report.exists():
        scores = storage.load(job.report / "metrics.json")
        text += f" BA {scores['balanced_accuracy']:.2%} Tail {scores['tail_recall']:.2%}"
    print(f"{job.label} | {text} {reason} | {elapsed:.1f}s", flush=True)


def execute(plan, folder, output, label, *, device="cpu", methods=None, seeds=None,
            verbosity="normal", remote=None, frozen=None, pause_ce=False, log_progress=False):
    selected = config.expand(plan, methods, seeds)
    if ("test" in plan["partitions"]) != bool(frozen):
        raise ValueError("Official test requires explicit frozen checkpoints")
    if pause_ce and (plan["stage"] != "screening" or selected != [("ce", 0, "validation")]):
        raise ValueError("Pause requires screening with only CE selected")
    device = resolve_device(device)
    out = storage.experiment_dir(output, label)
    tasks = storage.jobs(output, plan)
    storage.save_once(out / "plan.json", plan)
    if remote:
        remote.start(label, plan, tasks, out)
    log = TrainingLog(out, remote, pause_ce) if remote or log_progress or pause_ce else None
    statuses = {key: job.inspect() for key, job in tasks.items()}
    for key, (state, reason) in statuses.items():
        if state == "blocked":
            if log:
                log.write(tasks[key], "error: invalid stored run")
                log.flush()
            raise recovery.InvalidCheckpoint(f"{tasks[key].label}: {reason}")
    if any(status[0] == "pruned" for status in statuses.values()):
        raise ValueError("This experiment was pruned. Its retained summary is read-only.")
    failed = {key[0] for key, status in statuses.items() if status[0] == "failed"}
    data = summary.summarize(plan, tasks, statuses, out)
    for index, key in enumerate(selected, 1):
        method, seed, part = key
        job = tasks[key]
        state, detail = statuses[key]
        ce = None
        if method == "la":
            ce = tasks["ce", seed, part]
            if statuses["ce", seed, part][0] != "completed":
                statuses[key] = ("blocked", "matching CE unavailable")
        if method in failed and state in ("pending", "interrupted"):
            statuses[key] = ("blocked", "variant failed")
        if statuses[key][0] == "blocked":
            if log:
                log.write(job, "blocked: " + statuses[key][1])
                log.flush()
            record(out, job, statuses[key], 0, state)
            continue
        if log and state == "pending" and not ce and not frozen:
            log.write(job, "starting")
        if state in ("interrupted", "report"):
            if log:
                log.write(job, f"resuming after {detail}")
                if detail == "before first epoch":
                    log.write(job, "warning: no saved epoch, starting from the beginning")
            print(f"{job.label} | resuming {detail}")
        print(f"[{index}/{len(selected)}] ", end="", flush=True)
        start = monotonic()
        try:
            source = frozen[method, seed, "full"] if frozen and not ce else None
            process(job, ce, state, folder, device, verbosity, plan["revision"], source, log)
            status = job.inspect() if state not in ("completed", "failed") else statuses[key]
            if status[0] == "blocked":
                raise recovery.InvalidCheckpoint(status[1])
            statuses[key] = status
        except Paused:
            statuses[key] = job.inspect()
            record(out, job, statuses[key], monotonic() - start, state)
            return statuses
        except Exception as exc:
            record(out, job, ("error", str(exc)), monotonic() - start, state)
            if log and not log.delivery_failed:
                log.write(job, f"error: {type(exc).__name__}")
                log.flush()
            raise
        if log and state != status[0]:
            log.write(job, status[0] + (f" {status[1]}" if status[0] == "failed" else ""))
        record(out, job, status, monotonic() - start, state)
        if status[0] == "failed":
            failed.add(method)
        if status[0] not in ("completed", "failed"):
            continue
        if status[0] == "completed" and (job.work / "final.pt").exists():
            storage.save_once(job.folder / "final.json", {"sha256": file_sha256(job.work / "final.pt")})
            (job.work / "latest.pt").unlink(missing_ok=True)
        if state != status[0]:
            data = summary.summarize(plan, tasks, statuses, out)
            if data["split"] == "cv":
                for row in data["runs"]:
                    if (row["method"], row["seed"], row["partition"]) == (method, seed, "cv"):
                        print(f"{method} seed{seed} pooled BA {row['balanced_accuracy']:.2%} Tail {row['tail_recall']:.2%}")
        if remote:
            remote.publish(label, job, out)
    summary.display(data)
    for key, (state, reason) in statuses.items():
        if state in ("failed", "blocked"):
            print(tasks[key].label, state, reason)
    return statuses


def main(argv=None, remote=None, *, pause_ce=False, log_progress=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/managed"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quiet", action="store_true")
    mode.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    plan = config.resolve(args.config, args.workers, args.strict)
    config.expand(plan, args.methods, args.seeds)
    dataset = plan["dataset"]
    folder = args.folder or Path("data/prepared") / f"{dataset}_if{prepare.FACTOR}"
    train, _ = prepare.load_train_validation(folder, dataset)
    plan.update(source_hashes=train.source_hashes, revision=storage.revision())
    verbosity = "quiet" if args.quiet else "verbose" if args.verbose else "normal"
    return execute(plan, folder, args.output, args.name or args.config.stem,
                   device=args.device, methods=args.methods, seeds=args.seeds,
                   verbosity=verbosity, remote=remote, pause_ce=pause_ce, log_progress=log_progress)


if __name__ == "__main__":
    main()
