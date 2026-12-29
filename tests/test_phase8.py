import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline import run
from pipeline.experiments import config, storage
from pipeline.runtime import atomic_write_json
from pipeline.training import epochs, recovery
from scripts import check_cifar, kaggle_experiment
from scripts.benchmark_diagnostics import benchmark
from scripts.compare_budgets import compare


def screening():
    return dict(config.resolve("configs/experiments/screening.yaml"), dataset="cifar10",
                revision="local", source_hashes=dict(train="train", validation="validation"))


def test_checker_and_benchmark(images, monkeypatch):
    train, held = images(10, "train"), images(10, "validation")
    check_cifar.check_training(train, held)
    result = benchmark(train, torch.device("cpu"), steps=1)
    assert result["with_seconds"] > 0 and result["without_seconds"] > 0
    monkeypatch.setattr(check_cifar, "compute_metrics", lambda *a: dict(balanced_accuracy=1, tail_recall=0))
    with pytest.raises(AssertionError):
        check_cifar.check_metrics(np.eye(10), held)
    with pytest.raises(AssertionError):
        check_cifar.check_loss("bs", torch.nn.CrossEntropyLoss(), torch.zeros(1, 10),
                               torch.tensor([0]), np.arange(1, 11))


def test_corruption_stops_before_next_method(tmp_path, small_fit):
    cfg = screening()
    run.execute(cfg, tmp_path, tmp_path, "check", methods=["ce"])
    jobs = storage.jobs(tmp_path, cfg)
    (jobs["ce", 0, "validation"].work / "final.pt").write_bytes(b"bad")
    assert jobs["ce", 0, "validation"].inspect()[0] == "blocked"
    with pytest.raises(recovery.InvalidCheckpoint):
        run.execute(cfg, tmp_path, tmp_path, "check", log_progress=True)
    assert jobs["bs", 0, "validation"].inspect()[0] == "pending"
    assert "invalid stored run" in (tmp_path / "experiments/check/training.log").read_text()


def test_evaluation_failure_blocks_only_dependent_jobs(tmp_path, small_fit, monkeypatch):
    original = epochs.predict
    def broken(*args):
        monkeypatch.setattr(epochs, "predict", original)
        raise FloatingPointError("Nonfinite evaluation logits")
    monkeypatch.setattr(epochs, "predict", broken)
    states = run.execute(screening(), tmp_path, tmp_path, "check", log_progress=True)
    assert [v[0] for v in states.values()] == ["failed", "blocked", "completed", "completed", "completed"]
    assert "Nonfinite evaluation logits" in (tmp_path / "experiments/check/training.log").read_text()


def test_matching_budget_report(tmp_path):
    paths = tmp_path / "short", tmp_path / "long"
    for path, epochs_count in zip(paths, (50, 200)):
        path.mkdir()
        plan = dict(screening(), epochs=epochs_count)
        atomic_write_json(path / "plan.json", plan)
        rows = [dict(method=m, seed=0, balanced_accuracy=.4, tail_recall=.2 if m == "bs" else .1)
                for m in plan["methods"]]
        atomic_write_json(path / "summary.json", dict(split="validation", matched=[0], runs=rows))
    assert "200 mean tail_recall | bs 20.00 (+10.00)" in list(compare(*paths))[-1]
    atomic_write_json(paths[1] / "plan.json", dict(plan, source_hashes={}))
    with pytest.raises(ValueError, match="source_hashes"):
        list(compare(*paths))


def test_launcher_silences_all_processes(monkeypatch, tmp_path):
    secrets = SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda key: "secret"))
    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets)
    monkeypatch.setattr(kaggle_experiment, "checkout", lambda *args: (tmp_path, tmp_path))
    commands = []
    def capture(cmd, **kw):
        assert kw["stdout"] == kw["stderr"] == subprocess.DEVNULL and kw["check"]
        commands.append(cmd)
    monkeypatch.setattr(subprocess, "run", capture)
    kaggle_experiment.launch("owner/repo", "screening", methods=["ce"], pause_ce=True, benchmark=True)
    assert len(commands) == 3 and "secret" not in str(commands)
    assert commands[2][2] == kaggle_experiment.TIMING_UPLOAD
    options = json.loads(commands[1][-1])
    assert options["pause_ce"] and options["benchmark"]


def test_training_and_validation_reject_nonfinite_logits(images):
    from pipeline.evaluation.metrics import predict

    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    with torch.no_grad():
        model[1].bias.fill_(float("inf"))
    train = images(10, "train")
    batches = epochs.batches(train, 0, recovery.make_streams(0))
    with pytest.raises(FloatingPointError, match="training logits"):
        epochs.train_epoch(model, torch.optim.SGD(model.parameters(), lr=.1), batches,
                           torch.device("cpu"), 1, dict(classes=10, updates_per_epoch=1, epochs=50))
    with pytest.raises(FloatingPointError, match="evaluation logits"):
        predict(model, images(10, "validation"))
