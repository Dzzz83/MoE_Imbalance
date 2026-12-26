import shutil

import pytest
import torch
import yaml

from pipeline import cleanup, run, status
from pipeline.experiments import config, storage
from pipeline.training import epochs, experiment


@pytest.fixture
def path(tmp_path):
    root = tmp_path / "configs"
    for sub in ("methods", "experiments"):
        (root / sub).mkdir(parents=True)
    shutil.copy("configs/training.yaml", root)
    shutil.copy("configs/methods/ce_reference.yaml", root / "methods")
    path = root / "experiments/demo.yaml"
    path.write_text("""dataset: cifar10
stage: custom
methods: [ce, la, ros, wce, bs, ce_reference]
epochs: 2
partition: validation
seeds: [0]
overrides: {batch_size: 8, learning_rate: 0.04}
""")
    return path


def plan(path, **changes):
    raw = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**raw, **changes}))
    return dict(config.resolve(path), source_hashes=dict(train="train", validation="validation"),
                revision=storage.revision())


@pytest.mark.parametrize("stage,n", [("screening", 4), ("verification", 12), ("confirmation", 60), ("final", 12)])
def test_expansion(stage, n):
    cfg = config.resolve(f"configs/experiments/{stage}.yaml")
    keys = config.expand(cfg)
    assert len([k for k in keys if k[0] != "la"]) == n
    assert keys[0][0] == "ce" and (stage == "final" or keys[1][0] == "la")
    assert set(k[1] for k in config.expand(cfg, ["ce"], [0])) == {0}
    with pytest.raises(ValueError):
        config.expand(cfg, seeds=[10])


@pytest.mark.parametrize("changes", [dict(methods=["la"]), dict(epochs=True), dict(seeds=[1, 1]),
                                  dict(partition="test"), dict(overrides={"batch_size": 0}),
                                  dict(overrides={"unknown": 2}), dict(stage="verification"),
                                  dict(optimizer="adam"), dict(methods=["../../test"])])
def test_invalid(path, changes):
    with pytest.raises(ValueError):
        plan(path, **changes)


def test_run_all(small_fit, path, tmp_path, monkeypatch):
    rates = []
    step = torch.optim.SGD.step
    def observe(self, *args, **kwargs):
        rates.append(self.param_groups[0]["lr"])
        return step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.SGD, "step", observe)
    args = [str(path), "--output", str(tmp_path), "--quiet"]
    states = run.main(args)
    assert len(states) == 6 and all(v[0] == "completed" for v in states.values())
    assert len(rates) == 20 and rates[::4] == [.04] * 5
    assert not list(tmp_path.rglob("latest.pt"))
    out = tmp_path / "experiments/demo"
    summary = storage.load(out / "summary.json")
    assert summary["matched"] == [0] and len(summary["joint"]) == 2
    assert all(r["target_met"] is None for r in summary["joint"])
    assert len(summary["paired"]) > 0
    assert len(list(tmp_path.rglob("final.pt"))) == 5
    assert status.main(["demo", "--output", str(tmp_path), "--summarize"]) == states
    assert run.main(args) == states and len(rates) == 20


def test_resume_and_rebuild(path, tmp_path, small_fit, monkeypatch):
    cfg = plan(path, methods=["ce", "la"])
    args = cfg, tmp_path, tmp_path, "demo"
    statuses = run.execute(*args, methods=["la"])
    assert statuses["la", 0, "validation"][0] == "blocked"
    original = epochs.train_epoch
    def interrupt(*args):
        if args[4] == 2:
            raise KeyboardInterrupt
        return original(*args)
    monkeypatch.setattr(epochs, "train_epoch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run.execute(*args)
    jobs = storage.jobs(tmp_path, cfg)
    ce, la = jobs.values()
    assert ce.inspect() == ("interrupted", "epoch 1")
    monkeypatch.setattr(epochs, "train_epoch", original)
    run.execute(*args, methods=["ce"])
    shutil.rmtree(ce.report)
    assert ce.inspect()[0] == "report"
    monkeypatch.setattr(epochs, "train_epoch", lambda *args: pytest.fail("retrained"))
    run.execute(*args)
    assert la.inspect()[0] == "completed"
    (ce.work / "final.pt").write_bytes(b"corrupt")
    assert ce.inspect()[0] == "blocked"


def test_reuse_cleanup_and_versions(path, small_fit, tmp_path, monkeypatch):
    cfg = plan(path, methods=["ce"])
    run.execute(cfg, tmp_path, tmp_path, "a")
    job, = storage.jobs(tmp_path, cfg).values()
    for change in (dict(code="other"), dict(source_hashes={"train": "other"}), dict(epochs=4)):
        changed, = storage.jobs(tmp_path, {**cfg, **change}).values()
        assert job.key != changed.key
    monkeypatch.setattr(experiment, "run", lambda *a, **k: pytest.fail("retrained"))
    run.execute(dict(cfg, seeds=[0, 1], revision="docs"), tmp_path, tmp_path, "b", seeds=[0])
    cleanup.clean(tmp_path, "a", "delete")
    assert job.inspect()[0] == "completed"
    cleanup.clean(tmp_path, "b", "prune")
    assert job.inspect()[0] == "pruned" and not (job.work / "final.pt").exists()
    assert (tmp_path / "experiments/b/summary.json").exists()


def test_scoped_failure(small_fit, path, tmp_path, monkeypatch):
    cfg = plan(path, methods=["ce", "la", "bs"], seeds=[0, 1])
    orig = experiment.run
    def fail_ce(*args, **kwargs):
        if kwargs["method"] == "ce":
            raise FloatingPointError("overflow")
        orig(*args, **kwargs)
    monkeypatch.setattr(experiment, "run", fail_ce)
    states = run.execute(cfg, tmp_path, tmp_path, "demo")
    assert [s[0] for s in states.values()] == ["failed", "blocked", "completed", "blocked", "blocked", "completed"]
    assert not storage.load(tmp_path / "experiments/demo/summary.json")["matched"]


def test_explicit_test_only(path, small_fit, tmp_path, monkeypatch, images):
    from pipeline import prepare, score

    path.write_text("stage: final\ndataset: cifar10\nmethods: [ce, la]\n")
    cfg = plan(path)
    def retained(*args):
        data = images(10, "train")
        return data
    monkeypatch.setattr(prepare, "load_retained", retained)
    args = cfg, tmp_path, tmp_path, "final"
    run.execute(*args, seeds=[0])
    monkeypatch.setattr(prepare, "retained_identity", lambda *args: (13, cfg["source_hashes"]))
    with pytest.raises(ValueError, match="Missing valid"):
        score.score("final", tmp_path, tmp_path)
    run.execute(*args)
    monkeypatch.setattr(prepare, "load_test", lambda *args: images(10, "test"))
    monkeypatch.setattr(prepare, "load_retained", lambda *args: pytest.fail("Read train"))
    states = score.score("final", tmp_path, tmp_path)
    assert len(states) == 6 and all(s[0] == "completed" for s in states.values())
    assert score.score("final", tmp_path, tmp_path) == states


def test_pruned_and_conflicting_identity(path, tmp_path, small_fit, monkeypatch):
    cfg = plan(path, methods=["ce"])
    job, = storage.jobs(tmp_path, cfg).values()
    storage.save_once(job.folder / "identity.json", {"settings": {"variant": "other"}})
    assert job.inspect()[0] == "blocked"
    with pytest.raises(ValueError, match="mismatched"):
        storage.save_once(tmp_path / "experiments/demo/plan.json", cfg)
        cleanup.clean(tmp_path, "demo", "delete")
    assert job.folder.exists()


def test_cv_summary_incomplete_and_pooled(path, tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from pipeline.evaluation.runs import save_run
    from pipeline.experiments import summary
    from pipeline.prepare import fold_membership

    cfg = plan(path, methods=["ce"], partition="cv")
    jobs = storage.jobs(tmp_path, cfg)
    states = dict.fromkeys(jobs, ("pending", ""))
    labels = np.repeat(np.arange(10), 6)
    folds = fold_membership(labels, 10)
    for i, (key, job) in enumerate(jobs.items()):
        ids = np.flatnonzero(folds == i)
        data = SimpleNamespace(dataset_name="cifar10", partition=key[2],
                               source_indices=ids, labels=labels[ids], retained_counts=np.bincount(labels),
                               source_hashes=cfg["source_hashes"])
        save_run(job.folder / "reports", data, method="ce", budget=cfg["budget"],
                 seed=0, logits=np.eye(10)[labels[ids]])
        states[key] = ("completed", "")
        output = summary.summarize(cfg, jobs, states, tmp_path)
        assert output["matched"] == ([0] if i == 4 else [])
    assert output["runs"][-1]["balanced_accuracy"] == 1


def test_seeds_are_paired_for_preliminary_summary(small_fit, path, tmp_path):
    cfg = plan(path, seeds=[0, 1])
    run.execute(cfg, tmp_path, tmp_path, "all", seeds=[0])
    run.execute(cfg, tmp_path, tmp_path, "all", methods=["ce"], seeds=[1])
    data = storage.load(tmp_path / "experiments/all/summary.json")
    assert data["matched"] == [0] and data["preliminary"] and len(data["missing"]) == 5
    assert all(r["n"] == 1 for r in data["methods"] if r["metric"] == "tail_recall")
    assert all(r["target_met"] is None and not r["complete"] for r in data["joint"])


def test_verbosity_preserves_measurements_and_quiet_output(path, tmp_path, small_fit, capsys):
    cfg = plan(path, methods=["ce"])
    rows = []
    for mode in ("quiet", "verbose"):
        root = tmp_path / mode
        run.execute(cfg, tmp_path, root, "demo", verbosity=mode)
        shown = capsys.readouterr().out
        assert ("loss " in shown) == (mode == "verbose")
        job, = storage.jobs(root, cfg).values()
        rows.append([{key: val for key, val in row.items() if not key.endswith("seconds")}
                     for row in storage.load(job.work / "history.json")])
    assert rows[0] == rows[1]


def test_screening_fit_reused_by_verification(tmp_path, small_fit):
    for stage in ("screening", "verification"):
        cfg = config.resolve(f"configs/experiments/{stage}.yaml")
        cfg.update(dataset="cifar10", revision=stage, source_hashes=dict(train="train", validation="validation"))
        run.execute(cfg, tmp_path, tmp_path, stage, seeds=[0], methods=["ce"])
    checkpoint, = tmp_path.rglob("final.pt")
    identity, = tmp_path.rglob("identity.json")
    assert storage.load(identity)["revision"] == "screening"


def test_out_of_memory_blocks_variant_and_unexpected_error_stops(small_fit, path, tmp_path, monkeypatch):
    cfg = plan(path, methods=["ce", "bs"], seeds=[0, 1])
    def fail(*args, **kwargs):
        if kwargs["method"] == "ce":
            raise torch.cuda.OutOfMemoryError()
        raise RuntimeError("unexpected")
    monkeypatch.setattr(experiment, "run", fail)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    with pytest.raises(RuntimeError, match="unexpected"):
        run.execute(cfg, tmp_path, tmp_path, "demo")
    jobs = storage.jobs(tmp_path, cfg)
    assert jobs["ce", 0, "validation"].inspect() == ("failed", "CUDA out of memory")
    assert jobs["ce", 1, "validation"].inspect()[0] == "pending"
