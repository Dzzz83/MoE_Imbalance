import json
import os
from pathlib import Path

import pytest

from pipeline import run
from pipeline.experiments import config, publication, storage
from pipeline.runtime import file_sha256
from scripts.kaggle_experiment import checkout, git, publish_timings


class LocalAssets:
    def __init__(self):
        self.data = {}

    def upload_file(self, job, path):
        key = file_sha256(path)
        self.data[key] = path.read_bytes()
        return dict(sha256=key)

    def download(self, asset, path):
        path.write_bytes(self.data[asset["sha256"]])


def commit(repo):
    git(repo, "add", "note")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "test")


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "git"
    folder.mkdir()
    git(folder, "init", "-b", "master")
    (folder / "note").write_text("a")
    commit(folder)
    return folder


def session(repo, tmp, label):
    tmp.mkdir()
    return checkout(str(repo), tmp, label, os.environ)


def test_two_sessions(repo, tmp_path, small_fit, monkeypatch):
    assets = LocalAssets()
    src, results = session(repo, tmp_path / "first", "screen")
    cfg = config.resolve("configs/experiments/screening.yaml")
    cfg.update(dataset="cifar10", revision=storage.revision(src),
               source_hashes=dict(train="train", validation="validation"))
    run.execute(cfg, tmp_path, tmp_path / "one", "screen", methods=["ce"],
                remote=publication.Publisher(results, assets))
    assert len(assets.data) == 2
    source = Path(__file__).resolve().parents[1]
    local = tmp_path / "one" / "experiments" / "screen"
    (local / "error.log").write_text("private")
    publish_timings(source, results, os.environ, ["screen"], tmp_path / "one")
    timing_dir = "managed/experiments/screen/timings"
    path = git(repo, "ls-tree", "-r", "--name-only", "results", timing_dir)
    record = json.loads(git(repo, "show", "results:" + path))
    assert record["publication"][-1]["operation"] == "publish ce seed0 validation"
    assert len(record["checkpoints"]["ce seed0 validation"]) == cfg["epochs"] + 1
    assert record["reused"] == []
    assert not list(results.rglob("error.log"))
    (repo / "note").write_text("b")
    commit(repo)
    pinned, results = session(repo, tmp_path / "second", "screen")
    assert storage.revision(pinned) == cfg["revision"] != storage.revision(repo)
    new, _ = session(repo, tmp_path / "new", "next")
    assert storage.revision(new) == storage.revision(repo)
    reference = run.execute(cfg, tmp_path, tmp_path / "control", "screen")
    train = run.train
    def observe(job, *args):
        assert job.settings["method"] != "ce"
        train(job, *args)
    monkeypatch.setattr(run, "train", observe)
    states = run.execute(cfg, tmp_path, tmp_path / "two", "screen",
                         remote=publication.Publisher(results, assets))
    assert states == reference
    publish_timings(source, results, os.environ, ["screen"], tmp_path / "two")
    other, = set((results / timing_dir).glob("*.json")) - {results / path}
    assert storage.load(other)["reused"] == ["ce seed0 validation"]
    assert storage.load(results / path) == record
    for left, right in zip(storage.jobs(tmp_path / "two", cfg).values(),
                           storage.jobs(tmp_path / "control", cfg).values()):
        assert storage.load(left.report / "metrics.json") == storage.load(right.report / "metrics.json")
    assert not list(results.rglob("*.pt")) and not list(results.rglob("*.npz"))
    assert len(list(results.rglob("published.json"))) == 5


def test_retries_and_pending(repo, tmp_path, small_fit, monkeypatch):
    src, results = session(repo, tmp_path / "first", "screen")
    cfg = config.resolve("configs/experiments/screening.yaml")
    cfg.update(dataset="cifar10", revision=storage.revision(src),
               source_hashes=dict(train="train", validation="validation"))
    remote = publication.Publisher(results, LocalAssets())
    delays = []
    monkeypatch.setattr(publication.time, "sleep", delays.append)
    push = publication.push
    def outage(checkout, paths):
        if any(p.name == "published.json" for p in paths):
            raise publication.TransientError()
        push(checkout, paths)
    monkeypatch.setattr(publication, "push", outage)
    with pytest.raises(publication.TransientError):
        run.execute(cfg, tmp_path, tmp_path, "screen", remote=remote)
    assert delays == [1, 2, 4]
    assert len(list((tmp_path / "runs").rglob("final.pt"))) == 1
    monkeypatch.setattr(publication, "push", push)
    monkeypatch.setattr(run, "train", lambda *args: pytest.fail("retrained"))
    run.execute(cfg, tmp_path, tmp_path, "screen", methods=["la"], remote=remote)
    assert len(list(results.rglob("published.json"))) == 2
    with pytest.raises(PermissionError):
        publication.retry(lambda: (_ for _ in ()).throw(PermissionError()))
    assert len(delays) == 3


def test_branch_conflict_preserves_other_work(repo, tmp_path):
    first, left = session(repo, tmp_path / "left", "x")
    second, right = session(repo, tmp_path / "right", "y")
    (left / "record").write_text("original")
    (right / "record").write_text("other")
    publication.push(left, [left / "record"])
    with pytest.raises(RuntimeError, match="advanced"):
        publication.push(right, [right / "record"])
    assert git(repo, "show", "results:record") == "original"


def test_selective_assets_and_download_validation(repo, tmp_path, small_fit, monkeypatch):
    src, results = session(repo, tmp_path / "source", "trial")
    cfg = config.resolve("configs/experiments/screening.yaml")
    cfg.update(dataset="cifar10", revision=storage.revision(src), methods=["trial"],
               variants={"trial": "bs"}, source_hashes=dict(train="train", validation="validation"))
    assets = LocalAssets()
    run.execute(cfg, tmp_path, tmp_path / "one", "trial", remote=publication.Publisher(results, assets))
    assert len(assets.data) == 1
    restored = run.execute(cfg, tmp_path, tmp_path / "two", "trial", remote=publication.Publisher(results, assets))
    assert restored["trial", 0, "validation"][0] == "completed"
    assert not list((tmp_path / "two").rglob("*.pt"))
    job, = storage.jobs(tmp_path / "two", cfg).values()
    (job.report / "metrics.json").write_text("{}")
    assert job.inspect()[0] == "blocked"


def test_missing_pin_stops_launch(repo, tmp_path):
    _, results = session(repo, tmp_path / "initial", "study")
    path = results / "managed/experiments/study/plan.json"
    storage.save_once(path, {"revision": "d" * 40})
    publication.push(results, [path])
    with pytest.raises(RuntimeError, match="pinned revision"):
        session(repo, tmp_path / "later", "study")


def test_asset_api_uses_auth_and_skips_existing_upload(monkeypatch, tmp_path):
    from types import SimpleNamespace

    path = tmp_path / "predictions.npz"
    path.write_bytes(b"example")
    assets = publication.Assets("org/project", "private", "a" * 40)
    checksum = file_sha256(path)
    def get(method, url, **kwargs):
        assert method == "GET" and "private" not in url
        assert kwargs["headers"]["Authorization"] == "Bearer private"
        data = {"assets": [dict(id=4, name=checksum + ".npz", size=7, state="uploaded")]}
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                               json=lambda: data, content=b"bad")
    monkeypatch.setattr(publication.requests, "request", get)
    record = assets.upload_file(SimpleNamespace(key="ce/abc"), path)
    assert record["id"] == 4
    with pytest.raises(ValueError, match="checksum"):
        assets.download(record, tmp_path / "copy")


def test_progress_pause_retry_and_resume(repo, tmp_path, small_fit, monkeypatch):
    import torch

    src, results = session(repo, tmp_path / "checkout", "check")
    plan = config.resolve("configs/experiments/screening.yaml")
    plan.update(dataset="cifar10", epochs=10, revision=storage.revision(src),
                source_hashes=dict(train="train", validation="validation"))
    remote = publication.Publisher(results, LocalAssets())
    root = tmp_path / "run"
    args = plan, tmp_path, root, "check"
    pushes = []
    original = publication.push

    def observe(folder, paths):
        if len(paths) == 1 and paths[0].name == "training.log":
            pushes.append(paths[0].read_text().splitlines()[-1])
            if len(pushes) == 1:
                raise publication.TransientError()
        original(folder, paths)

    monkeypatch.setattr(publication, "push", observe)
    monkeypatch.setattr(publication.time, "sleep", lambda _: None)
    key = "ce", 0, "validation"
    paused = run.execute(*args, methods=["ce"], remote=remote, pause_ce=True)
    assert paused[key] == ("interrupted", "epoch 5")
    assert not list(results.rglob("published.json")) and not remote.assets.data
    path = "results:managed/experiments/check/training.log"
    first = git(repo, "show", path)
    assert first.count("epoch 1/") == 1 and first.endswith("paused")
    source = Path(__file__).resolve().parents[1]
    publish_timings(source, results, os.environ, ["check"], root)
    snapshot, = (results / "managed/experiments/check/timings").glob("*.json")
    assert len(storage.load(snapshot)["checkpoints"]["ce seed0 validation"]) == 5
    _, checkout2 = session(repo, tmp_path / "resume", "check")
    run.execute(*args, methods=["ce"], remote=publication.Publisher(checkout2, remote.assets))
    log = git(repo, "show", path)
    assert log.startswith(first) and "resuming after epoch 5" in log
    assert [line.split("epoch ")[1].split("/")[0] for line in pushes] == ["1", "1", "3", "5", "10"]
    job = storage.jobs(root, plan)[key]
    assert [row["epoch"] for row in storage.load(job.work / "history.json")] == list(range(1, 11))
    assert len((job.work / "timings.jsonl").read_text().splitlines()) == 11
    publish_timings(source, checkout2, os.environ, ["check"], root)
    updated, = (checkout2 / "managed/experiments/check/timings").glob("*.json")
    assert updated.name == snapshot.name
    assert len(storage.load(updated)["checkpoints"]["ce seed0 validation"]) == 11
    control = tmp_path / "control"
    run.execute(plan, tmp_path, control, "control", methods=["ce"])
    def weights(root):
        path = storage.jobs(root, plan)[key].work / "final.pt"
        return torch.load(path, weights_only=True)["model_state_dict"]
    torch.testing.assert_close(weights(root), weights(control), rtol=0, atol=0)
