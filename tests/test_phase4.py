import json

import numpy as np
import pytest
import torch

from pipeline import prepare
from pipeline.evaluation.adjust import derive_la
from pipeline.training import epochs, experiment, recovery


def test_schedule_and_counts():
    for total, peak in [(500, 25), (2000, 50), (51, 3)]:
        rates = [epochs.learning_rate(i, 10, total) for i in range(1, total + 1)]
        assert rates[0] == pytest.approx(.1 / peak)
        assert rates[peak - 1] == .1 and rates[-1] == 0
        assert np.all(np.diff(rates[:peak]) > 0)
        assert np.all(np.diff(rates[peak - 1:]) < 0)
    counts = epochs.sampling_counts(np.array([0, 1, 1, 1]), [3, 4, 4, 5], 3)
    assert counts == dict(draws=[1, 3, 0], unique=[1, 2, 0], repeats=[0, 1, 0])


@pytest.mark.parametrize("workers", [0, 2])
def test_streams_and_consumed_draws(workers, monkeypatch, images):
    monkeypatch.setattr(epochs, "BATCH_SIZE", 8)
    data = images(10, "train")
    reference = list(epochs.batches(data, workers, recovery.make_streams(0)))
    streams = recovery.make_streams(0)
    loader = epochs.batches(data, workers, streams)
    for expected in reference:
        torch.rand(12)
        torch.rand(9, generator=streams["method"])
        torch.testing.assert_close(next(loader), expected, rtol=0, atol=0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10))
    row = epochs.train_epoch(model, torch.optim.SGD(model.parameters(), lr=.1),
                             epochs.batches(data, workers, streams, sampler=[1] * 80),
                             torch.device("cpu"), 1, dict(epochs=2, classes=10, updates_per_epoch=2))
    assert row["optimizer_updates"] == 2 and row["samples_processed"] == 16
    assert row["sampling"]["repeats"][1] == 15


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("workers,method", [(0, "ce"), (2, "ce"), (0, "ros"), (0, "wce"), (0, "bs"),
                                            (0, "bs125"), (0, "reverse")])
def test_recovery(small_fit, workers, method, monkeypatch):
    small_fit["method"] = method
    small_fit["workers"] = workers
    expected = load(experiment.run(**small_fit))
    small_fit["output"] /= "retry"
    original = epochs.train_epoch

    def interrupt(*args):
        if args[4] == 2:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(epochs, "train_epoch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        experiment.run(**small_fit)
    monkeypatch.setattr(epochs, "train_epoch", original)
    with pytest.raises(ValueError, match="Incompatible"):
        experiment.run(**dict(small_fit, strict=False), resume=True)
    final = experiment.run(**small_fit, resume=True)
    result = load(final)
    for key in ("model_state_dict", "optimizer", "logits"):
        torch.testing.assert_close(result[key], expected[key], rtol=0, atol=0)
    for actual, original in zip(result["history"], expected["history"], strict=True):
        assert actual["samples_processed"] == 13
        if method != "ros":
            assert actual["sampling"]["repeats"] == [0] * 10
        for key in [name for name in actual if name.endswith("_seconds")]:
            assert actual.pop(key) >= 0
            original.pop(key)
        assert actual == original
    folder = next(small_fit["output"].rglob("run.json")).parent
    costs = json.loads((folder / "run.json").read_text())["costs"]
    assert costs["optimizer_updates"] == 4 and costs["samples_processed"] == 26
    assert costs["training_seconds"] + costs["preparation_seconds"] == costs["preparation_and_training_seconds"]
    assert costs["peak_gpu_bytes"] is None
    scores = json.loads((folder / "metrics.json").read_text())
    for key in ("balanced_accuracy", "tail_recall", "head_recall", "medium_recall"):
        assert 0 <= scores[key] == result["history"][-1][key] <= 1
    with pytest.raises(FileExistsError):
        experiment.run(**small_fit)


def test_fold_and_full(small_fit, monkeypatch, images):
    small_fit.update(budget="full", partition="fold3", dataset="cifar100")
    monkeypatch.setattr(epochs, "BATCH_SIZE", 128)
    monkeypatch.setattr(prepare, "load_fold",
                        lambda folder, name, i: (images(100, "train"), images(100, f"fold{i}")))
    monkeypatch.setattr(prepare, "load_retained", lambda *args: images(100, "train"))
    seen = []
    predict = epochs.predict

    def spy(model, data, *args):
        seen.append(data.partition)
        return predict(model, data, *args)

    monkeypatch.setattr(epochs, "predict", spy)
    with pytest.raises(ValueError):
        experiment.run(**small_fit, test=True)
    fold = load(experiment.run(**small_fit))
    assert seen == ["fold3", "fit_evaluation"]
    derive_la(small_fit["output"] / "reports", "cifar100", "full", 0, "fold3")
    assert all("validation_loss" not in row for row in fold["history"])
    small_fit["partition"] = "full"
    hashes = images(100, "train").source_hashes
    monkeypatch.setattr(prepare, "retained_identity", lambda *args: (103, hashes))
    with pytest.raises(FileNotFoundError):
        experiment.run(**small_fit, test=True)
    final = experiment.run(**small_fit)
    assert seen == ["fold3", "fit_evaluation"]
    monkeypatch.setattr(prepare, "load_retained", lambda *args: pytest.fail("Opened training data"))
    with monkeypatch.context() as patch:
        patch.setattr(prepare, "retained_identity", lambda *args: (103, dict(hashes, train="other")))
        with pytest.raises(ValueError, match="Incompatible"):
            experiment.run(**small_fit, test=True)
    monkeypatch.setattr(prepare, "load_test", lambda *args: images(100, "test"))
    report = experiment.run(**small_fit, test=True)
    assert seen == ["fold3", "fit_evaluation", "test"] and final.is_file()
    assert (report / "predictions.npz").is_file()
    derive_la(small_fit["output"] / "reports", "cifar100", "full", 0, "test")
    assert seen == ["fold3", "fit_evaluation", "test"]


def test_failure(small_fit, monkeypatch):
    monkeypatch.setattr(epochs, "cross_entropy", lambda *args: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError):
        experiment.run(**small_fit)
    assert not list(small_fit["output"].rglob("final.pt"))
    assert not list(small_fit["output"].rglob("metrics.json"))
    assert json.loads(next(small_fit["output"].rglob("run.json")).read_text())["failure"]


def test_interrupted_report(small_fit, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(experiment, "save_run", interrupt)
        with pytest.raises(KeyboardInterrupt):
            experiment.run(**small_fit)
    monkeypatch.setattr(epochs, "train_epoch", lambda *args: pytest.fail("Retrained"))
    final = experiment.run(**small_fit, resume=True)
    assert final.exists()
    with np.load(next(small_fit["output"].rglob("predictions.npz"))) as report:
        np.testing.assert_array_equal(report["logits"], load(final)["logits"].numpy())


def test_four_fits_five_reports(small_fit, monkeypatch):
    from pipeline.evaluation.report import build_report

    starts, batches = [], []
    factory = experiment.create_experiment_model

    def trace_model(*args):
        model = factory(*args)
        starts.append(model.fc.weight.detach().clone())
        batches.append([])
        model.register_forward_pre_hook(lambda m, x: batches[-1].append(x[0].clone()) if m.training else None)
        return model

    monkeypatch.setattr(experiment, "create_experiment_model", trace_model)
    for method in ("ce", "wce", "bs", "ros"):
        final = experiment.run(**small_fit, method=method)
        assert load(final)["config"]["fit_counts"] == [2] * 3 + [1] * 7
    root = small_fit["output"] / "reports"
    ce = root / "cifar10/short/ce/seed0/validation"
    original = (ce / "predictions.npz").read_bytes()
    la = derive_la(root, "cifar10", "short", 0, "validation")
    assert len(starts) == 4 and len(list(root.rglob("run.json"))) == 5
    assert all(torch.equal(starts[0], start) for start in starts)
    for draws in batches[1:3]:
        torch.testing.assert_close(draws, batches[0], rtol=0, atol=0)
    assert all([len(batch) for batch in draws] == [8, 5, 8, 5] for draws in batches)
    assert (ce / "predictions.npz").read_bytes() == original
    assert json.loads((la / "history.json").read_text()) == []
    info = json.loads((la / "run.json").read_text())
    assert info["costs"]["training_seconds"] is None
    assert info["costs"]["adjustment_seconds"] >= 0
    assert info["ce_source"]["costs"]["optimizer_updates"] == 4
    with pytest.raises(FileExistsError):
        derive_la(root, "cifar10", "short", 0, "validation")
    report = build_report(root, small_fit["output"] / "comparison", dataset="cifar10",
                          budget="short", split="validation", candidate="bs",
                          baselines=["ce", "la", "ros", "wce"], figures=False)
    assert not (report / "joint.csv").exists()
