import json

import numpy as np
import pytest
import torch

from pipeline import prepare
from pipeline.evaluation import representation
from pipeline.evaluation.diagnostics import group_confusion
from pipeline.evaluation.metrics import compute_metrics
from pipeline.evaluation.report import build_report
from pipeline.training import diagnostics as diag
from pipeline.training import epochs, experiment, recovery


def test_stability_and_first_update():
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.data.copy_(torch.tensor([[3., 4.]]))
    monitor = diag.Stability(model, 2)
    for step, grad in enumerate(([3., 4.], [0., 1.]), 3):
        model.weight.grad = torch.tensor([grad])
        monitor.before_step(step, .1)
        if step == 3:
            model.weight.data.add_(torch.tensor([[0., 1.]]))
        monitor.after_step(step)
    values = monitor.summary(model)
    assert values["gradient_mean"] == 3 and values["gradient_std"] == 2
    assert values["gradient_max"] == 5 and values["sampled_update"] == 3
    assert values["relative_update"] == pytest.approx(.2)
    assert values["model_norm"] == pytest.approx(np.sqrt(34))


def test_sampling():
    labels = np.array([0, 0, 0, 0, 1])
    stats = diag.sampling_stats(labels, np.array([85, 5, 5, 5, 0]), 2)
    assert stats["coverage"] == [1, 0] and stats["exposure"] == [25, 0]
    assert stats["ess"] == [pytest.approx(10000 / 7300), None]
    assert stats["normalized_ess"] == [pytest.approx(2500 / 7300), None]
    assert stats["repetition_rate"] == [.96, None]


def test_equal_class_weight_and_ties():
    counts = np.arange(10, 0, -1)
    labels = np.r_[np.zeros(9, dtype=int), np.arange(10)]
    logits = np.eye(10)[labels]
    logits[labels == 1] = logits[0]
    logits[labels == 2] = np.eye(10)[9]
    logits[labels == 9] = 0
    scores = compute_metrics(logits, labels, counts)
    matrix = group_confusion(scores["confusion"], counts)
    np.testing.assert_allclose(matrix[0], [2/3, 0, 1/3])
    np.testing.assert_allclose(matrix[2], [1/3, 0, 2/3])
    assert scores["head_recall"] == pytest.approx(1/3)


def test_schedule_and_gap():
    for total in (50, 200):
        for part, expected in (("validation", 10), ("fold2", 1), ("full", 0)):
            assert sum(diag.measure_gap(part, i, total) for i in range(1, total+1)) == expected
    gap = diag.generalization(dict.fromkeys(diag.GAP_METRICS, .9), dict.fromkeys(diag.GAP_METRICS, .65))
    assert gap == dict.fromkeys(diag.GAP_METRICS, 25)


@pytest.mark.parametrize("quantity", ["training loss", "gradient norm", "parameter norm"])
def test_failure_protection(small_fit, monkeypatch, quantity):
    original = epochs.cross_entropy
    calls = 0

    def inject(logits, targets):
        nonlocal calls
        calls += 1
        loss = original(logits, targets)
        if calls == 3 and quantity == "training loss":
            return loss * float("nan")
        if calls == 3 and quantity == "gradient norm":
            loss.register_hook(lambda grad: grad * float("inf"))
        return loss

    step = torch.optim.SGD.step

    def update(self, *args, **kwargs):
        step(self, *args, **kwargs)
        if calls == 3 and quantity == "parameter norm":
            self.param_groups[0]["params"][0].data.fill_(float("nan"))

    monkeypatch.setattr(epochs, "cross_entropy", inject)
    monkeypatch.setattr(torch.optim.SGD, "step", update)
    with pytest.raises(FloatingPointError):
        experiment.run(**small_fit)
    folder = next(small_fit["output"].rglob("failure.json")).parent
    failure = json.loads((folder / "failure.json").read_text())
    assert (failure["quantity"], failure["epoch"], failure["update"]) == (quantity, 2, 3)
    assert torch.load(folder / "latest.pt", weights_only=True)["epoch"] == 1
    assert not (folder / "final.pt").exists()


def test_training_parity(small_fit):
    train, held = prepare.load_train_validation(None, "cifar10")
    config = dict(epochs=2, updates_per_epoch=2, classes=10)
    device = torch.device("cpu")

    def replay(enabled):
        streams = recovery.make_streams(0)
        model = experiment.create_experiment_model("cifar10", 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        counts = torch.zeros(len(train), dtype=torch.long)
        rows = []
        for epoch in (1, 2):
            loader = epochs.batches(train, 0, streams)
            row = epochs.train_epoch(model, optimizer, loader, device, epoch,
                                     dict(config, diagnostics=enabled), train=train, cumulative=counts)
            logits, _ = epochs.validate(model, held, device, row)
            if enabled:
                rng = torch.get_rng_state()
                epochs.record_gap(model, train, row, device, row)
                assert torch.equal(torch.get_rng_state(), rng) and model.training
            rows.append(row)
        return rows, logits, model.state_dict()

    plain, before, weights = replay(False)
    monitored, after, updated = replay(True)
    np.testing.assert_array_equal(before, after)
    torch.testing.assert_close(weights, updated, rtol=0, atol=0)
    for a, b in zip(plain, monitored):
        assert a["sampling"]["draws"] == b["sampling"]["draws"]
        assert b["fit_evaluation_seconds"] >= 0
    assert monitored[-1]["cumulative_sampling"]["repeats"] == plain[0]["sampling"]["draws"]
    print("Paired CPU training seconds", [sum(r["training_seconds"] for r in rows)
                                          for rows in (plain, monitored)])


def test_report_and_probe(small_fit, monkeypatch):
    final = experiment.run(**small_fit)
    experiment.run(**small_fit, method="bs")
    root = small_fit["output"]
    args = dict(dataset="cifar10", budget="short", split="validation", candidate="bs", baselines=["ce"])
    folder = build_report(root / "reports", root / "summary", **args)
    assert not (folder / "figures").exists()
    for name in ("sampling_groups", "classifier", "stability", "group_confusion"):
        assert (folder / f"{name}.csv").stat().st_size > 100
    summary = (folder / "summary.md").read_text()
    assert "Never predicted" in summary and "Training health" in summary
    monkeypatch.setattr(representation, "load_train_validation", prepare.load_train_validation)
    path = representation.probe(final, root, root / "probe.json")
    result = json.loads(path.read_text())
    assert len(result["fit_norms"]["per_class"]) == 10
    assert 0 <= result["cosine_ncm"]["tail_recall"] <= 1
    with pytest.raises(FileExistsError):
        representation.probe(final, root, path)
    def wrong_source(*args):
        train, held = prepare.load_train_validation(*args)
        train.source_hashes["train"] = "modified"
        return train, held

    monkeypatch.setattr(representation, "load_train_validation", wrong_source)
    with pytest.raises(ValueError, match="disagree"):
        representation.probe(final, root, root / "invalid.json")
    pytest.importorskip("matplotlib")
    graphs = build_report(root / "reports", root / "plots", plots=["gaps", "sampling"], **args)
    assert len(list((graphs / "figures").glob("*.png"))) == 4
    assert not list((graphs / "figures").glob("*.pdf"))


def test_normalized_prototypes():
    features = torch.tensor([[100., 0.], [0., 1.], [-1., 0.]])
    scores = representation.prototype_scores(features, np.array([0, 0, 1]), torch.eye(2), 2)
    np.testing.assert_allclose(scores, [[2**-.5, -1], [2**-.5, 0]], atol=1e-6)
    with pytest.raises(ValueError, match="Zero"):
        representation.normalize(torch.zeros(1, 2))
