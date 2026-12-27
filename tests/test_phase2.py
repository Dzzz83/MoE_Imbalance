import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from pipeline.evaluation.compare import bootstrap, check_pair, pool
from pipeline.evaluation.metrics import class_groups, compute_metrics, predict
from pipeline.evaluation.report import build_report
from pipeline.evaluation.runs import Result, load_logits, save_run
from pipeline.prepare import fold_membership


@pytest.mark.parametrize("k", [10, 100])
def test_metrics_and_ties(k):
    counts = np.ones(k, dtype=int)
    groups = class_groups(counts)
    third = k // 3
    assert groups.tolist() == ["head"] * third + ["medium"] * (k - 2 * third) + ["tail"] * third
    labels = np.arange(k)
    logits = np.eye(k)
    logits[-1] = logits[0]
    m = compute_metrics(logits, labels, counts)
    assert m["confusion"][-1][0] == 1
    assert m["accuracy"] == m["balanced_accuracy"] == (k - 1) / k
    assert m["tail_recall"] == m["tail_precision"] == (third - 1) / third
    assert m["macro_f1"] == pytest.approx((k - 2 + 2 / 3) / k)
    assert m["top5_accuracy"] == (k - 1) / k
    assert m["cross_entropy"] == pytest.approx(np.log(np.e + k - 1) - (k - 1) / k)
    assert m["per_class"][-1]["never_predicted"]
    assert m["per_class"][-1]["precision"] == 0
    missing = compute_metrics(logits[:-1], labels[:-1], counts)
    assert not missing["complete"]
    assert missing["head_recall"] == 1
    assert missing["balanced_accuracy"] is missing["tail_recall"] is missing["macro_f1"] is None
    with pytest.raises(ValueError):
        compute_metrics(logits[:, :-1], labels, counts)
    with pytest.raises(ValueError):
        compute_metrics(logits, labels.astype(float), counts)
    logits[0, 0] = np.nan
    with pytest.raises(ValueError):
        compute_metrics(logits, labels, counts)


def test_imbalanced_validation_weights_classes_equally():
    # Three of four examples in the first Tail class are misclassified.
    labels = np.array([*range(10), 7, 7, 7])
    logits = np.eye(10)[[*range(10), 0, 0, 0]]
    scores = compute_metrics(logits, labels, np.arange(30, 0, -3))
    assert scores["accuracy"] == pytest.approx(10 / 13)
    assert scores["balanced_accuracy"] == pytest.approx((9 + 0.25) / 10)
    assert scores["tail_recall"] == pytest.approx((2 + 0.25) / 3)


def test_predict_preserves_mixed_modes_and_partial_batch():
    dataset = TensorDataset(torch.randn(11, 10), torch.arange(11) % 10)
    dataset.labels = dataset.tensors[1].numpy()
    dataset.partition = "validation"
    dataset.retained_counts = np.ones(10, dtype=int)
    model = nn.Sequential(nn.BatchNorm1d(10), nn.Dropout())
    model[1].eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    output = predict(model, dataset, batch_size=5)
    assert output.shape == (11, 10)
    assert model.training and model[0].training and not model[1].training
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    np.testing.assert_array_equal(output, predict(model, dataset, batch_size=5))


def sample(k=10, part="validation"):
    labels = np.repeat(np.arange(k), 2)
    return SimpleNamespace(labels=labels, source_indices=np.arange(len(labels)),
                           dataset_name=f"cifar{k}", partition=part,
                           retained_counts=np.arange(k + 5, 5, -1), source_hashes={"train": "a"})


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def report(tmp_path, split="validation", k=10, figures=False, name="output"):
    return build_report(tmp_path / "runs", tmp_path / name, dataset=f"cifar{k}",
                        split=split, budget="short", candidate="trial", baselines=["ce"],
                        figures=figures, draws=100)


def example(tmp_path, k=10, part="validation"):
    data = sample(k, part)
    for seed in range(2):
        for method in ("ce", "trial"):
            logits = np.eye(k)[data.labels]
            if method == "ce":
                logits[-1] = logits[0]
            save_run(tmp_path / "runs", data, method=method, seed=seed, budget="short",
                     logits=logits, costs={"training_seconds": 20},
                     history=[dict(epoch=i, loss=2/i, validation_loss=2.3/i,
                                   balanced_accuracy=.2*i, tail_recall=.1*i) for i in (1, 2, 3)])


def test_reports_and_failures(tmp_path):
    example(tmp_path)
    data = sample()
    save_run(tmp_path / "runs", data, method="ce", budget="short", seed=2, failure="interrupted")
    path = report(tmp_path)
    assert "interrupted" in (path / "summary.md").read_text()
    assert "Unavailable trial seed 2" in (path / "summary.md").read_text()
    first = rows(path / "paired.csv")[0]
    assert float(first["mean"]) == pytest.approx(5)
    assert first["positive"] == "2" and float(first["sample_sd"]) == 0
    assert rows(path / "comparisons.csv")[0]["target_met"] == ""
    assert len(rows(path / "contributions.csv")) == 20
    assert rows(path / "runs.csv")[2]["accuracy"] == ""
    with pytest.raises(FileExistsError):
        report(tmp_path)
    data.labels[0] = 1
    for method in ("ce", "trial"):
        save_run(tmp_path / "runs", data, method=method, budget="short", seed=3, logits=np.eye(10)[data.labels])
    with pytest.raises(ValueError, match="labels differ"):
        report(tmp_path, name="invalid")


def test_figures_from_records(tmp_path):
    pytest.importorskip("matplotlib")
    example(tmp_path)
    path = report(tmp_path, figures=True)
    for name in ("difference_ce", "confusion_trial", "trial_1_validation_scores",
                 "frequency", "recall", "tradeoff", "groups", "ce_0_validation_loss"):
        for fmt in ("png", "pdf"):
            assert (path / "figures" / f"{name}.{fmt}").stat().st_size > 1000
    regenerated = report(tmp_path, name="tables")
    assert (regenerated / "paired.csv").read_bytes() == (path / "paired.csv").read_bytes()


def test_pooling_and_coverage(tmp_path):
    data = sample()
    counts = data.retained_counts
    labels = np.repeat(np.arange(10), counts)
    membership = fold_membership(labels, 10)
    folds = []
    for fold in range(5):
        ids = np.flatnonzero(membership == fold)
        truth = labels[ids]
        data.partition = f"fold{fold}"
        data.labels, data.source_indices = truth, ids
        logits = np.eye(10)[truth]
        save_run(tmp_path / "runs", data, method="ce", budget="short", seed=0, logits=logits)
        if fold == 0:
            logits[-1] = logits[0]
        save_run(tmp_path / "runs", data, method="trial", budget="short", seed=0, logits=logits)
        folds.append(Result.aligned(ids, truth, logits, counts))
    combined = pool(folds, counts)
    assert combined.metrics["tail_recall"] == pytest.approx(1 - 1/18)
    assert combined.metrics["tail_recall"] != pytest.approx(np.mean([r.metrics["tail_recall"] for r in folds]))
    with pytest.raises(ValueError):
        pool([folds[0], *folds[:-1]], counts)
    path = report(tmp_path, split="cv")
    assert len(rows(path / "gains.csv")) == 6
    assert rows(path / "paired.csv")[0]["sample_sd"] == ""
    assert float(rows(path / "paired.csv")[1]["mean"]) == pytest.approx(-100/18)


def test_paired_bootstrap_and_target(tmp_path):
    example(tmp_path, 100, "test")
    path = report(tmp_path, "test", 100)
    assert rows(path / "comparisons.csv")[0]["target_met"] == "False"
    assert "within-class" in (path / "summary.md").read_text()
    data = sample()
    ids, labels, counts = data.source_indices, data.labels, data.retained_counts
    logits = np.eye(10)[labels]
    a = Result.aligned(ids[::-1], labels[::-1], logits[::-1], counts)
    logits[-1] = logits[0]
    b = Result.aligned(ids, labels, logits, counts)
    check_pair(a, b)
    expected = bootstrap([(a, b)], counts, 300, 42)
    assert expected == bootstrap([(a, b), (a, b)], counts, 300, 42)
    assert expected["balanced_accuracy"] == [0, 10]
    assert bootstrap([(a, b), (b, a)], counts, 300, 42)["tail_recall"] == [0, 0]


def test_import_aligns_saved_logits_and_rejects_wrong_labels(tmp_path):
    data = sample()
    logits = np.eye(10)[data.labels]
    path = tmp_path / "scores.npz"
    np.savez(path, source_indices=data.source_indices[::-1], labels=data.labels[::-1],
             logits=logits[::-1])
    np.testing.assert_array_equal(load_logits(path, data), logits)
    data.labels[0] = 1
    with pytest.raises(ValueError, match="disagree"):
        load_logits(path, data)


def test_multiple_baselines_and_singleton_contributions(tmp_path):
    data = sample(100)
    data.labels = np.arange(100)
    data.source_indices = np.arange(100)
    for method in ("ce", "trial", "balanced"):
        logits = np.eye(100)
        if method == "ce":
            logits[99] = logits[0]
        save_run(tmp_path / "runs", data, method=method, seed=1, budget="short", logits=logits)
    path = build_report(tmp_path / "runs", tmp_path / "output", dataset="cifar100",
                        split="validation", budget="short", candidate="trial",
                        baselines=["ce", "balanced"], figures=False)
    assert [r["target_met"] for r in rows(path / "comparisons.csv")] == ["True", "False"]
    gain = rows(path / "gains.csv")[0]
    assert float(gain["singleton_balanced_pp"]) == 1
    assert float(gain["singleton_tail_pp"]) == pytest.approx(100/33)
