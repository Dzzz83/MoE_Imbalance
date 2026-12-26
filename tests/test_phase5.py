import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.evaluation.adjust import adjust_logits, derive_la
from pipeline.evaluation.compare import FUNDAMENTAL, joint_comparison
from pipeline.evaluation.report import build_report
from pipeline.evaluation.runs import save_run
from pipeline.training import baselines, recovery


def choices(method, labels):
    return baselines.prepare(method, np.array(labels), baselines.fit_counts(labels, 2),
                             torch.Generator().manual_seed(19), torch.device("cpu"))


def test_losses_and_adjustment():
    labels = [0, 0, 0, 1]
    targets = torch.tensor([0, 1])
    logits = torch.tensor([[0., 0.], [0., np.log(3.)]], dtype=torch.float32)
    _, wce = choices("wce", labels)
    _, bs = choices("bs", labels)
    assert wce(logits, targets).item() == pytest.approx((np.log(2) + 3 * np.log(4 / 3)) / 4)
    assert bs(logits, targets).item() == pytest.approx((np.log(4 / 3) + np.log(2)) / 2)
    adjusted = adjust_logits(logits.numpy(), [3, 1])
    np.testing.assert_allclose(adjusted, logits.numpy() + [np.log(4 / 3), np.log(4)])
    ce = torch.nn.functional.cross_entropy(logits, targets)
    for method in ("wce", "bs"):
        _, loss = choices(method, [0, 1])
        torch.testing.assert_close(loss(logits, targets), ce)
    np.testing.assert_array_equal(adjust_logits(logits.numpy(), [1, 1]).argmax(1), logits.argmax(1))


def test_ros_draws():
    labels = [0, 0, 0, 1]
    sampler, loss = choices("ros", labels)
    assert loss is None and sampler.replacement and len(sampler) == len(labels)
    np.testing.assert_allclose(sampler.weights, [1/3, 1/3, 1/3, 1])
    assert list(sampler) == list(choices("ros", labels)[0])
    with pytest.raises(ValueError):
        choices("ros", [0, 0])


@pytest.mark.parametrize("key,value", [("method", "bs"), ("fit_counts", [2, 1]), ("seed", 1)])
def test_changed_fit_rejected(tmp_path, key, value):
    config = dict(method="ce", fit_counts=[1, 2], seed=0)
    path = tmp_path / "latest.pt"
    torch.save(dict(config=config), path)
    with pytest.raises(ValueError, match="Incompatible"):
        recovery.read_checkpoint(path, dict(config, **{key: value}))


def partition(held, name="validation"):
    labels = np.repeat(np.arange(len(held)), held)
    return SimpleNamespace(dataset_name=f"cifar{len(held)}", labels=labels, partition=name,
                           source_indices=np.arange(len(labels)), source_hashes={"train": "example"},
                           retained_counts=np.full(len(held), 5))


def test_per_fold_adjustments(tmp_path):
    for i in range(2):
        held = np.ones(10, dtype=int)
        held[i] = 2
        data = partition(held, f"fold{i}")
        counts = (5 - held).tolist()
        save_run(tmp_path, data, method="ce", budget="full", seed=0, fit_counts=counts,
                 logits=np.zeros((len(data.labels), 10)))
        path = derive_la(tmp_path, "cifar10", "full", 0, data.partition)
        with np.load(path / "predictions.npz") as saved:
            assert np.all(saved["predictions"] == i)


@pytest.mark.parametrize("change", [{"failure": "failed"}, {"method": "bs"}, {"seed": 3},
                                    {"fit_counts": None}, {"fit_counts": [5] * 10},
                                    {"predictions_sha256": "wrong"}])
def test_bad_ce_source(tmp_path, change):
    data = partition([1] * 10)
    folder = save_run(tmp_path, data, method="ce", budget="short", seed=0, fit_counts=[4] * 10,
                      logits=np.eye(10))
    path = folder / "run.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError):
        derive_la(tmp_path, "cifar10", "short", 0, "validation")


def test_joint_leaders_and_boundary():
    study = SimpleNamespace(results={}, dataset="cifar100", split="validation", seeds=[0, 1])
    for seed in study.seeds:
        for method in (*FUNDAMENTAL, "trial"):
            ba, tail = dict(ce=(.9 if seed else .1, .2), bs=(.6, .4), la=(.5, .5),
                            trial=(.61, .51)).get(method, (.3, .3))
            study.results[method, seed, "validation"] = SimpleNamespace(
                metrics={"balanced_accuracy": ba, "tail_recall": tail})
    rows = joint_comparison(study, "trial")
    assert [r["leaders"] for r in rows] == ["bs", "la"]
    assert all(r["target_met"] and r["margin_pp"] == pytest.approx(1) for r in rows)
    study.dataset = "cifar10"
    assert joint_comparison(study, "trial")[0]["target_met"] is None
    study.dataset = "cifar100"
    del study.results["la", 1, "validation"]
    row = joint_comparison(study, "trial")[0]
    assert row["matched_seeds"] == "0" and not row["complete"] and row["target_met"] is None


@pytest.mark.parametrize("split", ["validation", "cv"])
def test_joint_report(tmp_path, split):
    data = partition([1] * 100, "validation" if split == "validation" else "fold0")
    for method in (*FUNDAMENTAL, "trial"):
        logits = np.eye(100)
        if method != "trial":
            logits[-1] = logits[0]
        save_run(tmp_path, data, budget="full", method=method, seed=0, logits=logits)
    output = build_report(tmp_path, tmp_path / "summary", dataset="cifar100", budget="full",
                          split=split, candidate="trial", baselines=FUNDAMENTAL, figures=False)
    with (output / "joint.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    if split == "cv":
        assert rows[0]["target_met"] == "" and rows[0]["complete"] == "False"
    else:
        assert rows[0]["target_met"] == "True"
