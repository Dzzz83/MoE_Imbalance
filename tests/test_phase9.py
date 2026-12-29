import pytest
import torch
from torch.nn.functional import cross_entropy

from pipeline import run
from pipeline.experiments import config, storage
from pipeline.training.reverse import ReverseSoftmax, reverse_margin, rival_probabilities


def test_reverse_direction_and_budget():
    counts = torch.tensor([50., 50., 5., 5.])
    # Frequent class 0 confuses 2 more than class 1 does, and vice versa for 3.
    evidence = torch.tensor([[0., 0., .9, .1], [0., 0., .1, .9],
                             [.5, .5, 0., 0.], [.5, .5, 0., 0.]])
    margin = reverse_margin(counts.log(), evidence)
    assert margin[2, 0] > 0 > margin[2, 1]
    assert margin[3, 1] > 0 > margin[3, 0]
    assert not margin[:2].any() and not margin[:, 2:].any()
    torch.testing.assert_close(margin.sum(1), torch.zeros(4))
    assert not reverse_margin(counts.log(), evidence, strength=0).any()
    assert not reverse_margin(torch.ones(4), evidence).any()


def test_epoch_boundary_and_extreme_logits():
    counts = torch.tensor([2., 2., 1.])
    loss = ReverseSoftmax(counts)
    targets = torch.tensor([0, 0, 1, 1, 2])
    logits = torch.tensor([[1e4, -1e4, 1.], [0., -1., 5.], [4., 2., -1.],
                           [1., 1., -1.], [3., 2., -1e4]], requires_grad=True)
    rivals = rival_probabilities(logits, targets)
    assert not rivals.requires_grad and not rivals[torch.arange(5), targets].any()
    torch.testing.assert_close(rivals.sum(1), torch.ones(5))
    actual = loss(logits, targets)
    assert torch.equal(actual, cross_entropy(logits + counts.log(), targets))
    actual.backward()
    assert torch.isfinite(logits.grad).all() and not loss.margin.any()
    loss.finish_epoch()
    assert not loss.sums.any() and loss.margin[2, 0] > 0
    assert loss(logits, targets) > actual
    with pytest.raises(ValueError):
        loss.restore(torch.full((3, 3), torch.nan))


def test_phase9_managed_summary(small_fit, tmp_path):
    plan = config.resolve("configs/experiments/phase9-screen.yaml")
    plan.update(dataset="cifar10", revision="local", source_hashes=dict(train="train", validation="validation"))
    states = run.execute(plan, tmp_path, tmp_path, "trial")
    assert len(states) == 7 and all(v[0] == "completed" for v in states.values())
    summary = storage.load(tmp_path / "experiments/trial/summary.json")
    assert summary["matched"] == [0]
    assert {r["candidate"] for r in summary["joint"]} == {"reverse", "bs125"}
    assert any(row["candidate"] == "reverse" and row["baseline"] == "bs125"
               for row in summary["paired"])
