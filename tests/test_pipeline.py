"""Exercise the managed CLI with the checked-in experiment recipes."""

import pytest
import torch

from pipeline import prepare, run
from pipeline.experiments import storage
from pipeline.runtime import resolve_device


def test_baseline_cli_checkpoint_and_evaluation(tmp_path, small_fit, images, monkeypatch):
    monkeypatch.setattr(prepare, "load_train_validation",
                        lambda folder, dataset: (images(100, "train"), images(100, "validation")))
    args = ["--output", str(tmp_path), "--methods", "ce", "--seeds", "0"]
    key = ("ce", 0, "validation")
    states = run.main(["configs/experiments/screening.yaml", *args])
    assert states[key][0] == "completed"
    checkpoint, = tmp_path.rglob("final.pt")
    metrics, = tmp_path.rglob("metrics.json")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    scores = storage.load(metrics)
    for metric in ("balanced_accuracy", "tail_recall"):
        assert scores[metric] == saved["history"][-1][metric]

    monkeypatch.setattr(run, "train", lambda *args: pytest.fail("Retrained screening seed"))
    verified = run.main(["configs/experiments/verification.yaml", *args])
    assert verified[key][0] == "completed"
    assert list(tmp_path.rglob("final.pt")) == [checkpoint]


def test_unavailable_cuda_is_reported(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="use --device cpu"):
        resolve_device("cuda")
