import pytest
import torch
from torch import nn

from pipeline.model import create_experiment_model, create_model
from pipeline.runtime import seed_everything


def test_model_contract_initialization_and_backward():
    seed_everything(12)
    model = create_model()
    seed_everything(12)
    same_initialization = create_model()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, same_initialization.state_dict()[name], rtol=0, atol=0)
    assert sum(isinstance(module, nn.Conv2d) for module in model.modules()) == 31
    images = torch.randn(2, 3, 32, 32)
    features = model.backbone(images)
    assert features.shape == (2, 64)
    logits = model(images)
    assert logits.shape == (2, 100)
    torch.testing.assert_close(logits, model.fc(features))
    nn.functional.cross_entropy(logits, torch.tensor([0, 99])).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


@pytest.mark.parametrize("dataset, classes", [("cifar10", 10), ("cifar100", 100)])
def test_experiment_model_contract(dataset, classes):
    model = create_experiment_model(dataset, 0)
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert model.fc.bias.count_nonzero() == 0
    assert model.fc.weight.std().item() == pytest.approx(0.01, rel=0.15)
    assert abs(model.fc.weight.mean().item()) < 0.002
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            assert torch.all(layer.weight == 1) and torch.all(layer.bias == 0)
        elif isinstance(layer, nn.Conv2d):
            fan_out = layer.out_channels * 3 * 3
            assert layer.weight.std().item() == pytest.approx((2 / fan_out)**0.5, rel=0.15)

    images = torch.randn(2, 3, 32, 32)
    features = model.backbone(images)
    assert features.shape == (2, 64)
    logits = model(images)
    assert logits.shape == (2, classes)
    torch.testing.assert_close(logits, model.fc(features))
    nn.functional.cross_entropy(logits, torch.tensor([0, classes - 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    restored = create_experiment_model(dataset, 1)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.eval()(images), model.eval()(images))


@pytest.mark.parametrize("dataset", ["cifar10", "cifar100"])
def test_experiment_initialization_is_isolated(dataset):
    before = torch.get_rng_state()
    first = create_experiment_model(dataset, 42)
    assert torch.equal(before, torch.get_rng_state())
    torch.rand(123)
    repeated = create_experiment_model(dataset, 42)
    for key, tensor in first.state_dict().items():
        assert torch.equal(tensor, repeated.state_dict()[key])
    different = create_experiment_model(dataset, 43)
    assert not torch.equal(first.fc.weight, different.fc.weight)
    assert not torch.equal(first.backbone.conv1.weight, different.backbone.conv1.weight)


def test_historical_cifar100_checkpoint_compatibility():
    legacy = create_model()
    assert legacy.fc.weight.std().item() > 0.1
    current = create_experiment_model("cifar100", 0)
    current.load_state_dict(legacy.state_dict(), strict=True)
    legacy.load_state_dict(current.state_dict(), strict=True)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 0.5])
def test_invalid_experiment_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        create_experiment_model("cifar10", seed)


def test_invalid_experiment_dataset():
    with pytest.raises(ValueError, match="dataset"):
        create_experiment_model("unknown", 0)
