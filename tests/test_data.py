import numpy as np
import pytest

from pipeline.ablation_data import split_positions
from pipeline.data import select_long_tail


@pytest.mark.parametrize("classes, size", [(10, 12406), (100, 10847)])
def test_retention_and_stratification(classes, size):
    labels = np.arange(50_000) % classes
    ids = select_long_tail(labels, 0.01, 42, num_classes=classes)
    retained = labels[ids]
    counts = np.bincount(retained)
    assert len(ids) == size and counts[0] == 100 * counts[-1]
    assert np.all(np.diff(ids) > 0)
    assert not np.array_equal(ids, select_long_tail(labels, 0.01, 43, num_classes=classes))

    fit, held = split_positions(retained, 42, num_classes=classes)
    np.testing.assert_array_equal(np.sort(np.concatenate([fit, held])), np.arange(size))
    np.testing.assert_array_equal(np.bincount(retained[held]), np.maximum(1, counts // 5))
    assert np.all(np.diff(fit) > 0) and np.all(np.diff(held) > 0)
    assert not np.array_equal(held, split_positions(retained, 43, num_classes=classes)[1])


def test_invalid_training_populations():
    with pytest.raises(ValueError, match="50,000"):
        select_long_tail(np.arange(100))
    with pytest.raises(ValueError, match="at least five"):
        split_positions(np.arange(100), 42)
    with pytest.raises(ValueError, match="integer vector"):
        split_positions(np.array([100]), 42)
    with pytest.raises(ValueError, match="split_seed"):
        split_positions(np.tile(np.arange(100), 5), True)
