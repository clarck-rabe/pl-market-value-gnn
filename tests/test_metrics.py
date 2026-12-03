import numpy as np
import pytest
import torch

from pmv.metrics import regression_metrics
from pmv.train import compute_loss


def test_perfect_prediction():
    y = np.array([1e6, 5e6, 2e7])
    m = regression_metrics(y, y)
    assert m["mae_meur"] == 0
    assert m["rmsle"] == 0
    assert m["mape"] == 0
    assert m["r2"] == pytest.approx(1.0)


def test_mape_divides_by_true_value():
    m = regression_metrics(np.array([1e6]), np.array([2e6]))
    assert m["mape"] == pytest.approx(100.0)  # |2 - 1| / 1, not |2 - 1| / 2


def test_zero_prediction_is_bounded():
    m = regression_metrics(np.array([1e6, 1e6]), np.array([0.0, 1e6]))
    assert m["mape"] == pytest.approx(50.0)


def test_rejects_non_positive_targets():
    with pytest.raises(ValueError):
        regression_metrics(np.array([0.0, 1e6]), np.array([1e6, 1e6]))


def test_notebook_loss_explodes_on_zero_prediction():
    """Documents the defect of the original notebook (MAPE divided by the prediction)."""
    y = torch.tensor([0.01])
    pred = torch.tensor([0.0])
    assert compute_loss("notebook", pred, y).item() > 1e6
    assert compute_loss("mape", pred, y).item() == pytest.approx(100.0, rel=1e-3)
