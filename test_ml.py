import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.model import compute_model_metrics, inference, train_model


@pytest.fixture
def trained_model():
    X = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    y = np.array([1, 0, 1, 0])
    return train_model(X, y), X


def test_train_model_returns_random_forest(trained_model):
    """train_model should return a fitted RandomForestClassifier."""
    model, _ = trained_model
    assert isinstance(model, RandomForestClassifier)


def test_inference_returns_numpy_array(trained_model):
    """inference should return a numpy array with one prediction per sample."""
    model, X = trained_model
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)


def test_compute_model_metrics_perfect_score():
    """compute_model_metrics should return 1.0 for all metrics on perfect predictions."""
    y = np.array([1, 0, 1, 0])
    precision, recall, fbeta = compute_model_metrics(y, y)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert fbeta == pytest.approx(1.0)
