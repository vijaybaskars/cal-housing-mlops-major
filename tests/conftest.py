import sys
import os
import pytest
import numpy as np
from sklearn.utils import Bunch

# Ensure src/ is on path (same as test files)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _make_california_housing():
    """Generate synthetic data that mimics the California housing dataset.

    8 features, linear target with low noise — guarantees R² > 0.5 for
    a linear regression model, matching the quality gate in test_train.py.
    """
    rng = np.random.default_rng(42)
    n_samples = 1000
    X = rng.standard_normal((n_samples, 8))
    coef = np.array([0.8, 0.3, -0.4, 0.2, 0.5, -0.3, 0.6, -0.5])
    y = X @ coef + 2.0 + rng.standard_normal(n_samples) * 0.3
    feature_names = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
    ]
    return Bunch(data=X, target=y, feature_names=feature_names)


@pytest.fixture(autouse=True)
def patch_fetch_california_housing(monkeypatch):
    """Patch fetch_california_housing in utils to avoid network calls during tests."""
    import utils
    monkeypatch.setattr(utils, "fetch_california_housing", _make_california_housing)
