
import pytest
import numpy as np
import os
import sys
from sklearn.linear_model import LinearRegression

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import load_data, train_model, evaluate_model

def test_load_data():
    X_train, X_test, y_train, y_test, scaler = load_data()

    # Check we get 5 outputs
    assert X_train is not None
    assert X_test is not None
    assert y_train is not None
    assert y_test is not None
    assert scaler is not None

    # Check shapes make sense
    assert X_train.shape[0] > 0, "Should have training samples"
    assert X_test.shape[0] > 0, "Should have test samples"
    assert X_train.shape[1] == 8, "California housing has 8 features"

def test_train_model():
    X_train, X_test, y_train, y_test, scaler = load_data()
    model = train_model(X_train, y_train)

    # Check it returns a LinearRegression
    assert isinstance(model, LinearRegression), "Should return LinearRegression instance"

def test_model_has_coefficients():
    X_train, X_test, y_train, y_test, scaler = load_data()
    model = train_model(X_train, y_train)

    # Check model was trained (has coefficients)
    assert hasattr(model, 'coef_'), "Model should have coefficients"
    assert hasattr(model, 'intercept_'), "Model should have intercept"
    assert model.coef_ is not None, "Coefficients should not be None"
    assert len(model.coef_) == 8, "Should have 8 coefficients for 8 features"

def test_evaluate_model():
    X_train, X_test, y_train, y_test, scaler = load_data()
    model = train_model(X_train, y_train)
    rmse, r2 = evaluate_model(model, X_test, y_test)

    # Check we get metrics back
    assert rmse is not None, "Should return RMSE"
    assert r2 is not None, "Should return R-Squared"
    assert rmse >= 0, "RMSE should be non-negative"
    
    # Check R-Squared threshold
    assert r2 > 0.5, f"Model R-Squared score ({r2:.4f}) should exceed 0.5 threshold"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])