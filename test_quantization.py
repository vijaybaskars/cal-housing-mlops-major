#!/usr/bin/env python3
"""
Quick test to verify quantization logic without PyTorch complications
"""
import numpy as np
from sklearn.metrics import r2_score
import joblib
import os

def quantize_to_uint8(weights, min_val, max_val):
    """Quantize weights to unsigned 8-bit integers."""
    scale = (max_val - min_val) / 255.0
    quantized = np.round((weights - min_val) / scale)
    quantized = np.clip(quantized, 0, 255).astype(np.uint8)
    return quantized

def dequantize_from_uint8(quantized_weights, min_val, max_val):
    """Dequantize from unsigned 8-bit integers back to float."""
    scale = (max_val - min_val) / 255.0
    dequantized = quantized_weights.astype(np.float32) * scale + min_val
    return dequantized

def main():
    print("Testing quantization logic...")
    
    # Load the trained model
    models_dir = os.path.join('models')
    model_path = os.path.join(models_dir, 'linear_reg_model.joblib')
    test_data_path = os.path.join(models_dir, 'test_data.joblib')
    
    model = joblib.load(model_path)
    X_test, y_test = joblib.load(test_data_path)
    
    print(f"Original coefficients: {model.coef_}")
    print(f"Original intercept: {model.intercept_}")
    
    # Get original predictions
    original_pred = model.predict(X_test)
    original_r2 = r2_score(y_test, original_pred)
    
    # Quantize coefficients
    coef_min = float(model.coef_.min())
    coef_max = float(model.coef_.max())
    
    print(f"Coefficient range: [{coef_min:.6f}, {coef_max:.6f}]")
    
    quantized_coef = quantize_to_uint8(model.coef_, coef_min, coef_max)
    dequantized_coef = dequantize_from_uint8(quantized_coef, coef_min, coef_max)
    
    print(f"Quantized coefficients (uint8): {quantized_coef}")
    print(f"Dequantized coefficients: {dequantized_coef}")
    print(f"Quantization error: {np.abs(model.coef_ - dequantized_coef)}")
    print(f"Max quantization error: {np.max(np.abs(model.coef_ - dequantized_coef)):.6f}")
    
    # Manual prediction using dequantized coefficients
    quantized_pred = np.dot(X_test, dequantized_coef) + model.intercept_
    quantized_r2 = r2_score(y_test, quantized_pred)
    
    print(f"\nResults:")
    print(f"Original R-squared: {original_r2:.6f}")
    print(f"Quantized R-squared: {quantized_r2:.6f}")
    print(f"R-squared difference: {original_r2 - quantized_r2:.6f}")
    
    # Test with a simple example
    print(f"\nTesting on first few predictions:")
    for i in range(5):
        orig = original_pred[i]
        quant = quantized_pred[i]
        actual = y_test[i]
        print(f"Sample {i}: Actual={actual:.4f}, Original={orig:.4f}, Quantized={quant:.4f}")

if __name__ == "__main__":
    main()