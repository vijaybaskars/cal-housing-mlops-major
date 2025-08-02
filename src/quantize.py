import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score
import os
from utils import load_model_and_data

class LinearRegressionPyTorch(nn.Module):
    def __init__(self, input_size):
        super(LinearRegressionPyTorch, self).__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x):
        return self.linear(x)

def quantize_to_uint8(weights, min_val, max_val):
    scale = (max_val - min_val) / 255.0

    quantized = np.round((weights - min_val) / scale)
    quantized = np.clip(quantized, 0, 255).astype(np.uint8)

    return quantized

def dequantize_from_uint8(quantized_weights, min_val, max_val):
    scale = (max_val - min_val) / 255.0

    dequantized = quantized_weights.astype(np.float32) * scale + min_val

    return dequantized

def get_file_size_kb(filepath):
    return os.path.getsize(filepath) / 1024

def main():
    print("=" * 80)
    print("LINEAR REGRESSION MODEL QUANTIZATION")
    print("=" * 80)

    try:
        model, X_test, y_test, scaler = load_model_and_data()

        original_coef = model.coef_.copy()
        original_intercept = model.intercept_
        print(f"Coefficients shape: {original_coef.shape}")

        print("\nSaving unquantized parameters...")
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(project_root, 'models')

        unquant_params = {
            'coef': original_coef,
            'intercept': original_intercept
        }

        unquant_path = os.path.join(models_dir, 'unquant_params.joblib')
        joblib.dump(unquant_params, unquant_path)
        unquant_size_kb = get_file_size_kb(unquant_path)
        print(f"Saved unquantized parameters to: {unquant_path}")
        print(f"Unquantized file size: {unquant_size_kb:.3f} KB")

        print("\nPerforming 8-bit quantization...")
        coef_min = float(original_coef.min())
        coef_max = float(original_coef.max())

        quantized_coef_uint8 = quantize_to_uint8(original_coef, coef_min, coef_max)

        print(f"Quantization scale: {(coef_max - coef_min) / 255:.8f}")
        print(f"Quantized coefficients dtype: {quantized_coef_uint8.dtype}")
        print(f"Quantized values range: [{quantized_coef_uint8.min()}, {quantized_coef_uint8.max()}]")

        # Save quantized parameters (optimized storage)
        print("\nSaving quantized parameters...")
        quant_params = {
            'qcoef': quantized_coef_uint8,          # Short key name
            'intercept': original_intercept,
            'range': (coef_min, coef_max)           # Combined min/max into a single tuple
            # Removed: quantization_dtype (always uint8)
            # Removed: quantization_levels (always 256 for uint8)
        }

        quant_path = os.path.join(models_dir, 'quant_params.joblib')
        joblib.dump(quant_params, quant_path)
        quant_size_kb = get_file_size_kb(quant_path)
        print(f"Saved quantized parameters to: {quant_path}")
        print(f"Quantized file size: {quant_size_kb:.3f} KB")

        # Original model inference
        print("\nOriginal model inference...")
        original_predictions = model.predict(X_test)
        original_r2 = r2_score(y_test, original_predictions)
        original_mse = mean_squared_error(y_test, original_predictions)
        original_rmse = np.sqrt(original_mse)

        print(f"Original R-Squared Score: {original_r2:.6f}")
        print(f"Original RMSE: {original_rmse:.6f}")

        # Quantized model inference
        print("\nQuantized model inference")
        dequantized_coef = dequantize_from_uint8(quantized_coef_uint8, coef_min, coef_max)

        # Create PyTorch model for inference
        input_size = len(dequantized_coef)
        pytorch_model = LinearRegressionPyTorch(input_size)

        with torch.no_grad():
            pytorch_model.linear.weight.data = torch.tensor(dequantized_coef, dtype=torch.float32).unsqueeze(0)
            pytorch_model.linear.bias.data = torch.tensor([original_intercept], dtype=torch.float32)

        # Perform inference
        pytorch_model.eval()
        with torch.no_grad():
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
            quantized_predictions_tensor = pytorch_model(X_test_tensor)
            quantized_predictions = quantized_predictions_tensor.numpy().flatten()

        quantized_r2 = r2_score(y_test, quantized_predictions)
        quantized_mse = mean_squared_error(y_test, quantized_predictions)
        quantized_rmse = np.sqrt(quantized_mse)

        print(f"Quantized R-Squared Score: {quantized_r2:.6f}")
        print(f"Quantized RMSE: {quantized_rmse:.6f}")

        # Performance comparison
        print("\n" + "=" * 80)
        print("PERFORMANCE COMPARISON")
        print("=" * 80)

        r2_diff = original_r2 - quantized_r2
        r2_loss_percent = (r2_diff / original_r2) * 100 if original_r2 != 0 else 0
        rmse_diff = quantized_rmse - original_rmse
        rmse_change_percent = (rmse_diff / original_rmse) * 100 if original_rmse != 0 else 0
        size_reduction = unquant_size_kb - quant_size_kb
        size_reduction_percent = (size_reduction / unquant_size_kb) * 100 if unquant_size_kb > 0 else 0
        compression_ratio = unquant_size_kb / quant_size_kb if quant_size_kb > 0 else 0

        print(f"{'Metric':<25} {'Original Model':<20} {'Quantized Model':<20} {'Difference':<20}")
        print("-" * 85)
        print(f"{'R-Squared Score':<25} {original_r2:<20.6f} {quantized_r2:<20.6f} {-r2_diff:<+20.6f}")
        print(f"{'RMSE':<25} {original_rmse:<20.6f} {quantized_rmse:<20.6f} {rmse_diff:<+20.6f}")
        print(f"{'Model Size (KB)':<25} {unquant_size_kb:<20.3f} {quant_size_kb:<20.3f} {-size_reduction:<+20.3f}")
        print()
        print("IMPROVEMENT SUMMARY:")
        print(f"R-squared loss: {r2_loss_percent:.3f}%")
        print(f"RMSE change: {rmse_change_percent:+.3f}%")
        print(f"Size reduction: {size_reduction_percent:.1f}%")

    except Exception as e:
        print(f"Error during quantization: {e}")
        raise

if __name__ == "__main__":
    main()