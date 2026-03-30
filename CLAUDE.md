# CLAUDE.md — Cal Housing MLOps Project Guide

This file provides context for AI assistants working in this repository.

## Project Overview

End-to-end MLOps pipeline for predicting California housing prices using linear regression with 8-bit weight quantization. Demonstrates a complete workflow: data ingestion → training → quantization → containerized deployment.

**Stack:** Python 3.12, scikit-learn, PyTorch, joblib, pytest, Docker, GitHub Actions

---

## Repository Structure

```
cal-housing-mlops-major/
├── src/
│   ├── utils.py          # Shared utilities: data loading, model I/O, evaluation
│   ├── train.py          # Training entry point
│   ├── quantize.py       # 8-bit weight quantization and comparison
│   └── predict.py        # Inference script (batch predictions on test set)
├── tests/
│   └── test_train.py     # Unit tests for training pipeline
├── test_quantization.py  # Standalone quantization verification (outside pytest)
├── .github/workflows/
│   └── ci.yml            # GitHub Actions: test → train → Docker build/push
├── Dockerfile            # Python 3.12-slim; default CMD runs predict.py
├── requirements.txt      # Pinned dependencies
└── pytest.ini            # testpaths = tests, addopts = -v
```

**Generated at runtime (not committed):**
```
models/
├── linear_reg_model.joblib   # Trained LinearRegression
├── test_data.joblib          # (X_test, y_test) tuple
├── scaler.joblib             # Fitted StandardScaler
├── unquant_params.joblib     # Original float32 weights
└── quant_params.joblib       # Quantized uint8 weights + metadata
```

---

## Development Workflow

### 1. Train the model
```bash
python src/train.py
```
Loads California housing dataset, normalizes features (StandardScaler), trains LinearRegression, saves artifacts to `models/`.

### 2. Quantize
```bash
python src/quantize.py
```
Converts float32 coefficients to uint8. Prints a comparison table of original vs. quantized R² and RMSE. Target: ~6% size reduction with <0.1% accuracy loss.

### 3. Predict
```bash
python src/predict.py
```
Loads saved model, runs inference on test set, prints metrics and a sample prediction table for the first 10 rows.

### 4. Test
```bash
pytest tests/ -v
```
Runs unit tests with verbose output. The test for `evaluate_model` **enforces R² > 0.5** as a hard quality gate.

### 5. Docker
```bash
docker build -t cal-housing-mlops-major:latest .
docker run --rm cal-housing-mlops-major:latest
```
The image includes the `models/` directory at build time. The default command runs `predict.py`.

---

## CI/CD Pipeline

Defined in `.github/workflows/ci.yml`. Triggers on push/PR to `main`.

```
test_suite  →  train_and_quantize  →  build_and_test_container
```

- **test_suite**: `pytest tests/ -v --tb=short`
- **train_and_quantize**: Runs `train.py` then `quantize.py`; uploads model artifacts (30-day retention)
- **build_and_test_container**: Downloads artifacts, builds Docker image, runs container test, pushes to Docker Hub

**Required secrets:** `DOCKER_USERNAME`, `DOCKER_PASSWORD`

---

## Key Conventions

### Code Style
- Functions and files use **snake_case**
- Classes use **PascalCase** (e.g., `LinearRegressionPyTorch` in `quantize.py`)
- All scripts use `if __name__ == "__main__":` guard
- Utilities are centralized in `src/utils.py`; scripts import from there
- File paths are computed relative to `__file__` for portability
- Output uses `print()` statements — no logging module

### Model Artifacts
- Serialized with **joblib** (not pickle)
- Always saved to `models/` directory (auto-created if missing)
- The `models/` directory is in `.gitignore`; models are produced by CI and baked into Docker images

### Quantization Approach
- **Uniform 8-bit (uint8)** quantization on model coefficients
- Quantization: `quantized = round((w - w_min) / scale)` where `scale = (w_max - w_min) / 255`
- Dequantization: `w_approx = quantized * scale + w_min`
- Stored as `{'qcoef': uint8_array, 'intercept': float, 'range': (min, max)}` — minimal metadata to reduce overhead

### Testing
- Tests live in `tests/` and follow `test_*.py` naming
- `test_quantization.py` at the repo root is a **standalone script**, not part of the pytest suite
- The R² > 0.5 threshold in `test_evaluate_model` is a deliberate quality gate — do not remove or lower it
- If adding tests that require trained models, ensure `train.py` has run first (mirrors CI ordering)

---

## Dataset

**California Housing Dataset** (scikit-learn built-in)
- 8 features: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
- Target: median house value (continuous)
- Split: 80% train / 20% test (via `train_test_split`)
- Preprocessing: `StandardScaler` fitted on train, applied to both splits

---

## Performance Benchmarks

Expected results after a successful run:

| Metric  | Original   | Quantized  | Difference |
|---------|------------|------------|------------|
| R²      | 0.575788   | 0.575403   | -0.000384  |
| RMSE    | 0.745581   | 0.745919   | +0.000338  |
| Size KB | 0.403      | 0.378      | -0.025     |

If metrics deviate significantly, check: data split seed, scaler application order, or dependency versions.

---

## Common Tasks for AI Assistants

**Adding a new model type:**
1. Add training logic in `src/utils.py` or a new `src/<model>.py`
2. Update `src/train.py` to call it
3. Add corresponding tests in `tests/test_train.py`
4. Ensure `save_model_and_data` / `load_model_and_data` in `utils.py` handles the new artifact

**Changing quantization:**
- Core logic is in `src/quantize.py`
- `test_quantization.py` is the verification harness — update it alongside any changes

**Adding dependencies:**
- Add to `requirements.txt` with pinned versions (matching the existing style)
- Update `Dockerfile` only if system-level packages are needed (unlikely)

**Modifying CI:**
- Pipeline is in `.github/workflows/ci.yml`
- The three jobs must remain sequential (test → train → docker) due to artifact dependencies

---

## Dependencies Summary

Key pinned versions (see `requirements.txt` for full list):

| Package       | Version  |
|---------------|----------|
| scikit-learn  | 1.7.1    |
| torch         | 2.2.2    |
| numpy         | <2       |
| pandas        | 2.3.1    |
| joblib        | 1.5.1    |
| pytest        | 7.4.4    |
| scipy         | 1.16.1   |

Install: `pip install -r requirements.txt`
