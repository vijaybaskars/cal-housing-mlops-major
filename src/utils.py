import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data():
    print("\nLoading the dataset")
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Normalize features
    print("Normalizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set size: {X_train_scaled.shape}")
    print(f"Test set size: {X_test_scaled.shape}")
    print(f"Feature means after scaling: {X_train_scaled.mean(axis=0)}")
    print(f"Feature stds after scaling: {X_train_scaled.std(axis=0)}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(X_train, y_train):
    print("\nTraining Linear Regression model")
    model = LinearRegression()
    model.fit(X_train, y_train)

    print(f"Model coefficients shape: {model.coef_.shape}")
    print(f"Model intercept: {model.intercept_}")

    return model

def evaluate_model(model, X_test, y_test):
    print("\nEvaluating Linear Regression model")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    print(f"R-Squared Score: {r2:.6f}")
    print(f"RMSE: {rmse:.6f}")
    return rmse, r2

def save_model_and_data(model, X_test, y_test, scaler):
    # Get the project root directory (one level up from src/)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(project_root, 'models')

    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, 'linear_reg_model.joblib')
    test_data_path = os.path.join(models_dir, 'test_data.joblib')
    scaler_path = os.path.join(models_dir, 'scaler.joblib')

    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    joblib.dump((X_test, y_test), test_data_path)
    print(f"Test data saved to {test_data_path}")

    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

    return model_path, test_data_path, scaler_path

def load_model_and_data():
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        model_path = os.path.join(project_root, 'models', 'linear_reg_model.joblib')
        test_data_path = os.path.join(project_root, 'models', 'test_data.joblib')
        scaler_path = os.path.join(project_root, 'models', 'scaler.joblib')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(test_data_path):
            raise FileNotFoundError(f"Test data file not found: {test_data_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

        model = joblib.load(model_path)
        X_test, y_test = joblib.load(test_data_path)
        scaler = joblib.load(scaler_path)

        print("Model, test data, and scaler loaded successfully")
        return model, X_test, y_test, scaler
    except Exception as e:
        print(f"Error loading model or data: {e}")
        raise
