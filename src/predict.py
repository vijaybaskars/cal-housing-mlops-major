from utils import load_model_and_data
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

def main():
    print("=" * 60)
    print("CONTAINER MODEL VERIFICATION")
    print("=" * 60)

    try:
        # Load model and test data
        print("\nLoading trained model and test data...")
        model, X_test, y_test = load_model_and_data()

        # Make predictions
        print("Making predictions on test set...")
        y_pred = model.predict(X_test)

        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)

        # Print results
        print(f"\nModel Performance:")
        print(f"R-Squared Score: {r2:.6f}")
        print(f"Root Mean Squared Error: {rmse:.6f}")

    except Exception as e:
        print(f"❌ Container verification FAILED with error: {e}")
        exit(1)

if __name__ == "__main__":
    main()
