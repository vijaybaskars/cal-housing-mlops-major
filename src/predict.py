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
        model, X_test, y_test, scaler = load_model_and_data()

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

        # Print sample predictions for first 10 test data points
        print(f"\nSample Predictions for 10 Test Data Points:")
        print("-" * 60)
        print(f"{'Index':<6} {'Actual':<12} {'Predicted':<12} {'Error':<12}")
        print("-" * 60)
        
        for i in range(min(10, len(y_test))):
            actual = y_test[i]
            predicted = y_pred[i]
            error = abs(actual - predicted)
            print(f"{i:<6} {actual:<12.4f} {predicted:<12.4f} {error:<12.4f}")
        
        print("-" * 60)

    except Exception as e:
        print(f"❌ Container verification FAILED with error: {e}")
        exit(1)

if __name__ == "__main__":
    main()
