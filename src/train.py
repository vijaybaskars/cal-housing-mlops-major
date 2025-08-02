from utils import load_data, train_model, evaluate_model, save_model_and_data

def main():
    X_train, X_test, y_train, y_test, scaler = load_data()
    model = train_model(X_train, y_train)
    rmse, r2 = evaluate_model(model, X_test, y_test)
    model_path, test_data_path, scaler_path = save_model_and_data(model, X_test, y_test, scaler)

    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Final R-Squared Score: {r2:.6f}")
    print(f"Final RMSE: {rmse:.6f}")
    print(f"Model saved to: {model_path}")
    print(f"Test data saved to: {test_data_path}")
    print(f"Scaler saved to: {scaler_path}")
    print("=" * 60)



if __name__ == "__main__":
    main()
