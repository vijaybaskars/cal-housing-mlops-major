from utils import load_data, train_model, evaluate_model, save_model_and_data

def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    rmse, r2 = evaluate_model(model, X_test, y_test)
    model_path, test_data_path = save_model_and_data(model, X_test, y_test)



if __name__ == "__main__":
    main()
