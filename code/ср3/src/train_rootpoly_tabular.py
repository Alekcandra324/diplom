import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

def root_polynomial_fit(X_rgb, Y_rgb, degree=2):
    X_rp = np.sign(X_rgb) * np.abs(X_rgb) ** (1/2)
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X_rp)
    model = LinearRegression()
    model.fit(X_poly, Y_rgb)
    return model, poly

def root_polynomial_predict(X_rgb, model, poly):
    X_rp = np.sign(X_rgb) * np.abs(X_rgb) ** (1/2)
    X_poly = poly.transform(X_rp)
    return model.predict(X_poly)

def evaluate_metrics(Y_true, Y_pred):
    mse = np.mean((Y_true - Y_pred) ** 2)
    mae = np.mean(np.abs(Y_true - Y_pred))
    return mse, mae

if __name__ == "__main__":
    x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
    y_train_path = "../data/Y_train_grid_40_p50_D65.csv"
    x_test_path = "../data/X_test_DC_p50_D65 (1).xlsx"
    y_test_path = "../data/Y_test_DC_p50_D65.xlsx"
    
    print("Загрузка данных")
    df_x_train = pd.read_excel(x_train_path, header=None)
    df_y_train = pd.read_csv(y_train_path, header=None)
    df_x_test = pd.read_excel(x_test_path, header=None)
    df_y_test = pd.read_excel(y_test_path, header=None)
    
    X_train = df_x_train.values.astype(np.float32)
    Y_train = df_y_train.values.astype(np.float32)
    X_test = df_x_test.values.astype(np.float32)
    Y_test = df_y_test.values.astype(np.float32)
    
    print(f"Обучающая выборка: {X_train.shape[0]} точек")
    print(f"Тестовая выборка: {X_test.shape[0]} точек")
    
    print("\nОбучение рут-полинома 2-й степени")
    model, poly = root_polynomial_fit(X_train, Y_train, degree=2)
    Y_pred = root_polynomial_predict(X_test, model, poly)
    
    mse, mae = evaluate_metrics(Y_test, Y_pred)
    
    print(f"MSE на тестовой выборке: {mse:.6f}")
    print(f"MAE на тестовой выборке: {mae:.6f}")
    
    import joblib
    joblib.dump(model, "../../models/classical/rootpoly_model.pkl")
    joblib.dump(poly, "../../models/classical/rootpoly_poly.pkl")
    print("Модель рут-полинома сохранена в models/classical/")