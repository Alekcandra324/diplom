import pandas as pd
import numpy as np
import os

def linear_3x3_matrix_fit(X_rgb, Y_rgb):
    X_design = np.hstack([X_rgb, np.ones((X_rgb.shape[0], 1))])
    coeffs = np.linalg.lstsq(X_design, Y_rgb, rcond=None)[0]
    M = coeffs[:3, :].T
    b = coeffs[3, :]
    if b.ndim == 0:
        b = np.array([b, b, b])
    elif b.shape[0] == 1:
        b = np.array([b[0], b[0], b[0]])
    return M, b

def linear_3x3_matrix_predict(X_rgb, M, b):
    return X_rgb @ M.T + b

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
    
    print("\nОбучение матрицы 3×3")
    M, b = linear_3x3_matrix_fit(X_train, Y_train)
    Y_pred = linear_3x3_matrix_predict(X_test, M, b)
    
    mse, mae = evaluate_metrics(Y_test, Y_pred)
    
    print(f"MSE на тестовой выборке: {mse:.6f}")
    print(f"MAE на тестовой выборке: {mae:.6f}")
    
os.makedirs("../../models/classical", exist_ok=True)
np.savez("../../models/classical/matrix3x3_params.npz", M=M, b=b)
print("Параметры матрицы сохранены в models/classical/matrix3x3_params.npz")