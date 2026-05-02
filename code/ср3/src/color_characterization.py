import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from losses import rgb_to_cam16ucs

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
    Y_pred = X_rgb @ M.T + b
    return Y_pred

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
    Y_pred = model.predict(X_poly)
    if Y_pred.ndim == 1:
        Y_pred = Y_pred.reshape(-1, 3)
    elif Y_pred.shape[1] == 1:
        Y_pred = np.repeat(Y_pred, 3, axis=1)
    return Y_pred

def evaluate_with_cam16(Y_rgb_true, Y_rgb_pred):
    Y_rgb_true = np.atleast_2d(Y_rgb_true)
    Y_rgb_pred = np.atleast_2d(Y_rgb_pred)
    Y_rgb_true_clipped = np.clip(Y_rgb_true, 0.0, 1.0)
    Y_rgb_pred_clipped = np.clip(Y_rgb_pred, 0.0, 1.0)
    errors = []
    for i in range(Y_rgb_true_clipped.shape[0]):
        rgb_t = Y_rgb_true_clipped[i]
        rgb_p = Y_rgb_pred_clipped[i]
        if rgb_t.shape[0] != 3 or rgb_p.shape[0] != 3:
            continue
        rgb_t = rgb_t.reshape(1, 1, 3).astype(np.float32)
        rgb_p = rgb_p.reshape(1, 1, 3).astype(np.float32)
        cam_t = rgb_to_cam16ucs(rgb_t)
        cam_p = rgb_to_cam16ucs(rgb_p)
        diff = cam_t - cam_p
        error = np.sqrt(np.sum(diff**2))
        errors.append(error)
    return np.array(errors)

def evaluate_standard_metrics(Y_rgb_true, Y_rgb_pred):
    Y_rgb_true = np.atleast_2d(Y_rgb_true)
    Y_rgb_pred = np.atleast_2d(Y_rgb_pred)
    Y_rgb_true_clipped = np.clip(Y_rgb_true, 0.0, 1.0)
    Y_rgb_pred_clipped = np.clip(Y_rgb_pred, 0.0, 1.0)
    mse_rgb = np.mean((Y_rgb_true_clipped - Y_rgb_pred_clipped) ** 2)
    mae_rgb = np.mean(np.abs(Y_rgb_true_clipped - Y_rgb_pred_clipped))
    return mse_rgb, mae_rgb

def run_full_experiment(x_train_path, y_train_path, x_test_path, y_test_path):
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
    print()
    
    print("Метод 1: Матрица 3x3")
    M, b = linear_3x3_matrix_fit(X_train, Y_train)
    Y_pred_3x3 = linear_3x3_matrix_predict(X_test, M, b)
    errors_cam_3x3 = evaluate_with_cam16(Y_test, Y_pred_3x3)
    mse_rgb, mae_rgb = evaluate_standard_metrics(Y_test, Y_pred_3x3)
    print(f"Средняя ошибка CAM16-UCS: {np.mean(errors_cam_3x3):.4f}")
    print(f"Максимальная ошибка CAM16-UCS: {np.max(errors_cam_3x3):.4f}")
    print(f"MSE в RGB: {mse_rgb:.6f}")
    print(f"MAE в RGB: {mae_rgb:.6f}")
    print()
    
    print("Метод 2: Рут-полином 2 степени")
    model_rp, poly_rp = root_polynomial_fit(X_train, Y_train, degree=2)
    Y_pred_rp = root_polynomial_predict(X_test, model_rp, poly_rp)
    errors_cam_rp = evaluate_with_cam16(Y_test, Y_pred_rp)
    mse_rgb, mae_rgb = evaluate_standard_metrics(Y_test, Y_pred_rp)
    print(f"Средняя ошибка CAM16-UCS: {np.mean(errors_cam_rp):.4f}")
    print(f"Максимальная ошибка CAM16-UCS: {np.max(errors_cam_rp):.4f}")
    print(f"MSE в RGB: {mse_rgb:.6f}")
    print(f"MAE в RGB: {mae_rgb:.6f}")
    print()
    
    print("Сравнение методов по средней ошибке в CAM16-UCS")
    print(f"Матрица 3x3: {np.mean(errors_cam_3x3):.4f}")
    print(f"Рут-полином: {np.mean(errors_cam_rp):.4f}")
    print()
    
    if np.mean(errors_cam_rp) < np.mean(errors_cam_3x3):
        print("Рут-полином показал лучший результат с точки зрения восприятия")
    else:
        print("Матрица 3x3 показала лучший результат с точки зрения восприятия")
    
    return errors_cam_3x3, errors_cam_rp

if __name__ == "__main__":
    x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
    y_train_path = "../data/Y_train_grid_40_p50_D65.csv"
    x_test_path = "../data/X_test_DC_p50_D65 (1).xlsx"
    y_test_path = "../data/Y_test_DC_p50_D65.xlsx"
    run_full_experiment(x_train_path, y_train_path, x_test_path, y_test_path)