import pandas as pd
import numpy as np
from losses import rgb_to_cam16ucs

def run_camera_error_experiment(x_path, y_path, num_rows=None):
    df_x = pd.read_excel(x_path)
    df_y = pd.read_excel(y_path)
    
    if num_rows is None:
        num_rows = min(len(df_x), len(df_y))
    
    print(f"Сравнение X_test и Y_test для {num_rows} цветов")
    print()
    
    cam_errors = []
    rgb_errors = []
    
    for i in range(num_rows):
        row_x = df_x.iloc[i].values
        row_y = df_y.iloc[i].values
        
        rgb_x = np.array([[row_x]], dtype=np.float32)
        rgb_y = np.array([[row_y]], dtype=np.float32)
        
        cam_x = rgb_to_cam16ucs(rgb_x)
        cam_y = rgb_to_cam16ucs(rgb_y)
        
        diff_cam = cam_x - cam_y
        error_cam = np.sqrt(np.sum(diff_cam**2))
        cam_errors.append(error_cam)
        
        diff_rgb = row_x - row_y
        error_rgb = np.sqrt(np.sum(diff_rgb**2))
        rgb_errors.append(error_rgb)
    
    print("Статистика ошибок в CAM16-UCS:")
    print(f"Минимум: {np.min(cam_errors):.6f}")
    print(f"Максимум: {np.max(cam_errors):.6f}")
    print(f"Среднее: {np.mean(cam_errors):.6f}")
    print()
    print("Статистика ошибок в RGB:")
    print(f"Минимум: {np.min(rgb_errors):.6f}")
    print(f"Максимум: {np.max(rgb_errors):.6f}")
    print(f"Среднее: {np.mean(rgb_errors):.6f}")
    
    return cam_errors, rgb_errors

if __name__ == "__main__":
    x_file = "../data/X_test_DC_p50_D65 (1).xlsx"
    y_file = "../data/Y_test_DC_p50_D65.xlsx"
    run_camera_error_experiment(x_file, y_file)