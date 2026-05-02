"""
ПРОВЕРКА ТОЧНОСТИ АППРОКСИМАЦИИ CAM16-UCS

Назначение: сравнить выходы классической CAM16-UCS (colour-science)
и нейросетевого аппроксиматора на тестовой выборке X_test.
Вычисляются метрики: MSE, MAE, RMSE и средняя ошибка ΔE_CAM16.
"""

import torch
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.losses import rgb_to_cam16ucs
from src.cam16_approximator_improved import CAM16Approximator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")

cam16_nn = CAM16Approximator(hidden_size=64).to(device)
model_path = "models/cam16_approximator_improved.pth"
cam16_nn.load_state_dict(torch.load(model_path, map_location=device))
cam16_nn.eval()

x_test_path = "data/X_test_DC_p50_D65 (1).xlsx"
df_x = pd.read_excel(x_test_path, header=None)
X_test = df_x.values.astype(np.float32)
print(f"Загружено {X_test.shape[0]} тестовых точек")

print("Вычисление эталонных значений CAM16-UCS через colour-science...")
Y_true = []
for i in range(X_test.shape[0]):
    rgb = X_test[i].reshape(1, 1, 3)
    cam = rgb_to_cam16ucs(rgb)
    Y_true.append(cam[0, 0, :])
Y_true = np.array(Y_true, dtype=np.float32)

print("Вычисление предсказаний через аппроксиматор...")
X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
with torch.no_grad():
    Y_pred = cam16_nn(X_tensor).cpu().numpy()

diff = Y_pred - Y_true

mse = np.mean(diff ** 2)
mae = np.mean(np.abs(diff))
rmse = np.sqrt(mse)

distances = np.sqrt(np.sum(diff ** 2, axis=1))
mean_de = np.mean(distances)
max_de = np.max(distances)
min_de = np.min(distances)
std_de = np.std(distances)

print("\nРезультаты проверки точности аппроксимации")
print("=" * 50)
print(f"MSE:                 {mse:.6f}")
print(f"MAE:                 {mae:.6f}")
print(f"RMSE:                {rmse:.6f}")
print(f"Средняя ΔE_CAM16:    {mean_de:.4f}")
print(f"Максимальная ΔE:     {max_de:.4f}")
print(f"Минимальная ΔE:      {min_de:.4f}")
print(f"Стандартное откл. ΔE: {std_de:.4f}")

print("\nРаспределение ошибок ΔE_CAM16:")
bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 100.0]
for i in range(len(bins) - 1):
    count = np.sum((distances >= bins[i]) & (distances < bins[i+1]))
    pct = count / len(distances) * 100
    print(f"  {bins[i]:.1f} – {bins[i+1]:.1f}: {count} точек ({pct:.1f}%)")