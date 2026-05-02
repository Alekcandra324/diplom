"""
СКРИПТ СРАВНЕНИЯ СКОРОСТИ ВЫЧИСЛЕНИЯ CAM16-UCS

Назначение: сравнить время работы классической реализации CAM16-UCS
из библиотеки colour-science и нейросетевого аппроксиматора.

Тестируются четыре размера данных (от 1000 до 500000 пикселей)
и целое изображение 128x128. Для каждого размера делается несколько
запусков и вычисляется среднее время. Коэффициент ускорения
показывает, во сколько раз аппроксиматор быстрее оригинальной функции.

Результат: таблица с временем и ускорением для каждого размера.
"""

import time
import numpy as np
import torch
import sys
import os
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.losses import rgb_to_cam16ucs
from src.cam16_approximator_improved import CAM16Approximator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")

cam16_model = CAM16Approximator(hidden_size=64).to(device)
model_path = "models/cam16_approximator_improved.pth"
cam16_model.load_state_dict(torch.load(model_path, map_location=device))
cam16_model.eval()

n_pixels_list = [1000, 10000, 100000, 500000]
n_runs = 2

print("\nСравнение скорости: colour-science CAM16 vs нейросетевой аппроксиматор")
print("=" * 60)

for n_pixels in n_pixels_list:
    rgb_np = np.random.rand(n_pixels, 3).astype(np.float32)
    rgb_torch = torch.tensor(rgb_np, dtype=torch.float32).to(device)
    
    # Замер colour-science
    times_cs = []
    for _ in range(n_runs):
        start = time.perf_counter()
        for i in range(n_pixels):
            rgb = rgb_np[i].reshape(1, 1, 3)
            _ = rgb_to_cam16ucs(rgb)
        end = time.perf_counter()
        times_cs.append(end - start)
    avg_cs = np.mean(times_cs)
    
    # Замер аппроксиматора
    times_nn = []
    for _ in range(n_runs):
        start = time.perf_counter()
        with torch.no_grad():
            _ = cam16_model(rgb_torch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        times_nn.append(end - start)
    avg_nn = np.mean(times_nn)
    
    speedup = avg_cs / avg_nn if avg_nn > 0 else 0
    
    print(f"\nПикселей: {n_pixels}")
    print(f"  colour-science (среднее за {n_runs} запусков): {avg_cs:.4f} сек")
    print(f"  аппроксиматор (среднее за {n_runs} запусков): {avg_nn:.4f} сек")
    print(f"  Ускорение: ×{speedup:.1f}")

# Тест на целом изображении
print("\n" + "=" * 60)
print("Тест на изображении 128×128 (49152 пикселя)")

img = np.random.rand(128, 128, 3).astype(np.float32)
img_flat = img.reshape(-1, 3)
img_torch = torch.tensor(img_flat, dtype=torch.float32).to(device)

times_cs_img = []
for _ in range(5):
    start = time.perf_counter()
    _ = rgb_to_cam16ucs(img)
    end = time.perf_counter()
    times_cs_img.append(end - start)
avg_cs_img = np.mean(times_cs_img)

times_nn_img = []
for _ in range(5):
    start = time.perf_counter()
    with torch.no_grad():
        _ = cam16_model(img_torch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()
    times_nn_img.append(end - start)
avg_nn_img = np.mean(times_nn_img)

speedup_img = avg_cs_img / avg_nn_img if avg_nn_img > 0 else 0

print(f"  colour-science: {avg_cs_img:.4f} сек")
print(f"  аппроксиматор: {avg_nn_img:.4f} сек")
print(f"  Ускорение: ×{speedup_img:.1f}")