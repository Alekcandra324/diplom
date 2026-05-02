import torch
import pandas as pd
import numpy as np
from cam16_approximator import CAM16Approximator, train_approximator
from losses import rgb_to_cam16ucs

x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
df_x = pd.read_excel(x_train_path, header=None)
X_rgb = df_x.values.astype(np.float32)

print("Вычисление CAM16-UCS для всех точек...")
Y_cam16 = []
for i in range(X_rgb.shape[0]):
    rgb = X_rgb[i].reshape(1, 1, 3)
    cam = rgb_to_cam16ucs(rgb)
    Y_cam16.append(cam[0, 0, :])
Y_cam16 = np.array(Y_cam16, dtype=np.float32)

print("Обучение обратного аппроксиматора CAM16-UCS -> RGB")
inverse_model = train_approximator(Y_cam16, X_rgb, epochs=50, batch_size=512, lr=0.001)

torch.save(inverse_model.state_dict(), "inverse_cam16.pth")
print("Модель сохранена в inverse_cam16.pth")