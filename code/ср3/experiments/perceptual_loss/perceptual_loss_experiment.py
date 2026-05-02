"""
ЭКСПЕРИМЕНТ: СРАВНЕНИЕ MSE LOSS И ПЕРЦЕПТУАЛЬНОГО CAM16-UCS LOSS

Цель: показать, что обучение нейросети с функцией потерь на основе CAM16-UCS
даёт визуально более качественное восстановление цвета, чем обучение с обычной MSE в RGB.

Задача: восстановление затемнённых изображений.
Архитектура: простая свёрточная сеть (SimpleRestorationNet).
Метрики сравнения: визуальное качество (субъективно) и значения loss (объективно).

Результат: в папке outputs/perceptual_loss сохраняются пары изображений:
- затемнённое (dark)
- оригинальное (original)
- восстановленное MSE-моделью (mse)
- восстановленное CAM16-моделью (cam16)
а также составное изображение (comparison) для каждой картинки.

Ожидаемый эффект: cam16 изображения должны иметь более естественные цвета.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.cam16_approximator import CAM16Approximator

device_cam = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cam16_model = CAM16Approximator().to(device_cam)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'cam16_approximator.pth'))
cam16_model.load_state_dict(torch.load(model_path, map_location=device_cam))
cam16_model.eval()
for param in cam16_model.parameters():
    param.requires_grad = False

class SimpleRestorationNet(nn.Module):
    def __init__(self):
        super(SimpleRestorationNet, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)

def load_images(folder, size=(128, 128)):
    images = []
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder, file)
            img = Image.open(path).convert('RGB')
            img = img.resize(size)
            img = np.array(img).astype(np.float32) / 255.0
            images.append(img)
    return np.array(images)

def darken_images(images, factor=0.3):
    dark = images * factor
    return np.clip(dark, 0.0, 1.0)

def cam16_loss_torch(pred, target):
    B, C, H, W = pred.shape
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    
    cam_pred = cam16_model(pred_flat)
    cam_target = cam16_model(target_flat)
    
    loss = torch.mean((cam_pred - cam_target) ** 2)
    return loss

def train_model(model, X, Y, loss_type="mse", epochs=150):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    mse_loss = nn.MSELoss()
    
    X_t = torch.tensor(X).permute(0, 3, 1, 2).to(device)
    Y_t = torch.tensor(Y).permute(0, 3, 1, 2).to(device)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        
        if loss_type == "mse":
            loss = mse_loss(pred, Y_t)
        else:
            loss = cam16_loss_torch(pred, Y_t)
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 30 == 0:
            print(f"{loss_type} | эпоха {epoch+1} | loss {loss.item():.6f}")
    
    return model

def save_results(model_mse, model_cam16, dark, bright, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    X = torch.tensor(dark).permute(0, 3, 1, 2).to(device)
    
    with torch.no_grad():
        pred_mse = model_mse(X).cpu().permute(0, 2, 3, 1).numpy()
        pred_cam = model_cam16(X).cpu().permute(0, 2, 3, 1).numpy()
    
    for i in range(min(3, len(dark))):
        orig_img = Image.fromarray((bright[i] * 255).astype(np.uint8))
        dark_img = Image.fromarray((dark[i] * 255).astype(np.uint8))
        mse_img = Image.fromarray((pred_mse[i] * 255).astype(np.uint8))
        cam_img = Image.fromarray((pred_cam[i] * 255).astype(np.uint8))
        
        orig_img.save(f"{output_dir}/original_{i}.jpg")
        dark_img.save(f"{output_dir}/dark_{i}.jpg")
        mse_img.save(f"{output_dir}/mse_{i}.jpg")
        cam_img.save(f"{output_dir}/cam16_{i}.jpg")
        
        # Создаём составное изображение в одну линию
        w, h = orig_img.size
        comparison = Image.new('RGB', (w * 4, h))
        comparison.paste(orig_img, (0, 0))
        comparison.paste(dark_img, (w, 0))
        comparison.paste(mse_img, (w * 2, 0))
        comparison.paste(cam_img, (w * 3, 0))
        comparison.save(f"{output_dir}/comparison_{i}.jpg")

if __name__ == "__main__":
    img_folder = "experiments/img"
    output_folder = "outputs/perceptual_loss"
    
    images = load_images(img_folder)
    dark_images = darken_images(images, factor=0.3)
    
    print("Обучение MSE модели")
    model_mse = train_model(SimpleRestorationNet(), dark_images, images, "mse")
    
    print("Обучение CAM16 модели")
    model_cam16 = train_model(SimpleRestorationNet(), dark_images, images, "cam16")
    
    save_results(model_mse, model_cam16, dark_images, images, output_folder)
    
    print("Готово. Результаты в", output_folder)