"""
ВОССТАНОВЛЕНИЕ ИЗОБРАЖЕНИЙ: НЕЙРОСЕТЬ С CAM16-UCS LOSS

Этот скрипт обучает нейросеть восстанавливать затемнённые изображения
с перцептуальной функцией потерь на основе CAM16-UCS.
Аппроксиматор CAM16 используется для преобразования RGB -> J,a,b
внутри функции потерь.

Сравнение с restoration_baseline_mse.py показывает,
улучшает ли перцептуальный loss качество восстановления цвета.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import colour

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.losses import rgb_to_cam16ucs
from src.cam16_approximator_improved import CAM16Approximator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")

cam16_model = CAM16Approximator(hidden_size=64).to(device)
model_path = "models/cam16_approximator_improved.pth"
cam16_model.load_state_dict(torch.load(model_path, map_location=device))
cam16_model.eval()
for param in cam16_model.parameters():
    param.requires_grad = False

class RestorationNet(nn.Module):
    def __init__(self):
        super(RestorationNet, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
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

def cam16_loss(pred, target):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    cam_pred = cam16_model(pred_flat)
    cam_target = cam16_model(target_flat)
    return torch.mean((cam_pred - cam_target) ** 2)

def compute_metrics(original, restored):
    orig_uint8 = (original * 255).astype(np.uint8)
    rest_uint8 = (restored * 255).astype(np.uint8)
    
    mse_val = np.mean((original - restored) ** 2)
    psnr_val = psnr(orig_uint8, rest_uint8, data_range=255)
    ssim_val = ssim(orig_uint8, rest_uint8, channel_axis=2, data_range=255)
    
    orig_f = original.astype(np.float32)
    rest_f = restored.astype(np.float32)
    
    xyz_orig = colour.sRGB_to_XYZ(orig_f)
    xyz_rest = colour.sRGB_to_XYZ(rest_f)
    
    lab_orig = colour.XYZ_to_Lab(xyz_orig)
    lab_rest = colour.XYZ_to_Lab(xyz_rest)
    de00 = np.mean(colour.delta_E(lab_orig, lab_rest, method='CIE 2000'))
    
    cam_orig = rgb_to_cam16ucs(orig_f)
    cam_rest = rgb_to_cam16ucs(rest_f)
    de_cam16 = np.mean(np.sqrt(np.sum((cam_orig - cam_rest) ** 2, axis=-1)))
    
    return {'MSE': mse_val, 'PSNR': psnr_val, 'SSIM': ssim_val, 'ΔE00': de00, 'ΔE_CAM16': de_cam16}

def train_model(model, X, Y, epochs=150, lr=0.001):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    X_t = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    Y_t = torch.tensor(Y, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = cam16_loss(pred, Y_t)
        loss.backward()
        optimizer.step()
        scheduler.step(loss.item())
        
        if (epoch + 1) % 30 == 0:
            print(f"Эпоха {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    return model

def save_results(model, dark_images, bright_images, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    with torch.no_grad():
        pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
    
    all_metrics = []
    for i in range(len(dark_images)):
        metrics = compute_metrics(bright_images[i], pred[i])
        all_metrics.append(metrics)
        
        if i < 5:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(bright_images[i])
            axes[0].set_title('Оригинал')
            axes[0].axis('off')
            axes[1].imshow(dark_images[i])
            axes[1].set_title('Затемнённое')
            axes[1].axis('off')
            axes[2].imshow(np.clip(pred[i], 0, 1))
            axes[2].set_title('CAM16-UCS Loss')
            axes[2].axis('off')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/comparison_{i}.png", dpi=150)
            plt.show()
    
    avg_metrics = {key: np.mean([m[key] for m in all_metrics]) for key in all_metrics[0]}
    print("\nСредние метрики (CAM16-UCS loss):")
    for key, val in avg_metrics.items():
        print(f"  {key}: {val:.4f}")
    
    return avg_metrics

if __name__ == "__main__":
    img_folder = "experiments/img/trainHDR"
    output_dir = "outputs/restoration_cam16_loss"
    
    images = load_images(img_folder)
    dark_images = darken_images(images, factor=0.3)
    print(f"Загружено {len(images)} изображений")
    
    model = RestorationNet()
    model = train_model(model, dark_images, images, epochs=150, lr=0.001)
    
    os.makedirs("models/restoration", exist_ok=True)
    torch.save(model.state_dict(), "models/restoration/model_cam16_loss.pth")
    
    metrics_cam16 = save_results(model, dark_images, images, output_dir)