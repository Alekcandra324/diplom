"""
ТЕСТИРОВАНИЕ ОБУЧЕННОЙ МОДЕЛИ С MSE LOSS НА НОВЫХ ИЗОБРАЖЕНИЯХ

Загружает сохранённую модель, обученную с обычной MSE в RGB,
и применяет её к затемнённым изображениям.
Показывает результат визуально и считает метрики.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import colour

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.losses import rgb_to_cam16ucs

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
    filenames = []
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder, file)
            img = Image.open(path).convert('RGB')
            img = img.resize(size)
            img = np.array(img).astype(np.float32) / 255.0
            images.append(img)
            filenames.append(file)
    return np.array(images), filenames

def darken_images(images, factor=0.3):
    dark = images * factor
    return np.clip(dark, 0.0, 1.0)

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

def test_model(model_path, test_folder, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = RestorationNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Модель загружена из {model_path}")
    
    images, filenames = load_images(test_folder)
    dark_images = darken_images(images, factor=0.3)
    print(f"Загружено {len(images)} тестовых изображений")
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    with torch.no_grad():
        pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
    
    os.makedirs(output_dir, exist_ok=True)
    all_metrics = []
    
    for i in range(len(images)):
        metrics = compute_metrics(images[i], pred[i])
        all_metrics.append(metrics)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(images[i])
        axes[0].set_title('Оригинал')
        axes[0].axis('off')
        axes[1].imshow(dark_images[i])
        axes[1].set_title('Затемнённое')
        axes[1].axis('off')
        axes[2].imshow(np.clip(pred[i], 0, 1))
        axes[2].set_title('Восстановленное (MSE)')
        axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/test_{filenames[i]}", dpi=150)
        plt.show()
        
        Image.fromarray((np.clip(pred[i], 0, 1) * 255).astype(np.uint8)).save(
            f"{output_dir}/restored_{filenames[i]}"
        )
        
        print(f"{filenames[i]}: PSNR={metrics['PSNR']:.2f}, SSIM={metrics['SSIM']:.4f}, ΔE00={metrics['ΔE00']:.2f}, ΔE_CAM16={metrics['ΔE_CAM16']:.2f}")
    
    avg_metrics = {key: np.mean([m[key] for m in all_metrics]) for key in all_metrics[0]}
    print("\nСредние метрики по всем тестовым изображениям (MSE loss):")
    for key, val in avg_metrics.items():
        print(f"  {key}: {val:.4f}")
    
    return avg_metrics

if __name__ == "__main__":
    model_path = "models/restoration/model_mse_baseline.pth"
    test_folder = "experiments/img/test"
    output_dir = "outputs/restoration_mse_test"
    
    test_model(model_path, test_folder, output_dir)