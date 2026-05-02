"""
СРАВНЕНИЕ ЧЕТЫРЁХ ФУНКЦИЙ ПОТЕРЬ ДЛЯ ВОССТАНОВЛЕНИЯ ИЗОБРАЖЕНИЙ

Этот скрипт проводит полноценный эксперимент:
1. Загружает изображения из папки ../../img
2. Создаёт затемнённые версии (фактор 0.3)
3. Обучает четыре идентичные сети с разными loss-функциями:
   - MSE (обычная пиксельная ошибка)
   - ΔE₀₀ (CIEDE2000)
   - ΔE_ITP (ICtCp)
   - ΔE_CAM16-UCS (на основе CIECAM16)
4. Для каждой модели восстанавливает тестовые изображения
5. Вычисляет метрики (PSNR, SSIM, ΔE₀₀, ΔE_CAM16)
6. Сохраняет составные изображения в линию и выводит их на экран
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import colour
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.losses import rgb_to_cam16ucs
from src.cam16_approximator import CAM16Approximator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

cam16_model = CAM16Approximator().to(device)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'cam16_approximator.pth'))
cam16_model.load_state_dict(torch.load(model_path, map_location=device))
cam16_model.eval()
for param in cam16_model.parameters():
    param.requires_grad = False

class RestorationNet(nn.Module):
    def __init__(self):
        super(RestorationNet, self).__init__()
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

def rgb_to_xyz_torch(rgb):
    rgb = torch.clamp(rgb, 0.0, 1.0)
    M = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], device=rgb.device)
    return rgb @ M.T

def xyz_to_lab_torch(xyz):
    xyz_ref = torch.tensor([0.95047, 1.00000, 1.08883], device=xyz.device)
    xyz = xyz / xyz_ref
    mask = xyz > 0.008856
    t = xyz ** (1/3)
    f = torch.where(mask, t, 7.787 * xyz + 16/116)
    L = 116 * f[..., 1:2] - 16
    a = 500 * (f[..., 0:1] - f[..., 1:2])
    b = 200 * (f[..., 1:2] - f[..., 2:3])
    return torch.cat([L, a, b], dim=-1)

def xyz_to_ipt_torch(xyz):
    M1 = torch.tensor([
        [0.4002, 0.7075, -0.0807],
        [-0.2280, 1.1500, 0.0612],
        [0.0000, 0.0000, 0.9184]
    ], device=xyz.device)
    M2 = torch.tensor([
        [0.0489, 0.0141, 0.0206],
        [1.3341, -0.6168, -0.0175],
        [0.4295, -0.0581, -0.0007]
    ], device=xyz.device)
    lms = xyz @ M1.T
    lms_p = torch.sign(lms) * torch.abs(lms) ** 0.43
    ipt = lms_p @ M2.T
    return ipt

def delta_e_2000_loss(pred, target):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    xyz_pred = rgb_to_xyz_torch(pred_flat)
    xyz_target = rgb_to_xyz_torch(target_flat)
    lab_pred = xyz_to_lab_torch(xyz_pred)
    lab_target = xyz_to_lab_torch(xyz_target)
    return torch.mean((lab_pred - lab_target) ** 2)

def delta_e_itp_loss(pred, target):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    xyz_pred = rgb_to_xyz_torch(pred_flat)
    xyz_target = rgb_to_xyz_torch(target_flat)
    ipt_pred = xyz_to_ipt_torch(xyz_pred)
    ipt_target = xyz_to_ipt_torch(xyz_target)
    return torch.mean((ipt_pred - ipt_target) ** 2)

def delta_e_cam16_loss(pred, target):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    cam_pred = cam16_model(pred_flat)
    cam_target = cam16_model(target_flat)
    return torch.mean((cam_pred - cam_target) ** 2)

def train_model(model, X, Y, loss_type, epochs=150):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    X_t = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    Y_t = torch.tensor(Y, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    loss_functions = {
        'mse': nn.MSELoss(),
        'de00': delta_e_2000_loss,
        'de_itp': delta_e_itp_loss,
        'cam16': delta_e_cam16_loss
    }
    
    loss_fn = loss_functions[loss_type]
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = loss_fn(pred, Y_t)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 30 == 0:
            print(f"  {loss_type} | эпоха {epoch+1} | loss {loss.item():.6f}")
    
    return model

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
    
    return {
        'MSE': mse_val,
        'PSNR': psnr_val,
        'SSIM': ssim_val,
        'ΔE00': de00,
        'ΔE_CAM16': de_cam16
    }

def save_and_display_results(images, dark_images, models, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    loss_types = list(models.keys())
    preds = {}
    for loss_type in loss_types:
        model = models[loss_type]
        model.eval()
        with torch.no_grad():
            pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
        preds[loss_type] = pred
    
    for i in range(len(images)):
        fig, axes = plt.subplots(1, 2 + len(loss_types), figsize=(18, 5))
        
        titles = ['Оригинал', 'Затемнённое']
        images_to_show = [images[i], dark_images[i]]
        
        for loss_type in loss_types:
            titles.append(f'Восстановленное\n{loss_type.upper()}')
            images_to_show.append(preds[loss_type][i])
        
        for ax, img, title in zip(axes, images_to_show, titles):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title, fontsize=12)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/comparison_line_{i}.png", dpi=150, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    img_folder = "experiments/img"
    output_dir = "outputs/all_losses_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    images = load_images(img_folder)
    dark_images = darken_images(images, factor=0.3)
    print(f"Загружено {len(images)} изображений")
    
    loss_types = ['mse', 'de00', 'de_itp', 'cam16']
    models = {}
    
    for loss_type in loss_types:
        print(f"\nОбучение модели с loss = {loss_type}")
        model = train_model(RestorationNet(), dark_images, images, loss_type, epochs=1000)
        models[loss_type] = model
        torch.save(model.state_dict(), f"{output_dir}/model_{loss_type}.pth")
    
    print("\n" + "=" * 80)
    print("ВЫЧИСЛЕНИЕ МЕТРИК ДЛЯ ВСЕХ МОДЕЛЕЙ")
    print("=" * 80)
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    all_results = {loss: [] for loss in loss_types}
    
    for loss_type in loss_types:
        model = models[loss_type]
        model.eval()
        with torch.no_grad():
            pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
        
        for i in range(len(images)):
            Image.fromarray((pred[i] * 255).astype(np.uint8)).save(
                f"{output_dir}/restored_{loss_type}_{i}.jpg"
            )
            metrics = compute_metrics(images[i], pred[i])
            all_results[loss_type].append(metrics)
    
    with open(f"{output_dir}/metrics_summary.txt", 'w', encoding='utf-8') as f:
        f.write("СВОДКА МЕТРИК ПО ВСЕМ МОДЕЛЯМ\n")
        f.write("=" * 60 + "\n\n")
        
        for loss_type in loss_types:
            f.write(f"Модель с loss = {loss_type}\n")
            f.write("-" * 30 + "\n")
            avg_metrics = {key: np.mean([m[key] for m in all_results[loss_type]]) 
                          for key in all_results[loss_type][0].keys()}
            for key, val in avg_metrics.items():
                f.write(f"  {key}: {val:.6f}\n")
            f.write("\n")
    
    save_and_display_results(images, dark_images, models, output_dir)
    
    print(f"\nВсе результаты сохранены в {output_dir}")