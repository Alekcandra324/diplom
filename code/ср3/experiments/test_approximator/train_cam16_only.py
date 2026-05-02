import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.cam16_approximator_improved import CAM16Approximator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

cam16_model = CAM16Approximator(hidden_size=64).to(device)
model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'cam16_approximator_improved.pth'))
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

def cam16_loss(pred, target):
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, 3)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, 3)
    cam_pred = cam16_model(pred_flat)
    cam_target = cam16_model(target_flat)
    return torch.mean((cam_pred - cam_target) ** 2)

def train_model(model, X, Y, epochs=150):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    X_t = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    Y_t = torch.tensor(Y, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = cam16_loss(pred, Y_t)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 30 == 0:
            print(f"Эпоха {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    return model

def save_results(model, dark_images, bright_images, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    model.eval()
    with torch.no_grad():
        pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
    
    for i in range(len(dark_images)):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        images_to_show = [bright_images[i], dark_images[i], pred[i]]
        titles = ['Оригинал', 'Затемнённое', 'Восстановленное CAM16']
        
        for ax, img, title in zip(axes, images_to_show, titles):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title, fontsize=12)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/cam16_result_{i}.png", dpi=150, bbox_inches='tight')
        plt.show()
        
        Image.fromarray((pred[i] * 255).astype(np.uint8)).save(f"{output_dir}/restored_cam16_{i}.jpg")
        Image.fromarray((bright_images[i] * 255).astype(np.uint8)).save(f"{output_dir}/original_{i}.jpg")
        Image.fromarray((dark_images[i] * 255).astype(np.uint8)).save(f"{output_dir}/dark_{i}.jpg")

if __name__ == "__main__":
    img_folder = "experiments/img"
    output_dir = "outputs/cam16_only"
    os.makedirs(output_dir, exist_ok=True)
    
    images = load_images(img_folder)
    dark_images = darken_images(images, factor=0.3)
    print(f"Загружено {len(images)} изображений")
    
    print("Обучение модели с CAM16-UCS loss")
    
    model = train_model(RestorationNet(), dark_images, images, epochs=150)
    
    torch.save(model.state_dict(), f"{output_dir}/model_cam16.pth")
    print(f"Модель сохранена в {output_dir}/model_cam16.pth")
    
    save_results(model, dark_images, images, output_dir)
    print(f"Результаты сохранены в {output_dir}")