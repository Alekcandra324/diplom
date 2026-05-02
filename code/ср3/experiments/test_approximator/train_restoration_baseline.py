import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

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

def train_model(model, X, Y, epochs=150, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()
    
    X_t = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    Y_t = torch.tensor(Y, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_t)
        loss = criterion(pred, Y_t)
        loss.backward()
        optimizer.step()
        scheduler.step(loss.item())
        
        if (epoch + 1) % 30 == 0:
            print(f"Эпоха {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    return model

def save_results(model, dark_images, bright_images, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    X_t = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    with torch.no_grad():
        pred = model(X_t).cpu().permute(0, 2, 3, 1).numpy()
    
    for i in range(min(5, len(dark_images))):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(bright_images[i])
        axes[0].set_title('Оригинал')
        axes[0].axis('off')
        
        axes[1].imshow(dark_images[i])
        axes[1].set_title('Затемнённое')
        axes[1].axis('off')
        
        axes[2].imshow(np.clip(pred[i], 0, 1))
        axes[2].set_title('Восстановленное (Baseline MSE)')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/comparison_baseline_{i}.png", dpi=150, bbox_inches='tight')
        plt.show()
        
        Image.fromarray((bright_images[i] * 255).astype(np.uint8)).save(f"{output_dir}/original_{i}.jpg")
        Image.fromarray((dark_images[i] * 255).astype(np.uint8)).save(f"{output_dir}/dark_{i}.jpg")
        Image.fromarray((np.clip(pred[i], 0, 1) * 255).astype(np.uint8)).save(f"{output_dir}/restored_baseline_{i}.jpg")
    
    print(f"Результаты сохранены в {output_dir}")

if __name__ == "__main__":
    img_folder = "experiments/img"
    output_dir = "outputs/restoration_baseline"
    
    images = load_images(img_folder)
    dark_images = darken_images(images, factor=0.3)
    print(f"Загружено {len(images)} изображений")
    
    model = RestorationNet()
    model = train_model(model, dark_images, images, epochs=150, lr=0.001)
    
    os.makedirs("models/restoration", exist_ok=True)
    torch.save(model.state_dict(), "models/restoration/model_baseline.pth")
    print("Модель сохранена в models/restoration/model_baseline.pth")
    
    save_results(model, dark_images, images, output_dir)