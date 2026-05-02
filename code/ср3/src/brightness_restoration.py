import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import numpy as np
import os
from cam16_approximator import CAM16Approximator

class BrightnessRestorationNet(nn.Module):
    def __init__(self, use_cam16_layer=False):
        super(BrightnessRestorationNet, self).__init__()
        self.use_cam16_layer = use_cam16_layer
        
        if use_cam16_layer:
            self.cam16_layer = CAM16Approximator(hidden_size=64)
            self.cam16_layer.load_state_dict(torch.load("cam16_approximator.pth"))
            self.cam16_layer.eval()
            
            self.inverse_cam16 = CAM16Approximator(hidden_size=64)
            self.inverse_cam16.load_state_dict(torch.load("inverse_cam16.pth"))
            self.inverse_cam16.eval()
        
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, 3, stride=1, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        if self.use_cam16_layer:
            batch_size, channels, height, width = x.shape
            x_flat = x.permute(0, 2, 3, 1).reshape(-1, channels)
            cam16_flat = self.cam16_layer(x_flat)
            cam16_image = cam16_flat.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
            
            out = self.model(cam16_image)
            
            out_flat = out.permute(0, 2, 3, 1).reshape(-1, channels)
            rgb_flat = self.inverse_cam16(out_flat)
            rgb_image = rgb_flat.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
            return rgb_image
        else:
            return self.model(x)
        
def load_and_darken_images(folder_path, target_size=(128, 128), darken_factor=0.3):
    images = []
    darkened = []
    for filename in os.listdir(folder_path):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, target_size)
            img = img.astype(np.float32) / 255.0
            
            dark = img * darken_factor
            dark = np.clip(dark, 0.0, 1.0)
            
            images.append(img)
            darkened.append(dark)
    
    return np.array(images), np.array(darkened)

def train_brightness_restoration(model, dark_images, bright_images, epochs=100, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    X_tensor = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    Y_tensor = torch.tensor(bright_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    print(f"Обучение модели восстановления яркости. CAM16 слой: {model.use_cam16_layer}")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        X_pred = model(X_tensor)
        loss = criterion(X_pred, Y_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"Эпоха {epoch + 1}/{epochs}, Loss: {loss.item():.6f}")
    
    return model

def compare_results(model_standard, model_cam16, dark_images, bright_images):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tensor = torch.tensor(dark_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    model_standard.eval()
    model_cam16.eval()
    
    with torch.no_grad():
        pred_standard = model_standard(X_tensor).cpu().permute(0, 2, 3, 1).numpy()
        pred_cam16 = model_cam16(X_tensor).cpu().permute(0, 2, 3, 1).numpy()
    
    for i in range(min(3, len(dark_images))):
        cv2.imwrite(f"dark_{i}.jpg", (dark_images[i] * 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(f"bright_original_{i}.jpg", (bright_images[i] * 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(f"restored_standard_{i}.jpg", (pred_standard[i] * 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(f"restored_cam16_{i}.jpg", (pred_cam16[i] * 255).astype(np.uint8)[:, :, ::-1])
    
    print("Сохранены изображения для визуального сравнения")

if __name__ == "__main__":
    bright_images, dark_images = load_and_darken_images("img", darken_factor=0.3)
    print(f"Загружено {len(bright_images)} изображений")
    
    model_standard = BrightnessRestorationNet(use_cam16_layer=False)
    model_standard = train_brightness_restoration(model_standard, dark_images, bright_images, epochs=1000, lr=0.001)
    
    model_cam16 = BrightnessRestorationNet(use_cam16_layer=True)
    model_cam16 = train_brightness_restoration(model_cam16, dark_images, bright_images, epochs=1000, lr=0.001)
    
    compare_results(model_standard, model_cam16, dark_images, bright_images)