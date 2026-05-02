import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import numpy as np
import os
from cam16_approximator import CAM16Approximator

class SimpleAutoencoder(nn.Module):
    def __init__(self, use_cam16_layer=False):
        super(SimpleAutoencoder, self).__init__()
        self.use_cam16_layer = use_cam16_layer
        
        if use_cam16_layer:
            self.cam16_layer = CAM16Approximator(hidden_size=64)
            self.cam16_layer.load_state_dict(torch.load("cam16_approximator.pth"))
            for param in self.cam16_layer.parameters():
                param.requires_grad = False
        
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        if self.use_cam16_layer:
            batch_size, channels, height, width = x.shape
            x_flat = x.permute(0, 2, 3, 1).reshape(-1, channels)
            cam16_flat = self.cam16_layer(x_flat)
            x = cam16_flat.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)
        
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def load_images(folder_path, target_size=(128, 128)):
    images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, target_size)
            img = img.astype(np.float32) / 255.0
            images.append(img)
    return np.array(images)

def train_autoencoder(model, images, epochs=100, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    X_tensor = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    print(f"Обучение автоэнкодера. Использование CAM16 слоя: {model.use_cam16_layer}")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        X_pred = model(X_tensor)
        loss = criterion(X_pred, X_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"Эпоха {epoch + 1}/{epochs}, Loss: {loss.item():.6f}")
    
    return model

def compare_results(model_standard, model_cam16, images):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tensor = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
    
    model_standard.eval()
    model_cam16.eval()
    
    with torch.no_grad():
        pred_standard = model_standard(X_tensor).cpu().permute(0, 2, 3, 1).numpy()
        pred_cam16 = model_cam16(X_tensor).cpu().permute(0, 2, 3, 1).numpy()
    
    mse_standard = np.mean((images - pred_standard) ** 2)
    mse_cam16 = np.mean((images - pred_cam16) ** 2)
    
    print(f"MSE стандартного автоэнкодера: {mse_standard:.6f}")
    print(f"MSE автоэнкодера с CAM16 слоем: {mse_cam16:.6f}")
    
    for i in range(min(3, len(images))):
        cv2.imwrite(f"original_{i}.jpg", (images[i] * 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(f"standard_{i}.jpg", (pred_standard[i] * 255).astype(np.uint8)[:, :, ::-1])
        cv2.imwrite(f"cam16_{i}.jpg", (pred_cam16[i] * 255).astype(np.uint8)[:, :, ::-1])
    
    print("Сохранены изображения: original_0.jpg, standard_0.jpg, cam16_0.jpg")

if __name__ == "__main__":
    images = load_images("img")
    print(f"Загружено {len(images)} изображений")
    
    model_standard = SimpleAutoencoder(use_cam16_layer=False)
    model_standard = train_autoencoder(model_standard, images, epochs=200, lr=0.001)
    
    model_cam16 = SimpleAutoencoder(use_cam16_layer=True)
    model_cam16 = train_autoencoder(model_cam16, images, epochs=200, lr=0.001)
    
    compare_results(model_standard, model_cam16, images)