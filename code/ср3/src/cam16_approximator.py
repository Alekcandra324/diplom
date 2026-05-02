import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from src.losses import rgb_to_cam16ucs

class CAM16Approximator(nn.Module):
    def __init__(self, hidden_size=64):
        super(CAM16Approximator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 3)
        )
    
    def forward(self, x):
        return self.model(x)

def prepare_data(x_train_path, y_train_path):
    print("Загрузка и подготовка данных")
    df_x = pd.read_excel(x_train_path, header=None)
    X_rgb = df_x.values.astype(np.float32)
    
    print(f"Загружено {X_rgb.shape[0]} точек RGB")
    print("Вычисление CAM16-UCS для всех точек...")
    
    cam16_list = []
    for i in range(X_rgb.shape[0]):
        rgb = X_rgb[i].reshape(1, 1, 3)
        cam = rgb_to_cam16ucs(rgb)
        cam16_list.append(cam[0, 0, :])
        
        if (i + 1) % 5000 == 0:
            print(f"Обработано {i + 1} точек")
    
    Y_cam16 = np.array(cam16_list, dtype=np.float32)
    print(f"Форма Y_cam16: {Y_cam16.shape}")
    
    return X_rgb, Y_cam16

def train_approximator(X_rgb, Y_cam16, epochs=100, batch_size=256, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    
    model = CAM16Approximator(hidden_size=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    X_tensor = torch.tensor(X_rgb, dtype=torch.float32).to(device)
    Y_tensor = torch.tensor(Y_cam16, dtype=torch.float32).to(device)
    
    dataset_size = X_rgb.shape[0]
    n_batches = dataset_size // batch_size
    
    print(f"Начало обучения. Эпох: {epochs}, Размер батча: {batch_size}")
    
    for epoch in range(epochs):
        indices = torch.randperm(dataset_size)
        X_shuffled = X_tensor[indices]
        Y_shuffled = Y_tensor[indices]
        
        epoch_loss = 0.0
        
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size
            
            X_batch = X_shuffled[start_idx:end_idx]
            Y_batch = Y_shuffled[start_idx:end_idx]
            
            optimizer.zero_grad()
            Y_pred = model(X_batch)
            loss = criterion(Y_pred, Y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / n_batches
            print(f"Эпоха {epoch + 1}/{epochs}, Средняя ошибка: {avg_loss:.6f}")
    
    return model

def test_approximator(model, X_test, Y_test_cam16):
    device = next(model.parameters()).device
    model.eval()
    
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    Y_tensor = torch.tensor(Y_test_cam16, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        Y_pred = model(X_tensor)
        diff = Y_pred - Y_tensor
        distances = torch.sqrt(torch.sum(diff ** 2, dim=1))
        
        print(f"Средняя ошибка аппроксимации в CAM16-UCS: {torch.mean(distances):.4f}")
        print(f"Максимальная ошибка: {torch.max(distances):.4f}")
    
    return distances.cpu().numpy()

if __name__ == "__main__":
    x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
    y_train_path = "../data/Y_train_grid_40_p50_D65.csv"
    
    X_rgb, Y_cam16 = prepare_data(x_train_path, y_train_path)
    
    model = train_approximator(X_rgb, Y_cam16, epochs=50, batch_size=512, lr=0.001)
    
    torch.save(model.state_dict(), "cam16_approximator.pth")
    print("Модель сохранена в cam16_approximator.pth")
    
    print("Тестирование на обучающей выборке")
    test_approximator(model, X_rgb, Y_cam16)