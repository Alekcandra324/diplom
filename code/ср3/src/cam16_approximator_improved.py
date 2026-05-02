import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import sys
import os
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.losses import rgb_to_cam16ucs

class CAM16Approximator(nn.Module):
    def __init__(self, hidden_size=32):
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

def prepare_data(x_train_path, y_train_path, x_test_path, y_test_path, val_size=0.2):
    print("Загрузка и подготовка данных")

    df_x_train = pd.read_excel(x_train_path, header=None)
    X_train_raw = df_x_train.values.astype(np.float32)

    df_x_test = pd.read_excel(x_test_path, header=None)
    X_test = df_x_test.values.astype(np.float32)

    print(f"Загружено X_train: {X_train_raw.shape[0]} точек")
    print(f"Загружено X_test: {X_test.shape[0]} точек")

    print("Вычисление CAM16-UCS для X_train...")
    cam16_train = []
    for i in range(X_train_raw.shape[0]):
        rgb = X_train_raw[i].reshape(1, 1, 3)
        cam = rgb_to_cam16ucs(rgb)
        cam16_train.append(cam[0, 0, :])
        if (i + 1) % 5000 == 0:
            print(f"  Обработано {i + 1} точек")
    Y_train_raw = np.array(cam16_train, dtype=np.float32)

    print("Вычисление CAM16-UCS для X_test...")
    cam16_test = []
    for i in range(X_test.shape[0]):
        rgb = X_test[i].reshape(1, 1, 3)
        cam = rgb_to_cam16ucs(rgb)
        cam16_test.append(cam[0, 0, :])
    Y_test = np.array(cam16_test, dtype=np.float32)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X_train_raw, Y_train_raw, test_size=val_size, random_state=42
    )

    print(f"Обучающая выборка: {X_train.shape[0]} точек")
    print(f"Валидационная выборка: {X_val.shape[0]} точек")
    print(f"Тестовая выборка: {X_test.shape[0]} точек")

    return (X_train, Y_train,
            X_val, Y_val,
            X_test, Y_test)

def train_approximator(model, X_train, Y_train, X_val, Y_val,
                       epochs=300, batch_size=512, lr=0.001, patience=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32).to(device)

    dataset_size = X_train.shape[0]
    n_batches = dataset_size // batch_size

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    print(f"Начало обучения. Эпох: {epochs}, Размер батча: {batch_size}")

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(dataset_size)
        X_shuffled = X_train_t[indices]
        Y_shuffled = Y_train_t[indices]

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

        avg_train_loss = epoch_loss / n_batches

        model.eval()
        with torch.no_grad():
            Y_val_pred = model(X_val_t)
            val_loss = criterion(Y_val_pred, Y_val_t).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            print(f"Эпоха {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if patience_counter >= patience:
            print(f"Ранняя остановка на эпохе {epoch+1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model

def test_approximator(model, X_test, Y_test):
    device = next(model.parameters()).device
    model.eval()

    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

    with torch.no_grad():
        Y_pred = model(X_tensor).cpu().numpy()

    diff = Y_pred - Y_test
    distances = np.sqrt(np.sum(diff ** 2, axis=1))

    print(f"Средняя ошибка на тестовой выборке в CAM16-UCS: {np.mean(distances):.4f}")
    print(f"Максимальная ошибка: {np.max(distances):.4f}")
    print(f"Минимальная ошибка: {np.min(distances):.4f}")

    return distances

if __name__ == "__main__":
    x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
    y_train_path = "../data/Y_train_grid_40_p50_D65.csv"
    x_test_path = "../data/X_test_DC_p50_D65 (1).xlsx"
    y_test_path = "../data/Y_test_DC_p50_D65.xlsx"

    (X_train, Y_train,
     X_val, Y_val,
     X_test, Y_test) = prepare_data(x_train_path, y_train_path,
                                    x_test_path, y_test_path, val_size=0.2)

    model = CAM16Approximator(hidden_size=64)
    model = train_approximator(model, X_train, Y_train,
                               X_val, Y_val,
                               epochs=500, batch_size=512, lr=0.001, patience=30)

    torch.save(model.state_dict(), "models/cam16_approximator_improved.pth")
    print("Модель сохранена в cam16_approximator_improved.pth")

    print("\nТестирование на отложенной выборке X_test")
    test_approximator(model, X_test, Y_test)