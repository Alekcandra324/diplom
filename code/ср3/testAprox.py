import torch
import pandas as pd
import numpy as np
from cam16_approximator import CAM16Approximator
from losses import rgb_to_cam16ucs

def test_on_holdout(model_path, x_test_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = CAM16Approximator(hidden_size=64).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    df_x_test = pd.read_excel(x_test_path, header=None)
    X_test = df_x_test.values.astype(np.float32)
    print(f"Загружено {X_test.shape[0]} тестовых точек")
    
    print("Вычисление эталонных значений CAM16-UCS...")
    Y_test_cam16 = []
    for i in range(X_test.shape[0]):
        rgb = X_test[i].reshape(1, 1, 3)
        cam = rgb_to_cam16ucs(rgb)
        Y_test_cam16.append(cam[0, 0, :])
    Y_test_cam16 = np.array(Y_test_cam16, dtype=np.float32)
    
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    Y_tensor = torch.tensor(Y_test_cam16, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        Y_pred = model(X_tensor)
        diff = Y_pred - Y_tensor
        distances = torch.sqrt(torch.sum(diff ** 2, dim=1))
        
        print(f"Средняя ошибка на тестовой выборке: {torch.mean(distances):.4f}")
        print(f"Максимальная ошибка на тестовой выборке: {torch.max(distances):.4f}")
        print(f"Минимальная ошибка на тестовой выборке: {torch.min(distances):.4f}")
    
    return distances.cpu().numpy()

if __name__ == "__main__":
    model_path = "cam16_approximator.pth"
    x_test_path = "../data/X_test_DC_p50_D65 (1).xlsx"
    test_on_holdout(model_path, x_test_path)