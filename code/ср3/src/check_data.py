import pandas as pd
import numpy as np

x_train_path = "../data/X_train_grid_40_p50_D65.xlsx"
y_train_path = "../data/Y_train_grid_40_p50_D65.csv"
x_test_path = "../data/X_test_DC_p50_D65 (1).xlsx"
y_test_path = "../data/Y_test_DC_p50_D65.xlsx"

print("Чтение X_train")
df_x_train = pd.read_excel(x_train_path, header=None)
print(f"Размер: {df_x_train.shape}")
print("Первые 3 строки:")
print(df_x_train.head(3))
print()

print("Чтение Y_train")
df_y_train_raw = pd.read_csv(y_train_path, header=None)
print(f"Размер: {df_y_train_raw.shape}")
print("Первые 3 строки:")
print(df_y_train_raw.head(3))
print()

print("Чтение X_test")
df_x_test = pd.read_excel(x_test_path, header=None)
print(f"Размер: {df_x_test.shape}")
print("Первые 3 строки:")
print(df_x_test.head(3))
print()

print("Чтение Y_test")
df_y_test = pd.read_excel(y_test_path, header=None)
print(f"Размер: {df_y_test.shape}")
print("Первые 3 строки:")
print(df_y_test.head(3))
print()

print("Проверка парсинга Y_train")
y_train_list = []
for val in df_y_train_raw[0]:
    parts = str(val).split(',')
    rgb = [float(p) for p in parts]
    y_train_list.append(rgb)
Y_train = np.array(y_train_list, dtype=np.float32)
print(f"Размер после парсинга: {Y_train.shape}")
print("Первые 3 строки после парсинга:")
print(Y_train[:3])