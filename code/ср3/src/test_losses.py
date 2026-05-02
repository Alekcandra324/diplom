import cv2
import numpy as np
from losses import cam16ucs_loss
from color_shift import shift_blue

image_names = ["test.jpg", "test2.jpg", "test3.jpg", "test4.jpg", "test5.jpg", "test6.jpg", "test7.jpg"]

for name in image_names:
    print(f"Обработка {name}")
    
    img_orig = cv2.imread(name)
    if img_orig is None:
        print(f"  Файл {name} не найден, пропускаю")
        continue
    img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
    
    shifted_name = name.replace(".jpg", "_blue.jpg")
    shift_blue(name, shifted_name, blue_value=25)
    
    img_shifted = cv2.imread(shifted_name)
    img_shifted = cv2.cvtColor(img_shifted, cv2.COLOR_BGR2RGB)
    
    loss_value = cam16ucs_loss(img_orig, img_shifted)
    print(f"  CAM16-UCS loss: {loss_value:.6f}")
    
    mse_rgb = np.mean((img_orig.astype(np.float32) - img_shifted.astype(np.float32)) ** 2)
    print(f"  MSE в RGB: {mse_rgb:.2f}")
    print()