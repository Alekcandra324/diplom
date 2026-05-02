import numpy as np
import cv2
from losses import cam16ucs_loss

image_orig = cv2.imread("test5.jpg")
image_orig = cv2.cvtColor(image_orig, cv2.COLOR_BGR2RGB)

prediction = image_orig.astype(np.float32)
noise = np.random.randn(*prediction.shape) * 5
prediction = prediction + noise
prediction = np.clip(prediction, 0, 255).astype(np.uint8)

target = image_orig

loss_value = cam16ucs_loss(prediction, target)
print(f"CAM16-UCS loss между предсказанием и целью: {loss_value:.6f}")

mse_rgb = np.mean((prediction.astype(np.float32) - target.astype(np.float32)) ** 2)
print(f"MSE в RGB: {mse_rgb:.2f}")