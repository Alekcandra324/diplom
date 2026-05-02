import cv2
import numpy as np
import matplotlib.pyplot as plt
import colour
from darken import darken_image

def rgb_to_cam16ucs(image_rgb):
    if image_rgb.dtype == np.uint8:
        img = image_rgb.astype(np.float32) / 255.0
    else:
        img = image_rgb.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    XYZ = colour.sRGB_to_XYZ(img)
    XYZ_w = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
    XYZ_w = colour.xy_to_XYZ(XYZ_w)
    cam16ucs = colour.XYZ_to_CAM16UCS(
        XYZ,
        XYZ_w=XYZ_w,
        L_A=64,
        Y_b=20
    )
    return cam16ucs

def mse_cam16ucs(image1_rgb, image2_rgb):
    if image1_rgb.shape != image2_rgb.shape:
        h = min(image1_rgb.shape[0], image2_rgb.shape[0])
        w = min(image1_rgb.shape[1], image2_rgb.shape[1])
        image1_rgb = image1_rgb[:h, :w, :]
        image2_rgb = image2_rgb[:h, :w, :]
    cam1 = rgb_to_cam16ucs(image1_rgb)
    cam2 = rgb_to_cam16ucs(image2_rgb)
    diff = (cam1 - cam2) ** 2
    mse = np.mean(diff)
    return mse

darken_image("test2.jpg", "test2_dark.jpg", factor=1.9)
print("Изображение затемнено и сохранено")

image_orig = cv2.imread("test2.jpg")
if image_orig is None:
    raise FileNotFoundError("Файл test.jpg не найден")
image_orig = cv2.cvtColor(image_orig, cv2.COLOR_BGR2RGB)

image_dark = cv2.imread("test2_dark.jpg")
if image_dark is None:
    raise FileNotFoundError("Файл test_dark.jpg не найден")
image_dark = cv2.cvtColor(image_dark, cv2.COLOR_BGR2RGB)

mse_value = mse_cam16ucs(image_orig, image_dark)
print(f"MSE в CAM16-UCS: {mse_value:.6f}")

mse_rgb = np.mean((image_orig.astype(np.float32) - image_dark.astype(np.float32)) ** 2)
print(f"MSE в RGB: {mse_rgb:.2f}")