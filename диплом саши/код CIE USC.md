```
import cv2

import numpy as np

import matplotlib.pyplot as plt

import colour

import os

  

# --- функция: RGB -> CAM16-UCS ---

def rgb_to_cam16ucs(image_rgb):

    # 1. Нормализация (0-255 -> 0-1)

    img = image_rgb / 255.0

  

    # 2. sRGB -> XYZ

    XYZ = colour.sRGB_to_XYZ(img)

  

    # 3. XYZ -> CAM16-UCS

    # стандартные условия наблюдения (как в sRGB)

    XYZ_w = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']

    XYZ_w = colour.xy_to_XYZ(XYZ_w)

  

    cam16ucs = colour.XYZ_to_CAM16UCS(

        XYZ,

        XYZ_w=XYZ_w,

        L_A=64,   # освещённость

        Y_b=20    # фон

    )

  

    return cam16ucs

  
  

# --- загрузка изображения ---

image = cv2.imread("test.jpg")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

  

# --- перевод ---

cam16 = rgb_to_cam16ucs(image)

  

# --- разложение ---

J = cam16[..., 0]

a = cam16[..., 1]

b = cam16[..., 2]

  

# --- визуализация ---

plt.figure(figsize=(12,4))

  

plt.subplot(1,4,1)

plt.imshow(image)

plt.title("RGB")

  

plt.subplot(1,4,2)

plt.imshow(J, cmap='gray')

plt.title("J (lightness)")

  

plt.subplot(1,4,3)

plt.imshow(a, cmap='coolwarm')

plt.title("a")

  

plt.subplot(1,4,4)

plt.imshow(b, cmap='coolwarm')

plt.title("b")

  

plt.tight_layout()

plt.show()
```

