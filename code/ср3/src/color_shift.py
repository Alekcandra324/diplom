import cv2
import numpy as np

def shift_red(input_path, output_path, red_value=30):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Файл {input_path} не найден")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32)
    img_float[..., 0] = img_float[..., 0] + red_value
    img_float = np.clip(img_float, 0, 255)
    img_result = img_float.astype(np.uint8)
    img_bgr = cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"Изображение с добавленным красным сохранено как {output_path}")

def shift_blue(input_path, output_path, blue_value=30):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Файл {input_path} не найден")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32)
    img_float[..., 2] = img_float[..., 2] + blue_value
    img_float = np.clip(img_float, 0, 255)
    img_result = img_float.astype(np.uint8)
    img_bgr = cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"Изображение с добавленным синим сохранено как {output_path}")

def shift_green(input_path, output_path, green_value=30):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Файл {input_path} не найден")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32)
    img_float[..., 1] = img_float[..., 1] + green_value
    img_float = np.clip(img_float, 0, 255)
    img_result = img_float.astype(np.uint8)
    img_bgr = cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"Изображение с добавленным зелёным сохранено как {output_path}")

def shift_hue(input_path, output_path, hue_shift=10):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Файл {input_path} не найден")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_hsv = img_hsv.astype(np.float32)
    img_hsv[..., 0] = img_hsv[..., 0] + hue_shift
    img_hsv[..., 0] = np.where(img_hsv[..., 0] > 179, img_hsv[..., 0] - 180, img_hsv[..., 0])
    img_hsv[..., 0] = np.where(img_hsv[..., 0] < 0, img_hsv[..., 0] + 180, img_hsv[..., 0])
    img_hsv = np.clip(img_hsv, 0, 255)
    img_result = img_hsv.astype(np.uint8)
    img_rgb_result = cv2.cvtColor(img_result, cv2.COLOR_HSV2RGB)
    img_bgr = cv2.cvtColor(img_rgb_result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"Изображение со сдвигом оттенка на {hue_shift} сохранено как {output_path}")

if __name__ == "__main__":
    shift_blue("test.jpg", "test_red.jpg", red_value=20)