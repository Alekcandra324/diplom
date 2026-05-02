import numpy as np
from PIL import Image

def darken_image(input_path, output_path, factor=1.9):
    """
    Затемняет изображение на указанный коэффициент.
    
    Параметры:
    input_path: путь к исходному изображению
    output_path: путь для сохранения затемнённого изображения
    factor: коэффициент затемнения, от 0 до 1. 0.9 означает уменьшение яркости на 10%
    """
    img = Image.open(input_path)
    img_array = np.array(img).astype(np.float32)
    img_array = img_array * factor
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    darkened = Image.fromarray(img_array)
    darkened.save(output_path)

if __name__ == "__main__":
    darken_image("test.jpg", "test_dark.jpg", factor=1.5)
    print("Изображение затемнено и сохранено как test_dark.jpg")