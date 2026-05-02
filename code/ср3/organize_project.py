import os
import shutil


# Создаём папки, если их нет
folders = ['src', 'experiments', 'outputs', 'models']
for folder in folders:
    os.makedirs(folder, exist_ok=True)

# Списки файлов по категориям
main_modules = [
    'losses.py',
    'color_characterization.py',
    'cam16_approximator.py',
    'brightness_restoration.py',
    'autocoder.py'
]

utility_modules = [
    'darken.py',
    'color_shift.py',
    'check_data.py',
    'test_losses.py',
    'simulate_step.py',
    'testApprox.py',
    'train_inverse_cam16.py'
]

experiment_scripts = [
    'compare_cie.py',
    'compare_color_c.py',
    'experiments.py',
    'rgb_to_cam16uics.py'
]

model_files = [
    'cam16_approximator.pth',
    'inverse_cam16.pth'
]

# Перемещаем основные и вспомогательные модули в src
for file in main_modules + utility_modules:
    if os.path.exists(file):
        shutil.move(file, os.path.join('src', file))
        print(f'Перемещён: {file} -> src/')

# Перемещаем экспериментальные скрипты в experiments
for file in experiment_scripts:
    if os.path.exists(file):
        shutil.move(file, os.path.join('experiments', file))
        print(f'Перемещён: {file} -> experiments/')

# Перемещаем файлы моделей в models
for file in model_files:
    if os.path.exists(file):
        shutil.move(file, os.path.join('models', file))
        print(f'Перемещён: {file} -> models/')

# Перемещаем все .jpg и .png файлы из корня и папки img в outputs
image_extensions = ('.jpg', '.png')
for root, dirs, files in os.walk('.'):
    if root.startswith('./outputs') or root.startswith('./src') or root.startswith('./experiments'):
        continue
    for file in files:
        if file.lower().endswith(image_extensions):
            src_path = os.path.join(root, file)
            dst_path = os.path.join('outputs', file)
            # Если файл уже есть в outputs, переименовываем
            if os.path.exists(dst_path):
                base, ext = os.path.splitext(file)
                counter = 1
                while os.path.exists(os.path.join('outputs', f"{base}_{counter}{ext}")):
                    counter += 1
                dst_path = os.path.join('outputs', f"{base}_{counter}{ext}")
            shutil.move(src_path, dst_path)
            print(f'Перемещён: {src_path} -> {dst_path}')

print('Организация завершена.')