"""Лабораторная 5: фильтрация и улучшение снимка по Гонсалесу."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "Снимок экрана — 2026-10-08 в 14.01.34.png"
SKELETON = ROOT / "Fig0343(a)(skeleton_orig).jpg"
OUT = ROOT / "output_lab5"
GAUSS_SIZE = 9
GAUSS_SIGMA = 1.5
LOW_PASS_SIGMA = 0.025  # Частота в циклах на пиксель.


def save(name, array, normalize=False, folder=OUT):
    """Сохраняет изображение; спектры и маски масштабирует для просмотра."""
    if normalize:
        array = cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(folder / name)


def spectrum(frequency_image):
    """Логарифмический амплитудный спектр для визуализации."""
    return 20 * np.log10(1 + np.abs(frequency_image))


def apply_frequency_filter(centered_spectrum, mask):
    """Умножает спектр на маску и выполняет обратное преобразование Фурье."""
    filtered = centered_spectrum * mask
    result = np.fft.ifft2(np.fft.ifftshift(filtered)).real
    return filtered, result


def enhance_skeleton():
    """Воспроизводит этапы (a)–(h) рис. 3.43 Гонсалеса и Вудса."""
    folder = OUT / "part2"
    folder.mkdir(exist_ok=True)
    with Image.open(SKELETON) as image:
        original = np.asarray(image.convert("L"), dtype=np.float32) / 255

    # (b) Лапласиан с положительным центром; (c) усиление резкости.
    lap_kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
                          dtype=np.float32)
    laplacian = cv2.filter2D(original, -1, lap_kernel)
    lap_sharp = np.clip(original + laplacian, 0, 1)

    # (d) Градиент Собеля; (e) усреднение в окне 5×5.
    gx = cv2.Sobel(original, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(original, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.abs(gx) + np.abs(gy)
    smooth_gradient = cv2.blur(gradient, (5, 5))

    # (f) Маска — произведение (c) и (e); (g) сумма с оригиналом.
    mask = lap_sharp * (smooth_gradient / smooth_gradient.max())
    sharpened = np.clip(original + mask, 0, 1)
    # (h) Степенное преобразование с γ = 0,5 и c = 1.
    final = np.sqrt(sharpened)

    stages = {
        "a_original.png": original * 255,
        "b_laplacian.png": laplacian,
        "c_laplacian_sharpened.png": lap_sharp * 255,
        "d_sobel_gradient.png": gradient,
        "e_smoothed_gradient.png": smooth_gradient,
        "f_mask.png": mask * 255,
        "g_sharpened.png": sharpened * 255,
        "h_final_gamma_0_5.png": final * 255,
    }
    for name, result in stages.items():
        save(name, result, normalize=name.startswith(("b_", "d_", "e_")),
             folder=folder)
    print(f"Улучшенный снимок: {folder / 'h_final_gamma_0_5.png'}")


def main():
    OUT.mkdir(exist_ok=True)
    with Image.open(IMAGE) as image:
        color = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)

    # 1–2. Ядро Гаусса и сглаживание через filter2D.
    axis = np.arange(GAUSS_SIZE) - GAUSS_SIZE // 2
    gaussian = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2)
                      / (2 * GAUSS_SIGMA ** 2))
    gaussian /= gaussian.sum()
    smooth = cv2.filter2D(gray, -1, gaussian)

    # 3. Ядро повышения резкости и его применение.
    sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float)
    spatial_sharp = cv2.filter2D(gray.astype(float), -1, sharpen)

    # 4. Преобразование Фурье с переносом нулевой частоты в центр.
    shifted = np.fft.fftshift(np.fft.fft2(gray))

    # 5–6. Координаты u, v измеряются в циклах на пиксель.
    height, width = gray.shape
    u, v = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(width)),
                       np.fft.fftshift(np.fft.fftfreq(height)))
    low_pass = np.exp(-(u ** 2 + v ** 2) / (2 * LOW_PASS_SIGMA ** 2))
    high_emphasis = 5 - 2 * np.cos(2 * np.pi * u) - 2 * np.cos(2 * np.pi * v)
    low_spectrum, low_result = apply_frequency_filter(shifted, low_pass)
    high_spectrum, high_result = apply_frequency_filter(shifted, high_emphasis)

    np.savetxt(OUT / "gaussian_kernel.txt", gaussian, fmt="%.6f")
    np.savetxt(OUT / "sharpen_kernel.txt", sharpen, fmt="%.0f")
    save("00_grayscale.png", gray)
    save("01_spatial_gaussian.png", smooth)
    save("02_spatial_sharpen.png", spatial_sharp)
    save("03_original_spectrum.png", spectrum(shifted), normalize=True)
    save("04_low_pass_mask.png", low_pass * 255)
    save("05_low_pass_spectrum.png", spectrum(low_spectrum), normalize=True)
    save("06_low_pass_result.png", low_result)
    save("07_high_emphasis_mask.png", high_emphasis, normalize=True)
    save("08_high_emphasis_spectrum.png", spectrum(high_spectrum), normalize=True)
    save("09_high_emphasis_result.png", high_result)
    print(f"Результаты сохранены в {OUT}")
    enhance_skeleton()


if __name__ == "__main__":
    main()
