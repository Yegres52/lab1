"""Лабораторная 4: квантование яркости и бинаризация методом Оцу."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "Снимок экрана — 2026-10-08 в 14.01.34.png"
OUT = ROOT / "output_lab4"
LEVELS = 8           # Число уровней квантования: от 2 до 256.
TILE = 128           # Размер фрагмента для локального Оцу.
MIN_SPAN = 12        # Минимальный диапазон яркостей для деления.
MIN_FRACTION = 0.01  # Минимальная доля пикселей в дочернем классе.


def otsu(image):
    return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def hierarchical_thresholds(gray):
    """Рекурсивно делит классы яркости порогом Оцу, пока деление возможно."""
    thresholds = []
    min_pixels = max(1, int(gray.size * MIN_FRACTION))

    def split(values):
        if values.size < 2 * min_pixels or np.ptp(values) < MIN_SPAN:
            return
        threshold, _ = otsu(values.reshape(-1, 1))
        left, right = values[values <= threshold], values[values > threshold]
        if min(left.size, right.size) < min_pixels:
            return
        thresholds.append(int(threshold))
        split(left)
        split(right)

    split(gray.ravel())
    return sorted(thresholds)


def main():
    OUT.mkdir(exist_ok=True)
    with Image.open(IMAGE) as image:
        color = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)

    # 1–2. Полутона и равномерное квантование в LEVELS уровней.
    quantized = np.rint(gray.astype(float) * (LEVELS - 1) / 255)
    quantized = np.rint(quantized * 255 / (LEVELS - 1)).astype(np.uint8)

    # 3.1. Один порог Оцу для всего изображения.
    global_threshold, global_binary = otsu(gray)

    # 3.2. Свой порог Оцу для каждого квадратного фрагмента.
    local_binary = np.empty_like(gray)
    local_map = np.empty_like(gray)
    for y in range(0, gray.shape[0], TILE):
        for x in range(0, gray.shape[1], TILE):
            fragment = gray[y:y + TILE, x:x + TILE]
            threshold, binary = otsu(fragment)
            local_binary[y:y + TILE, x:x + TILE] = binary
            local_map[y:y + TILE, x:x + TILE] = threshold

    # 3.3. Иерархические пороги задают классы яркости для квантования.
    thresholds = hierarchical_thresholds(gray)
    classes = np.digitize(gray, thresholds, right=True)
    class_map = np.rint(classes * 255 / len(thresholds)).astype(np.uint8)
    counts = np.bincount(classes.ravel(), minlength=len(thresholds) + 1)
    sums = np.bincount(classes.ravel(), weights=gray.ravel(), minlength=len(counts))
    means = np.rint(sums / counts).astype(np.uint8)
    hierarchical = means[classes]

    results = {
        "00_original.png": color,
        "01_grayscale.png": gray,
        "02_uniform_quantization.png": quantized,
        "03_otsu_global.png": global_binary,
        "04_otsu_local.png": local_binary,
        "05_local_threshold_map.png": local_map,
        "06_otsu_hierarchical_classes.png": class_map,
        "06_otsu_hierarchical_quantization.png": hierarchical,
    }
    for name, result in results.items():
        Image.fromarray(result).save(OUT / name)

    (OUT / "thresholds.json").write_text(json.dumps({
        "global": int(global_threshold), "hierarchical": thresholds
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты: {OUT}")
    print(f"Глобальный порог: {int(global_threshold)}")
    print(f"Иерархические пороги: {thresholds}")


if __name__ == "__main__":
    main()
