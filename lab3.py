from pathlib import Path
import math
import sys

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent


def ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def reconstruct(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Геодезическая дилатация маркера внутри бинарной маски до устойчивости."""
    marker = cv2.bitwise_and(marker, mask)
    neighborhood = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        expanded = cv2.bitwise_and(cv2.dilate(marker, neighborhood), mask)
        if np.array_equal(expanded, marker):
            return marker
        marker = expanded


def fill_holes(binary: np.ndarray) -> np.ndarray:
    """Восстанавливает внешний фон от границы; невосстановленный фон — отверстия."""
    background = cv2.bitwise_not(binary)
    border = np.zeros_like(binary)
    border[0, :] = background[0, :]
    border[-1, :] = background[-1, :]
    border[:, 0] = background[:, 0]
    border[:, -1] = background[:, -1]
    outer_background = reconstruct(border, background)
    holes = cv2.subtract(background, outer_background)
    return cv2.bitwise_or(binary, holes)


def directional_kernel(length: int, angle: int, width: int = 3) -> np.ndarray:
    """Линейный структурный элемент заданного направления."""
    kernel = np.zeros((length, length), dtype=np.uint8)
    center = length // 2
    radius = length // 2
    dx = round(radius * math.cos(math.radians(angle)))
    dy = round(radius * math.sin(math.radians(angle)))
    cv2.line(kernel, (center - dx, center - dy),
             (center + dx, center + dy), 1, width)
    return kernel


def find_bad_teeth(binary: np.ndarray) -> tuple[np.ndarray, ...]:
    """Возвращает промежуточные бинарные маски и маску дефектных мест."""
    solid = fill_holes(binary)

    core = cv2.morphologyEx(solid, cv2.MORPH_OPEN, ellipse(13))
    expected = cv2.dilate(core, ellipse(13))
    gaps = cv2.subtract(expected, solid)

    markers = np.zeros_like(binary)
    for angle in range(0, 180, 15):
        opened = cv2.morphologyEx(
            gaps, cv2.MORPH_OPEN, directional_kernel(11, angle)
        )
        markers = cv2.bitwise_or(markers, opened)

    defects = reconstruct(markers, gaps)
    return solid, core, expected, gaps, defects


def save_image(path: Path, image: np.ndarray) -> None:
    extension = path.suffix.lower()
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise OSError(f"Не удалось сохранить изображение: {path}")
    encoded.tofile(str(path))


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DIR / "Шестеренки.png"
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE_DIR / "output_lab3"
    if not source.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {source}")

    gray = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Не удалось прочитать изображение: {source}")
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    solid, core, expected, gaps, defects = find_bad_teeth(binary)

    output.mkdir(parents=True, exist_ok=True)
    for name, image in (
        ("01_binary.png", binary),
        ("02_filled.png", solid),
        ("03_core.png", core),
        ("04_expected.png", expected),
        ("05_candidate_gaps.png", gaps),
        ("06_defects.png", defects),
    ):
        save_image(output / name, image)

    overlay = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    overlay[defects != 0] = (0, 0, 255)
    save_image(output / "07_overlay.png", overlay)
    print(f"Маска дефектов: {output / '06_defects.png'}")
    print(f"Дефекты на исходном изображении: {output / '07_overlay.png'}")


if __name__ == "__main__":
    main()
