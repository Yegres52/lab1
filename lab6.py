"""Лабораторная 6: сборка панорамы из кадров Panaram1.jpg–Panaram5.jpg."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
INPUT, OUTPUT = ROOT / "input_lab6", ROOT / "output_lab6"
FOCAL, LOWE_RATIO = 850, 0.75


def cylindrical(image):
    """Цилиндрическая проекция уменьшает искажения на краях панорамы."""
    h, w = image.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    angle = (x - w / 2) / FOCAL
    sx, sy = FOCAL * np.tan(angle) + w / 2, (y - h / 2) / np.cos(angle) + h / 2
    mask = ((sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < h - 1)).astype("uint8") * 255
    return cv2.remap(image, sx, sy, cv2.INTER_LINEAR), mask


def largest_rectangle(mask):
    """Самый большой прямоугольник без пустых пикселей на холсте."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=int)
    best_area, box = 0, (0, 0, w, h)
    for y, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x in range(w + 1):
            current, start = (int(heights[x]) if x < w else 0), x
            while stack and stack[-1][1] > current:
                left, bar = stack.pop()
                if (x - left) * bar > best_area:
                    best_area, box = (x - left) * bar, (left, y - bar + 1, x, y + 1)
                start = left
            if not stack or stack[-1][1] < current:
                stack.append((start, current))
    return box


def main():
    paths = sorted(INPUT.glob("Panaram*.jpg"),
                   key=lambda p: int(p.stem.removeprefix("Panaram")))
    if not 3 <= len(paths) <= 5:
        raise ValueError("Нужно 3–5 кадров Panaram1.jpg, Panaram2.jpg, ...")
    photos = [cv2.imread(str(path)) for path in paths]
    if any(photo is None for photo in photos):
        raise ValueError("Не удалось прочитать один из кадров")
    OUTPUT.mkdir(exist_ok=True)
    images, masks = zip(*(cylindrical(photo) for photo in photos))

    sift = cv2.SIFT_create(nfeatures=5000)
    features = [sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
                for image, mask in zip(images, masks)]
    for i, (image, (points, desc)) in enumerate(zip(images, features), 1):
        if desc is None:
            raise ValueError(f"Нет ключевых точек в кадре {i}")
        cv2.imwrite(str(OUTPUT / f"keypoints_{i}.jpg"), cv2.drawKeypoints(image, points, None))

    cumulative = [np.eye(3)]  # H'(0,i) = H(0,1) @ ... @ H(i-1,i).
    stats = []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i in range(len(images) - 1):
        kp0, des0 = features[i]
        kp1, des1 = features[i + 1]
        good = [a for a, b in matcher.knnMatch(des1, des0, k=2)
                if a.distance < LOWE_RATIO * b.distance]
        if len(good) < 4:
            raise ValueError(f"Мало совпадений между кадрами {i + 1} и {i + 2}")
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp0[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None or int(inliers.sum()) < 20:
            raise ValueError(f"Не найдена надёжная гомография для пары {i + 1}–{i + 2}")
        cumulative.append(cumulative[-1] @ H)
        selected = [m for m, keep in zip(good, inliers.ravel()) if keep][:70]
        preview = cv2.drawMatches(images[i + 1], kp1, images[i], kp0, selected, None)
        cv2.imwrite(str(OUTPUT / f"matches_{i + 1}_{i + 2}.jpg"), preview)
        stats.append({"frames": [i + 1, i + 2], "lowe_matches": len(good),
                      "ransac_inliers": int(inliers.sum()), "homography": H.tolist()})

    # Все H получены накоплением от первого кадра. Для устойчивого холста
    # переводим их в систему координат среднего кадра.
    reference = len(images) // 2
    transforms = [np.linalg.inv(cumulative[reference]) @ H for H in cumulative]
    h, w = images[0].shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None]
    all_corners = np.concatenate([cv2.perspectiveTransform(corners, H)[0]
                                  for H in transforms])
    low = np.floor(all_corners.min(axis=0)).astype(int)
    high = np.ceil(all_corners.max(axis=0)).astype(int)
    size = tuple(map(int, high - low))
    shift = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]])

    colors = np.zeros((size[1], size[0], 3), np.float32)
    weights = np.zeros((size[1], size[0]), np.float32)
    for image, mask, H in zip(images, masks, transforms):
        warp = shift @ H
        warped = cv2.warpPerspective(image, warp, size)
        weight = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        weight = cv2.warpPerspective(weight, warp, size)
        colors += warped * weight[..., None]
        weights += weight
    canvas = np.clip(colors / np.maximum(weights[..., None], 1e-6), 0, 255).astype("uint8")
    left, top, right, bottom = largest_rectangle(weights > 0)
    panorama = canvas[top:bottom, left:right]
    cv2.imwrite(str(OUTPUT / "canvas.png"), canvas)
    cv2.imwrite(str(OUTPUT / "panorama.png"), panorama)

    report = {"order": [p.name for p in paths], "pairs": stats,
              "cumulative_homographies": [H.tolist() for H in cumulative],
              "canvas_size": size, "crop": [left, top, right, bottom]}
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Панорама: {OUTPUT / 'panorama.png'} ({panorama.shape[1]}×{panorama.shape[0]})")


if __name__ == "__main__":
    main()
