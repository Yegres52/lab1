from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
PHOTO = ROOT / "Снимок экрана — 2026-10-08 в 14.01.34.png"
VIDEO = ROOT / "lab1_video.mp4"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def save_gray(array, name):
    Image.fromarray(array.astype(np.uint8), "L").save(OUT / name)


def gray_weighted(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    return 0.3 * r + 0.59 * g + 0.11 * b


def gray_average(rgb):
    return (rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]) / 3


# 1–3. Два способа получения полутонового изображения из фотографии.
photo = Image.open(PHOTO).convert("RGB")
rgb = np.array(photo, dtype=np.float32)

gray1 = gray_weighted(rgb)
gray2 = gray_average(rgb)
diff = np.abs(gray1 - gray2)
diff_display = diff * (255 / diff.max())

photo.save(OUT / "source_image.png")
save_gray(gray1, "gray_weighted.png")
save_gray(gray2, "gray_average.png")
save_gray(diff, "gray_difference_raw.png")
save_gray(diff_display, "gray_difference.png")


# 4. Берём 30 кадров из видео; их разность показывает движение.
capture = cv2.VideoCapture(str(VIDEO))
frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
fps = capture.get(cv2.CAP_PROP_FPS)
selected = set(np.linspace(0, frame_count - 1, 30, dtype=int))
frames = []
for index in range(frame_count):
    ok, bgr = capture.read()
    if not ok:
        break
    if index in selected:
        rgb_frame = cv2.cvtColor(cv2.resize(bgr, (360, 640)), cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb_frame))
capture.release()
frames[0].save(OUT / "source_frame.png")

gray_frames = []
diff_frames = []

for i, frame in enumerate(frames):
    rgb_frame = np.array(frame, dtype=np.float32)
    gray = gray_weighted(rgb_frame)
    gray_frames.append(gray)
    save_gray(gray, f"frame_gray_{i:02d}.png")

    if i > 0:
        frame_diff = np.abs(gray_frames[i] - gray_frames[i - 1])
        diff_frames.append(Image.fromarray(frame_diff.astype(np.uint8), "L"))
        save_gray(frame_diff, f"frame_diff_{i - 1:02d}_{i:02d}.png")

duration = int(1000 * (frame_count - 1) / (len(frames) - 1) / fps)
frames[0].save(OUT / "source_fragment.gif", save_all=True,
               append_images=frames[1:], duration=duration, loop=0)
diff_frames[0].save(OUT / "motion_difference.gif", save_all=True,
                    append_images=diff_frames[1:], duration=duration, loop=0)

print(f"Done. Results are in: {OUT}")
