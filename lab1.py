from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


OUT = Path("output")
OUT.mkdir(exist_ok=True)


def save_gray(array, name):
    Image.fromarray(array.astype(np.uint8), "L").save(OUT / name)


def gray_weighted(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    return 0.3 * r + 0.59 * g + 0.11 * b


def gray_average(rgb):
    return (rgb[:, :, 0] + rgb[:, :, 1] + rgb[:, :, 2]) / 3


# 1-3. Image processing
image_path = next(path for path in Path(".").iterdir() if path.suffix.lower() in [".png", ".jpg", ".jpeg"])
rgb = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)

gray1 = gray_weighted(rgb)
gray2 = gray_average(rgb)
diff = np.abs(gray1 - gray2)

save_gray(gray1, "gray_weighted.png")
save_gray(gray2, "gray_average.png")
save_gray(diff, "gray_difference.png")


# 4. Simple video fragment imitation: generate frames and compare neighbors
frames = []
for i in range(30):
    frame = Image.new("RGB", (320, 180), "black")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((30, 30, 290, 150), outline="gray", width=2)
    draw.ellipse((20 + i * 8, 70, 60 + i * 8, 110), fill="white")
    frames.append(frame)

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

frames[0].save(OUT / "source_fragment.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
diff_frames[0].save(OUT / "motion_difference.gif", save_all=True, append_images=diff_frames[1:], duration=80, loop=0)

print(f"Done. Results are in: {OUT}")
