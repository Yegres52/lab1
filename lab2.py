from pathlib import Path

import numpy as np
from PIL import Image


OUT = Path("output_lab2")
OUT.mkdir(exist_ok=True)


def save_rgb(array, name):
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGB").save(OUT / name)


def find_image():
    exts = [".png", ".jpg", ".jpeg"]
    return next(path for path in Path(".").iterdir() if path.suffix.lower() in exts)


def apply_lut(img, lut):
    return lut[np.clip(img, 0, 255).astype(np.uint8)]

def reference_color_correction(img):
    brightness = img.mean(axis=2)
    mask = brightness >= np.percentile(brightness, 95)
    reference = img[mask].mean(axis=0)
    return img * (255 / reference)

def gray_world(img):
    channel_means = img.mean(axis=(0, 1))
    gray_mean = channel_means.mean()
    return img * (gray_mean / channel_means)

def gamma_correction(img, gamma=0.65):
    normalized = img / 255
    return 255 * normalized**gamma

def piecewise_linear_correction(img):
    x = np.array([0, 70, 140, 255])
    y = np.array([0, 45, 190, 255])
    lut = np.interp(np.arange(256), x, y)
    return apply_lut(img, lut)

def spline_correction(img):
    x = np.array([0, 64, 128, 192, 255], dtype=np.float32)
    y = np.array([0, 40, 150, 225, 255], dtype=np.float32)
    lut = np.interp(np.arange(256), x, y)
    lut = np.convolve(lut, np.ones(9) / 9, mode="same")
    lut[0], lut[-1] = 0, 255
    return apply_lut(img, lut)

def histogram_normalization(img):
    result = np.zeros_like(img)
    for c in range(3):
        channel = img[:, :, c]
        min_value = channel.min()
        max_value = channel.max()
        result[:, :, c] = (channel - min_value) * 255 / (max_value - min_value)
    return result

def histogram_equalization(img):
    result = np.zeros_like(img)
    for c in range(3):
        channel = img[:, :, c].astype(np.uint8)
        hist, _ = np.histogram(channel.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
        result[:, :, c] = cdf[channel]
    return result


image_path = find_image()
image = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)

save_rgb(image, "00_original.png")
save_rgb(reference_color_correction(image), "01_reference_color.png")
save_rgb(gray_world(image), "02_gray_world.png")
save_rgb(gamma_correction(image), "03_gamma_function.png")
save_rgb(piecewise_linear_correction(image), "04_piecewise_linear.png")
save_rgb(spline_correction(image), "05_spline_function.png")
save_rgb(histogram_normalization(image), "06_histogram_normalization.png")
save_rgb(histogram_equalization(image), "07_histogram_equalization.png")

print(f"Done. Results are in: {OUT}")
