"""SIFT bag-of-visual-words image search."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors


def open_image(source: str | Path | object) -> Image.Image:
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def descriptors(image: Image.Image, max_features: int = 1500) -> np.ndarray:
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    _, values = cv2.SIFT_create(nfeatures=max_features).detectAndCompute(gray, None)
    return values if values is not None else np.empty((0, 128), dtype=np.float32)


def encode(image: Image.Image, model, max_features: int = 1500) -> np.ndarray | None:
    values = descriptors(image, max_features)
    if not len(values):
        return None
    labels = model.predict(values)
    histogram = np.bincount(labels, minlength=model.n_clusters).astype(np.float32)
    norm = np.linalg.norm(histogram)
    return histogram / norm if norm else None


class ImageSearch:
    def __init__(self, model, table: pd.DataFrame, root: Path, max_features: int = 1500):
        if table.empty:
            raise ValueError("База изображений пуста")
        if table["id"].duplicated().any():
            raise ValueError("Идентификаторы изображений должны быть уникальными")
        vectors = np.asarray([json.loads(item) for item in table["vector"]], dtype=np.float32)
        if vectors.shape != (len(table), model.n_clusters):
            raise ValueError("Размер векторов не совпадает с моделью")
        self.model = model
        self.table = table.reset_index(drop=True)
        self.root = root
        self.max_features = max_features
        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(vectors)

    @classmethod
    def load(cls, output_dir: str | Path) -> "ImageSearch":
        output_dir = Path(output_dir).resolve()
        with (output_dir / "kmeans.pkl").open("rb") as file:
            model = pickle.load(file)
        table = pd.read_csv(output_dir / "database.csv")
        config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
        return cls(model, table, output_dir, config["max_features"])

    def find(self, image: Image.Image, k: int) -> list[tuple[Path, float]]:
        if not 1 <= k <= len(self.table):
            raise ValueError(f"K должно быть от 1 до {len(self.table)}")
        vector = encode(image, self.model, self.max_features)
        if vector is None:
            raise ValueError("SIFT не нашёл ключевых точек. Загрузите более детальное изображение.")
        distances, indices = self.neighbors.kneighbors(vector[None, :], n_neighbors=k)
        return [
            (self.root / self.table.iloc[int(index)]["path"], float(distance))
            for index, distance in zip(indices[0], distances[0])
        ]
