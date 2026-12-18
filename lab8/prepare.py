"""Download example datasets, train a visual vocabulary, and index photos."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import shutil
import ssl
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import certifi
from sklearn.cluster import MiniBatchKMeans

from search import descriptors, encode, open_image


COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
VOC_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def download_archive(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Загрузка {url}", flush=True)
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context, timeout=60) as source, partial.open("wb") as file:
        shutil.copyfileobj(source, file)
    partial.replace(target)


def download_examples(data_dir: Path, database_count: int) -> tuple[Path, Path]:
    train_dir, database_dir = data_dir / "coco128", data_dir / "voc2012"
    if len(list(train_dir.glob("*.jpg"))) < 128:
        archive = data_dir / "coco128.zip"
        download_archive(COCO_URL, archive)
        train_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            members = sorted(name for name in source.namelist() if name.startswith("coco128/images/train2017/") and name.endswith(".jpg"))
            for name in members[:128]:
                (train_dir / Path(name).name).write_bytes(source.read(name))
    if len(list(database_dir.glob("*.jpg"))) < database_count:
        archive = data_dir / "VOCtrainval_11-May-2012.tar"
        download_archive(VOC_URL, archive)
        database_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as source:
            members = sorted((item for item in source if item.isfile() and item.name.startswith("VOCdevkit/VOC2012/JPEGImages/") and item.name.endswith(".jpg")), key=lambda item: item.name)
            for member in members[:database_count]:
                stream = source.extractfile(member)
                if stream is not None:
                    with stream, (database_dir / Path(member.name).name).open("wb") as target:
                        while chunk := stream.read(1024 * 1024):
                            target.write(chunk)
    return train_dir, database_dir


def image_paths(directory: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS)
    return paths[:limit]


def sample_descriptors(paths: list[Path], limit: int, max_features: int, seed: int) -> np.ndarray:
    """Reservoir sample descriptors without holding the full collection in memory."""
    rng = random.Random(seed)
    sample = np.empty((limit, 128), dtype=np.float32)
    seen = 0
    for number, path in enumerate(paths, 1):
        try:
            values = descriptors(open_image(path), max_features)
        except (OSError, ValueError) as error:
            print(f"Пропуск {path}: {error}", flush=True)
            continue
        for value in values:
            if seen < limit:
                sample[seen] = value
            else:
                position = rng.randrange(seen + 1)
                if position < limit:
                    sample[position] = value
            seen += 1
        if number % 25 == 0:
            print(f"Обучение: {number}/{len(paths)} изображений, {seen} дескрипторов", flush=True)
    if seen == 0:
        raise ValueError("На обучающих изображениях не найдены ключевые точки")
    print(f"Всего дескрипторов: {seen}; в выборке: {min(seen, limit)}")
    return sample[:min(seen, limit)]


def build_index(paths: list[Path], model, output_dir: Path, max_features: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Absolute paths let the app work even when launched from another directory.
    with (output_dir / "database.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "path", "vector"])
        count = 0
        for number, path in enumerate(paths, 1):
            try:
                vector = encode(open_image(path), model, max_features)
            except (OSError, ValueError) as error:
                print(f"Пропуск {path}: {error}", flush=True)
                continue
            if vector is None:
                continue
            writer.writerow([number, str(path.resolve()), json.dumps(vector.tolist())])
            count += 1
            if number % 100 == 0:
                print(f"Индексация: {number}/{len(paths)} изображений", flush=True)
    if not count:
        raise ValueError("Ни одно изображение не удалось проиндексировать")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="скачать COCO128 и Pascal VOC 2012")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--train-dir", type=Path, help="свои изображения для обучения словаря")
    parser.add_argument("--database-dir", type=Path, help="свои изображения для поиска")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--database-count", type=int, default=1200)
    parser.add_argument("--clusters", type=int, default=512)
    parser.add_argument("--sample-size", type=int, default=200_000)
    parser.add_argument("--max-features", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_count, args.database_count, args.clusters, args.sample_size, args.max_features) < 1:
        parser.error("Все числовые параметры должны быть положительными")
    if args.download:
        train_dir, database_dir = download_examples(args.data_dir, args.database_count)
    else:
        train_dir = args.train_dir or args.data_dir / "coco128"
        database_dir = args.database_dir or args.data_dir / "voc2012"
    train_paths = image_paths(train_dir, args.train_count)
    database_paths = image_paths(database_dir, args.database_count)
    if len(train_paths) < args.train_count or len(database_paths) < args.database_count:
        parser.error(f"Недостаточно изображений: обучение {len(train_paths)}/{args.train_count}, база {len(database_paths)}/{args.database_count}")
    data = sample_descriptors(train_paths, args.sample_size, args.max_features, args.seed)
    if len(data) < args.clusters:
        parser.error(f"Для {args.clusters} кластеров нужно не менее {args.clusters} дескрипторов")
    print(f"Обучение словаря: {args.clusters} кластеров", flush=True)
    model = MiniBatchKMeans(n_clusters=args.clusters, batch_size=max(1024, args.clusters * 3), n_init=3, random_state=args.seed)
    model.fit(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "kmeans.pkl").open("wb") as file:
        pickle.dump(model, file)
    count = build_index(database_paths, model, args.output_dir, args.max_features)
    (args.output_dir / "config.json").write_text(
        json.dumps({"max_features": args.max_features, "clusters": args.clusters, "seed": args.seed}, indent=2),
        encoding="utf-8",
    )
    print(f"Готово: {count} изображений в {args.output_dir / 'database.csv'}")


if __name__ == "__main__":
    main()
