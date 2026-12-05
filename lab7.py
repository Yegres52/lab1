"""Лабораторная 7: MNIST, полносвязная сеть и две сверточные сети."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "output_lab7" / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "output_lab7" / ".cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


DATA, OUT = ROOT / "data_lab7", ROOT / "output_lab7"
EPOCHS, BATCH_SIZE, LEARNING_RATE = 8, 256, 0.001


class FullyConnected(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10)
        )

    def forward(self, x):
        return self.layers(x)


class Convolutional(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=6, dilation=6),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.features(x)


def run_epoch(model, loader, device, optimizer=None):
    """Одна эпоха обучения или оценки; возвращает ошибку и точность."""
    model.train(optimizer is not None)
    loss_sum = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        count = labels.size(0)
        loss_sum += loss.item() * count
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += count
    return {"loss": loss_sum / total, "accuracy": correct / total}


def save_samples(dataset):
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(dataset.data[i].numpy(), cmap="gray")
        ax.set_title(f"Метка: {int(dataset.targets[i])}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "mnist_samples.png", dpi=150)
    plt.close(fig)


def save_curves(history):
    epochs = range(1, EPOCHS + 1)
    for metric, title, ylabel, filename in (
        ("loss", "Ошибка по эпохам", "Ошибка", "loss_curves.png"),
        ("accuracy", "Точность по эпохам", "Точность", "accuracy_curves.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, scores in history.items():
            ax.plot(epochs, [item[metric] for item in scores["train"]], label=f"{name}: обучение")
            ax.plot(epochs, [item[metric] for item in scores["validation"]],
                    "--", label=f"{name}: валидация")
        ax.set(xlabel="Эпоха", ylabel=ylabel, title=title)
        ax.set_xticks(list(epochs))
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=150)
        plt.close(fig)


def main():
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))
    ])
    full_train = datasets.MNIST(DATA, train=True, download=True, transform=transform)
    test = datasets.MNIST(DATA, train=False, download=True, transform=transform)
    train, validation = random_split(full_train, [50_000, 10_000],
                                     generator=torch.Generator().manual_seed(42))
    loaders = {
        "train": DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
        "validation": DataLoader(validation, batch_size=BATCH_SIZE),
        "test": DataLoader(test, batch_size=BATCH_SIZE),
    }
    image, label = full_train[0]
    print(f"MNIST: обучение {len(train)}, валидация {len(validation)}, тест {len(test)}")
    print(f"Изображение: {tuple(image.shape)}, тип {image.dtype}, каналов {image.shape[0]}")
    print(f"Сырая матрица: {tuple(full_train.data[0].shape)}, тип {full_train.data.dtype}")
    print("784 = 28×28 пикселей; 10 = количество классов цифр (0–9)")
    save_samples(full_train)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Устройство: {device}")
    models = {
        "Linear": FullyConnected(),
        "Conv": Convolutional(),
        "Conv+Dropout": Convolutional(dropout=0.2),
    }
    history = {}
    for name, model in models.items():
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scores = {"train": [], "validation": []}
        for epoch in range(1, EPOCHS + 1):
            train_score = run_epoch(model, loaders["train"], device, optimizer)
            valid_score = run_epoch(model, loaders["validation"], device)
            scores["train"].append(train_score)
            scores["validation"].append(valid_score)
            print(f"{name}, эпоха {epoch}: "
                  f"train {train_score['accuracy']:.3f}, val {valid_score['accuracy']:.3f}",
                  flush=True)
        scores["test"] = run_epoch(model, loaders["test"], device)
        history[name] = scores
        print(f"{name}: итоговая точность на тесте {scores['test']['accuracy']:.3%}", flush=True)

    save_curves(history)
    (OUT / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    linear = history["Linear"]["test"]["accuracy"]
    conv = history["Conv"]["test"]["accuracy"]
    dropout = history["Conv+Dropout"]["test"]["accuracy"]
    print(f"Conv − Linear: {(conv - linear) * 100:+.2f} п.п.")
    print(f"Conv+Dropout − Conv: {(dropout - conv) * 100:+.2f} п.п.")
    print(f"Графики и метрики: {OUT}")


if __name__ == "__main__":
    main()
