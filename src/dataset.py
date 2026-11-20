r"""UTKFace laden: Dateinamen lesen, festen Split bilden, PyTorch-Dataset.

Dateiname bei UTKFace: alter_geschlecht_ethnie_datum.jpg (Geschlecht: 0 = männlich, 1 = weiblich).
Quelle: Zhang, Song, Qi: Age Progression/Regression by Conditional Adversarial
Autoencoder, CVPR 2017 (UTKFace).

Testlauf: python src/dataset.py --data-dir C:\data\utkface\UTKFace
"""
import argparse
import csv
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SEED = 42
IMG_SIZE = 224
# ImageNet-Werte, weil wir ein auf ImageNet vortrainiertes ResNet nehmen (Transfer Learning)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_name(name):
    """Gibt (alter, geschlecht, ethnie) aus dem Dateinamen zurück, bei kaputtem Namen None."""
    parts = name.split("_")
    if len(parts) < 4:  # alter, geschlecht, ethnie und datum müssen da sein
        return None
    try:
        age, gender, ethnicity = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if gender not in (0, 1):
        return None
    return age, gender, ethnicity


def load_entries(data_dir):
    """Liest alle .jpg im Ordner. Gibt (eintraege, uebersprungene_namen) zurück."""
    # nach Namen (als Text) sortieren, nicht nach Path: die Reihenfolge von Path hängt
    # vom Betriebssystem ab (Windows ignoriert Groß/Klein), der Text-Vergleich nicht
    names = sorted(p.name for p in Path(data_dir).glob("*.jpg"))
    entries, skipped = [], []
    for name in names:
        parsed = parse_name(name)
        if parsed is None:
            skipped.append(name)
            continue
        age, gender, ethnicity = parsed
        entries.append({"file": name, "age": age, "gender": gender, "ethnicity": ethnicity})
    return entries, skipped


def make_split(entries, seed=SEED, train_frac=0.7, val_frac=0.15):
    """Teilt in train/val/test (70/15/15). Mit festem Seed immer gleich."""
    entries = sorted(entries, key=lambda e: e["file"])  # erst sortieren, dann mischen
    random.Random(seed).shuffle(entries)
    n_train = int(len(entries) * train_frac)
    n_val = int(len(entries) * val_frac)
    return {
        "train": entries[:n_train],
        "val": entries[n_train:n_train + n_val],
        "test": entries[n_train + n_val:],  # der Rest, damit kein Bild verloren geht
    }


def save_split_csv(splits, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Dateiname", "Alter", "Geschlecht", "Ethnie", "Split"])
        for split_name, part in splits.items():
            for e in part:
                writer.writerow([e["file"], e["age"], e["gender"], e["ethnicity"], split_name])


def make_transform(train=False, augment="basic"):
    """Vorverarbeitung für ein PIL-Bild. Die Demos nutzen dieselbe wie das Training.
    augment: "basic" wie bei den ersten Läufen, "webcam" stärker, damit das Modell mit
    Webcam-Bildern (anderes Licht, Winkel, Unschärfe) besser zurechtkommt."""
    steps = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train and augment == "basic":  # Augmentation nur beim Training, Val und Test bleiben unverändert
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    elif train and augment == "webcam":
        steps += [
            transforms.RandomHorizontalFlip(),
            # leicht gedreht, verschoben und gezoomt, wie ein Gesicht vor der Webcam
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            # anderes Licht und andere Kamerafarben
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            # manchmal unscharf, wie bei Bewegung oder einer schlechten Webcam
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
        ]
    steps += [
        transforms.ToTensor(),  # PIL (0..255) -> Tensor (0..1), Form 3 x H x W
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


class UTKFaceDataset(Dataset):
    """Gibt pro Eintrag (Bild als Tensor, Alter als float, Geschlecht als int) zurück."""

    def __init__(self, data_dir, entries, train=False, augment="basic"):
        self.data_dir = Path(data_dir)
        self.entries = entries
        self.transform = make_transform(train, augment)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        with Image.open(self.data_dir / e["file"]) as img:
            img = img.convert("RGB")  # falls mal ein Bild nicht RGB ist
        image = self.transform(img)
        # Alter bleibt unverändert (kein Abschneiden, keine Skalierung)
        return image, torch.tensor(e["age"], dtype=torch.float32), torch.tensor(e["gender"])


def print_summary(splits, skipped):
    entries = [e for part in splits.values() for e in part]
    ages = [e["age"] for e in entries]
    n = len(entries)

    print(f"Bilder gesamt: {n}")
    for split_name, part in splits.items():
        print(f"  {split_name}: {len(part)}")
    print(f"Übersprungene Dateien (kaputter Name): {len(skipped)}")
    for name in skipped[:5]:
        print(f"  {name}")
    print(f"Jüngstes Alter: {min(ages)}, ältestes Alter: {max(ages)}")

    women = sum(e["gender"] for e in entries)  # 1 = weiblich
    print(f"Frauen: {women / n:.1%}, Männer: {(n - women) / n:.1%}")

    print("Bilder pro Altersgruppe:")
    counts = [0] * 11
    for a in ages:
        counts[min(a // 10, 10)] += 1  # 100 und älter in die letzte Gruppe
    for i, c in enumerate(counts):
        label = "100+" if i == 10 else f"{i * 10}-{i * 10 + 9}"
        print(f"  {label:>6}: {c}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Ordner mit den UTKFace-Bildern")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Ordner nicht gefunden: {data_dir}")

    entries, skipped = load_entries(data_dir)
    if not entries:
        raise SystemExit(f"Keine passenden .jpg-Dateien in {data_dir}")

    splits = make_split(entries)
    save_split_csv(splits, data_dir / "split.csv")
    print_summary(splits, skipped)

    # nur einen Batch holen, ein ganzer Durchlauf dauert in der Emulation zu lange
    torch.manual_seed(SEED)  # fester Seed für Mischen und Augmentation
    train_set = UTKFaceDataset(data_dir, splits["train"], train=True)
    loader = DataLoader(train_set, batch_size=8, shuffle=True)
    images, ages, genders = next(iter(loader))
    print(f"Form eines Batches: Bilder {tuple(images.shape)} ({images.dtype}), "
          f"Alter {tuple(ages.shape)} ({ages.dtype}), Geschlecht {tuple(genders.shape)}")
    print(f"Bildwerte nach Normalisierung: min {images.min():.2f}, max {images.max():.2f}")
    print(f"Alter im Batch: {ages.tolist()}")


if __name__ == "__main__":
    main()
