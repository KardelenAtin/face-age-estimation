"""Training: ResNet-50 oder EfficientNet-B0 mit Regression (L1), DEX (Cross-Entropy +
Erwartungswert) oder CORAL (Ja/Nein-Fragen "älter als k?").

Beispiel: python src/train.py --data-dir ~/data/utkface/UTKFace --mode dex --epochs 10
Overfit-Test (Pipeline prüfen): python src/train.py --data-dir ... --mode regression --overfit
Schritt 3: python src/train.py --data-dir ... --mode dex --epochs 20 --augment webcam
           --weight-decay 1e-4 --lr-schedule cosine --run-name webcam_wd
Schritt 4: python src/train.py --data-dir ... --mode dex --epochs 20 --arch efficientnet_b0
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SEED, UTKFaceDataset, load_entries, make_split
from model import (ARCHS, MODES, age_targets, build_model, get_loss, init_coral_bias,
                   model_name, predict_age)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():  # HSD-Server
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple-GPU (MacBook)
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, loss_fn, optimizer, mode, device):
    model.train()  # Dropout/BatchNorm im Trainingsmodus
    total, n = 0.0, 0
    for images, ages, _ in loader:
        images, ages = images.to(device), ages.to(device)
        output = model(images)
        if mode == "regression":
            output = output.squeeze(1)
        loss = loss_fn(output, age_targets(ages, mode))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(ages)
        n += len(ages)
    return total / n


@torch.no_grad()
def evaluate_mae(model, loader, mode, device):
    """MAE in Jahren, immer gegen das echte Alter (auch bei DEX, auch über 100)."""
    model.eval()
    abs_error, n = 0.0, 0
    for images, ages, _ in loader:
        images, ages = images.to(device), ages.to(device)
        pred = predict_age(model(images), mode)
        abs_error += (pred - ages).abs().sum().item()
        n += len(ages)
    return abs_error / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Ordner mit den UTKFace-Bildern")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--arch", choices=ARCHS, default="resnet50")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--overfit", action="store_true",
                        help="Test: nur 100 Trainingsbilder, ohne Augmentation, auch als Val")
    # Standardwerte so, dass ohne die neuen Parameter alles wie bei den ersten Läufen ist
    parser.add_argument("--augment", choices=["basic", "webcam"], default="basic",
                        help="Augmentation fürs Training (siehe make_transform in dataset.py)")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="none")
    parser.add_argument("--run-name", default="",
                        help="Zusatz im Dateinamen, damit alte Checkpoints bleiben")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Gerät: {device}, Architektur: {args.arch}, Modus: {args.mode}, Augmentation: {args.augment}, "
          f"Weight Decay: {args.weight_decay}, Lernraten-Plan: {args.lr_schedule}")

    entries, _ = load_entries(args.data_dir)
    splits = make_split(entries)

    if args.overfit:
        # Wenn das Modell 100 Bilder nicht auswendig lernt, stimmt etwas in der Pipeline nicht
        small = splits["train"][:100]
        train_set = UTKFaceDataset(args.data_dir, small, train=False)
        val_set = UTKFaceDataset(args.data_dir, small, train=False)
    else:
        train_set = UTKFaceDataset(args.data_dir, splits["train"], train=True,
                                   augment=args.augment)
        val_set = UTKFaceDataset(args.data_dir, splits["val"], train=False)

    generator = torch.Generator().manual_seed(SEED)  # gleiche Mischung bei jedem Lauf
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = build_model(args.mode, arch=args.arch)
    if args.mode == "coral":
        # Schwellen passend zur Altersverteilung starten lassen (Grund siehe init_bias in model.py)
        init_coral_bias(model, [e["age"] for e in train_set.entries])
    model = model.to(device)
    loss_fn = get_loss(args.mode)
    # AdamW: Adam mit Weight Decay (Gewichte werden klein gehalten, gegen Überanpassung).
    # Mit weight_decay=0 rechnet AdamW genau wie Adam bei den ersten Läufen.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.lr_schedule == "cosine":
        # Lernrate sinkt über die Epochen wie eine Kosinuskurve bis fast 0
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    MODELS_DIR.mkdir(exist_ok=True)
    name = model_name(args.mode, args.arch)
    if args.run_name:
        name += f"_{args.run_name}"
    if args.overfit:
        name += "_overfit"
    checkpoint = MODELS_DIR / f"{name}_best.pt"
    log_path = MODELS_DIR / f"{name}_log.csv"  # Verlauf pro Epoche, z. B. für Diagramme
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Epoche", "Train_Loss", "Val_MAE", "Lernrate"])
    best_mae = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, args.mode, device)
        val_mae = evaluate_mae(model, val_loader, args.mode, device)
        lr = optimizer.param_groups[0]["lr"]  # Lernrate in dieser Epoche, vor scheduler.step()
        print(f"Epoche {epoch}/{args.epochs}: Train-Loss {train_loss:.3f}, Val-MAE {val_mae:.2f} Jahre")
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val_mae:.4f}", f"{lr:.2e}"])
        if scheduler:
            scheduler.step()

        if val_mae < best_mae:  # nur den besten Stand speichern
            best_mae = val_mae
            torch.save(model.state_dict(), checkpoint)

    print(f"Bester Val-MAE: {best_mae:.2f} Jahre, Checkpoint: {checkpoint}, Verlauf: {log_path}")


if __name__ == "__main__":
    main()
