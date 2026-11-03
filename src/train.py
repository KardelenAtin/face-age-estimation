"""Training: ResNet-50 mit Regression (L1) oder DEX (Cross-Entropy + Erwartungswert).

Beispiel: python src/train.py --data-dir ~/data/utkface/UTKFace --mode dex --epochs 10
Overfit-Test (Pipeline prüfen): python src/train.py --data-dir ... --mode regression --overfit
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SEED, UTKFaceDataset, load_entries, make_split
from model import age_targets, build_model, get_loss, predict_age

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
    parser.add_argument("--mode", choices=["regression", "dex"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--overfit", action="store_true",
                        help="Test: nur 100 Trainingsbilder, ohne Augmentation, auch als Val")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Gerät: {device}, Modus: {args.mode}")

    entries, _ = load_entries(args.data_dir)
    splits = make_split(entries)

    if args.overfit:
        # Wenn das Modell 100 Bilder nicht auswendig lernt, stimmt etwas in der Pipeline nicht
        small = splits["train"][:100]
        train_set = UTKFaceDataset(args.data_dir, small, train=False)
        val_set = UTKFaceDataset(args.data_dir, small, train=False)
    else:
        train_set = UTKFaceDataset(args.data_dir, splits["train"], train=True)
        val_set = UTKFaceDataset(args.data_dir, splits["val"], train=False)

    generator = torch.Generator().manual_seed(SEED)  # gleiche Mischung bei jedem Lauf
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = build_model(args.mode).to(device)
    loss_fn = get_loss(args.mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    MODELS_DIR.mkdir(exist_ok=True)
    checkpoint = MODELS_DIR / f"{args.mode}{'_overfit' if args.overfit else ''}_best.pt"
    best_mae = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, args.mode, device)
        val_mae = evaluate_mae(model, val_loader, args.mode, device)
        print(f"Epoche {epoch}/{args.epochs}: Train-Loss {train_loss:.3f}, Val-MAE {val_mae:.2f} Jahre")

        if val_mae < best_mae:  # nur den besten Stand speichern
            best_mae = val_mae
            torch.save(model.state_dict(), checkpoint)

    print(f"Bester Val-MAE: {best_mae:.2f} Jahre, Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
