"""Auswertung eines trainierten Modells: MAE gesamt und nach Gruppen, Altersspanne, Rechenaufwand.

Beispiel: python src/evaluate.py --data-dir ~/data/utkface/UTKFace --mode dex
Das Testset nur für die Endzahlen nehmen, zum Vergleichen von Modellen --split val.

Schreibt pro Modell eine Zeile in results.csv und die Gruppenwerte in results_groups.csv
(beide im Projektordner, gleiche Zeilen werden ersetzt).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SEED, UTKFaceDataset, load_entries, make_split
from model import ARCHS, build_model, model_name, predict_age
from train import MODELS_DIR, get_device, set_seed

ROOT = Path(__file__).resolve().parent.parent
GENDERS = {0: "männlich", 1: "weiblich"}
# UTKFace-Beschreibung: 0 White, 1 Black, 2 Asian, 3 Indian, 4 Others
ETHNICITIES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}


@torch.no_grad()
def predict_all(model, data_dir, entries, mode, device, batch_size):
    """Gibt (vorhergesagtes Alter, echtes Alter) als numpy-Arrays zurück, gleiche Reihenfolge wie entries."""
    model.eval()
    loader = DataLoader(UTKFaceDataset(data_dir, entries, train=False), batch_size=batch_size)
    preds, ages = [], []
    for images, age, _ in loader:
        preds.append(predict_age(model(images.to(device)), mode).cpu())
        ages.append(age)
    return torch.cat(preds).numpy(), torch.cat(ages).numpy()


def age_group(age):
    """10er-Gruppen wie in dataset.py, 100 und älter in einer Gruppe."""
    g = min(int(age) // 10, 10)
    return "100+" if g == 10 else f"{g * 10}-{g * 10 + 9}"


def group_mae(errors, labels):
    """MAE pro Gruppe. Gibt eine Liste (gruppe, anzahl, mae) zurück."""
    rows = []
    # Altersgruppen nach der ersten Zahl sortieren ("100+" nach "90-99"), sonst nach Namen
    def sort_key(label):
        first = label.split("-")[0].rstrip("+")
        return (0, int(first), "") if first.isdigit() else (1, 0, label)

    for label in sorted(set(labels), key=sort_key):
        mask = np.array([l == label for l in labels])
        rows.append((label, int(mask.sum()), float(errors[mask].mean())))
    return rows


def age_range(pred, halfwidth):
    """Altersspanne: Vorhersage plus/minus Halbbreite, auf die Skala 0 bis 100 begrenzt.
    VORLÄUFIG, Berechnung muss mit der Demo (app.py) abgestimmt werden."""
    return np.clip(pred - halfwidth, 0, 100), np.clip(pred + halfwidth, 0, 100)


def cpu_ms_per_image(model, data_dir, entries, n_images=30):
    """Zeit für ein einzelnes Bild auf der CPU in Millisekunden (Batchgröße 1, nach Aufwärmen)."""
    model = model.cpu().eval()
    dataset = UTKFaceDataset(data_dir, entries[:n_images], train=False)
    images = [dataset[i][0].unsqueeze(0) for i in range(len(dataset))]
    with torch.no_grad():
        for x in images[:3]:  # Aufwärmen, der erste Durchlauf ist langsamer
            model(x)
        start = time.perf_counter()
        for x in images:
            model(x)
        return (time.perf_counter() - start) / len(images) * 1000


def update_csv(path, header, new_rows, key_cols):
    """Schreibt new_rows in die CSV und ersetzt vorhandene Zeilen mit gleichem Schlüssel."""
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    new_keys = {tuple(str(r[c]) for c in key_cols) for r in new_rows}
    rows = [r for r in rows if tuple(r[c] for c in key_cols) not in new_keys]
    rows += [{h: str(r[h]) for h in header} for r in new_rows]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Ordner mit den UTKFace-Bildern")
    parser.add_argument("--mode", choices=["regression", "dex"], required=True)
    parser.add_argument("--arch", choices=ARCHS, default="resnet50")
    parser.add_argument("--checkpoint", help="Standard: models/<mode>_best.pt bzw. "
                        "models/<arch>_<mode>_best.pt")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--coverage", type=float, default=0.8,
                        help="Anteil der Validierungsbilder, den die Altersspanne abdecken soll")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    checkpoint = Path(args.checkpoint) if args.checkpoint else MODELS_DIR / f"{model_name(args.mode, args.arch)}_best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint nicht gefunden: {checkpoint}")
    print(f"Gerät: {device}, Modus: {args.mode}, Checkpoint: {checkpoint.name}, Split: {args.split}")

    entries, _ = load_entries(args.data_dir)
    splits = make_split(entries)  # gleicher Split und Seed wie beim Training
    part = splits[args.split]

    model = build_model(args.mode, pretrained=False, arch=args.arch)  # Gewichte aus dem Checkpoint
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(device)

    pred, age = predict_all(model, args.data_dir, part, args.mode, device, args.batch_size)
    errors = np.abs(pred - age)  # immer gegen das echte Alter, auch bei DEX
    mae = float(errors.mean())
    print(f"\nMAE gesamt ({len(part)} Bilder): {mae:.2f} Jahre (Median des Fehlers: {np.median(errors):.2f})")

    # Halbbreite der Altersspanne kommt von den Validierungsdaten, damit das Testset
    # nicht in die Einstellung einfließt
    if args.split == "val":
        val_errors = errors
    else:
        val_pred, val_age = predict_all(model, args.data_dir, splits["val"], args.mode,
                                        device, args.batch_size)
        val_errors = np.abs(val_pred - val_age)
    halfwidth = float(np.quantile(val_errors, args.coverage))
    low, high = age_range(pred, halfwidth)
    hit_rate = float(((age >= low) & (age <= high)).mean())
    print(f"Altersspanne: Vorhersage +/- {halfwidth:.1f} Jahre (aus {args.coverage:.0%}-Quantil "
          f"der Val-Fehler), Trefferquote {hit_rate:.1%}")

    groups = {
        "Altersgruppe": group_mae(errors, [age_group(a) for a in age]),
        "Geschlecht": group_mae(errors, [GENDERS[e["gender"]] for e in part]),
        "Ethnie": group_mae(errors, [ETHNICITIES.get(e["ethnicity"], "unbekannt") for e in part]),
    }
    for kind, rows in groups.items():
        print(f"\nMAE nach {kind}:")
        for label, n, group_value in rows:
            print(f"  {label:>10}: {group_value:5.2f} Jahre  (n = {n})")

    n_params = sum(p.numel() for p in model.parameters())
    ms = cpu_ms_per_image(model, args.data_dir, part)
    print(f"\nParameter: {n_params:,}, Zeit pro Bild auf der CPU: {ms:.0f} ms")

    name = checkpoint.stem
    update_csv(
        ROOT / "results.csv",
        ["Modell", "Modus", "Split", "N", "MAE", "Spanne_Halbbreite", "Trefferquote",
         "Parameter", "ms_pro_Bild_CPU"],
        [{"Modell": name, "Modus": args.mode, "Split": args.split, "N": len(part),
          "MAE": f"{mae:.3f}", "Spanne_Halbbreite": f"{halfwidth:.2f}",
          "Trefferquote": f"{hit_rate:.3f}", "Parameter": n_params,
          "ms_pro_Bild_CPU": f"{ms:.1f}"}],
        key_cols=["Modell", "Split"],
    )
    group_rows = [{"Modell": name, "Split": args.split, "Art": kind, "Gruppe": label,
                   "N": n, "MAE": f"{value:.3f}"}
                  for kind, rows in groups.items() for label, n, value in rows]
    update_csv(ROOT / "results_groups.csv",
               ["Modell", "Split", "Art", "Gruppe", "N", "MAE"],
               group_rows, key_cols=["Modell", "Split", "Art", "Gruppe"])
    print(f"\nGeschrieben: {ROOT / 'results.csv'} und {ROOT / 'results_groups.csv'}")


if __name__ == "__main__":
    main()
