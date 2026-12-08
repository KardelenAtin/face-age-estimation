"""Auswertung: MAE gesamt und nach Gruppen, Trefferquote der Altersspanne, Rechenaufwand.

Beispiele (Testset nur für die Endzahlen, zum Vergleichen von Modellen --split val):
  python src/evaluate.py --data-dir ~/data/utkface/UTKFace --mode dex --run-name webcam_wd
  python src/evaluate.py --data-dir ... --mode regression dex --run-name webcam_wd   (Kombination wie in der Demo)
  python src/evaluate.py --data-dir ... --mode regression --arch efficientnet_b0 --run-name webcam_wd --flip
  python src/evaluate.py --data-dir ... --mode regression regression --arch resnet50 efficientnet_b0
         --run-name webcam_wd   (Demo-Modell seit 29.11.: ResNet-50 + EfficientNet-B0)

Schreibt pro Auswertung eine Zeile in results.csv und die Gruppenwerte in results_groups.csv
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
from model import ARCHS, MODES, build_model, model_name, predict_age
from predict import age_range  # gleiche Altersspanne wie in der Demo
from train import MODELS_DIR, get_device, set_seed

ROOT = Path(__file__).resolve().parent.parent
GENDERS = {0: "männlich", 1: "weiblich"}
# UTKFace-Beschreibung: 0 White, 1 Black, 2 Asian, 3 Indian, 4 Others
ETHNICITIES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}


def checkpoint_path(mode, arch, run_name):
    """Gleicher Dateiname wie in train.py, z. B. models/dex_webcam_wd_best.pt."""
    suffix = f"_{run_name}" if run_name else ""
    return MODELS_DIR / f"{model_name(mode, arch)}{suffix}_best.pt"


@torch.no_grad()
def predict_batch(models, modes, x, flip):
    """Geschätztes Alter für einen Batch: Mittelwert aller Modelle (wie estimate_age in predict.py)."""
    preds = []
    for model, mode in zip(models, modes):
        pred = predict_age(model(x), mode)
        if flip:
            # gespiegeltes Bild mitschätzen und mitteln (Dimension 3 ist die Bildbreite)
            pred = (pred + predict_age(model(torch.flip(x, dims=[3])), mode)) / 2
        preds.append(pred)
    return torch.stack(preds).mean(dim=0)


def predict_all(models, modes, data_dir, entries, device, batch_size, flip):
    """Gibt (vorhergesagtes Alter, echtes Alter) als numpy-Arrays zurück, gleiche Reihenfolge wie entries."""
    loader = DataLoader(UTKFaceDataset(data_dir, entries, train=False), batch_size=batch_size)
    preds, ages = [], []
    for images, age, _ in loader:
        preds.append(predict_batch(models, modes, images.to(device), flip).cpu())
        ages.append(age)
    return torch.cat(preds).numpy(), torch.cat(ages).numpy()


def age_group(age):
    """10er-Gruppen wie in dataset.py, 100 und älter in einer Gruppe."""
    g = min(int(age) // 10, 10)
    return "100+" if g == 10 else f"{g * 10}-{g * 10 + 9}"


def age_range_group(age):
    """Grobe Altersbereiche fürs Poster: wo schätzt das Modell zu alt, wo zu jung?"""
    if age < 30:
        return "0-29"
    return "30-59" if age < 60 else "60+"


def group_stats(diff, labels):
    """Pro Gruppe: MAE, mittlerer Fehler mit Vorzeichen (+ = zu alt geschätzt, - = zu jung)
    und Anteil der Schätzungen, die 10 Jahre oder mehr daneben liegen.
    diff = geschätztes minus echtes Alter. Gibt eine Liste (gruppe, anzahl, werte) zurück."""
    rows = []
    # Altersgruppen nach der ersten Zahl sortieren ("100+" nach "90-99"), sonst nach Namen
    def sort_key(label):
        first = label.split("-")[0].rstrip("+")
        return (0, int(first), "") if first.isdigit() else (1, 0, label)

    for label in sorted(set(labels), key=sort_key):
        d = diff[np.array([l == label for l in labels])]
        rows.append((label, len(d), {"MAE": float(np.abs(d).mean()), "Vorzeichen": float(d.mean()),
                                     "Ab_10": float((np.abs(d) >= 10).mean())}))
    return rows


def age_adjusted(diff, ages, labels, min_n=10):
    """Gruppenwerte altersbereinigt: erst pro Altersbereich (0-29, 30-59, 60+) rechnen, dann mit
    dem Anteil des Bereichs an allen Bildern gewichten. So vergleicht man z. B. Ethnien, als
    hätten alle dieselbe Altersverteilung (sonst wirkt eine Gruppe mit vielen Kindern genauer,
    nur weil Kinder leichter zu schätzen sind). Hat eine Gruppe in einem Bereich weniger als
    min_n Bilder, fällt sie weg, der Wert wäre zu unsicher."""
    ranges = np.array([age_range_group(a) for a in ages])
    labels = np.array(labels)
    rows = []
    for label in sorted(set(labels)):
        counts = [((labels == label) & (ranges == r)).sum() for r in ["0-29", "30-59", "60+"]]
        if min(counts) < min_n:
            continue
        values = {"MAE": 0.0, "Vorzeichen": 0.0, "Ab_10": 0.0}
        for r in ["0-29", "30-59", "60+"]:
            d = diff[(labels == label) & (ranges == r)]
            share = (ranges == r).mean()  # Anteil des Bereichs an allen Bildern
            values["MAE"] += share * float(np.abs(d).mean())
            values["Vorzeichen"] += share * float(d.mean())
            values["Ab_10"] += share * float((np.abs(d) >= 10).mean())
        rows.append((label, int((labels == label).sum()), values))
    return rows


def cpu_ms_per_image(models, modes, data_dir, entries, flip, n_images=30):
    """Zeit für ein einzelnes Bild auf der CPU in Millisekunden (Batchgröße 1, nach Aufwärmen).
    Bei der Kombination laufen alle Modelle, beim Spiegeln jedes zweimal, wie später in der Demo."""
    models = [m.cpu() for m in models]
    dataset = UTKFaceDataset(data_dir, entries[:n_images], train=False)
    images = [dataset[i][0].unsqueeze(0) for i in range(len(dataset))]
    for x in images[:3]:  # Aufwärmen, der erste Durchlauf ist langsamer
        predict_batch(models, modes, x, flip)
    start = time.perf_counter()
    for x in images:
        predict_batch(models, modes, x, flip)
    return (time.perf_counter() - start) / len(images) * 1000


def update_csv(path, header, new_rows, key_cols):
    """Schreibt new_rows in die CSV und ersetzt vorhandene Zeilen mit gleichem Schlüssel.
    Alte Zeilen mit anderen Spalten werden übernommen, fehlende Spalten bleiben leer."""
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    new_keys = {tuple(str(r[c]) for c in key_cols) for r in new_rows}
    rows = [{h: r.get(h, "") for h in header} for r in rows
            if tuple(r.get(c, "") for c in key_cols) not in new_keys]
    rows += [{h: str(r[h]) for h in header} for r in new_rows]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Ordner mit den UTKFace-Bildern")
    parser.add_argument("--mode", choices=MODES, nargs="+", required=True,
                        help="ein Modus oder mehrere (dann Mittelwert, z. B. regression dex)")
    parser.add_argument("--arch", choices=ARCHS, nargs="+", default=["resnet50"],
                        help="eine für alle Modelle oder eine pro Modus")
    parser.add_argument("--run-name", default="", help="wie beim Training, z. B. webcam_wd")
    parser.add_argument("--checkpoint", nargs="+",
                        help="statt --run-name: Pfade zu den Checkpoints, einer pro Modus")
    parser.add_argument("--flip", action="store_true", help="gespiegeltes Bild mitschätzen")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if len(args.arch) == 1:
        archs = args.arch * len(args.mode)  # eine Architektur gilt für alle Modelle
    elif len(args.arch) == len(args.mode):
        archs = args.arch
    else:
        parser.error("--arch: eine Architektur für alle oder genau eine pro Modus angeben")

    set_seed(SEED)
    device = get_device()
    if args.checkpoint:
        if len(args.checkpoint) != len(args.mode):
            raise SystemExit("Bei --checkpoint genau einen Pfad pro Modus angeben.")
        checkpoints = [Path(c) for c in args.checkpoint]
    else:
        checkpoints = [checkpoint_path(mode, arch, args.run_name) for mode, arch in zip(args.mode, archs)]
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise SystemExit(f"Checkpoint nicht gefunden: {checkpoint}")

    # Name für die Ergebnistabelle aus den Checkpoint-Namen, z. B. "regression_webcam_wd" oder
    # "regression_webcam_wd+efficientnet_b0_regression_webcam_wd" (so erwartet es plot_groups.py)
    name = "+".join(c.stem.removesuffix("_best") for c in checkpoints)
    if args.flip:
        name += "_flip"
    print(f"Gerät: {device}, Auswertung: {name}, Checkpoints: {[c.name for c in checkpoints]}, "
          f"Split: {args.split}")

    entries, _ = load_entries(args.data_dir)
    splits = make_split(entries)  # gleicher Split und Seed wie beim Training
    part = splits[args.split]

    models = []
    for mode, arch, checkpoint in zip(args.mode, archs, checkpoints):
        model = build_model(mode, pretrained=False, arch=arch)  # Gewichte aus dem Checkpoint
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        models.append(model.to(device).eval())

    pred, age = predict_all(models, args.mode, args.data_dir, part, device, args.batch_size,
                            args.flip)
    diff = pred - age  # immer gegen das echte Alter, auch bei DEX und CORAL
    errors = np.abs(diff)
    mae = float(errors.mean())
    signed = float(diff.mean())
    share_10 = float((errors >= 10).mean())
    print(f"\nMAE gesamt ({len(part)} Bilder): {mae:.2f} Jahre (Median des Fehlers: {np.median(errors):.2f})")
    print(f"Mittlerer Fehler mit Vorzeichen: {signed:+.2f} Jahre (+ = zu alt), "
          f"10 Jahre oder mehr daneben: {share_10:.1%}")

    # Altersspanne genau wie in der Demo (age_range in predict.py, von Hand festgelegt)
    ranges = np.array([age_range(p) for p in pred])
    low, high = ranges[:, 0], ranges[:, 1]
    hit_rate = float(((age >= low) & (age <= high)).mean())
    width = float((high - low).mean())
    print(f"Altersspanne wie in der Demo: Trefferquote {hit_rate:.1%}, im Mittel {width:.1f} Jahre breit")

    groups = {
        "Altersgruppe": group_stats(diff, [age_group(a) for a in age]),
        "Altersbereich": group_stats(diff, [age_range_group(a) for a in age]),
        "Geschlecht": group_stats(diff, [GENDERS[e["gender"]] for e in part]),
        "Ethnie": group_stats(diff, [ETHNICITIES.get(e["ethnicity"], "unbekannt") for e in part]),
    }
    # Geschlecht und Ethnie zusätzlich altersbereinigt, weil die Gruppen verschieden alt sind
    groups["Geschlecht altersbereinigt"] = age_adjusted(diff, age, [GENDERS[e["gender"]] for e in part])
    groups["Ethnie altersbereinigt"] = age_adjusted(
        diff, age, [ETHNICITIES.get(e["ethnicity"], "unbekannt") for e in part])
    for kind, rows in groups.items():
        print(f"\nNach {kind}:\n  {'':>10}    MAE  Vorzeichen  ab 10 J.")
        for label, n, s in rows:
            print(f"  {label:>10}: {s['MAE']:5.2f}  {s['Vorzeichen']:+9.2f}  {s['Ab_10']:7.0%}   (n = {n})")

    n_params = sum(p.numel() for m in models for p in m.parameters())
    ms = cpu_ms_per_image(models, args.mode, args.data_dir, part, args.flip)
    print(f"\nParameter: {n_params:,}, Zeit pro Bild auf der CPU: {ms:.0f} ms")

    update_csv(
        ROOT / "results.csv",
        ["Modell", "Architektur", "Modus", "Run", "Spiegeln", "Split", "N", "MAE",
         "Median_Fehler", "Fehler_Vorzeichen", "Anteil_ab_10", "Trefferquote_Spanne",
         "Breite_Spanne", "Parameter", "ms_pro_Bild_CPU"],
        [{"Modell": name, "Architektur": archs[0] if len(set(archs)) == 1 else "+".join(archs),
          "Modus": "+".join(args.mode),
          "Run": args.run_name, "Spiegeln": "ja" if args.flip else "nein", "Split": args.split,
          "N": len(part), "MAE": f"{mae:.3f}", "Median_Fehler": f"{np.median(errors):.3f}",
          "Fehler_Vorzeichen": f"{signed:.3f}", "Anteil_ab_10": f"{share_10:.3f}",
          "Trefferquote_Spanne": f"{hit_rate:.3f}", "Breite_Spanne": f"{width:.2f}",
          "Parameter": n_params, "ms_pro_Bild_CPU": f"{ms:.1f}"}],
        key_cols=["Modell", "Split"],
    )
    group_rows = [{"Modell": name, "Split": args.split, "Art": kind, "Gruppe": label, "N": n,
                   "MAE": f"{s['MAE']:.3f}", "Fehler_Vorzeichen": f"{s['Vorzeichen']:.3f}",
                   "Anteil_ab_10": f"{s['Ab_10']:.3f}"}
                  for kind, rows in groups.items() for label, n, s in rows]
    update_csv(ROOT / "results_groups.csv",
               ["Modell", "Split", "Art", "Gruppe", "N", "MAE", "Fehler_Vorzeichen", "Anteil_ab_10"],
               group_rows, key_cols=["Modell", "Split", "Art", "Gruppe"])
    print(f"\nGeschrieben: {ROOT / 'results.csv'} und {ROOT / 'results_groups.csv'}")


if __name__ == "__main__":
    main()
