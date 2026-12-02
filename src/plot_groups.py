"""Poster-Diagramme: Welches Modell ist in welcher Gruppe (Alter, Geschlecht, Ethnie) am genauesten?

Liest results_groups.csv (schreibt src/evaluate.py: pro Modell, Split, Art und Gruppe eine Zeile mit
N, MAE und Fehler_Vorzeichen) und speichert die Diagramme als PNG (für Folien) und PDF (für den
Posterdruck, bleibt in jeder Größe scharf) im Ordner figures/.

Beispiel: python src/plot_groups.py --split val
          python src/plot_groups.py --split test --models regression_webcam_wd coral_webcam_wd
Altersbereinigte Werte werden mitgezeichnet, wenn evaluate.py sie als Art "Geschlecht
altersbereinigt" bzw. "Ethnie altersbereinigt" schreibt.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # nur Dateien schreiben, kein Fenster öffnen
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AGE_GROUPS = [f"{a}-{a + 9}" for a in range(0, 100, 10)] + ["100+"]

# Lesbarer Name, Farbe und Markerform pro Modell (Schlüssel = Spalte "Modell" aus evaluate.py).
# Jedes Modell sieht auf allen Diagrammen gleich aus. Die Farben sind auch bei Farbsehschwäche
# unterscheidbar (mit einem Prüfskript getestet), die Marker helfen zusätzlich im
# Schwarz-Weiß-Druck.
STYLES = {
    "regression_webcam_wd+efficientnet_b0_regression_webcam_wd":
        ("ResNet-50 + EfficientNet-B0", "#257de0", "o"),
    "regression_webcam_wd": ("ResNet-50 Regression", "#f47230", "s"),
    "efficientnet_b0_regression_webcam_wd": ("EfficientNet-B0 Regression", "#00b894", "D"),
    "dex_webcam_wd": ("ResNet-50 DEX", "#f2a600", "^"),
    "coral_webcam_wd": ("ResNet-50 CORAL", "#ee7fac", "v"),
    "regression_webcam_wd_lds": ("ResNet-50 Regression mit LDS", "#008a17", "P"),
}
EXTRA = [("#6a4ce2", "X"), ("#ec4647", "*")]  # für Modelle, die oben fehlen (Name wie in der CSV)
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
                     "text.color": INK, "axes.labelcolor": INK2})


def read_rows(path, split):
    """{(modell, art): {gruppe: (n, mae, vorzeichen)}} für einen Split."""
    data = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Split"] != split:
                continue
            sign = float(r["Fehler_Vorzeichen"]) if r.get("Fehler_Vorzeichen") else float("nan")
            data.setdefault((r["Modell"], r["Art"]), {})[r["Gruppe"]] = (int(r["N"]), float(r["MAE"]), sign)
    return data


def make_styles(models):
    """{modell: (name, farbe, marker)}. Modelle ohne Eintrag in STYLES bekommen der Reihe nach
    die Farben aus EXTRA."""
    extra = iter(EXTRA)
    return {m: STYLES[m] if m in STYLES else (m, *next(extra)) for m in models}


def setup_axes(ax, ylabel, title, subtitle=None):
    ax.set_title(title, loc="left", pad=34 if subtitle else 14)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=INK2)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)  # nur waagerechte Hilfslinien, dezent
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2)


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  gespeichert: {out_dir / name}.png und .pdf")


def plot_age(data, models, styles, column, ylabel, title, out_dir, name, min_n):
    """Eine Linie pro Modell über die Altersgruppen. column: 1 = MAE, 2 = Fehler mit Vorzeichen."""
    first = data[(models[0], "Altersgruppe")]
    groups = [g for g in AGE_GROUPS if g in first and first[g][0] >= min_n]
    fig, ax = plt.subplots(figsize=(11, 6))
    if column == 2:
        # Nulllinie = im Schnitt richtig geschätzt, darüber zu alt, darunter zu jung
        ax.axhline(0, color=INK2, linewidth=1.2)
        # rechts oben und links unten ist bei uns Platz (Junge zu alt, Ältere zu jung geschätzt)
        ax.text(0.99, 0.97, "zu alt geschätzt", transform=ax.transAxes, color=INK2,
                ha="right", va="top")
        ax.text(0.01, 0.03, "zu jung geschätzt", transform=ax.transAxes, color=INK2, va="bottom")
    print(f"\n{title} ({ylabel}):\n  {'Modell':30s} " + " ".join(f"{g:>7}" for g in groups))
    for model in models:
        label, color, marker = styles[model]
        values = [data[(model, "Altersgruppe")][g][column] for g in groups]
        ax.plot(range(len(groups)), values, color=color, marker=marker, markersize=8,
                linewidth=2, label=label)
        print(f"  {label:30s} " + " ".join(f"{v:7.2f}" for v in values))
    # n unter jede Gruppe, damit man sieht, wo es nur wenige Bilder gibt
    ax.set_xticks(range(len(groups)), [f"{g}\n(n={first[g][0]})" for g in groups])
    ax.set_xlabel(f"echtes Alter (Gruppen mit weniger als {min_n} Bildern weggelassen)")
    setup_axes(ax, ylabel, title)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, out_dir, name)


def plot_bars(data, model, styles, art, title, out_dir, name):
    """MAE pro Gruppe für ein Modell, ohne und (falls vorhanden) mit Altersbereinigung."""
    raw = data[(model, art)]
    adjusted = data.get((model, f"{art} altersbereinigt"))
    groups = [g for g in raw if g != "unbekannt"]
    label, color, _ = styles[model]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    width = 0.38 if adjusted else 0.6
    xs = range(len(groups))
    # 2 px Abstand zwischen den Balken: weißer Rand um jeden Balken
    ax.bar([x - width / 2 if adjusted else x for x in xs], [raw[g][1] for g in groups], width,
           color=NEUTRAL if adjusted else color, edgecolor="white", linewidth=2,
           label="ohne Bereinigung")
    print(f"\n{title} ({label}, MAE):")
    for g in groups:
        line = f"  {g:>10}: {raw[g][1]:.2f} (n={raw[g][0]})"
        if adjusted and g in adjusted:
            line += f", altersbereinigt {adjusted[g][1]:.2f}"
        print(line)
    if adjusted:
        ax.bar([x + width / 2 for x in xs], [adjusted[g][1] if g in adjusted else float("nan")
                                              for g in groups], width,
               color=color, edgecolor="white", linewidth=2, label="altersbereinigt")
        for x, g in zip(xs, groups):
            if g not in adjusted:  # z. B. "Others": zu wenige Ältere, um das Alter herauszurechnen
                ax.text(x + width / 2, 0.15, "nicht\nbereinigbar", ha="center", va="bottom",
                        color=INK2, fontsize=10)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.set_xticks(list(xs), [f"{g}\n(n={raw[g][0]})" for g in groups])
    setup_axes(ax, "MAE in Jahren", title, f"Modell: {label}")
    save(fig, out_dir, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=ROOT / "results_groups.csv", help="von evaluate.py")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--models", nargs="+",
                        help="Werte aus der Spalte Modell, Standard: alle mit dem Split")
    parser.add_argument("--bar-model", help="Modell für Geschlecht und Ethnie, Standard: das erste")
    parser.add_argument("--min-n", type=int, default=30,
                        help="Altersgruppen mit weniger Bildern weglassen, die Werte schwanken zu stark")
    parser.add_argument("--out-dir", default=ROOT / "figures")
    args = parser.parse_args()

    data = read_rows(args.csv, args.split)
    found = sorted({m for m, art in data if art == "Altersgruppe"})
    if not found:
        raise SystemExit(f"Keine Zeilen für Split {args.split} in {args.csv}")
    models = args.models or found
    missing = [m for m in models if m not in found]
    if missing:
        raise SystemExit(f"Nicht in der CSV: {missing}. Vorhanden: {found}")
    # feste Reihenfolge wie in STYLES, damit Farben und Legende immer gleich sind
    models = [m for m in STYLES if m in models] + [m for m in models if m not in STYLES]
    if sum(m not in STYLES for m in models) > len(EXTRA):
        raise SystemExit("Zu viele Modelle ohne Eintrag in STYLES, bitte mit --models auswählen.")
    styles = make_styles(models)
    bar_model = args.bar_model or models[0]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = "Testdaten" if args.split == "test" else "Validierungsdaten"
    plot_age(data, models, styles, 1, "MAE in Jahren", f"Fehler nach Alter ({split})",
             out_dir, f"alter_mae_{args.split}", args.min_n)
    has_sign = any(not math.isnan(v[2]) for (m, art), rows in data.items()
                   if art == "Altersgruppe" and m in models for v in rows.values())
    if has_sign:
        plot_age(data, models, styles, 2, "mittlerer Fehler in Jahren",
                 f"Zu alt oder zu jung? ({split})", out_dir, f"alter_vorzeichen_{args.split}",
                 args.min_n)
    else:  # results_groups.csv von einer evaluate.py-Version vor dem 27.11.
        print("\nKeine Spalte Fehler_Vorzeichen in der CSV, 'Zu alt oder zu jung?' wird übersprungen. "
              "Mit der aktuellen evaluate.py neu auswerten.")
    for art in ("Geschlecht", "Ethnie"):
        if (bar_model, art) in data:
            plot_bars(data, bar_model, styles, art, f"Fehler nach {art} ({split})", out_dir,
                      f"{art.lower()}_{args.split}")


if __name__ == "__main__":
    main()
