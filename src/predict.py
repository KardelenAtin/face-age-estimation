"""Altersschätzung für die Demos (app.py und demo.py): Modell laden, Alter und Spanne berechnen.

Hier steht alles, was beide Demos gleich machen sollen, damit nichts doppelt im Code ist.
"""
import cv2
import numpy as np
import torch
from PIL import Image

from dataset import make_transform
from model import build_model, predict_age
from train import MODELS_DIR, get_device

# Regression und DEX kombiniert: Mittelwert beider Schätzungen. Val-MAE 4,62 statt 4,71
# (nur Regression) und 4,95 (nur DEX), mit den Checkpoints aus Schritt 3, Lauf vom 22.11.
# Für nur ein Modell z. B. MODES = ["regression"] setzen.
MODES = ["regression", "dex"]
MODE_NAMES = {"regression": "Regression", "dex": "DEX"}
MODEL_NAME = " und ".join(MODE_NAMES[m] for m in MODES) + (" kombiniert" if len(MODES) > 1 else "")
# Checkpoints aus Schritt 3 (train.py --run-name webcam_wd: Webcam-Augmentation, Weight Decay,
# sinkende Lernrate). Mit RUN_NAME = "" nimmt die Demo wieder die ersten Läufe.
RUN_NAME = "webcam_wd"
SUFFIX = f"_{RUN_NAME}" if RUN_NAME else ""
CHECKPOINTS = [MODELS_DIR / f"{mode}{SUFFIX}_best.pt" for mode in MODES]
# Altersspanne wächst mit dem Alter, weil das Modell bei Älteren ungenauer ist.
# Halbbreite pro 10-Jahres-Gruppe des GESCHÄTZTEN Alters, von Hand festgelegt: Spanne 5 Jahre
# bei Kindern, wächst bis 15 Jahre bei Älteren. Zwischen den Gruppenmitten wird linear
# übergegangen, damit die Spanne nicht springt.
# Trifft auf den Val-Daten in ca. 2 von 3 Fällen (mit den Checkpoints aus Schritt 3:
# Kombination 69 %, Regression 69 %, DEX 67 %; mit den ersten Läufen 68 %, 66 %, 65 %).
# Zum Vergleich: so breit, dass es 80 % pro Gruppe trifft, wären es bei 20-Jährigen ca. 13 Jahre
# Spanne gewesen, das wirkte in der Demo zu ungenau.
GROUP_CENTERS = [5, 15, 25, 35, 45, 55, 65, 75, 85]
HALFWIDTH = [2.5, 3.5, 4.0, 5.0, 6.0, 7.0, 7.5, 7.5, 7.5]

# UTKFace-Bilder haben nur ca. 5 % Rand um die MediaPipe-Box (an 500 Bildern gemessen),
# mehr Rand macht die Schätzung deutlich schlechter (an 200 Val-Bildern getestet)
CROP_MARGIN = 0.05
# MediaPipe-Box endet an den Augenbrauen, der Rahmen wird nur fürs Anzeigen nach oben erweitert
FOREHEAD = 0.35
# Modell nur alle 0,3 s rechnen lassen, öfter ändert sich das Alter sowieso nicht
MODEL_EVERY = 0.3
# Median der letzten 7 Schätzungen (ca. 2 s), damit die Zahl nicht springt
SMOOTHING = 7

TRANSFORM = make_transform(train=False)


def load_models():
    """Gibt (liste der modelle, gerät) zurück. Vorher prüfen, ob alle CHECKPOINTS existieren."""
    device = get_device()
    models = []
    for mode, checkpoint in zip(MODES, CHECKPOINTS):
        model = build_model(mode, pretrained=False)  # Gewichte kommen aus dem Checkpoint
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        models.append(model.to(device).eval())
    return models, device


@torch.no_grad()
def estimate_age(face_bgr, models, device):
    """Geschätztes Alter (float) für einen Gesichtsausschnitt: Mittelwert aller Modelle."""
    # gleiche Vorverarbeitung wie beim Training, dort kommen die Bilder als RGB von PIL
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    x = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(device)
    ages = [float(predict_age(model(x), mode)[0]) for model, mode in zip(models, MODES)]
    return sum(ages) / len(ages)


def age_range(age):
    """Altersspanne als ganze Zahlen, für die Anzeige auf 0 bis 100 begrenzt."""
    halfwidth = np.interp(age, GROUP_CENTERS, HALFWIDTH)
    low = max(round(age - halfwidth), 0)
    high = min(round(age + halfwidth), 100)
    return low, high
