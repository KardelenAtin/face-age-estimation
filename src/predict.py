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

# kleinster Val-MAE (Regression 4,94, DEX 5,12 Jahre), muss noch gemeinsam bestätigt werden
MODE = "regression"
MODE_NAMES = {"regression": "Regression", "dex": "DEX"}
CHECKPOINT = MODELS_DIR / f"{MODE}_best.pt"
# Altersspanne wächst mit dem Alter, weil das Modell bei Älteren ungenauer ist.
# Halbbreite pro 10-Jahres-Gruppe des GESCHÄTZTEN Alters, von Hand festgelegt: Spanne 5 Jahre
# bei Kindern, wächst bis 15 Jahre bei Älteren. Zwischen den Gruppenmitten wird linear
# übergegangen, damit die Spanne nicht springt.
# Trifft auf den Val-Daten in ca. 2 von 3 Fällen (Regression 66 %, DEX 65 %, Lauf vom 18.11.).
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


def load_model():
    """Gibt (modell, gerät) zurück. Vorher prüfen, ob CHECKPOINT existiert."""
    device = get_device()
    model = build_model(MODE, pretrained=False)  # Gewichte kommen aus dem Checkpoint
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    return model.to(device).eval(), device


@torch.no_grad()
def estimate_age(face_bgr, model, device):
    """Geschätztes Alter (float) für einen Gesichtsausschnitt."""
    # gleiche Vorverarbeitung wie beim Training, dort kommen die Bilder als RGB von PIL
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    x = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(device)
    return float(predict_age(model(x), MODE)[0])


def age_range(age):
    """Altersspanne als ganze Zahlen, für die Anzeige auf 0 bis 100 begrenzt."""
    halfwidth = np.interp(age, GROUP_CENTERS, HALFWIDTH)
    low = max(round(age - halfwidth), 0)
    high = min(round(age + halfwidth), 100)
    return low, high
