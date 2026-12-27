"""Altersschätzung für die Demo (demo.py): Modell laden, Alter und Spanne berechnen.

evaluate.py nutzt age_range von hier, damit die Trefferquote genauso gerechnet wird wie in der Demo.
"""
from collections import deque
from statistics import median

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import make_transform
from model import build_model, model_name, predict_age
from train import MODELS_DIR, get_device

# Modelle, zwischen denen man in der Demo wechseln kann (Tasten 1, 2, 3 ...), der erste ist der
# Standard. Pro Eintrag: Name, die Modelle als (Architektur, Lernmethode, Run-Name), MAE und
# mittlerer Fehler ab 60 (minus = zu jung geschätzt), beides aus evaluate.py auf dem Testset
# (11.12., gleiche Zahlen wie im README und auf dem Poster). Bei mehreren Modellen nimmt die
# Demo den Mittelwert.
# ResNet-50 + EfficientNet-B0 ist am genauesten (auf Val 4,52 statt 4,62 mit Regression + DEX,
# bis 29.11. in der Demo) und schneller (ca. 80 statt 110 ms pro Schätzung auf Kardelens
# Laptop, 29.11.).
# Zwei verschiedene Architekturen machen verschiedene Fehler, beim Mitteln gleichen die sich aus.
# Run "webcam_wd" = Einstellung aus Schritt 3, "webcam_wd_lds" = dazu LDS-Gewichte (Schritt 8a).
CHOICES = [
    ("ResNet-50 + EfficientNet-B0", [("resnet50", "regression", "webcam_wd"),
                                     ("efficientnet_b0", "regression", "webcam_wd")], 4.43, -5.1),
    ("ResNet-50, Regression", [("resnet50", "regression", "webcam_wd")], 4.64, -5.4),
    ("EfficientNet-B0, Regression", [("efficientnet_b0", "regression", "webcam_wd")], 4.63, -4.8),
    ("ResNet-50, DEX", [("resnet50", "dex", "webcam_wd")], 4.80, -5.0),
    ("ResNet-50, CORAL", [("resnet50", "coral", "webcam_wd")], 5.10, -2.9),
    ("ResNet-50, Regression mit LDS", [("resnet50", "regression", "webcam_wd_lds")], 4.77, -4.2),
]
# Altersspanne wächst mit dem Alter, weil das Modell bei Älteren ungenauer ist.
# Halbbreite pro 10-Jahres-Gruppe des GESCHÄTZTEN Alters, von Hand festgelegt: Spanne 5 Jahre
# bei Kindern, wächst bis 15 Jahre bei Älteren. Zwischen den Gruppenmitten wird linear
# übergegangen, damit die Spanne nicht springt.
# Trifft auf den Val-Daten in ca. 2 von 3 Fällen (mit den Checkpoints aus Schritt 3:
# ResNet + EfficientNet 70 %, Regression + DEX 69 %, Regression 69 %, DEX 67 %).
# Zum Vergleich: so breit, dass es 80 % pro Gruppe trifft, wären es bei 20-Jährigen ca. 13 Jahre
# Spanne gewesen, das wirkte in der Demo zu ungenau.
GROUP_CENTERS = [5, 15, 25, 35, 45, 55, 65, 75, 85]
HALFWIDTH = [2.5, 3.5, 4.0, 5.0, 6.0, 7.0, 7.5, 7.5, 7.5]

# UTKFace-Bilder haben nur ca. 5 % Rand um die MediaPipe-Box (an 500 Bildern gemessen),
# mehr Rand macht die Schätzung deutlich schlechter (an 200 Val-Bildern getestet)
CROP_MARGIN = 0.05
# MediaPipe-Box endet an den Augenbrauen, der Rahmen wird nur fürs Anzeigen nach oben erweitert
FOREHEAD = 0.35
# Pause zwischen zwei Schätzungen (bis 27.12. 0,3 s). Mit 0,1 s kommen in die 3 s Messphase
# 6 bis 7 Schätzungen statt 4 bis 5, das Kamerabild bleibt trotzdem bei 30 Bildern/s
# (Kardelens Laptop, Fake-Kamera, alle 6 Modelle brauchen zusammen ca. 0,4 s)
MODEL_EVERY = 0.1
# Messphase (Idee von Vipusiny, vorher sprang die Zahl ständig): so lange wird geschätzt,
# danach bleibt der Median aller Schätzungen als festes Alter stehen. Bis 27.12. waren es 5 s,
# das war dem Prof zu lang.
MEASURE_SECONDS = 3.0
# so lange darf das Gesicht weg sein, bevor für die nächste Person neu gemessen wird
FACE_LOST_SECONDS = 1.0
# Live-Modus (Taste L): Median der letzten 3 Schätzungen, damit nicht jeder einzelne Ausreißer
# durchschlägt. Das Alter reagiert so nach ca. 1,5 s auf ein neues Gesicht (Fake-Kamera).
LIVE_WINDOW = 3

TRANSFORM = make_transform(train=False)


def checkpoint_path(arch, mode, run):
    """Gleicher Dateiname wie in train.py, z. B. models/efficientnet_b0_regression_webcam_wd_best.pt."""
    return MODELS_DIR / f"{model_name(mode, arch)}_{run}_best.pt"


def available_choices():
    """Nur die Einträge aus CHOICES, deren Checkpoints alle in models/ liegen."""
    return [c for c in CHOICES if all(checkpoint_path(*part).is_file() for part in c[1])]


def load_models(choices):
    """Lädt alle Modelle der Einträge einmal beim Start, dann geht das Wechseln ohne Wartezeit.
    Gibt ({(architektur, lernmethode, run): modell}, gerät) zurück."""
    device = get_device()
    models = {}
    for _, parts, _, _ in choices:
        for part in parts:
            if part not in models:  # Modell, das in mehreren Einträgen vorkommt, nur einmal laden
                arch, mode, _ = part
                model = build_model(mode, pretrained=False, arch=arch)  # Gewichte kommen aus dem Checkpoint
                model.load_state_dict(torch.load(checkpoint_path(*part), map_location="cpu"))
                models[part] = model.to(device).eval()
    return models, device


def to_tensor(face_bgr, device):
    """Gesichtsausschnitt (BGR von OpenCV) -> Tensor mit derselben Vorverarbeitung wie beim
    Training, dort kommen die Bilder als RGB von PIL."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    return TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(device)


@torch.no_grad()
def estimate_age(face_bgr, models, parts, device):
    """Geschätztes Alter (float) für einen Gesichtsausschnitt: Mittelwert der Modelle in parts."""
    x = to_tensor(face_bgr, device)
    ages = [float(predict_age(models[part](x), part[1])[0]) for part in parts]
    return sum(ages) / len(ages)


@torch.no_grad()
def estimate_each(face_bgr, models, choices, device):
    """Schätzung jedes Eintrags einzeln, z. B. um in der Demo alle Modelle nebeneinander zu
    zeigen. Gibt eine Liste (name, alter) in der Reihenfolge von choices zurück."""
    x = to_tensor(face_bgr, device)
    single = {}  # jedes Modell nur einmal rechnen, auch wenn es in mehreren Einträgen vorkommt
    results = []
    for name, parts, _, _ in choices:
        for part in parts:
            if part not in single:
                single[part] = float(predict_age(models[part](x), part[1])[0])
        results.append((name, sum(single[part] for part in parts) / len(parts)))
    return results


def describe(choice):
    """Kurzer Text für die Demo: wie genau das Modell auf unserem Testset war."""
    name, _, mae, bias60 = choice
    return (f"{name}: im Schnitt {mae:.2f} Jahre daneben, Menschen ab 60 im Schnitt "
            f"{-bias60:.1f} Jahre zu jung geschätzt").replace(".", ",")


def age_range(age):
    """Altersspanne als ganze Zahlen, für die Anzeige auf 0 bis 100 begrenzt."""
    halfwidth = np.interp(age, GROUP_CENTERS, HALFWIDTH)
    low = max(round(age - halfwidth), 0)
    high = min(round(age + halfwidth), 100)
    return low, high


def summarize(ages):
    """(alter, untere, obere Grenze) aus mehreren Schätzungen. Median: einzelne Ausreißer
    ziehen ihn kaum mit."""
    age = median(ages)
    return (round(age), *age_range(age))


class Measurement:
    """Messphase für die Demos: erst MEASURE_SECONDS lang Schätzungen sammeln, dann steht das
    Alter fest, bis das Gesicht länger als FACE_LOST_SECONDS weg ist."""

    def __init__(self):
        self.start = None  # Beginn der laufenden Messung, None = es wird gerade nicht gemessen
        self.ages = []  # Schätzungen der laufenden Messung
        self.result = None  # (alter, untere, obere Grenze), sobald die Messung fertig ist
        self.last_face = 0.0  # Zeitpunkt, an dem zuletzt ein Gesicht da war

    def restart(self):
        """Neu messen, z. B. per Taste, wenn dieselbe Person nochmal will."""
        self.start, self.ages, self.result = None, [], None

    def measuring(self):
        return self.start is not None

    def add(self, age):
        if self.measuring():
            self.ages.append(age)

    def update(self, face_found, now):
        """Einmal pro Kamerabild aufrufen. Gibt zurück, wie weit die Messung ist (0 bis 1)."""
        if face_found:
            self.last_face = now
            if not self.measuring() and self.result is None:
                self.start, self.ages = now, []  # neue Person: Messung beginnt
        elif now - self.last_face > FACE_LOST_SECONDS:
            self.restart()  # Person ist weg, die nächste wird neu gemessen
        if self.measuring() and now - self.start >= MEASURE_SECONDS and self.ages:
            self.result = summarize(self.ages)
            self.start = None
        if not self.measuring():
            return 0.0 if self.result is None else 1.0
        return min((now - self.start) / MEASURE_SECONDS, 1.0)


class LiveEstimate:
    """Live-Modus für die Demo: das Alter ändert sich mit jeder neuen Schätzung (Median der
    letzten LIVE_WINDOW). Ist das Gesicht länger als FACE_LOST_SECONDS weg, wird alles vergessen."""

    def __init__(self):
        self.ages = deque(maxlen=LIVE_WINDOW)  # ältere Schätzungen fallen von selbst heraus
        self.result = None  # (alter, untere, obere Grenze) wie bei Measurement
        self.last_face = 0.0

    def add(self, age):
        self.ages.append(age)
        self.result = summarize(self.ages)

    def update(self, face_found, now):
        """Einmal pro Kamerabild aufrufen."""
        if face_found:
            self.last_face = now
        elif now - self.last_face > FACE_LOST_SECONDS:
            self.ages.clear()
            self.result = None
