r"""LAGENDA vorbereiten: Gesichter aus den Benchmark-Bildern so ausschneiden wie in der Demo.

Quelle: Kuprashevich, Tolstykh: MiVOLO: Multi-input Transformer for Age and Gender Estimation,
2023 (LAGENDA-Benchmark, CC BY 2.0, https://wildchlamydia.github.io/lagenda/).
Das Alter ist dort von Menschen geschätzt (10 Stimmen pro Gesicht), nicht das echte Alter.

Die Bilder werden direkt aus der ZIP-Datei gelesen (47 GB, muss nicht entpackt werden).
Ergebnis: ein Ordner mit Gesichtsausschnitten, benannt wie bei UTKFace
(alter_geschlecht_ethnie_rest.jpg, Ethnie unbekannt = 9), damit load_entries sie lesen kann,
dazu eine CSV mit der Herkunft jedes Ausschnitts.

Beispiel:  python src/prepare_lagenda.py --zip C:\data\lagenda\lagenda_benchmark_images.zip
               --csv C:\data\lagenda_annotation.csv --out-dir C:\data\lagenda\faces
Erst testen: dasselbe mit --limit 50 (nur die ersten 50 Bilder)
"""
import argparse
import csv
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from predict import CROP_MARGIN  # gleicher Rand wie in der Demo (5 %)

# webcam_face_demo.py liegt eine Ebene höher, darum den Projektordner in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from webcam_face_demo import crop_face, make_detector  # noqa: E402

GENDERS = {"M": 0, "F": 1}  # wie bei UTKFace: 0 = männlich, 1 = weiblich
UNKNOWN_ETHNICITY = 9  # LAGENDA hat keine Angabe zur Ethnie
CONTEXT = 0.5  # um die LAGENDA-Box herum 50 % mehr Bild, damit MediaPipe das Gesicht sicher findet
MIN_OVERLAP = 0.3  # MediaPipe-Box muss so weit mit der LAGENDA-Box übereinstimmen (IoU)


def read_faces(csv_path, min_face):
    """Gesichter mit Alter und ausreichender Größe, gruppiert nach Bild: {bild: [(alter, geschlecht, box)]}.
    Zeilen mit Alter -1 haben kein Label (nur für Gesichtserkennung gedacht) und fallen weg."""
    faces = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["age"] == "-1" or row["face_x0"] == "-1":
                continue
            x0, y0 = int(float(row["face_x0"])), int(float(row["face_y0"]))
            x1, y1 = int(float(row["face_x1"])), int(float(row["face_y1"]))
            if min(x1 - x0, y1 - y0) < min_face:  # kleine Gesichter sind zu unscharf
                continue
            box = (x0, y0, x1 - x0, y1 - y0)  # wie bei MediaPipe: (x, y, breite, hoehe)
            faces[row["img_name"]].append((int(row["age"]), GENDERS[row["gender"]], box))
    return faces


def overlap(a, b):
    """Intersection over Union zweier Boxen (x, y, breite, hoehe), 0 = gar nicht, 1 = gleich."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def cut_face(image, box, detect):
    """Gesicht wie in der Demo ausschneiden: MediaPipe auf einem Ausschnitt um die LAGENDA-Box,
    dann die passende MediaPipe-Box mit CROP_MARGIN. Gibt None zurück, wenn nichts passt."""
    x, y, w, h = box
    cx, cy = int(w * CONTEXT), int(h * CONTEXT)
    rx0, ry0 = max(x - cx, 0), max(y - cy, 0)
    rx1, ry1 = min(x + w + cx, image.shape[1]), min(y + h + cy, image.shape[0])
    region = image[ry0:ry1, rx0:rx1]
    target = (x - rx0, y - ry0, w, h)  # LAGENDA-Box in Koordinaten des Ausschnitts
    found = detect(region)
    if not found:
        return None
    best = max(found, key=lambda b: overlap(b, target))
    if overlap(best, target) < MIN_OVERLAP:  # MediaPipe hat ein anderes Gesicht gefunden
        return None
    return crop_face(region, best, margin=CROP_MARGIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, help="lagenda_benchmark_images.zip")
    parser.add_argument("--csv", required=True, help="Annotation von der LAGENDA-Seite")
    parser.add_argument("--out-dir", required=True, help="Ordner für die Ausschnitte (außerhalb des Repos)")
    parser.add_argument("--min-face", type=int, default=100,
                        help="kürzere Seite der Gesichtsbox in Pixeln, kleinere fallen weg")
    parser.add_argument("--limit", type=int, help="nur die ersten N Bilder (zum Testen)")
    args = parser.parse_args()

    faces = read_faces(args.csv, args.min_face)
    names = sorted(faces)  # feste Reihenfolge, damit jeder Lauf gleich ist
    if args.limit:
        names = names[:args.limit]
    print(f"Bilder mit passenden Gesichtern: {len(names)}, "
          f"Gesichter: {sum(len(faces[n]) for n in names)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detect, _, close_detector = make_detector()
    saved, missing, not_found = [], 0, 0

    with zipfile.ZipFile(args.zip) as zf:
        members = set(zf.namelist())
        for i, name in enumerate(names, 1):
            if name not in members:
                missing += 1
                continue
            # als Bytes dekodieren, dann stört kein Umlaut im Pfad
            image = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                missing += 1
                continue
            for k, (age, gender, box) in enumerate(faces[name]):
                face = cut_face(image, box, detect)
                if face is None or face.size == 0:
                    not_found += 1
                    continue
                image_id = Path(name).stem
                file = f"{age}_{gender}_{UNKNOWN_ETHNICITY}_lagenda-{image_id}-{k}.jpg"
                ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(face))
                if ok:
                    (out_dir / file).write_bytes(jpg.tobytes())
                    saved.append((file, age, gender, name, *box))
            if i % 1000 == 0:
                print(f"  {i}/{len(names)} Bilder, {len(saved)} Gesichter gespeichert")
    close_detector()

    with open(out_dir / "lagenda_faces.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Datei", "Alter", "Geschlecht", "LAGENDA_Bild", "x", "y", "Breite", "Hoehe"])
        writer.writerows(saved)

    ages = np.array([s[1] for s in saved])
    print(f"\nGespeichert: {len(saved)} Gesichter in {out_dir}")
    print(f"MediaPipe hat kein passendes Gesicht gefunden: {not_found}, Bild fehlte in der ZIP: {missing}")
    if len(ages):
        print(f"40+: {(ages >= 40).sum()}, 60+: {(ages >= 60).sum()}, 70+: {(ages >= 70).sum()}")


if __name__ == "__main__":
    main()
