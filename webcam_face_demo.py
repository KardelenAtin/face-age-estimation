"""Erster Test: Webcam-Bild anzeigen und Gesichter markieren.

Beenden mit der Taste q.
Nutzt den MediaPipe-Gesichtsdetektor (Tasks-API). Das Modell wird beim ersten
Start nach models/ heruntergeladen.
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "blaze_face_short_range.tflite"


def ensure_model():
    """Lädt das Modell beim ersten Start herunter und gibt den Pfad zurück."""
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Lade Modell herunter: {MODEL_URL}")
        tmp = MODEL_PATH.with_suffix(".tmp")  # erst temporär, damit kein halber Download bleibt
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise SystemExit(
                f"Modell konnte nicht geladen werden ({e}). "
                f"Internetverbindung prüfen oder die Datei manuell nach {MODEL_PATH} legen."
            )
        tmp.replace(MODEL_PATH)
    return MODEL_PATH


def make_detector():
    """Gibt (detect_funktion, name, close_funktion) zurück.
    detect(frame) liefert eine Liste von Boxen (x, y, breite, hoehe) in Pixeln."""
    # Als Bytes übergeben (model_asset_buffer): MediaPipe kommt sonst mit
    # Nicht-ASCII-Zeichen im Pfad (z. B. "Düsseldorf") nicht zurecht.
    model_bytes = ensure_model().read_bytes()
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    det = vision.FaceDetector.create_from_options(options)

    def detect(frame_bgr):
        # MediaPipe erwartet RGB, OpenCV liefert BGR
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = det.detect(image)
        # bounding_box ist bereits in Pixeln (origin_x, origin_y, width, height)
        return [
            (d.bounding_box.origin_x, d.bounding_box.origin_y,
             d.bounding_box.width, d.bounding_box.height)
            for d in result.detections
        ]

    return detect, "MediaPipe", det.close


def crop_face(frame, box, margin=0.2):
    """Schneidet das Gesicht mit etwas Rand aus (später: Eingabe fürs Modell)."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1 = min(x + w + mx, frame.shape[1])
    y1 = min(y + h + my, frame.shape[0])
    return frame[y0:y1, x0:x1]


def main():
    detect, name, close_detector = make_detector()
    print(f"Detektor: {name}. Beenden mit q.")

    cap = cv2.VideoCapture(0)  # 0 = erste Kamera
    if not cap.isOpened():
        raise SystemExit("Kamera konnte nicht geöffnet werden.")

    fails = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # auf dem Mac liefert die Kamera in den ersten Aufrufen oft noch kein Bild
            fails += 1
            if fails > 30:
                raise SystemExit("Die Kamera liefert keine Bilder.")
            cv2.waitKey(100)
            continue
        fails = 0

        for box in detect(frame):
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            face = crop_face(frame, box)  # hier später: Alter schätzen
            cv2.putText(frame, f"Gesicht {face.shape[1]}x{face.shape[0]}",
                        (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 200, 0), 2)

        cv2.imshow("Webcam-Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    close_detector()


if __name__ == "__main__":
    main()
