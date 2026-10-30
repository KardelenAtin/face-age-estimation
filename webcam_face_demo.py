"""Erster Test: Webcam-Bild anzeigen und Gesichter markieren.

Beenden mit der Taste q.
Nutzt MediaPipe, falls installiert, sonst den einfachen OpenCV-Gesichtsdetektor.
"""
import cv2


def make_detector():
    """Gibt (detect_funktion, name) zurück.
    detect(frame) liefert eine Liste von Boxen (x, y, breite, hoehe) in Pixeln."""
    try:
        import mediapipe as mp

        if hasattr(mp, "solutions"):
            det = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )

            def detect(frame_bgr):
                # MediaPipe erwartet RGB, OpenCV liefert BGR
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = det.process(rgb)
                boxes = []
                if result.detections:
                    h, w = frame_bgr.shape[:2]
                    for d in result.detections:
                        b = d.location_data.relative_bounding_box  # Werte 0..1
                        boxes.append(
                            (int(b.xmin * w), int(b.ymin * h),
                             int(b.width * w), int(b.height * h))
                        )
                return boxes

            return detect, "MediaPipe"
    except ImportError:
        pass

    # Fallback ohne MediaPipe: klassischer Detektor, der in OpenCV mitgeliefert wird
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    def detect(frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        found = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        return [tuple(int(v) for v in b) for b in found]

    return detect, "OpenCV Haar"


def crop_face(frame, box, margin=0.2):
    """Schneidet das Gesicht mit etwas Rand aus (später: Eingabe fürs Modell)."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1 = min(x + w + mx, frame.shape[1])
    y1 = min(y + h + my, frame.shape[0])
    return frame[y0:y1, x0:x1]


def main():
    detect, name = make_detector()
    print(f"Detektor: {name}. Beenden mit q.")

    cap = cv2.VideoCapture(0)  # 0 = erste Kamera
    if not cap.isOpened():
        raise SystemExit("Kamera konnte nicht geöffnet werden.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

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


if __name__ == "__main__":
    main()
