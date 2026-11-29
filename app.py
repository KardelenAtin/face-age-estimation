"""Demo im Browser (Streamlit): Webcam -> Gesichtserkennung -> Zuschnitt -> geschätztes Alter.

Start: python -m streamlit run app.py
Braucht die Checkpoints aus src/predict.py, z. B. models/regression_webcam_wd_best.pt (vom Server
herunterladen, nicht über GitHub).
Auf Kardelens Laptop ruckelt das Bild im Browser, die Fenster-Version ist demo.py.
"""
import sys
import time
from pathlib import Path

import cv2
import streamlit as st

from webcam_face_demo import crop_face, make_detector

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predict import (CHOICES, CROP_MARGIN, FOREHEAD, MODEL_EVERY, Measurement,  # noqa: E402
                     checkpoint_path, describe, estimate_age, load_models)

# vorerst fest der erste Eintrag aus CHOICES (ResNet-50 + EfficientNet-B0), Wechseln kommt noch
CHOICE = CHOICES[0]

BOX_COLOR = (107, 157, 31)  # gleiches Grün wie im Theme, OpenCV rechnet in BGR

STYLE = """
<style>
.block-container {max-width: 1200px; padding-top: 2.5rem;}
.title {font-size: 2.4rem; font-weight: 700; line-height: 1.2; margin: 0;}
.subtitle {font-size: 1.1rem; color: #5B6F85; margin: 0.25rem 0 1.5rem;}
.card {background: white; border-radius: 16px; padding: 1.75rem; margin-bottom: 0.75rem;
       box-shadow: 0 2px 12px rgba(20, 48, 79, 0.08);}
.card-label {font-size: 0.95rem; font-weight: 600; color: #5B6F85;}
.age {font-size: 5.5rem; font-weight: 700; line-height: 1.1; color: #1F9D6B;}
.age span {font-size: 1.5rem; font-weight: 500; color: #5B6F85;}
.range-text {font-size: 1.05rem; margin: 0.5rem 0 1.25rem;}
.bar {position: relative; height: 12px; background: #E8EDF3; border-radius: 6px;}
.bar-fill {position: absolute; height: 100%; background: #1F9D6B; border-radius: 6px;}
.scale {display: flex; justify-content: space-between; font-size: 0.8rem;
        color: #5B6F85; margin-top: 0.3rem;}
.hint {font-size: 1.05rem; color: #5B6F85; margin: 0.5rem 0 0;}
.camera-off {display: flex; align-items: center; justify-content: center;
             aspect-ratio: 4 / 3; background: #14304F; border-radius: 16px;
             color: #C9D6E4; font-size: 1.1rem;}
[data-testid="stImage"] img {border-radius: 16px;}
</style>
"""


@st.cache_resource  # Detektor nur einmal laden, nicht bei jedem Neuladen der Seite
def load_detector():
    detect, _, _ = make_detector()
    return detect


@st.cache_resource  # Modelle nur einmal laden, nicht bei jedem Neuladen der Seite
def get_models():
    return load_models([CHOICE])


def result_card(age, low, high):
    # Balken zeigt die Altersspanne auf der Skala 0 bis 100 (Prozent = Jahre)
    return (
        '<div class="card">'
        '<div class="card-label">Geschätztes Alter</div>'
        f'<div class="age">{age} <span>Jahre</span></div>'
        f'<div class="range-text">Altersspanne: {low} bis {high} Jahre</div>'
        f'<div class="bar"><div class="bar-fill" style="left: {low}%; width: {high - low}%;"></div></div>'
        '<div class="scale"><span>0</span><span>50</span><span>100</span></div>'
        '</div>'
    )


def hint_card(title, text):
    return f'<div class="card"><div class="card-label">{title}</div><p class="hint">{text}</p></div>'


def progress_card(progress):
    # Balken läuft während der Messphase von links nach rechts voll
    return (
        '<div class="card"><div class="card-label">Wird gemessen ...</div>'
        '<p class="hint">Bitte kurz stillhalten.</p><br>'
        f'<div class="bar"><div class="bar-fill" style="left: 0%; width: {progress * 100:.0f}%;"></div></div>'
        '</div>'
    )


def run_camera(frame_slot, result_slot, crop_slot, models, device):
    detect = load_detector()
    measurement = Measurement()
    last_estimate = 0.0
    shown = None  # was gerade auf der Karte steht, nur bei Änderungen neu zeichnen
    cap = cv2.VideoCapture(0)  # 0 = erste Kamera
    if not cap.isOpened():
        result_slot.error("Kamera konnte nicht geöffnet werden.")
        return
    # kleineres Bild reicht für die Erkennung und ist schneller im Browser
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Streamlit bricht die Schleife beim Ausschalten ab, finally gibt die Kamera trotzdem frei
    try:
        fails = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                # auf dem Mac liefert die Kamera in den ersten Aufrufen oft noch kein Bild
                fails += 1
                if fails > 30:
                    result_slot.error("Die Kamera liefert keine Bilder.")
                    return
                time.sleep(0.1)
                continue
            fails = 0

            frame = cv2.flip(frame, 1)  # spiegeln, wirkt für die Person vor der Kamera natürlicher
            boxes = detect(frame)
            now = time.perf_counter()
            face = None
            if boxes:
                # bei mehreren Gesichtern das größte auswerten
                box = max(boxes, key=lambda b: b[2] * b[3])
                # erst zuschneiden, dann zeichnen, sonst ist der Rahmen im Bild fürs Modell
                face = crop_face(frame, box, margin=CROP_MARGIN)
                if face.size == 0:  # Box kann am Bildrand leer werden
                    face = None
            progress = measurement.update(face is not None, now)
            # nur während der Messphase schätzen, danach steht das Alter fest
            if face is not None and measurement.measuring() and now - last_estimate > MODEL_EVERY:
                last_estimate = now
                measurement.add(estimate_age(face, models, CHOICE[1], device))
                if crop_slot is not None:
                    crop_slot.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), width=160,
                                    caption="Ausschnitt fürs Modell")
            for x, y, w, h in boxes:
                top = max(y - int(h * FOREHEAD), 0)
                cv2.rectangle(frame, (x, top), (x + w, y + h), BOX_COLOR, 3)

            if measurement.result:
                card = result_card(*measurement.result)
            elif measurement.measuring():
                card = progress_card(round(progress, 1))
            else:
                card = hint_card("Kein Gesicht erkannt", "Bitte direkt in die Kamera schauen.")
            if card != shown:
                result_slot.markdown(card, unsafe_allow_html=True)
                shown = card
            # Streamlit erwartet RGB, OpenCV liefert BGR. JPEG ist kleiner als PNG.
            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch",
                             output_format="JPEG")
    finally:
        cap.release()


def main():
    st.set_page_config(page_title="Altersvorhersage", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    # div statt p: Streamlit überschreibt sonst die Schriftgröße
    st.markdown('<div class="title">KI-gestützte Altersvorhersage</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Ein Gesicht. Eine KI. Eine Schätzung.</div>', unsafe_allow_html=True)

    missing = [checkpoint_path(*part).name for part in CHOICE[1] if not checkpoint_path(*part).is_file()]
    if missing:
        st.error("Checkpoint nicht gefunden: " + ", ".join(f"models/{m}" for m in missing) +
                 ". Bitte vom Server herunterladen und in den Ordner models/ legen.")
        st.stop()
    models, device = get_models()

    camera_col, result_col = st.columns([3, 2], gap="large")
    with camera_col:
        frame_slot = st.empty()
    with result_col:
        camera_on = st.toggle("Kamera", key="camera_on")
        show_crop = st.toggle("Ausschnitt fürs Modell zeigen", key="show_crop")
        result_slot = st.empty()
        crop_slot = st.empty() if show_crop else None
        st.caption("Die Bilder werden nur live angezeigt und nicht gespeichert.")
        st.caption(f"Gesichtserkennung: MediaPipe. Modell: {describe(CHOICE)}. "
                   "Trainiert auf UTKFace (Zhang, Song, Qi, CVPR 2017). "
                   "Die Altersspanne wird mit dem Alter breiter, weil das Modell bei Älteren "
                   "ungenauer ist.")

    if camera_on:
        run_camera(frame_slot, result_slot, crop_slot, models, device)
    else:
        frame_slot.markdown('<div class="camera-off">Die Kamera ist aus</div>', unsafe_allow_html=True)
        result_slot.markdown(
            hint_card("Bereit", "Schalte die Kamera ein und schau direkt hinein."),
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
