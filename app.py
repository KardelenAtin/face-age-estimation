"""Demo-Oberfläche: Webcam -> Gesichtserkennung -> Zuschnitt -> geschätztes Alter.

Start: python -m streamlit run app.py
Braucht den Checkpoint models/<MODE>_best.pt (vom Server herunterladen, nicht über GitHub).
"""
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median

import cv2
import streamlit as st
import torch
from PIL import Image

from webcam_face_demo import crop_face, make_detector

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dataset import make_transform  # noqa: E402
from model import build_model, predict_age  # noqa: E402
from train import MODELS_DIR, get_device  # noqa: E402

# kleinster Val-MAE (Regression 4,94, DEX 5,12 Jahre), muss noch gemeinsam bestätigt werden
MODE = "regression"
MODE_NAMES = {"regression": "Regression", "dex": "DEX"}
# VORLÄUFIG wie in evaluate.py: Vorhersage +/- 80-%-Quantil der Val-Fehler (Lauf vom 07.11.)
HALFWIDTH = {"regression": 8.1, "dex": 8.4}
# Modell nur alle 0,3 s rechnen lassen, sonst bremst es das Kamerabild aus
MODEL_EVERY = 0.3
# Median der letzten 7 Schätzungen (ca. 2 s), damit die Zahl nicht springt
SMOOTHING = 7
TRANSFORM = make_transform(train=False)

BOX_COLOR = (107, 157, 31)  # gleiches Grün wie im Theme, OpenCV rechnet in BGR
# UTKFace-Bilder haben nur ca. 5 % Rand um die MediaPipe-Box (an 500 Bildern gemessen),
# der Zuschnitt fürs Modell soll genauso aussehen wie die Trainingsbilder
CROP_MARGIN = 0.05
# MediaPipe-Box endet an den Augenbrauen, der Rahmen wird nur fürs Anzeigen nach oben erweitert
FOREHEAD = 0.35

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


@st.cache_resource  # Modell nur einmal laden
def load_model(mode):
    device = get_device()
    model = build_model(mode, pretrained=False)  # Gewichte kommen aus dem Checkpoint
    model.load_state_dict(torch.load(MODELS_DIR / f"{mode}_best.pt", map_location="cpu"))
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
    low = max(round(age - HALFWIDTH[MODE]), 0)
    high = min(round(age + HALFWIDTH[MODE]), 100)
    return low, high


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


def run_camera(frame_slot, result_slot, crop_slot, model, device):
    detect = load_detector()
    recent = deque(maxlen=SMOOTHING)  # letzte Schätzungen für den Median
    last_estimate = 0.0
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
            if boxes:
                # bei mehreren Gesichtern das größte auswerten
                box = max(boxes, key=lambda b: b[2] * b[3])
                # erst zuschneiden, dann zeichnen, sonst ist der Rahmen im Bild fürs Modell
                face = crop_face(frame, box, margin=CROP_MARGIN)
                now = time.perf_counter()
                # Box kann am Bildrand leer werden
                if face.size > 0 and now - last_estimate > MODEL_EVERY:
                    last_estimate = now
                    recent.append(estimate_age(face, model, device))
                    age = median(recent)  # Median: einzelne Ausreißer ziehen ihn kaum mit
                    low, high = age_range(age)
                    result_slot.markdown(result_card(round(age), low, high), unsafe_allow_html=True)
                    if crop_slot is not None:
                        crop_slot.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), width=160,
                                        caption="Ausschnitt fürs Modell")
                for x, y, w, h in boxes:
                    top = max(y - int(h * FOREHEAD), 0)
                    cv2.rectangle(frame, (x, top), (x + w, y + h), BOX_COLOR, 3)
            else:
                recent.clear()  # neue Person, alte Schätzungen nicht mitmitteln
                result_slot.markdown(
                    hint_card("Kein Gesicht erkannt", "Bitte direkt in die Kamera schauen."),
                    unsafe_allow_html=True,
                )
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

    checkpoint = MODELS_DIR / f"{MODE}_best.pt"
    if not checkpoint.is_file():
        st.error(f"Checkpoint nicht gefunden: models/{checkpoint.name}. "
                 "Bitte vom Server herunterladen und in den Ordner models/ legen.")
        st.stop()
    model, device = load_model(MODE)

    camera_col, result_col = st.columns([3, 2], gap="large")
    with camera_col:
        frame_slot = st.empty()
    with result_col:
        camera_on = st.toggle("Kamera", key="camera_on")
        show_crop = st.toggle("Ausschnitt fürs Modell zeigen", key="show_crop")
        result_slot = st.empty()
        crop_slot = st.empty() if show_crop else None
        st.caption("Die Bilder werden nur live angezeigt und nicht gespeichert.")
        st.caption(f"Gesichtserkennung: MediaPipe. Modell: ResNet-50 ({MODE_NAMES[MODE]}), "
                   "trainiert auf UTKFace (Zhang, Song, Qi, CVPR 2017). "
                   "Die Altersspanne ist noch vorläufig.")

    if camera_on:
        run_camera(frame_slot, result_slot, crop_slot, model, device)
    else:
        frame_slot.markdown('<div class="camera-off">Die Kamera ist aus</div>', unsafe_allow_html=True)
        result_slot.markdown(
            hint_card("Bereit", "Schalte die Kamera ein und schau direkt hinein."),
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
