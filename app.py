"""Demo-Oberfläche: Webcam -> Gesichtserkennung -> Zuschnitt -> geschätztes Alter.

Start: streamlit run app.py
Das Alter ist noch ein Platzhalter (siehe estimate_age), bis das Modell fertig trainiert ist.
"""
import time

import cv2
import streamlit as st

from webcam_face_demo import crop_face, make_detector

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
.notice {background: #FFF4DC; border-radius: 10px; padding: 0.6rem 1rem;
         color: #7A5600; margin-bottom: 1.5rem;}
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


def estimate_age(face_bgr):
    """Platzhalter: gibt (alter, untere_grenze, obere_grenze) zurück.
    Hier kommt später das trainierte Modell rein, das Bild wird noch nicht benutzt."""
    return 28, 24, 32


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


def run_camera(frame_slot, result_slot):
    detect = load_detector()
    cap = cv2.VideoCapture(0)  # 0 = erste Kamera
    if not cap.isOpened():
        result_slot.error("Kamera konnte nicht geöffnet werden.")
        return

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
                age, low, high = estimate_age(face)
                result_slot.markdown(result_card(age, low, high), unsafe_allow_html=True)
                for x, y, w, h in boxes:
                    top = max(y - int(h * FOREHEAD), 0)
                    cv2.rectangle(frame, (x, top), (x + w, y + h), BOX_COLOR, 3)
            else:
                result_slot.markdown(
                    hint_card("Kein Gesicht erkannt", "Bitte direkt in die Kamera schauen."),
                    unsafe_allow_html=True,
                )
            # Streamlit erwartet RGB, OpenCV liefert BGR
            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
    finally:
        cap.release()


def main():
    st.set_page_config(page_title="Altersvorhersage", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    # div statt p: Streamlit überschreibt sonst die Schriftgröße
    st.markdown('<div class="title">KI-gestützte Altersvorhersage</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Ein Gesicht. Eine KI. Eine Schätzung.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="notice">Platzhalter: Das Modell ist noch nicht eingebunden, '
        'das angezeigte Alter ist nicht echt.</div>',
        unsafe_allow_html=True,
    )

    camera_col, result_col = st.columns([3, 2], gap="large")
    with camera_col:
        frame_slot = st.empty()
    with result_col:
        camera_on = st.toggle("Kamera", key="camera_on")
        result_slot = st.empty()
        st.caption("Die Bilder werden nur live angezeigt und nicht gespeichert.")
        st.caption("Gesichtserkennung: MediaPipe. Modell: ResNet-50, trainiert auf UTKFace "
                   "(Zhang, Song, Qi, CVPR 2017).")

    if camera_on:
        run_camera(frame_slot, result_slot)
    else:
        frame_slot.markdown('<div class="camera-off">Die Kamera ist aus</div>', unsafe_allow_html=True)
        result_slot.markdown(
            hint_card("Bereit", "Schalte die Kamera ein und schau direkt hinein."),
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
