"""Demo als Fenster (Tkinter): Webcam -> Gesichtserkennung -> Zuschnitt -> geschätztes Alter.

Start: python demo.py   (Vollbild an/aus: F11, neu messen: Leertaste, Beenden: Esc)
Braucht die Checkpoints aus src/predict.py, z. B. models/regression_webcam_wd_best.pt (vom Server
herunterladen, nicht über GitHub).
Tkinter statt Streamlit, weil das Kamerabild im Browser auf Kardelens Laptop geruckelt hat.
"""
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from webcam_face_demo import crop_face, make_detector

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predict import (CHOICES, CROP_MARGIN, FOREHEAD, MODEL_EVERY, Measurement,  # noqa: E402
                     checkpoint_path, describe, estimate_age, load_models)

# vorerst fest der erste Eintrag aus CHOICES (ResNet-50 + EfficientNet-B0), Wechseln kommt noch
CHOICE = CHOICES[0]

# gleiche Farben wie in der Streamlit-Version
BG, CARD, TEXT, MUTED, GREEN, TRACK = "#F5F7FA", "#FFFFFF", "#14304F", "#5B6F85", "#1F9D6B", "#E8EDF3"
BOX_COLOR = (107, 157, 31)  # das Grün in BGR, weil OpenCV in BGR rechnet
FONT = "Helvetica"  # Tkinter nimmt auf Windows automatisch eine passende Schrift
BAR_WIDTH = 320


class AgeDemo:
    def __init__(self, root):
        self.root = root
        self.detect, _, self.close_detector = make_detector()
        self.models, self.device = load_models([CHOICE])

        self.cap = cv2.VideoCapture(0)  # 0 = erste Kamera
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.fails = 0

        # Daten, die sich Kamera-Schleife und Modell-Thread teilen. Der Lock sorgt dafür,
        # dass nicht beide gleichzeitig darauf zugreifen.
        self.lock = threading.Lock()
        self.latest_face = None  # neuester Gesichtsausschnitt, kommt von der Kamera-Schleife
        self.measurement = Measurement()  # Messphase, der Modell-Thread trägt die Schätzungen ein
        self.running = True
        self.after_id = None  # nächster geplanter Aufruf von update_frame

        self.build_ui()
        if not self.cap.isOpened():
            self.show_message("Kamera", "Die Kamera konnte nicht geöffnet werden.")
            return
        # Modell in eigenem Thread, sonst steht das Kamerabild still, solange es rechnet.
        # Der Thread fasst die Oberfläche nicht an, Tkinter darf nur im Hauptthread benutzt werden.
        threading.Thread(target=self.model_loop, daemon=True).start()
        self.update_frame()

    def build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=40, pady=(28, 16))
        tk.Label(header, text="KI-gestützte Altersvorhersage", font=(FONT, 28, "bold"),
                 fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(header, text="Ein Gesicht. Eine KI. Eine Schätzung.", font=(FONT, 14),
                 fg=MUTED, bg=BG).pack(anchor="w")

        info = ("Die Bilder werden nur live angezeigt und nicht gespeichert.\n"
                f"Gesichtserkennung: MediaPipe. Modell: {describe(CHOICE)}. Trainiert "
                "auf UTKFace (Zhang, Song, Qi, CVPR 2017). Die Altersspanne wird mit dem Alter "
                "breiter, weil das Modell bei Älteren ungenauer ist. Neu messen: Leertaste.")
        footer = tk.Label(self.root, text=info, font=(FONT, 10), fg=MUTED, bg=BG, anchor="w",
                          justify="left")
        footer.pack(side="bottom", fill="x", padx=40, pady=(0, 16))
        # Text an der Fensterbreite umbrechen, sonst wird er rechts abgeschnitten
        footer.bind("<Configure>", lambda event: footer.configure(wraplength=event.width))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=40, pady=(0, 12))
        self.video_label = tk.Label(body, bg=TEXT)
        self.video_label.pack(side="left", anchor="n")

        side = tk.Frame(body, bg=BG)
        side.pack(side="left", anchor="n", padx=(32, 0))
        card = tk.Frame(side, bg=CARD, padx=28, pady=24,
                        highlightthickness=1, highlightbackground="#E3E8EF")
        card.pack(fill="x")
        self.title_label = tk.Label(card, font=(FONT, 13, "bold"), fg=MUTED, bg=CARD)
        self.title_label.pack(anchor="w")
        age_row = tk.Frame(card, bg=CARD)
        age_row.pack(anchor="w")
        self.age_label = tk.Label(age_row, font=(FONT, 64, "bold"), fg=GREEN, bg=CARD)
        self.age_label.pack(side="left")
        self.unit_label = tk.Label(age_row, font=(FONT, 18), fg=MUTED, bg=CARD)
        self.unit_label.pack(side="left", anchor="s", pady=(0, 18), padx=(10, 0))
        self.text_label = tk.Label(card, font=(FONT, 13), fg=TEXT, bg=CARD)
        self.text_label.pack(anchor="w", pady=(4, 16))

        # Balken zeigt die Altersspanne auf der Skala 0 bis 100
        self.bar = tk.Canvas(card, width=BAR_WIDTH, height=12, bg=CARD, highlightthickness=0)
        self.bar.pack(anchor="w")
        self.bar.create_rectangle(0, 0, BAR_WIDTH, 12, fill=TRACK, outline="")
        self.bar_fill = self.bar.create_rectangle(0, 0, 0, 12, fill=GREEN, outline="")
        scale = tk.Frame(card, bg=CARD, width=BAR_WIDTH)
        scale.pack(fill="x", pady=(4, 0))
        for text, side_ in (("0", "left"), ("100", "right")):
            tk.Label(scale, text=text, font=(FONT, 10), fg=MUTED, bg=CARD).pack(side=side_)
        tk.Label(scale, text="50", font=(FONT, 10), fg=MUTED, bg=CARD).pack()

        self.show_crop = tk.BooleanVar(value=False)
        tk.Checkbutton(side, text="Ausschnitt fürs Modell zeigen", variable=self.show_crop,
                       font=(FONT, 11), fg=TEXT, bg=BG, activebackground=BG,
                       command=self.toggle_crop).pack(anchor="w", pady=(16, 0))
        self.crop_label = tk.Label(side, bg=BG)
        self.crop_label.pack(anchor="w", pady=(6, 0))

        self.show_message("Bereit", "Schau direkt in die Kamera.")

    def model_loop(self):
        """Läuft im eigenen Thread: schätzt während der Messphase alle MODEL_EVERY Sekunden
        das Alter. Ist die Messung fertig, rechnet das Modell nicht weiter."""
        while self.running:
            with self.lock:
                face = self.latest_face if self.measurement.measuring() else None
            if face is not None:
                age = estimate_age(face, self.models, CHOICE[1], self.device)
                with self.lock:
                    self.measurement.add(age)
            time.sleep(MODEL_EVERY)

    def update_frame(self):
        """Holt ein Kamerabild, sucht das Gesicht und zeigt alles an. Ruft sich selbst wieder auf."""
        if not self.running:
            return
        ok, frame = self.cap.read()
        if not ok:
            # auf dem Mac liefert die Kamera in den ersten Aufrufen oft noch kein Bild
            self.fails += 1
            if self.fails > 30:
                self.show_message("Kamera", "Die Kamera liefert keine Bilder.")
                return
            self.after_id = self.root.after(100, self.update_frame)
            return
        self.fails = 0

        frame = cv2.flip(frame, 1)  # spiegeln, wirkt für die Person vor der Kamera natürlicher
        boxes = self.detect(frame)
        face = None
        if boxes:
            # bei mehreren Gesichtern das größte auswerten
            box = max(boxes, key=lambda b: b[2] * b[3])
            # Kopie, weil der Ausschnitt sonst nur eine Ansicht auf das Bild ist
            # und der Rahmen, der gleich gezeichnet wird, mit ins Modell käme
            face = crop_face(frame, box, margin=CROP_MARGIN).copy()
            if face.size == 0:  # Box kann am Bildrand leer werden
                face = None
            if self.show_crop.get() and face is not None:
                self.show_crop_image(face)
            for x, y, w, h in boxes:
                top = max(y - int(h * FOREHEAD), 0)
                cv2.rectangle(frame, (x, top), (x + w, y + h), BOX_COLOR, 3)

        with self.lock:
            self.latest_face = face
            progress = self.measurement.update(face is not None, time.perf_counter())
            result, measuring = self.measurement.result, self.measurement.measuring()
        if result:
            self.show_result(*result)
        elif measuring:
            self.show_progress(progress)
        else:
            self.show_message("Kein Gesicht erkannt", "Bitte direkt in die Kamera schauen.")

        self.show_frame(frame)
        self.after_id = self.root.after(1, self.update_frame)

    def show_frame(self, frame):
        # Bild so groß wie möglich, aber neben der Karte und zwischen Überschrift und Fußzeile
        h, w = frame.shape[:2]
        max_w = max(self.root.winfo_width() - BAR_WIDTH - 200, 320)
        max_h = max(self.root.winfo_height() - 200, 240)
        scale = min(max_w / w, max_h / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        # Tkinter erwartet RGB, OpenCV liefert BGR
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.video_image = ImageTk.PhotoImage(image)  # Referenz behalten, sonst ist das Bild weg
        self.video_label.configure(image=self.video_image)

    def show_crop_image(self, face):
        image = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB)).resize((160, 160))
        self.crop_image = ImageTk.PhotoImage(image)
        self.crop_label.configure(image=self.crop_image)

    def toggle_crop(self):
        if not self.show_crop.get():
            self.crop_label.configure(image="")

    def show_result(self, age, low, high):
        self.title_label.configure(text="Geschätztes Alter")
        self.age_label.configure(text=str(age))
        self.unit_label.configure(text="Jahre")
        self.text_label.configure(text=f"Altersspanne: {low} bis {high} Jahre")
        # Skala 0 bis 100 Jahre auf die Breite des Balkens umrechnen
        self.bar.coords(self.bar_fill, BAR_WIDTH * low / 100, 0, BAR_WIDTH * high / 100, 12)

    def show_progress(self, progress):
        self.show_message("Wird gemessen ...", "Bitte kurz stillhalten.")
        # Balken läuft während der Messphase von links nach rechts voll
        self.bar.coords(self.bar_fill, 0, 0, BAR_WIDTH * progress, 12)

    def restart_measurement(self, event=None):
        with self.lock:
            self.measurement.restart()

    def show_message(self, title, text):
        self.title_label.configure(text=title)
        self.age_label.configure(text=" ")  # Leerzeichen, damit die Karte gleich hoch bleibt
        self.unit_label.configure(text="")
        self.text_label.configure(text=text)
        self.bar.coords(self.bar_fill, 0, 0, 0, 12)

    def toggle_fullscreen(self, event=None):
        full = not self.root.attributes("-fullscreen")
        self.root.attributes("-fullscreen", full)

    def close(self, event=None):
        self.running = False
        if self.after_id is not None:  # geplanten Aufruf abbrechen, sonst meldet Tkinter einen Fehler
            self.root.after_cancel(self.after_id)
        self.cap.release()
        self.close_detector()
        self.root.destroy()


def main():
    missing = [str(checkpoint_path(*part)) for part in CHOICE[1] if not checkpoint_path(*part).is_file()]
    if missing:
        raise SystemExit("Checkpoint nicht gefunden: " + ", ".join(missing) + "\n"
                         "Bitte vom Server herunterladen und in den Ordner models/ legen.")
    try:  # Windows: scharfe Schrift auf hochauflösenden Bildschirmen statt verschwommen hochskaliert
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass  # auf dem Mac gibt es windll nicht, dort ist das nicht nötig
    root = tk.Tk()
    root.title("KI-gestützte Altersvorhersage")
    root.configure(bg=BG)
    try:
        root.state("zoomed")  # maximiert starten, das Kamerabild passt sich der Fenstergröße an
    except tk.TclError:
        root.geometry("1280x800")  # unter Linux gibt es "zoomed" nicht
    demo = AgeDemo(root)
    root.bind("<F11>", demo.toggle_fullscreen)
    root.bind("<Escape>", demo.close)
    root.bind("<space>", demo.restart_measurement)
    root.protocol("WM_DELETE_WINDOW", demo.close)
    root.mainloop()


if __name__ == "__main__":
    main()
