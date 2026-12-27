"""Demo als Fenster (Tkinter): Webcam -> Gesichtserkennung -> Zuschnitt -> geschätztes Alter,
dazu alle Modelle im Vergleich und das Mitmach-Spiel "Du gegen die KI".

Start: python demo.py   (Modell wechseln: Tasten 1, 2, 3 ..., neu messen: Leertaste,
Live-Modus an/aus: L, Vollbild an/aus: F11, Beenden: Esc)
Normal wird 3 s gemessen, dann steht das Alter fest. Im Live-Modus ändert es sich mit jedem Bild.
Braucht die Checkpoints aus CHOICES in src/predict.py, z. B. models/regression_webcam_wd_best.pt
(vom Server herunterladen, nicht über GitHub). Modelle ohne Checkpoint fehlen in der Auswahl.
Tkinter statt Streamlit, weil das Kamerabild im Browser auf Kardelens Laptop geruckelt hat.
Der Spielstand steht in spielstand.csv (nur Zahlen, keine Bilder), so geht er bei einem
Neustart nicht verloren.
"""
import csv
import math
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from webcam_face_demo import crop_face, make_detector

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from predict import (CHOICES, CROP_MARGIN, FOREHEAD, MODEL_EVERY, LiveEstimate,  # noqa: E402
                     Measurement, available_choices, checkpoint_path, describe, estimate_each,
                     load_models)

SCORE_FILE = Path(__file__).resolve().parent / "spielstand.csv"

# Farben wie in der Skizze vom 8.12.
BG, CARD, BORDER, TEXT, MUTED = "#F3F5F8", "#FFFFFF", "#E3E8EF", "#14304F", "#5B6F85"
GREEN, TRACK, SELECTED = "#1F9D6B", "#E8EDF3", "#EAF2FB"
NAVY, NAVY2, LIGHT = "#14304F", "#1C3D63", "#B9C7D8"
RED = "#D64545"  # Live-Modus, Rot wie "Live" im Fernsehen
BOX_COLOR = (107, 157, 31)  # das Grün in BGR, weil OpenCV in BGR rechnet
# feste Farbe pro Modell, die gleichen wie in den Poster-Diagrammen (src/plot_groups.py)
MODEL_COLORS = {
    "ResNet-50 + EfficientNet-B0": "#257de0",
    "ResNet-50, Regression": "#f47230",
    "EfficientNet-B0, Regression": "#00b894",
    "ResNet-50, DEX": "#f2a600",
    "ResNet-50, CORAL": "#ee7fac",
    "ResNet-50, Regression mit LDS": "#008a17",
}
SIDE_W = 540  # Breite der rechten Spalte in Pixeln
ROW_H = 40  # Höhe einer Zeile in der Modell-Übersicht


def years(n):
    return "1 Jahr" if n == 1 else f"{n} Jahre"


class AgeDemo:
    def __init__(self, root, choices):
        self.root = root
        # Segoe UI sieht auf Windows moderner aus, auf dem Mac gibt es sie nicht
        self.font = "Segoe UI" if "Segoe UI" in tkfont.families() else "Helvetica"
        # Schriften wachsen auf hochauflösenden Bildschirmen mit, feste Pixelmaße nicht.
        # Darum alle Pixelmaße mit diesem Faktor umrechnen (96 dpi = Faktor 1).
        self.scale = root.winfo_fpixels("1i") / 96
        self.detect, _, self.close_detector = make_detector()
        # alle Modelle einmal beim Start laden, dann geht das Wechseln ohne Wartezeit
        self.choices = choices
        self.models, self.device = load_models(choices)
        self.index = 0  # gewählter Eintrag, Standard ist der erste (ResNet-50 + EfficientNet-B0)

        self.cap = cv2.VideoCapture(0)  # 0 = erste Kamera
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.fails = 0

        # Daten, die sich Kamera-Schleife und Modell-Thread teilen. Der Lock sorgt dafür,
        # dass nicht beide gleichzeitig darauf zugreifen.
        self.lock = threading.Lock()
        self.latest_face = None  # neuester Gesichtsausschnitt, kommt von der Kamera-Schleife
        # eine Messphase pro Modell, alle laufen gleichzeitig auf denselben Bildern. So steht nach
        # der Messung für jedes Modell ein Ergebnis fest und man kann ohne neues Messen wechseln.
        self.measurements = [Measurement() for _ in choices]
        # Live-Modus (Taste L oder Umschalter): statt fester Messung ändert sich das Alter laufend
        self.live = False
        self.live_estimates = [LiveEstimate() for _ in choices]
        self.last_ms = None  # Rechenzeit der letzten Schätzung (alle Modelle zusammen)
        self.running = True
        self.after_id = None  # nächster geplanter Aufruf von update_frame

        # Spiel: echtes Alter der letzten Runde (für die gestrichelte Linie) und Spielstand heute
        self.truth = None
        self.drawn = None  # was die Modell-Übersicht gerade zeigt, nur bei Änderungen neu zeichnen
        self.load_score()

        self.build_ui()
        if not self.cap.isOpened():
            self.show_message("Kamera", "Die Kamera konnte nicht geöffnet werden.")
            return
        # Modell in eigenem Thread, sonst steht das Kamerabild still, solange es rechnet.
        # Der Thread fasst die Oberfläche nicht an, Tkinter darf nur im Hauptthread benutzt werden.
        threading.Thread(target=self.model_loop, daemon=True).start()
        self.update_frame()

    # ---------- Aufbau der Oberfläche ----------

    def px(self, n):
        """Pixelmaß passend zur Bildschirmauflösung (siehe self.scale)."""
        return int(n * self.scale)

    def card(self, parent, bg=CARD, border=BORDER):
        """Weiße Karte mit dünnem Rand (Tkinter kann keine runden Ecken)."""
        return tk.Frame(parent, bg=bg, padx=28, pady=22, highlightthickness=1,
                        highlightbackground=border)

    def build_ui(self):
        f = self.font
        header = tk.Frame(self.root, bg=BG)
        header.pack(side="top", fill="x", padx=40, pady=(24, 16))
        titles = tk.Frame(header, bg=BG)
        titles.pack(side="left")
        tk.Label(titles, text="KI-gestützte Altersvorhersage", font=(f, 26, "bold"), fg=TEXT,
                 bg=BG).pack(anchor="w")
        tk.Label(titles, text="Ein Gesicht. Mehrere KI-Modelle. Wer liegt am nächsten dran?",
                 font=(f, 13), fg=MUTED, bg=BG).pack(anchor="w")
        tk.Label(header, text="●  Kamera an · Bilder werden nicht gespeichert", font=(f, 10),
                 fg=MUTED, bg=CARD, padx=12, pady=6, highlightthickness=1,
                 highlightbackground=BORDER).pack(side="right", anchor="s")

        self.build_footer()

        body = tk.Frame(self.root, bg=BG)
        body.pack(side="top", fill="both", expand=True, padx=40, pady=(0, 12))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, minsize=self.px(SIDE_W))
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 24))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        # die Größe dieses Rahmens kommt vom Fenster, nicht vom Bild darin (sonst wächst er mit)
        self.video_area = tk.Frame(left, bg=BG)
        self.video_area.grid(row=0, column=0, sticky="nsew")
        self.video_area.pack_propagate(False)
        self.video_label = tk.Label(self.video_area, bg=NAVY)
        self.video_label.pack(anchor="n")
        self.build_game(left)

        side = tk.Frame(body, bg=BG, width=self.px(SIDE_W))
        side.grid(row=0, column=1, sticky="n")
        self.build_result(side)
        self.build_models(side)
        self.show_message("Bereit", "Schau direkt in die Kamera.")

    def build_result(self, parent):
        f = self.font
        card = self.card(parent)
        card.pack(fill="x")
        head = tk.Frame(card, bg=CARD)
        head.pack(fill="x")
        self.title_label = tk.Label(head, font=(f, 11, "bold"), fg=MUTED, bg=CARD)
        self.title_label.pack(side="left")
        self.build_mode_switch(head).pack(side="right")
        age_row = tk.Frame(card, bg=CARD)
        age_row.pack(anchor="w")
        self.age_label = tk.Label(age_row, font=(f, 64, "bold"), fg=TEXT, bg=CARD)
        self.age_label.pack(side="left")
        self.unit_label = tk.Label(age_row, font=(f, 18), fg=MUTED, bg=CARD)
        self.unit_label.pack(side="left", anchor="s", pady=(0, 20), padx=(10, 0))
        self.text_label = tk.Label(card, font=(f, 13), fg=TEXT, bg=CARD)
        self.text_label.pack(anchor="w", pady=(0, 12))
        # Balken: Altersspanne auf der Skala 0 bis 100, während der Messung der Fortschritt
        self.bar_w = self.px(SIDE_W) - 2 * 28 - 2
        self.bar_h = self.px(12)
        self.bar = tk.Canvas(card, width=self.bar_w, height=self.px(30), bg=CARD,
                             highlightthickness=0)
        self.bar.pack(anchor="w")
        self.bar.create_rectangle(0, 0, self.bar_w, self.bar_h, fill=TRACK, outline="")
        self.bar_fill = self.bar.create_rectangle(0, 0, 0, self.bar_h, fill=GREEN, outline="")
        for x, text, anchor in ((0, "0", "nw"), (self.bar_w / 2, "50", "n"), (self.bar_w, "100", "ne")):
            self.bar.create_text(x, self.bar_h + self.px(4), text=text, anchor=anchor, fill=MUTED,
                                 font=(f, 9), tags="scale")
        self.model_line = tk.Label(card, font=(f, 11), fg=MUTED, bg=CARD)
        self.model_line.pack(anchor="w", pady=(8, 0))

    def build_mode_switch(self, parent):
        """Umschalter "Messung | Live": zwei Felder nebeneinander, das gewählte ist ausgefüllt."""
        switch = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground="#C9D3DF")
        self.mode_labels = {}
        for live, text in ((False, "Messung"), (True, "●  Live")):
            label = tk.Label(switch, text=text, font=(self.font, 10, "bold"), padx=12, pady=3,
                             cursor="hand2")
            label.pack(side="left")
            label.bind("<Button-1>", lambda event, live=live: self.set_live(live))
            self.mode_labels[live] = label
        self.show_mode()
        return switch

    def show_mode(self):
        for live, label in self.mode_labels.items():
            if live == self.live:
                label.configure(fg="white", bg=RED if live else NAVY)
            else:
                label.configure(fg=MUTED, bg=CARD)

    def build_models(self, parent):
        f = self.font
        card = self.card(parent)
        card.pack(fill="x", pady=(16, 0))
        top = tk.Frame(card, bg=CARD)
        top.pack(fill="x")
        tk.Label(top, text="Was sagen die anderen Modelle?", font=(f, 14, "bold"), fg=TEXT,
                 bg=CARD).pack(side="left")
        tk.Label(top, text=f"Tasten 1 bis {len(self.choices)}", font=(f, 10), fg=MUTED,
                 bg=CARD).pack(side="right")
        # alle Zeilen auf einem Canvas: Taste, Name, Zahlenstrahl mit Punkt, Alter
        self.canvas_w = self.px(SIDE_W) - 2 * 28 - 2
        self.models_canvas = tk.Canvas(card, width=self.canvas_w,
                                       height=self.px(24 + ROW_H * len(self.choices)), bg=CARD,
                                       highlightthickness=0, cursor="hand2")
        self.models_canvas.pack(anchor="w", pady=(8, 0))
        # Klick auf eine Zeile wählt das Modell, wie die Tasten
        self.models_canvas.bind("<Button-1>", self.click_model)
        self.describe_label = tk.Label(card, font=(f, 10), fg=MUTED, bg=CARD, justify="left",
                                       wraplength=self.canvas_w)
        self.describe_label.pack(anchor="w", pady=(8, 0))

    def build_game(self, parent):
        f = self.font
        card = self.card(parent, bg=NAVY, border=NAVY)
        card.grid(row=1, column=0, sticky="ew", pady=(16, 0))
        top = tk.Frame(card, bg=NAVY)
        top.pack(fill="x")
        tk.Label(top, text="Mitmach-Spiel: Du gegen die KI", font=(f, 14, "bold"), fg="white",
                 bg=NAVY).pack(side="left")
        self.score_label = tk.Label(top, font=(f, 16, "bold"), fg="white", bg=NAVY2, padx=14, pady=4)
        self.score_label.pack(side="right")
        tk.Label(top, text="Spielstand heute", font=(f, 10), fg=LIGHT, bg=NAVY).pack(side="right",
                                                                                     padx=8)

        fields = tk.Frame(card, bg=NAVY)
        fields.pack(fill="x", pady=(12, 0))
        self.tip_entry = self.number_field(fields, "Dein Tipp")
        ki = tk.Frame(fields, bg=NAVY)
        ki.pack(side="left", padx=(0, 16))
        self.ki_title = tk.Label(ki, text="KI", font=(f, 10), fg=LIGHT, bg=NAVY)
        self.ki_title.pack(anchor="w")
        self.ki_value = tk.Label(ki, text="-", font=(f, 20, "bold"), fg="white", bg=NAVY2, width=4,
                                 anchor="w", padx=10)
        self.ki_value.pack(anchor="w")
        self.truth_entry = self.number_field(fields, "Echtes Alter")
        tk.Button(fields, text="Auswerten", font=(f, 12, "bold"), fg="white", bg=GREEN,
                  activebackground="#17855A", activeforeground="white", relief="flat", padx=18,
                  pady=8, cursor="hand2", command=self.play).pack(side="left", anchor="s")

        self.verdict_label = tk.Label(card, font=(f, 12, "bold"), fg=TEXT, bg="white", anchor="w",
                                      justify="left", padx=14, pady=10)
        self.verdict_label.pack(fill="x", pady=(12, 0))
        self.info_label = tk.Label(card, font=(f, 10), fg=LIGHT, bg=NAVY, anchor="w")
        self.info_label.pack(fill="x", pady=(8, 0))
        self.verdict_label.configure(text="Erst messen, dann Tipp und echtes Alter eingeben "
                                          "und auf Auswerten drücken (oder Enter).")
        self.show_score()

    def number_field(self, parent, title):
        frame = tk.Frame(parent, bg=NAVY)
        frame.pack(side="left", padx=(0, 16))
        tk.Label(frame, text=title, font=(self.font, 10), fg=LIGHT, bg=NAVY).pack(anchor="w")
        entry = tk.Entry(frame, font=(self.font, 20, "bold"), width=4, fg="white", bg=NAVY2,
                         insertbackground="white", relief="flat")
        entry.pack(anchor="w", ipady=2)
        entry.bind("<Return>", self.play)
        return entry

    def build_footer(self):
        f = self.font
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(side="bottom", fill="x", padx=40, pady=(0, 16))
        keys = ((f"1–{len(self.choices)}", "Modell wechseln"), ("Leertaste", "neu messen"),
                ("L", "Live an/aus"), ("F11", "Vollbild"), ("Esc", "beenden"))
        for key, text in keys:
            tk.Label(footer, text=key, font=(f, 10), fg=TEXT, bg=CARD, padx=8, pady=1,
                     highlightthickness=1, highlightbackground="#C9D3DF").pack(side="left")
            tk.Label(footer, text=text, font=(f, 10), fg=MUTED, bg=BG).pack(side="left", padx=(6, 18))
        self.show_crop = tk.BooleanVar(value=False)
        tk.Checkbutton(footer, text="Ausschnitt fürs Modell zeigen", variable=self.show_crop,
                       font=(f, 10), fg=MUTED, bg=BG, activebackground=BG).pack(side="left")
        tk.Label(footer, text="Alle Modelle trainiert auf UTKFace (Zhang, Song, Qi, CVPR 2017)",
                 font=(f, 10), fg=MUTED, bg=BG).pack(side="right")

    # ---------- Modelle und Kamera (wie bisher) ----------

    def model_loop(self):
        """Läuft im eigenen Thread: schätzt während der Messphase alle MODEL_EVERY Sekunden
        das Alter mit allen Modellen. Ist die Messung fertig, rechnen die Modelle nicht weiter.
        Im Live-Modus rechnen sie ohne Ende, solange ein Gesicht da ist."""
        while self.running:
            with self.lock:
                live = self.live
                # alle Messungen starten und enden gleichzeitig, darum reicht es, eine zu fragen
                face = self.latest_face if live or self.measurements[0].measuring() else None
            if face is not None:
                start = time.perf_counter()
                results = estimate_each(face, self.models, self.choices, self.device)
                ms = (time.perf_counter() - start) * 1000
                with self.lock:
                    targets = self.live_estimates if live else self.measurements
                    for target, (_, age) in zip(targets, results):
                        target.add(age)
                    self.last_ms = ms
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
            for x, y, w, h in boxes:
                top = max(y - int(h * FOREHEAD), 0)
                cv2.rectangle(frame, (x, top), (x + w, y + h), BOX_COLOR, 3)
            if self.show_crop.get() and face is not None:
                # Ausschnitt fürs Modell klein oben rechts ins Kamerabild setzen
                small = cv2.resize(face, (120, 120))
                frame[10:130, -130:-10] = small

        now = time.perf_counter()  # gleiche Zeit für alle Messungen, damit sie gleich laufen
        with self.lock:
            self.latest_face = face
            if self.live:
                for estimate in self.live_estimates:
                    estimate.update(face is not None, now)
                results = [e.result for e in self.live_estimates]
                progress = 0.0  # im Live-Modus gibt es keine Messphase
            else:
                progresses = [m.update(face is not None, now) for m in self.measurements]
                results = [m.result for m in self.measurements]
                progress = progresses[self.index]
            measuring = self.measurements[self.index].measuring()
            ms = self.last_ms
        result = results[self.index]
        self.show_models(results, ms)
        if result:
            self.show_result(*result)
        elif self.live and face is not None:
            self.show_message("Live", "Erste Schätzung kommt gleich ...")
        elif measuring:
            self.show_progress(progress)
        else:
            self.show_message("Kein Gesicht erkannt", "Bitte direkt in die Kamera schauen.")
        # das Spiel braucht ein festes Alter, darum im Live-Modus kein Wert
        self.ki_value.configure(text=str(result[0]) if result and not self.live else "-")
        self.ki_title.configure(text=f"KI (Modell {self.index + 1})")

        self.show_frame(frame)
        self.after_id = self.root.after(1, self.update_frame)

    def show_frame(self, frame):
        # Bild so groß, wie der Platz links es erlaubt, Seitenverhältnis bleibt
        h, w = frame.shape[:2]
        max_w = max(self.video_area.winfo_width(), 320)
        max_h = max(self.video_area.winfo_height(), 240)
        scale = min(max_w / w, max_h / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        # Tkinter erwartet RGB, OpenCV liefert BGR
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.video_image = ImageTk.PhotoImage(image)  # Referenz behalten, sonst ist das Bild weg
        self.video_label.configure(image=self.video_image)

    # ---------- Anzeige ----------

    def show_result(self, age, low, high):
        if self.live:
            self.title_label.configure(text="●  LIVE-SCHÄTZUNG", fg=RED)
        else:
            self.title_label.configure(text="GESCHÄTZTES ALTER", fg=MUTED)
        self.age_label.configure(text=str(age))
        self.unit_label.configure(text="Jahre")
        self.text_label.configure(text=f"wahrscheinlich zwischen {low} und {high} Jahren")
        # Skala 0 bis 100 Jahre auf die Breite des Balkens umrechnen
        self.bar.coords(self.bar_fill, self.bar_w * low / 100, 0, self.bar_w * high / 100, self.bar_h)
        self.bar.itemconfigure("scale", state="normal")  # Beschriftung 0, 50, 100 zeigen

    def show_progress(self, progress):
        self.show_message("Wird gemessen ...", "Bitte kurz stillhalten.")
        # Balken läuft während der Messphase von links nach rechts voll
        self.bar.coords(self.bar_fill, 0, 0, self.bar_w * progress, self.bar_h)

    def show_message(self, title, text):
        self.title_label.configure(text=title.upper(), fg=MUTED)
        self.age_label.configure(text=" ")  # Leerzeichen, damit die Karte gleich hoch bleibt
        self.unit_label.configure(text="")
        self.text_label.configure(text=text)
        self.bar.coords(self.bar_fill, 0, 0, 0, self.bar_h)
        # ohne Ergebnis gehört die Alters-Skala nicht zum Balken (beim Messen zeigt er den Fortschritt)
        self.bar.itemconfigure("scale", state="hidden")

    def show_models(self, results, ms):
        """Modell-Übersicht: pro Modell eine Zeile mit Punkt auf dem Zahlenstrahl. Gezeichnet
        wird nur neu, wenn sich etwas geändert hat, sonst flackert es."""
        ages = [r[0] if r else None for r in results]
        state = (tuple(ages), self.index, self.truth)
        if state != self.drawn:
            self.drawn = state
            self.draw_models(ages)
        name = self.choices[self.index][0]
        self.model_line.configure(text=f"●  Modell {self.index + 1}: {name}",
                                  fg=MODEL_COLORS.get(name, MUTED))
        text = describe(self.choices[self.index]) + "."
        if ms is not None:
            text += f" Rechenzeit für alle {len(self.choices)} zusammen: ca. {ms:.0f} ms."
        if self.truth is not None:
            text += " Gestrichelt: echtes Alter."
        self.describe_label.configure(text=text)

    def draw_models(self, ages):
        c, f, w, p = self.models_canvas, self.font, self.canvas_w, self.px
        row_h, head = p(ROW_H), p(24)
        c.delete("all")
        known = [a for a in ages if a is not None] + ([self.truth] if self.truth is not None else [])
        # Skala um die Schätzungen herum (in 5er-Schritten), mindestens 20 Jahre breit
        lo = 5 * math.floor((min(known) - 5) / 5) if known else 10
        hi = 5 * math.ceil((max(known) + 5) / 5) if known else 40
        if hi - lo < 20:
            hi = lo + 20
        lo = max(lo, 0)
        x0, x1 = p(250), w - p(48)  # Zahlenstrahl von x0 bis x1

        def x_of(age):
            return x0 + (age - lo) / (hi - lo) * (x1 - x0)

        for x, text, anchor in ((x0, lo, "w"), ((x0 + x1) / 2, (lo + hi) // 2, "center"),
                                (x1, hi, "e")):
            c.create_text(x, head / 2, text=str(text), anchor=anchor, fill=MUTED, font=(f, 9))
        for i, ((name, _, _, _), age) in enumerate(zip(self.choices, ages)):
            top = head + i * row_h
            mid = top + row_h / 2
            selected = i == self.index
            if selected:
                c.create_rectangle(0, top + 2, w, top + row_h - 2, fill=SELECTED, outline="")
            c.create_rectangle(p(4), mid - p(11), p(26), mid + p(11), outline="#C9D3DF")
            c.create_text(p(15), mid, text=str(i + 1), fill=MUTED, font=(f, 10))
            c.create_text(p(38), mid, text=name, anchor="w", fill=TEXT,
                          font=(f, 11, "bold" if selected else "normal"))
            c.create_line(x0, mid, x1, mid, fill=BORDER, width=2)
            if self.truth is not None:
                c.create_line(x_of(self.truth), top + p(6), x_of(self.truth), top + row_h - p(6),
                              fill=TEXT, dash=(3, 3), width=2)
            if age is not None:
                x, r = x_of(age), p(8)
                c.create_oval(x - r, mid - r, x + r, mid + r, fill=MODEL_COLORS.get(name, MUTED),
                              outline="white", width=2)
            c.create_text(w - p(4), mid, text=str(age) if age is not None else "-", anchor="e",
                          fill=TEXT, font=(f, 12, "bold"))

    # ---------- Bedienung ----------

    def typing(self):
        """True, wenn gerade in ein Eingabefeld getippt wird (dann keine Tastenkürzel)."""
        return isinstance(self.root.focus_get(), tk.Entry)

    def select(self, index):
        """Taste 1, 2, 3 ...: anderes Modell groß anzeigen, ohne neu zu messen."""
        if not self.typing():
            self.index = index

    def click_model(self, event):
        row = int((event.y - self.px(24)) // self.px(ROW_H))
        if 0 <= row < len(self.choices):
            self.index = row

    def restart_measurement(self, event=None):
        """Leertaste: neu messen (im Live-Modus: alte Schätzungen vergessen)."""
        if not self.typing():
            self.restart_all()

    def restart_all(self):
        with self.lock:
            for measurement in self.measurements:
                measurement.restart()
            self.live_estimates = [LiveEstimate() for _ in self.choices]

    def toggle_live(self, event=None):
        """Taste L: zwischen Messung und Live-Modus wechseln."""
        if not self.typing():
            self.set_live(not self.live)

    def set_live(self, live):
        """Messung oder Live-Modus. Beim Wechsel fängt beides von vorn an, damit keine alten
        Schätzungen stehen bleiben."""
        if live == self.live:
            return
        with self.lock:
            self.live = live
        self.restart_all()
        self.show_mode()

    # ---------- Mitmach-Spiel ----------

    def load_score(self):
        """Spielstand von heute aus spielstand.csv lesen, damit er einen Neustart übersteht."""
        self.points = Counter()  # "KI", "Besucher", "Unentschieden"
        self.closest = Counter()  # welches Modell am nächsten am echten Alter war
        if not SCORE_FILE.exists():
            return
        today = time.strftime("%Y-%m-%d")
        with open(SCORE_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Zeit"].startswith(today):
                    self.points[row["Gewinner"]] += 1
                    self.closest[row["Am_naechsten"]] += 1

    def show_score(self):
        self.score_label.configure(text=f"KI {self.points['KI']} : {self.points['Besucher']} Besucher")
        rounds = sum(self.points.values())
        if rounds == 0:
            text = "Noch keine Runde heute"
        else:
            best, count = self.closest.most_common(1)[0]
            runden = "1 Runde" if rounds == 1 else f"{rounds} Runden"
            text = f"{runden} heute · am häufigsten am nächsten dran: {best} ({count}-mal)"
        self.info_label.configure(text=text + " · gespeichert werden nur die Zahlen, keine Bilder")

    def play(self, event=None):
        """Knopf "Auswerten": Tipp und KI mit dem echten Alter vergleichen und Punkt vergeben."""
        if self.live:
            self.verdict_label.configure(text="Das Spiel braucht ein festes Alter: oben auf "
                                              "„Messung“ umschalten (Taste L).")
            return
        with self.lock:
            results = [m.result for m in self.measurements]
        if results[self.index] is None:
            self.verdict_label.configure(text="Erst messen: direkt in die Kamera schauen.")
            return
        try:
            tip, truth = int(self.tip_entry.get()), int(self.truth_entry.get())
        except ValueError:
            self.verdict_label.configure(text="Bitte für Tipp und echtes Alter je eine Zahl eingeben.")
            return
        ki = results[self.index][0]
        d_ki, d_tip = abs(ki - truth), abs(tip - truth)
        if d_ki < d_tip:
            winner, text = "KI", f"Die KI lag {years(d_ki)} daneben, du {years(d_tip)}. Punkt für die KI!"
        elif d_tip < d_ki:
            winner, text = "Besucher", f"Du lagst {years(d_tip)} daneben, die KI {years(d_ki)}. Punkt für dich!"
        else:
            winner, text = "Unentschieden", f"Unentschieden, ihr lagt beide {years(d_ki)} daneben."
        # welches Modell wäre am nächsten dran gewesen?
        done = [(abs(r[0] - truth), name) for (name, _, _, _), r in zip(self.choices, results) if r]
        closest = min(done)[1]
        self.points[winner] += 1
        self.closest[closest] += 1
        self.save_round(tip, truth, self.choices[self.index][0], ki, winner, closest)
        self.truth = truth
        self.verdict_label.configure(text=text)
        self.show_score()
        self.root.focus_set()  # Fokus aus dem Eingabefeld, damit die Tasten wieder gehen

    def save_round(self, tip, truth, model, ki, winner, closest):
        new_file = not SCORE_FILE.exists()
        with open(SCORE_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["Zeit", "Tipp", "Echtes_Alter", "Modell", "KI", "Gewinner",
                                 "Am_naechsten"])
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), tip, truth, model, ki, winner,
                             closest])

    # ---------- Fenster ----------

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
    choices = available_choices()  # nur Modelle, deren Checkpoints in models/ liegen
    if not choices:
        missing = [str(checkpoint_path(*part)) for part in CHOICES[0][1]]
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
    demo = AgeDemo(root, choices)
    for i in range(min(len(choices), 9)):  # Taste 1 = erster Eintrag usw.
        root.bind(str(i + 1), lambda event, i=i: demo.select(i))
    root.bind("<F11>", demo.toggle_fullscreen)
    root.bind("<Escape>", demo.close)
    root.bind("<space>", demo.restart_measurement)
    root.bind("l", demo.toggle_live)
    root.bind("L", demo.toggle_live)  # mit Feststelltaste
    root.protocol("WM_DELETE_WINDOW", demo.close)
    root.mainloop()


if __name__ == "__main__":
    main()
