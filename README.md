# face-age-estimation

KI-gestützte Altersvorhersage aus Gesichtsbildern, mit Live-Demo über die Webcam.

Projekt im Kurs **Advances in Intelligent Systems** (WiSe 2026/27), Hochschule Düsseldorf,
Studiengang Data Science, AI und Intelligente Systeme (DAISY).

**Autorinnen:** Vipusiny Vijayakumar, Kardelen Atin

---

## Worum geht es?

Das System schätzt das Alter einer Person aus einem Kamerabild. Es verarbeitet den
Live-Videostream einer Webcam, erkennt Gesichter, schneidet sie zu und schickt sie durch
ein trainiertes Deep-Learning-Modell. Ausgegeben werden das geschätzte Alter und eine
Altersspanne.

## Warum?

Altersschätzung wird in der Praxis eingesetzt, etwa bei Altersprüfungen oder im
Jugendschutz. Gleichzeitig arbeiten solche Systeme nicht für alle Gruppen gleich gut.
Wir wollen deshalb nicht nur ein funktionierendes Modell bauen, sondern auch untersuchen,
wo es ungenau wird.

**Forschungsfrage:** Welche Modellarchitektur und welche Lernmethode (direkte Regression
oder Klassifikation mit Erwartungswert) liefert bei begrenzter Rechenleistung den kleinsten
mittleren Fehler, und bei welchen Personengruppen liegt das Modell besonders oft daneben?

## Wie funktioniert es?

```
Webcam  ->  Gesichtserkennung  ->  Zuschnitt  ->  Modell  ->  Alter + Altersspanne
(OpenCV)      (MediaPipe)        (5 % Rand)     (ResNet-50,     (Oberfläche)
                                                 PyTorch)
```

- **Daten:** UTKFace (siehe Abschnitt Daten)
- **Modelle:** ResNet-50 und zum Vergleich das kleinere EfficientNet-B0, beide mit
  ImageNet-Gewichten (Transfer Learning)
- **Lernmethoden:** direkte Regression (1 Ausgang, L1-Loss), DEX (101 Altersklassen,
  Cross-Entropy, Alter als Erwartungswert) und CORAL (ordinale Regression). Die Demo nimmt
  den Mittelwert aus ResNet-50 und EfficientNet-B0, beide mit Regression.
- **Auswertung:** mittlerer absoluter Fehler (MAE), aufgeschlüsselt nach Altersgruppe,
  Geschlecht und Ethnie (auch altersbereinigt), dazu Altersspanne mit Trefferquote, Parameterzahl und Rechenzeit
- **Demo:** Webcam-Live-Ansicht mit Alter und Altersspanne, als eigenes Fenster (Tkinter)
  oder im Browser (Streamlit). Im Fenster zusätzlich alle Modelle im Vergleich und das
  Mitmach-Spiel „Du gegen die KI“ mit Spielstand für den ganzen Tag
- **Später, falls Zeit bleibt:** Vision Transformer

## Voraussetzungen

- Python 3.11 (damit getestet)
- Eine Webcam für die Live-Demo
- Internet beim ersten Start: Der Gesichtsdetektor (MediaPipe) wird einmalig nach `models/`
  geladen, fürs Training außerdem die ImageNet-Gewichte des ResNet-50
- Für das Training eine GPU. Wir trainieren auf dem GPU-Server der Hochschule
  (RTX 4070 Ti SUPER, ca. 2 Minuten pro Epoche).
- Abhängigkeiten stehen in `requirements.txt`

## Installation

```bash
git clone https://github.com/KardelenAtin/face-age-estimation.git
cd face-age-estimation

# Variante A: Conda
conda create -n age-estimation python=3.11
conda activate age-estimation

# Variante B: venv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Hinweis: `opencv-python` und das von `mediapipe` mitinstallierte `opencv-contrib-python`
enthalten beide das Modul `cv2`. Falls `import cv2` Probleme macht, beide deinstallieren und
nur `opencv-contrib-python==5.0.0.93` installieren.

## Daten

Wir nutzen den Datensatz **UTKFace** (Zhang, Song, Qi, CVPR 2017). Er ist nur für
nicht-kommerzielle Forschungszwecke freigegeben und ist **nicht in diesem Repository
enthalten**.

Der Link auf der ursprünglichen Projektseite funktioniert nicht mehr. Wir nutzen deshalb
die Kopie auf Hugging Face: [py97/UTKFace-Cropped](https://huggingface.co/datasets/py97/UTKFace-Cropped)
(zugeschnittene und ausgerichtete Gesichter).

1. Die Bilder als JPG-Dateien in einen Ordner außerhalb des Repositorys legen,
   z. B. `C:\data\utkface\UTKFace` oder `~/data/utkface/UTKFace`.
2. Den Ordner bei allen Skripten mit `--data-dir` angeben.

Das Alter steht im Dateinamen: `alter_geschlecht_ethnie_datum.jpg`. Von 23.708 Bildern haben
3 einen kaputten Namen und werden übersprungen. Die übrigen 23.705 werden mit festem Seed (42)
in Training, Validierung und Test aufgeteilt (70/15/15, also 16.593 / 3.555 / 3.557 Bilder).

## Nutzung

```bash
# Daten prüfen: zählt die Bilder, zeigt die Altersverteilung, schreibt split.csv in den Datenordner
python src/dataset.py --data-dir PFAD

# Training (Ergebnis: models/<modus>_best.pt, der Stand mit dem kleinsten Val-MAE)
python src/train.py --data-dir PFAD --mode regression --epochs 20
python src/train.py --data-dir PFAD --mode dex --epochs 20
# Unsere Einstellung für die Demo-Modelle (Modus: regression, dex oder coral)
python src/train.py --data-dir PFAD --mode dex --epochs 20 --augment webcam \
    --weight-decay 1e-4 --lr-schedule cosine --run-name webcam_wd
# Andere Architektur: --arch efficientnet_b0 (Standard: resnet50)
# Schnelltest der Pipeline mit 100 Bildern
python src/train.py --data-dir PFAD --mode dex --epochs 5 --overfit

# Auswertung (schreibt results.csv und results_groups.csv)
python src/evaluate.py --data-dir PFAD --mode dex --split val    # zum Vergleichen
python src/evaluate.py --data-dir PFAD --mode dex                # Testset, nur für die Endzahlen
# Wie in der Demo: Mittelwert aus Regression und DEX, optional mit gespiegeltem Bild (--flip)
python src/evaluate.py --data-dir PFAD --mode regression dex --run-name webcam_wd --split val
# Demo-Modell: ResNet-50 + EfficientNet-B0, eine Architektur pro Modus
python src/evaluate.py --data-dir PFAD --mode regression regression --arch resnet50 efficientnet_b0 \
    --run-name webcam_wd --split val

# Webcam-Test (nur Gesichtserkennung, beenden mit q)
python webcam_face_demo.py

# Live-Demo als Fenster (Modell wechseln: 1 bis 6, neu messen: Leertaste, Vollbild: F11, beenden: Esc)
python demo.py

# Live-Demo im Browser (auf manchen Rechnern ruckelt das Kamerabild hier)
python -m streamlit run app.py
```

Beide Demos brauchen die Checkpoints `models/regression_webcam_wd_best.pt` (ResNet-50) und
`models/efficientnet_b0_regression_webcam_wd_best.pt` (EfficientNet-B0, mit `--arch
efficientnet_b0`), beide trainiert mit `--mode regression --augment webcam --weight-decay 1e-4
--lr-schedule cosine --run-name webcam_wd`. Die Liste der Modelle steht in `CHOICES` in
`src/predict.py` (dort auch DEX, CORAL und Regression mit LDS). In `demo.py` wechselt man mit
den Tasten 1 bis 6 oder per Klick zwischen den Modellen, nach der Messung stehen die Schätzungen
aller Modelle als Punkte auf einem Zahlenstrahl nebeneinander. Modelle ohne Checkpoint in
`models/` fehlen in der Auswahl. `app.py` nutzt fest den ersten Eintrag.

Mitmach-Spiel in `demo.py`: Besucher tippen ihren Tipp und das echte Alter ein, die Demo
vergleicht beides mit der Schätzung des gewählten Modells und zählt den Spielstand. Jede Runde
wird in `spielstand.csv` gespeichert (nur Zahlen, keine Bilder, nicht im Repository) und beim
Start wieder eingelesen, so übersteht der Spielstand einen Neustart. Für einen neuen Tag die
Datei einfach löschen.

Die trainierten Checkpoints (ca. 90 MB für ResNet-50, 16 MB für EfficientNet-B0) liegen nicht
im Repository.

## Projektstruktur

```
face-age-estimation/
├── src/
│   ├── dataset.py        # UTKFace laden, fester Split, Vorverarbeitung
│   ├── model.py          # ResNet-50 / EfficientNet-B0 für Regression, DEX und CORAL
│   ├── train.py          # Training mit Val-MAE pro Epoche
│   ├── evaluate.py       # Auswertung nach Gruppen, Altersspanne, Rechenzeit
│   └── predict.py        # Altersschätzung für die Demos (Modell laden, Alter, Spanne)
├── tests/                # kleine Tests ohne Daten (unittest), laufen in der CI
├── .github/workflows/    # CI: prüft bei jedem Pull Request Code und Tests
├── demo.py               # Live-Demo als Fenster (Tkinter)
├── app.py                # Live-Demo im Browser (Streamlit)
├── .streamlit/           # Aussehen der Browser-Demo, nur auf localhost erreichbar
├── webcam_face_demo.py   # Webcam-Test mit Gesichtserkennung (OpenCV-Fenster)
├── models/               # Checkpoints und Gesichtsdetektor (nicht im Repository)
├── requirements.txt
├── LICENSE
└── README.md
```

## Ergebnisse

Folgen nach der Auswertung auf dem Testset: MAE je Lernmethode, Fehler nach Altersgruppe,
Geschlecht und Ethnie.

## Grenzen

Wird ergänzt. Geplant: Genauigkeit an den Altersrändern (sehr wenige Bilder über 90 Jahre),
Unterschiede zwischen Personengruppen, Unterschied zwischen UTKFace-Fotos und Webcam-Bildern,
Einfluss von Licht und Bildqualität.

## Datenschutz

In der Live-Demo werden Webcam-Bilder nur im Arbeitsspeicher verarbeitet und nicht
gespeichert. Die Fenster-Demo läuft ganz ohne Netzwerk, die Browser-Demo ist nur auf dem
eigenen Rechner erreichbar (`localhost`). Das Kamerabild geht also nicht ins Netzwerk.
Das Internet wird nur einmalig für den Download des Gesichtsdetektors gebraucht.

## Quellen

- R. Rothe, R. Timofte, L. Van Gool: *DEX: Deep EXpectation of apparent age from a single image*,
  ICCV Workshops 2015.
- K. He et al.: *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Z. Zhang, Y. Song, H. Qi: *Age Progression/Regression by Conditional Adversarial Autoencoder*,
  CVPR 2017 (UTKFace).
- J. Buolamwini, T. Gebru: *Gender Shades*, FAT* 2018.
- M. Tan, Q. Le: *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*,
  ICML 2019.
- W. Cao, V. Mirjalili, S. Raschka: *Rank consistent ordinal regression for neural networks
  with application to age estimation*, Pattern Recognition Letters 140, 2020.
  https://doi.org/10.1016/j.patrec.2020.11.008
- Code: https://github.com/Raschka-research-group/coral-cnn

Was aus fremden Quellen übernommen wurde, kennzeichnen wir im Code und im Mini-Paper.

## Hinweis zur Nutzung von KI-Werkzeugen

Bei der Erstellung von Texten (z. B. dieser README), bei der Strukturierung des Projekts und
beim Schreiben von Code haben wir Claude (Anthropic) als Hilfsmittel genutzt. Die Inhalte
haben wir selbst überprüft und angepasst.

## Lizenz

Der Code steht unter der MIT-Lizenz, siehe [LICENSE](LICENSE). Für Datensätze und
vortrainierte Fremdmodelle gelten deren eigene Lizenzen.
