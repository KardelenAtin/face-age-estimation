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
Altersspanne, die zeigt, wie sicher sich das Modell ist.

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
(OpenCV)      (MediaPipe)                       (PyTorch / ONNX)      (Oberfläche)
```

- **Daten:** UTKFace (siehe Abschnitt Daten)
- **Modelle:** vortrainiertes ResNet als Baseline, Vergleich mit [Vision Transformer / EfficientNet]
- **Lernmethoden:** Regression und Klassifikation mit Erwartungswert (DEX)
- **Auswertung:** mittlerer absoluter Fehler (MAE), aufgeschlüsselt nach Alter und Geschlecht
- **Demo:** Webcam-Live-Ansicht, [Mitmach-Spiel „Schlag die KI“], Grad-CAM-Heatmap

## Voraussetzungen

- Python 3.11 (damit getestet)
- Eine Webcam für die Live-Demo
- Beim ersten Start der Webcam-Demo Internet (einmaliger Modell-Download, siehe Nutzung)
- Für das Training empfohlen: GPU (z. B. Google Colab mit NVIDIA-GPU)
- Abhängigkeiten stehen in `requirements.txt`

Wichtigste Pakete (geplant): `torch`, `torchvision`, `onnxruntime`, `opencv-python`,
`mediapipe`, `streamlit`, `numpy`, `pandas`.

## Installation

```bash
git clone https://github.com/KardelenAtin/face-age-estimation.git
cd face-age-estimation

# Variante A: venv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Variante B: Conda
conda create -n age-estimation python=3.11
conda activate age-estimation

pip install -r requirements.txt
```

Hinweis: `opencv-python` und das von `mediapipe` mitinstallierte `opencv-contrib-python`
enthalten beide das Modul `cv2`. Falls `import cv2` Probleme macht, beide deinstallieren und
nur `opencv-contrib-python==5.0.0.93` installieren.

## Daten

Wir nutzen den Datensatz **UTKFace**. Er ist nur für nicht-kommerzielle Forschungszwecke
freigegeben und ist **nicht in diesem Repository enthalten**.

1. Datensatz von der offiziellen Projektseite herunterladen [Link ergänzen].
2. Bilder in den Ordner `data/utkface/` legen.

## Nutzung

```bash
# Webcam-Test (Gesichtserkennung, beenden mit q)
# Beim ersten Start wird das Modell nach models/ heruntergeladen.
python webcam_face_demo.py

# Training  [Skript und Parameter werden ergänzt]
python src/train.py --model resnet --method dex

# Auswertung
python src/evaluate.py --checkpoint [pfad]

# Live-Demo
streamlit run app/demo.py
```

Ein vortrainiertes Modell gibt es unter [Link zu Release / Download ergänzen].

## Projektstruktur (geplant)

```
face-age-estimation/
├── app/            # Live-Demo (Oberfläche)
├── src/            # Training, Auswertung, Modelle
├── notebooks/      # Experimente (z. B. für Google Colab)
├── data/           # Daten (nicht im Repository)
├── models/         # Checkpoints, ONNX-Exporte, Gesichtsdetektor (.tflite, wird geladen)
├── webcam_face_demo.py   # Webcam-Test mit Gesichtserkennung
├── requirements.txt
├── LICENSE
└── README.md
```

## Ergebnisse

[Wird nach der Auswertung ergänzt: MAE je Modell und Lernmethode, Fehler nach Altersgruppe.]

## Grenzen

[Wird ergänzt. Geplant: Genauigkeit an den Altersrändern, Unterschiede zwischen
Personengruppen, Einfluss von Licht und Bildqualität.]

## Datenschutz

In der Live-Demo werden Webcam-Bilder nur im Arbeitsspeicher verarbeitet und nicht
gespeichert. Das Internet wird nur einmalig für den Download des Gesichtsdetektor-Modells
gebraucht; Bilder werden nirgendwohin gesendet.

## Quellen und Startpunkt

Startpunkt unserer Entwicklung ist die Arbeit zu CORAL und der zugehörige öffentliche Code:

- W. Cao, V. Mirjalili, S. Raschka: *Rank consistent ordinal regression for neural networks
  with application to age estimation*, Pattern Recognition Letters 140, 2020.
  https://doi.org/10.1016/j.patrec.2020.11.008
- Code: https://github.com/Raschka-research-group/coral-cnn

Weitere Quellen:

- R. Rothe, R. Timofte, L. Van Gool: *DEX: Deep EXpectation of apparent age from a single image*, 2015.
- Z. Zhang, Y. Song, H. Qi: *Age Progression/Regression by Conditional Adversarial Autoencoder*, CVPR 2017 (UTKFace).
- J. Buolamwini, T. Gebru: *Gender Shades*, 2018.
- K. He et al.: *Deep Residual Learning for Image Recognition*, CVPR 2016.

Was aus fremden Quellen übernommen wurde, kennzeichnen wir im Code und im Mini-Paper.

## Hinweis zur Nutzung von KI-Werkzeugen

Bei der Erstellung von Texten (z. B. dieser README) und bei der Strukturierung des Projekts
haben wir Claude (Anthropic) als Hilfsmittel genutzt. Die Inhalte haben wir selbst
überprüft und angepasst.

## Lizenz

Der Code steht unter der MIT-Lizenz, siehe [LICENSE](LICENSE). Für Datensätze und
vortrainierte Fremdmodelle gelten deren eigene Lizenzen.
