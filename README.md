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
Webcam  ->  Gesichtserkennung  ->  Zuschnitt  ->  Modell             ->  Alter + Altersspanne
(OpenCV)      (MediaPipe)        (5 % Rand)     (ResNet-50 +           (Oberfläche)
                                                 EfficientNet-B0,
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
- **Demo:** Webcam-Live-Ansicht mit Alter und Altersspanne, als eigenes Fenster (Tkinter),
  dazu alle Modelle im Vergleich und das Mitmach-Spiel „Du gegen die KI“ mit Spielstand für den ganzen Tag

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

# Poster-Diagramme aus results_groups.csv (MAE und Fehler mit Vorzeichen nach Altersgruppe,
# Geschlecht und Ethnie, auch altersbereinigt), landen als PNG und PDF in figures/
python src/plot_groups.py --split test --models \
    regression_webcam_wd+efficientnet_b0_regression_webcam_wd regression_webcam_wd \
    efficientnet_b0_regression_webcam_wd dex_webcam_wd coral_webcam_wd

# Webcam-Test (nur Gesichtserkennung, beenden mit q)
python webcam_face_demo.py

# Live-Demo als Fenster (Modell wechseln: 1 bis 6, neu messen: Leertaste, Live an/aus: L,
# Vollbild: F11, beenden: Esc)
python demo.py
```

Die Demo braucht die Checkpoints `models/regression_webcam_wd_best.pt` (ResNet-50) und
`models/efficientnet_b0_regression_webcam_wd_best.pt` (EfficientNet-B0, mit `--arch
efficientnet_b0`), beide trainiert mit `--mode regression --augment webcam --weight-decay 1e-4
--lr-schedule cosine --run-name webcam_wd`. Die Liste der Modelle steht in `CHOICES` in
`src/predict.py` (dort auch DEX, CORAL und Regression mit LDS). In `demo.py` wechselt man mit
den Tasten 1 bis 6 oder per Klick zwischen den Modellen, nach der Messung stehen die Schätzungen
aller Modelle als Punkte auf einem Zahlenstrahl nebeneinander. Modelle ohne Checkpoint in
`models/` fehlen in der Auswahl.

Normal misst die Demo 3 Sekunden lang, danach steht der Median aller Schätzungen als festes
Alter. Mit dem Umschalter „Messung | Live“ (oder Taste L) zeigt sie stattdessen laufend den
Median der letzten 3 Schätzungen, das Alter reagiert dann sofort, schwankt aber mehr.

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
│   ├── predict.py        # Altersschätzung für die Demo (Modell laden, Alter, Spanne)
│   └── plot_groups.py    # Poster-Diagramme aus results_groups.csv
├── docs/decisions.md     # Entscheidungs-Log: was wir entschieden haben und warum
├── research_notes/       # Recherche zu weiteren Altersdatensätzen (Notizen)
├── reports/              # Recherche zu weiteren Altersdatensätzen (Bericht)
├── tests/                # kleine Tests ohne Daten (unittest), laufen in der CI
├── .github/workflows/    # CI: prüft bei jedem Pull Request Code und Tests
├── demo.py               # Live-Demo als Fenster (Tkinter)
├── webcam_face_demo.py   # Webcam-Test mit Gesichtserkennung (OpenCV-Fenster)
├── models/               # Checkpoints und Gesichtsdetektor (nicht im Repository)
├── requirements.txt
├── LICENSE
└── README.md
```

## Ergebnisse

Auf dem Testset (3.557 Bilder, vorher nie zum Vergleichen benutzt), alle Modelle mit der
Einstellung `--augment webcam --weight-decay 1e-4 --lr-schedule cosine`, ausgewertet mit
`src/evaluate.py` am 11.12.2026. Zeit pro Bild auf der CPU eines MacBook (Apple M3 Pro),
ein Bild nach dem anderen.

| Modell | MAE (Jahre) | ab 10 Jahren daneben | Spanne trifft | Parameter | ms pro Bild |
|---|---|---|---|---|---|
| **ResNet-50 + EfficientNet-B0 (Demo)** | **4,43** | **10,3 %** | **70,5 %** | 27,5 Mio. | 140 |
| EfficientNet-B0, Regression | 4,63 | 11,8 % | 69,2 % | 4,0 Mio. | 117 |
| ResNet-50, Regression | 4,64 | 11,8 % | 68,7 % | 23,5 Mio. | 21 |
| ResNet-50, Regression mit LDS | 4,77 | 12,6 % | 67,9 % | 23,5 Mio. | 22 |
| ResNet-50, DEX | 4,80 | 12,9 % | 67,4 % | 23,7 Mio. | 22 |
| ResNet-50, CORAL | 5,10 | 16,1 % | 63,2 % | 23,5 Mio. | 22 |

Zum Vergleich: immer das mittlere Alter (Median 29) zu schätzen, ergibt auf Val 14,86 Jahre.

Fehler nach Altersbereich (MAE / mittlerer Fehler, minus = zu jung geschätzt):

| Modell | 0-29 (1.789 Bilder) | 30-59 (1.369) | ab 60 (399) |
|---|---|---|---|
| ResNet-50 + EfficientNet-B0 (Demo) | 2,82 / +1,7 | 5,53 / -1,5 | 7,84 / -5,1 |
| EfficientNet-B0, Regression | 2,97 / +1,7 | 5,80 / -1,5 | 8,10 / -4,8 |
| ResNet-50, Regression | 2,96 / +1,7 | 5,78 / -1,5 | 8,30 / -5,4 |
| ResNet-50, Regression mit LDS | 3,16 / +1,4 | 6,04 / -1,2 | 7,66 / -4,2 |
| ResNet-50, DEX | 3,08 / +2,0 | 6,06 / -2,3 | 8,21 / -5,0 |
| ResNet-50, CORAL | 3,01 / +1,0 | 6,77 / -3,3 | 8,74 / -2,9 |

Was wir daraus lesen (in unseren Läufen, nur ein Lauf pro Modell):
- **Die Kombination aus ResNet-50 und EfficientNet-B0 ist am genauesten** (4,43 Jahre). Zwei
  verschiedene Netze machen verschiedene Fehler, im Mittel gleichen die sich teilweise aus.
- **ResNet-50 und EfficientNet-B0 sind gleich gut**, obwohl EfficientNet-B0 ungefähr sechsmal
  weniger Parameter hat. Schneller ist es aber nicht überall: auf dem MacBook rechnet es
  langsamer (117 statt 21 ms), auf unserem Windows-Laptop doppelt so schnell (23 statt 47 ms).
  Wie schnell ein Modell ist, hängt also von der Hardware ab, nicht nur von der Parameterzahl.
- **DEX und CORAL sind schwächer als die direkte Regression.**
- **Alle Modelle schätzen Ältere zu jung** (ab 60 im Schnitt 3 bis 5 Jahre) und Jüngere etwas
  zu alt. Sie ziehen zur Mitte, weil im Datensatz sehr viele 20- bis 29-Jährige sind. LDS und
  CORAL schwächen das ab 60 ab, dafür werden andere Altersbereiche schlechter.
- **Geschlecht:** Frauen werden genauer geschätzt (Demo-Modell 4,21 statt 4,62 Jahre). Mit
  Altersbereinigung sind beide fast gleich (4,52 und 4,44), der Unterschied kommt also vor
  allem daher, dass im Datensatz mehr junge Frauen sind.
- **Ethnie:** Altersbereinigt (Demo-Modell) Asian 3,85, White 4,32, Indian 4,68, Black 5,40.
  Auf den Validierungsdaten lagen White, Indian und Black noch fast gleich (4,69 / 4,76 /
  4,82). Die Reihenfolge ist zwischen Val und Test also nicht stabil, für eine klare Aussage
  sind die Gruppen zu klein. Die Gruppe Others hat zu wenige Ältere für die Bereinigung.

Die Diagramme dazu erzeugt `src/plot_groups.py` (siehe Nutzung).

Warum wir was so gemacht haben (auch was wir verworfen haben), steht im
[Entscheidungs-Log](docs/decisions.md).

## Grenzen

- Nur ein Trainingslauf pro Modell (ohne mehrere Seeds), kleine Unterschiede zwischen den
  Modellen können Zufall sein.
- Die Altersangaben in UTKFace sind selbst nur geschätzt, nicht amtlich.
- Die Altersverteilung ist schief: sehr viele 20- bis 29-Jährige, sehr wenige über 90. Darum
  schätzen alle Modelle Ältere zu jung.
- Webcam-Bilder sind schwerer als die Fotos aus UTKFace (Licht, Unschärfe, Ausschnitt).
- Die Ethnie-Kategorien sind grob und vom Datensatz vorgegeben, manche Gruppen sind klein.
  Ergebnisse nach Ethnie sind deshalb nur ein grober Hinweis.

## Datenschutz

In der Live-Demo werden Webcam-Bilder nur im Arbeitsspeicher verarbeitet und nicht
gespeichert. Die Demo läuft ganz ohne Netzwerk, das Kamerabild geht also nicht ins Netzwerk.
Das Internet wird nur einmalig für den Download des Gesichtsdetektors gebraucht.
Das Mitmach-Spiel speichert in `spielstand.csv` pro Runde nur Uhrzeit, Tipp, echtes Alter,
Schätzung, gewähltes Modell und Gewinner, keine Bilder und keine Namen. Die Datei bleibt auf dem Demo-Rechner und liegt nicht im
Repository.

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
- Y. Yang, K. Zha, Y. Chen, H. Wang, D. Katabi: *Delving into Deep Imbalanced Regression*,
  ICML 2021 (LDS). Code: https://github.com/YyzHarry/imbalanced-regression

Was aus fremden Quellen übernommen wurde, kennzeichnen wir im Code und im Mini-Paper.

## Hinweis zur Nutzung von KI-Werkzeugen

Wir haben Claude (Anthropic) und Claude Code als Hilfsmittel genutzt: für Texte (README,
Projektnotizen), bei Recherche und Auswertungsideen sowie beim Schreiben, Prüfen und
Korrigieren von Code. Welche Experimente wir machen, mit welchen Einstellungen, und wie wir
die Ergebnisse deuten, haben wir selbst entschieden. Den Code haben wir selbst ausgeführt,
getestet und gehen ihn Zeile für Zeile durch, damit wir ihn erklären können.

## Lizenz

Der Code steht unter der MIT-Lizenz, siehe [LICENSE](LICENSE). Für Datensätze und
vortrainierte Fremdmodelle gelten deren eigene Lizenzen.
