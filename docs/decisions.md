# Entscheidungen

Was wir im Projekt entschieden haben, warum, und was dabei herauskam. Alle MAE-Werte hier sind
auf den Validierungsdaten (3.555 Bilder), die Endzahlen auf dem Testset stehen im README.
Wir haben pro Modell nur einen Trainingslauf, kleine Unterschiede können also Zufall sein.

## Daten

### Datensatz und fester Split
- **Entscheidung:** UTKFace aus der Hugging-Face-Kopie
  [py97/UTKFace-Cropped](https://huggingface.co/datasets/py97/UTKFace-Cropped), fester Split
  70/15/15 mit Seed 42 (16.593 / 3.555 / 3.557 Bilder).
- **Warum:** Der Link auf der ursprünglichen Projektseite funktioniert nicht mehr. Mit festem
  Split sind alle Modelle auf denselben Bildern vergleichbar.
- **Ergebnis:** 23.705 gültige Bilder, 3 Dateien mit kaputtem Namen werden übersprungen. Die
  Altersverteilung ist schief: sehr viele 20- bis 29-Jährige, sehr wenige über 90. Modelle
  vergleichen wir nur auf Val, das Testset nutzen wir einmal für die Endzahlen.

## Training

### Lernmethoden und Trainingseinstellungen
- **Entscheidung:** ResNet-50 mit ImageNet-Gewichten (Transfer Learning), zwei Lernmethoden:
  Regression (1 Ausgang, L1-Loss) und DEX (101 Altersklassen, Cross-Entropy, Alter als
  Erwartungswert). Bei DEX wird das Alter für die Klassen auf 0 bis 100 begrenzt (UTKFace geht
  bis 116), der MAE wird aber immer mit dem echten Alter gerechnet. Für alle Läufe gleich:
  20 Epochen, Batch-Größe 32, Lernrate 1e-4, Seed 42.
- **Warum:** Regression gegen Klassifikation mit Erwartungswert ist der Kern unserer
  Forschungsfrage. Gleiche Einstellungen machen den Vergleich fair.
- **Ergebnis:** Regression 4,94 Jahre, DEX 5,12 (ab Epoche 10 Überanpassung). Zum Vergleich:
  immer den Median 29 schätzen ergibt 14,86.

### Training gegen Überanpassung (22.11.)
- **Entscheidung:** Augmentation, die wie Webcam-Bilder aussieht (Unschärfe, Licht, leichte
  Drehung, anderer Ausschnitt), Weight Decay 1e-4 (AdamW) und eine Lernrate, die wie eine
  Kosinuskurve sinkt. Ab da für alle Läufe.
- **Warum:** DEX lernte die Trainingsbilder auswendig, und die Demo bekommt Webcam-Bilder statt
  sauberer Fotos.
- **Ergebnis:** Regression 4,94 → 4,71, DEX 5,12 → 4,95. DEX lernt trotzdem weiter stark
  auswendig.

### EfficientNet-B0 als zweite Architektur (25.11.)
- **Entscheidung:** Zusätzlich das kleine EfficientNet-B0 mit Regression trainieren.
- **Warum:** Die Forschungsfrage fragt nach begrenzter Rechenleistung.
- **Ergebnis:** Val-MAE 4,72, also praktisch gleich wie ResNet-50 (4,71), bei 4,0 statt
  23,5 Mio. Parametern. Ob es auch schneller ist, hängt von der Hardware ab: auf einem Laptop
  23 statt 47 ms pro Bild, auf der Server-CPU kaum Unterschied.

### CORAL mit angepassten Start-Biases (23. bis 26.11.)
- **Entscheidung:** Dritte Lernmethode CORAL (Cao et al. 2020): 100 Ja/Nein-Fragen „älter als
  k?“ mit gemeinsamen Gewichten. Die Start-Biases setzen wir aus der Altersverteilung der
  Trainingsdaten (Logit des Anteils „älter als k“).
- **Warum:** Der erste Lauf mit den Startwerten aus der Vorlage scheiterte (Val-MAE ca. 13):
  die 100 Schwellen lagen zu eng und bewegten sich mit Lernrate 1e-4 kaum.
- **Ergebnis:** Mit dem Fix 5,07. Insgesamt schwächer als Regression und DEX, schätzt aber
  Menschen ab 60 am wenigsten zu jung (im Schnitt 3,0 statt 5,5 Jahre bei Regression), dafür
  die 30- bis 59-Jährigen deutlich zu jung.

### Spiegeln beim Schätzen (26./27.11.)
- **Entscheidung:** Getestet, in der Demo nicht genutzt.
- **Warum:** Billig, ohne Training: Bild und gespiegeltes Bild schätzen und mitteln.
- **Ergebnis:** Regression 4,71 → 4,62, so viel wie ein zweites Modell, aber doppelte
  Rechenzeit. Bei der Kombination ResNet + EfficientNet bringt es nur noch 0,04.

### LDS gegen die Unterschätzung Älterer (27.11.)
- **Entscheidung:** Label Distribution Smoothing (Yang et al. 2021) getestet: Bilder seltener
  Alter zählen im Loss mehr. In der Demo nur als Auswahl, nicht als Standard.
- **Warum:** Alle Modelle schätzen Ältere zu jung, weil im Datensatz wenige Ältere sind.
- **Ergebnis:** Ein Tausch. Gesamt 4,89 statt 4,71, ab 60 besser (8,03 → 7,43, zu jung um 4,0
  statt 5,5 Jahre), unter 30 schlechter (3,15 → 3,44). Die meisten Besucher der Demo sind
  20 bis 30, darum bleibt das Modell ohne LDS der Standard.

### Gestrichen
- **Zusätzliche Trainingsdaten aus LAGENDA (29.11.):** LDS zeigt schon, dass mehr Gewicht auf
  Ältere vor allem einen Tausch bringt, für die Demo (meist 20 bis 30) bringt es wenig.
  Dazu 47 GB Download und 1 bis 2 Tage Arbeit. Kommt ins Paper unter Ausblick.
- **ONNX-Export (25.11.):** Die Demo läuft mit PyTorch flüssig (29,5 Bilder/s), weil das Modell
  in einem eigenen Thread rechnet und nach der Messphase pausiert.
- **Grad-CAM (17.11.):** Ausprobiert, die Heatmaps waren auf Webcam-Bildern nicht überzeugend.
- **Mehrere Seeds pro Modell:** Aus Zeitgründen nicht gemacht, darum formulieren wir
  Unterschiede vorsichtig.

## Demo

### Demo-Modell: ResNet-50 + EfficientNet-B0 (29.11.)
- **Entscheidung:** Die Demo nimmt den Mittelwert aus ResNet-50 und EfficientNet-B0, beide
  mit Regression.
- **Warum:** Zwei verschiedene Architekturen machen verschiedene Fehler, beim Mitteln gleichen
  die sich teilweise aus.
- **Ergebnis:** Val-MAE 4,52 (vorher Regression + DEX: 4,62), Spanne trifft in 70 % der
  Fälle, auf dem Demo-Laptop ca. 80 statt 110 ms pro Schätzung. Das Modell nach dem
  geschätzten Alter zu wählen (z. B. CORAL für 20 bis 29) bringt nichts (4,55), weil das
  geschätzte Alter dafür zu ungenau ist.

### Altersspanne (18.11.)
- **Entscheidung:** Die Spanne wächst mit dem geschätzten Alter, von Hand festgelegt: 5 Jahre
  bei Kindern, ca. 8 bei 20-Jährigen, bis 15 bei Älteren, linear dazwischen. Demo und
  Auswertung rechnen gleich.
- **Warum:** Das Modell ist bei Älteren ungenauer.
- **Ergebnis:** Trifft auf Val in ca. 70 % der Fälle. Verworfen: eine Spanne, die pro Gruppe
  80 % trifft (85 % Treffer, aber 13 Jahre breit bei 20-Jährigen, wirkte zu ungenau), und eine
  feste Spanne von 5 Jahren (nur 46 % Treffer).

### Zuschnitt mit 5 % Rand
- **Entscheidung:** Das Gesicht wird mit 5 % Rand um die MediaPipe-Box ausgeschnitten.
- **Warum:** Die UTKFace-Bilder haben etwa so viel Rand. Mehr Rand macht die Schätzung
  deutlich schlechter (an 200 Val-Bildern: 20 % Rand MAE 8,19 statt 5,77).
- **Ergebnis:** Über den Weg der Demo MAE 5,72, direkt auf den UTKFace-Bildern 5,06. Webcam-
  Bilder bleiben schwerer als die Fotos aus dem Datensatz.

### Messphase und Live-Modus (25.11., geändert am 27.12.)
- **Entscheidung:** Die Demo misst 3 Sekunden lang, danach steht der Median aller Schätzungen
  als festes Alter, bis das Gesicht länger als 1 Sekunde weg ist. Leertaste misst neu. Mit dem
  Umschalter „Messung | Live“ (Taste L) zeigt sie stattdessen laufend den Median der letzten
  3 Schätzungen.
- **Warum:** Ohne Messphase sprang die Zahl ständig, das wirkte unzuverlässig. Anfangs wurde
  5 Sekunden gemessen, das war dem Prof zu lang, er wollte Echtzeit. Der Live-Modus zeigt am
  Stand auch, warum wir messen.
- **Ergebnis:** Mit 0,1 statt 0,3 s Pause zwischen den Schätzungen kommen in 3 Sekunden 6 bis 7
  Schätzungen zusammen (vorher in 5 Sekunden ca. 8 bis 9). Das Kamerabild bleibt bei 30
  Bildern/s, auch im Live-Modus (Demo-Laptop, Fake-Kamera). Das Spiel geht nur mit fester
  Messung.

### Tkinter statt Streamlit (Nov., app.py gelöscht am 11.12.)
- **Entscheidung:** Nur noch die Fenster-Demo (Tkinter), die Browser-Demo (Streamlit) ist
  gelöscht.
- **Warum:** Im Browser ruckelte das Kamerabild auf dem Demo-Laptop. Gemessen pro Bild:
  Gesichtserkennung 3 ms, Modell 54 ms, die Bremse war die Übertragung an den Browser. Mit nur
  einer Oberfläche gibt es weniger Code und alles Neue (Modellwechsel, Spiel) an einer Stelle.

### Modellwechsel und alle Schätzungen nebeneinander (8.12.)
- **Entscheidung:** Alle Modelle messen gleichzeitig, danach stehen ihre Schätzungen auf einem
  Zahlenstrahl nebeneinander. Mit den Tasten 1 bis 6 wechselt man das große Ergebnis.
- **Warum:** Besucher sollen sehen, dass verschiedene Modelle verschieden schätzen, passend
  zur Gruppenanalyse.
- **Ergebnis:** Läuft flüssig, auf dem Demo-Laptop ca. 320 ms für alle Modelle zusammen.

### Mitmach-Spiel „Du gegen die KI“ (8.12.)
- **Entscheidung:** Besucher tippen ihren Tipp und ihr echtes Alter ein, die Demo vergleicht
  mit dem gewählten Modell und zählt den Spielstand für den ganzen Tag.
- **Warum:** Macht den Stand interaktiv und zeigt, dass auch Menschen beim Schätzen danebenliegen.
- **Datenschutz:** In `spielstand.csv` stehen pro Runde nur Uhrzeit, Tipp, echtes Alter,
  Schätzung, Modell und Gewinner, keine Bilder und keine Namen. Die Datei bleibt auf dem Laptop.

## Auswertung

### Gruppenanalyse mit Altersbereinigung (2. bis 7.12.)
- **Entscheidung:** Fehler nicht nur gesamt, sondern nach Altersgruppe, Geschlecht und Ethnie,
  dazu der Fehler mit Vorzeichen (zu jung oder zu alt). Geschlecht und Ethnie zusätzlich
  altersbereinigt: erst pro Altersbereich (0-29, 30-59, 60+) rechnen, dann mit der
  Altersverteilung aller Bilder gewichten. Gruppen mit weniger als 10 Bildern in einem Bereich
  fallen bei der Bereinigung weg.
- **Warum:** Die Gruppen sind verschieden alt (z. B. viele Kleinkinder bei Asian), und Kinder
  sind leichter zu schätzen. Ohne Bereinigung würde man Altersunterschiede für
  Gruppenunterschiede halten.
- **Ergebnis (Val, ResNet + EfficientNet):** Frauen wirken genauer (4,12 statt 4,88), bereinigt
  ist der Abstand klein (4,48 statt 4,69), er kam also vor allem von den vielen jungen Frauen im
  Datensatz. Bei der Ethnie liegen White, Indian und Black bereinigt fast gleich (4,69 / 4,76 /
  4,82), Asian bleibt niedriger (3,81), Others hat zu wenige Ältere. Kein Modell ist überall am
  besten, und alle schätzen Menschen ab 60 zu jung. Die Ethnie-Kategorien sind grob und vom
  Datensatz vorgegeben, die Gruppen teils klein.
