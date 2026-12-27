# Projekt: KI-gestützte Altersvorhersage aus Gesichtsbildern

Uni-Projekt im Kurs "Advances in Intelligent Systems" (HSD, WiSe 26/27), Autorinnen:
Kardelen Atin und Vipusiny Vijayakumar. Das Projekt wird benotet. Wir müssen jede Zeile
Code erklären können (KI-Con am 11.01.2027, Poster, 4-seitiges Mini-Paper).

## Ziel
Webcam -> Gesichtserkennung (MediaPipe) -> Zuschnitt -> Modell -> geschätztes Alter
+ Altersspanne. Daten: UTKFace (Alter steht im Dateinamen: alter_geschlecht_ethnie_datum.jpg).
Forschungsfrage: Welche Architektur und Lernmethode (Regression vs. DEX-Klassifikation
mit Erwartungswert) liefert bei begrenzter Rechenleistung den kleinsten MAE, und bei
welchen Gruppen (Alter, Geschlecht) ist der Fehler am größten?

## Plan
1. Dataset laden, fester Split (Seed), Augmentation
2. Baseline: vortrainiertes ResNet-50, Transfer Learning
3. Vergleich: Regression (L1) vs. DEX (101 Klassen, Cross-Entropy, Erwartungswert)
4. Auswertung: MAE gesamt und nach Altersgruppe/Geschlecht, Altersspanne prüfen
5. Danach: ONNX-Export, Demo-Oberfläche (Streamlit), optional Grad-CAM
Optional und nicht Pflicht: ViT/EfficientNet, CORAL.

## Stand und nächste Schritte
Checkliste (nach jedem abgeschlossenen Schritt aktualisieren und mit committen):
- [x] Webcam-Test mit MediaPipe (webcam_face_demo.py)
- [x] src/dataset.py (UTKFace laden, fester Split 70/15/15 mit Seed 42, Augmentation, Normalisierung)
- [x] src/model.py: ResNet-50 (ImageNet-Gewichte), Regression (1 Ausgang, L1) und DEX
  (101 Ausgänge, Cross-Entropy, Erwartungswert)
- [x] src/train.py: Parameter --data-dir, --mode, --epochs, --batch-size, fester Seed,
  Val-MAE pro Epoche, bester Checkpoint, Overfit-Test auf ca. 100 Bildern
  (Overfit-Test auf dem Mac und bei Kardelen auf der CPU für beide Modi gelaufen, Loss sinkt)
- [x] Server vorbereitet (GPU RTX 4070 Ti SUPER, torch mit CUDA, UTKFace unter
  ~/data/utkface/UTKFace, Overfit-Test auf dem Server gelaufen)
- [x] Training auf dem Server, beide Modi (Vipusiny)
- [x] src/evaluate.py (Vipusiny): MAE gesamt und nach Altersgruppe, Geschlecht und Ethnie,
  Altersspanne mit Trefferquote (Testlauf auf Val funktioniert, Testzahlen noch offen).
  Seit 26.11.: Altersspanne wie in der Demo (age_range aus src/predict.py), Kombination
  mehrerer Modelle (--mode regression dex), --run-name, --flip (Spiegeln), --arch; results.csv
  mit Spalten Architektur, Modus, Run, Spiegeln, Trefferquote und Breite der Spanne.
- ONNX-Export (src/export_onnx.py): gestrichen am 25.11. Die Demo läuft mit PyTorch flüssig
  (29,5 Bilder/s, Modell im eigenen Thread, nach der Messphase rechnet es nicht mehr).
  onnxruntime ist seit 27.12. nicht mehr in requirements.txt (PR #46, zusammen mit pandas,
  scikit-learn und tqdm, die auch nirgends importiert wurden, CI war grün).
- [x] Demo mit Webcam, Alter (nach Messphase fest) und Altersspanne, fertig für die KI-CON.
  Messphase seit 25.11. auf main (PR #26), seit 27.12. 3 s statt 5 s und dazu ein Live-Modus
  (PR #45, Feedback vom Prof: 5 s bis zum Alter zu lang, er wollte Echtzeit). PR #45 hat auch
  Vipusinys tests/test_basics.py geändert (Messphasen-Test unabhängig von MEASURE_SECONDS,
  2 Tests für LiveEstimate), ihr Bescheid geben. Stand siehe "Demo" unten. src/predict.py und
  demo.py (seit 8.12. wieder) bei Kardelen (siehe Aufteilung). app.py gelöscht am 11.12.
  Aufgeräumt am 27.12.: alle gemergten Branches gelöscht, auf GitHub gibt es nur noch main.
- [x] Neues Aussehen von demo.py (Kardelen, 8.12., PR #40, von Vipusiny geprüft und gemergt):
  nach der Skizze https://claude.ai/artifact/HHm67gCdDooDt3vJDaz84E (privat,
  Kardelen teilt sie). Kamera links mit dem Spiel darunter, rechts Ergebnis und
  Modell-Übersicht: pro Modell ein Punkt auf einem Zahlenstrahl, gleiche Farben wie in
  plot_groups.py, gestrichelte Linie beim echten Alter. Modell wechseln mit Tasten oder Klick.
  Vipusinys Modellwechsel und die Messphase sind unverändert übernommen. Pixelmaße wachsen mit
  der Bildschirmauflösung mit (auf Kardelens Laptop mit 150 % getestet). Mit Fake-Kamera und
  echter Webcam getestet, läuft flüssig.
- [x] Modellwechsel in demo.py (Vipusiny, selbst geschrieben, PR #39, 8.12.): lädt alle Einträge
  aus CHOICES mit Checkpoint (available_choices), eine Messphase (Measurement) pro Modell, alle
  gleichzeitig mit estimate_each. Tasten 1 bis 6 wechseln das große Ergebnis ohne neues Messen,
  zweite Karte "Alle Modelle" zeigt alle Schätzungen nebeneinander, dazu describe() und die
  Rechenzeit aller Modelle zusammen. Auf Vipusinys Mac mit Webcam getestet, läuft flüssig.
  Auf Kardelens Laptop getestet (8.12.): läuft flüssig, 5 Einträge (ohne LDS, 4 Netze),
  Rechenzeit für alle zusammen ca. 320 ms, also ca. 8 Schätzungen in der Messphase. Beispiel
  Kardelen (21): Kombi 15, ResNet 16, EfficientNet 14, DEX 19, CORAL 21. Passt dazu, dass CORAL
  auf Val bei 20-29 am besten ist, ist aber nur eine Person. Die Kombi lag 6 Jahre zu niedrig,
  wahrscheinlich Licht und Webcam, auf der KI-CON auf gutes Licht von vorne achten.
- [x] Mitmach-Spiel (Besucher schätzen das Alter, dann Vergleich mit der KI). Entschieden (8.12.):
  wir machen es, in demo.py (Kardelen, PR #40, seit 8.12. auf main). Besucher tippen
  ihren Tipp und das echte Alter ein, die Demo vergleicht mit dem gewählten Modell, vergibt den
  Punkt und zählt den Spielstand für den ganzen Tag ("KI 12 : 9 Besucher") und welches Modell
  am häufigsten am nächsten dran war. Jede Runde wird in spielstand.csv gespeichert (nur Zahlen,
  keine Bilder, steht in der .gitignore) und beim Start wieder eingelesen. Vor der KI-CON die
  Testrunden aus spielstand.csv löschen. Nach der KI-CON: Ergebnisse vom Stand evtl. fürs Paper
  (wenige, nicht repräsentative Personen, Alter selbst angegeben).
- [x] README (Kardelen), bei Änderungen aktuell halten
- [x] CI (Vipusiny, 21.11., fertig 23.11., .github/workflows/ci.yml): GitHub Actions, läuft bei jedem Pull Request. Prüft, dass alle
  .py-Dateien ohne Fehler laden (python -m compileall), und kleine Tests ohne Daten mit
  unittest aus der Standardbibliothek (kein neues Paket), z. B. parse_name, fester Split mit
  Seed 42, make_transform (basic und webcam), age_range, später die Messphase (Measurement).
  torch als CPU-Version installieren. Training, Auswertung und Webcam gehen in der CI nicht,
  weil Daten und Checkpoints nicht im Repo liegen. Tests in tests/test_basics.py.
  Seit 25.11. auch Tests für die Messphase (Measurement, Zeit von Hand übergeben), CORAL und
  alle Architekturen mit allen Lernmethoden (30 Tests seit PR #45, auch LDS, group_stats,
  age_adjusted und LiveEstimate, lokal ca. 3 s).
- Grad-CAM (Kardelen): am 17.11. ausprobiert (Skript und Schalter in demo.py) und bewusst
  weggelassen, die Heatmap war auf Webcam-Bildern nicht überzeugend. Nicht wieder einbauen,
  außer wir entscheiden das gemeinsam neu.
- [ ] Prototyp und Poster (A1) vorstellen und Poster digital einreichen (Termine siehe unten)
  Stand 27.12.: Prototyp am 21.12. vorgestellt. Poster schon auf Moodle eingereicht, wegen
  der kürzeren Messphase wieder zurückgezogen. Im Poster steht jetzt "Alter – mit Spanne,
  nach 3 s" (27.12.). Neu als PDF exportieren und bis 31.12., 23:59 Uhr wieder hochladen.
  Poster-Ideen (Kardelen, 9.12., aus Fotos von 4 Postern des letzten Semesters im ZDD, die
  Fotos liegen bei Kardelen im OneDrive, nicht im Repo): alle im Querformat (die Rahmen an der
  Wand sind quer), meist 3 Spalten mit Karten, oben ein farbiger Balken mit Titel, Namen, Kurs,
  HSD- und ZDD-Logo und QR-Code, unten die Referenzen. Vorschlag zum Übernehmen: Pipeline als
  Bildstreifen mit Pfeilen (Webcam -> Gesicht -> Ausschnitt -> Modell -> Alter + Spanne),
  Screenshot der Demo mit kurzen Erklärungen daneben (Messphase, Spanne, Modelle auf dem
  Zahlenstrahl, Spielstand), nummerierte Schritte (01, 02, 03), Demo-Modell im Diagramm
  hervorgehoben und die anderen blasser, Abbildungen nummeriert. Vermeiden: viel Fließtext,
  kleine Schrift, Screenshots mit dunklem Hintergrund (z. B. TensorBoard, gedruckt kaum
  lesbar). Für Bilder von Gesichtern unsere eigenen nehmen.
  Vorschlag Kardelen (9.12., mit Vipusiny absprechen): Querformat, HSD- und ZDD-Logo, QR-Code
  zum Repo. Das Repo ist öffentlich (Stand 11.12.), damit auch CLAUDE.md
  (mit allen Notizen, z. B. zur Aufteilung) und die ganze Git-Historie mit unseren
  Mailadressen. Geprüft am 9.12.: keine Passwörter, Tokens, Daten oder
  Checkpoints im Repo. Die URL bleibt gleich, den QR-Code kann man also schon vorher machen.
- [ ] Mini-Paper (4 Seiten) als Pull-Request (Termin siehe unten)

Termine:
- bis 22.12.2026: Prototyp und Poster vorstellen (in Präsenz im Praktikum), erledigt 21.12.
- bis 31.12.2026, 23:59 Uhr: Poster digital einreichen (Moodle), noch einmal hochladen (siehe
  Checkliste)
- 11.01.2027, 11 bis 14 Uhr: Poster Session im ZDD, Prüfungsleistung (Aufbau ab 9 Uhr)
- Ende Februar (Termin nach Vereinbarung): mündliche Prüfung zu den Inhalten der Vorlesung,
  Prüfungsleistung
- spätestens zur mündlichen Prüfung: Mini-Paper als Pull-Request
- Noch beim Prof klären: in welches Repository der Pull-Request soll und wie das Poster
  gedruckt wird.

Aufteilung (wir machen beide gleich viel, jede erklärt ihre Dateien Zeile für Zeile):
- Bisher: Kardelen webcam_face_demo.py und src/dataset.py, Vipusiny src/model.py und
  src/train.py.
- Kardelen: src/predict.py (Modelle der Demo, Altersspanne, Messphase), demo.py (seit 8.12.
  wieder: Aussehen und Mitmach-Spiel, Vipusinys Modellwechsel muss sie mit erklären können),
  src/plot_groups.py, README.
  Paper: Einleitung, Daten und Vorverarbeitung, Demo. Poster: Problem, Daten, Demo.
- Vipusiny: Training auf dem Server, src/evaluate.py (bleibt bei Vipusiny, Stand 19.11.).
  app.py (29.11. bis 11.12., dann gelöscht). demo.py hatte sie vom 29.11. bis 8.12. (Modellwechsel, PR #39), seit
  8.12. wieder bei Kardelen. Dafür gestaltet Vipusiny die Poster-Diagramme.
  Vorschlag Kardelen (11.12., mit Vipusiny absprechen): Vipusiny macht das Poster (Layout und
  Diagramme), Kardelen liefert ihre Texte (Problem, Daten, Demo) und den Screenshot der Demo.
  Änderungen ab jetzt macht Vipusiny: app.py löschen (erledigt 11.12.), den
  README anpassen, Änderungen an plot_groups.py. Tests für das Spiel und eine Checkliste für
  die KI-CON brauchen wir nicht (Kardelen, 11.12.). Einschätzung 8.12.: Kardelen hat bei Code und Demo mehr
  gemacht, Vipusiny hat dafür im Paper den größeren Teil (Methode, Ergebnisse, Diskussion,
  Fazit). Insgesamt ausgeglichen, wenn es beim Paper so bleibt.
  Paper: Methode (ResNet-50, Regression vs. DEX), Ergebnisse, Diskussion und Fazit.
  Poster: Methode, Ergebnisse, Fazit.
- Experimente und Trainingsläufe teilen wir gleich auf, siehe "Aufteilung dafür" im
  Experimentplan.
- Jede Datei hat eine Hauptverantwortliche. Änderungen an der Datei der anderen laufen
  über deren Branch oder Pull Request, nicht direkt.
- Jeden Pull Request prüft die andere, damit beide den Code in Grundzügen erklären können.
- Wie die Altersspanne berechnet wird (Demo und evaluate.py müssen gleich rechnen),
  entscheiden wir gemeinsam, bevor beide anfangen.
- Ziel: den Kern (Training, Auswertung, Demo) so schnell wie möglich fertig machen. Wenn
  dann noch Zeit bleibt, gemeinsam entscheiden: CORAL, EfficientNet, ViT oder ein zweiter
  Datensatz (nur als Test ohne neues Training).

Entscheidungen, die schon feststehen:
- Bei DEX wird das Alter für die Klassen auf 0 bis 100 begrenzt (UTKFace geht bis 116).
  Der MAE wird mit dem echten Alter berechnet.
- Daten: 23.705 gültige Bilder (3 Dateien mit kaputtem Namen werden übersprungen). Die
  Altersverteilung ist schief (viele 20-29, sehr wenige 100+), das ist für Auswertung und
  Paper wichtig.
- Der Datensatz kommt von einer Hugging-Face-Kopie (py97/UTKFace-Cropped), weil der
  Original-Link nicht mehr geht. Im README und im Paper erwähnen.
- Server: Wir arbeiten beide im selben Workspace. Dort gibt es die Umgebung `age-estimation`
  mit Python 3.11.18 und torch 2.15.0 (CUDA-Version), lokal Python 3.11 und torch 2.15.0
  (CPU). Daten liegen unter ~/data/utkface/UTKFace. Im Paper bei den Details angeben.
- Einstellungen für die vollen Trainingsläufe, für Regression und DEX gleich: 20 Epochen,
  Batch-Größe 32, Lernrate 1e-4, Seed 42. Eine Epoche dauert auf dem Server etwa 2 Minuten.
  Probelauf DEX mit 1 Epoche: Val-MAE 6,84 Jahre (nicht ins Paper, nur Pipeline-Test).
- Volle Läufe (Zwischenstand, Val-MAE, noch keine Zahlen fürs Paper): Regression 4,94 Jahre
  (Epoche 19), DEX 5,12 Jahre (vor Epoche 10, danach Überanpassung). Zum Vergleich: immer den
  Median 29 schätzen ergibt 14,86 Jahre. Checkpoints in models/, Verlauf in ~/logs/training_clean.log.

Demo (Stand 27.12.2026):
- Nur noch eine Oberfläche: demo.py (Tkinter-Fenster). Entschieden 11.12. (Vipusiny, Vorschlag
  Kardelen 29.11.): app.py (Streamlit im Browser) gelöscht, zusammen mit .streamlit/ und
  streamlit in requirements.txt. Grund: app.py hatte weder Modellwechsel noch Spiel und
  ruckelte auf Kardelens Laptop, so gibt es weniger Code zu erklären. Bleibt in der Git-Historie.
  demo.py lief am 8.12. mit Modellwechsel und allen 6 Modellen flüssig (Vipusinys Mac, MPS).
- demo.py nutzt src/predict.py: Modelle laden, estimate_age, age_range und alle Einstellungen
  (CHOICES, Zuschnitt, Messphase). Seit 29.11. (PR #36) nimmt die Demo den Mittelwert aus
  ResNet-50 und EfficientNet-B0, beide Regression, Checkpoints aus Schritt 3 und 4
  (models/regression_webcam_wd_best.pt und models/efficientnet_b0_regression_webcam_wd_best.pt):
  Val-MAE 4,52, ca. 80 statt 110 ms pro Schätzung auf Kardelens Laptop. Vorher Regression + DEX
  (4,62, seit 22.11.), mit den ersten Läufen 4,78. Alle wählbaren Modelle stehen in CHOICES,
  der erste ist der Standard. demo.py kann seit 8.12. wechseln (Tasten 1 bis 6).
  Gleiche Vorverarbeitung wie im Training (make_transform in src/dataset.py), Messphase (siehe
  unten), 0,1 s Pause zwischen zwei Schätzungen (MODEL_EVERY, bis 27.12. 0,3 s).
- demo.py rechnet die Modelle in einem eigenen Thread, damit das Kamerabild nicht stockt. Mit
  einer Fake-Kamera (30 Bilder/s) gemessen: 29,5 Bilder/s, längste Pause 49 ms, auch mit
  beiden Modellen (ca. 0,3 bis 0,4 s pro Schätzung auf Kardelens CPU). Nachgemessen am 27.12.
  mit allen 6 Modellen (5 Netze, zusammen ca. 0,4 s pro Runde, wenn die Kamera läuft):
  ca. 29 Bilder/s, längste Pause ca. 50 bis 65 ms, im Live-Modus genauso.
- Zuschnitt fürs Modell mit 5 % Rand: an 200 Val-Bildern getestet, größere Ränder sind deutlich
  schlechter (20 % Rand: MAE 8,19 statt 5,77). Über den Demoweg ist der MAE 5,72, direkt auf
  den UTKFace-Bildern 5,06. Der grüne Rahmen ist nur fürs Anzeigen nach oben erweitert.
- Altersspanne (Kardelen, 18.11., mit Vipusiny noch bestätigen): wächst mit dem geschätzten
  Alter, von Hand festgelegt. Spanne 5 Jahre bei Kindern, ca. 8 Jahre bei 20-Jährigen, bis
  15 Jahre bei Älteren, linear zwischen den Gruppen (HALFWIDTH und age_range in
  src/predict.py). Auf Val: ca. 69 % Treffer mit der Kombination aus Schritt 3 (Regression
  69 %, DEX 67 %), mit den ersten Läufen waren es 68 %.
  Verworfen: 80 % pro Gruppe (85 % Treffer, aber 13 Jahre Spanne bei 20-Jährigen, wirkte zu
  ungenau) und eine feste Spanne von 5 Jahren (46 % Treffer). evaluate.py muss für die
  Trefferquote auf dem Testset genauso rechnen.
- Messphase (Idee Vipusiny 19.11., umgesetzt von Kardelen, seit 25.11. auf main, PR #26):
  vorher sprang das Alter ständig (Median der letzten 7 Schätzungen). Jetzt wird 3 s gemessen
  (bis 27.12. 5 s, siehe unten) ("Wird gemessen ..." mit Balken), danach steht der Median aller
  Schätzungen als festes Alter, bis das Gesicht länger als 1 s weg ist. Leertaste: neu messen.
  MEASURE_SECONDS, FACE_LOST_SECONDS und die Klasse Measurement in src/predict.py, damals für
  demo.py und app.py gemeinsam. demo.py mit Webcam getestet. PR #26 wurde ohne Review gemergt:
  Vipusiny schaut ihn nachträglich durch.
- 3 s und Live-Modus (Kardelen, 27.12., PR #45): Der Prof fand die 5 s bis zum Alter zu lang
  und wollte Echtzeit. Ganz ohne Messphase springt die Zahl wieder, darum beides: 3 s Messung
  als Standard, dazu der Umschalter "Messung | Live" oben in der Ergebnis-Karte (Taste L). Im
  Live-Modus steht in Rot "LIVE-SCHÄTZUNG", gezeigt wird der Median der letzten 3 Schätzungen
  (LIVE_WINDOW, Klasse LiveEstimate in src/predict.py), die Modelle rechnen dann ohne Ende.
  Das Spiel geht nur mit fester Messung. Oben rechts steht jetzt "Kamera an" statt "Live".
  Mit 0,1 s Pause kommen in 3 s 6 bis 7 Schätzungen zusammen (mit 0,3 s nur 4 bis 5, vorher in
  5 s ca. 8 bis 9). Die Live-Zahl reagiert nach ca. 1,5 s auf ein neues Gesicht. Gemessen mit
  Fake-Kamera auf Kardelens Laptop, mit Webcam ausprobiert. Am Stand erklären: im Live-Modus
  sieht man, wie die Zahl springt, darum messen wir 3 s.
- Warum Tkinter: Auf Kardelens Laptop (Windows ARM, Python emuliert) ruckelt app.py, das
  OpenCV-Fenster (webcam_face_demo.py) und demo.py laufen flüssig. Gemessen pro Bild:
  Gesichtserkennung 3 ms, JPEG 1 ms, Modell 54 ms. Die Bremse ist also die Übertragung von
  Streamlit an den Browser.

Experimentplan (Stand 18.11., wir haben Zeit, aber nichts Unnötiges):
Ziel ist eine Ergebnistabelle, die die Forschungsfrage beantwortet: Zeilen = Architektur x
Lernmethode, Spalten = MAE (Mittelwert +/- Streuung über Seeds), MAE nach Altersgruppe,
Parameter, Zeit pro Bild. Dazu ein Diagramm "MAE nach Altersgruppe" pro Methode. Fürs Poster
bis Mitte Dezember, was danach kommt, nur noch ins Paper.
Vorschlag Kardelen (22.11., mit Vipusiny klären): nicht mehr so viel trainieren. Nur noch
die neuen Modelle je einmal trainieren (EfficientNet-B0 mit der besten Methode, CORAL auf
ResNet-50), mit der Einstellung aus Schritt 3, und danach testen. Keine Wiederholungen mit
Seeds, außer am Ende bleibt Zeit. Ohne Seeds auf Poster und im Paper vorsichtig formulieren
("in unseren Läufen"), weil die Unterschiede klein sind.
1. [x] Kombination Regression + DEX (Mittelwert): Val-MAE 4,78, ohne Training, in der Demo.
   Mit den Checkpoints aus Schritt 3: 4,62.
2. [ ] Mehrere Seeds (3 pro Methode): OPTIONAL, nur wenn am Ende Zeit bleibt (siehe Vorschlag
   oben). Ohne Seeds ist der Unterschied Regression/DEX nicht belastbar. Bräuchte --seed in
   train.py, nur fürs Training, Split bleibt 42.
3. [x] Eine Trainingsrunde gegen Überanpassung (Weight Decay, sinkende Lernrate) und mit
   Augmentation, die wie Webcam-Bilder aussieht (Unschärfe, Licht, leichte Drehung, anderer
   Ausschnitt). Für beide Modi gleich.
   Ergebnis (Kardelen, 22.11., Server, 20 Epochen, --augment webcam --weight-decay 1e-4
   --lr-schedule cosine --run-name webcam_wd): Val-MAE Regression 4,71 (Epoche 17, vorher
   4,94), DEX 4,95 (vorher 5,12). Beide besser, DEX lernt aber weiter stark auswendig
   (Train-Loss 0,8). Vorschlag: diese Einstellung ab jetzt für alle weiteren Läufe nehmen
   (mit Vipusiny bestätigen).
   Checkpoints models/regression_webcam_wd_best.pt und models/dex_webcam_wd_best.pt, Verlauf
   in models/*_webcam_wd_log.csv (auf dem Server). Die Demo nutzt sie seit 22.11.
   (RUN_NAME in src/predict.py), Kombination auf Val 4,62.
4. [x] EfficientNet-B0: zweite Architektur, passt zu "begrenzte Rechenleistung".
   Ergebnis (Kardelen, 25.11., Server, Regression mit der Einstellung aus Schritt 3, --arch
   efficientnet_b0 --run-name webcam_wd): Val-MAE 4,72 (Epoche 18), also praktisch gleich
   wie ResNet-50 mit Regression (4,71), bei 4,0 Mio. statt 23,5 Mio. Parametern. Ab Epoche 15
   kaum noch Verbesserung, Train-Loss am Ende 3,9 (weniger Überanpassung als DEX).
   evaluate.py auf Val, MAE nach Altersgruppe: 0-9: 1,7, 10-19: 4,1, 20-29: 3,5, 30-39: 4,8,
   40-49: 6,8, 50-59: 7,6, 60-69: 6,7, 70-79: 8,5, 80-89: 7,4 (90-99: 7,3 und 100+: 15,2 mit
   nur 14 bzw. 6 Bildern). Männer 5,12, Frauen 4,28. Ethnie: Asian 3,43, Others 3,54,
   Indian 4,71, Black 4,86, White 5,26. Vorsicht: die Gruppen haben verschiedene
   Altersverteilungen (z. B. viele Kleinkinder bei Asian), Unterschiede können vom Alter kommen.
   Zeit pro Bild auf der Server-CPU: 44 ms, ResNet-50 (dex_best) 47 ms. Also kaum schneller,
   obwohl ca. 6x weniger Parameter (Grund unklar, vielleicht die depthwise convolutions von
   EfficientNet oder die geteilte Server-CPU). Auf Kardelens Laptop (Demo-Rechner, 25.11.,
   ein Bild 224x224, nur das Modell, Median aus 30 Läufen) dagegen: EfficientNet-B0 23 ms,
   ResNet-50 47 ms, also doppelt so schnell. Der Vorteil hängt von der Hardware ab, gut für
   die Diskussion.
   Checkpoint models/efficientnet_b0_regression_webcam_wd_best.pt (auf dem Server und bei
   Kardelen).
5. [x] CORAL: dritte Lernmethode, steht im Exposé (Cao et al. 2020, Raschka-Repo als Vorlage).
   Code (Vipusiny): --mode coral in model.py und train.py (23.11.). Erster Lauf am 26.11.
   gescheitert (Val-MAE 13, Overfit-Test ging nicht): die Start-Biases (1,0 bis 0,01) lagen zu
   eng und bewegten sich mit Lernrate 1e-4 kaum. Fix in PR #28 (26.11.): Startwerte aus der
   Altersverteilung der Trainingsdaten (Logit des Anteils "älter als k", ca. +9,2 bis -6,6).
   Overfit-Test mit dem Fix (Vipusiny, 26.11., Mac/MPS, 100 Bilder, 20 Epochen): MAE 14,3 ->
   2,3 Jahre (Epoche 18), also lernt CORAL jetzt. Der Loss sinkt von 34,7 auf ca. 16 und bleibt
   dann stehen (im Eval-Modus genauso, liegt also nicht an BatchNorm). Wahrscheinlich, weil
   alle 100 Fragen nur einen Score teilen: die Reihenfolge stimmt schnell, aber für einen
   kleinen Loss müssten Score und Biases noch weiter auseinander. Im vollen Lauf beobachten.
   Neu trainiert mit dem Fix (Vipusiny, 26.11., Server, Einstellung aus Schritt 3, --run-name
   webcam_wd): Val-MAE 5,07 (Epoche 18), Epoche 1 schon 6,50 (kaputter Lauf: 20,17). Damit in
   unseren Läufen schwächer als Regression (4,71) und DEX (4,95). Laut Log eingetragen von
   Kardelen (27.11.). Der kaputte Lauf heißt auf dem Server coral_webcam_wd_broken_*.
   Checkpoint und Log auch bei Kardelen und auf Vipusinys Mac (dort geprüft: Biases +9,7 bis
   -7,0, also der neue Lauf; der alte heißt dort coral_webcam_wd_broken_best.pt).
   Mit evaluate.py auf Val (Vipusiny, 27.11., Mac): MAE 5,07, mittlerer Fehler -1,0 (zu jung),
   16 % ab 10 Jahren daneben, Spanne trifft 64 %. Pro Bereich (MAE / Vorzeichen): 0-29 3,12 /
   +1,1, 30-59 6,79 / -3,3, ab 60 8,13 / -3,0. CORAL schätzt also ab 60 am wenigsten zu jung
   (Regression -5,5, DEX -5,9), dafür die 30-59-Jährigen deutlich zu jung. Gut für die Diskussion.
6. [x] Spiegeln beim Schätzen (gespiegeltes Bild mitteln): billig, ohne Training.
   Seit 26.11. in evaluate.py (--flip). Ausgewertet (Vipusiny, 27.11., Mac, Val, CPU-Zeit auf
   dem M3 Pro, nicht mit Server- oder Laptop-Zeiten mischen):
   Regression 4,71 (22 ms) -> mit Spiegeln 4,62 (43 ms). Regression + DEX 4,62 (43 ms) -> mit
   Spiegeln 4,58 (89 ms). Spiegeln bringt also so viel wie ein zweites Modell, bei gleicher
   Zeit, aber nur einem Checkpoint. Alles zusammen ist am besten, aber doppelt so langsam
   (Gewinn 0,04, im Rauschen). Die Unterschätzung ab 60 bleibt bei allen (ca. -5,3 bis -5,7).
   Kandidaten für die KI-CON-Demo (gemeinsam entscheiden): Regression + Spiegeln (4,62, ein
   Modell), ResNet + EfficientNet (4,52, Kardelen), Regression + DEX wie bisher (4,62).
   Alle Zahlen in results.csv und results_groups.csv auf Vipusinys Mac.
   Für die Testzahlen am 14.12.: alle Modelle auf einem Rechner messen (wegen ms pro Bild).
7. Nur wenn alles andere fertig ist: ViT (teuer, wenig Daten), mehr Daten oder Vortraining
   auf großen Alters-Datensätzen (großer Aufwand), zweiter Datensatz nur als Test.
8. [ ] Gegen die Unterschätzung Älterer (Vorschlag Kardelen, 27.11., mit Vipusiny klären).
   Problem auf Val (Regression + DEX): unter 30 im Schnitt ca. 2 Jahre zu alt, ab 60 ca. 5,7
   Jahre zu jung, ab 40 liegt etwa jede vierte Schätzung 10 Jahre oder mehr daneben. Grund:
   UTKFace hat sehr viele 20-29-Jährige und wenige Ältere, das Modell zieht zur Mitte.
   Recherche-Bericht (27.11.): https://claude.ai/artifact/KuLCUkFiaa4HiD9ZG6yzvr (privat,
   Kardelen teilt ihn). Nur das beste Modell neu trainieren (ResNet-50 Regression, Einstellung
   aus Schritt 3), pro Lauf nur eine Änderung, UTKFace-Val/Test bleiben gleich.
   a) [x] LDS-Gewichte (Yang et al. 2021, Deep Imbalanced Regression): Bilder seltener Alter
      zählen im L1-Loss mehr (1/Wurzel der geglätteten Häufigkeit). Ca. 15 Zeilen in train.py
      (--loss-weighting none|lds), ein Lauf. Zuerst machen, kein Download nötig (Vipusiny).
      Code: PR #33 (27.11.), Gauß-Kern Breite 5, sigma 2 wie im Repo der Autoren, mittleres
      Gewicht 1 (Trainingsdaten: 26-Jährige 0,5, 60-Jährige 1,2, 90-Jährige 3,0; die 11 % Bilder
      ab 60 tragen ca. 25 % des Loss). Overfit-Test (100 Bilder, 30 Epochen): lernt, aber
      langsamer als ohne LDS (Val-MAE 15,8 statt 4,1).
      Ergebnis (Vipusiny, 27.11., Server, Einstellung aus Schritt 3, --run-name webcam_wd_lds):
      Val-MAE 4,89 (Epoche 18) statt 4,71 ohne LDS. Pro Gruppe auf Val (ohne -> mit LDS, MAE /
      mittlerer Fehler mit Vorzeichen / Anteil ab 10 Jahren daneben):
      unter 30: 3,15 -> 3,44 / +1,9 -> +1,7 / 5 % -> 6 %
      30-59:    5,83 -> 6,09 / -1,7 -> -1,2 / 16 % -> 18 %
      ab 60:    8,03 -> 7,43 / -5,5 -> -4,0 / 32 % -> 27 % (403 Bilder, am stärksten 70-89)
      Also ein Tausch: Ältere besser, Jüngere schlechter, Unterschätzung ab 60 bleibt (4 Jahre).
      Nur ein Lauf ohne Seeds, vorsichtig formulieren. Für die Demo (Besucher meist 20-30)
      Vorschlag Vipusiny: beim Modell ohne LDS bleiben. Die Tabelle kam aus einem
      Hilfsskript, mit evaluate.py nachgerechnet (27.11., gleiche Zahlen). Spanne trifft mit
      LDS 66,6 % statt 69,3 %.
      Checkpoint models/regression_webcam_wd_lds_best.pt auf dem Server und auf Vipusinys Mac.
   b) LAGENDA als Zusatzdaten nur fürs Training: GESTRICHEN (Kardelen, 29.11., Vipusiny
      Bescheid geben). Gründe: LDS zeigt schon den Tausch (Ältere besser, Jüngere schlechter),
      für die Demo (Besucher meist 20-30) bringt es wenig, 47 GB Download und 1-2 Tage Arbeit.
      Kommt ins Paper unter "Ausblick". Die Infos unten bleiben dafür stehen.
      Quelle: Kuprashevich, Tolstykh 2023 (MiVOLO), https://wildchlamydia.github.io/lagenda/,
      CC BY 2.0. 67.159 Alltagsfotos (Open Images), 84.192 Personen, 0 bis 95 Jahre, Alter von
      Menschen geschätzt (10 Stimmen), bis ca. 65 nach Alter und Geschlecht ausgeglichen.
      Annotation ausgezählt (27.11.): mit Gesichtern ab 100 px bleiben 30.000 Gesichter, davon
      5.914 ab 60 (UTKFace-Train: 1.886), 2.177 ab 70 (971), ab 80 kein Gewinn (486 vs. 481).
      Skript src/prepare_lagenda.py auf Branch feature/lagenda (27.11.): liest die Bilder aus
      der ZIP, schneidet wie in der Demo aus (MediaPipe, 5 % Rand), speichert mit
      UTKFace-Dateinamen (Ethnie 9 = unbekannt). Mit einer Test-ZIP geprüft, mit echten Bildern
      nicht (Bilder nie heruntergeladen). Kam mit PR #32 auf main und wird wieder entfernt
      (29.11., Branch chore/remove-lagenda), bleibt in der Git-Historie.
   c) [x] Für a) und b) (Vipusiny): evaluate.py zeigt zusätzlich den mittleren Fehler mit
      Vorzeichen pro Altersgruppe ("zu jung / zu alt", gut als Poster-Diagramm) und den Anteil
      der Fehler ab 10 Jahren. Erledigt in PR #34 (27.11.): auch gesamt und als Bereiche
      0-29 / 30-59 / 60+, neue Spalten Fehler_Vorzeichen und Anteil_ab_10 in results.csv und
      results_groups.csv, beide CSVs jetzt in der .gitignore. --extra-data in train.py ist
      nicht mehr nötig, weil LAGENDA gestrichen ist.
   Weitere Ergebnisse der Recherche: Ersatz-Datensatz B3FD-IWS (bereinigtes IMDB-WIKI, echtes
   Alter, 5,73 GB). AgeDB und APPA-REAL nur als externer Test. Nicht geeignet: MORPH (Kauf,
   Polizeifotos), AFAD/AAF/MegaAge (fast nur asiatisch), FairFace/Adience (nur Altersgruppen),
   CACD (grobe Labels), FG-NET (zu klein). Balanced MSE, RankSim, ConR nur als verwandte
   Arbeiten ins Paper. Wichtig fürs Paper: die UTKFace-Labels sind selbst Schätzungen.
   Kombination ohne Training (Kardelen, 27.11., Val): ResNet-50 Regression + EfficientNet-B0
   Regression 4,52 (Demo jetzt 4,62), Spanne trifft 70 %, ca. 70 statt 94 ms auf Kardelens
   Laptop. Vorschlag für die KI-CON-Demo, mit Vipusiny klären. Mit evaluate.py
   nachgerechnet (Vipusiny, 7.12., gleiche Zahlen): --mode regression regression --arch resnet50
   efficientnet_b0 --run-name webcam_wd.
   Mit Spiegeln (Kardelen, 29.11., Laptop, Val, Hilfsskript; Vipusinys Werte für Regression +
   Spiegeln 4,62 und Regression + DEX + Spiegeln 4,58 kommen genauso heraus): ResNet +
   EfficientNet + Spiegeln 4,48 (ca. 140 ms), alle drei + Spiegeln 4,47 (ca. 234 ms), alle
   drei 4,49 (ca. 117 ms). Spiegeln bringt bei ResNet + EfficientNet also nur 0,04 (Rauschen)
   bei doppelter Zeit. Ab 60 im Schnitt: ResNet + EfficientNet -4,9, Regression + DEX -5,7,
   EfficientNet allein -4,3 (unterschätzt Ältere am wenigsten). Zeiten aus den Einzelzeiten pro
   Modell geschätzt. Vorschlag Kardelen bleibt ResNet + EfficientNet ohne Spiegeln.
9. [ ] Welches Modell ist in welcher Gruppe am besten? (Idee vom Prof, Gespräch ca. 1.12.:
   für die KI-CON zeigen, z. B. "dieses Modell ist ab diesem Alter besser", und wie es bei
   Geschlecht und Ethnie aussieht. Dafür kein neues Training, LAGENDA bleibt gestrichen.)
   Erste Auswertung (Kardelen, 2.12., Laptop, Val, Hilfsskript, gespeicherte Schätzungen von
   ResNet Reg, EffNet Reg, ResNet DEX, ResNet CORAL und der Kombi ResNet + EfficientNet).
   "Echt besser" = gepaarter Bootstrap über dieselben Bilder, 95-%-Intervall ohne die 0:
   - Alter (MAE): 0-19 und 30-49 ist die Kombi am besten. 20-29 ist CORAL echt besser (2,79 statt
     3,36, n = 1127), 80+ auch (6,75 statt 7,77, Unterschätzung -2,7 statt -5,6, nur n = 89).
     50-79 sind ResNet bzw. EfficientNet allein knapp besser, aber Zufall möglich. CORAL ist
     dafür echt schlechter bei 10-19 (6,07 statt 3,98) und ab 60 insgesamt. Ab 60 unterschätzen
     alle Modelle, CORAL am wenigsten. Kein Modell ist überall am besten.
   - Geschlecht: gesamt Frauen genauer (4,12 statt 4,88, Kombi), aber innerhalb der
     Altersbereiche gemischt: unter 30 Frauen genauer (2,56 statt 3,57), 30-59 Männer (5,44
     statt 6,11), ab 60 Männer (7,23 statt 7,69). Der Gesamtunterschied kommt also vor allem
     daher, dass im Datensatz mehr junge Frauen sind.
   - Ethnie: ohne Bereinigung Asian 3,11, Others 3,55, Indian 4,45, Black 4,78, White 5,04
     (Kombi). Altersbereinigt (MAE pro Bereich 0-29/30-59/60+, gewichtet mit der
     Altersverteilung aller Val-Bilder 51/38/11 %): White 4,69, Indian 4,76, Black 4,82, also
     fast gleich, Asian 3,81 bleibt niedriger. Others nicht bereinigbar (nur 2 Bilder ab 60).
     Kein Modell ist für eine Ethnie besonders gut, die Reihenfolge ist überall ähnlich.
     Vorsichtig formulieren: Kategorien grob und vom Datensatz vorgegeben, kleine Gruppen
     (z. B. Asian ab 60: 35 Bilder), Gender Shades zitieren.
   - Modell nach dem geschätzten Alter wählen (20-29 und 80+ CORAL, sonst Kombi): 4,55 statt
     4,52, bringt nichts, weil das geschätzte Alter zu ungenau ist. Alle drei gemittelt 4,48.
   Alles nur auf Val und nur ein Lauf pro Modell, Endzahlen am 14.12. vom Testset.
   Aufteilung (Vorschlag Kardelen, 2.12.):
   - Vipusiny: evaluate.py um die Altersbereinigung erweitern (Ethnie und Geschlecht je
     Altersbereich) und die Testzahlen pro Modell und Gruppe erzeugen (auch CORAL und die
     Kombi ResNet + EfficientNet). demo.py: nach der Messphase die Schätzungen aller Modelle
     nebeneinander zeigen (mit Modellwechsel, siehe Checkliste).
   - Kardelen: neue Datei src/plot_groups.py, liest results_groups.csv und macht die
     Poster-Diagramme (MAE und Fehler mit Vorzeichen nach Altersgruppe, eine Linie pro Modell;
     Geschlecht/Ethnie vorher und altersbereinigt). src/predict.py: Funktion, die jedes Modell
     einzeln schätzen lässt (für die Anzeige aller Schätzungen in der Demo).
     Stand 2.12.: beides fertig (PR feature/group-plots), estimate_each() in predict.py, mit
     einer Test-CSV aus den Val-Schätzungen geprüft.
   Stand 11.12.: evaluate.py (PR #38), demo.py (PR #39) und die Testzahlen erledigt (siehe
   Zeitplan, Punkt 5). evaluate.py rechnet --arch pro Modell und schreibt die Arten
   "Geschlecht altersbereinigt" und "Ethnie altersbereinigt" (Funktion age_adjusted, Gruppen
   mit weniger als 10 Bildern in einem Bereich fallen weg, z. B. Others). Auf Val nachgerechnet:
   gleiche Zahlen wie oben, plot_groups.py erzeugt alle 8 Diagramme. Val-CSV am 8.12. an Kardelen
   geschickt. In der CSV stehen auch ältere Läufe (LDS, Spiegeln, Regression + DEX), darum
   plot_groups.py mit --models aufrufen. Kombis heißen jetzt immer nach den Checkpoints, z. B.
   "regression_webcam_wd+dex_webcam_wd" statt "regression+dex_webcam_wd".
   Damit es zusammenpasst (Absprache 2.12., erledigt):
   - plot_groups.py zeichnet altersbereinigte Balken, wenn results_groups.csv Zeilen mit der
     Art "Geschlecht altersbereinigt" bzw. "Ethnie altersbereinigt" hat (gleiche Spalten:
     Modell, Split, Art, Gruppe, N, MAE, Fehler_Vorzeichen, Anteil_ab_10).
   - Die Kombi heißt in plot_groups.py "regression_webcam_wd+efficientnet_b0_regression_webcam_wd"
     (so wie evaluate.py sie mit --checkpoint benennt). Dafür nimmt evaluate.py jetzt
     eine Architektur pro Modell.
   - Die results_groups.csv auf dem Server ist veraltet (vor dem 27.11.: alte Modelle
     regression_best/dex_best, ohne Fehler_Vorzeichen), nicht fürs Poster nehmen.
   - Vipusiny schickt Kardelen die neue results_groups.csv (erst Val, ab 14.12. Test), sie
     steht in der .gitignore und geht nicht über GitHub. Dann: python src/plot_groups.py
     --split val bzw. --split test.
   Gestaltung der Poster-Diagramme (Vorschlag Kardelen, 2.12., mit Vipusiny klären):
   Vipusiny macht die Diagramme kreativer und erzählt damit eine Geschichte (der Prof hat
   evtl. so etwas gesagt, Kardelen fragt nach). Ideen: Streifen "Wer gewinnt wo?" (pro
   Altersgruppe die Farbe des besten Modells), Demo-Kombi kräftig und die anderen blasser,
   kurze Botschaften direkt im Diagramm (z. B. "Alle Modelle schätzen Ältere zu jung"),
   Fläche über/unter der Nulllinie getönt, Farben und Schrift wie im Poster. Am besten mit den
   Endzahlen vom 14.12. Grundlage ist src/plot_groups.py (Kardelen). Vorschlag 11.12.:
   Vipusiny ändert plot_groups.py selbst und macht auch das Poster-Layout, Kardelen die Texte
   (Problem, Daten, Demo), siehe Aufteilung.
Aufteilung dafür (Vorschlag 19.11., von Kardelen bestätigt am 20.11., geändert am 20.11.:
jede ändert nur ihre eigenen Dateien, train.py, model.py und evaluate.py bleiben bei Vipusiny).
Ziel: beide gleich viel, jede trainiert ihre eigenen Experimente auf dem Server und erklärt sie.
- Vipusiny:
  - evaluate.py: Testzahlen, Ergebnistabelle, MAE nach Altersgruppe, Diagramme für Poster
    und Paper. Altersspanne auf age_range aus src/predict.py umgestellt (26.11.), die
    Trefferquote wird genauso gerechnet wie in der Demo.
  - Für Schritt 3 in train.py (damit Kardelen trainieren kann):
    - --augment basic|webcam an UTKFaceDataset durchreichen (Standard basic = wie bisher)
    - --weight-decay (torch.optim.AdamW, mit 0 wie Adam bisher)
    - --lr-schedule none|cosine (CosineAnnealingLR über die Epochen)
    - --run-name als Zusatz im Dateinamen, damit alte Checkpoints nicht überschrieben werden
    - Verlauf pro Epoche als CSV (z. B. models/<name>_log.csv, in die .gitignore eintragen)
  - Für Schritt 4: --arch resnet50|efficientnet_b0 in model.py und train.py.
  - Schritt 2 (optional, siehe Vorschlag oben): --seed in train.py, je 3 Seeds für Regression
    und DEX trainieren, nur wenn am Ende Zeit bleibt.
  - Schritt 5: CORAL (in model.py, --mode coral): Fix für die Start-Biases in PR #28 (26.11.), Overfit-Test, trainieren und auswerten (alles erledigt 27.11.).
  - Schritt 6: Spiegeln beim Schätzen (ohne Training, in evaluate.py prüfen, erledigt 27.11.).
  - Schritt 8 (Vorschlag 27.11.): LDS-Gewichte in train.py und Lauf (erledigt 27.11.), evaluate.py mit Fehler
    mit Vorzeichen pro Altersgruppe (erledigt 27.11.). --extra-data entfällt (LAGENDA gestrichen).
  - Schritt 9 (Vorschlag 2.12.): Altersbereinigung in evaluate.py (erledigt 7.12., PR #38),
    in demo.py alle Schätzungen nebeneinander (erledigt 8.12., PR #39), Testzahlen pro Modell
    und Gruppe (erledigt 11.12.).
  - README-Aufgaben von Kardelen (11.12.) und Entscheidungs-Log docs/decisions.md (11.12.).
- Kardelen:
  - Demo: Messphase erledigt (25.11., PR #26). Neues Aussehen und Mitmach-Spiel erledigt
    (8.12., PR #40).
  - Schritt 3: erledigt (22.11.), Ergebnis siehe oben.
  - Schritt 4: trainiert (25.11.), Ergebnis siehe oben.
  - Schritt 8: Recherche und src/prepare_lagenda.py (27.11.), LAGENDA dann gestrichen (29.11.).
    Statt LAGENDA: Demo auf ResNet + EfficientNet umgestellt (PR #36), neues Aussehen und
    Mitmach-Spiel (PR #40).
  - Schritt 9 (Vorschlag 2.12.): erste Auswertung nach Gruppen (erledigt 2.12.),
    src/plot_groups.py für die Poster-Diagramme, in src/predict.py jedes Modell einzeln schätzen.
- Kardelen ändert train.py, model.py und evaluate.py nicht. Vipusiny ändert src/predict.py
  nicht. demo.py gehört Kardelen, Vipusiny darf sie aber auch ändern (Kardelen, 8.12.), wie
  immer über einen Branch und PR. Braucht eine etwas in der Datei der anderen,
  steht es hier als Aufgabe für die andere. Ausgewertet wird alles mit evaluate.py, damit es
  vergleichbar ist. Nochmal prüfen, ob die Arbeit so noch gleich verteilt ist.
Zeitplan (Vorschlag 21.11., Daten gemeinsam anpassen):
1. [x] 22.11.: Vipusiny hat die Optionen für Schritt 3 in train.py eingebaut (PR #22).
2. [x] 22.11.: Kardelen hat Schritt 3 trainiert (Regression 4,71, DEX 4,95), die Demo nutzt die
   neuen Checkpoints. Vipusiny baut als Nächstes --arch (EfficientNet) und die CI.
3. ca. 1.-7.12.: Kardelen trainiert EfficientNet (erledigt am 25.11., Val-MAE 4,72), Vipusiny
   trainiert CORAL (beide einmal, mit der
   Einstellung aus Schritt 3). Seeds nur, wenn am Ende Zeit bleibt. Gleicher Workspace und
   gleiche GPU: Läufe nicht gleichzeitig starten, absprechen.
4. bis ca. 12.12.: Vipusiny erweitert evaluate.py. Messphase erledigt (Kardelen, 25.11., PR #26).
   Mitmach-Spiel: erledigt (Kardelen, 8.12., PR #40).
   Schritt 8: LDS und Fehler mit Vorzeichen erledigt (Vipusiny, 27.11.), LAGENDA gestrichen
   (29.11.). Noch zu entscheiden: welches Modell die Demo auf der KI-CON nutzt (siehe Schritt 6
   und 8).
   Schritt 9 (Vorschlag 2.12.): Altersbereinigung in evaluate.py und Anzeige aller
   Schätzungen in demo.py (Vipusiny, erledigt 8.12.), Funktion in predict.py und plot_groups.py
   (Kardelen, die Diagramme erst mit den Val-Zahlen testen, nach dem 14.12. mit Testzahlen).
5. [x] 11.12. (statt 14.12.): Vipusiny hat die Testzahlen einmal für alle 6 Modelle erzeugt
   (Mac, CPU-Zeit auf dem M3 Pro). MAE Test: Kombi ResNet + EfficientNet 4,43, EfficientNet
   4,63, ResNet Regression 4,64, LDS 4,77, DEX 4,80, CORAL 5,10. Tabellen und Kernsätze im
   README unter Ergebnisse, die Test-results_groups.csv bekommt Kardelen für plot_groups.py.
   Anders als auf Val: Ethnie altersbereinigt (Kombi) Asian 3,85, White 4,32, Indian 4,68,
   Black 5,40 (auf Val White/Indian/Black fast gleich), also nicht stabil, vorsichtig
   formulieren. Geschlecht altersbereinigt fast gleich (Frauen 4,52, Männer 4,44).
   ms pro Bild auf der Mac-CPU: ResNet 21, EfficientNet 117 (langsamer als ResNet, auf
   Kardelens Laptop dagegen doppelt so schnell), Kombi 140.
6. [x] ca. 15.-21.12.: Poster zusammen. Vorstellung am 21.12. erledigt. Danach (27.12.):
   Messphase 3 s und Live-Modus (PR #45), Poster angepasst, Repo aufgeräumt (PR #46).
Regeln dafür:
- Fairer Vergleich: gleicher Split, gleicher Seed, gleiche Auswertung, pro Lauf nur eine Änderung.
- Modelle auf den Validierungsdaten vergleichen, das Testset nur für die Endzahlen nutzen.
- Neue Modelle kommen in src/model.py (--arch in train.py, --mode coral), aber erst wenn wir
  sie wirklich brauchen. Checkpoints mit Architektur im Namen, z. B. resnet50_dex_best.pt.
- train.py schreibt den Verlauf pro Lauf als CSV, evaluate.py pro Modell eine Zeile in eine
  gemeinsame results.csv, auch mit Parameterzahl und Zeit pro Bild auf der CPU (begrenzte
  Rechenleistung aus der Forschungsfrage).
- Die Demos sprechen nur mit estimate_age in src/predict.py, ein anderes Modell ändert die
  Oberfläche nicht.

Arbeitsablauf:
- Code wird auf einem Laptop geschrieben und getestet, dann git push. Auf dem Server
  (HSD-Compute, GPU) wird mit git pull aktualisiert und trainiert.
- Daten und Checkpoints bleiben auf dem jeweiligen Rechner und gehen nie über GitHub
  (auch kein GitHub-Release).
- Sicherung (25.11.): Noch beim DSAI-Team klären, was nach dem Ende unseres Tasks auf dem
  Server erhalten bleibt. Was nur auf dem Server liegt (models/*_log.csv, results.csv,
  results_groups.csv, ~/logs/training_clean.log, neue Checkpoints wie CORAL), regelmäßig
  herunterladen. Kardelens Checkpoints liegen im Repo-Ordner im HSD-OneDrive.
- Vor dem Arbeiten immer git pull.

## Umgebung
- Conda-Env `age-estimation`, Python 3.11, VS Code
- Kardelen: Windows (ARM, x64 emuliert), Repo in OneDrive, Pfad mit Umlaut ("Düsseldorf").
  Vipusiny: MacBook.
- Pfade mit Umlauten nicht an Bibliotheken übergeben, die damit Probleme haben, notfalls
  Dateien als Bytes laden.
- Daten liegen außerhalb des Repos (bei Kardelen C:\data\utkface, der Pfad kann pro Rechner
  anders sein). Skripte bekommen den Datenpfad als Parameter --data-dir. Daten nie committen.
- Training auf dem HSD-Server (GPU), Webcam-Demo läuft lokal. GitHub verbindet beides.

## Regeln für den Code
- Einfach und lesbar halten, keine unnötigen Abstraktionen oder Frameworks.
  Wir müssen es in der Prüfung erklären können.
- Kommentare und Docstrings: kurz, natürlich, auf Deutsch.
  Nur kommentieren, was nicht offensichtlich ist (z. B. warum BGR -> RGB).
  Keine langen Docstrings, keine Emojis, keine Marketing-Sprache, keine ASCII-Banner.
- Wo ein Konzept aus der Vorlesung passt (Softmax, Cross-Entropy, Dropout, BatchNorm,
  ResNet, Transfer Learning), kurz darauf verweisen. Alles aus anderen Quellen
  (DEX, CORAL, UTKFace) mit Quelle kennzeichnen.
- Kein neues Paket ohne Rückfrage. Neue Pakete danach in requirements.txt eintragen.
- Zufall immer mit festem Seed. Kein Training oder Download großer Dateien ohne Rückfrage.

## Git
- Code nicht direkt auf main. Für jede Aufgabe einen neuen Branch anlegen (kurzer
  englischer Name, z. B. feature/evaluate oder fix/webcam-retry), dort committen und
  pushen. Nach main kommt es nur über einen Pull Request, den wir zusammen prüfen.
- Ausnahme Doku: Änderungen nur an CLAUDE.md oder README.md direkt auf main committen
  und pushen, ohne Branch und ohne Pull Request (Bestätigung wie unten trotzdem nötig).
- Keine Commits oder Pushes ohne meine Bestätigung. Vorher git status und git diff zeigen.
- Commit-Messages und PR-Texte kurz und auf Englisch.
- Nie committen: Daten, Modelle (*.pt, *.onnx, *.tflite), Tokens, SSH-Schlüssel, .env.

## Tabu
- Den Ordner ~/.ssh bzw. C:\Users\<Name>\.ssh und alles außerhalb des Repos nicht anfassen.
- Keine Passwörter oder Tokens in Dateien schreiben.
