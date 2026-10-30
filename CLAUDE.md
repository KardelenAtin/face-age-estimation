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

## Umgebung
- Conda-Env `age-estimation`, Python 3.11, VS Code
- Kardelen: Windows (ARM, x64 emuliert), Repo in OneDrive, Pfad mit Umlaut ("Düsseldorf").
  Vipusiny: MacBook.
- Pfade mit Umlauten nicht an Bibliotheken übergeben, die damit Probleme haben, notfalls
  Dateien als Bytes laden.
- Daten liegen außerhalb des Repos (bei Kardelen C:\data\utkface, der Pfad kann pro Rechner
  anders sein). Skripte bekommen den Datenpfad als Parameter --data-dir. Daten nie committen.
- Training später auf dem HSD-Server (GPU), Webcam-Demo läuft lokal. GitHub verbindet beides.

## Regeln für den Code
- Einfach und lesbar halten, keine unnötigen Abstraktionen oder Frameworks.
  Wir müssen es in der Prüfung erklären können.
- Kommentare und Docstrings: kurz, natürlich, auf Deutsch, so wie Studierende schreiben.
  Nur kommentieren, was nicht offensichtlich ist (z. B. warum BGR -> RGB).
  Keine langen Docstrings, keine Emojis, keine Marketing-Sprache, keine ASCII-Banner.
- Wo ein Konzept aus der Vorlesung passt (Softmax, Cross-Entropy, Dropout, BatchNorm,
  ResNet, Transfer Learning), kurz darauf verweisen. Alles aus anderen Quellen
  (DEX, CORAL, UTKFace) mit Quelle kennzeichnen.
- Kein neues Paket ohne Rückfrage. Neue Pakete danach in requirements.txt eintragen.
- Zufall immer mit festem Seed. Kein Training oder Download großer Dateien ohne Rückfrage.

## Git
- Keine Commits oder Pushes ohne meine Bestätigung. Vorher git status und git diff zeigen.
- Commit-Messages kurz, auf Deutsch, in der Ich-/Wir-Form, standardmäßig ohne
  "Co-Authored-By" und ohne Hinweis auf Claude oder Claude Code.
  Nur wenn wir (Kardelen, Vipusiny oder andere im Team) ausdrücklich sagen, dass Claude
  genannt werden soll, wird Claude als Mitautor im Commit erwähnt.
- Nie committen: Daten, Modelle (*.pt, *.onnx, *.tflite), Tokens, SSH-Schlüssel, .env.

## Tabu
- Den Ordner ~/.ssh bzw. C:\Users\<Name>\.ssh und alles außerhalb des Repos nicht anfassen.
- Keine Passwörter oder Tokens in Dateien schreiben.
