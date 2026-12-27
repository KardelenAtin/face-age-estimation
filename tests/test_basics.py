"""Kleine Tests ohne Daten und ohne Checkpoints, laufen in der CI bei jedem Pull Request.

Start: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset import IMG_SIZE, make_split, make_transform, parse_name  # noqa: E402
from model import (ARCHS, MODES, NUM_CLASSES, age_targets, build_model,  # noqa: E402
                   coral_loss, init_coral_bias, predict_age)
from predict import (FACE_LOST_SECONDS, LIVE_WINDOW, MEASURE_SECONDS,  # noqa: E402
                     LiveEstimate, Measurement, age_range)
from train import lds_weights  # noqa: E402
from evaluate import age_adjusted, group_stats  # noqa: E402


class TestParseName(unittest.TestCase):
    def test_normaler_name(self):
        self.assertEqual(parse_name("25_1_2_20170116174525125.jpg.chip.jpg"), (25, 1, 2))

    def test_kaputte_namen(self):
        self.assertIsNone(parse_name("25_1_20170116.jpg"))  # Ethnie fehlt
        self.assertIsNone(parse_name("abc_1_2_2017.jpg"))  # Alter keine Zahl
        self.assertIsNone(parse_name("25_3_2_2017.jpg"))  # Geschlecht nur 0 oder 1


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.entries = [{"file": f"{i}_0_0_2017.jpg", "age": i} for i in range(100)]

    def test_groessen_und_kein_bild_doppelt(self):
        splits = make_split(self.entries)
        self.assertEqual([len(splits[s]) for s in ("train", "val", "test")], [70, 15, 15])
        files = [e["file"] for part in splits.values() for e in part]
        self.assertEqual(len(set(files)), 100)

    def test_gleicher_split_bei_anderer_reihenfolge(self):
        # Seed 42 und vorheriges Sortieren: Reihenfolge der Eingabe darf nichts ändern
        a = make_split(self.entries)
        b = make_split(list(reversed(self.entries)))
        self.assertEqual(a, b)


class TestTransform(unittest.TestCase):
    def test_form_bei_allen_varianten(self):
        torch.manual_seed(42)
        img = Image.new("RGB", (100, 80), (120, 100, 90))
        for train, augment in [(False, "basic"), (True, "basic"), (True, "webcam")]:
            x = make_transform(train, augment)(img)
            self.assertEqual(tuple(x.shape), (3, IMG_SIZE, IMG_SIZE), (train, augment))

    def test_val_ohne_zufall(self):
        # ohne Training keine Augmentation: zweimal gleiches Ergebnis
        img = Image.new("RGB", (100, 80), (120, 100, 90))
        t = make_transform(train=False)
        self.assertTrue(torch.equal(t(img), t(img)))


class TestModel(unittest.TestCase):
    def test_ausgabe_und_alter(self):
        # alle Architekturen mit allen Lernmethoden, ohne ImageNet-Download
        torch.manual_seed(42)
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        n_out = {"regression": 1, "dex": NUM_CLASSES, "coral": NUM_CLASSES - 1}
        for arch in ARCHS:
            for mode in MODES:
                model = build_model(mode, pretrained=False, arch=arch).eval()
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(tuple(out.shape), (2, n_out[mode]), (arch, mode))
                self.assertEqual(tuple(predict_age(out, mode).shape), (2,), (arch, mode))

    def test_dex_alter_zwischen_0_und_100(self):
        # Erwartungswert über Klassen 0 bis 100 kann nicht außerhalb liegen
        out = torch.randn(4, NUM_CLASSES) * 10
        ages = predict_age(out, "dex")
        self.assertTrue(((ages >= 0) & (ages <= 100)).all())

    def test_dex_ziele_begrenzt(self):
        targets = age_targets(torch.tensor([0.0, 25.4, 116.0]), "dex")
        self.assertEqual(targets.tolist(), [0, 25, 100])


class TestCoral(unittest.TestCase):
    def test_ziele(self):
        # Alter 3: "älter als 0, 1, 2" ja, ab "älter als 3" nein
        targets = age_targets(torch.tensor([0.0, 3.0, 116.0]), "coral")
        self.assertEqual(tuple(targets.shape), (3, NUM_CLASSES - 1))
        self.assertEqual(targets[1, :5].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(targets.sum(dim=1).tolist(), [0, 3, 100])  # 116 auf 100 begrenzt

    def test_alter_aus_perfekten_logits(self):
        targets = age_targets(torch.tensor([0.0, 3.0, 57.0, 100.0]), "coral")
        logits = (targets * 2 - 1) * 10  # ja -> +10, nein -> -10
        self.assertEqual(predict_age(logits, "coral").tolist(), [0, 3, 57, 100])
        self.assertLess(coral_loss(logits, targets).item(), 0.01)

    def test_antworten_passen_zusammen(self):
        # frisches Modell: Biases fallen, also fallen auch die Wahrscheinlichkeiten
        # (nie "älter als 40: ja, älter als 30: nein")
        torch.manual_seed(42)
        model = build_model("coral", pretrained=False).eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE)))
        self.assertTrue((probs[:, 1:] <= probs[:, :-1]).all())

    def test_startwerte_aus_trainingsdaten(self):
        # Biases = Logit des Anteils "älter als k": fallend und weit gespreizt, nicht 1 bis 0,01
        model = build_model("coral", pretrained=False)
        init_coral_bias(model, [2] * 10 + [25] * 50 + [60] * 30 + [90] * 10)
        bias = model.fc.bias.detach()
        self.assertTrue((bias[1:] <= bias[:-1]).all())
        self.assertGreater(bias[0].item(), 0)  # fast alle älter als 0
        self.assertLess(bias[-1].item(), 0)  # fast keiner älter als 99
        self.assertGreater((bias.max() - bias.min()).item(), 5)


class TestMeasurement(unittest.TestCase):
    """Messphase der Demo. Die Zeit wird von Hand übergeben, darum ohne Warten."""

    def measure(self, ages):
        """Gesicht ab t = 0, die Schätzungen gleichmäßig verteilt, bis die Messphase vorbei ist.
        So kommen alle in die Messung, egal wie lang MEASURE_SECONDS ist."""
        m = Measurement()
        m.update(True, 0.0)
        for i, age in enumerate(ages):
            m.add(age)
            m.update(True, i * MEASURE_SECONDS / len(ages))
        m.update(True, MEASURE_SECONDS)
        return m

    def test_ohne_gesicht_keine_messung(self):
        m = Measurement()
        self.assertEqual(m.update(False, 0.0), 0.0)
        self.assertFalse(m.measuring())
        self.assertIsNone(m.result)

    def test_fortschritt(self):
        m = Measurement()
        m.update(True, 0.0)
        self.assertTrue(m.measuring())
        self.assertAlmostEqual(m.update(True, MEASURE_SECONDS / 2), 0.5)

    def test_ergebnis_ist_median(self):
        m = self.measure([30, 31, 29, 80, 30])  # 80 ist ein Ausreißer
        self.assertFalse(m.measuring())
        self.assertEqual(m.result, (30, *age_range(30)))

    def test_alter_bleibt_fest(self):
        m = self.measure([30, 30, 30])
        result = m.result
        m.add(70)  # nach der Messung zählen neue Schätzungen nicht mehr
        self.assertEqual(m.update(True, MEASURE_SECONDS + 10), 1.0)
        self.assertEqual(m.result, result)

    def test_kurz_weg_setzt_nicht_zurueck(self):
        m = self.measure([30, 30, 30])
        m.update(False, MEASURE_SECONDS + FACE_LOST_SECONDS / 2)  # z. B. kurz weggedreht
        self.assertIsNotNone(m.result)

    def test_lange_weg_neue_messung(self):
        m = self.measure([30, 30, 30])
        m.update(False, MEASURE_SECONDS + FACE_LOST_SECONDS + 0.1)
        self.assertIsNone(m.result)
        m.update(True, MEASURE_SECONDS + 3)  # nächste Person
        self.assertTrue(m.measuring())

    def test_neu_messen_per_taste(self):
        m = self.measure([30, 30, 30])
        m.restart()
        self.assertIsNone(m.result)
        m.update(True, MEASURE_SECONDS + 1)
        self.assertTrue(m.measuring())

    def test_ohne_schaetzung_kein_ergebnis(self):
        # Modell war noch nicht fertig: weiter messen statt ein Alter erfinden
        m = Measurement()
        m.update(True, 0.0)
        m.update(True, MEASURE_SECONDS + 1)
        self.assertTrue(m.measuring())
        self.assertIsNone(m.result)


class TestLiveEstimate(unittest.TestCase):
    """Live-Modus der Demo: Median der letzten LIVE_WINDOW Schätzungen."""

    def test_nur_die_letzten_zaehlen(self):
        live = LiveEstimate()
        for age in [70] + [30] * LIVE_WINDOW:  # 70 ist schon herausgefallen
            live.add(age)
        self.assertEqual(live.result, (30, *age_range(30)))

    def test_lange_weg_vergisst_alles(self):
        live = LiveEstimate()
        live.update(True, 0.0)
        live.add(30)
        live.update(False, FACE_LOST_SECONDS / 2)  # kurz weggedreht
        self.assertIsNotNone(live.result)
        live.update(False, FACE_LOST_SECONDS + 0.1)
        self.assertIsNone(live.result)


class TestAgeRange(unittest.TestCase):
    def test_spanne_enthaelt_alter_und_bleibt_in_0_bis_100(self):
        for age in [0, 3, 25, 50, 90, 100]:
            low, high = age_range(age)
            self.assertTrue(0 <= low <= age <= high <= 100, age)

    def test_spanne_waechst_mit_dem_alter(self):
        width = [age_range(a)[1] - age_range(a)[0] for a in (5, 25, 65)]
        self.assertTrue(width[0] < width[1] < width[2], width)


class TestLds(unittest.TestCase):
    def test_seltene_alter_zaehlen_mehr(self):
        ages = [25] * 100 + [80] * 4
        weights = lds_weights(ages)
        self.assertGreater(weights[80].item(), weights[25].item())

    def test_mittleres_gewicht_ist_1(self):
        ages = [2] * 10 + [25] * 50 + [60] * 30 + [90] * 10
        weights = lds_weights(ages)
        self.assertAlmostEqual(weights[ages].mean().item(), 1.0, places=5)


class TestGroupStats(unittest.TestCase):
    def test_vorzeichen_und_anteil_ab_10(self):
        # geschätzt minus echt: Gruppe "jung" 2 Jahre zu alt, Gruppe "alt" 12 und 4 Jahre zu jung
        diff = np.array([2.0, 2.0, -12.0, -4.0])
        rows = group_stats(diff, ["jung", "jung", "alt", "alt"])
        stats = {label: (n, s) for label, n, s in rows}
        self.assertEqual(stats["jung"][0], 2)
        self.assertAlmostEqual(stats["jung"][1]["Vorzeichen"], 2.0)
        self.assertAlmostEqual(stats["alt"][1]["MAE"], 8.0)
        self.assertAlmostEqual(stats["alt"][1]["Vorzeichen"], -8.0)
        self.assertAlmostEqual(stats["alt"][1]["Ab_10"], 0.5)

    def test_altersbereinigt(self):
        # A: 30 junge (Fehler 2), 10 mittel (4), 10 alte (8). B: nur 10 junge, dafür 30 alte, aber
        # in jedem Bereich gleich genau wie A. Ohne Bereinigung wirkt B ungenauer, bereinigt gleich.
        ages = np.array([20] * 30 + [40] * 10 + [70] * 10 + [20] * 10 + [40] * 10 + [70] * 30)
        diff = np.array([2.0] * 30 + [4.0] * 10 + [8.0] * 10 + [2.0] * 10 + [4.0] * 10 + [8.0] * 30)
        labels = ["A"] * 50 + ["B"] * 50
        raw = {label: s["MAE"] for label, _, s in group_stats(diff, labels)}
        adjusted = {label: s["MAE"] for label, _, s in age_adjusted(diff, ages, labels)}
        self.assertLess(raw["A"], raw["B"])
        self.assertAlmostEqual(adjusted["A"], adjusted["B"])

    def test_altersbereinigt_zu_wenige_bilder(self):
        # B hat nur 5 Bilder ab 60, das ist zu unsicher, B fällt weg
        ages = np.array([20] * 20 + [40] * 20 + [70] * 20 + [20] * 20 + [40] * 20 + [70] * 5)
        diff = np.ones(len(ages))
        labels = ["A"] * 60 + ["B"] * 45
        self.assertEqual([label for label, _, _ in age_adjusted(diff, ages, labels)], ["A"])


if __name__ == "__main__":
    unittest.main()
