"""Kleine Tests ohne Daten und ohne Checkpoints, laufen in der CI bei jedem Pull Request.

Start: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

# die Dateien in src/ importieren sich gegenseitig ohne Paketnamen, darum src/ in den Suchpfad
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset import IMG_SIZE, make_split, make_transform, parse_name  # noqa: E402
from model import NUM_CLASSES, age_targets, build_model, predict_age  # noqa: E402
from predict import age_range  # noqa: E402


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
        torch.manual_seed(42)
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        for mode, n_out in [("regression", 1), ("dex", NUM_CLASSES)]:
            model = build_model(mode, pretrained=False).eval()
            with torch.no_grad():
                out = model(x)
            self.assertEqual(tuple(out.shape), (2, n_out))
            self.assertEqual(tuple(predict_age(out, mode).shape), (2,))

    def test_dex_alter_zwischen_0_und_100(self):
        # Erwartungswert über Klassen 0 bis 100 kann nicht außerhalb liegen
        out = torch.randn(4, NUM_CLASSES) * 10
        ages = predict_age(out, "dex")
        self.assertTrue(((ages >= 0) & (ages <= 100)).all())

    def test_dex_ziele_begrenzt(self):
        targets = age_targets(torch.tensor([0.0, 25.4, 116.0]), "dex")
        self.assertEqual(targets.tolist(), [0, 25, 100])


class TestAgeRange(unittest.TestCase):
    def test_spanne_enthaelt_alter_und_bleibt_in_0_bis_100(self):
        for age in [0, 3, 25, 50, 90, 100]:
            low, high = age_range(age)
            self.assertTrue(0 <= low <= age <= high <= 100, age)

    def test_spanne_waechst_mit_dem_alter(self):
        width = [age_range(a)[1] - age_range(a)[0] for a in (5, 25, 65)]
        self.assertTrue(width[0] < width[1] < width[2], width)


if __name__ == "__main__":
    unittest.main()
