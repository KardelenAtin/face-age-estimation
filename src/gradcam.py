"""Grad-CAM: zeigt als Heatmap, welche Bildbereiche das geschätzte Alter nach oben treiben.

Quelle: Selvaraju et al.: Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization, ICCV 2017.

Beispiel (Bilder aus der Validierung, eins pro Altersgruppe, Ergebnis als PNG):
python src/gradcam.py --data-dir C:\\data\\utkface\\UTKFace --mode regression --out-dir C:\\data\\gradcam
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import IMG_SIZE, SEED, load_entries, make_split, make_transform
from model import build_model, predict_age
from train import MODELS_DIR

AGE_GROUPS = [(0, 9), (20, 29), (40, 49), (60, 69), (80, 89)]


def grad_cam(model, x, mode):
    """Gibt (geschätztes alter, heatmap) zurück. x hat die Form 1 x 3 x 224 x 224,
    die Heatmap ist 224 x 224 mit Werten von 0 bis 1."""
    saved = {}

    def forward_hook(module, inputs, output):
        saved["activations"] = output  # Merkmalskarten des letzten Faltungsblocks (2048 x 7 x 7)
        output.register_hook(lambda grad: saved.update(gradients=grad))

    # layer4 ist der letzte Faltungsblock des ResNet, danach kommen nur noch Pooling und fc
    hook = model.layer4.register_forward_hook(forward_hook)
    try:
        model.zero_grad()
        age = predict_age(model(x), mode)[0]  # bei DEX der Erwartungswert, also auch ein Alter
        age.backward()  # Gradient des Alters nach den Merkmalskarten
    finally:
        hook.remove()

    # Wichtigkeit jedes Kanals = mittlerer Gradient, dann gewichtete Summe der Merkmalskarten.
    # ReLU: nur Bereiche behalten, die das Alter erhöhen
    weights = saved["gradients"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * saved["activations"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return float(age.detach()), cam.detach().cpu().numpy()


def overlay(image_rgb, cam):
    """Legt die Heatmap halb durchsichtig über das Bild (rot = wichtig für das Alter)."""
    heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)  # OpenCV liefert BGR
    return np.uint8(0.55 * image_rgb + 0.45 * heat)


def label(image, text):
    """Schreibt einen Text auf einen weißen Streifen unter das Bild."""
    strip = np.full((28, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(strip, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 48, 79), 1, cv2.LINE_AA)
    return np.vstack([image, strip])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Ordner mit den UTKFace-Bildern")
    parser.add_argument("--mode", choices=["regression", "dex"], required=True)
    parser.add_argument("--out-dir", required=True, help="Ordner für das Ergebnisbild (außerhalb des Repos)")
    args = parser.parse_args()

    model = build_model(args.mode, pretrained=False)  # Gewichte kommen aus dem Checkpoint
    model.load_state_dict(torch.load(MODELS_DIR / f"{args.mode}_best.pt", map_location="cpu"))
    model.eval()  # BatchNorm im Auswertungsmodus, Gradienten brauchen wir trotzdem
    transform = make_transform(train=False)

    # nur Validierungsbilder, das Testset bleibt für die Endzahlen
    entries, _ = load_entries(args.data_dir)
    val = make_split(entries)["val"]
    rng = random.Random(SEED)

    rows = []
    for low, high in AGE_GROUPS:
        e = rng.choice([e for e in val if low <= e["age"] <= high])
        with Image.open(Path(args.data_dir) / e["file"]) as img:
            img = img.convert("RGB")
        x = transform(img).unsqueeze(0)
        age, cam = grad_cam(model, x, args.mode)
        image_rgb = np.array(img.resize((IMG_SIZE, IMG_SIZE)))
        rows.append(np.hstack([
            label(image_rgb, f"echt: {e['age']} Jahre"),
            label(overlay(image_rgb, cam), f"geschaetzt: {age:.0f} Jahre"),
        ]))
        print(f"{e['file']}: echt {e['age']}, geschätzt {age:.1f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"gradcam_{args.mode}.png"
    # cv2.imwrite kommt mit Umlauten im Pfad nicht klar, darum über PIL speichern
    Image.fromarray(np.vstack(rows)).save(out)
    print(f"Gespeichert: {out}")


if __name__ == "__main__":
    main()
