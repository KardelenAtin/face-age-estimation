"""ResNet-50 für die Altersschätzung, in zwei Varianten (Regression und DEX).

Regression: 1 Ausgang, das Netz sagt direkt das Alter voraus (Loss: L1).
DEX: 101 Ausgänge (Alter 0 bis 100 als Klassen, Loss: Cross-Entropy), das Alter ist
der Erwartungswert über die Softmax-Wahrscheinlichkeiten.
Quelle DEX: Rothe, Timofte, Van Gool: Deep EXpectation of Apparent Age from a Single
Image, ICCV Workshops 2015.
"""
import torch
from torch import nn
from torchvision import models

NUM_CLASSES = 101  # Alter 0 bis 100


def build_model(mode, pretrained=True):
    """Gibt ein ResNet-50 zurück, dessen letzte Schicht zum Modus passt."""
    if mode not in ("regression", "dex"):
        raise ValueError(f"Unbekannter Modus: {mode}")

    # Transfer Learning: ImageNet-Gewichte laden, nur die letzte Schicht tauschen
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    n_out = 1 if mode == "regression" else NUM_CLASSES
    model.fc = nn.Linear(model.fc.in_features, n_out)
    return model


def get_loss(mode):
    if mode == "regression":
        return nn.L1Loss()  # mittlerer absoluter Fehler, passt direkt zum MAE
    return nn.CrossEntropyLoss()  # Klasse = Alter (0 bis 100)


def age_targets(ages, mode):
    """Zielwerte für den Loss. Bei DEX wird das Alter auf 0 bis 100 begrenzt."""
    if mode == "regression":
        return ages
    return ages.round().clamp(0, NUM_CLASSES - 1).long()


def predict_age(output, mode):
    """Wandelt die Modellausgabe in ein Alter (float) um, Form (batch,)."""
    if mode == "regression":
        return output.squeeze(1)
    probs = torch.softmax(output, dim=1)
    classes = torch.arange(NUM_CLASSES, device=output.device, dtype=probs.dtype)
    return (probs * classes).sum(dim=1)  # Erwartungswert über die Klassen


if __name__ == "__main__":
    # kurzer Formtest mit zufälligen Bildern, ohne Gewichte zu laden
    torch.manual_seed(42)
    x = torch.randn(2, 3, 224, 224)
    ages = torch.tensor([25.0, 116.0])
    for mode in ("regression", "dex"):
        model = build_model(mode, pretrained=False)
        out = model(x)
        loss = get_loss(mode)(out.squeeze(1) if mode == "regression" else out,
                              age_targets(ages, mode))
        print(f"{mode}: Ausgabe {tuple(out.shape)}, Alter {predict_age(out, mode).shape}, "
              f"Loss {loss.item():.3f}")
