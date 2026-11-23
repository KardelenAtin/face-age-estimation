"""ResNet-50 oder EfficientNet-B0 für die Altersschätzung, jeweils als Regression oder DEX.

Regression: 1 Ausgang, das Netz sagt direkt das Alter voraus (Loss: L1).
DEX: 101 Ausgänge (Alter 0 bis 100 als Klassen, Loss: Cross-Entropy), das Alter ist
der Erwartungswert über die Softmax-Wahrscheinlichkeiten.
Quelle DEX: Rothe, Timofte, Van Gool: Deep EXpectation of Apparent Age from a Single
Image, ICCV Workshops 2015.
Quelle EfficientNet: Tan, Le: EfficientNet: Rethinking Model Scaling for Convolutional
Neural Networks, ICML 2019. B0 ist die kleinste Variante (ca. 4 Mio. statt 24 Mio. Parameter wie ResNet-50).
"""
import torch
from torch import nn
from torchvision import models

NUM_CLASSES = 101  # Alter 0 bis 100
ARCHS = ["resnet50", "efficientnet_b0"]


def build_model(mode, pretrained=True, arch="resnet50"):
    """Gibt das Netz zurück, dessen letzte Schicht zum Modus passt."""
    if mode not in ("regression", "dex"):
        raise ValueError(f"Unbekannter Modus: {mode}")
    n_out = 1 if mode == "regression" else NUM_CLASSES

    # Transfer Learning: ImageNet-Gewichte laden, nur die letzte Schicht tauschen
    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_out)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        # classifier ist (Dropout, Linear), nur die Linear-Schicht tauschen, Dropout bleibt
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_out)
    else:
        raise ValueError(f"Unbekannte Architektur: {arch}")
    return model


def model_name(mode, arch="resnet50"):
    """Anfang des Dateinamens. ResNet-50 ohne Zusatz, damit die alten Checkpoints
    (regression_best.pt, dex_best.pt) weiter passen."""
    return mode if arch == "resnet50" else f"{arch}_{mode}"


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
    for arch in ARCHS:
        for mode in ("regression", "dex"):
            model = build_model(mode, pretrained=False, arch=arch)
            out = model(x)
            loss = get_loss(mode)(out.squeeze(1) if mode == "regression" else out,
                                  age_targets(ages, mode))
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{arch} {mode}: Ausgabe {tuple(out.shape)}, Alter {predict_age(out, mode).shape}, "
                  f"Loss {loss.item():.3f}, Parameter {n_params:,}")
