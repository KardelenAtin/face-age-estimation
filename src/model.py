"""ResNet-50 oder EfficientNet-B0 für die Altersschätzung, als Regression, DEX oder CORAL.

Regression: 1 Ausgang, das Netz sagt direkt das Alter voraus (Loss: L1).
DEX: 101 Ausgänge (Alter 0 bis 100 als Klassen, Loss: Cross-Entropy), das Alter ist
der Erwartungswert über die Softmax-Wahrscheinlichkeiten.
Quelle DEX: Rothe, Timofte, Van Gool: Deep EXpectation of Apparent Age from a Single
Image, ICCV Workshops 2015.
CORAL: 100 Ja/Nein-Fragen "älter als k?" (k = 0 bis 99, Sigmoid + Binary-Cross-Entropy),
das Alter ist die Anzahl der Fragen mit "ja". Alle Fragen teilen sich die Gewichte und haben
nur einen eigenen Bias, dadurch passen die Antworten immer zusammen (nie "älter als 40: ja,
älter als 30: nein"). Quelle: Cao, Mirjalili, Raschka: Rank consistent ordinal regression
for neural networks with application to age estimation, Pattern Recognition Letters 2020
(nach dem Vorbild von CoralLayer und coral_loss aus github.com/Raschka-research-group/coral-pytorch).
Quelle EfficientNet: Tan, Le: EfficientNet: Rethinking Model Scaling for Convolutional
Neural Networks, ICML 2019. B0 ist die kleinste Variante (ca. 4 Mio. statt 24 Mio. Parameter wie ResNet-50).
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

NUM_CLASSES = 101  # Alter 0 bis 100
ARCHS = ["resnet50", "efficientnet_b0"]
MODES = ["regression", "dex", "coral"]


class CoralLayer(nn.Module):
    """Letzte Schicht für CORAL: ein gemeinsamer Gewichtsvektor, ein Bias pro Frage."""

    def __init__(self, in_features, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)  # für alle Fragen gleich
        # Startwerte fallend wie im CORAL-Repo: "älter als 0" anfangs am wahrscheinlichsten.
        # Beim Training werden sie mit init_bias durch Werte aus den Trainingsdaten ersetzt.
        self.bias = nn.Parameter(torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1))

    def init_bias(self, ages):
        """Startwerte aus den Trainingsdaten: Bias k = Logit des Anteils "älter als k".

        Mit den Startwerten oben (1,0 bis 0,01) liegen die 100 Schwellen zu eng beieinander.
        Mit Lernrate 1e-4 bewegen sie sich in 20 Epochen kaum (am 26.11. auf dem Server: Spanne
        nur 1 -> 2, Val-MAE 13, Overfit-Test gescheitert). So passen die Schwellen von Anfang an
        zur Altersverteilung (mit unserem Trainingsset ca. +9,2 bei "älter als 0" bis -6,6 bei
        "älter als 99"), das Netz muss nur noch lernen, pro Bild nach oben oder unten zu
        verschieben. +9,2 kommt von der Begrenzung auf 1 - 1e-4, weil UTKFace kein Bild mit
        Alter 0 hat.
        """
        targets = age_targets(torch.as_tensor(ages, dtype=torch.float32), "coral")
        share = targets.mean(dim=0).clamp(1e-4, 1 - 1e-4)  # Anteil "älter als k", nie genau 0 oder 1
        self.bias.data = torch.log(share / (1 - share))  # Logit, Umkehrung der Sigmoid-Funktion

    def forward(self, x):
        return self.fc(x) + self.bias  # Form (batch, 100), ein Logit pro Frage


def init_coral_bias(model, ages):
    """Setzt bei einem CORAL-Modell die Startwerte der Biases aus den Trainingsaltern."""
    for module in model.modules():
        if isinstance(module, CoralLayer):
            module.init_bias(ages)


def make_head(in_features, mode):
    """Neue letzte Schicht passend zum Modus."""
    if mode == "regression":
        return nn.Linear(in_features, 1)
    if mode == "dex":
        return nn.Linear(in_features, NUM_CLASSES)
    return CoralLayer(in_features)


def coral_loss(logits, levels):
    """Binary-Cross-Entropy für jede Frage, über die Fragen summiert, über den Batch gemittelt."""
    return F.binary_cross_entropy_with_logits(logits, levels, reduction="none").sum(dim=1).mean()


def build_model(mode, pretrained=True, arch="resnet50"):
    """Gibt das Netz zurück, dessen letzte Schicht zum Modus passt."""
    if mode not in MODES:
        raise ValueError(f"Unbekannter Modus: {mode}")

    # Transfer Learning: ImageNet-Gewichte laden, nur die letzte Schicht tauschen
    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = make_head(model.fc.in_features, mode)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        # classifier ist (Dropout, Linear), nur die Linear-Schicht tauschen, Dropout bleibt
        model.classifier[1] = make_head(model.classifier[1].in_features, mode)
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
    if mode == "dex":
        return nn.CrossEntropyLoss()  # Klasse = Alter (0 bis 100)
    return coral_loss


def age_targets(ages, mode):
    """Zielwerte für den Loss. Bei DEX und CORAL wird das Alter auf 0 bis 100 begrenzt."""
    if mode == "regression":
        return ages
    classes = ages.round().clamp(0, NUM_CLASSES - 1).long()
    if mode == "dex":
        return classes
    # CORAL: pro Frage k eine 1, wenn das Alter größer als k ist. Alter 3 -> 1, 1, 1, 0, 0, ...
    thresholds = torch.arange(NUM_CLASSES - 1, device=ages.device)
    return (classes.unsqueeze(1) > thresholds).float()


def predict_age(output, mode):
    """Wandelt die Modellausgabe in ein Alter (float) um, Form (batch,)."""
    if mode == "regression":
        return output.squeeze(1)
    if mode == "coral":
        # Anzahl der Fragen mit Wahrscheinlichkeit über 0,5 = Alter
        return (torch.sigmoid(output) > 0.5).sum(dim=1).float()
    probs = torch.softmax(output, dim=1)
    classes = torch.arange(NUM_CLASSES, device=output.device, dtype=probs.dtype)
    return (probs * classes).sum(dim=1)  # Erwartungswert über die Klassen


if __name__ == "__main__":
    # kurzer Formtest mit zufälligen Bildern, ohne Gewichte zu laden
    torch.manual_seed(42)
    x = torch.randn(2, 3, 224, 224)
    ages = torch.tensor([25.0, 116.0])
    for arch in ARCHS:
        for mode in MODES:
            model = build_model(mode, pretrained=False, arch=arch)
            out = model(x)
            loss = get_loss(mode)(out.squeeze(1) if mode == "regression" else out,
                                  age_targets(ages, mode))
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{arch} {mode}: Ausgabe {tuple(out.shape)}, Alter {predict_age(out, mode).shape}, "
                  f"Loss {loss.item():.3f}, Parameter {n_params:,}")
