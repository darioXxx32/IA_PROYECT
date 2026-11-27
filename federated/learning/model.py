"""Selectable CNN architectures used by the farm training prototype."""
import torch.nn as nn


class LeafCNN(nn.Module):
    """Compact CNN used for quick CPU pilots and compatible FL aggregation."""
    def __init__(self, num_classes: int, width: int = 1):
        super().__init__()
        if width not in (1, 2):
            raise ValueError("LeafCNN width must be 1 or 2")
        c1, c2, c3 = 16 * width, 32 * width, 48 * width
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(c3, num_classes)

    def forward(self, inputs):
        return self.classifier(self.features(inputs).flatten(1))


class LeafCNNWide(LeafCNN):
    """Wider CNN variant; its tensor shapes differ from LeafCNN and require all farms to select it."""
    def __init__(self, num_classes: int):
        super().__init__(num_classes, width=2)


ARCHITECTURES = {
    "leaf_cnn": LeafCNN,
    "leaf_cnn_wide": LeafCNNWide,
}


def build_model(architecture: str, num_classes: int) -> nn.Module:
    """Construct a model from the explicit experiment/farm architecture name."""
    try:
        model_class = ARCHITECTURES[architecture]
    except KeyError as exc:
        raise ValueError(f"unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}") from exc
    return model_class(num_classes)
