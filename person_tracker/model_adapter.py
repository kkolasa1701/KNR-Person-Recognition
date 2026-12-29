import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import config


class FallbackGridNet(nn.Module):
    """Lekki model zastępczy na MobileNetV3-Small -> wyjście (B, 5, GRID_H, GRID_W)."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features  # stride 32, 576 kanałów
        self.head = nn.Sequential(
            nn.Conv2d(576, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 5, kernel_size=1),  # [obj, dx, dy, w, h]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class ModelAdapter(nn.Module):
    """
      - Wejście:  (B, 3, IMG_HEIGHT, IMG_WIDTH), RGB, float32 w zakresie [0.0, 1.0]
      - Wyjście:  (B, 5, GRID_H, GRID_W) -> kanały [obj, dx, dy, w, h]
    """
    def __init__(self, inner_model: nn.Module):
        super().__init__()
        self.inner = inner_model
        # Zarejestrowane jako bufory -> trafiają automatycznie do GPU i grafu ONNX
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if config.USE_IMAGENET_NORM:
            x = (x - self.mean) / self.std

        out = self.inner(x)
        # Miejsce na poprawki względem samej sieci

        return out