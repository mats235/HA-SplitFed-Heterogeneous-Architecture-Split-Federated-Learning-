"""
models.py — Heterogeneous client models + Multi-Head server for HA-SplitFed

Client architectures (all different):
  - ResNet-8       → Client 0 (CIFAR-10, fast device)
  - MobileNet-lite → Client 2 (SVHN, medium device)
  - SimpleCNN      → Client 1 (MNIST, slow device)

Each client model is split at a cut layer.
Server has one head per client architecture + shared backbone + classifier.

Input normalization: all datasets resized to [B, 3, 32, 32] in data_utils.py
so each client model receives the same spatial size but learns different features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from common.config import SHARED_EMBEDDING_DIM, NUM_CLASSES


# ═══════════════════════════════════════════════════════════════════════════════
#  CLIENT MODELS
#  Each has a split() method that returns (client_part, server_part_info)
#  cut_layer controls where the model is split
# ═══════════════════════════════════════════════════════════════════════════════

# ── ResNet-8 Client (for CIFAR-10, fast device) ───────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.skip  = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.skip(x))


class ResNetClient(nn.Module):
    """
    ResNet-14 (wider) split into client portion.
    cut_layer: 1 → after block1, 2 → after block2, 3 → after block3
    Input: [B, 3, 32, 32]
    """
    def __init__(self, cut_layer: int = 2):
        super().__init__()
        assert 1 <= cut_layer <= 3
        self.cut_layer = cut_layer

        self.stem   = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU()
        )                                                # → [B, 32, 32, 32]
        self.block1 = ResidualBlock(32,  64, stride=2)  # → [B, 64,  16, 16]
        if cut_layer >= 2:
            self.block2 = ResidualBlock(64,  128, stride=2) # → [B, 128, 8, 8]
        if cut_layer >= 3:
            self.block3 = ResidualBlock(128, 256, stride=2) # → [B, 256, 4, 4]

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        if self.cut_layer >= 2:
            x = self.block2(x)
        if self.cut_layer >= 3:
            x = self.block3(x)
        return x

    def output_channels(self):
        return {1: 64, 2: 128, 3: 256}[self.cut_layer]


# ── MobileNet-lite Client (for SVHN, medium device) ───────────────────────────

class DepthwiseSeparable(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride,
                            padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.pw(self.dw(x))))


class MobileNetClient(nn.Module):
    """
    MobileNet-lite split into client portion.
    cut_layer: 1 → after dw1, 2 → after dw2, 3 → after dw3
    Input: [B, 3, 32, 32]
    """
    def __init__(self, cut_layer: int = 2):
        super().__init__()
        assert 1 <= cut_layer <= 3
        self.cut_layer = cut_layer

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU()
        )                                               # → [B, 32, 32, 32]
        self.dw1  = DepthwiseSeparable(32, 64, stride=2)   # → [B, 64, 16, 16]
        if cut_layer >= 2:
            self.dw2 = DepthwiseSeparable(64, 128, stride=2)  # → [B, 128, 8, 8]
        if cut_layer >= 3:
            self.dw3 = DepthwiseSeparable(128, 128, stride=2) # → [B, 128, 4, 4]

    def forward(self, x):
        x = self.stem(x)
        x = self.dw1(x)
        if self.cut_layer >= 2:
            x = self.dw2(x)
        if self.cut_layer >= 3:
            x = self.dw3(x)
        return x

    def output_channels(self):
        return {1: 64, 2: 128, 3: 128}[self.cut_layer]


# ── SimpleCNN Client (for MNIST, slow device) ─────────────────────────────────

class SimpleCNNClient(nn.Module):
    """
    Simple 2-block CNN split into client portion.
    cut_layer: 1 → after conv1, 2 → after conv2
    Input: [B, 3, 32, 32]  (MNIST is converted to 3ch 32×32 in data_utils)
    """
    def __init__(self, cut_layer: int = 1):
        super().__init__()
        assert 1 <= cut_layer <= 2
        self.cut_layer = cut_layer

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2)
        )                                               # → [B, 32, 16, 16]
        if cut_layer >= 2:
            self.conv2 = nn.Sequential(
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
                nn.ReLU(), nn.MaxPool2d(2)
            )                                           # → [B, 64, 8, 8]

    def forward(self, x):
        x = self.conv1(x)
        if self.cut_layer >= 2:
            x = self.conv2(x)
        return x

    def output_channels(self):
        return {1: 32, 2: 64}[self.cut_layer]


# ── Client model factory ──────────────────────────────────────────────────────

def get_client_model(arch: str, cut_layer: int) -> nn.Module:
    if arch == "resnet":
        return ResNetClient(cut_layer)
    elif arch == "mobilenet":
        return MobileNetClient(cut_layer)
    elif arch == "simplecnn":
        return SimpleCNNClient(cut_layer)
    raise ValueError(f"Unknown architecture: {arch}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SERVER — Multi-Head + Shared Backbone + Classifier
# ═══════════════════════════════════════════════════════════════════════════════

class ServerHead(nn.Module):
    """
    Per-client head on the server side.
    Receives smashed data from one specific client architecture,
    projects to embed_dim, and outputs final class logits.

    Each head is fully independent — no shared backbone — so each
    architecture trains without gradient interference from other tasks.
    Uses Global Average Pooling to handle any spatial size gracefully.
    """
    def __init__(self, in_channels: int,
                 embed_dim: int = SHARED_EMBEDDING_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.gap        = nn.AdaptiveAvgPool2d(1)    # any spatial → [B, 128, 1, 1]
        self.proj       = nn.Linear(128, embed_dim)
        self.dropout    = nn.Dropout(0.3)
        self.classifier = nn.Linear(embed_dim, NUM_CLASSES)

    def forward(self, x):
        x = self.conv(x)           # [B, in_ch, H, W] → [B, 128, H, W]
        x = self.gap(x)            # → [B, 128, 1, 1]
        x = x.view(x.size(0), -1)  # → [B, 128]
        x = self.dropout(F.relu(self.proj(x)))  # → [B, embed_dim]
        return self.classifier(x)  # → [B, NUM_CLASSES]


class SharedBackbone(nn.Module):
    """
    Shared backbone — receives 128-d embeddings from any head.
    This is the ONLY part that gets FedProx-averaged across clients.
    """
    def __init__(self, embed_dim: int = SHARED_EMBEDDING_DIM,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc1        = nn.Linear(embed_dim, 64)
        self.relu       = nn.ReLU()
        self.dropout    = nn.Dropout(0.3)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        return self.classifier(x)


class MultiHeadServer(nn.Module):
    """
    Full server model:
      - One ServerHead per client architecture (resnet, mobilenet, simplecnn)
      - One SharedBackbone for all clients
      - Dynamic head creation: new dataset/arch → new head auto-created

    Head weights  → NOT aggregated (stay on server)
    Backbone weights → aggregated via FedProx after each round
    """
    def __init__(self):
        super().__init__()
        # Heads registry — keyed by architecture name
        self.heads    = nn.ModuleDict()
        self.backbone = SharedBackbone()

    def register_head(self, arch: str, in_channels: int):
        """Create or update head if in_channels changed (UCB may change cut layer)."""
        needs_update = (
            arch not in self.heads or
            self.heads[arch].conv[0].in_channels != in_channels
        )
        if needs_update:
            self.heads[arch] = ServerHead(in_channels)
            print(f"[Server] Head updated arch='{arch}' in_channels={in_channels}")

    def forward(self, smashed: torch.Tensor, arch: str) -> torch.Tensor:
        """
        Forward pass for a specific client's smashed data.
        smashed: [B, C, H, W]  — activations from client cut layer
        arch:    str            — which head to route through

        Each head outputs logits directly (no shared backbone), so
        CIFAR/MNIST/SVHN gradients never interfere with each other.
        """
        if arch not in self.heads:
            raise KeyError(f"No head registered for arch='{arch}'. "
                           f"Call register_head() first.")
        return self.heads[arch](smashed)      # → [B, NUM_CLASSES]

    def get_backbone_state(self) -> dict:
        return self.backbone.state_dict()

    def load_backbone_state(self, state_dict: dict):
        """Load only matching backbone keys — ignores client-side or mismatched keys."""
        backbone_keys = set(self.backbone.state_dict().keys())
        filtered = {k: v for k, v in state_dict.items()
                    if k in backbone_keys and
                    v.shape == self.backbone.state_dict()[k].shape}
        if filtered:
            self.backbone.load_state_dict(filtered, strict=False)
