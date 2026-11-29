"""Lightweight CBAM-Enhanced Attention U-Net for 8-channel Glacier Segmentation.

References:
    - Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net. MICCAI.
    - Oktay, O., et al. (2018). Attention U-Net: Learning Where to Look for the Pancreas.
    - Woo, S., et al. (2018). CBAM: Convolutional Block Attention Module. ECCV.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .cbam import CBAM


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive soft attention gate for U-Net skip connections (Oktay et al., 2018)."""

    def __init__(self, F_g: int, F_l: int, F_int: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class LightweightCBAMAttentionUNet(nn.Module):
    """Lightweight 8-channel Attention U-Net with CBAM skip refinement.

    Feature progression (default):
        Encoder: [16, 32, 64, 128]
        Bottleneck: 256
        Decoder: [128, 64, 32, 16] -> 1 logit channel
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 1,
        features: Sequence[int] = (16, 32, 64, 128),
        bottleneck_channels: int = 256,
        cbam_reduction: int = 8,
        cbam_spatial_kernel: int = 7,
    ) -> None:
        super().__init__()
        if len(features) != 4:
            raise ValueError(f"Expected 4 encoder feature stages, got {len(features)}")

        f1, f2, f3, f4 = features
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.enc1 = DoubleConv(in_channels, f1)
        self.enc2 = DoubleConv(f1, f2)
        self.enc3 = DoubleConv(f2, f3)
        self.enc4 = DoubleConv(f3, f4)

        # Bottleneck + CBAM refinement
        self.bottleneck = DoubleConv(f4, bottleneck_channels)
        self.bottleneck_cbam = CBAM(
            bottleneck_channels, reduction=cbam_reduction, kernel_size=cbam_spatial_kernel
        )

        # Decoder Stage 4
        self.up4 = nn.ConvTranspose2d(bottleneck_channels, f4, kernel_size=2, stride=2)
        self.att4 = AttentionGate(F_g=f4, F_l=f4, F_int=max(1, f4 // 2))
        self.cbam4 = CBAM(f4, reduction=cbam_reduction, kernel_size=cbam_spatial_kernel)
        self.dec4 = DoubleConv(f4 * 2, f4)

        # Decoder Stage 3
        self.up3 = nn.ConvTranspose2d(f4, f3, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=f3, F_l=f3, F_int=max(1, f3 // 2))
        self.cbam3 = CBAM(f3, reduction=cbam_reduction, kernel_size=cbam_spatial_kernel)
        self.dec3 = DoubleConv(f3 * 2, f3)

        # Decoder Stage 2
        self.up2 = nn.ConvTranspose2d(f3, f2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=f2, F_l=f2, F_int=max(1, f2 // 2))
        self.cbam2 = CBAM(f2, reduction=cbam_reduction, kernel_size=cbam_spatial_kernel)
        self.dec2 = DoubleConv(f2 * 2, f2)

        # Decoder Stage 1
        self.up1 = nn.ConvTranspose2d(f2, f1, kernel_size=2, stride=2)
        self.att1 = AttentionGate(F_g=f1, F_l=f1, F_int=max(1, f1 // 2))
        self.cbam1 = CBAM(f1, reduction=cbam_reduction, kernel_size=cbam_spatial_kernel)
        self.dec1 = DoubleConv(f1 * 2, f1)

        # Final 1x1 classifier head (returns raw logits for BCEWithLogitsLoss)
        self.head = nn.Conv2d(f1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck_cbam(self.bottleneck(self.pool(e4)))

        d4 = self.up4(b)
        s4 = self.cbam4(self.att4(g=d4, x=e4))
        d4 = self.dec4(torch.cat([s4, d4], dim=1))

        d3 = self.up3(d4)
        s3 = self.cbam3(self.att3(g=d3, x=e3))
        d3 = self.dec3(torch.cat([s3, d3], dim=1))

        d2 = self.up2(d3)
        s2 = self.cbam2(self.att2(g=d2, x=e2))
        d2 = self.dec2(torch.cat([s2, d2], dim=1))

        d1 = self.up1(d2)
        s1 = self.cbam1(self.att1(g=d1, x=e1))
        d1 = self.dec1(torch.cat([s1, d1], dim=1))

        return self.head(d1)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def plot_architecture_diagram(out_path: str, param_count: int) -> None:
    """Render a clean architectural diagram of the Lightweight CBAM Attention U-Net."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f1fa", ec="#1f5a99", lw=1.5, fs=8.5):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111")

    def arrow(x1, y1, x2, y2, color="#333333", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1.4, linestyle=ls))

    ax.text(
        7.0, 7.85,
        f"Lightweight 8-Channel CBAM-Enhanced Attention U-Net ({param_count:,} Trainable Parameters)",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0f2d4a",
    )
    ax.text(
        7.0, 7.45,
        "Channel progression: [16, 32, 64, 128] -> Bottleneck 256 (vs. Original 31,037,761 params [64, 128, 256, 512, 1024])",
        ha="center", va="center", fontsize=9.5, color="#444444",
    )

    # Input & Encoders
    box(0.4, 6.0, 1.9, 0.9, "Input Tensor\n[8, 256, 256]\n6 Bands + NDSI/NDVI", fc="#eef7ee", ec="#2e7d32")
    box(0.4, 4.7, 1.9, 0.85, "Encoder 1\nDoubleConv(8->16)\n[16, 256, 256]", fc="#dcebfa", ec="#1565c0")
    box(1.1, 3.5, 1.9, 0.85, "Encoder 2\nDoubleConv(16->32)\n[32, 128, 128]", fc="#dcebfa", ec="#1565c0")
    box(2.0, 2.3, 1.9, 0.85, "Encoder 3\nDoubleConv(32->64)\n[64, 64, 64]", fc="#dcebfa", ec="#1565c0")
    box(3.0, 1.1, 1.9, 0.85, "Encoder 4\nDoubleConv(64->128)\n[128, 32, 32]", fc="#dcebfa", ec="#1565c0")

    # Bottleneck
    box(5.8, 0.45, 2.4, 0.95, "Bottleneck + CBAM\nDoubleConv(128->256)\n[256, 16, 16]", fc="#fdebd0", ec="#b9770e")

    # Attention Gate + CBAM Skip blocks
    box(5.9, 4.7, 2.2, 0.7, "AG-1 + CBAM-1\n(16 ch)", fc="#f4ecf7", ec="#7d3c98")
    box(5.9, 3.5, 2.2, 0.7, "AG-2 + CBAM-2\n(32 ch)", fc="#f4ecf7", ec="#7d3c98")
    box(5.9, 2.3, 2.2, 0.7, "AG-3 + CBAM-3\n(64 ch)", fc="#f4ecf7", ec="#7d3c98")
    box(5.9, 1.45, 2.2, 0.65, "AG-4 + CBAM-4 (128 ch)", fc="#f4ecf7", ec="#7d3c98", fs=8)

    # Decoders & Output
    box(9.1, 1.1, 2.0, 0.85, "Decoder 4\nUpConv + DoubleConv\n[128, 32, 32]", fc="#e8f8f5", ec="#117864")
    box(10.0, 2.3, 2.0, 0.85, "Decoder 3\nUpConv + DoubleConv\n[64, 64, 64]", fc="#e8f8f5", ec="#117864")
    box(10.9, 3.5, 2.0, 0.85, "Decoder 2\nUpConv + DoubleConv\n[32, 128, 128]", fc="#e8f8f5", ec="#117864")
    box(11.6, 4.7, 2.0, 0.85, "Decoder 1\nUpConv + DoubleConv\n[16, 256, 256]", fc="#e8f8f5", ec="#117864")
    box(11.6, 6.0, 2.0, 0.9, "Output Head\n1x1 Conv -> Sigmoid\n[1, 256, 256]", fc="#fdedec", ec="#c0392b")

    # Down arrows
    arrow(1.35, 6.0, 1.35, 5.55)
    arrow(1.5, 4.7, 1.9, 4.35)
    arrow(2.3, 3.5, 2.7, 3.15)
    arrow(3.2, 2.3, 3.7, 1.95)
    arrow(4.9, 1.4, 5.8, 1.0)

    # Up arrows
    arrow(8.2, 0.95, 9.1, 1.4)
    arrow(10.2, 1.95, 10.6, 2.3)
    arrow(11.1, 3.15, 11.5, 3.5)
    arrow(12.0, 4.35, 12.3, 4.7)
    arrow(12.6, 5.55, 12.6, 6.0)

    # Skip connections
    arrow(2.3, 5.05, 5.9, 5.05, color="#7d3c98", ls="--")
    arrow(8.1, 5.05, 11.6, 5.05, color="#7d3c98")
    arrow(3.0, 3.85, 5.9, 3.85, color="#7d3c98", ls="--")
    arrow(8.1, 3.85, 10.9, 3.85, color="#7d3c98")
    arrow(3.9, 2.65, 5.9, 2.65, color="#7d3c98", ls="--")
    arrow(8.1, 2.65, 10.0, 2.65, color="#7d3c98")
    arrow(4.9, 1.75, 5.9, 1.75, color="#7d3c98", ls="--")
    arrow(8.1, 1.75, 9.1, 1.55, color="#7d3c98")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

