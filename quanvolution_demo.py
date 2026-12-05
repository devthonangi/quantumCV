"""
Replication of the 2x2 Quanvolutional layer from Henderson et al. (2019)
applied to a 64x64 chest X-ray from PneumoniaMNIST.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_layer import FourQubitLayer


class Quanv2d(nn.Module):
    """Applies a 4-qubit circuit over non-overlapping 2x2 image patches."""
    def __init__(self):
        super().__init__()
        self.q_layer = FourQubitLayer(n_layers=2)

    def forward(self, image):
        B, C, H, W = image.shape
        patches = image.unfold(2, 2, 2).unfold(3, 2, 2)
        h_out, w_out = patches.shape[2], patches.shape[3]
        q_out = self.q_layer(patches.reshape(B * h_out * w_out, 4))
        return q_out.reshape(B, h_out, w_out, 4).permute(0, 3, 1, 2)


if __name__ == "__main__":
    torch.manual_seed(7)
    data = np.load("data/pneumoniamnist_64.npz")
    xray = data["test_images"][0].astype(np.float32) / 255.0
    xray_tensor = torch.from_numpy(xray)[None, None, :, :]

    quanv = Quanv2d()
    with torch.no_grad():
        feature_maps = quanv(xray_tensor)[0].numpy()

    print("Input X-ray shape        :", tuple(xray_tensor.shape))
    print("Quantum feature map shape:", feature_maps.shape)

    fig, axes = plt.subplots(1, 5, figsize=(12, 2.6))
    axes[0].imshow(xray, cmap="gray")
    axes[0].set_title("Input X-Ray (64x64)")
    axes[0].axis("off")
    for ch in range(4):
        axes[ch + 1].imshow(feature_maps[ch], cmap="magma")
        axes[ch + 1].set_title(f"Channel {ch + 1} (32x32)")
        axes[ch + 1].axis("off")
    plt.tight_layout()
    plt.savefig("xray_4_quantum_maps.png", dpi=160)
    print("Saved -> xray_4_quantum_maps.png")
