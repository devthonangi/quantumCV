"""
Classical CNN baseline and Hybrid Quantum CNN with matched encoder and head.
Only the 16-channel bottleneck differs:
  - ClassicalCNN     : 16x16 linear layer (256 weights)
  - HybridQuantumCNN : 4 parallel 4-qubit blocks sharing 16 weights cyclically
"""

import torch
import torch.nn as nn

from quantum_layer import FourQubitLayer


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x)


class ClassicalCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.encoder = CNNEncoder()
        self.bottleneck = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Tanh())
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.classifier(self.bottleneck(z))


class HybridQuantumCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.encoder = CNNEncoder()
        self.q_layer = FourQubitLayer(n_layers=2)
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x):
        z = self.encoder(x)
        q_chunks = []
        for i in range(4):
            chunk = z[:, 4 * i : 4 * (i + 1)]
            shifted_w = torch.roll(self.q_layer.weights, shifts=i, dims=1)
            q_chunks.append(self.q_layer(chunk, weights=shifted_w))
        return self.classifier(torch.cat(q_chunks, dim=1))


if __name__ == "__main__":
    c_model = ClassicalCNN()
    q_model = HybridQuantumCNN()
    x = torch.randn(8, 1, 64, 64)
    c_params = sum(p.numel() for p in c_model.bottleneck.parameters())
    q_params = sum(p.numel() for p in q_model.q_layer.parameters())
    print("Classical output      :", tuple(c_model(x).shape), "| bottleneck weights:", c_params)
    print("Hybrid Quantum output :", tuple(q_model(x).shape), "| bottleneck weights:", q_params)
