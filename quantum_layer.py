"""
4-qubit variational quantum layer implemented in PyTorch.
Encodes 4 normalized inputs into a 16-state complex statevector, applies
parameterized Ry/Rz rotations with ring CNOT entanglement, and measures
Pauli-Z expectation values in [-1, 1].
"""

import torch
import torch.nn as nn


class FourQubitLayer(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        # Trainable rotation angles: (n_layers, 4 qubits, 2 angles: Ry and Rz)
        self.weights = nn.Parameter(torch.randn(n_layers, 4, 2) * 0.5)

        # Ring CNOT index permutations in 2^4 = 16 basis states (0->1, 1->2, 2->3, 3->0)
        cnot_swaps = []
        for ctrl in range(4):
            tgt = (ctrl + 1) % 4
            swap = [i ^ (1 << (3 - tgt)) if ((i >> (3 - ctrl)) & 1) else i for i in range(16)]
            cnot_swaps.append(swap)
        self.register_buffer("cnot_swaps", torch.tensor(cnot_swaps, dtype=torch.long))

        # Pauli-Z eigenvalues (+1 if qubit bit is 0, -1 if 1)
        z_signs = torch.zeros(4, 16)
        for q in range(4):
            for i in range(16):
                z_signs[q, i] = 1.0 if ((i >> (3 - q)) & 1) == 0 else -1.0
        self.register_buffer("z_signs", z_signs)

    def forward(self, x_4d, weights=None):
        if weights is None:
            weights = self.weights
        B = x_4d.shape[0]

        # Angle encoding: Ry(pi * x_k)|0> = [cos(pi*x_k/2), sin(pi*x_k/2)]
        half_angle = 0.5 * torch.pi * x_4d
        cos_a, sin_a = torch.cos(half_angle), torch.sin(half_angle)
        q0 = torch.stack([cos_a[:, 0], sin_a[:, 0]], dim=1)
        q1 = torch.stack([cos_a[:, 1], sin_a[:, 1]], dim=1)
        q2 = torch.stack([cos_a[:, 2], sin_a[:, 2]], dim=1)
        q3 = torch.stack([cos_a[:, 3], sin_a[:, 3]], dim=1)

        # Joint 4-qubit statevector of shape (B, 2, 2, 2, 2)
        state = torch.einsum("bi,bj,bk,bl->bijkl", q0, q1, q2, q3)
        state = torch.complex(state, torch.zeros_like(state))

        # Parameterized single-qubit rotations + ring CNOT entanglement
        for layer in range(weights.shape[0]):
            for q in range(4):
                theta = weights[layer, q, 0]
                phi = weights[layer, q, 1]
                c, s = torch.cos(0.5 * theta), torch.sin(0.5 * theta)
                s0, s1 = state.select(q + 1, 0), state.select(q + 1, 1)
                r0 = c * s0 - s * s1
                r1 = s * s0 + c * s1
                p0 = torch.complex(torch.cos(-0.5 * phi), torch.sin(-0.5 * phi))
                p1 = torch.complex(torch.cos(0.5 * phi), torch.sin(0.5 * phi))
                state = torch.stack([p0 * r0, p1 * r1], dim=q + 1)

            flat = state.reshape(B, 16)
            for k in range(4):
                flat = flat[:, self.cnot_swaps[k]]
            state = flat.reshape(B, 2, 2, 2, 2)

        # Pauli-Z expectation measurement -> (B, 4) in [-1, 1]
        flat = state.reshape(B, 16)
        probs = flat.real ** 2 + flat.imag ** 2
        return probs @ self.z_signs.T


if __name__ == "__main__":
    torch.manual_seed(7)
    layer = FourQubitLayer(n_layers=2)
    patch = torch.tensor([[0.9, 0.8, 0.1, 0.2]])
    out = layer(patch)
    print("Input 2x2 patch  :", patch[0].tolist())
    print("Quantum output   :", [round(v, 4) for v in out[0].tolist()])
    print("Trainable weights:", sum(p.numel() for p in layer.parameters()))
