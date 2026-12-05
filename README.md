# Quantum Computer Vision: Paper Notes & Local Experiment

## 1. What I Understand About Quantum Computer Vision
Quantum computer vision does not replace PyTorch or classical CNNs. Instead, it acts as a computational layer inside a vision pipeline. Because qubits can be entangled, a small quantum circuit (e.g., 4 qubits) lets its input features interact non-linearly at once while using very few trainable parameters. Since it is a general computational layer, the same design applies across different imaging domains without changing the core model.

## 2. What I Got From the Paper
**Paper:** *Quanvolutional Neural Networks: Powering Image Recognition with Quantum Circuits* (Henderson et al., 2019, `arXiv:1904.04767`)
- Because available qubits are limited, a full image cannot be fed into a quantum circuit all at once.
- The paper treats a 4-qubit quantum circuit like a classical `2x2` convolution filter: slide a `2x2` window across the image, encode the 4 pixel values into 4 qubits, apply entangling gates, and read out 4 feature channels.
- Running `quanvolution_demo.py` on a real `64x64` chest X-ray produces four `32x32` feature maps (`xray_4_quantum_maps.png`) that visibly separate lung regions, boundaries, and rib details.

## 3. What I Built and Tested
When replicating the 2019 paper, I noticed two practical issues:
1. The original paper kept the quantum circuit weights fixed and random rather than training them on the task.
2. Applying a circuit to every `2x2` patch of a `64x64` image requires 1,024 circuit calls per image.

To test a trainable and faster setup, I built a controlled PyTorch experiment on **PneumoniaMNIST-64** (4,708 training / 624 official test chest X-rays) where both models share the exact same CNN encoder, classifier head, optimizer, and seed, and only the 16-channel bottleneck changes:
- **Classical bottleneck (`16x16` Linear, 256 weights):** `91.51%` Test Accuracy | `90.52%` Macro-F1 (`38.9s`)
- **Hybrid Quantum bottleneck (4 parallel 4-qubit blocks sharing 16 weights):** `91.67%` Test Accuracy | `90.91%` Macro-F1 (`41.8s`)

Even with **16x fewer bottleneck weights**, the hybrid quantum model matched and slightly outperformed the classical bottleneck while converging much faster on Epoch 1 (`87.34%` vs. `39.26%`). An open question from this test is separating how much of the gain comes from quantum entanglement versus compact parameter regularization.

Alongside gate-based neural network layers (Paper 1), the other main side of quantum computer vision is discrete optimization. For example, **QuCOOP (CVPR 2025)** iteratively approximates non-quadratic 3D point cloud matching and alignment losses into local binary QUBO problems solvable via quantum annealing.

## 4. Files and How to Run
- `quantum_layer.py`: 4-qubit PyTorch layer (`FourQubitLayer`)
- `quanvolution_demo.py`: 2x2 sliding quanvolutional filter on a real chest X-ray
- `models.py`: `ClassicalCNN` and `HybridQuantumCNN`
- `train_eval.py`: trains and compares both models on `PneumoniaMNIST-64`

```bash
python3 quantum_layer.py
python3 quanvolution_demo.py
python3 models.py
python3 train_eval.py
```

## References
- F. Yan and S. E. Venegas-Andraca, [*Quantum Image Processing*](https://doi.org/10.1007/978-981-32-9331-1), Springer, 2020.
- M. Schuld and F. Petruccione, [*Machine Learning with Quantum Computers*](https://doi.org/10.1007/978-3-030-83098-4), 2nd ed., Springer, 2021.
- M. A. Nielsen and I. L. Chuang, [*Quantum Computation and Quantum Information*](https://doi.org/10.1017/CBO9780511976667), Cambridge University Press, 2010.
- M. Henderson et al., [*Quanvolutional Neural Networks: Powering Image Recognition with Quantum Circuits*](https://arxiv.org/abs/1904.04767), arXiv:1904.04767, 2019.
- N. Kuete Meli, V. Golyanik et al., [*QuCOOP: A Versatile Framework for Solving Composite and Binary-Parametrised Problems on Quantum Annealers*](https://arxiv.org/abs/2503.19718), CVPR 2025 (arXiv:2503.19718).
