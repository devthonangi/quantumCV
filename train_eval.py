"""
Trains and compares ClassicalCNN (256 bottleneck weights) against
HybridQuantumCNN (16 shared quantum weights) on PneumoniaMNIST-64.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ClassicalCNN, HybridQuantumCNN


def load_data():
    data = np.load("data/pneumoniamnist_64.npz")
    X_train = (data["train_images"].astype(np.float32) / 255.0)[:, None, :, :]
    y_train = data["train_labels"].squeeze().astype(np.int64)
    X_test = (data["test_images"].astype(np.float32) / 255.0)[:, None, :, :]
    y_test = data["test_labels"].squeeze().astype(np.int64)
    return X_train, y_train, X_test, y_test


def macro_f1(preds, targets):
    f1s = []
    for c in (0, 1):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        f1s.append((2.0 * tp) / (2.0 * tp + fp + fn + 1e-8))
    return float(np.mean(f1s) * 100.0)


def train_and_evaluate(name, model, X_tr, y_tr, X_te, y_te, epochs=10, lr=0.003):
    print(f"\n--- {name} ---")
    t0 = time.time()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=64,
        shuffle=True,
    )
    X_te_t = torch.from_numpy(X_te)

    n0, n1 = float(np.sum(y_tr == 0)), float(np.sum(y_tr == 1))
    class_weights = torch.tensor([len(y_tr) / (2.0 * n0), len(y_tr) / (2.0 * n1)], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc, best_f1 = 0.0, 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_te_t).argmax(dim=1).numpy()
        acc = float(np.mean(preds == y_te) * 100.0)
        f1 = macro_f1(preds, y_te)
        if acc >= best_acc:
            best_acc, best_f1 = acc, f1
        print(f"  Epoch {epoch:2d}/{epochs} | Loss: {running_loss / len(X_tr):.4f} | Test Acc: {acc:5.2f}% | Macro-F1: {f1:5.2f}%")

    elapsed = time.time() - t0
    print(f"Done ({elapsed:.1f}s) -> Best Test Acc: {best_acc:.2f}% | Best Macro-F1: {best_f1:.2f}%")
    return best_acc, best_f1, elapsed


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = load_data()
    print(f"PneumoniaMNIST-64: {len(X_tr):,} train / {len(X_te):,} official test scans")

    torch.manual_seed(42)
    np.random.seed(42)
    c_acc, c_f1, c_time = train_and_evaluate("Classical CNN (256 bottleneck weights)", ClassicalCNN(), X_tr, y_tr, X_te, y_te)

    torch.manual_seed(42)
    np.random.seed(42)
    q_acc, q_f1, q_time = train_and_evaluate("Hybrid Quantum CNN (16 shared weights)", HybridQuantumCNN(), X_tr, y_tr, X_te, y_te)

    print("\n" + "=" * 68)
    print("COMPARISON ON 624 OFFICIAL TEST SCANS")
    print("=" * 68)
    print(f"Classical (256 weights) : Acc = {c_acc:5.2f}% | Macro-F1 = {c_f1:5.2f}% | {c_time:.1f}s")
    print(f"Quantum   ( 16 weights) : Acc = {q_acc:5.2f}% | Macro-F1 = {q_f1:5.2f}% | {q_time:.1f}s")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    x = np.arange(2)
    w = 0.32
    b1 = ax.bar(x - w / 2, [c_acc, c_f1], width=w, color="#4C72B0", label="Classical (256 weights)")
    b2 = ax.bar(x + w / 2, [q_acc, q_f1], width=w, color="#059669", label="Quantum (16 shared weights)")
    ax.set_ylim(80, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(["Test Accuracy (%)", "Macro-F1 (%)"])
    ax.set_title("PneumoniaMNIST-64 Test Results (624 Scans)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig("experiment_results.png", dpi=160)
    print("Saved -> experiment_results.png")
