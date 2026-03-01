"""
experiment.py
=============
Applied AI Security Research — Differential Privacy vs. Accuracy Ablation Study
Dataset : MNIST (60k train / 10k test)
Model   : MnistCNN (small Conv-based classifier)
Privacy : Opacus PrivacyEngine (gradient clipping + Gaussian noise)

Install:
    pip install torch torchvision opacus matplotlib

Run:
    python experiment.py

Outputs:
    results.json       — raw epsilon → accuracy mapping
    tradeoff.png       — privacy/accuracy trade-off line chart
"""

import json
import math
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# CONFIGURATION
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE    = 256
EPOCHS        = 10
LR            = 1e-3
MAX_GRAD_NORM = 1.0   
DELTA         = 1e-5  

EPSILON_SWEEP = [1.0, 5.0, 10.0, 50.0, math.inf]


# MODEL
# Two conv blocks followed by two fully-connected layers.
# Kept intentionally small so a full sweep completes in ~10 minutes on CPU.
class MnistCNN(nn.Module):
    """Lightweight CNN for MNIST — compatible with Opacus (no BatchNorm)."""

    def __init__(self):
        super().__init__()
        # Opacus requires GroupNorm or no norm layers — BatchNorm is NOT supported.
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=8, stride=2, padding=3),  # → 14×14
            nn.ReLU(),
            nn.MaxPool2d(2, 1),                                     # → 13×13
            nn.Conv2d(16, 32, kernel_size=4, stride=2),             # → 5×5
            nn.ReLU(),
            nn.MaxPool2d(2, 1),                                     # → 4×4
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


# DATA LOADING
def get_loaders():
    """Download MNIST (once) and return fresh DataLoader instances."""
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST("./data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.MNIST("./data", train=False, download=True, transform=tfm)

    # drop_last=True required by Opacus (Poisson sampling needs uniform batches)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=1024,       shuffle=False)
    return train_loader, test_loader


# TRAINING HELPERS
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        criterion(model(images), labels).backward()
        optimizer.step()


def evaluate(model, loader) -> float:
    """Return test accuracy as a percentage."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            correct += (model(images).argmax(1) == labels).sum().item()
            total   += labels.size(0)
    return 100.0 * correct / total


# SINGLE EXPERIMENT RUN
def run_experiment(epsilon: float, train_loader, test_loader) -> float:
    """
    Train MnistCNN for EPOCHS epochs under privacy budget epsilon.
    epsilon = math.inf → baseline run, no DP engine attached.
    Returns final test accuracy (%).
    """
    model     = MnistCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    eps_label = "∞ (Baseline)" if math.isinf(epsilon) else str(epsilon)

    if not math.isinf(epsilon):
        try:
            from opacus import PrivacyEngine
        except ImportError:
            raise SystemExit(
                "\n[ERROR] Opacus not installed.\n"
                "Fix: pip install opacus\n"
            )

        privacy_engine = PrivacyEngine()
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module       = model,
            optimizer    = optimizer,
            data_loader  = train_loader,
            epochs       = EPOCHS,
            target_epsilon   = epsilon,
            target_delta     = DELTA,
            max_grad_norm    = MAX_GRAD_NORM,
        )
        print(f"  [ε={eps_label}]  σ = {optimizer.noise_multiplier:.4f}  "
              f"(C = {MAX_GRAD_NORM}, δ = {DELTA})")

        for epoch in range(1, EPOCHS + 1):
            train_one_epoch(model, train_loader, optimizer, criterion)
            eps_spent = privacy_engine.get_epsilon(DELTA)
            acc       = evaluate(model, test_loader)
            print(f"  [ε={eps_label}]  Epoch {epoch:02d}/{EPOCHS}  "
                  f"ε_spent={eps_spent:.3f}  Acc={acc:.2f}%")

    else:
        print(f"  [ε={eps_label}]  Training without DP noise.")
        for epoch in range(1, EPOCHS + 1):
            train_one_epoch(model, train_loader, optimizer, criterion)
            acc = evaluate(model, test_loader)
            print(f"  [ε={eps_label}]  Epoch {epoch:02d}/{EPOCHS}  Acc={acc:.2f}%")

    return evaluate(model, test_loader)


# PLOTTING
def plot_results(results: dict, out_path: str = "tradeoff.png"):
    """
    results : OrderedDict of {label: accuracy}
    Saves a dark-theme privacy/accuracy trade-off chart.
    """
    labels = list(results.keys())
    accs   = list(results.values())
    xs     = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.fill_between(xs, accs, alpha=0.12, color="#4d9fff")

    ax.plot(xs, accs, color="#4d9fff", lw=2.5, zorder=3)
    ax.scatter(xs, accs, color="#f0c040", s=80, zorder=4,
               edgecolors="#0d1117", linewidths=1.2)

    for xi, (lbl, acc) in enumerate(zip(labels, accs)):
        ax.annotate(f"{acc:.1f}%", xy=(xi, acc), xytext=(0, 13),
                    textcoords="offset points", ha="center",
                    fontsize=9.5, color="#e6edf3", fontweight="bold")

    ax.axvspan(1.6, 2.4, color="#f0b840", alpha=0.04, zorder=0)
    ax.axvline(x=2, color="#f0b840", lw=0.8, linestyle="--", alpha=0.35)
    ax.text(2, min(accs) - 2.2, "inflection\n≈ ε=10", ha="center",
            fontsize=8, color="#f0b840", alpha=0.65,
            fontfamily="monospace")

    # Axes
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, color="#8b949e", fontsize=10)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f%%"))
    ax.tick_params(axis="y", colors="#8b949e", labelsize=9)
    ax.set_xlim(-0.45, len(labels) - 0.55)
    ax.set_ylim(min(accs) - 5, 101)
    ax.yaxis.grid(True, color="#21262d", linestyle="--", lw=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_edgecolor("#30363d")

    ax.text(0, max(accs) + 1.5, "← HIGH PRIVACY / HEAVY NOISE",
            fontsize=8, color="#ff4d6a", alpha=0.75, fontfamily="monospace")
    ax.text(len(labels) - 1, max(accs) + 1.5, "LOW PRIVACY / LIGHT NOISE →",
            fontsize=8, color="#3ddc84", alpha=0.75,
            ha="right", fontfamily="monospace")

    # Labels & title
    ax.set_xlabel("Privacy Budget  ε  (→ higher = less private)",
                  color="#8b949e", fontsize=11, labelpad=10)
    ax.set_ylabel("Test Accuracy (%)", color="#8b949e", fontsize=11, labelpad=10)
    ax.set_title(
        "Differential Privacy vs. Model Accuracy  ·  MNIST CNN  ·  "
        "Opacus PrivacyEngine  ·  δ = 1×10⁻⁵",
        color="#e6edf3", fontsize=12, fontweight="bold", pad=14,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"\n[✓] Chart saved → {out_path}")

# MAIN — ablation loop
def main():
    print(f"\n{'='*60}")
    print(f"  DP vs. Accuracy Ablation  |  Device: {DEVICE.upper()}")
    print(f"  Epochs={EPOCHS}  Batch={BATCH_SIZE}  C={MAX_GRAD_NORM}  δ={DELTA}")
    print(f"{'='*60}\n")

    results      = {}
    results_meta = []

    for eps in EPSILON_SWEEP:
        label = "∞ (No DP)" if math.isinf(eps) else str(eps)
        print(f"\n{'─'*60}")
        print(f"  RUN  ε = {label}")
        print(f"{'─'*60}")

        train_loader, test_loader = get_loaders()
        final_acc = run_experiment(eps, train_loader, test_loader)

        results[label] = round(final_acc, 2)
        results_meta.append({
            "epsilon": None if math.isinf(eps) else eps,
            "epsilon_label": f"ε = {label}",
            "test_accuracy_pct": round(final_acc, 2),
        })
        print(f"\n  ► ε={label}  Final accuracy: {final_acc:.2f}%")

    # ── Save raw results ──────────────────────────────────────────────────────
    baseline = results.get("∞ (No DP)", 0)
    output = {
        "experiment": "DP vs. Accuracy Ablation Study",
        "dataset": "MNIST",
        "model": "MnistCNN",
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "max_grad_norm": MAX_GRAD_NORM,
            "delta": DELTA,
        },
        "runs": results_meta,
        "summary": {
            "baseline_accuracy_pct": round(baseline, 2),
            "max_privacy_accuracy_pct": round(min(results.values()), 2),
            "total_accuracy_cost_pp": round(baseline - min(results.values()), 2),
        },
    }
    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\n[✓] Raw results saved → results.json")

    # Plot
    plot_results(results, "tradeoff.png")

    # Summary table 
    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Epsilon':<18}  {'Accuracy':>10}  {'vs Baseline':>12}")
    print(f"  {'─'*42}")
    for label, acc in results.items():
        delta = f"−{baseline - acc:.1f} pp" if acc < baseline else "baseline"
        print(f"  {label:<18}  {acc:>9.2f}%  {delta:>12}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
