"""
Generate QIT-1 §7.1 figures from results/.

Usage (from repo root):
    uv run python scripts/plot_qit1_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

QIT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = QIT_ROOT / "results"
OUT = RESULTS
OUT.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
QIT0_MEAN, QIT0_STD = 6.2, 1.7
STRESS_S_PER_BATCH = 4770.0
STRESS_BATCHES_PER_HALF = 32


def load_seed(seed: int) -> dict:
    return json.loads(
        (RESULTS / f"qit1_qit1_parity_seed{seed}.json").read_text(encoding="utf-8")
    )


def plot_learning_curves() -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = plt.cm.tab10(np.linspace(0, 0.5, len(SEEDS)))
    for seed, color in zip(SEEDS, colors):
        h = load_seed(seed)["history"]
        xs = np.arange(1, len(h["test_acc"]) + 1)
        ax.plot(
            xs,
            h["test_acc"],
            marker="o",
            markersize=4,
            linewidth=1.6,
            color=color,
            label=f"seed {seed}",
        )
    ax.axhline(0.95, color="gray", linestyle=":", linewidth=1.2, label="early-stop 95%")
    ax.axhline(0.5, color="lightgray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("QIT-1 (18q) — 6-bit parity memorisation (5 seeds)")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUT / "qit1_18q_learning_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_convergence_and_wallclock() -> Path:
    epochs = [len(load_seed(s)["history"]["test_acc"]) for s in SEEDS]
    ep_mean, ep_std = float(np.mean(epochs)), float(np.std(epochs))
    avg_ep_secs = [load_seed(s)["summary"]["avg_epoch_secs"] for s in SEEDS]
    secs = [
        6.6,
        float(np.mean(avg_ep_secs)),
        2 * STRESS_BATCHES_PER_HALF * STRESS_S_PER_BATCH,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax = axes[0]
    names = ["QIT-0\n(8q, paper)", "QIT-1\n(18q, this work)"]
    means = [QIT0_MEAN, ep_mean]
    stds = [QIT0_STD, ep_std]
    bars = ax.bar(
        names, means, yerr=stds, capsize=5, color=["#4C72B0", "#E05C5C"], alpha=0.9, width=0.55
    )
    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            m + s + 0.25,
            f"{m:.1f}±{s:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Epochs to ≥95% (mean ± std)")
    ax.set_title("A. Convergence (5 seeds)")
    ax.set_ylim(0, max(means) + max(stds) + 2.5)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    labels = ["smoke 12q\n(measured)", "QIT-1 18q\n(measured)", "stress 24q\n(extrapolated*)"]
    colors = ["#55A868", "#E05C5C", "#F59E0B"]
    bars = ax.bar(labels, secs, color=colors, alpha=0.9, width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Wall-clock per epoch (seconds, log)")
    ax.set_title("B. Simulator wall-clock scaling")
    for bar, s in zip(bars, secs):
        if s < 120:
            label = f"{s:.1f}s"
        elif s < 7200:
            label = f"{s / 60:.1f} min"
        else:
            label = f"{s / 3600:.1f} h"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            s * 1.15,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.grid(True, axis="y", alpha=0.3, which="both")
    fig.text(
        0.98,
        0.02,
        "*24q: incomplete epoch-1 probe (~4770 s/batch) × 64 batches (train+eval).",
        ha="right",
        fontsize=7,
        style="italic",
        color="#444",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    path = OUT / "qit1_convergence_wallclock.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_grad_variance() -> Path:
    gv = json.loads((RESULTS / "qit1_qit1_grad_variance.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    vals = [gv["variance"], gv["abs_mean"], gv["std"]]
    bars = ax.bar(
        ["variance", "mean |grad|", "std"],
        vals,
        color=["#E05C5C", "#4C72B0", "#55A868"],
        alpha=0.9,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Value (log)")
    ax.set_title("QIT-1 (18q) — attention gradient stats (n=30 inits)")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.3,
            f"{v:.2e}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.grid(True, axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    path = OUT / "qit1_18q_grad_variance.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    for p in (plot_learning_curves(), plot_convergence_and_wallclock(), plot_grad_variance()):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
