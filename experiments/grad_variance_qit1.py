"""
QIT-1 gradient-variance check (barren-plateau probe) at profile scale.

Reuses the section3_gradient_variance logic from benchmarks/compare_full.py,
parameterised for QIT-1 sizes so we can run 18q without the full QIT-0 suite.

Usage:
    uv run python experiments/grad_variance_qit1.py --profile qit1
    uv run python experiments/grad_variance_qit1.py --profile smoke --samples 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qit import QIT
from qit.backend import format_resource_estimate, get_backend, warn_if_too_large


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"

# Keep profiles aligned with train_qit1.py
PROFILES: dict[str, dict] = {
    "smoke": {"n_tokens": 6, "n_qubits_per_token": 2, "n_layers": 2},
    "qit1": {"n_tokens": 6, "n_qubits_per_token": 3, "n_layers": 3},
    "stress": {"n_tokens": 8, "n_qubits_per_token": 3, "n_layers": 3},
}


def gradient_variance(
    n_tokens: int,
    n_qubits_per_token: int,
    n_layers: int,
    n_samples: int = 30,
    backend: str | None = None,
) -> dict:
    """Sample attention-weight gradients over random inits (compare_full §3)."""
    common = dict(
        vocab_size=2,
        n_classes=2,
        n_tokens=n_tokens,
        n_qubits_per_token=n_qubits_per_token,
        n_layers=n_layers,
        backend=backend or get_backend()[0],
    )
    loss_fn = nn.CrossEntropyLoss()
    all_grads: list[float] = []
    sample_secs: list[float] = []

    bar = tqdm(
        range(n_samples),
        desc="grad samples",
        unit="init",
        dynamic_ncols=True,
    )
    for i in bar:
        t0 = time.perf_counter()
        torch.manual_seed(i * 31 + 7)
        model = QIT(**common)
        x = torch.randint(0, 2, (1, n_tokens))
        y = torch.tensor([int(x.sum() % 2)])

        model.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()

        grad = model.attention.weights_attention.grad
        if grad is not None:
            all_grads.extend(grad.flatten().tolist())

        elapsed = time.perf_counter() - t0
        sample_secs.append(elapsed)
        avg = sum(sample_secs) / len(sample_secs)
        eta = avg * (n_samples - i - 1)
        abs_mean = float(np.mean(np.abs(all_grads))) if all_grads else 0.0
        bar.set_postfix(
            t=_fmt_duration(elapsed),
            eta=_fmt_duration(eta),
            abs_g=f"{abs_mean:.2e}",
            refresh=False,
        )

    grad_array = np.array(all_grads, dtype=np.float64)
    n_qubits = n_tokens * n_qubits_per_token
    stats = {
        "n_samples": n_samples,
        "n_tokens": n_tokens,
        "n_qubits_per_token": n_qubits_per_token,
        "n_layers": n_layers,
        "n_qubits": n_qubits,
        "n_params": int(len(grad_array) // max(n_samples, 1)),
        "mean": float(np.mean(grad_array)) if len(grad_array) else 0.0,
        "std": float(np.std(grad_array)) if len(grad_array) else 0.0,
        "variance": float(np.var(grad_array)) if len(grad_array) else 0.0,
        "abs_mean": float(np.mean(np.abs(grad_array))) if len(grad_array) else 0.0,
        "grads": all_grads,  # kept for histogram; stripped on compact save if huge
    }
    return stats


def save_results(profile: str, stats: dict, results_dir: Path) -> None:
    results_dir.mkdir(exist_ok=True)
    stem = f"qit1_{profile}_grad_variance"

    # Compact JSON (drop raw grads if very large)
    payload = {k: v for k, v in stats.items() if k != "grads"}
    json_path = results_dir / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    grads = np.array(stats["grads"], dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    if len(grads):
        ax.hist(grads, bins=40, color="steelblue", alpha=0.85, edgecolor="white")
    ax.set_xlabel("∂L / ∂θ (attention weights)")
    ax.set_ylabel("Count")
    ax.set_title("Gradient histogram")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    metrics = ["variance", "abs_mean", "std"]
    vals = [stats[m] for m in metrics]
    ax.bar(metrics, vals, color=["#E05C5C", "#4C72B0", "#55A868"], alpha=0.85)
    ax.set_ylabel("Value")
    ax.set_title(
        f"QIT-1 grad stats  ({stats['n_qubits']}q, n={stats['n_samples']})"
    )
    ax.grid(True, alpha=0.3, axis="y")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4g}", ha="center", va="bottom", fontsize=8)

    plt.suptitle(
        f"Gradient variance — profile={profile}  "
        f"({stats['n_tokens']}×{stats['n_qubits_per_token']})",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    plot_path = results_dir / f"{stem}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {json_path}")
    print(f"Saved: {plot_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QIT-1 gradient variance probe")
    p.add_argument("--profile", choices=list(PROFILES), default="qit1")
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--backend", type=str, default=None)
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument(
        "--print-resource-estimate",
        action="store_true",
        help="Print RAM estimate for the profile and exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PROFILES[args.profile]
    n_qubits = cfg["n_tokens"] * cfg["n_qubits_per_token"]

    if args.print_resource_estimate:
        print(format_resource_estimate(n_qubits))
        return

    warn_if_too_large(n_qubits, hard_exit=True)

    backend_name, diff = get_backend() if args.backend is None else (args.backend, "?")
    print("=" * 64)
    print(f"QIT-1 Gradient Variance  |  profile={args.profile}")
    print("=" * 64)
    print(
        f"  qubits : {cfg['n_tokens']}×{cfg['n_qubits_per_token']} = {n_qubits}  "
        f"layers={cfg['n_layers']}"
    )
    print(f"  samples: {args.samples}")
    print(f"  backend: {backend_name}  diff={diff}")
    print()
    print(format_resource_estimate(n_qubits))
    print()

    stats = gradient_variance(
        n_tokens=cfg["n_tokens"],
        n_qubits_per_token=cfg["n_qubits_per_token"],
        n_layers=cfg["n_layers"],
        n_samples=args.samples,
        backend=args.backend,
    )

    print(f"  Gradient variance: {stats['variance']:.6e}")
    print(f"  Mean |grad|:       {stats['abs_mean']:.6e}")
    if stats["variance"] > 0:
        print(f"  (non-zero variance — no barren plateau signal at n_qubits={n_qubits})")
    else:
        print("  WARNING: zero variance — check backend / graph / sampling")

    save_results(args.profile, stats, Path(args.results_dir))
    print("Done.")


if __name__ == "__main__":
    main()
