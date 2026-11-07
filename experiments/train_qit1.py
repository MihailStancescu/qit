"""
QIT-1 training script — scaled parity memorisation.

Profiles (no silent 32q):
    smoke  — 6×2 = 12 qubits, 2 layers   (CI / fast iteration)
    qit1   — 6×3 = 18 qubits, 3 layers   (default ship target)
    stress — 8×3 = 24 qubits, 3 layers   (high-RAM Windows)

Usage:
    uv run python experiments/train_qit1.py --profile smoke
    uv run python experiments/train_qit1.py --profile qit1 --seeds 5
    uv run python experiments/train_qit1.py --print-resource-estimate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qit import QIT
from qit.backend import (
    format_resource_estimate,
    get_backend,
    warn_if_too_large,
)
from tasks.parity import make_memorization_loaders


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


# ── Profiles ──────────────────────────────────────────────────────────────────

PROFILES: dict[str, dict] = {
    "smoke": {
        "n_tokens": 6,
        "n_qubits_per_token": 2,
        "n_layers": 2,
        "epochs": 30,
        "role": "CI / Mac iteration",
    },
    "qit1": {
        "n_tokens": 6,
        "n_qubits_per_token": 3,
        "n_layers": 3,
        "epochs": 60,
        "role": "ship target (18q)",
    },
    "stress": {
        "n_tokens": 8,
        "n_qubits_per_token": 3,
        "n_layers": 3,
        "epochs": 40,
        "role": "high-RAM Windows (24q)",
    },
}


@dataclass
class Config:
    profile: str = "qit1"
    vocab_size: int = 2
    n_classes: int = 2
    n_tokens: int = 6
    n_qubits_per_token: int = 3
    n_layers: int = 3
    epochs: int = 60
    lr: float = 0.05
    target_acc: float = 0.95
    batch_size: int = 8
    seed: int = 42
    backend: str | None = None
    results_dir: str = "results"
    # Accuracy defaults: full eval + complex128. Speed flags are opt-in.
    mirror_eval: bool = False
    eval_every: int = 1
    c_dtype: str | None = None  # None → device default (complex128 on lightning)


# ── Evaluation / train ────────────────────────────────────────────────────────

def evaluate(
    model: QIT,
    loader,
    loss_fn,
    *,
    desc: str = "eval",
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(
            loader,
            desc=f"  {desc}",
            leave=False,
            unit="batch",
            dynamic_ncols=True,
        ):
            logits = model(x)
            total_loss += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    model.train()
    return total_loss / total, correct / total


def train(cfg: Config) -> tuple[QIT, dict]:
    train_loader, test_loader = make_memorization_loaders(
        n_tokens=cfg.n_tokens,
        batch_size=cfg.batch_size,
    )
    n_train_batches = len(train_loader)

    model = QIT(
        vocab_size=cfg.vocab_size,
        n_classes=cfg.n_classes,
        n_tokens=cfg.n_tokens,
        n_qubits_per_token=cfg.n_qubits_per_token,
        n_layers=cfg.n_layers,
        backend=cfg.backend or get_backend()[0],
        c_dtype=cfg.c_dtype,
    )
    print(model)
    if cfg.mirror_eval:
        eval_note = "eval mirrored from train (--fast)"
    else:
        eval_note = (
            f"{len(test_loader)} eval batches every {cfg.eval_every} epoch(s)"
        )
    print(f"  progress: {n_train_batches} train batches / epoch; {eval_note}")
    print()

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8
    )
    loss_fn = nn.CrossEntropyLoss()

    history: dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "epoch_secs": [],
    }

    cols = (
        f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  "
        f"{'Test Loss':>9}  {'Test Acc':>8}  {'LR':>8}  {'Time':>8}  {'ETA':>8}"
    )
    print(cols)
    print("─" * len(cols))

    run_t0 = time.perf_counter()
    epoch_bar = tqdm(
        range(1, cfg.epochs + 1),
        desc="epochs",
        unit="ep",
        dynamic_ncols=True,
    )
    for epoch in epoch_bar:
        t0 = time.perf_counter()
        model.train()

        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        batch_bar = tqdm(
            train_loader,
            desc=f"  train ep{epoch}/{cfg.epochs}",
            leave=False,
            unit="batch",
            dynamic_ncols=True,
            total=n_train_batches,
        )
        for x, y in batch_bar:
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            ep_loss += loss.item() * len(y)
            ep_correct += (logits.argmax(dim=1) == y).sum().item()
            ep_total += len(y)
            batch_bar.set_postfix(
                loss=f"{loss.item():.3f}",
                acc=f"{ep_correct / ep_total:.3f}",
                refresh=False,
            )

        train_loss = ep_loss / ep_total
        train_acc = ep_correct / ep_total

        # Memorisation loaders use the same 2^n inputs for train and test, so a
        # second full pass roughly doubles wall-clock for no new information.
        do_eval = (not cfg.mirror_eval) and (
            epoch == 1 or epoch % max(1, cfg.eval_every) == 0 or epoch == cfg.epochs
        )
        if cfg.mirror_eval:
            test_loss, test_acc = train_loss, train_acc
        elif do_eval:
            test_loss, test_acc = evaluate(
                model, test_loader, loss_fn, desc=f"eval  ep{epoch}/{cfg.epochs}"
            )
        else:
            test_loss = history["test_loss"][-1] if history["test_loss"] else train_loss
            test_acc = history["test_acc"][-1] if history["test_acc"] else train_acc

        scheduler.step(test_acc)
        elapsed = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_secs"].append(elapsed)

        avg_ep = sum(history["epoch_secs"]) / len(history["epoch_secs"])
        remaining = cfg.epochs - epoch
        eta = avg_ep * remaining
        current_lr = optimizer.param_groups[0]["lr"]

        # tqdm writes to stderr; print the summary row on stdout after clearing.
        tqdm.write(
            f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.4f}  "
            f"{test_loss:>9.4f}  {test_acc:>8.4f}  {current_lr:>8.4f}  "
            f"{_fmt_duration(elapsed):>8}  {_fmt_duration(eta):>8}"
        )
        epoch_bar.set_postfix(
            train=f"{train_acc:.3f}",
            test=f"{test_acc:.3f}",
            ep=_fmt_duration(elapsed),
            eta=_fmt_duration(eta),
            refresh=False,
        )

        if train_acc >= cfg.target_acc and test_acc >= cfg.target_acc:
            tqdm.write(
                f"\nTarget accuracy {cfg.target_acc:.0%} reached — "
                f"stopping at epoch {epoch}."
            )
            break

    print(f"  wall clock: {_fmt_duration(time.perf_counter() - run_t0)}")
    return model, history


def save_results(cfg: Config, history: dict, seed: int | None = None) -> Path:
    out = Path(cfg.results_dir)
    out.mkdir(exist_ok=True)

    n_epochs = len(history["train_acc"])
    stem = f"qit1_{cfg.profile}_parity"
    if seed is not None:
        stem = f"{stem}_seed{seed}"

    payload = {
        "config": asdict(cfg),
        "history": history,
        "summary": {
            "total_epochs": n_epochs,
            "best_test_acc": max(history["test_acc"]),
            "final_train_acc": history["train_acc"][-1],
            "final_test_acc": history["test_acc"][-1],
            "avg_epoch_secs": sum(history["epoch_secs"]) / n_epochs,
            "total_secs": sum(history["epoch_secs"]),
            "n_qubits": cfg.n_tokens * cfg.n_qubits_per_token,
        },
    }
    json_path = out / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    label = f"QIT-1 [{cfg.profile}]"
    epochs = range(1, n_epochs + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="Train")
    ax.plot(epochs, history["test_loss"], "--", label="Test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(f"{label} — Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, history["train_acc"], label="Train")
    ax.plot(epochs, history["test_acc"], "--", label="Test")
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{label} — Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(epochs, history["epoch_secs"], color="steelblue")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.set_title(f"{label} — Epoch Time")
    ax.grid(True, alpha=0.3)

    nq = cfg.n_tokens * cfg.n_qubits_per_token
    plt.suptitle(
        f"QIT-1 Parity  ({cfg.n_tokens}×{cfg.n_qubits_per_token}={nq}q, "
        f"profile={cfg.profile})",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()
    plot_path = out / f"{stem}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {json_path}")
    print(f"Saved: {plot_path}")
    return json_path


def config_from_args(args: argparse.Namespace) -> Config:
    if args.profile not in PROFILES:
        raise SystemExit(
            f"Unknown profile {args.profile!r}. Choose from: {', '.join(PROFILES)}"
        )
    p = PROFILES[args.profile]
    cfg = Config(
        profile=args.profile,
        n_tokens=p["n_tokens"],
        n_qubits_per_token=p["n_qubits_per_token"],
        n_layers=p["n_layers"],
        epochs=args.epochs if args.epochs is not None else p["epochs"],
        seed=args.seed,
        backend=args.backend,
        batch_size=args.batch_size,
        lr=args.lr,
        target_acc=args.target_acc,
        results_dir=args.results_dir,
        mirror_eval=args.fast,
        eval_every=args.eval_every,
        c_dtype="complex64" if args.complex64 else None,
    )
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train QIT-1 on parity memorisation")
    parser.add_argument(
        "--profile",
        choices=list(PROFILES),
        default="qit1",
        help="Size/runtime profile (default: qit1 = 6×3=18q)",
    )
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds to run")
    parser.add_argument("--seed", type=int, default=42, help="Base seed (seed+i for multi)")
    parser.add_argument("--epochs", type=int, default=None, help="Override profile epochs")
    parser.add_argument("--backend", type=str, default=None, help="Override PennyLane device")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--target-acc", type=float, default=0.95)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Speed path: mirror train→test metrics + ok for iteration only "
             "(pair with --complex64). Default is paper-accurate full eval.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Evaluate every N epochs (default: 1; ignored with --fast)",
    )
    parser.add_argument(
        "--complex64",
        action="store_true",
        help="Optional faster lightning dtype (default: complex128 for accuracy)",
    )
    parser.add_argument(
        "--print-resource-estimate",
        action="store_true",
        help="Print RAM/statevector estimate for the chosen profile and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config_from_args(args)
    n_qubits = cfg.n_tokens * cfg.n_qubits_per_token

    if args.print_resource_estimate:
        print(format_resource_estimate(n_qubits, batch_size=cfg.batch_size))
        print()
        print("All profiles:")
        for name, p in PROFILES.items():
            nq = p["n_tokens"] * p["n_qubits_per_token"]
            print(f"  {name:8s}  {p['n_tokens']}×{p['n_qubits_per_token']}={nq:2d}q  — {p['role']}")
            print(format_resource_estimate(nq, batch_size=cfg.batch_size))
            print()
        # Also show gated 32q for reference (not a runnable profile)
        print("Gated (not a profile): 8×4=32q")
        print(format_resource_estimate(32, batch_size=cfg.batch_size))
        return

    warn_if_too_large(n_qubits, batch_size=cfg.batch_size, hard_exit=True)

    backend_name, diff = get_backend() if cfg.backend is None else (cfg.backend, "?")
    n_inputs = 2**cfg.n_tokens

    print("=" * 64)
    print(f"QIT-1  |  Parity Memorisation  |  profile={cfg.profile}")
    print("=" * 64)
    print(
        f"  qubits : {cfg.n_tokens} tokens × {cfg.n_qubits_per_token} "
        f"= {n_qubits} total"
    )
    print(f"  layers : {cfg.n_layers}")
    print(f"  epochs : {cfg.epochs}   lr: {cfg.lr}   batch: {cfg.batch_size}")
    print(f"  data   : memorisation ({n_inputs} inputs)")
    print(f"  backend: {backend_name}  diff={diff}")
    print(f"  dtype  : {'complex64 (fast)' if args.complex64 else 'complex128 (accurate)'}")
    print(
        f"  eval   : "
        + (
            "mirrored from train (--fast)"
            if cfg.mirror_eval
            else f"full every {cfg.eval_every} epoch(s)"
        )
    )
    print(f"  seeds  : {args.seeds}  (base={cfg.seed})")
    print()
    print(format_resource_estimate(n_qubits, batch_size=cfg.batch_size))
    print()

    summaries = []
    for i in range(args.seeds):
        seed = cfg.seed + i
        run_cfg = replace(cfg, seed=seed)
        print(f"── seed {i + 1}/{args.seeds}  (seed={seed}) ──")
        torch.manual_seed(seed)
        _, history = train(run_cfg)
        seed_tag = seed if args.seeds > 1 else None
        save_results(run_cfg, history, seed=seed_tag)

        n = len(history["train_acc"])
        avg_t = sum(history["epoch_secs"]) / n
        summary = {
            "seed": seed,
            "final_train_acc": history["train_acc"][-1],
            "final_test_acc": history["test_acc"][-1],
            "best_test_acc": max(history["test_acc"]),
            "avg_epoch_secs": avg_t,
            "total_secs": sum(history["epoch_secs"]),
            "epochs": n,
        }
        summaries.append(summary)
        print()
        print("─" * 40)
        print(f"Final train acc : {summary['final_train_acc']:.4f}")
        print(f"Final test acc  : {summary['final_test_acc']:.4f}")
        print(f"Best  test acc  : {summary['best_test_acc']:.4f}")
        print(f"Avg epoch time  : {avg_t:.2f}s")
        print(f"Total time      : {summary['total_secs']:.1f}s")
        print()

    if args.seeds > 1:
        out = Path(cfg.results_dir)
        multi_path = out / f"qit1_{cfg.profile}_parity_multiseed.json"
        multi_path.write_text(
            json.dumps({"config": asdict(cfg), "seeds": summaries}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved: {multi_path}")


if __name__ == "__main__":
    main()
