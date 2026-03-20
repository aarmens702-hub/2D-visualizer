"""Ablation experiments reproducing key findings from the Drifting Models paper.

Experiments:
    1. Anti-symmetry (Table 1): Breaking attraction/repulsion balance causes failure.
    2. Temperature: Multi-temperature is more robust than any single temperature.
    3. Sample size (Table 2): More samples improve quality.

Usage:
    python ablations.py --experiment antisymmetry
    python ablations.py --experiment temperatures
    python ablations.py --experiment sample_size
    python ablations.py --experiment all
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from drift_loss import drifting_loss
from models import EMA, MLPGenerator
from toy_distributions import sample_distribution

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linewidth": 0.5,
    "font.size": 10,
    "axes.titlesize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

DATA_COLOR = "#4A90D9"
GEN_COLOR = "#E8833A"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_training(
    dist_name: str = "gaussian_mixture",
    steps: int = 2000,
    n_gen: int = 2048,
    n_pos: int = 2048,
    temp: float = 0.1,
    tau_list: Optional[Tuple[float, ...]] = None,
    noise_dim: int = 32,
    attraction_scale: float = 1.0,
    repulsion_scale: float = 1.0,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Run a training experiment and return final generated samples + data + losses."""
    set_seed(seed)
    dev = torch.device(device)

    model = MLPGenerator(noise_dim=noise_dim, out_dim=2, hidden_dim=256, n_layers=3).to(dev)
    ema = EMA(model, decay=0.999)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: List[float] = []

    for step in range(1, steps + 1):
        model.train()
        noise = torch.randn(n_gen, noise_dim, device=dev)
        gen = model(noise)
        pos = sample_distribution(dist_name, n_pos).to(dev)

        loss, info = drifting_loss(
            gen, pos, temp=temp, tau_list=tau_list,
            attraction_scale=attraction_scale,
            repulsion_scale=repulsion_scale,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        ema.update(model)
        losses.append(info["loss"])

    with torch.no_grad():
        eval_noise = torch.randn(5000, noise_dim, device=dev)
        gen_pts = ema.module()(eval_noise).cpu().numpy()
    data_pts = sample_distribution(dist_name, 5000, seed=0).numpy()
    return gen_pts, data_pts, losses


def ablation_antisymmetry(
    output_dir: Path, steps: int = 2000, device: str = "cpu"
) -> Dict[str, Any]:
    """Experiment 1: Anti-symmetry ablation (Table 1)."""
    configs = [
        ("Symmetric (1.0, 1.0)", 1.0, 1.0),
        ("1.5x Attraction", 1.5, 1.0),
        ("1.5x Repulsion", 1.0, 1.5),
        ("2.0x Attraction", 2.0, 1.0),
        ("2.0x Repulsion", 1.0, 2.0),
        ("Attraction Only", 1.0, 0.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    axes = axes.flatten()
    results = {}

    for idx, (label, attr_s, rep_s) in enumerate(configs):
        print(f"  Anti-symmetry: {label} ...")
        t0 = time.time()
        gen_pts, data_pts, losses = run_training(
            steps=steps, attraction_scale=attr_s, repulsion_scale=rep_s, device=device,
        )
        elapsed = time.time() - t0

        ax = axes[idx]
        ax.scatter(data_pts[:, 0], data_pts[:, 1], c=DATA_COLOR, s=3, alpha=0.3, label="Data")
        ax.scatter(gen_pts[:, 0], gen_pts[:, 1], c=GEN_COLOR, s=3, alpha=0.5, label="Generated")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.set_title(label, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

        results[label] = {"final_loss": losses[-1], "time": elapsed}
        print(f"    final_loss={losses[-1]:.6f}  ({elapsed:.1f}s)")

    fig.suptitle("Anti-Symmetry Ablation (Table 1)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / "antisymmetry.png")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'antisymmetry.png'}")
    return results


def ablation_temperatures(
    output_dir: Path, steps: int = 2000, device: str = "cpu"
) -> Dict[str, Any]:
    """Experiment 2: Temperature ablation."""
    configs = [
        ("τ=0.05 only", 0.05, None),
        ("τ=0.1 only", 0.1, None),
        ("τ=0.2 only", 0.2, None),
        ("τ={0.05, 0.1, 0.2}", 0.1, (0.05, 0.1, 0.2)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    results = {}

    for idx, (label, temp, taus) in enumerate(configs):
        print(f"  Temperature: {label} ...")
        t0 = time.time()
        gen_pts, data_pts, losses = run_training(
            steps=steps, temp=temp, tau_list=taus, device=device,
        )
        elapsed = time.time() - t0

        ax = axes[idx]
        ax.scatter(data_pts[:, 0], data_pts[:, 1], c=DATA_COLOR, s=3, alpha=0.3, label="Data")
        ax.scatter(gen_pts[:, 0], gen_pts[:, 1], c=GEN_COLOR, s=3, alpha=0.5, label="Generated")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.set_title(label, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

        results[label] = {"final_loss": losses[-1], "time": elapsed}
        print(f"    final_loss={losses[-1]:.6f}  ({elapsed:.1f}s)")

    fig.suptitle("Temperature Ablation", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "temperatures.png")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'temperatures.png'}")
    return results


def ablation_sample_size(
    output_dir: Path, steps: int = 2000, device: str = "cpu"
) -> Dict[str, Any]:
    """Experiment 3: Sample size ablation (Table 2)."""
    sizes = [64, 256, 1024, 2048]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    results = {}

    for idx, n in enumerate(sizes):
        label = f"N={n}"
        print(f"  Sample size: {label} ...")
        t0 = time.time()
        gen_pts, data_pts, losses = run_training(
            steps=steps, n_gen=n, n_pos=n, device=device,
        )
        elapsed = time.time() - t0

        ax = axes[idx]
        ax.scatter(data_pts[:, 0], data_pts[:, 1], c=DATA_COLOR, s=3, alpha=0.3, label="Data")
        ax.scatter(gen_pts[:, 0], gen_pts[:, 1], c=GEN_COLOR, s=3, alpha=0.5, label="Generated")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.set_title(label, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

        results[label] = {"final_loss": losses[-1], "time": elapsed}
        print(f"    final_loss={losses[-1]:.6f}  ({elapsed:.1f}s)")

    fig.suptitle("Sample Size Ablation (Table 2)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "sample_size.png")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'sample_size.png'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Drifting Model Ablation Experiments")
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["antisymmetry", "temperatures", "sample_size", "all"])
    parser.add_argument("--steps", type=int, default=2000, help="Training steps per config")
    parser.add_argument("--output_dir", type=str, default="outputs_2d/ablations")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Any] = {}

    experiments = {
        "antisymmetry": ablation_antisymmetry,
        "temperatures": ablation_temperatures,
        "sample_size": ablation_sample_size,
    }

    to_run = list(experiments.keys()) if args.experiment == "all" else [args.experiment]

    for name in to_run:
        print(f"\n{'=' * 60}")
        print(f"Running: {name}")
        print(f"{'=' * 60}")
        result = experiments[name](output_dir, steps=args.steps, device=device)
        all_results[name] = result

    json_path = output_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results: {json_path}")


if __name__ == "__main__":
    main()
