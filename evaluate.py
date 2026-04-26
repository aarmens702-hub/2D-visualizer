"""Evaluate trained checkpoints with MMD^2 against ground-truth samples.

For each `outputs_2d/<dist>/checkpoint.pt`, draw EMA-generator samples and
ground-truth samples, compute multi-bandwidth RBF MMD^2, and also compute a
reference MMD^2 from an *untrained* generator (random init) to give the
trained metric something to be compared against.

Outputs:
    outputs_2d/metrics.json        — per-distribution numbers + config
    outputs_2d/mmd_summary.png     — bar chart of trained vs untrained MMD^2
    outputs_2d/samples_grid.png    — 6-panel target-vs-generated scatter

Usage:
    python evaluate.py
"""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import default_bandwidths, mmd2_rbf
from models import MLPGenerator
from toy_distributions import DISTRIBUTIONS, sample_distribution

DATA_COLOR = "#4A90D9"
GEN_COLOR = "#E8833A"
EVAL_N = 5000
EVAL_SEED = 12345


def load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[MLPGenerator, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = MLPGenerator(
        noise_dim=cfg["noise_dim"], out_dim=2,
        hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()
    return model, cfg


@torch.no_grad()
def gen_samples(model: MLPGenerator, n: int, noise_dim: int, device: torch.device,
                seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, noise_dim, generator=g).to(device)
    return model(z).cpu()


def evaluate_dist(name: str, ckpt_path: Path, device: torch.device) -> Dict:
    model, cfg = load_checkpoint(ckpt_path, device)
    real = sample_distribution(name, EVAL_N, seed=EVAL_SEED)
    bandwidths = default_bandwidths(real)

    gen = gen_samples(model, EVAL_N, cfg["noise_dim"], device, seed=EVAL_SEED)

    # Untrained reference: fresh random model, same architecture.
    ref_model = MLPGenerator(
        noise_dim=cfg["noise_dim"], out_dim=2,
        hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
    ).to(device)
    ref_model.eval()
    ref_gen = gen_samples(ref_model, EVAL_N, cfg["noise_dim"], device,
                          seed=EVAL_SEED + 1)

    # Real-vs-real MMD^2 (two independent draws) — sanity floor.
    real2 = sample_distribution(name, EVAL_N, seed=EVAL_SEED + 7)

    mmd_trained = mmd2_rbf(gen, real, bandwidths)
    mmd_untrained = mmd2_rbf(ref_gen, real, bandwidths)
    mmd_real_vs_real = mmd2_rbf(real2, real, bandwidths)

    return {
        "mmd2_trained": mmd_trained,
        "mmd2_untrained": mmd_untrained,
        "mmd2_real_vs_real": mmd_real_vs_real,
        "bandwidths": list(bandwidths),
        "n_eval": EVAL_N,
        "config": cfg,
        "_real": real.numpy(),
        "_gen": gen.numpy(),
    }


def main() -> None:
    out_dir = Path("outputs_2d")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results: Dict[str, Dict] = {}
    samples: Dict[str, Dict] = {}

    for name in DISTRIBUTIONS:
        ckpt = out_dir / name / "checkpoint.pt"
        if not ckpt.exists():
            print(f"  skipping {name}: no checkpoint at {ckpt}")
            continue
        print(f"  evaluating {name} ...")
        r = evaluate_dist(name, ckpt, device)
        samples[name] = {"real": r.pop("_real"), "gen": r.pop("_gen")}
        results[name] = r
        print(f"    MMD^2 trained={r['mmd2_trained']:.4e}  "
              f"untrained={r['mmd2_untrained']:.4e}  "
              f"real-vs-real={r['mmd2_real_vs_real']:.4e}")

    # Strip non-serializable bits and save metrics.json.
    json_path = out_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {json_path}")

    # Bar chart: trained vs untrained MMD^2 per dist.
    names = list(results.keys())
    trained = [results[n]["mmd2_trained"] for n in names]
    untrained = [results[n]["mmd2_untrained"] for n in names]
    real_vs_real = [results[n]["mmd2_real_vs_real"] for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.27
    ax.bar(x - w, untrained, w, label="Untrained gen.", color="#bbbbbb")
    ax.bar(x, trained, w, label="Drifting model", color=GEN_COLOR)
    ax.bar(x + w, real_vs_real, w, label="Real vs real (floor)", color=DATA_COLOR)
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("MMD$^2$ (sum-RBF, lower is better)")
    ax.set_title("Distribution-matching quality across 6 toy datasets",
                 fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "mmd_summary.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'mmd_summary.png'}")

    # 6-panel sample grid.
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    for i, name in enumerate(names):
        ax = axes[i]
        s = samples[name]
        ax.scatter(s["real"][:, 0], s["real"][:, 1], c=DATA_COLOR, s=3, alpha=0.3,
                   label="Data", rasterized=True)
        ax.scatter(s["gen"][:, 0], s["gen"][:, 1], c=GEN_COLOR, s=3, alpha=0.5,
                   label="Generated", rasterized=True)
        lim = float(np.abs(s["real"]).max()) * 1.3
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\nMMD$^2$ = {results[name]['mmd2_trained']:.2e}",
                     fontsize=10, fontweight="bold")
        if i == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Target vs generated samples (EMA model, 5k draws)",
                 fontsize=13, fontweight="bold", y=1.0)
    plt.tight_layout()
    fig.savefig(out_dir / "samples_grid.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / 'samples_grid.png'}")


if __name__ == "__main__":
    main()
