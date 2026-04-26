"""Visualize the drifting field V(x) over a 2D grid.

For each trained checkpoint, places a uniform grid of "ghost" generated points
across the data support, then queries the drift field induced by the trained
generator's pushforward distribution and a fresh batch of real data. The
result is a quiver plot that shows where the model is still pushing samples —
a diagnostic the paper does not include.

Outputs: outputs_2d/drift_fields/<dist>.png

Usage:
    python viz_drift_field.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from drift_loss import compute_drift_field
from models import MLPGenerator
from toy_distributions import DISTRIBUTIONS, sample_distribution

DATA_COLOR = "#4A90D9"
GEN_COLOR = "#E8833A"
GRID = 22
N_REF = 2048


def load_ema(ckpt_path: Path, device: torch.device) -> tuple[MLPGenerator, dict]:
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
def render_dist(name: str, ckpt: Path, out_path: Path, device: torch.device) -> None:
    model, cfg = load_ema(ckpt, device)

    # Reference samples for the kernel computation.
    real = sample_distribution(name, N_REF).to(device)
    z = torch.randn(N_REF, cfg["noise_dim"], device=device)
    gen = model(z)

    # Set axis limits from data support.
    real_np = real.cpu().numpy()
    lim = float(np.abs(real_np).max()) * 1.25

    # Build a regular grid of probe points.
    xs = np.linspace(-lim, lim, GRID)
    ys = np.linspace(-lim, lim, GRID)
    gx, gy = np.meshgrid(xs, ys)
    probe = torch.from_numpy(np.stack([gx.ravel(), gy.ravel()], axis=1)).float().to(device)

    # The probes act as "generated" points; reference set = real.
    # We do NOT include the actual `gen` in the negatives so the field reflects
    # purely "where would a sample at x be pushed given this data?"
    V = compute_drift_field(probe, real, temp=cfg.get("temp", 0.1))
    V = V.cpu().numpy().reshape(GRID, GRID, 2)

    # Normalize arrow lengths for readability while keeping direction faithful.
    mag = np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8
    V_dir = V / mag
    # Encode magnitude in color, keep arrow length proportional but capped.
    V_disp = V_dir * np.clip(mag, 0, np.percentile(mag, 95))

    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(real_np[:, 0], real_np[:, 1], c=DATA_COLOR, s=4, alpha=0.25,
               label="Data", rasterized=True)
    gen_np = gen.cpu().numpy()
    ax.scatter(gen_np[:, 0], gen_np[:, 1], c=GEN_COLOR, s=4, alpha=0.4,
               label="Generated", rasterized=True)
    ax.quiver(
        gx, gy, V_disp[..., 0], V_disp[..., 1],
        mag.squeeze(-1),
        cmap="viridis", scale=None, width=0.0035, alpha=0.85,
    )
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"Drift field V(x) — {name}", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


def main() -> None:
    base = Path("outputs_2d")
    out_dir = base / "drift_fields"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for name in DISTRIBUTIONS:
        ckpt = base / name / "checkpoint.pt"
        if not ckpt.exists():
            print(f"  skipping {name}: no checkpoint")
            continue
        render_dist(name, ckpt, out_dir / f"{name}.png", device)


if __name__ == "__main__":
    main()
