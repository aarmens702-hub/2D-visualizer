"""Training script for 2D drifting model experiments with real-time visualization.

Trains a small MLP generator on 2D toy distributions using the drift loss,
producing animated GIFs and loss curves.

Usage:
    python train_2d.py --dist gaussian_mixture --steps 3000
    python train_2d.py --dist bimodal --steps 2000
    python train_2d.py --dist all --steps 3000
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from drift_loss import drifting_loss
from models import EMA, MLPGenerator
from toy_distributions import DISTRIBUTIONS, sample_distribution

# Publication-quality plot style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linewidth": 0.5,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

DATA_COLOR = "#4A90D9"
GEN_COLOR = "#E8833A"


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fig_to_image(fig: plt.Figure) -> Image.Image:
    """Convert a matplotlib figure to a PIL Image."""
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    img = Image.frombuffer("RGBA", (w, h), buf).convert("RGB")
    return img


def make_frame(
    step: int,
    data: np.ndarray,
    generated: np.ndarray,
    losses: List[float],
    loss_steps: List[int],
    dist_name: str,
    lim: float = 1.5,
) -> Image.Image:
    """Create a single visualization frame.

    Args:
        step: Current training step.
        data: Real data points [N, 2].
        generated: Generated points [N, 2].
        losses: Loss history.
        loss_steps: Step numbers corresponding to losses.
        dist_name: Name of the target distribution.
        lim: Axis limit (symmetric around origin).

    Returns:
        PIL Image of the frame.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: scatter plot
    ax1.scatter(data[:, 0], data[:, 1], c=DATA_COLOR, s=4, alpha=0.3,
                label="Data", rasterized=True)
    ax1.scatter(generated[:, 0], generated[:, 1], c=GEN_COLOR, s=4, alpha=0.5,
                label="Generated", rasterized=True)
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_aspect("equal")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.8)
    loss_str = f"{losses[-1]:.2e}" if losses else "N/A"
    ax1.set_title(f"{dist_name}  |  step {step}  |  loss {loss_str}",
                  fontweight="bold")

    # Right: loss curve
    if len(losses) > 1:
        ax2.semilogy(loss_steps, losses, color="#333333", linewidth=1.2)
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Loss (log scale)")
        ax2.set_title("Training Loss", fontweight="bold")
        ax2.set_xlim(0, max(loss_steps[-1], 100))
    else:
        ax2.text(0.5, 0.5, "Collecting data...", ha="center", va="center",
                 transform=ax2.transAxes)
        ax2.set_title("Training Loss", fontweight="bold")

    plt.tight_layout()
    img = fig_to_image(fig)
    plt.close(fig)
    return img


def train(
    dist_name: str,
    steps: int = 3000,
    n_gen: int = 2048,
    n_pos: int = 2048,
    temp: float = 0.1,
    tau_list: Optional[Tuple[float, ...]] = None,
    noise_dim: int = 32,
    hidden_dim: int = 256,
    n_layers: int = 3,
    lr: float = 1e-3,
    seed: int = 42,
    output_dir: str = "outputs_2d",
    frame_every: int = 50,
    log_every: int = 100,
    device: Optional[str] = None,
) -> dict:
    """Run training on a 2D toy distribution.

    Args:
        dist_name: Name of the target distribution.
        steps: Number of training steps.
        n_gen: Number of generated samples per step.
        n_pos: Number of positive (data) samples per step.
        temp: Temperature for single-temperature mode.
        tau_list: Temperatures for multi-temperature mode (overrides temp).
        noise_dim: Dimension of noise input.
        hidden_dim: Hidden layer width.
        n_layers: Number of hidden layers.
        lr: Learning rate.
        seed: Random seed.
        output_dir: Base output directory.
        frame_every: Save a frame every N steps.
        log_every: Print log every N steps.
        device: Device string (auto-detected if None).

    Returns:
        Dict with loss history and output paths.
    """
    set_seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    print(f"Device: {dev}")

    # Output directory
    out_path = Path(output_dir) / dist_name
    out_path.mkdir(parents=True, exist_ok=True)

    # Model
    model = MLPGenerator(
        noise_dim=noise_dim, out_dim=2, hidden_dim=hidden_dim, n_layers=n_layers
    ).to(dev)
    ema = EMA(model, decay=0.999)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Determine axis limits from a data sample
    sample_data = sample_distribution(dist_name, 5000, seed=seed).numpy()
    lim = float(np.abs(sample_data).max()) * 1.3

    # Training loop
    losses: List[float] = []
    loss_steps: List[int] = []
    frames: List[Image.Image] = []
    ema_loss: Optional[float] = None
    t0 = time.time()

    print(f"\nTraining on '{dist_name}' for {steps} steps (n_gen={n_gen}, n_pos={n_pos})")
    temp_str = str(tau_list) if tau_list else str(temp)
    print(f"Temperature(s): {temp_str}, noise_dim={noise_dim}")
    print("-" * 60)

    for step in range(1, steps + 1):
        model.train()

        # Sample noise and generate
        noise = torch.randn(n_gen, noise_dim, device=dev)
        gen = model(noise)  # [n_gen, 2]

        # Sample positive data
        pos = sample_distribution(dist_name, n_pos).to(dev)  # [n_pos, 2]

        # Compute drift loss
        loss, info = drifting_loss(
            gen, pos, temp=temp, tau_list=tau_list,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        ema.update(model)

        loss_val = info["loss"]
        losses.append(loss_val)
        loss_steps.append(step)
        ema_loss = loss_val if ema_loss is None else 0.96 * ema_loss + 0.04 * loss_val

        # Logging
        if step % log_every == 0 or step == 1:
            elapsed = time.time() - t0
            steps_per_sec = step / elapsed
            print(f"  step {step:5d}/{steps}  loss={ema_loss:.2e}  "
                  f"drift_rms={info.get('drift_rms', 0):.4f}  "
                  f"[{steps_per_sec:.1f} it/s]")

        # Visualization frame
        if step % frame_every == 0 or step == 1:
            with torch.no_grad():
                ema_model = ema.module()
                eval_noise = torch.randn(5000, noise_dim, device=dev)
                eval_gen = ema_model(eval_noise).cpu().numpy()
            eval_data = sample_distribution(dist_name, 5000, seed=step).numpy()
            frame = make_frame(step, eval_data, eval_gen, losses, loss_steps,
                               dist_name, lim=lim)
            frames.append(frame)

    total_time = time.time() - t0
    print("-" * 60)
    print(f"Training complete in {total_time:.1f}s ({steps / total_time:.1f} it/s)")

    # Save GIF
    gif_path = out_path / "training.gif"
    if frames:
        frames[0].save(
            gif_path, save_all=True, append_images=frames[1:],
            duration=120, loop=0,
        )
        print(f"Saved GIF: {gif_path}")

    # Save final loss curve
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(loss_steps, losses, color="#333333", linewidth=1.2, alpha=0.7)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(f"Training Loss — {dist_name}", fontweight="bold")
    plt.tight_layout()
    loss_path = out_path / "loss_curve.png"
    fig.savefig(loss_path)
    plt.close(fig)
    print(f"Saved loss curve: {loss_path}")

    # Save checkpoint
    ckpt_path = out_path / "checkpoint.pt"
    torch.save({
        "model_state": model.state_dict(),
        "ema_state": ema.module().state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "losses": losses,
        "loss_steps": loss_steps,
        "config": {
            "dist_name": dist_name, "steps": steps, "n_gen": n_gen, "n_pos": n_pos,
            "temp": temp, "tau_list": tau_list, "noise_dim": noise_dim,
            "hidden_dim": hidden_dim, "n_layers": n_layers, "lr": lr, "seed": seed,
        },
    }, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    return {"losses": losses, "loss_steps": loss_steps, "output_dir": str(out_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D Drifting Model")
    parser.add_argument("--dist", type=str, default="gaussian_mixture",
                        choices=list(DISTRIBUTIONS.keys()) + ["all"],
                        help="Target distribution (or 'all' to run all)")
    parser.add_argument("--steps", type=int, default=3000, help="Training steps")
    parser.add_argument("--n_gen", type=int, default=2048, help="Generated samples per step")
    parser.add_argument("--n_pos", type=int, default=2048, help="Positive samples per step")
    parser.add_argument("--temp", type=float, default=0.1, help="Kernel temperature")
    parser.add_argument("--tau", type=float, nargs="+", default=None,
                        help="Multi-temperature list (overrides --temp)")
    parser.add_argument("--noise_dim", type=int, default=32, help="Noise dimension")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--n_layers", type=int, default=3, help="Number of hidden layers")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="outputs_2d",
                        help="Output directory")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (auto if omitted)")
    args = parser.parse_args()

    dists = list(DISTRIBUTIONS.keys()) if args.dist == "all" else [args.dist]
    tau_list = tuple(args.tau) if args.tau else None

    for dist_name in dists:
        train(
            dist_name=dist_name,
            steps=args.steps,
            n_gen=args.n_gen,
            n_pos=args.n_pos,
            temp=args.temp,
            tau_list=tau_list,
            noise_dim=args.noise_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            lr=args.lr,
            seed=args.seed,
            output_dir=args.output_dir,
            device=args.device,
        )


if __name__ == "__main__":
    main()
