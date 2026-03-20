"""Toy 2D target distributions for drifting model experiments.

All distributions are normalized to roughly [-1, 1] scale so that
kernel temperatures (e.g. 0.05) work without distance rescaling.
"""

import math
import numpy as np
import torch
from typing import Optional


def gaussian_mixture(
    n: int,
    n_modes: int = 8,
    std: float = 0.08,
    radius: float = 0.8,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Ring of Gaussians arranged in a circle.

    Args:
        n: Number of samples.
        n_modes: Number of Gaussian components.
        std: Standard deviation of each component.
        radius: Radius of the ring (default keeps data in ~[-1, 1]).
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    rng = np.random.RandomState(seed)
    angles = np.linspace(0, 2 * np.pi, n_modes, endpoint=False)
    centers = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    indices = rng.randint(0, n_modes, size=n)
    samples = centers[indices] + rng.randn(n, 2) * std
    return torch.from_numpy(samples).float()


def two_moons(
    n: int, noise: float = 0.05, seed: Optional[int] = None
) -> torch.Tensor:
    """Two interleaving half-circles.

    Args:
        n: Number of samples.
        noise: Noise level.
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    from sklearn.datasets import make_moons

    data, _ = make_moons(n_samples=n, noise=noise, random_state=seed)
    data = data - data.mean(axis=0)
    data = data / (np.abs(data).max() + 1e-8) * 0.9
    return torch.from_numpy(data).float()


def concentric_rings(
    n: int, noise: float = 0.03, seed: Optional[int] = None
) -> torch.Tensor:
    """Two concentric rings at different radii.

    Args:
        n: Number of samples.
        noise: Noise level.
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    rng = np.random.RandomState(seed)
    n1 = n // 2
    n2 = n - n1
    angles1 = rng.uniform(0, 2 * np.pi, n1)
    angles2 = rng.uniform(0, 2 * np.pi, n2)
    r1 = 0.4 + rng.randn(n1) * noise
    r2 = 0.8 + rng.randn(n2) * noise
    x1 = np.stack([r1 * np.cos(angles1), r1 * np.sin(angles1)], axis=1)
    x2 = np.stack([r2 * np.cos(angles2), r2 * np.sin(angles2)], axis=1)
    samples = np.concatenate([x1, x2], axis=0)
    return torch.from_numpy(samples).float()


def swiss_roll(
    n: int, noise: float = 0.03, seed: Optional[int] = None
) -> torch.Tensor:
    """2D swiss roll (spiral), matching official notebook implementation.

    Args:
        n: Number of samples.
        noise: Noise level.
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    u = torch.rand(n, generator=g)
    t = 0.5 * math.pi + 4.0 * math.pi * u
    pts = torch.stack([t * torch.cos(t), t * torch.sin(t)], dim=1)
    pts = pts / (pts.abs().max() + 1e-8)
    if noise > 0:
        pts = pts + noise * torch.randn(pts.shape, generator=g)
    return pts


def checkerboard(
    n: int, noise: float = 0.05, seed: Optional[int] = None
) -> torch.Tensor:
    """Checkerboard pattern, matching official notebook implementation.

    Args:
        n: Number of samples.
        noise: Noise level.
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    b = torch.randint(0, 2, (n,), generator=g)
    i = torch.randint(0, 2, (n,), generator=g) * 2 + b
    j = torch.randint(0, 2, (n,), generator=g) * 2 + b
    u = torch.rand(n, generator=g)
    v = torch.rand(n, generator=g)
    pts = torch.stack([i + u, j + v], dim=1) - 2.0
    pts = pts / 2.0
    if noise > 0:
        pts = pts + noise * torch.randn(pts.shape, generator=g)
    return pts


def bimodal(
    n: int, sep: float = 1.2, std: float = 0.15, seed: Optional[int] = None
) -> torch.Tensor:
    """Two Gaussians separated along the x-axis (reproduces paper Fig. 3).

    Args:
        n: Number of samples.
        sep: Distance between centers.
        std: Standard deviation of each mode.
        seed: Random seed.

    Returns:
        Samples of shape [n, 2].
    """
    rng = np.random.RandomState(seed)
    n1 = n // 2
    n2 = n - n1
    s1 = rng.randn(n1, 2) * std + np.array([-sep / 2, 0.0])
    s2 = rng.randn(n2, 2) * std + np.array([sep / 2, 0.0])
    samples = np.concatenate([s1, s2], axis=0)
    return torch.from_numpy(samples).float()


DISTRIBUTIONS = {
    "gaussian_mixture": gaussian_mixture,
    "two_moons": two_moons,
    "concentric_rings": concentric_rings,
    "swiss_roll": swiss_roll,
    "checkerboard": checkerboard,
    "bimodal": bimodal,
}


def sample_distribution(
    name: str, n: int, seed: Optional[int] = None, **kwargs: float
) -> torch.Tensor:
    """Sample from a named distribution.

    Args:
        name: Distribution name (one of DISTRIBUTIONS keys).
        n: Number of samples.
        seed: Random seed.
        **kwargs: Additional keyword arguments for the distribution.

    Returns:
        Samples of shape [n, 2].
    """
    if name not in DISTRIBUTIONS:
        raise ValueError(
            f"Unknown distribution '{name}'. Choose from: {list(DISTRIBUTIONS.keys())}"
        )
    return DISTRIBUTIONS[name](n, seed=seed, **kwargs)
