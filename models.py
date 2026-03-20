"""Generator network for 2D drifting model experiments."""

import copy
from typing import Optional

import torch
import torch.nn as nn


class MLPGenerator(nn.Module):
    """MLP generator that maps noise to 2D points.

    Architecture: Linear -> SiLU -> ... -> Linear

    Args:
        noise_dim: Dimension of input noise vector.
        out_dim: Dimension of output (2 for 2D).
        hidden_dim: Width of hidden layers.
        n_layers: Number of hidden layers.
    """

    def __init__(
        self,
        noise_dim: int = 32,
        out_dim: int = 2,
        hidden_dim: int = 256,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(noise_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map noise to output space.

        Args:
            z: Noise tensor of shape [B, noise_dim] or [B, N, noise_dim].

        Returns:
            Generated points with same leading dims and out_dim last dim.
        """
        return self.net(z)


class EMA:
    """Exponential Moving Average of model parameters.

    Args:
        model: The model whose parameters to track.
        decay: EMA decay factor (e.g. 0.999).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters."""
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def module(self) -> nn.Module:
        """Return the EMA model."""
        return self.shadow
