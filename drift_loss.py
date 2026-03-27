"""Core drift loss implementation for Drifting Models.

Faithfully based on the official demo notebook (lambertae/drifting), with
multi-temperature support from the full paper (Deng et al., 2026).

The drifting field V drives generated samples toward the data distribution via
attraction to real samples and repulsion from other generated samples.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


def compute_drift_field(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.1,
    attraction_scale: float = 1.0,
    repulsion_scale: float = 1.0,
) -> torch.Tensor:
    """Compute drift field V for a single temperature.

    This matches the official notebook implementation. The kernel is
    exp(-dist/temp), normalized via the geometric mean of row and column sums
    (equivalent to sqrt(softmax_row * softmax_col) of the affinity matrix).

    Args:
        gen: Generated samples [G, D].
        pos: Data (positive) samples [P, D].
        temp: Temperature for the kernel.
        attraction_scale: Scale for attraction term (1.0 for anti-symmetry).
        repulsion_scale: Scale for repulsion term (1.0 for anti-symmetry).

    Returns:
        Drift vectors V of shape [G, D].
    """
    G = gen.shape[0]
    targets = torch.cat([gen, pos], dim=0)  # [G+P, D]

    # Pairwise L2 distances from generated to all targets
    dist = torch.cdist(gen, targets)  # [G, G+P]

    # Mask self-interactions (generated points are their own negatives)
    dist[:, :G].fill_diagonal_(1e6)

    # Exponential kernel
    kernel = (-dist / temp).exp()  # [G, G+P]

    # Double normalization: geometric mean of row and column normalization
    # This is equivalent to sqrt(softmax(logits, dim=-1) * softmax(logits, dim=-2))
    row_sum = kernel.sum(dim=-1, keepdim=True)  # [G, 1]
    col_sum = kernel.sum(dim=-2, keepdim=True)  # [1, G+P]
    normalizer = (row_sum * col_sum).clamp(min=1e-12).sqrt()
    nk = kernel / normalizer  # [G, G+P]

    # Split into positive and negative affinities
    nk_neg = nk[:, :G]   # [G, G] — affinity to other generated (negatives)
    nk_pos = nk[:, G:]   # [G, P] — affinity to data (positives)

    # Cross-weighted drift coefficients
    sum_neg = nk_neg.sum(dim=-1, keepdim=True)  # [G, 1]
    sum_pos = nk_pos.sum(dim=-1, keepdim=True)  # [G, 1]

    # Attraction: weighted pull toward positive samples, scaled by negative affinity
    pos_coeff = nk_pos * sum_neg * attraction_scale  # [G, P]
    #where the real samples are pulling it
    drift_pos = pos_coeff @ pos  # [G, P] @ [P, D] = [G, D]

    # Repulsion: weighted push from negative samples, scaled by positive affinity
    neg_coeff = nk_neg * sum_pos * repulsion_scale  # [G, G]
    #where the generated samples are pushing/pulling from
    drift_neg = neg_coeff @ gen  # [G, G] @ [G, D] = [G, D]

    V = drift_pos - drift_neg  # [G, D]
    return V


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.1,
    tau_list: Optional[Tuple[float, ...]] = None,
    attraction_scale: float = 1.0,
    repulsion_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute drift field V, optionally with multiple temperatures.

    When tau_list is provided, computes V for each temperature, normalizes each
    by its RMS, and sums them. This is the multi-temperature approach from the
    full paper. When tau_list is None, uses the single-temperature `temp`.

    Args:
        gen: Generated samples [G, D].
        pos: Data (positive) samples [P, D].
        temp: Temperature for single-temperature mode.
        tau_list: Optional tuple of temperatures for multi-temperature mode.
        attraction_scale: Scale for attraction (1.0 for anti-symmetry).
        repulsion_scale: Scale for repulsion (1.0 for anti-symmetry).

    Returns:
        Tuple of (V, info_dict) where V is the drift field [G, D].
    """
    info: Dict[str, float] = {}

    if tau_list is None or len(tau_list) == 1:
        t = tau_list[0] if tau_list else temp
        V = compute_drift_field(gen, pos, temp=t,
                                attraction_scale=attraction_scale,
                                repulsion_scale=repulsion_scale)
        info["drift_rms"] = (V ** 2).mean().sqrt().item()
        return V, info

    # Multi-temperature: sum RMS-normalized contributions
    V_total = torch.zeros_like(gen)
    for tau in tau_list:
        V_tau = compute_drift_field(gen, pos, temp=tau,
                                    attraction_scale=attraction_scale,
                                    repulsion_scale=repulsion_scale)
        rms = (V_tau ** 2).mean().clamp(min=1e-8).sqrt()
        V_total = V_total + V_tau / rms
        info[f"drift_rms_tau{tau}"] = rms.item()

    info["drift_rms"] = (V_total ** 2).mean().sqrt().item()
    return V_total, info


def drifting_loss(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.1,
    tau_list: Optional[Tuple[float, ...]] = None,
    attraction_scale: float = 1.0,
    repulsion_scale: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the drifting loss: MSE(gen, stopgrad(gen + V)).

    The drift field V is computed under torch.no_grad() and the target
    gen + V is fully detached. Gradients only flow through gen.

    Args:
        gen: Generated samples [G, D] (requires_grad=True from the generator).
        pos: Data (positive) samples [G, D].
        temp: Temperature for single-temperature mode.
        tau_list: Optional tuple of temperatures for multi-temperature mode.
        attraction_scale: Scale for attraction (1.0 for anti-symmetry).
        repulsion_scale: Scale for repulsion (1.0 for anti-symmetry).

    Returns:
        Tuple of (loss, info_dict).
    """
    with torch.no_grad():
        V, info = compute_drift(
            gen, pos, temp=temp, tau_list=tau_list,
            attraction_scale=attraction_scale,
            repulsion_scale=repulsion_scale,
        )
        target = (gen + V).detach()

    loss = F.mse_loss(gen, target)
    info["loss"] = loss.item()
    return loss, info
