"""Quantitative metrics for 2D distribution matching.

Implements the unbiased estimator of squared Maximum Mean Discrepancy (MMD^2)
with a sum-of-RBF-kernels (multi-bandwidth, median-heuristic-anchored).

Reference: Gretton et al., "A Kernel Two-Sample Test", JMLR 2012, eq. (3).
"""

from typing import Sequence, Tuple

import torch


def _pairwise_sq_dists(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances between rows of a [N, D] and b [M, D]."""
    return torch.cdist(a, b, p=2.0).pow(2)


def median_heuristic_bandwidth(x: torch.Tensor, max_pts: int = 2000) -> float:
    """Median pairwise distance of x — the standard MMD bandwidth heuristic."""
    if x.shape[0] > max_pts:
        idx = torch.randperm(x.shape[0])[:max_pts]
        x = x[idx]
    d = torch.cdist(x, x, p=2.0)
    n = d.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=d.device)
    return float(d[mask].median().item())


def mmd2_rbf(
    x: torch.Tensor,
    y: torch.Tensor,
    bandwidths: Sequence[float],
) -> float:
    """Unbiased MMD^2 with a sum of RBF kernels k(a,b) = sum_i exp(-||a-b||^2 / (2*sigma_i^2)).

    Args:
        x: Samples from distribution P, shape [N, D].
        y: Samples from distribution Q, shape [M, D].
        bandwidths: Sequence of RBF bandwidths sigma. Multi-bandwidth makes the
            metric robust to the scale of the data.

    Returns:
        Unbiased MMD^2 estimate. Can be slightly negative on finite samples
        when the true MMD is near zero — that is expected.
    """
    x = x.float()
    y = y.float()
    dxx = _pairwise_sq_dists(x, x)
    dyy = _pairwise_sq_dists(y, y)
    dxy = _pairwise_sq_dists(x, y)

    kxx = torch.zeros_like(dxx)
    kyy = torch.zeros_like(dyy)
    kxy = torch.zeros_like(dxy)
    for sigma in bandwidths:
        gamma = 1.0 / (2.0 * sigma ** 2)
        kxx = kxx + (-gamma * dxx).exp()
        kyy = kyy + (-gamma * dyy).exp()
        kxy = kxy + (-gamma * dxy).exp()

    n = x.shape[0]
    m = y.shape[0]
    # Unbiased: drop the diagonal of kxx and kyy.
    kxx_offdiag = (kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
    kyy_offdiag = (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
    kxy_mean = kxy.mean()
    return float((kxx_offdiag + kyy_offdiag - 2.0 * kxy_mean).item())


def default_bandwidths(reference: torch.Tensor) -> Tuple[float, ...]:
    """Bandwidths anchored to the median pairwise distance of `reference`.

    Returns five bandwidths spanning sigma * {0.25, 0.5, 1, 2, 4}, which is the
    common multi-bandwidth scheme used in MMD GAN papers.
    """
    sigma = max(median_heuristic_bandwidth(reference), 1e-3)
    return tuple(sigma * s for s in (0.25, 0.5, 1.0, 2.0, 4.0))
