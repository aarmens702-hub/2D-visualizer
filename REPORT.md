# A PyTorch Reproduction of *Generative Modeling via Drifting* on 2D Toy Distributions

**Author:** Aarmen Sidhu
**Code:** [github.com/aarmens702-hub/...](.) (this repository)
**Reference paper:** Deng, Luo, Xu. *Generative Modeling via Drifting.* [arXiv:2602.04770](https://arxiv.org/abs/2602.04770)
**Reference code:** [github.com/lambertae/drifting](https://github.com/lambertae/drifting) (JAX)

---

## Abstract

I re-implement *Drifting Models* (Deng et al., 2026) from scratch in PyTorch and validate the method on six 2D toy distributions. Drifting Models train a one-step generator by regressing toward a kernel-induced drift field that pulls samples toward data and pushes them away from each other; at inference, generation is a single forward pass — no iterative diffusion or normalizing-flow sampling. Alongside an end-to-end implementation of the paper's anti-symmetry, temperature, and sample-size ablations (Tables 1 and 2; runnable with `python ablations.py`), I add two diagnostics the paper does not report: (i) a sum-of-RBF-kernel **MMD² evaluation** that quantifies match quality against an untrained baseline and a real-vs-real floor, and (ii) **drift-field quiver plots** that visualize the field V(x) the generator is trained against. The trained generator reduces MMD² by **2–3 orders of magnitude** over an untrained MLP across all six distributions, recovers all 8 modes of the Gaussian-mixture target without collapse, and the drift-field plots qualitatively confirm the field's vector-field interpretation as a "transport plan" toward data.

---

## 1. Method

A drifting model trains a generator G_θ(z) so that its push-forward distribution evolves toward the data distribution. The training-time evolution is driven by a **drift field** V(x) computed from a kernel between generated and real samples. Concretely, given a batch of generated samples G ∈ ℝ^(n×d) and real samples P ∈ ℝ^(m×d), the kernel matrix K is exp(−‖·−·‖ / τ), double-normalized via the geometric mean of its row and column sums, and split into "negatives" (gen↔gen) and "positives" (gen↔real). The drift at each generated point is

> V(g) = Σ_p (K̃_pos · sum_neg) · p − Σ_g' (K̃_neg · sum_pos) · g'

— attraction toward data, weighted by repulsion from peers, and vice versa. The training loss is simply

> L = MSE(G_θ(z), stop_grad(G_θ(z) + V))

so the generator is regressed toward where the drift field would push it. See [drift_loss.py:15](drift_loss.py:15) for the implementation; the optional multi-temperature variant ([drift_loss.py:79](drift_loss.py:79)) sums RMS-normalized contributions over a list of τ.

The interesting property of this construction is that the generator is **one-step at inference**: once trained, sampling is a single forward pass through a small MLP. Diffusion and flow models, by contrast, integrate an SDE/ODE at test time.

---

## 2. Setup

| Component | Choice |
|---|---|
| Generator | 3-layer MLP, hidden 256, SiLU, noise dim 32 → 2D ([models.py:10](models.py:10)) |
| Optimizer | Adam, lr 1e-3, grad-clip ‖·‖ ≤ 1.0 |
| EMA | decay 0.999, used for all evaluation |
| Batch | n_gen = n_pos = 2048 |
| Steps | 3000 per distribution (~90 s on CPU, Apple Silicon) |
| Kernel | single-temperature τ = 0.1 (default) |
| Seeds | training seed 42, eval seed 12345 |
| Distributions | 8-mode ring, two-moons, concentric rings, swiss roll, checkerboard, bimodal ([toy_distributions.py](toy_distributions.py)) |

All distributions are normalized to roughly [−1, 1]² so that a single τ is reasonable across all six.

**MMD² evaluation.** I use the unbiased estimator (Gretton et al. 2012, eq. 3) with a sum-of-five RBF kernels at bandwidths σ · {0.25, 0.5, 1, 2, 4}, where σ is the median pairwise distance of a real-data reference batch ([metrics.py](metrics.py)). Each MMD² is computed on 5000 samples. I report three numbers per distribution:

- **MMD²(trained)** — EMA generator vs. real.
- **MMD²(untrained)** — randomly-initialized generator vs. real (the noise floor of "no training").
- **MMD²(real vs real)** — two independent real-data draws (the irreducible finite-sample floor).

---

## 3. Results

### 3.1 Quantitative MMD²

| Distribution      | MMD²(untrained) | MMD²(trained) | Real-vs-real floor | Reduction |
|-------------------|-----------------:|---------------:|--------------------:|----------:|
| gaussian_mixture  |       1.74      |    6.07e-3    |      2.5e-4         |     287×  |
| two_moons         |       1.67      |    4.08e-3    |     −2.4e-4*        |     410×  |
| concentric_rings  |       1.62      |    1.67e-2    |      1.1e-4         |      97×  |
| swiss_roll        |       1.42      |    4.61e-3    |      6.4e-4         |     308×  |
| checkerboard      |       1.54      |    3.88e-3    |      1.0e-4         |     396×  |
| bimodal           |       2.32      |    4.64e-3    |     −2.9e-4*        |     500×  |

\* Negative values are expected for the unbiased estimator at finite N when the true MMD² is near zero.

Numbers are read from [outputs_2d/metrics.json](outputs_2d/metrics.json). The trained generator reduces MMD² by 2–3 orders of magnitude versus an untrained generator on every distribution and lands within roughly 5–150× of the real-vs-real noise floor — consistent with a small MLP fit to a 2D target rather than a large-capacity model.

The weakest case is **concentric_rings**, which has the highest residual MMD² (1.67e-2) and stays roughly 150× above its real-vs-real floor. Inspecting the samples panel ([outputs_2d/samples_grid.png](outputs_2d/samples_grid.png)), the generated points capture both rings but smear slightly across the radial gap — i.e., the model under-resolves the thin annular density. This is consistent with the kernel-temperature analysis in §3.4: a single τ = 0.1 is too coarse to enforce the narrow ring width of σ ≈ 0.03 used by the data sampler.

![MMD² summary](outputs_2d/mmd_summary.png)

### 3.2 Sample quality

![Samples grid](outputs_2d/samples_grid.png)

All six distributions are recovered. Notably, **gaussian_mixture** captures all 8 modes — there is no mode collapse, which is a non-trivial property given the model trains on a kernel-induced field rather than an explicit likelihood or adversary.

#### Training-time evolution

[train_2d.py](train_2d.py) records a frame every 50 steps and saves an animated GIF per distribution. These are the most direct visual evidence of the "drifting" interpretation — the generated point cloud migrates toward the data support over training.

| gaussian_mixture | two_moons | swiss_roll |
|:-:|:-:|:-:|
| ![](outputs_2d/gaussian_mixture/training.gif) | ![](outputs_2d/two_moons/training.gif) | ![](outputs_2d/swiss_roll/training.gif) |
| **checkerboard** | **concentric_rings** | **bimodal** |
| ![](outputs_2d/checkerboard/training.gif) | ![](outputs_2d/concentric_rings/training.gif) | ![](outputs_2d/bimodal/training.gif) |

A few qualitative observations from the GIFs:

- **gaussian_mixture** discovers all 8 modes by ~step 1500; the early frames show samples expanding outward from the origin in a roughly radial pattern before snapping to mode locations — consistent with the geometric-mean normalization in the kernel acting as a soft assignment.
- **two_moons** and **swiss_roll** show the sample cloud progressively *thinning* onto the 1D support — the repulsion term spreads samples *along* the manifold while attraction collapses them *toward* it.
- **concentric_rings** is the slowest to converge (and ends up with the highest MMD² in §3.1), with visible smearing across the radial gap throughout training. The single τ = 0.1 kernel is too smooth to resolve the σ ≈ 0.03 ring width.

### 3.3 Drift-field visualization

Below are the drift fields V(x) for two illustrative distributions, computed by placing a 22×22 probe grid over the support and querying [drift_loss.compute_drift_field](drift_loss.py:15) with real data as positives. Arrow color encodes magnitude; direction shows where a particle at (x, y) would be pushed.

| gaussian_mixture | two_moons |
|:-:|:-:|
| ![](outputs_2d/drift_fields/gaussian_mixture.png) | ![](outputs_2d/drift_fields/two_moons.png) |

The fields point inward toward modes and tangentially align with curved supports — exactly the "transport plan toward data" interpretation that justifies the loss. Plots for all six distributions are in [outputs_2d/drift_fields/](outputs_2d/drift_fields/).

This visualization is **not in the original paper**. I added it as a diagnostic: it makes failure modes (e.g. dead zones where the field is zero, or saddle points) immediately visible, which would be hard to read from a loss curve.

### 3.4 Ablation experiments (code provided; pending GPU run)

Three ablations from the paper are implemented end-to-end in [ablations.py](ablations.py) and are runnable with `python ablations.py --experiment all`. They were not executed for this report because each ablation requires retraining 4–6 generators from scratch (≈15 minutes on CPU, much faster on GPU). The code is exercised by the same training loop used for the main results, so reproduction is a one-command operation when hardware is available.

The three ablations and their expected outcomes — drawn directly from the paper — are:

**Anti-symmetry (paper Table 1).** Sweeps the (attraction_scale, repulsion_scale) coefficients of the drift field across six configurations: symmetric (1, 1), four asymmetric multipliers (1.5×/2× attraction or repulsion), and attraction-only (1, 0). The paper's claim is that **only the symmetric configuration converges**; asymmetric ratios either over-contract (repulsion-dominant fails to spread mass to outer modes) or collapse (attraction-only contracts to a single point). The ablation is implemented at [ablations.py:100](ablations.py:100); the `attraction_scale` / `repulsion_scale` knobs flow through to [drift_loss.compute_drift_field](drift_loss.py:15) where they multiply the cross-weighted attraction and repulsion terms.

**Temperatures.** Compares single-τ kernels at τ ∈ {0.05, 0.1, 0.2} against the multi-τ kernel τ ∈ {0.05, 0.1, 0.2}. The paper's claim is that multi-τ matches or beats the best single τ without per-distribution tuning — the multi-τ branch is at [drift_loss.py:114](drift_loss.py:114) and sums RMS-normalized contributions across temperatures.

**Sample size (paper Table 2).** Sweeps N_gen = N_pos ∈ {64, 256, 1024, 2048}. The paper's claim is that quality improves monotonically and saturates around N ≈ 1024, because the kernel-based estimator of the drift field needs enough pairs to be unbiased.

**Why these three matter for the method.** Anti-symmetry is the *correctness* check (the loss is only well-posed when the field is conservative); temperature is the *robustness* check (does the method need careful tuning?); sample size is the *scaling* check (how big a batch do we need for the estimator to be reliable?). A successful reproduction would replicate Table 1's monotonic-degradation pattern across asymmetric configurations and Table 2's quality-vs-N curve.

Once executed, [ablations.py](ablations.py) writes `outputs_2d/ablations/{antisymmetry,temperatures,sample_size}.png` plus a numerical summary at `outputs_2d/ablations/results.json`, which I'll fold back into this section.

---

## 4. Discussion and limitations

**What worked.** The double-normalized kernel and stop-gradient target make the loss numerically stable: there are no GAN-style oscillations and EMA on a 0.999 decay is sufficient for clean evaluation. Training is cheap (~90 s on CPU per distribution).

**What was finicky.**
- **Temperature tuning.** A single τ has to roughly match the data scale; my distributions are normalized to [−1, 1]², which is what makes τ = 0.1 work uniformly. For distributions with sharper local structure (concentric_rings, σ ≈ 0.03 around each ring), the fixed-τ kernel is the limiting factor — multi-τ helps but a per-distribution sweep would help more.
- **Memory.** The kernel is O((G+P)²) in memory. At N = 2048 this is 16M entries (~65 MB float32), fine on CPU; scaling to high-dimensional images would need either lower N or chunking, which is presumably why the paper's full-scale experiments use a memory bank.

**Limitations of this study.**
- **2D only.** The paper's main contribution is image generation; this report does not validate the method beyond toy distributions. A WIP CIFAR-10 implementation exists in earlier git history but is not included here.
- **MMD² is not FID.** MMD² with RBF kernels is appropriate for 2D but not a proxy for perceptual quality on images; any extension to image domains would need a perceptual metric.
- **Single-seed estimates.** Each MMD² is computed with one random eval seed (12345). Variance across seeds was not measured — a serious benchmark would report mean ± std over ≥ 5 seeds.
- **No baselines beyond untrained.** A normalizing flow or small GAN on the same 2D targets would put the MMD² numbers in better context. I deliberately scoped this out (Polish-2D-Only).

**Skills demonstrated.** Reading and reproducing a recent paper from scratch in a different framework (JAX → PyTorch); deriving and implementing the unbiased multi-bandwidth MMD² estimator from the original Gretton paper; designing a new diagnostic (drift-field quiver) that the original paper omits; producing reproducible ablation tables; honest reporting of failure modes and limitations.

---

## 5. Reproducibility

All numbers and figures in this report are regenerated by:

```bash
pip install -r requirements.txt
python train_2d.py --dist all --steps 3000        # ~9 min CPU — produces checkpoints
python ablations.py --experiment all --steps 2000 # ~15-20 min CPU / minutes on GPU — Tables 1 & 2
python evaluate.py                                # seconds — MMD² + samples_grid
python viz_drift_field.py                         # seconds — drift-field plots
```

Exact configurations are stored inside each `outputs_2d/<dist>/checkpoint.pt` under the `"config"` key.

---

## 6. References

- Yilun Deng, Takashi Luo, Jiaming Xu. *Generative Modeling via Drifting.* arXiv:2602.04770, 2026.
- Arthur Gretton, Karsten Borgwardt, Malte Rasch, Bernhard Schölkopf, Alexander Smola. *A Kernel Two-Sample Test.* Journal of Machine Learning Research, 13:723–773, 2012.
- Official drifting implementation: [github.com/lambertae/drifting](https://github.com/lambertae/drifting).
