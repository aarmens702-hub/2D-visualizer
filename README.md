# 2D Visualizer — Drifting Models in PyTorch

I read the [Drifting Models paper](https://arxiv.org/abs/2602.04770) (Deng, Luo, Xu, 2026) and wanted to actually see what the drift loss does, so I ported it to PyTorch and watched it train on a bunch of 2D toy distributions. The result is this repo.

The interesting bit about drifting models: most generative models (diffusion, flows) iterate at sampling time. Drifting models do the iteration at *training* time, via a kernel-based field that pulls samples toward data and pushes them away from each other. Once trained, sampling is just a single forward pass through a small MLP. That's it.

The original code is in JAX. I wanted to (a) check I actually understood the method by re-implementing it from scratch, and (b) get pretty pictures out of it.

If you want the writeup with the math, metrics, and limitations: [REPORT.md](REPORT.md).

## What's in here

```
drift_loss.py           core drift loss (kernel + double normalization)
models.py               MLP generator + EMA wrapper
toy_distributions.py    6 target distributions
train_2d.py             training loop, saves GIFs + loss curves
ablations.py            reproduces paper Tables 1 and 2
metrics.py              unbiased MMD² with multi-bandwidth RBF kernels
evaluate.py             scores all checkpoints, makes the summary plots
viz_drift_field.py      quiver plot of the drift field (not in the paper)
REPORT.md               the writeup
```

## Results

After 3000 training steps per distribution, MMD² against the real distribution is 100x to 500x lower than an untrained MLP of the same architecture:

| Distribution      | MMD² untrained | MMD² trained | reduction |
|-------------------|---------------:|-------------:|----------:|
| gaussian_mixture  |       1.74     |   6.07e-3    |     287×  |
| two_moons         |       1.67     |   4.08e-3    |     410×  |
| concentric_rings  |       1.62     |   1.67e-2    |      97×  |
| swiss_roll        |       1.42     |   4.61e-3    |     308×  |
| checkerboard      |       1.54     |   3.88e-3    |     396×  |
| bimodal           |       2.32     |   4.64e-3    |     500×  |

`concentric_rings` is the weak one. The single-temperature kernel is too smooth to resolve the thin annular density there. More on that in the report.

![MMD² summary](outputs_2d/mmd_summary.png)
![Samples grid](outputs_2d/samples_grid.png)

The fun part is watching the point cloud find the data:

| gaussian_mixture | two_moons | swiss_roll |
|:-:|:-:|:-:|
| ![](outputs_2d/gaussian_mixture/training.gif) | ![](outputs_2d/two_moons/training.gif) | ![](outputs_2d/swiss_roll/training.gif) |

## Running it

```bash
pip install -r requirements.txt

# train one distribution
python train_2d.py --dist gaussian_mixture --steps 3000

# train all six
python train_2d.py --dist all --steps 3000

# score the checkpoints
python evaluate.py

# render the drift-field quiver plots
python viz_drift_field.py

# reproduce the paper's anti-symmetry, temperature, and sample-size ablations
python ablations.py --experiment all
```

On CPU (Apple Silicon) one distribution takes about 90 seconds. All six is ~9 minutes. The full ablation sweep is 15-20 minutes on CPU and noticeably faster on a GPU.

### CLI flags for `train_2d.py`

| flag | default | what it does |
|---|---|---|
| `--dist` | `gaussian_mixture` | distribution name or `all` |
| `--steps` | `3000` | training steps |
| `--n_gen` | `2048` | generated samples per step |
| `--n_pos` | `2048` | data samples per step |
| `--temp` | `0.1` | kernel temperature |
| `--tau` | none | multi-temperature list, e.g. `--tau 0.05 0.1 0.2` |
| `--noise_dim` | `32` | input noise dim |
| `--lr` | `1e-3` | learning rate |
| `--seed` | `42` | random seed |
| `--output_dir` | `outputs_2d` | where stuff gets saved |
| `--device` | auto | `cpu` or `cuda` |

## Output layout

```
outputs_2d/
├── <distribution>/
│   ├── training.gif      # one frame every 50 steps
│   ├── loss_curve.png
│   └── checkpoint.pt     # weights, EMA, optimizer, full config
├── drift_fields/         # quiver plots, one per distribution
├── ablations/            # produced by ablations.py
├── metrics.json          # produced by evaluate.py
├── mmd_summary.png
└── samples_grid.png
```

## Distributions

`gaussian_mixture` (ring of 8 Gaussians), `two_moons`, `concentric_rings`, `swiss_roll`, `checkerboard`, `bimodal`. All normalized to roughly [-1, 1]² so a single kernel temperature works across the board.

## Differences from the official JAX repo

- PyTorch, not JAX.
- 2D only. The original handles high-dimensional images. I had a CIFAR-10 branch going at one point, then reverted it.
- 3-layer MLP, 256 hidden, SiLU activations. Nothing fancy.
- Optional multi-temperature kernel from the full paper, off by default.

The kernel and drift computation (double normalization, cross-weighted attraction/repulsion, stop-gradient target) match the official notebook.

## Citation

```bibtex
@article{deng2026drifting,
  title={Generative Modeling via Drifting},
  author={Deng, Yilun and Luo, Takashi and Xu, Jiaming},
  journal={arXiv preprint arXiv:2602.04770},
  year={2026}
}
```
