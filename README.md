# 2D Visualizer

PyTorch port of the [Drifting Models paper](https://arxiv.org/abs/2602.04770) (Deng et al., 2026), tried out on six 2D toy distributions.

I read the paper, wasn't sure I really understood what the drift loss was doing, and figured the fastest way to find out was to re-implement it and watch it train. The interesting thing about drifting models, compared to diffusion or flows: there's no iterative sampler. You train an MLP with a kernel-based drift field that pulls samples toward the data and pushes them apart, and at inference you run one forward pass. That's the whole pitch.

Math, ablations, and a more careful writeup are in [REPORT.md](REPORT.md). This is the short version.

## running it

```bash
pip install -r requirements.txt
python train_2d.py --dist all --steps 3000
python evaluate.py
python viz_drift_field.py
```

`--dist` takes any of `gaussian_mixture`, `two_moons`, `concentric_rings`, `swiss_roll`, `checkerboard`, `bimodal`, or `all`. There's a `--tau 0.05 0.1 0.2` flag for the multi-temperature kernel if you want it; the single-temperature version is enough for most of these.

On a Mac (M-series, CPU) one distribution takes around 90 seconds. All six is about 9 minutes. The ablation sweep (`python ablations.py --experiment all`) is 15-20 minutes on CPU.

## results

After 3000 steps, MMD² drops by 100-500x compared to an untrained MLP of the same architecture. Best three:

| distribution | trained | untrained | reduction |
|--------------|---------|-----------|-----------|
| bimodal      | 4.6e-3  | 2.32      | 500x      |
| two_moons    | 4.1e-3  | 1.67      | 410x      |
| checkerboard | 3.9e-3  | 1.54      | 396x      |

Full table is in [REPORT.md](REPORT.md). The case this method struggles with is `concentric_rings`, only ~97x reduction. The single-temperature kernel is too coarse to resolve thin annular structure. Multi-temperature helps a bit, not as much as I'd hoped.

The fun part is watching it train:

| gaussian_mixture | two_moons | swiss_roll |
|:-:|:-:|:-:|
| ![](outputs_2d/gaussian_mixture/training.gif) | ![](outputs_2d/two_moons/training.gif) | ![](outputs_2d/swiss_roll/training.gif) |

I also added a quiver plot of the drift field (in `outputs_2d/drift_fields/`). Not in the paper, but it's the clearest way to see what the loss is actually doing.

## notes

The official implementation is in JAX. This is a PyTorch re-implementation, 2D only. I started porting the CIFAR-10 branch too, but rolled it back. Validation effort wasn't worth it for what I wanted to learn, and the 2D experiments already cover that.

The kernel + drift computation (double-normalized affinity, cross-weighted attraction/repulsion, stop-gradient on the target) match the official notebook.

## citation

```bibtex
@article{deng2026drifting,
  title={Generative Modeling via Drifting},
  author={Deng, Yilun and Luo, Takashi and Xu, Jiaming},
  journal={arXiv preprint arXiv:2602.04770},
  year={2026}
}
```
