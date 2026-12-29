# Diffusion models from scratch

A class-conditional DDPM with classifier-free guidance, written in plain PyTorch and built in small phases: 2D toy data first, then MNIST, then CIFAR-10. The end goal is to show the sampling process as a live demo on [armansoylu.me](https://armansoylu.me).

**This is work in progress.** The toy, MNIST and CIFAR-10 models are done; the CIFAR-10 model reaches **FID 7.72**. The live demo comes next.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Training scaffold: multi-GPU, mixed precision, checkpoint and resume, time budget | Works; now trains the real model (`configs/smoke.yaml`) |
| 1 | Toy DDPM on 2D two-moons data with classifier-free guidance (`toy.py`) | Done (see below and [`SUMMARY.md`](SUMMARY.md)) |
| 2 | Class-conditional U-Net on MNIST, padded to 32×32 (`configs/mnist.yaml`) | Done (see below and [`SUMMARY.md`](SUMMARY.md)) |
| 3 | Same code on CIFAR-10, trained on Kaggle (`configs/cifar10.yaml`), sample grids, FID | Done, FID 7.72 (see below) |

Each phase is verified on its own before the next one depends on it. MNIST and CIFAR-10 run the same code: only the config changes.

## Run it

```bash
pip install -r requirements.txt

python checks.py                                                 # ~30 s; downloads MNIST on the first run
python train.py --config configs/smoke.yaml --out run/smoke      # a few minutes on CPU, tests the chain
python train.py --config configs/mnist.yaml --out run/mnist      # the real MNIST run
python sample.py --ckpt run/mnist/last.pt                        # figures in plots/

# CIFAR-10 on two GPUs (Kaggle)
torchrun --nproc_per_node=2 train.py --config configs/cifar10.yaml --out run/cifar10
```

On Kaggle, [`notebooks/mnist/train_mnist.ipynb`](notebooks/mnist/train_mnist.ipynb) and [`notebooks/cifar10/train_cifar10.ipynb`](notebooks/cifar10/train_cifar10.ipynb) do the whole run: each clones this repository, runs the checks, trains on every visible GPU with `torchrun`, and draws the figures. Notebook settings: *GPU T4 x2*, internet on.

`checks.py` tests every piece before a long run: data range and padding, the noise schedule, output shapes for all three configs, zero initialization, fitting a single batch, sensitivity to the timestep and the label, and both samplers against a case with a known answer.

## How the code is split

| File | What it holds |
|---|---|
| `diffusion.py` | The algorithm: noise schedule, forward process, training loss with label dropout, sampler with classifier-free guidance. Works for any tensor shape. |
| `unet.py` | The noise-prediction network. Built from the config: base channels, channel multipliers, residual blocks per level, attention resolutions. |
| `data.py` | MNIST and CIFAR-10 as uint8 tensors in memory, scaled to [-1, 1] per batch. MNIST is padded from 28×28 to 32×32. |
| `train.py` | Training loop: DDP, fp16 on GPU, EMA weights, warmup, gradient clipping, checkpoints, resume, time budget, sample grid every few thousand steps |
| `sample.py` | Figures from a checkpoint: a grid per class, a guidance sweep, and the reverse process step by step |
| `evaluate.py` | CIFAR-10 numbers: FID over guidance values, and a search for copied training images |
| `checks.py` | Pre-flight checks |
| `notebooks/` | Kaggle notebooks that clone the repository and run training end to end |
| `configs/` | `smoke.yaml` (tiny, CPU), `mnist.yaml` (6.5M parameters), `cifar10.yaml` (37M parameters) |
| `toy.py` | The 2D toy (phase 1), self-contained |
| `SUMMARY.md` | Step-by-step write-up: what each phase does, results, and every fix to the first drafts |

## The model

- U-Net with residual blocks (GroupNorm, SiLU, dropout) and self-attention at chosen resolutions and in the middle block
- Timestep: sinusoidal embedding and an MLP. Class: a learned embedding with one extra "no label" row for guidance. The two are added and fed to every residual block.
- Skip connections from every block of the down path to the matching block of the up path
- Nearest-neighbor upsampling followed by a convolution, which avoids the checkerboard pattern of transposed convolutions
- The last convolution of every residual block, every attention output and the final layer start at zero, so the untrained network is an identity map plus a zero output
- Linear noise schedule from 1e-4 to 0.02 over 1000 steps; the network predicts the added noise
- Classifier-free guidance: the label is dropped 10% of the time during training; sampling uses ε = ε_uncond + γ (ε_cond − ε_uncond)
- Samples come from an exponential moving average of the weights

| | MNIST | CIFAR-10 |
|---|---|---|
| Input | 1×32×32 | 3×32×32 |
| Base channels, multipliers | 64, (1, 2, 2) | 128, (1, 2, 2, 2) |
| Resolutions | 32 → 16 → 8 | 32 → 16 → 8 → 4 |
| Attention at | 8×8 | 16×16 and 8×8 |
| Parameters | 6.5M | 37M |

## Training scaffold

`train.py` targets Kaggle GPU sessions (2× T4, 12-hour limit), where a run has to survive being cut off.

- **One code path for one or many GPUs.** Runs as a single process, or under `torchrun` with `DistributedDataParallel`. Without a GPU it falls back to CPU and the `gloo` backend.
- **Mixed precision.** fp16 autocast with a gradient scaler on CUDA, switched off on CPU.
- **Atomic checkpoints.** A checkpoint is written to a temporary file and then renamed, so an interrupted write never leaves a broken file. The two most recent ones are kept as `last.pt` and `prev.pt`. Each holds the model, the EMA weights, the optimizer, the scaler and the config.
- **Automatic resume.** A run continues from `last.pt` in its output folder, or from the file given with `--resume`.
- **Time budget.** `--max-hours` stops the run before the session limit. All ranks agree on the stop, then a final checkpoint is saved.
- **Plain logging.** Step, loss, learning rate and iterations per second go to `log.jsonl`; sample grids go to `samples/`.

## Phase 1: toy DDPM on two moons

`toy.py` runs the whole algorithm on 2D points, where every step can be plotted: noise schedule, forward process, a small MLP that predicts the noise, training with 10% label dropout, and sampling with classifier-free guidance. The 158k-parameter model trains in about 5–6 minutes on a laptop CPU.

![CFG sweep](plots/toy_06_cfg.png)

| Guidance γ | Samples on the requested moon | Coverage of that moon |
|---|---|---|
| 0 (unconditional) | ~50% | 98–100% |
| 1 (conditional) | 100% | 99.9% |
| 3 (amplified) | 100% | ~97% |

Higher guidance trades diversity for class fidelity: at γ = 3 the moon gets thinner and its tips near the other class shrink. Sampling without the fresh noise term collapses every sample to a single point (coverage drops from 99.9% to 5%).

```bash
python toy.py             # loads run/toy_model.pt if present, otherwise trains
python toy.py --retrain   # train from scratch
```

## Phase 2: MNIST

The same algorithm with a 6.5M-parameter U-Net, trained for 10,000 steps on two Kaggle T4 GPUs in about 29 minutes. Ten samples per digit at γ = 3:

![MNIST samples](plots/mnist_grid.png)

The guidance sweep behaves as in the toy. At γ = 0 the label is ignored and some shapes aren't real digits, at γ = 1 every column shows its own digit, and higher values make the strokes bolder. Each column starts from the same noise.

![MNIST guidance sweep](plots/mnist_cfg.png)

The digits take shape between t = 500 and t = 250; the remaining steps remove the leftover noise.

![MNIST reverse process](plots/mnist_reverse.png)

## Phase 3: CIFAR-10

The same code with a 37M-parameter U-Net, trained for 50,000 steps on two Kaggle T4 GPUs in about 6 hours. Ten samples per class at γ = 3:

![CIFAR-10 samples](plots/cifar10_grid.png)

Guidance matters much more here than on MNIST. At γ = 1 some columns are still unrecognizable; at γ = 3 almost every one is clearly its class. Each column starts from the same noise.

![CIFAR-10 guidance sweep](plots/cifar10_cfg.png)

![CIFAR-10 reverse process](plots/cifar10_reverse.png)

### FID

Measured against the 50,000 training images, sampling with 100-step DDIM:

| Images | γ = 0 | γ = 1 | γ = 1.5 | γ = 2 | γ = 3 |
|---|---|---|---|---|---|
| 10,000 | 18.06 | 13.48 | **9.68** | 9.69 | 13.57 |
| 50,000 | | | **7.72** | | |

Real test images score 3.15 with the same code. Moderate guidance is best: γ = 3 gives cleaner single images but less variety.

### Does it copy the training images?

No sign of it. Generated images are on average farther from their closest training image than real test photos are. The figure shows the ten closest cases out of 10,000: similar scenes, different pictures.

![Closest training images](plots/cifar10_nearest.png)

```bash
pip install --no-deps pytorch-fid     # Inception weights used for published FID values
torchrun --nproc_per_node=2 evaluate.py --ckpt run/cifar10/last.pt
```

## Next steps

1. Show the sampling process as a live demo
