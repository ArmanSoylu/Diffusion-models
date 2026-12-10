# Diffusion Project: Summary

Last updated: December 10, 2026 · Status: **toy stage done**, MNIST next.

---

## 1. What is this project?

A class-conditional diffusion model written from scratch: **DDPM + classifier-free guidance (CFG)**. It has two goals:

- produce results worth showing in a portfolio,
- leave a codebase where every line can be explained.

That's why the project follows one rule: **each stage adds exactly one new difficulty.** When something breaks, you know what broke it.

| Stage | What | New difficulty | Status |
|---|---|---|---|
| Kaggle chain | DDP + fp16 + checkpoint/resume (`train.py`) | infrastructure | tested (with a dummy model) |
| **Toy** | 2D two moons, DDPM + CFG (`toy.py`) | the algorithm | **done** |
| MNIST | same algorithm + small UNet | network architecture | next |
| CIFAR-10 / AFHQ 64 px | long training runs on Kaggle | scale | — |
| Write-up + site | trajectories, γ slider | presentation | — |

Dropped from the plan: Tiny ImageNet, the TPU/JAX port. Deferred: flow matching, latent diffusion.

---

## 2. Running it

```
py toy.py             # loads run/toy_model.pt if it exists (~25 s)
py toy.py --retrain   # trains from scratch (~5-6 min on CPU)
```

- **Plots:** `plots/toy_01 … toy_08.png`
- **Model:** `run/toy_model.pt` (not in git)
- **Checks:** the script runs a check after each step and prints `[OK]` / `[FAIL]`. Currently **9/9 OK**.

---

## 3. The algorithm at a glance

```
Forward process (no learning):  x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε             ε ~ N(0, I)
Training loss:                  ‖ ε − ε̂(x_t, t, y) ‖²                       (y replaced by NULL with prob. 10%)
CFG:                            ε = ε_u + γ · (ε_c − ε_u)                   ε_c: with y, ε_u: with NULL
Reverse step:                   x_{t−1} = (x_t − β_t/√(1−ᾱ_t) · ε) / √α_t  +  √β_t · z    (no z at t = 0)
```

That's all of it; the rest of the code is data, the model and plotting.

---

## 4. Step by step

### 1) Data

![data](plots/toy_01_data.png)

- **What:** 20,000 points from `make_moons` (noise 0.05, `random_state=0`), standardized to mean 0 and std 1 on each axis.
- **Why standardize:** the signal/noise ratios in the schedule assume the data has std 1, i.e. the same scale as the noise. For images the same job is done by scaling pixels to [−1, 1].

### 2) Schedule

![schedule](plots/toy_02_schedule.png)

- **What:** `betas` rise linearly from 1e-4 to 0.02; `alpha_bars` is their cumulative product. Check: `alpha_bars[-1] = 4.04e-05` ✓
- **Why the square roots:** `Var(x_t) = ᾱ·1 + (1−ᾱ)·1 = 1`. The total "volume" stays constant while signal and noise trade places. At the end x_T is exactly N(0, I), which is why sampling can start from `torch.randn`.
- **Observation:** at t = 750 the signal is down to 0.057, so the last ~250 steps are almost pure noise. The "cosine schedule" was invented to cut exactly this waste.

### 3) Forward process

![forward process](plots/toy_03_forward.png)

- **What:** `q_sample` jumps to any t in one shot. That's what makes it cheap to give every training example a random t.
- **Check:** std 1.00 at t = 999 ✓ (the moons disappear completely).

### 4) Model

```
t ──► TimeEmbedding (sin/cos, 64) ──► time_mlp ──┐
                                                 (+) ──► cond (64)
y ──► class_emb  (3 rows: 0, 1, NULL) ───────────┘

[ x_t (2) , cond (64) ] ──► Linear 66→256 ─ SiLU ─ 256→256 ─ SiLU ─ 256→256 ─ SiLU ─ 256→2 ──► ε̂
```

- **Size:** 157,762 parameters. 2D data has no spatial structure, so a plain MLP is enough.
- **Why a sin/cos time embedding:** raw `t` (0–999) is a single number, and the network would have to carve 1000 different behaviors out of it. Sin/cos at many frequencies carries two kinds of information at once: low frequencies say "early or late", high frequencies separate neighboring t values.
- **Why a 3-row embedding table:** the third row is NULL, "no label". The model learns what that row means during training.
- **Checks:** output shape (8, 2) ✓; different t gives a different output ✓; a different label gives a different output ✓.

### 5) Training

| Setting | Value | Why |
|---|---|---|
| Steps | 20,000 | The loss flattens around step 2,500; the rest is fine-tuning |
| Batch | 512 | Fast on CPU, stable enough gradients |
| Optimizer | AdamW, lr 1e-3 + cosine decay | The lr goes to zero toward the end; the last steps fine-tune and samples come out cleaner |
| Label dropout | 10% (`P_UNCOND`) | One network learns both the conditional and the unconditional prediction |

![loss](plots/toy_04_loss.png)

The loss starts at 0.987 and ends at 0.177 ✓. This plot shows **why it never reaches zero**:

![loss by t](plots/toy_05_loss_by_t.png)

- **Large t (lots of noise):** x_t is almost entirely ε, so ε ≈ x_t. Easy to predict, loss ≈ 0.
- **Small t (little noise):** ε is a tiny wiggle (scaled by 0.01) on top of the data's own scatter. There is no way to tell which part is noise and which part is data; loss ≈ 1.
- **Takeaway:** the average loss can't reach zero. That isn't the model being bad; the information simply isn't in x_t. Luckily the error at small t barely matters for generation, because the noise removed there is tiny.

### 6) Sampling + CFG

![CFG](plots/toy_06_cfg.png)

| Class | γ | On target | Coverage |
|---|---|---|---|
| 0 | 0 | 49.9% | 98.4% |
| 0 | 1 | 100% | 99.9% |
| 0 | 3 | 100% | 96.5% |
| 1 | 0 | 51.7% | 99.6% |
| 1 | 1 | 100% | 99.9% |
| 1 | 3 | 100% | 97.2% |

- **On target:** the share of samples that land on the requested moon.
- **Coverage:** the share of real points on that moon that have a sample within 0.1 of them. It measures diversity.

Observations:
- **γ = 0:** the label isn't used at all (`ε = ε_u`), so both moons appear (~50%). There are also stray points between the moons: the unconditional prediction was trained on only 10% of the batches, so it is weaker.
- **γ = 1:** fully conditional generation. One moon, 100% on target, near-complete coverage.
- **γ = 3:** the moon gets thinner, **its tips near the other moon get shorter**, and coverage drops to ~97%. CFG effectively samples from `p(x) · p(y|x)^γ`, which pushes samples toward the regions where the class is most certain. This is the 2D version of the "high CFG = sharper but less diverse" effect you see in large image models.

![reverse process](plots/toy_07_reverse.png)

Coarse layout comes first: at t = 250 the classes are starting to separate, but there is no shape yet. Fine detail comes last: at t = 100 there are rough moons, and they sharpen over the last 100 steps. Images behave the same way: composition first, edges last.

### Experiment: sampling without fresh noise (z)

![without z](plots/toy_08_no_noise.png)

| | Coverage | Spread (std) |
|---|---|---|
| with z (normal) | 99.9% | 0.817 |
| without z | 5.0% | 0.013 |

Without z, all 2000 samples collapse to almost a single point at the top of the moon. At every step ε̂ is the "average" prediction; when every sample follows that average, they all end up in the same place. **Diversity comes from the fresh noise.**

---

## 5. Fixes to the first draft (commit `ea00c2b`)

| Line | Problem | Effect | Fix |
|---|---|---|---|
| 2–3 | `import sys`, `from gc import freeze` were unused (IDE auto-imports) | harmless | removed |
| 27 | `make_moons` had no `random_state` | silent: different data on every run, results not reproducible | `random_state=seed` |
| 29 | `torch.from_numpy` returns a float64 tensor, the model is float32 | crash: dtype mismatch | `.float()` |
| 53 | `a_bar.unsqueeze_(-1)`: in-place operation | worked, but in-place side effects are surprising | `unsqueeze(-1)` |
| 69 | `math.log(-10000.0)`: logarithm of a negative number | crash: `math domain error` | minus sign moved outside the log |
| 69 | `i/half_dim-1`: operator precedence computes `(i/half_dim) − 1` | silent: wrong frequencies | `i / (half_dim - 1)` |
| 76 | `torch.cat([args, t])`: no sin/cos, raw t appended | crash (shape mismatch), and wrong logic | `[args.sin(), args.cos()]` |
| 86 | `nn.Embedding(num_classes, …)`: no row for NULL | crashes once labels are dropped: index out of range | `num_classes + 1` |
| 89–90 | `Linear(in_dim, emb_dim)` followed by `Linear(hidden, hidden)`: 64 ≠ 256 | crash: shape mismatch | first layer `Linear(in_dim, hidden)` |
| 96 | `self.time_mlp(t)`: skips `TimeEmbedding` | crash (`self.time` was defined but never used) | `self.time_mlp(self.time(t))` |
| 101 | `torch.cat((cond, t_emb))`: **x is never used** | fatal logic error: the model tries to predict without seeing x_t | `torch.cat((x, cond))` |

Added: `train`, `sample` (with CFG), `cfg_metrics`, the plotting functions, and a `main` that checks each step.

**Lesson:** crashing bugs aren't the problem; Python tells you where they are. The dangerous ones are **silent**, like the frequency bug, or the "x is never used" bug if the shapes had happened to match. Checks like "does a different t give a different output?" in `main` exist to catch exactly those.

---

## 6. Check questions: answers

1. **Why is the first loss ≈ 1?** At initialization the weights are small and the model outputs values near 0. The MSE of predicting 0 is `E[ε²] = Var(ε) = 1`. Measured: 0.987.
2. **Why doesn't the loss reach 0?** At small t, ε can't be told apart from the data in x_t (see the loss-by-t plot). The information isn't there, so the model can only learn the average.
3. **What would happen without z?** Every sample would collapse to one point. Measured: coverage drops from 99.9% to 5%, std from 0.82 to 0.013.
4. **Why couldn't the model learn without t?** The same x_t could be "slightly noisy data" or "almost pure noise". At large t the right answer is ε ≈ x_t; at small t it is a nearly unpredictable wiggle. Without t the model can't tell these cases apart and predicts their average.
5. **Why is γ = 0 unconditional generation?** `ε = ε_u + 0·(ε_c − ε_u) = ε_u`. Only the NULL-label prediction is used; the label never enters the formula. That's why both moons appear in the plot.
6. **Why GroupNorm and not BatchNorm?** (The toy has no normalization; this applies to the MNIST UNet.) During training every example in a batch has a different t, so BatchNorm would mix completely different noise levels into the same statistics. During sampling, the whole batch shares one t, which creates a mismatch between training and use. GroupNorm normalizes each example on its own, so neither problem applies.

---

## 7. Next: MNIST

- **Laptop GPU:** the installed torch is the CPU build. The RTX 5070 Ti needs a CUDA build of PyTorch (cu128 or newer for Blackwell cards).
- **Carried over from the toy unchanged:** `make_schedule`, `q_sample`, `TimeEmbedding`, the training-loop logic, and `sample` with CFG.
- **What changes:** the data (MNIST, scaled to [−1, 1]) and the model (a small UNet).
- **Known bugs in `unet.py`** (from the earlier architecture review):
  - the time embedding is never multiplied by t, and `time_emb(x)` is called,
  - the residual connection is written as `h + f(h)`,
  - attention never applies its scale,
  - only 1 downsample happens with [1,2,2,2],
  - skip resolutions don't match,
  - `out_channels` is overwritten by the loop variable.

  The `TimeEmbedding` fixed in the toy can replace the one in `unet.py` directly.
- **First tests:** the same checks for the UNet: "does a different t give a different output?" and "is the output shape the same as the input?"

---

## 8. Files

| File | What |
|---|---|
| `toy.py` | Toy DDPM + CFG: data, schedule, model, training, sampling, plots, checks |
| `plots/toy_*.png` | The 8 plots in this document |
| `run/toy_model.pt` | Trained toy model (not in git; regenerate with `py toy.py --retrain`) |
| `train.py`, `configs/` | Kaggle training infrastructure (DDP, fp16, checkpoint chain) |
| `unet.py` | UNet draft, to be fixed in the MNIST stage |
| `requirements.txt` | Dependencies (matplotlib and scikit-learn added for the toy) |
