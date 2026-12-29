# Diffusion Project: Summary

Last updated: December 30, 2026 · Status: **toy, MNIST and CIFAR-10 done**, CIFAR-10 FID 7.72; the demo page is next.

---

## 1. What is this project?

A class-conditional diffusion model written from scratch: **DDPM + classifier-free guidance (CFG)**. It has two goals:

- produce results worth showing in a portfolio,
- leave a codebase where every line can be explained.

That's why the project follows one rule: **each stage adds exactly one new difficulty.** When something breaks, you know what broke it.

| Stage | What | New difficulty | Status |
|---|---|---|---|
| Kaggle chain | DDP + fp16 + checkpoint/resume (`train.py`) | infrastructure | tested; now trains the real U-Net |
| **Toy** | 2D two moons, DDPM + CFG (`toy.py`) | the algorithm | **done** |
| **MNIST** | same algorithm + U-Net, 1×32×32 images | network architecture | **done** (results in 7.8) |
| CIFAR-10 | same code, bigger config, long runs on Kaggle | scale | **done**, FID 7.72 (section 8) |
| Write-up + site | trajectories, γ slider | presentation | — |

Dropped from the plan: Tiny ImageNet, the TPU/JAX port. Deferred: flow matching, latent diffusion.

---

## 2. Running it

Toy:

```
py toy.py             # loads run/toy_model.pt if it exists (~25 s)
py toy.py --retrain   # trains from scratch (~5-6 min on CPU)
```

- **Plots:** `plots/toy_01 … toy_08.png`
- **Model:** `run/toy_model.pt` (not in git)
- **Checks:** the script runs a check after each step and prints `[OK]` / `[FAIL]`. Currently **9/9 OK**.

Images (MNIST now, CIFAR-10 later; only the config differs):

```
py checks.py                                                   # pre-flight checks, ~30 s
py train.py --config configs/smoke.yaml --out run/smoke        # tiny model, tests the training chain
py train.py --config configs/mnist.yaml --out run/mnist        # the real run
py sample.py --ckpt run/mnist/last.pt                          # figures in plots/
```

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

## 5. Fixes to the toy draft (commit `ea00c2b`)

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

## 7. MNIST stage

The algorithm doesn't change: same schedule, same loss, same CFG sampler as the toy. What changes is the data (images instead of 2D points) and the network (a U-Net instead of an MLP). The code is now split so that CIFAR-10 is only a different config file.

### 7.1 Where the toy code went

| In `toy.py` | Now | What changed |
|---|---|---|
| `make_schedule` | `diffusion.Schedule` | Same numbers; a small class so the three tensors travel together and can move to the GPU in one call |
| `q_sample` | `diffusion.q_sample` | `ᾱ` is reshaped from `(B,)` to `(B, 1, 1, 1)` for images, `(B, 1)` for points, so one function handles both |
| loss inside `train` | `diffusion.diffusion_loss` | Same: random t, noise, 10% label dropout, MSE |
| `sample` | `diffusion.sample` | Same formula. At γ = 0 or γ = 1 only one of the two predictions is needed, so it runs one forward pass instead of two |
| `TimeEmbedding` | `unet.SinusoidalPositionEmbeddings` | Identical code |
| `make_data` | `data.py` | MNIST / CIFAR-10 instead of moons |
| `ToyModel` | `unet.UNet` | The new part (7.3) |

### 7.2 Data: why 32×32 and why [−1, 1]

- **Padding 28 → 32.** Each downsample halves the resolution: 28 → 14 → 7 → 3.5. The third one doesn't work. Padding 2 black pixels on every side gives 32 → 16 → 8 → 4, and 32×32 is also the CIFAR-10 size, so one U-Net layout serves both. The padding is black, like the MNIST background, so the model just learns "the border is always black".
- **Scaling to [−1, 1].** The same reason the moons were standardized: the data should be on the scale of the noise, which has std 1. Pixels 0–255 are mapped with `x / 127.5 − 1`.
- **Kept in memory as uint8.** All of MNIST is 60,000 × 32 × 32 bytes ≈ 61 MB. Conversion to float happens per batch. There are no DataLoader worker processes: they are slow to start on Windows, and there is nothing to load from disk anyway.
- **Flips:** CIFAR-10 images get random horizontal flips (a mirrored cat is still a cat). MNIST doesn't (a mirrored 3 is not a 3).

### 7.3 The U-Net

MNIST config: 64 base channels, multipliers (1, 2, 2), 2 residual blocks per level, attention at 8×8. 6.47M parameters.

```
x_t (1×32×32) ─ init_conv ─► 64×32×32 ·························· skip
level 0, 32×32:  Res 64,  Res 64 ······························· 2 skips
                 Downsample ─► 16×16 ···························· skip
level 1, 16×16:  Res 128, Res 128 ······························ 2 skips
                 Downsample ─► 8×8 ······························ skip
level 2, 8×8:    Res+Attn 128, Res+Attn 128 ···················· 2 skips
middle, 8×8:     Res ─ Attn ─ Res
up path:         3 blocks per level; each one concatenates one skip of the same resolution;
                 Upsample at the end of levels 2 and 1
output:          GroupNorm ─ SiLU ─ conv ─► ε̂ (1×32×32)

condition:  t ─► sin/cos ─► MLP ─┐
                                (+) ─► every ResBlock
            y ─► embedding ──────┘     (11 rows: digits 0–9 + NULL)
```

What each part is for:

- **Residual block.** Two 3×3 convolutions; the condition (t + y) goes through a small linear layer and is added between them as one number per channel. The output is `x + f(x)`: the block only learns a correction to its input, and the gradient can flow through the `x` shortcut. That is what makes a deep stack trainable.
- **Down path, up path, skips.** The down path shrinks the image and widens the channels: it sees more of the digit at once but loses fine detail. The up path grows it back. The skips hand the up path the details that were lost, taken at the same resolution. Every block of the down path saves its output, so there are 9 skips and 9 up blocks, each using one.
- **Upsampling: nearest + conv.** A transposed convolution's kernels overlap unevenly, which leaves a faint checkerboard pattern in generated images. Copying each pixel to 2×2 and then convolving avoids it.
- **Attention only at 8×8.** Attention compares every pixel with every other one: at 8×8 that is 64² ≈ 4,000 pairs, at 32×32 it would be 1024² ≈ 1,000,000. At 8×8 it lets distant parts of a digit coordinate, e.g. the two loops of an 8. Convolutions alone only see their neighborhood.
- **GroupNorm, not BatchNorm.** See check question 6 above: every example in a batch has a different t.
- **Zero initialization.** The last convolution of every residual block, the attention output and the final convolution start at zero. The untrained network is an identity map with an output of exactly 0, so the first loss is exactly `Var(ε) = 1` (checked) and nothing explodes in the first steps.
- **Dropout 0.1** inside the residual blocks: some regularization, since MNIST has only 60,000 images.
- **Everything comes from the config.** `image_size`, `in_channels`, `model_channels`, `channel_mult`, `num_res_blocks`, `attention_res`, `dropout`. The CIFAR-10 config uses the same class with 128 channels, (1, 2, 2, 2) and attention at 16 and 8: 37.07M parameters.

### 7.4 Fixes to the `unet.py` draft (commit `0c6e618`)

| Line | Problem | Effect | Fix |
|---|---|---|---|
| 3 | `import torch as nn` | crash: `nn.Module` doesn't exist | `import torch.nn as nn` |
| 5–7 | unused imports, two from `transformers` | importing the file took over 2 minutes | removed |
| 24–30 | the frequencies were computed but never multiplied by t | fatal logic error: the embedding was the same for every t, so the model was blind to the noise level (check question 4) | `t · freqs`, then sin/cos; same code as the toy's `TimeEmbedding` |
| 45 | `Linear(in_channels, out_channels)` applied to the condition | crash: the condition has `time_emb_dim` features | `Linear(time_emb_dim, out_channels)` |
| 55–57 | `block2` normalized and convolved `in_channels`, but its input has `out_channels` | crash whenever the two differ | `GroupNorm(32, out_channels)`, `Conv(out, out)` |
| 68 | `h + self.res_conv(h)`: the shortcut started from h, not from the block's input x | when the channels match, silent: the block computes `2h` and x is lost; when they differ, crash | `h + self.res_conv(x)` |
| 84 | `chunk(qkv, 3, dim=-1)` split the width axis | crash: q, k, v came out with the wrong shapes | `dim=1`, the channel axis |
| 92–93 | `scale` computed but never used | silent: large logits saturate softmax, and can overflow in fp16 | `q * scale` before the matmul |
| 128 | `Embedding(num_classes, …)`: no NULL row | crash as soon as labels are dropped for CFG | `num_classes + 1`, NULL = last row |
| 135 | `current_res = 32` hardcoded | attention placed at the wrong resolutions for any other size | `image_size` argument |
| 148 | `is_last = (mult == channel_mult[-1])` compared **values** | silent: with (1, 2, 2, 2) every 2 counted as "last", so only one downsample happened | compare the level index |
| 150–156, 212 | skip saved after the downsample, one block per level | crash: the up path concatenated tensors of different resolutions | a skip after every block, `num_res_blocks + 1` up blocks per level |
| 182 | `ConvTranspose2d` upsampling | checkerboard artifacts | nearest + conv |
| 186 | `in_ch = out_channels`: typo for `in_channels` | crash: the up path's input channels were never updated | the channel count is tracked in one variable |
| 189–192 | `out_channels` was overwritten by the loop (128) | crash or wrong output: 128 channels instead of 3 | `out_channels` defaults to `in_channels` and isn't reused |
| 197 | `self.time_emb(x)` | crash: the image was fed into the time embedding | `self.time_emb(time)` |
| 206–229 | each block's parts picked with `isinstance` checks | worked, but fragile and long | `EmbedSequential`: runs the layers in order and passes the condition only to residual blocks |

Added: `num_res_blocks` (2 per level), dropout, zero initialization, the `null_class` attribute the sampler uses.

**Same lesson as the toy:** the worst bugs here were silent. Without the multiplication by t the model would have trained and produced a loss curve, just a bad one, and nothing would have said why. The check "different t → different output" catches it.

### 7.5 What `train.py` gained

`DummyModel` and the random data are gone; the loop now trains the U-Net on real images.

| Addition | Why |
|---|---|
| **EMA weights** (decay 0.999 for MNIST, 0.9999 for CIFAR) | The weights jitter from step to step with noisy gradients. A running average of them is smoother and gives cleaner samples. Samples and figures always use the EMA copy. Early on the decay is lower, so the average doesn't stay stuck on the random initial weights. |
| **Learning-rate warmup** (500 steps) | In the first steps Adam's statistics are still empty and the weights random; a full learning rate can throw the model somewhere bad. It ramps up from 0. |
| **Constant learning rate** after warmup | The toy used cosine decay so the last steps would fine-tune. Here the EMA does that job, and a constant rate means a run can simply be continued for more steps. |
| **Gradient clipping** at norm 1.0 | Caps a rare huge gradient. With fp16 the gradients are unscaled first, so the real norm is clipped. |
| **Loss in fp32** | The model may run in fp16; the squared errors are computed in fp32. |
| **Sample grid** every 2,000 steps | One row per digit at γ = 3, from the same starting noise every time, so the grids show progress. |
| **EMA in the checkpoint** | Resume restores the average too. |

### 7.6 Checks (`checks.py`): 21/21 OK

| Group | What it verifies |
|---|---|
| Data | 60,000 × 1 × 32 × 32 uint8; labels 0–9; scaled into [−1, 1]; the padding is black |
| Schedule | `ᾱ_999 = 4.04e-5`; at t = 999 the noisy images have std 1.000 |
| Shapes | output shape = input shape for the smoke, MNIST and CIFAR-10 configs; CIFAR-10 has 37.07M parameters |
| Zero init | the untrained model outputs exactly 0; first loss 1.005 |
| Learning | fitting one fixed batch: loss 1.012 → 0.005 in 60 steps |
| Sensitivity | a different t, a different label and the NULL label each change the output |
| Sampler | γ = 0, 1, 3 give the right shape, finite values and the requested snapshots |
| Known answer | for data that is a single Gaussian the perfect noise prediction has a formula; with it, both samplers (DDPM and the later DDIM, section 8) give back the right mean and std |

The sensitivity checks run **after** the fitting steps. Because of the zero initialization, an untrained model outputs 0 whatever its input, so the check would fail on a perfectly correct model.

The training chain was also run end to end on CPU with `configs/smoke.yaml` (0.65M parameters):

- **Fresh run, 300 steps:** a missing `--resume` file gives a warning and a fresh start; loss 0.15 at step 50 → 0.02 at step 300; checkpoints at 100 and 200, final at 300, with `prev.pt` rotation; final sample grid written.
- **Resume, 300 → 400:** loads model, EMA and optimizer from the first run's `last.pt` and continues from step 300.
- **Two processes (DDP, gloo):** each gets 64 of the 128 images per step; with `--max-hours 0.0003` both stop together at the first check (step 50), save and exit with code 0.
- **`sample.py`** writes all three figures from the resumed checkpoint.

After only 400 steps some smoke-model samples come out completely white, black or on a gray background, even at γ = 0. A small bias in the predicted noise adds up over 1000 reverse steps and shifts the brightness. The trained MNIST model doesn't do this: in its final sample grid the background is black in all 80 images. Neither does the CIFAR-10 model (section 8). If it ever comes back, the standard fix is to clip the predicted clean image to [−1, 1] at every reverse step.

### 7.7 Speed

Measured on the laptop CPU (batch 128, one training step):

| Config | Parameters | s/step | 10,000 steps |
|---|---|---|---|
| 32 ch, (1, 2, 2), 1 block/level | 1.11M | 0.74 | ~2 h |
| 64 ch, (1, 2, 2), 1 block/level | 4.44M | 1.43 | ~4 h |
| **64 ch, (1, 2, 2), 2 blocks/level (MNIST config)** | **6.47M** | **2.01** | **~5.5 h** |

Too slow for comfortable experimenting, so the real run went to Kaggle. Measured there, on two T4 GPUs with fp16:

| What | Time |
|---|---|
| One training step (batch 128, 64 per GPU) | 0.12 s, about 16× faster than the laptop CPU |
| One sample grid (80 images, 1,000 reverse steps, γ = 3) | ~98 s |
| Training, 10,000 steps with 5 sample grids | ~29 min |
| Whole notebook, with checks and figures | ~36 min |

Sampling is slow because every image needs 1,000 network calls, and twice that with guidance.

### 7.8 Results

Trained on Kaggle on December 28, 2026, on two T4 GPUs: 10,000 steps, no errors, 0.61 h of GPU quota for the whole notebook. All figures use the EMA weights.

**Samples: ten per digit at γ = 3**

![MNIST samples](plots/mnist_grid.png)

By eye, all 100 images show the requested digit, with different slants, widths and stroke thickness inside each row. They aren't flawless: one "1" has a foot like an "L", and two of the 9s have a stray speck next to them.

**Guidance sweep**

![MNIST guidance sweep](plots/mnist_cfg.png)

Each column starts from the same noise, so only γ changes from row to row.

- **γ = 0:** the label is ignored, so the digits don't match their columns. Several aren't real digits at all. The model is unsure which digit it is drawing and mixes them, and this unconditional prediction got only 10% of the training.
- **γ = 1:** every column shows its own digit.
- **γ = 3 and 5:** the same digits with bolder strokes; the 0 is the clearest case. More guidance isn't always better: the top bar of the 5 is attached at γ = 1 and has come loose at γ = 5.

This is the toy result in image form: γ = 0 ignores the label, γ = 1 follows it, larger values exaggerate it.

**From noise to digit**

![MNIST reverse process](plots/mnist_reverse.png)

Until t = 500 there is almost nothing to see. By t = 250 every digit is readable, and the remaining steps only clean up. The schedule explains it: the share of the image's signal in x_t (`ᾱ_t`) is 0.08 at t = 500 and 0.52 at t = 250.

**Loss**

| Steps | Average loss |
|---|---|
| 1–1,000 | 0.087 |
| 1,001–2,000 | 0.019 |
| 4,001–5,000 | 0.018 |
| 9,001–10,000 | 0.017 |

Averages of the logged values (one batch every 100 steps). Almost all of the drop happens in the first 2,000 steps, and the digits are already readable in the step-2,000 sample grid. After that the loss is a poor guide to quality: single batches jump between 0.01 and 0.03 depending on which t values they draw. The sample grids say more.

**What isn't measured yet:** "all 100 are correct" is a judgment by eye. A number would need a separate digit classifier run on a few thousand samples. CIFAR-10 is measured with FID (section 8).

---

## 8. CIFAR-10 stage

Same code, different config: `configs/cifar10.yaml`. What changes compared to MNIST:

| | MNIST | CIFAR-10 |
|---|---|---|
| Images | 1×32×32 digits, black background | 3×32×32 color photos, randomly mirrored |
| Parameters | 6.47M | 37.07M |
| Work per image | 1× | 4.4× |
| Steps | 10,000 | 50,000 |
| EMA decay | 0.999 | 0.9999 (longer run, longer average) |

**Time:** scaling the MNIST times by 4.4 predicted 0.54 s per step. It was actually faster, probably because larger layers keep the GPU busier.

| What | Time |
|---|---|
| One training step (batch 128, 64 per GPU) | 0.36 s |
| One sample grid (80 images, γ = 3) | ~4.4 min |
| Training, 50,000 steps with 10 sample grids | ~5.8 h |
| Whole notebook, with checks and figures | ~6.0 h |

**Fix before this run: both GPUs drew the same random numbers.** `train.py` set one seed for all processes. That is right while the model is being built, because every GPU must start from the same weights. But the timesteps, the noise, the label dropout and the mirroring came from the same seed too, so the two GPUs drew identical ones for their different images. It is silent: no crash, and the MNIST run still trained well, but each step saw 64 different (t, noise) pairs instead of 128. Now each process gets its own seed after the model is built, `seed + start_step + rank`. Checked with two processes: their first timesteps differ.

### Results

Trained on Kaggle on two T4 GPUs, December 28-29, 2026: 50,000 steps, no errors. All figures use the EMA weights.

**Samples: ten per class at γ = 3**

![CIFAR-10 samples](plots/cifar10_grid.png)

By eye, almost every image is recognizable as its class. Vehicles, horses and deer are the cleanest. The weak spots are animals up close: some birds are just a bent neck, the last cat is a shapeless patch of fur, and the ninth dog is a dark blur. One airplane has a wing too many.

**Guidance sweep**

![CIFAR-10 guidance sweep](plots/cifar10_cfg.png)

Guidance matters much more here than on MNIST, where γ = 1 was already enough.

- **γ = 0:** the label is ignored. The "cat" column shows a truck, the "ship" column a car.
- **γ = 1:** the label is followed, but not reliably: the airplane and the cat are unrecognizable.
- **γ = 3:** almost every column is clearly its class.
- **γ = 5:** cleaner, more typical objects, sometimes with a different composition: the whole horse becomes a horse's head.

**From noise to image**

![CIFAR-10 reverse process](plots/cifar10_reverse.png)

Same order as MNIST, but later: at t = 250 most images are only a rough outline, and they become clear around t = 100. Photos have fine detail that stays hidden under the noise longer than a thick white stroke on black.

**Loss**

| Steps | Average loss |
|---|---|
| 1–1,000 | 0.132 |
| 1,001–5,000 | 0.033 |
| 10,001–20,000 | 0.031 |
| 30,001–40,000 | 0.030 |
| 45,001–50,000 | 0.030 |

The loss is almost flat after step 5,000, while the sample grids keep improving: at step 5,000 many animals are blobs, at 20,000 most have a proper shape, and by 50,000 they are sharper. As with MNIST, the grids say more than the loss.

### Measured quality: FID

Everything above is a judgment by eye. `evaluate.py` puts numbers on it.

**What FID is:** a pretrained network (Inception) turns every image into 2048 numbers that describe its content. The real images form one cloud of points, the generated ones another, and FID is the distance between the two clouds. Lower is better. It punishes both bad images and a lack of variety.

**DDIM, the faster sampler.** FID needs up to 50,000 images. At 1,000 steps each that would take about 23 hours on two T4s. `sample_ddim` uses the same trained model with 100 steps. The predicted noise also gives an estimate of the clean image; DDIM takes that estimate and puts it back at a lower noise level, and that level can be about 10 steps away instead of 1. It adds no fresh noise, so the starting noise decides the image completely.

| Images | γ | FID |
|---|---|---|
| 10,000 | 0 | 18.06 |
| 10,000 | 1 | 13.48 |
| 10,000 | **1.5** | **9.68** |
| 10,000 | 2 | 9.69 |
| 10,000 | 3 | 13.57 |
| **50,000** | **1.5** | **7.72** |
| 10,000 real test images | | 3.15 |

- **The last row is a check of the measurement.** Unseen real photos score 3.15, the value usually reported for CIFAR-10, so the FID code can be trusted. It also shows that 0 is out of reach at 10,000 images.
- **Compare only rows with the same number of images.** FID comes out higher with fewer images, which is why the same model gets 9.68 and 7.72.
- **The best γ is 1.5–2, not 3.** The two are practically tied. With less guidance some images don't look like anything; with more, single images look cleaner but resemble each other. That is the thinner moon from the toy, now as a number: γ = 3 makes the nicest figure, but a less varied set.
- **For scale:** the original DDPM paper reports 3.17 after 800,000 steps, 16 times as many. The setups differ (that model has no labels and samples with 1,000 steps), so this is only a rough comparison.

### Does it copy the training images?

For each of the 10,000 images at γ = 1.5, `evaluate.py` finds the closest training image, mirrored ones included. Real test images can't be copies, so they show how close an honest new image gets. "Unusually close" means closer than 99% of the test images.

| Distance measured on | Median, generated | Median, real test | Generated and unusually close (test: 1%) |
|---|---|---|---|
| Inception features | 12.49 | 11.67 | 0.0% |
| Pixels | 9.70 | 9.11 | 0.2% |

The generated images are on average *farther* from the training set than real new photos are, so there is no sign of copying. These are the ten most suspicious ones, the closest of all 10,000 by Inception features:

![Closest training images](plots/cifar10_nearest.png)

Same kind of scene, but different animals, poses and backgrounds. (Some neighbors appear twice because a photo and its mirror image both count.)

The pixel comparison turned up one failed sample: a "dog" that is an almost empty white square.

---

## 9. Files

| File | What |
|---|---|
| `toy.py` | Toy DDPM + CFG: data, schedule, model, training, sampling, plots, checks |
| `plots/toy_*.png` | The 8 toy plots in this document |
| `plots/mnist_*.png` | The 3 MNIST figures in 7.8, made by `sample.py` |
| `plots/cifar10_*.png` | The 4 CIFAR-10 figures in section 8, made by `sample.py` and `evaluate.py` |
| `diffusion.py` | Schedule, forward process, loss, CFG samplers (DDPM and DDIM); shared by MNIST and CIFAR-10 |
| `unet.py` | The U-Net (fixed draft, section 7.4) |
| `data.py` | MNIST and CIFAR-10 loading and scaling |
| `train.py` | Training loop: DDP, fp16, EMA, checkpoints, resume, time budget, sample grids |
| `sample.py` | Figures from a checkpoint: per-class grid, guidance sweep, reverse process |
| `evaluate.py` | FID for several guidance values, and the search for copied training images (CIFAR-10) |
| `checks.py` | Pre-flight checks for the image pipeline |
| `configs/smoke.yaml` | Tiny model, 300 steps: tests the training chain on CPU |
| `configs/mnist.yaml` | MNIST run, 6.47M parameters |
| `configs/cifar10.yaml` | CIFAR-10 run on Kaggle, 37.07M parameters |
| `notebooks/mnist/train_mnist.ipynb` | Kaggle notebook: clone, checks, `torchrun` training on 2× T4, figures |
| `notebooks/cifar10/train_cifar10.ipynb` | The same for CIFAR-10 |
| `notebooks/cifar10/evaluate_cifar10.ipynb` | Runs `evaluate.py` on the trained checkpoint (~4 h on 2× T4) |
| `run/`, `data/` | Checkpoints and downloaded datasets (not in git) |
| `requirements.txt` | Dependencies |
