"""
Toy DDPM + CFG: two moons (2D)

Run:    py toy.py             (loads run/toy_model.pt if it exists, otherwise trains)
        py toy.py --retrain   (trains from scratch)
Plots:  plots/toy_*.png
"""
import os
import math
import argparse

import matplotlib
matplotlib.use("Agg")  # render straight to PNG, no window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


T = 1000
NUM_CLASSES = 2
NULL_CLASS = NUM_CLASSES  # the "empty" label for CFG: last row of the embedding table

P_UNCOND = 0.1  # probability of dropping the label during training

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "plots")
MODEL_PATH = os.path.join(ROOT, "run", "toy_model.pt")

# plot colors: class 0 blue, class 1 orange; text and background points neutral gray
C0, C1 = "#257de0", "#f47230"
INK, INK2, GRID, BG_PTS = "#191919", "#666666", "#e5e5e5", "#d4d4d4"


def make_data(n=20000, noise=0.05, seed=0):

    X0_np, y_np = make_moons(n_samples=n, noise=noise, random_state=seed)

    X0 = torch.from_numpy(X0_np).float()  # numpy gives float64, the model expects float32
    y = torch.from_numpy(y_np).long()

    # mean 0, std 1: data on the same scale as the noise (N(0,1))
    X0 = (X0 - X0.mean(dim=0)) / X0.std(dim=0)
    return X0, y

#NOISE CALCULATION


def make_schedule(num_steps=T, beta_start=1e-4, beta_end=0.02):

    betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, 0)
    return betas, alphas, alpha_bars


#FORWARD PROCESS

def q_sample(x0, t, eps, alpha_bars):

    a_bar = alpha_bars[t].unsqueeze(-1)  # (B,) -> (B,1) so it broadcasts against x0 (B,2)

    x_t = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * eps
    return x_t


#MODEL

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        half_dim = dim // 2

        i = torch.arange(half_dim, dtype=torch.float32)

        # geometric frequencies from 1 down to 1/10000: low ones tell "early or late", high ones separate nearby t
        freqs = torch.exp(-math.log(10000.0) * i / (half_dim - 1))
        self.register_buffer('freqs', freqs)

    def forward(self, t):

        args = t.float().unsqueeze(-1) * self.freqs.unsqueeze(0)  # (B, half_dim)

        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)

        return emb


class ToyModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, emb_dim=64, hidden=256):
        super().__init__()

        self.time = TimeEmbedding(emb_dim)
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1: row for NULL_CLASS

        in_dim = 2 + emb_dim  # x_t (2 numbers) + condition vector
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))  # ε has the same shape as x

    def forward(self, x, t, y):
        t_emb = self.time_mlp(self.time(t))
        y_emb = self.class_emb(y)

        cond = t_emb + y_emb

        h = torch.cat((x, cond), dim=-1)

        return self.body(h)


#TRAINING

def train(model, X0, y, alpha_bars, steps=20000, batch_size=512, lr=1e-3):

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    # decay the learning rate to zero: the last steps fine-tune, samples come out cleaner
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    losses = []

    for step in range(steps):
        idx = torch.randint(0, len(X0), (batch_size,))
        x0, yb = X0[idx], y[idx]

        t = torch.randint(0, T, (batch_size,))  # a random noise level for every example
        eps = torch.randn_like(x0)
        x_t = q_sample(x0, t, eps, alpha_bars)

        # CFG: drop ~10% of the labels so the model also learns the unconditional prediction
        drop = torch.rand(batch_size) < P_UNCOND
        yb = torch.where(drop, torch.full_like(yb, NULL_CLASS), yb)

        loss = F.mse_loss(model(x_t, t, yb), eps)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        losses.append(loss.item())
        if step % 2000 == 0 or step == steps - 1:
            print(f"   step {step:5d}/{steps} | loss {loss.item():.4f}")

    return losses


#SAMPLING

@torch.no_grad()
def sample(model, n, label, gamma, betas, alphas, alpha_bars, keep=(), add_noise=True):

    x = torch.randn(n, 2)  # x_T: pure noise
    y_c = torch.full((n,), label)
    y_u = torch.full((n,), NULL_CLASS)
    snapshots = {}

    for t in reversed(range(T)):
        if t in keep:
            snapshots[t] = x.clone()
        tt = torch.full((n,), t)

        # conditional and unconditional predictions in one batch: call the model once, split the result
        eps_c, eps_u = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y_c, y_u])).chunk(2)
        eps = eps_u + gamma * (eps_c - eps_u)

        # remove this step's share of the predicted noise, undo the shrinking of the forward step
        mean = (x - betas[t] / torch.sqrt(1 - alpha_bars[t]) * eps) / torch.sqrt(alphas[t])

        if t > 0 and add_noise:
            x = mean + torch.sqrt(betas[t]) * torch.randn_like(x)  # fresh noise: this is where diversity comes from
        else:
            x = mean  # no noise on the last step (add_noise=False: experiment, see plot_no_noise)

    return x, snapshots


def cfg_metrics(samples, label, X0, y, knn):
    # on target: share of samples on the requested moon (by the labels of the nearest real points)
    on_target = (knn.predict(samples.numpy()) == label).mean()
    # coverage: share of real points on the target moon that have a sample nearby (r < 0.1)
    real = X0[y == label].numpy()
    dist, _ = NearestNeighbors(n_neighbors=1).fit(samples.numpy()).kneighbors(real)
    coverage = (dist[:, 0] < 0.1).mean()
    return on_target, coverage


#PLOTS

def style_ax(ax, title, lim=2.5):
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)


def scatter_by_label(ax, x, y, s=2, alpha=0.5):
    for label, color in ((0, C0), (1, C1)):
        m = y == label
        ax.scatter(x[m, 0], x[m, 1], s=s, c=color, alpha=alpha, linewidths=0, label=f"class {label}")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   -> plots/{name}")


def plot_data(X0, y):
    fig, ax = plt.subplots(figsize=(4, 4))
    scatter_by_label(ax, X0[:4000], y[:4000], s=3)
    style_ax(ax, "Training data: two moons (standardized)")
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, markerscale=4, fontsize=8)
    save(fig, "toy_01_data.png")


def plot_schedule(alpha_bars):
    t = torch.arange(T)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t, alpha_bars.sqrt(), color=C0, lw=2)
    ax.plot(t, (1 - alpha_bars).sqrt(), color=C1, lw=2)
    ax.text(80, 0.9, "signal  √ᾱ", color=INK, fontsize=9)
    ax.text(80, 0.25, "noise  √(1−ᾱ)", color=INK, fontsize=9)
    ax.set_xlabel("t", color=INK2)
    ax.set_title("Linear schedule: signal fades, noise grows", color=INK, fontsize=10)
    ax.grid(color=GRID, lw=1)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "toy_02_schedule.png")


def plot_forward(X0, y, alpha_bars):
    x0, yy = X0[:4000], y[:4000]
    eps = torch.randn_like(x0)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, t in zip(axes, (0, 250, 500, 999)):
        scatter_by_label(ax, q_sample(x0, t, eps, alpha_bars), yy)
        style_ax(ax, f"t = {t}   (signal {alpha_bars[t].sqrt():.2f})", lim=3.5)
    fig.suptitle("Forward process: the moons slowly dissolve into a round noise cloud", color=INK, fontsize=11)
    save(fig, "toy_03_forward.png")


def plot_loss(losses):
    l = torch.tensor(losses)
    k = 200
    smooth = l.unfold(0, k, 1).mean(1)  # 200-step moving average
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(l, color=C0, lw=1, alpha=0.2)
    ax.plot(torch.arange(k - 1, len(l)), smooth, color=C0, lw=2)
    ax.axhline(1.0, color=INK2, lw=1)
    ax.text(len(l) * 0.98, 1.02, "1.0: loss if the model predicted 0", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("training step", color=INK2)
    ax.set_title("Training loss (MSE): starts near 1, never reaches 0", color=INK, fontsize=10)
    ax.grid(color=GRID, lw=1)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "toy_04_loss.png")


@torch.no_grad()
def plot_loss_by_t(model, X0, y, alpha_bars):
    ts = list(range(0, T, 20))
    x0, yy = X0[:4096], y[:4096]
    per_t = []
    for t in ts:
        eps = torch.randn_like(x0)
        tt = torch.full((len(x0),), t)
        per_t.append(F.mse_loss(model(q_sample(x0, tt, eps, alpha_bars), tt, yy), eps).item())
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(ts, per_t, color=C0, lw=2)
    ax.set_xlabel("t", color=INK2)
    ax.set_ylim(0, max(per_t) * 1.15)
    ax.set_title("Trained model's loss by noise level", color=INK, fontsize=10)
    ax.grid(color=GRID, lw=1)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "toy_05_loss_by_t.png")
    return ts, per_t


def plot_cfg(model, X0, y, sched, gammas=(0, 1, 3), n=2000):
    knn = KNeighborsClassifier(n_neighbors=10).fit(X0.numpy(), y.numpy())
    fig, axes = plt.subplots(2, len(gammas), figsize=(4 * len(gammas), 8))
    rows = []
    for r, (label, color) in enumerate(((0, C0), (1, C1))):
        for c, gamma in enumerate(gammas):
            torch.manual_seed(100 + r)  # same starting noise: γ is the only difference between columns
            x, _ = sample(model, n, label, gamma, *sched)
            on_target, coverage = cfg_metrics(x, label, X0, y, knn)
            rows.append((label, gamma, on_target, coverage))
            ax = axes[r, c]
            ax.scatter(X0[:4000, 0], X0[:4000, 1], s=2, c=BG_PTS, linewidths=0)
            ax.scatter(x[:, 0], x[:, 1], s=3, c=color, alpha=0.6, linewidths=0)
            style_ax(ax, f"class {label}, γ = {gamma}   ({100 * on_target:.0f}% on target)")
    fig.suptitle("CFG: γ=0 unconditional, γ=1 conditional, γ=3 amplified  (gray: real data)", color=INK, fontsize=11)
    save(fig, "toy_06_cfg.png")
    return rows


def plot_reverse(model, sched, n=1500, gamma=1.0):
    keep = (999, 750, 500, 250, 100)
    torch.manual_seed(7)
    x0, s0 = sample(model, n, 0, gamma, *sched, keep=keep)
    x1, s1 = sample(model, n, 1, gamma, *sched, keep=keep)
    frames = [(f"t = {t}", s0[t], s1[t]) for t in keep] + [("t = 0 (result)", x0, x1)]
    fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3.2))
    for ax, (title, a, b) in zip(axes, frames):
        ax.scatter(a[:, 0], a[:, 1], s=2, c=C0, alpha=0.5, linewidths=0)
        ax.scatter(b[:, 0], b[:, 1], s=2, c=C1, alpha=0.5, linewidths=0)
        style_ax(ax, title, lim=3.5)
    fig.suptitle("Reverse process: from pure noise to two moons, step by step (γ = 1)", color=INK, fontsize=11)
    save(fig, "toy_07_reverse.png")


def plot_no_noise(model, X0, y, sched, n=2000):
    # experiment: what happens if sampling adds no fresh noise (z)?
    knn = KNeighborsClassifier(n_neighbors=10).fit(X0.numpy(), y.numpy())
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    results = []
    for ax, add_noise, title in ((axes[0], True, "with z (normal)"), (axes[1], False, "without z")):
        torch.manual_seed(100)  # same starting noise in both panels
        x, _ = sample(model, n, 0, 1.0, *sched, add_noise=add_noise)
        _, coverage = cfg_metrics(x, 0, X0, y, knn)
        results.append((title, coverage, x.std(0).max().item()))
        ax.scatter(X0[:4000, 0], X0[:4000, 1], s=2, c=BG_PTS, linewidths=0)
        ax.scatter(x[:, 0], x[:, 1], s=3, c=C0, alpha=0.6, linewidths=0)
        style_ax(ax, f"{title}   (coverage {100 * coverage:.0f}%)")
        if not add_noise:
            cx, cy = x.mean(0).tolist()
            ax.annotate(f"all {n} samples are here", (cx, cy), xytext=(cx - 0.6, cy - 1.4), color=INK,
                        fontsize=9, ha="center", arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    fig.suptitle("Without fresh noise, every sample collapses to one point (class 0, γ = 1)", color=INK, fontsize=11)
    save(fig, "toy_08_no_noise.png")
    return results


#MAIN

def check(ok, msg):
    print(f"   [{'OK' if ok else 'FAIL'}] {msg}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="ignore the saved model and train from scratch")
    parser.add_argument("--steps", type=int, default=20000)
    args = parser.parse_args()

    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    print("1) Data")
    X0, y = make_data()
    check(X0.dtype == torch.float32, f"dtype {X0.dtype}")
    check(X0.mean(0).abs().max() < 1e-3 and (X0.std(0) - 1).abs().max() < 1e-3, "mean 0, std 1")
    plot_data(X0, y)

    print("2) Schedule")
    betas, alphas, alpha_bars = make_schedule()
    check(abs(alpha_bars[-1].item() - 4e-5) < 1e-5, f"alpha_bars[-1] = {alpha_bars[-1].item():.2e} (expected ~4e-5)")
    plot_schedule(alpha_bars)

    print("3) Forward process")
    x_end = q_sample(X0, torch.full((len(X0),), T - 1), torch.randn_like(X0), alpha_bars)
    check((x_end.std(0) - 1).abs().max() < 0.05, f"std at t=999 {x_end.std(0).tolist()} (expected ~1: pure noise)")
    plot_forward(X0, y, alpha_bars)

    print("4) Model")
    model = ToyModel()
    xb, yb = X0[:8], y[:8]
    out = model(xb, torch.zeros(8, dtype=torch.long), yb)
    check(out.shape == (8, 2), f"output shape {tuple(out.shape)}")
    check(not torch.allclose(out, model(xb, torch.full((8,), 999), yb)), "different t -> different output")
    check(not torch.allclose(out, model(xb, torch.zeros(8, dtype=torch.long), torch.full((8,), NULL_CLASS))),
          "different label -> different output (NULL_CLASS included)")
    print(f"   parameter count: {sum(p.numel() for p in model.parameters()):,}")

    print("5) Training")
    if os.path.isfile(MODEL_PATH) and not args.retrain:
        ckpt = torch.load(MODEL_PATH)
        model.load_state_dict(ckpt["model"])
        losses = ckpt["losses"]
        print(f"   loaded saved model: {MODEL_PATH}")
    else:
        losses = train(model, X0, y, alpha_bars, steps=args.steps)
        torch.save({"model": model.state_dict(), "losses": losses}, MODEL_PATH)
    model.eval()
    first, last = losses[0], sum(losses[-500:]) / 500  # the loss drops very fast at first: look at the first value
    check(0.7 < first < 1.3, f"first loss {first:.3f} (expected ~1)")
    check(0.05 < last < first, f"final loss {last:.3f} (should drop but not reach 0)")
    plot_loss(losses)
    ts, per_t = plot_loss_by_t(model, X0, y, alpha_bars)
    print(f"   loss by t: t=0 {per_t[0]:.3f} | t=500 {per_t[25]:.3f} | t=980 {per_t[-1]:.3f}")

    print("6) Sampling + CFG")
    sched = (betas, alphas, alpha_bars)
    rows = plot_cfg(model, X0, y, sched)
    print("   class  gamma  on target  coverage")  # plain ASCII: printing γ crashes when stdout is redirected on Windows
    for label, gamma, on_target, coverage in rows:
        print(f"   {label}      {gamma}      {100 * on_target:5.1f}%     {100 * coverage:5.1f}%")
    plot_reverse(model, sched)
    for title, coverage, spread in plot_no_noise(model, X0, y, sched):
        print(f"   {title:15s} coverage {100 * coverage:5.1f}% | spread (std) {spread:.3f}")


if __name__ == "__main__":
    main()
