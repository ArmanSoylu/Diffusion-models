"""
Figures from a trained checkpoint, made with the EMA weights:

    py sample.py --ckpt run/mnist/last.pt

    plots/<dataset>_grid.png      one row per class, at --grid-gamma
    plots/<dataset>_cfg.png       rows: guidance values, columns: classes; every row starts from the same noise
    plots/<dataset>_reverse.png   x_t during sampling, one sample per class
"""
import os
import argparse

import matplotlib
matplotlib.use("Agg")  # render straight to PNG, no window
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from data import DATASETS, CLASS_NAMES, to_image_range
from diffusion import sample
from train import build_model, build_schedule

INK = "#191919"


def load(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["ema_state"])
    return model.to(device).eval(), cfg, ckpt["step"]


def show(ax, img, label=None):
    # img: (C, H, W) in [0, 1]
    if img.shape[0] == 1:
        ax.imshow(img[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(img.permute(1, 2, 0))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if label is not None:
        ax.set_ylabel(label, color=INK, fontsize=9, rotation=0, ha="right", va="center")


def run_sampler(model, labels, gamma, sched, shape, seed, keep=()):
    # same seed -> same starting noise and same per-step noise, so rows differ only in what we change
    g = torch.Generator(device=labels.device).manual_seed(seed)
    return sample(model, labels, gamma, sched, shape, keep=keep, generator=g)


def figure_grid(model, cfg, sched, shape, device, gamma, per_class, path):
    names = CLASS_NAMES[cfg["dataset"]]
    labels = torch.arange(len(names), device=device).repeat_interleave(per_class)
    x, _ = run_sampler(model, labels, gamma, sched, shape, seed=0)
    x = to_image_range(x).view(len(names), per_class, *shape)
    fig, axes = plt.subplots(len(names), 1, figsize=(per_class * 0.6, len(names) * 0.62))
    for ax, row, name in zip(axes, x, names):
        show(ax, make_grid(row, nrow=per_class, padding=1, pad_value=1), name)
    fig.suptitle(f"{cfg['dataset']}: samples per class (γ = {gamma:g})", color=INK, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_cfg(model, cfg, sched, shape, device, gammas, path):
    names = CLASS_NAMES[cfg["dataset"]]
    labels = torch.arange(len(names), device=device)
    fig, axes = plt.subplots(len(gammas), 1, figsize=(len(names) * 0.6, len(gammas) * 0.75))
    for ax, gamma in zip(axes, gammas):
        x, _ = run_sampler(model, labels, gamma, sched, shape, seed=1)
        show(ax, make_grid(to_image_range(x), nrow=len(names), padding=1, pad_value=1), f"γ = {gamma:g}")
    fig.suptitle(f"{cfg['dataset']}: guidance sweep, columns = classes {names[0]}..{names[-1]}, same noise per column",
                 color=INK, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_reverse(model, cfg, sched, shape, device, gamma, path):
    names = CLASS_NAMES[cfg["dataset"]]
    keep = (999, 750, 500, 250, 100, 50)
    labels = torch.arange(len(names), device=device)
    x, snaps = run_sampler(model, labels, gamma, sched, shape, seed=2, keep=keep)
    cols = [to_image_range(snaps[t]) for t in keep] + [to_image_range(x)]
    titles = [f"t = {t}" for t in keep] + ["t = 0"]
    fig, axes = plt.subplots(1, len(cols), figsize=(len(cols) * 1.1, len(names) * 0.62))
    for ax, col, title in zip(axes, cols, titles):
        show(ax, make_grid(col, nrow=1, padding=1, pad_value=1))
        ax.set_title(title, color=INK, fontsize=9)
    fig.suptitle(f"{cfg['dataset']}: from noise to image (γ = {gamma:g})", color=INK, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="run/mnist/last.pt")
    parser.add_argument("--out-dir", type=str, default="plots")
    parser.add_argument("--grid-gamma", type=float, default=3.0)
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--gammas", type=float, nargs="+", default=[0, 1, 3, 5])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, step = load(args.ckpt, device)
    sched = build_schedule(cfg, device)
    shape = (DATASETS[cfg["dataset"]][0], 32, 32)
    prefix = os.path.join(args.out_dir, cfg["dataset"])
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"loaded {args.ckpt} (step {step}, EMA weights) on {device}")

    figure_grid(model, cfg, sched, shape, device, args.grid_gamma, args.per_class, f"{prefix}_grid.png")
    print(f"   -> {prefix}_grid.png")
    figure_cfg(model, cfg, sched, shape, device, args.gammas, f"{prefix}_cfg.png")
    print(f"   -> {prefix}_cfg.png")
    figure_reverse(model, cfg, sched, shape, device, args.grid_gamma, f"{prefix}_reverse.png")
    print(f"   -> {prefix}_reverse.png")


if __name__ == "__main__":
    main()
