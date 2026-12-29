"""
Numbers for a trained CIFAR-10 checkpoint: image quality (FID), and whether the model copies its training images.

    torchrun --nproc_per_node=2 evaluate.py --ckpt run/cifar10/last.pt

FID: a pretrained network (Inception) turns every image into 2048 numbers that describe its content. Treat the real
images as one cloud of points and the generated ones as another; FID is the distance between the two clouds
(their means and covariances). 0 means identical clouds, lower is better. It depends on the number of images,
so only values computed with the same number can be compared.

Copies: for every generated image, find the closest training image. Real test images can't be copies, so they show how
close an honest new image usually gets. If generated images are much closer than that, the model is memorizing.

Images are sampled with DDIM. Needs the Inception weights used by published FID values: pip install --no-deps pytorch-fid
"""
import os
import json
import time
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from torchvision.utils import save_image

from data import CLASS_NAMES, load_dataset, to_model_range, to_image_range
from diffusion import sample_ddim
from sample import load, show, INK
from train import setup_ddp, cleanup_ddp, barrier, build_schedule


def load_inception(device):
    from pytorch_fid.inception import InceptionV3
    net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    return lambda x: net(x)[0].flatten(1)  # x in [0, 1]; it resizes to 299x299 itself


# -----------------------------------------------------------------------------
# 1. FEATURES (every GPU does its share)
# -----------------------------------------------------------------------------

def gather(x):
    # join the equally sized parts of all GPUs into one tensor
    if not dist.is_initialized():
        return x
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts)


@torch.no_grad()
def features(inception, images, device, batch=250):
    # images: uint8 (N, 3, 32, 32)
    return torch.cat([inception(b.to(device).float() / 255) for b in images.split(batch)])


def generate(model, inception, n, gamma, sched, steps, seed, device, rank, world_size, batch):
    """n images with equally many per class -> (features, uint8 images), gathered from all GPUs."""
    assert n % world_size == 0, f"{n} images do not split evenly across {world_size} GPUs"
    labels = (torch.arange(n) % 10)[rank::world_size].to(device)
    g = torch.Generator(device=device).manual_seed(1000 * seed + rank)  # different noise on every GPU
    imgs = []
    for y in labels.split(batch):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            x = sample_ddim(model, y, gamma, sched, (3, 32, 32), steps=steps, generator=g)
        imgs.append((to_image_range(x) * 255).round().byte())  # stored like real images: whole numbers 0-255
    imgs = torch.cat(imgs).to(device)
    return gather(features(inception, imgs, device)), gather(imgs)


# -----------------------------------------------------------------------------
# 2. FID
# -----------------------------------------------------------------------------

def stats(f):
    f = f.double()
    return f.mean(0), torch.cov(f.T)


def fid(a, b):
    """|m1 - m2|^2 + Tr(S1 + S2 - 2 sqrt(S1 S2)), with m the mean and S the covariance of each cloud."""
    (m1, s1), (m2, s2) = a, b
    # sqrt(S1) S2 sqrt(S1) is symmetric and has the same eigenvalues as S1 S2, so its trace-sqrt is easy and stable
    w, v = torch.linalg.eigh(s1)
    root = (v * w.clamp(min=0).sqrt()) @ v.T
    eig = torch.linalg.eigvalsh(root @ s2 @ root).clamp(min=0)
    return (((m1 - m2) ** 2).sum() + s1.trace() + s2.trace() - 2 * eig.sqrt().sum()).item()


# -----------------------------------------------------------------------------
# 3. COPIES
# -----------------------------------------------------------------------------

def nearest(query, ref, k=3, chunk=500):
    # distance to, and index of, the k closest rows of ref for every row of query
    d, i = zip(*[torch.cdist(q, ref).topk(k, largest=False) for q in query.split(chunk)])
    return torch.cat(d), torch.cat(i)


def compare_distances(gen, test):
    # "unusually close": closer to the training set than 99% of the real test images are
    limit = test.quantile(0.01).item()
    return {"generated_median": gen.median().item(), "test_median": test.median().item(),
            "generated_unusually_close": (gen < limit).float().mean().item(), "test_unusually_close": 0.01}


def figure_nearest(imgs, train_x, order, idx, names, path):
    # one row per generated image: the image itself, then its closest training images
    k = idx.shape[1]
    fig, axes = plt.subplots(len(order), k + 1, figsize=((k + 1) * 0.9, len(order) * 0.8))
    for row, i in zip(axes, order):
        show(row[0], imgs[i].cpu().float() / 255, names[i])
        for ax, j in zip(row[1:], idx[i].tolist()):
            show(ax, train_x[j].float() / 255)
    axes[0][0].set_title("generated", color=INK, fontsize=8)
    axes[0][1 + k // 2].set_title("closest training images", color=INK, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 4. MAIN
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="run/cifar10/last.pt")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out", type=str, default="run/eval")
    parser.add_argument("--gammas", type=float, nargs="+", default=[0, 1, 1.5, 2, 3])
    parser.add_argument("--n-sweep", type=int, default=10000, help="images per guidance value")
    parser.add_argument("--n-final", type=int, default=50000, help="images for the best guidance value")
    parser.add_argument("--steps", type=int, default=100, help="DDIM steps")
    parser.add_argument("--batch", type=int, default=250)
    args = parser.parse_args()

    rank, world_size, device = setup_ddp()
    is_main = rank == 0
    results = {"steps": args.steps, "n_sweep": args.n_sweep, "fid_sweep": {}}

    def report(text):
        # rank 0 only; results.json is rewritten every time, so a crash later on loses nothing
        if is_main:
            print(f"[{(time.time() - start) / 60:5.1f} min] {text}", flush=True)
            with open(os.path.join(args.out, "results.json"), "w") as f:
                json.dump(results, f, indent=2)

    try:
        start = time.time()
        if is_main:
            os.makedirs(args.out, exist_ok=True)
        model, cfg, step = load(args.ckpt, device)
        assert cfg["dataset"] == "cifar10", "Inception expects color photos, so this script is for CIFAR-10 only"
        sched = build_schedule(cfg, device)

        # rank 0 downloads first (data and Inception weights), the others wait
        if not is_main:
            barrier()
        train_x, _ = load_dataset("cifar10", args.data_root)
        test_x, _ = load_dataset("cifar10", args.data_root, train=False)
        inception = load_inception(device)
        if is_main:
            barrier()
        report(f"loaded {args.ckpt} (step {step}, EMA weights), {world_size} process(es) on {device.type}")

        # real images. The test set scores against the training set what a perfect model would: about 3 at 10,000 images
        share = lambda x: x[rank::world_size]
        unshare = lambda f: f.view(world_size, -1, *f.shape[1:]).transpose(0, 1).flatten(0, 1)  # original order again
        train_f = unshare(gather(features(inception, share(train_x), device)))
        test_f = unshare(gather(features(inception, share(test_x), device)))
        real = stats(train_f)
        results["fid_real_test"] = fid(real, stats(test_f))
        report(f"real test images: FID {results['fid_real_test']:.2f}")

        # guidance sweep
        best = None
        for gamma in args.gammas:
            f, imgs = generate(model, inception, args.n_sweep, gamma, sched, args.steps, 0, device, rank, world_size, args.batch)
            value = fid(real, stats(f))
            results["fid_sweep"][f"{gamma:g}"] = value
            if is_main:
                save_image(imgs[:64].cpu().float() / 255, os.path.join(args.out, f"samples_gamma_{gamma:g}.png"), nrow=8, padding=1)
            report(f"gamma {gamma:g}: FID {value:.2f} ({args.n_sweep} images)")
            if best is None or value < best[0]:
                best = (value, gamma, f, imgs)
        _, gamma, gen_f, gen_x = best
        results["best_gamma"] = gamma

        # copies: the training images also count mirrored, because training mirrored them
        if is_main:
            order_labels = torch.cat([(torch.arange(args.n_sweep) % 10)[r::world_size] for r in range(world_size)])
            flip_f = features(inception, train_x.flip(-1), device)
            as_points = lambda x: x.to(device).flatten(1).float() / 255
            pixels = torch.cat([as_points(train_x), as_points(train_x.flip(-1))])
            refs = {"inception": (gen_f, test_f, torch.cat([train_f, flip_f])),
                    "pixels": (as_points(gen_x), as_points(test_x), pixels)}
            results["copies"] = {}
            for name, (gen, test, ref) in refs.items():
                d_gen, idx = nearest(gen, ref)
                d_test, _ = nearest(test, ref)
                results["copies"][name] = r = compare_distances(d_gen[:, 0], d_test[:, 0])
                # the ten most suspicious images: the ones closest to a training image
                order = d_gen[:, 0].argsort()[:10].tolist()
                names = [CLASS_NAMES["cifar10"][c] for c in order_labels.tolist()]
                figure_nearest(gen_x, torch.cat([train_x, train_x.flip(-1)]), order, idx.cpu(), names,
                               os.path.join(args.out, f"nearest_{name}.png"))
                report(f"closest training image ({name}): median distance {r['generated_median']:.2f} generated, "
                       f"{r['test_median']:.2f} real test; unusually close {100 * r['generated_unusually_close']:.1f}% vs 1%")
            del refs, pixels
        barrier()

        # final number: the best guidance value again with more images, the first ones reused
        if args.n_final > args.n_sweep:
            f, _ = generate(model, inception, args.n_final - args.n_sweep, gamma, sched, args.steps, 1, device, rank, world_size, args.batch)
            results["n_final"], results["fid_final"] = args.n_final, fid(real, stats(torch.cat([gen_f, f])))
            report(f"gamma {gamma:g}: FID {results['fid_final']:.2f} ({args.n_final} images)")
        report("evaluation finished")
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    main()
