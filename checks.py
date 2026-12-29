"""
Checks for the image pipeline. Run them before any long training:   py checks.py
Every line prints [OK] or [FAIL]; the exit code is 1 if anything failed.
"""
import sys
import yaml
import torch
import torch.nn.functional as F

from data import load_dataset, to_model_range
from diffusion import Schedule, q_sample, diffusion_loss, sample, sample_ddim
from train import build_model

failures = 0


def check(ok, msg):
    global failures
    failures += not ok
    print(f"   [{'OK' if ok else 'FAIL'}] {msg}")


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    torch.manual_seed(0)

    print("1) Data (MNIST)")
    x, y = load_dataset("mnist", "data")
    check(x.shape == (60000, 1, 32, 32) and x.dtype == torch.uint8, f"images {tuple(x.shape)} {x.dtype}")
    check(y.min() == 0 and y.max() == 9, "labels 0..9")
    xb = to_model_range(x[:256])
    check(xb.min() >= -1 and xb.max() <= 1, f"scaled to [{xb.min():.0f}, {xb.max():.0f}]")
    check(bool((xb[:, :, :2, :] == -1).all()), "2-pixel padding is black (-1)")

    print("2) Schedule and forward process on images")
    sched = Schedule()
    check(abs(sched.alpha_bars[-1].item() - 4e-5) < 1e-5, f"alpha_bars[-1] = {sched.alpha_bars[-1].item():.2e}")
    noisy = q_sample(xb, torch.full((256,), 999), torch.randn_like(xb), sched)
    check(abs(noisy.std().item() - 1) < 0.05, f"std at t=999: {noisy.std().item():.3f} (pure noise)")

    print("3) U-Net shapes")
    for name in ("smoke", "mnist", "cifar10"):
        cfg = load_cfg(f"configs/{name}.yaml")
        model = build_model(cfg)
        c = model.init_conv.in_channels
        inp = torch.randn(2, c, 32, 32)
        out = model(inp, torch.tensor([0, 999]), torch.tensor([3, model.null_class]))
        n = sum(p.numel() for p in model.parameters()) / 1e6
        check(out.shape == inp.shape, f"{name:8s} output {tuple(out.shape)} == input, {n:.2f}M parameters")
    check(36 < n < 38, f"cifar10 model ~37M parameters (planned: 128 channels, (1,2,2,2), attention at 16 and 8)")

    print("4) Zero init")
    cfg = load_cfg("configs/smoke.yaml")
    model = build_model(cfg)
    check(bool((model(xb[:8], torch.zeros(8, dtype=torch.long), y[:8]) == 0).all()),
          "untrained model outputs exactly 0 (final conv starts at zero)")
    loss0 = diffusion_loss(model, xb, y[:256], sched, 0.1, model.null_class).item()
    check(abs(loss0 - 1) < 0.05, f"first loss {loss0:.3f} (predicting 0 scores Var(eps) = 1)")

    print("5) Learning: fit one fixed batch (fixed t and noise)")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x0, y0 = xb[:64], y[:64]
    t0 = torch.randint(0, 1000, (64,))
    eps0 = torch.randn_like(x0)
    x_t = q_sample(x0, t0, eps0, sched)
    losses = []
    for _ in range(60):
        loss = F.mse_loss(model(x_t, t0, y0), eps0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    check(losses[-1] < 0.5 * losses[0], f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")

    # sensitivity only makes sense now: the zero-initialized model ignores everything
    model.eval()
    with torch.no_grad():
        base = model(x_t[:8], t0[:8], y0[:8])
        other_t = model(x_t[:8], (t0[:8] + 500) % 1000, y0[:8])
        other_y = model(x_t[:8], t0[:8], (y0[:8] + 1) % 10)
        null_y = model(x_t[:8], t0[:8], torch.full((8,), model.null_class))
    check(not torch.allclose(base, other_t, atol=1e-4), "different t -> different output")
    check(not torch.allclose(base, other_y, atol=1e-4), "different label -> different output")
    check(not torch.allclose(base, null_y, atol=1e-4), "null label -> different output")

    print("6) Sampler (50-step schedule, only the mechanics)")
    short = Schedule(num_steps=50)
    labels = torch.tensor([0, 7])
    for gamma in (0, 1, 3):
        out, snaps = sample(model, labels, gamma, short, (1, 32, 32), keep=(49, 25))
        check(out.shape == (2, 1, 32, 32) and torch.isfinite(out).all() and set(snaps) == {49, 25},
              f"gamma {gamma}: shape {tuple(out.shape)}, finite, snapshots {sorted(snaps)}")

    print("7) Both samplers against a known answer (full schedule)")
    # If the data is one Gaussian, the best possible noise prediction has a formula. A correct sampler that uses this
    # formula as its "model" must give back the mean and std of the data.
    mean, std = 0.3, 0.5

    def exact(x, t, y):
        a = sched.alpha_bars[t].view(-1, 1)
        return (1 - a).sqrt() * (x - a.sqrt() * mean) / (a * std ** 2 + 1 - a)
    exact.null_class = 0
    labels = torch.zeros(20000, dtype=torch.long)
    for name, out in (("DDPM, 1000 steps", sample(exact, labels, 1, sched, (1,))[0]),
                      ("DDIM, 100 steps", sample_ddim(exact, labels, 1, sched, (1,), steps=100))):
        check(abs(out.mean() - mean) < 0.02 and abs(out.std() - std) < 0.02,
              f"{name}: mean {out.mean():.3f}, std {out.std():.3f} (data: {mean}, {std})")

    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
