"""
DDPM with classifier-free guidance: the same math as toy.py, for tensors of any shape (points or images).

    forward:   x_t = sqrt(a_bar_t) * x0 + sqrt(1 - a_bar_t) * eps
    loss:      || eps - model(x_t, t, y) ||^2      (y replaced by the null class with probability p_uncond)
    CFG:       eps = eps_u + gamma * (eps_c - eps_u)
    reverse:   x_{t-1} = (x_t - beta_t / sqrt(1 - a_bar_t) * eps) / sqrt(alpha_t) + sqrt(beta_t) * z
"""
import torch
import torch.nn.functional as F


class Schedule:
    def __init__(self, num_steps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = num_steps
        self.betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, 0)

    def to(self, device):
        self.betas, self.alphas, self.alpha_bars = (v.to(device) for v in (self.betas, self.alphas, self.alpha_bars))
        return self


def _per_example(v, x):
    # (B,) -> (B, 1, 1, 1) for images, (B, 1) for points: broadcasts against x
    return v.view(-1, *([1] * (x.dim() - 1)))


def q_sample(x0, t, eps, sched):
    a_bar = _per_example(sched.alpha_bars[t], x0)
    return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * eps


def diffusion_loss(model, x0, y, sched, p_uncond, null_class):
    B = x0.shape[0]
    t = torch.randint(0, sched.T, (B,), device=x0.device)  # a random noise level for every example
    eps = torch.randn_like(x0)
    x_t = q_sample(x0, t, eps, sched)

    # CFG: drop some labels so the same network also learns the unconditional prediction
    drop = torch.rand(B, device=x0.device) < p_uncond
    y = torch.where(drop, torch.full_like(y, null_class), y)

    return F.mse_loss(model(x_t, t, y).float(), eps)  # loss in fp32 even under autocast


@torch.no_grad()
def sample(model, labels, gamma, sched, shape, keep=(), add_noise=True, generator=None):
    """
    labels: (n,) class per sample. shape: shape of one sample, e.g. (1, 32, 32).
    keep:   timesteps whose x_t is returned in the snapshots dict.
    """
    n, device = labels.shape[0], labels.device
    x = torch.randn((n, *shape), device=device, generator=generator)  # x_T: pure noise
    y_u = torch.full_like(labels, model.null_class)
    snapshots = {}

    for t in reversed(range(sched.T)):
        if t in keep:
            snapshots[t] = x.clone()
        tt = torch.full((n,), t, device=device)

        # gamma 0 and 1 need only one of the two predictions, so they cost half
        if gamma == 1:
            eps = model(x, tt, labels).float()
        elif gamma == 0:
            eps = model(x, tt, y_u).float()
        else:
            # conditional and unconditional predictions in one batch, then split
            eps_c, eps_u = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([labels, y_u])).float().chunk(2)
            eps = eps_u + gamma * (eps_c - eps_u)

        mean = (x - sched.betas[t] / (1 - sched.alpha_bars[t]).sqrt() * eps) / sched.alphas[t].sqrt()
        if t > 0 and add_noise:
            x = mean + sched.betas[t].sqrt() * torch.randn(x.shape, device=device, generator=generator)
        else:
            x = mean

    return x, snapshots
