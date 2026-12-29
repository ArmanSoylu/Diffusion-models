import os
import copy
import datetime
import json
import time
import argparse
import yaml
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image

from data import DATASETS, load_dataset, to_model_range, to_image_range
from diffusion import Schedule, diffusion_loss, sample
from unet import UNet


# -----------------------------------------------------------------------------
# 1. KAGGLE / DDP SETUP
# -----------------------------------------------------------------------------

def setup_ddp():
    # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; without it, run as a single process (python train.py)
    if "RANK" not in os.environ:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return 0, 1, device

    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        # no NCCL on Windows / CPU
        device = torch.device("cpu")
        backend = "gloo"
    # rank 1 waits at a barrier while rank 0 draws a sample grid; the default 10-minute timeout could cut that off
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
    return dist.get_rank(), dist.get_world_size(), device


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier():
    if dist.is_initialized():
        dist.barrier()


def any_rank(flag, device):
    # Every rank must make the same stop decision, otherwise one exits while the other hangs in all_reduce
    if not dist.is_initialized():
        return flag
    t = torch.tensor([int(flag)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


# -----------------------------------------------------------------------------
# 2. MODEL, DATA, EMA
# -----------------------------------------------------------------------------

def build_model(cfg):
    channels, num_classes, _ = DATASETS[cfg["dataset"]]
    m = cfg["model"]
    return UNet(
        image_size=32,
        in_channels=channels,
        model_channels=m["model_channels"],
        num_classes=num_classes,
        channel_mult=tuple(m["channel_mult"]),
        num_res_blocks=m["num_res_blocks"],
        attention_res=tuple(m["attention_res"]),
        dropout=m["dropout"],
        num_heads=m.get("num_heads", 4),
    )


def build_schedule(cfg, device):
    d = cfg["diffusion"]
    return Schedule(d["num_steps"], d["beta_start"], d["beta_end"], device=device)


class EMA:
    """Exponential moving average of the weights. Samples come from the EMA copy: the raw weights jitter from
    step to step with the noisy gradients, the average is smoother and gives cleaner images."""

    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        # warmup: early on, a decay of 0.9999 would keep the EMA stuck near the random initial weights
        decay = min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - decay)  # e = decay * e + (1 - decay) * p


def get_dataloader(cfg, per_gpu_batch, world_size, rank, is_main_process):
    # rank 0 downloads first; the others wait, so two processes never write the same files
    if is_main_process:
        x, y = load_dataset(cfg["dataset"], cfg["data_root"])
    barrier()
    if not is_main_process:
        x, y = load_dataset(cfg["dataset"], cfg["data_root"])
    dataset = TensorDataset(x, y)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True,
                                 seed=cfg.get("seed", 0), drop_last=True)
    loader = DataLoader(dataset, batch_size=per_gpu_batch, sampler=sampler, drop_last=True)
    return loader, sampler


def save_sample_grid(ema_model, cfg, sched, device, path, per_class=8):
    # one row per class, made with the EMA weights
    _, num_classes, _ = DATASETS[cfg["dataset"]]
    labels = torch.arange(num_classes, device=device).repeat_interleave(per_class)
    shape = (DATASETS[cfg["dataset"]][0], 32, 32)
    g = torch.Generator(device=device).manual_seed(0)  # same noise every time: grids are comparable over training
    # fp16 on GPU: a progress grid doesn't need full precision, and it is ~2x faster on a T4
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        x, _ = sample(ema_model, labels, cfg.get("sample_gamma", 3.0), sched, shape, generator=g)
    save_image(to_image_range(x), path, nrow=per_class, padding=1)


# -----------------------------------------------------------------------------
# 3. CHECKPOINT
# -----------------------------------------------------------------------------

def save_checkpoint(out_dir, step, model, ema, optimizer, scaler, cfg):
    # Called by rank 0 only. Write to .tmp first, then rename, so no half-written file is left behind.
    # Rotation: last.pt -> prev.pt, so at most 2 checkpoints on disk.
    last = os.path.join(out_dir, "last.pt")
    tmp = last + ".tmp"
    torch.save({
        "step": step,
        "model_state": model.state_dict(),
        "ema_state": ema.model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": cfg,
    }, tmp)
    if os.path.exists(last):
        os.replace(last, os.path.join(out_dir, "prev.pt"))
    os.replace(tmp, last)


def find_resume_path(args, verbose):
    if args.resume:
        if os.path.isfile(args.resume):
            return args.resume
        if verbose:
            print(f"[warning] --resume not found: {args.resume} -> starting from scratch")
    local_last = os.path.join(args.out, "last.pt")
    return local_last if os.path.isfile(local_last) else None


# -----------------------------------------------------------------------------
# 4. MAIN TRAINING
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/mnist.yaml")
    parser.add_argument("--out", type=str, default="run/mnist")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-hours", type=float, default=10.5)
    parser.add_argument("--total-steps", type=int, default=None, help="overrides total_steps from the config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.total_steps is not None:
        cfg["total_steps"] = args.total_steps

    rank, world_size, device = setup_ddp()
    is_main_process = rank == 0  # only rank 0 writes: checkpoint, EMA, sample grids, log

    try:
        global_batch = cfg["batch_size"]
        assert global_batch % world_size == 0, f"batch_size {global_batch} does not split evenly across {world_size} GPUs"
        per_gpu_batch = global_batch // world_size
        total_steps = cfg["total_steps"]
        log_every = cfg.get("log_every", 100)
        ckpt_every = cfg.get("ckpt_every", 1000)
        sample_every = cfg.get("sample_every", 0)  # 0: only at the end
        flip = DATASETS[cfg["dataset"]][2]

        if is_main_process:
            os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
            print(f"starting the training... dataset={cfg['dataset']} world_size={world_size} device={device.type} "
                  f"batch={global_batch} ({per_gpu_batch}/GPU) max={args.max_hours} h")

        torch.manual_seed(cfg.get("seed", 0))
        use_amp = device.type == "cuda"  # T4: fp16 + GradScaler; disabled on CPU

        model = build_model(cfg).to(device)
        sched = build_schedule(cfg, device)
        optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        ema = EMA(model, cfg["ema_decay"]) if is_main_process else None
        if is_main_process:
            print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

        # RESUME (load into the plain model, before wrapping it in DDP)
        start_step = 0
        resume_path = find_resume_path(args, is_main_process)
        if resume_path:
            ckpt = torch.load(resume_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            if ckpt["scaler_state"]:  # the scaler is disabled on CPU runs, so its state is empty
                scaler.load_state_dict(ckpt["scaler_state"])
            if ema is not None:
                ema.model.load_state_dict(ckpt["ema_state"])
            start_step = ckpt["step"]
            if is_main_process:
                print(f"=> loaded checkpoint '{resume_path}' (step {start_step})")

        if world_size > 1:
            model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
        raw_model = model.module if isinstance(model, DDP) else model

        # One seed up to here, so every GPU builds the same model. From here on each GPU needs its own random
        # numbers, otherwise they all draw the same timesteps and noise. start_step: a resumed run gets new ones too.
        torch.manual_seed(cfg.get("seed", 0) + start_step + rank)

        dataloader, sampler = get_dataloader(cfg, per_gpu_batch, world_size, rank, is_main_process)

        # Timeout protection
        start_time = time.time()
        max_seconds = args.max_hours * 3600
        step = start_step
        last_saved_step = start_step
        epoch = step // len(dataloader)
        t_log, step_log = time.time(), step
        model.train()

        while step < total_steps:
            sampler.set_epoch(epoch)
            for x, y in dataloader:
                x = to_model_range(x.to(device, non_blocking=True), flip=flip)
                y = y.to(device, non_blocking=True)

                # linear warmup: full learning rate after warmup_steps
                lr = cfg["lr"] * min(1.0, (step + 1) / max(1, cfg.get("warmup_steps", 0)))
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = diffusion_loss(model, x, y, sched, cfg["diffusion"]["p_uncond"], raw_model.null_class)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)  # clip the real gradients, not the scaled ones
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
                scaler.step(optimizer)
                scaler.update()
                step += 1
                if ema is not None:
                    ema.update(raw_model, step)

                if step % log_every == 0 or step == total_steps:
                    if is_main_process:
                        it_s = (step - step_log) / (time.time() - t_log)
                        elapsed = time.time() - start_time
                        print(f"Step: {step}/{total_steps} | Loss: {loss.item():.4f} | lr {lr:.2e} | "
                              f"{it_s:.2f} it/s | Time passed: {elapsed:.1f}s", flush=True)
                        with open(os.path.join(args.out, "log.jsonl"), "a") as f:
                            f.write(json.dumps({"step": step, "loss": loss.item(), "lr": lr, "it_s": it_s}) + "\n")
                    t_log, step_log = time.time(), step

                if sample_every and step % sample_every == 0 and step < total_steps:
                    if is_main_process:
                        save_sample_grid(ema.model, cfg, sched, device,
                                         os.path.join(args.out, "samples", f"step_{step:07d}.png"))
                        print(f"sample grid saved: step {step}", flush=True)
                    barrier()
                    t_log, step_log = time.time(), step  # sampling time is not training speed

                if step % ckpt_every == 0 and step < total_steps:
                    if is_main_process:
                        save_checkpoint(args.out, step, raw_model, ema, optimizer, scaler, cfg)
                        print(f"checkpoint saved: step {step}", flush=True)
                    last_saved_step = step
                    barrier()

                # 12-hour session limit: all ranks stop together
                if step % log_every == 0 and any_rank(time.time() - start_time > max_seconds, device):
                    if is_main_process:
                        print("Time limit reached, exiting safely and saving a checkpoint...")
                    total_steps = step  # leave the loop, save below
                    break

                if step >= total_steps:
                    break
            epoch += 1

        # Training finished (or time ran out): final checkpoint and sample grid
        if step != last_saved_step:
            if is_main_process:
                save_checkpoint(args.out, step, raw_model, ema, optimizer, scaler, cfg)
                save_sample_grid(ema.model, cfg, sched, device,
                                 os.path.join(args.out, "samples", f"step_{step:07d}.png"))
                print(f"Training finished. Final checkpoint saved: step {step} -> {args.out}/last.pt")
            barrier()
        elif is_main_process and step == start_step:
            print(f"Nothing to do (step {step} >= total_steps). Raise it with --total-steps.")
        elif is_main_process:
            print(f"Final checkpoint already up to date: step {step} -> {args.out}/last.pt")
    finally:
        cleanup_ddp()


if __name__ == "__main__":
    main()
