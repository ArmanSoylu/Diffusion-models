"""
Datasets as uint8 tensors held in memory. Scaling to [-1, 1] and flipping happen per batch on the training
device, so there is no per-image PIL work and no DataLoader workers (which are slow to start on Windows).

    MNIST:    28x28 padded to 32x32, 1 channel. 32 halves cleanly three times (32 -> 16 -> 8 -> 4), and it is
              the CIFAR resolution, so the same U-Net layout runs on both.
    CIFAR-10: 32x32, 3 channels, random horizontal flips.
"""
import torch
import torch.nn.functional as F
from torchvision import datasets

DATASETS = {
    #            channels, classes, flip
    "mnist":   (1, 10, False),
    "cifar10": (3, 10, True),
}

CLASS_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
}


def load_dataset(name, root, train=True):
    """Returns (images uint8 (N, C, 32, 32), labels int64 (N,))."""
    if name == "mnist":
        ds = datasets.MNIST(root, train=train, download=True)
        x = F.pad(ds.data, (2, 2, 2, 2)).unsqueeze(1)  # (N, 28, 28) -> (N, 1, 32, 32), padded with black
        y = ds.targets
    elif name == "cifar10":
        ds = datasets.CIFAR10(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # (N, 32, 32, 3) -> (N, 3, 32, 32)
        y = torch.tensor(ds.targets)
    else:
        raise ValueError(f"unknown dataset {name!r}, expected one of {list(DATASETS)}")
    return x, y.long()


def to_model_range(x_uint8, flip=False):
    """uint8 [0, 255] -> float [-1, 1], same scale as the N(0, 1) noise; optional random horizontal flip."""
    x = x_uint8.float() / 127.5 - 1.0
    if flip:
        mask = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
    return x


def to_image_range(x):
    """float [-1, 1] -> float [0, 1] for saving and plotting; clamps the sampler's overshoot."""
    return ((x.clamp(-1, 1) + 1) / 2).cpu()
