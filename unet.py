import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. TIME AND CLASS EMBEDDINGS
# ==============================================================================

class SinusoidalPositionEmbeddings(nn.Module):

    """
    converts an integer time step t into embeddings using sinusoidal position encoding
    (same as TimeEmbedding in toy.py)
    """

    def __init__(self, dim):
        super().__init__()
        half_dim = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32) / (half_dim - 1))
        self.register_buffer("freqs", freqs)

    def forward(self, time):
        args = time.float().unsqueeze(-1) * self.freqs.unsqueeze(0)  # (B, half_dim): t times every frequency
        return torch.cat((args.sin(), args.cos()), dim=-1)            # (B, dim)

# ==============================================================================
# 2. BUILDING BLOCKS (RESNET & ATTENTION)
# ==============================================================================

class ResBlock(nn.Module):
    """
    standard residual block; the time + class embedding is added to the feature maps as a per-channel bias
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )

        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        # zero init: the block starts as an identity (x + 0), which keeps early training stable
        nn.init.zeros_(self.block2[-1].weight)
        nn.init.zeros_(self.block2[-1].bias)

        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        # add time + class condition
        condition = self.mlp(time_emb).unsqueeze(-1).unsqueeze(-1)  # (B, C) -> (B, C, 1, 1)
        h = h + condition
        h = self.block2(h)
        return h + self.res_conv(x)  # skip from the block's input x, not from h


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)  # also starts as an identity
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        # compute q k v: split along the channel dimension
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)

        # reshape for multi-head attention: every pixel is a token
        head_dim = C // self.num_heads
        q = q.reshape(B, self.num_heads, head_dim, H * W).transpose(-2, -1)  # (B, heads, HW, head_dim)
        k = k.reshape(B, self.num_heads, head_dim, H * W)                    # (B, heads, head_dim, HW)
        v = v.reshape(B, self.num_heads, head_dim, H * W).transpose(-2, -1)  # (B, heads, HW, head_dim)

        # scale before the matmul: keeps the logits small, so softmax doesn't saturate and fp16 doesn't overflow
        scale = 1.0 / math.sqrt(head_dim)
        attn = torch.softmax(torch.matmul(q * scale, k), dim=-1)  # (B, heads, HW, HW)
        out = torch.matmul(attn, v)                               # (B, heads, HW, head_dim)

        out = out.transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(out)  # skip connection


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    # nearest-neighbor resize + conv instead of ConvTranspose2d: transposed convs leave checkerboard artifacts
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class EmbedSequential(nn.Sequential):
    # runs its layers in order and hands the embedding only to the ResBlocks
    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x


# ==============================================================================
# 3. MAIN UNET ARCHITECTURE
# ==============================================================================


class UNet(nn.Module):
    def __init__(
            self,
            image_size=32,
            in_channels=3,
            model_channels=128,
            out_channels=None,         # defaults to in_channels: the model predicts noise with the image's shape
            num_classes=10,            # CIFAR-10 has 10 classes
            channel_mult=(1, 2, 2, 2),  # Channels: 128 -> 256 -> 256 -> 256
            num_res_blocks=2,
            attention_res=(16, 8),     # Apply attention at these spatial resolutions
            dropout=0.1,
            num_heads=4,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        self.num_classes = num_classes
        self.null_class = num_classes  # CFG "no label" token: last row of the class embedding

        # TIME & CLASS EMBEDDING
        time_emb_dim = model_channels * 4
        self.time_emb = nn.Sequential(
            SinusoidalPositionEmbeddings(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        # Class embedding (added to the time embedding); +1 row for the null class
        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)

        # initial conv
        self.init_conv = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)

        def res_block(cin, cout):
            return ResBlock(cin, cout, time_emb_dim, dropout)

        # DOWN PATH: one skip connection is saved after every block, including the downsamples
        self.downs = nn.ModuleList()
        skip_channels = [model_channels]
        ch, current_res = model_channels, image_size

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [res_block(ch, model_channels * mult)]
                ch = model_channels * mult
                if current_res in attention_res:
                    layers.append(AttentionBlock(ch, num_heads))
                self.downs.append(EmbedSequential(*layers))
                skip_channels.append(ch)

            # Downsample with a stride-2 conv (except after the last level)
            if level != len(channel_mult) - 1:
                self.downs.append(EmbedSequential(Downsample(ch)))
                skip_channels.append(ch)
                current_res //= 2

        # MIDDLE BLOCKS
        self.mid = EmbedSequential(
            res_block(ch, ch),
            AttentionBlock(ch, num_heads),
            res_block(ch, ch),
        )

        # UP PATH: mirror of the down path, one extra block per level so every skip is used once
        self.ups = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            for i in range(num_res_blocks + 1):
                # + skip channels because the skip connection is concatenated to the input
                layers = [res_block(ch + skip_channels.pop(), model_channels * mult)]
                ch = model_channels * mult
                if current_res in attention_res:
                    layers.append(AttentionBlock(ch, num_heads))
                # Upsample at the end of every level except the top one
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(ch))
                    current_res *= 2
                self.ups.append(EmbedSequential(*layers))

        # FINAL OUTPUT
        self.final_conv = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)
        )
        nn.init.zeros_(self.final_conv[-1].weight)
        nn.init.zeros_(self.final_conv[-1].bias)

    def forward(self, x, time, class_labels):
        # 1. Condition computation (Time + Class)
        condition_emb = self.time_emb(time) + self.class_emb(class_labels)

        # 2. Initial convolution
        x = self.init_conv(x)
        skip_connections = [x]

        # 3. Down path
        for block in self.downs:
            x = block(x, condition_emb)
            skip_connections.append(x)

        # 4. Middle path
        x = self.mid(x, condition_emb)

        # 5. Up path: concatenate the matching skip connection (same resolution) before every block
        for block in self.ups:
            x = block(torch.cat([x, skip_connections.pop()], dim=1), condition_emb)

        # 6. Final output
        return self.final_conv(x)
