import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def normalization(channels):
    return GroupNorm32(32, channels)


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) *
        torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


# ─────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────

class QKVAttention(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        B, width, L = qkv.shape
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(B * self.n_heads, ch, L),
            (k * scale).view(B * self.n_heads, ch, L),
        )
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum(
            "bts,bcs->bct",
            weight,
            v.reshape(B * self.n_heads, ch, L)
        )
        return a.reshape(B, -1, L)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=1, num_head_channels=-1,
                 use_checkpoint=False):
        super().__init__()
        if num_head_channels != -1:
            assert channels % num_head_channels == 0
            num_heads = channels // num_head_channels
        self.num_heads = num_heads
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.attention = QKVAttention(num_heads)
        self.proj_out = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x,
                use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
        B, C, *spatial = x.shape
        h = x.reshape(B, C, -1)
        qkv = self.qkv(self.norm(h))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x.reshape(B, C, -1) + h).reshape(B, C, *spatial)


# ─────────────────────────────────────────────
# Up / Downsample
# ─────────────────────────────────────────────

class Upsample(nn.Module):
    def __init__(self, channels, use_conv=True):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1) if use_conv else None

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if self.conv is not None:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv=True):
        super().__init__()
        if use_conv:
            self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.op = nn.AvgPool2d(2, stride=2)

    def forward(self, x):
        return self.op(x)


# ─────────────────────────────────────────────
# ResBlock
# ─────────────────────────────────────────────

class TimestepBlock(nn.Module):
    def forward(self, x, emb):
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class ResBlock(TimestepBlock):
    def __init__(self, channels, emb_channels, dropout,
                 out_channels=None,
                 use_scale_shift_norm=False,
                 use_checkpoint=False):
        super().__init__()
        out_channels = out_channels or channels
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * out_channels if use_scale_shift_norm else out_channels
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_channels, out_channels, 3, padding=1)),
        )
        self.skip = nn.Conv2d(channels, out_channels, 1) \
            if channels != out_channels else nn.Identity()

    def forward(self, x, emb):
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, emb,
                use_reentrant=False)
        return self._forward(x, emb)

    def _forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb)
        while emb_out.dim() < h.dim():
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_layers[0](h) * (1 + scale) + shift
            h = self.out_layers[1:](h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip(x) + h


# ─────────────────────────────────────────────
# Classifier head
# ─────────────────────────────────────────────

class BottleneckClassifier(nn.Module):
    def __init__(self, bottleneck_channels, bottleneck_spatial,
                 K, hidden_dims: List[int], dropout=0.0):
        super().__init__()
        flat_dim = bottleneck_channels * np.prod(bottleneck_spatial)
        layers = [nn.Flatten()]
        in_dim = flat_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, K))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# UNet
# ─────────────────────────────────────────────

class JointUNet(nn.Module):
    """
    UNet for joint flow matching.

    forward(x, y, t) -> (v_x, v_y)
      x:   (B, D)        noisy flattened image vector
      y:   (B, K)        noisy label vector
      t:   (B,)          time in [0,1]
      v_x: (B, D)        image velocity
      v_y: (B, K)        label velocity
    """

    def __init__(
        self,
        x_shape: Tuple[int, ...],
        y_shape: Tuple[int, ...],
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: Tuple[int, ...] = (2, 4),
        dropout: float = 0.0,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 1,
        num_head_channels: int = -1,
        use_scale_shift_norm: bool = True,
        use_checkpoint: bool = False,
        classifier_hidden: Optional[List[int]] = None,
    ):
        super().__init__()

        self.x_shape = x_shape
        self.y_shape = y_shape

        C, H, W = x_shape
        K, = y_shape

        self.model_channels = model_channels
        time_embed_dim = model_channels * 4

        # ── time embedding ──
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # ── label embedding — y is K-dim unit vector ──
        self.y_embed = nn.Sequential(
            nn.Linear(K, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # ── compute bottleneck dimensions ──
        n_downsamples = len(channel_mult) - 1
        bottleneck_spatial = (H // (2 ** n_downsamples), W // (2 ** n_downsamples))
        bottleneck_channels = int(channel_mult[-1] * model_channels)

        # ── encoder ──
        ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(nn.Conv2d(C, ch, 3, padding=1))
        ])
        input_block_chans = [ch]
        ds = 1

        for level, mult in enumerate(channel_mult):
            out_ch = int(mult * model_channels)
            for _ in range(num_res_blocks):
                layers: List[nn.Module] = [
                    ResBlock(ch, time_embed_dim, dropout,
                             out_channels=out_ch,
                             use_scale_shift_norm=use_scale_shift_norm,
                             use_checkpoint=use_checkpoint)
                ]
                ch = out_ch
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(
                        ch, num_heads=num_heads,
                        num_head_channels=num_head_channels,
                        use_checkpoint=use_checkpoint,
                    ))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)

            # downsample between levels — not after last level
            if level != len(channel_mult) - 1:
                self.input_blocks.append(
                    TimestepEmbedSequential(Downsample(ch, use_conv=True))
                )
                input_block_chans.append(ch)
                ds *= 2

        # ── bottleneck ──
        self.middle_block = TimestepEmbedSequential(
            ResBlock(ch, time_embed_dim, dropout,
                     use_scale_shift_norm=use_scale_shift_norm,
                     use_checkpoint=use_checkpoint),
            AttentionBlock(ch, num_heads=num_heads,
                           num_head_channels=num_head_channels,
                           use_checkpoint=use_checkpoint),
            ResBlock(ch, time_embed_dim, dropout,
                     use_scale_shift_norm=use_scale_shift_norm,
                     use_checkpoint=use_checkpoint),
        )

        # classifier from bottleneck
        if classifier_hidden is None:
            # defaults per scale
            flat = bottleneck_channels * np.prod(bottleneck_spatial)
            classifier_hidden = [min(flat, 512)]

        self.classifier_head = BottleneckClassifier(
            bottleneck_channels=bottleneck_channels,
            bottleneck_spatial=bottleneck_spatial,
            K=K,
            hidden_dims=classifier_hidden,
            dropout=dropout,
        )

        # ── decoder ──
        self.output_blocks = nn.ModuleList([])
        for level, mult in reversed(list(enumerate(channel_mult))):
            out_ch = int(mult * model_channels)
            # num_res_blocks + 1 to match skip connections
            for i in range(num_res_blocks + 1):
                skip_ch = input_block_chans.pop()
                layers = [
                    ResBlock(ch + skip_ch, time_embed_dim, dropout,
                             out_channels=out_ch,
                             use_scale_shift_norm=use_scale_shift_norm,
                             use_checkpoint=use_checkpoint)
                ]
                ch = out_ch
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(
                        ch, num_heads=num_heads,
                        num_head_channels=num_head_channels,
                        use_checkpoint=use_checkpoint,
                    ))
                # upsample after last resblock of each level
                # but not after the last level
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(ch, use_conv=True))
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        # ── image output ──
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(ch, C, 3, padding=1)),
        )

    def forward(self, x, y, t):

        B = len(x)

        # t and y embeddings
        emb = (
            self.time_embed(timestep_embedding(t, self.model_channels).to(x.dtype))
            + self.y_embed(y.to(x.dtype))
        )

        # encoder
        hs = []
        C, H, W = self.x_shape
        h = x.view(B, C, H, W)
        for block in self.input_blocks:
            h = block(h, emb)
            hs.append(h)

        # bottleneck
        h = self.middle_block(h, emb)

        # label velocity from bottleneck
        v_y = self.classifier_head(h)

        # ── decoder ──
        for block in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = block(h, emb)

        # image velocity
        v_x = self.out(h)

        return v_x.view_as(x), v_y
