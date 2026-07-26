# models/extractor.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNScaleBlock(nn.Module):
    """
    Eq.(2) / Fig.3:
      CNN(X)_scale = AvgPooling( LeakyReLU( Conv(1, scale)(X) ) )

    Implementation detail:
    - Use Conv2d on input shaped (B, 1, ch, T)
      conv kernel=(1, scale), out_channels=embed_dim
      then AvgPool2d kernel=(1, pool_k), stride=(1, pool_s)
    Output shape: (B, embed_dim, ch, L_scale)
    """
    def __init__(
        self,
        scale: int,
        embed_dim: int = 15,
        pool_k: int = 8,
        pool_s: int = 8,
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(1, scale),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
        )
        self.act = nn.LeakyReLU(negative_slope=leaky_slope, inplace=True)
        self.pool = nn.AvgPool2d(kernel_size=(1, pool_k), stride=(1, pool_s))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, ch, T)
        x = self.conv(x)
        x = self.act(x)
        x = self.pool(x)
        return x  # (B, E, ch, L_scale)


class MultiScaleCNNExtractor(nn.Module):
    """
    Paper multi-scale CNN with temporal kernels [64, 32, 16].

    The table's 178 -> 89 lengths apply only to a 512-point input. The
    implementation is intentionally dynamic for MIND (500) and HYGRIP (256).
    """
    def __init__(
        self,
        ch: int,
        seq_len: int = 512,
        embed_dim: int = 15,
        scales: tuple[int, int, int] = (64, 32, 16),
        scale_pool_k: int = 8,
        scale_pool_s: int = 8,
        merge_pool_k: int = 2,
        merge_pool_s: int = 2,
        leaky_slope: float = 0.01,
    ):
        super().__init__()
        self.ch = ch
        self.seq_len = seq_len
        self.embed_dim = embed_dim

        self.blocks = nn.ModuleList([
            CNNScaleBlock(scale=s, embed_dim=embed_dim, pool_k=scale_pool_k, pool_s=scale_pool_s, leaky_slope=leaky_slope)
            for s in scales
        ])

        # Eq.(3): BN(X) before CNN(ch,1)
        self.bn = nn.BatchNorm2d(embed_dim)

        # CNN(ch,1): merge across channels (height dimension)
        self.merge_conv = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=(ch, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
        )
        self.merge_act = nn.LeakyReLU(negative_slope=leaky_slope, inplace=True)
        self.merge_pool = nn.AvgPool2d(kernel_size=(1, merge_pool_k), stride=(1, merge_pool_s))

    def _to_4d(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert input to (B, 1, ch, T)
        """
        if x.dim() == 4:
            # Could be (B, ch, T, 1) or (B, ch, 1, T) etc.
            # We enforce (B, ch, T) then add channel=1
            if x.shape[-1] == 1:
                x = x[..., 0]  # (B, ch, T)
            elif x.shape[2] == 1:
                x = x[:, :, 0, :]  # (B, ch, T)
            else:
                raise ValueError(f"Unsupported 4D input shape: {tuple(x.shape)}")
        if x.dim() != 3:
            raise ValueError(f"Expected (B, ch, T) or compatible 4D. Got {tuple(x.shape)}")
        B, ch, T = x.shape
        if ch != self.ch:
            raise ValueError(f"Expected ch={self.ch}, got {ch}")
        return x.unsqueeze(1)  # (B, 1, ch, T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a token sequence ``(B, dynamic_length, embed_dim)``.
        """
        x4 = self._to_4d(x)

        feats = [blk(x4) for blk in self.blocks]
        x_cat = torch.cat(feats, dim=-1)

        x_cat = self.bn(x_cat)
        x_m = self.merge_conv(x_cat)
        x_m = self.merge_act(x_m)
        x_m = self.merge_pool(x_m)

        x_m = x_m.squeeze(2).transpose(1, 2).contiguous()
        return x_m
