# models/transformer.py
# PyTorch 2.5.1 compatible
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Norm(nn.Module):
    """
    Normalization operating on (B, L, E).
    - "batch": BatchNorm1d over E, applied as BN on (B, E, L)
    - "layer": LayerNorm over E, applied on (B, L, E)
    Paper text mentions batch normalization inside transformer encoder, so default="batch".
    """
    def __init__(self, embed_dim: int, norm_type: str = "batch"):
        super().__init__()
        norm_type = norm_type.lower()
        self.norm_type = norm_type

        if norm_type == "batch":
            self.bn = nn.BatchNorm1d(embed_dim)
        elif norm_type == "layer":
            self.ln = nn.LayerNorm(embed_dim)
        else:
            raise ValueError(f"Unknown norm_type={norm_type}. Use 'batch' or 'layer'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, E)
        if self.norm_type == "batch":
            x = x.transpose(1, 2)  # (B, E, L)
            x = self.bn(x)
            x = x.transpose(1, 2)  # (B, L, E)
            return x
        else:
            return self.ln(x)


class TFStyleMultiHeadAttention(nn.Module):
    """
    TensorFlow/Keras-style MultiHeadAttention:
    - num_heads and head_dim are explicit
    - input embedding dim does NOT need to be divisible by num_heads
    - projects Q/K/V to (num_heads * head_dim), does attention, then projects back to embed_dim_out
    """
    def __init__(
        self,
        embed_dim_in: int,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
        embed_dim_out: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()
        if num_heads <= 0 or head_dim <= 0:
            raise ValueError("num_heads and head_dim must be positive integers.")

        self.embed_dim_in = embed_dim_in
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.embed_dim_out = embed_dim_out if embed_dim_out is not None else embed_dim_in

        # Separate projections like Keras Dense layers
        self.q_proj = nn.Linear(embed_dim_in, self.inner_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim_in, self.inner_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim_in, self.inner_dim, bias=bias)

        self.out_proj = nn.Linear(self.inner_dim, self.embed_dim_out, bias=bias)
        self.attn_drop = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, inner_dim) -> (B, H, L, D)
        """
        B, L, _ = x.shape
        x = x.view(B, L, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # (B, H, L, D)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x: (B, L, E_in)
        key_padding_mask: (B, L) bool, True means "mask out" this token (optional)
        attn_mask: (L, L) or (B, L, L). Can be:
          - bool mask: True means "mask out"
          - float/additive mask: add to attention scores (e.g., -inf on masked positions)
        Returns:
          out: (B, L, E_out)
          weights: (B, L, L) average across heads if need_weights=True else None
        """
        if x.dim() != 3:
            raise ValueError(f"x must be 3D (B, L, E). Got shape {tuple(x.shape)}.")

        B, L, _ = x.shape

        q = self._split_heads(self.q_proj(x))  # (B, H, L, D)
        k = self._split_heads(self.k_proj(x))  # (B, H, L, D)
        v = self._split_heads(self.v_proj(x))  # (B, H, L, D)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, L, L)

        # attn_mask
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                # bool mask True => mask out
                if attn_mask.dim() == 2:  # (L, L)
                    scores = scores.masked_fill(attn_mask[None, None, :, :], float("-inf"))
                elif attn_mask.dim() == 3:  # (B, L, L)
                    scores = scores.masked_fill(attn_mask[:, None, :, :], float("-inf"))
                else:
                    raise ValueError("bool attn_mask must be (L,L) or (B,L,L)")
            else:
                # additive mask (float)
                if attn_mask.dim() == 2:  # (L, L)
                    scores = scores + attn_mask[None, None, :, :]
                elif attn_mask.dim() == 3:  # (B, L, L)
                    scores = scores + attn_mask[:, None, :, :]
                else:
                    raise ValueError("additive attn_mask must be (L,L) or (B,L,L)")

        # key_padding_mask
        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, L):
                raise ValueError(
                    f"key_padding_mask must be (B,L) = ({B},{L}). "
                    f"Got {tuple(key_padding_mask.shape)}."
                )
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # (B, H, L, D)

        # Merge heads: (B, L, H*D)
        out = out.transpose(1, 2).contiguous().view(B, L, self.inner_dim)
        out = self.out_proj(out)  # (B, L, E_out)

        if need_weights:
            return out, attn.mean(dim=1)  # (B, L, L)
        return out, None


class TransformerEncoderBlock(nn.Module):
    """
    Fig.4 encoder block:
    - Self-attention (Multi-Head)
    - Dropout
    - Residual + Norm
    - FFN: FC -> ReLU -> FC
    - Dropout
    - Residual + Norm

    Defaults chosen to match paper tables semantics:
    - embed_dim=15
    - num_heads=8
    - head_dim=15   (TF-style: attention inner_dim = 8*15=120)
    - dropout=0.1
    - ffn_dim=15
    - norm_type="batch"
    """
    def __init__(
        self,
        embed_dim: int = 15,
        num_heads: int = 8,
        head_dim: int = 15,
        dropout: float = 0.1,
        ffn_dim: int = 15,
        norm_type: str = "batch",
    ):
        super().__init__()

        self.mha = TFStyleMultiHeadAttention(
            embed_dim_in=embed_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
            embed_dim_out=embed_dim,  # project back to embed_dim
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = _Norm(embed_dim, norm_type=norm_type)

        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.drop2 = nn.Dropout(dropout)
        self.norm2 = _Norm(embed_dim, norm_type=norm_type)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention
        attn_out, _ = self.mha(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = self.norm1(x)

        # FFN
        f = self.fc2(F.relu(self.fc1(x)))
        x = x + self.drop2(f)
        x = self.norm2(x)
        return x


class TransformerEncoder(nn.Module):
    """
    Stack N TransformerEncoderBlocks.
    SON uses three blocks per modality; TEN uses one.
    """
    def __init__(
        self,
        depth: int,
        embed_dim: int = 15,
        num_heads: int = 8,
        head_dim: int = 15,
        dropout: float = 0.1,
        ffn_dim: int = 15,
        norm_type: str = "batch",
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be a positive integer.")

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                dropout=dropout,
                ffn_dim=ffn_dim,
                norm_type=norm_type,
            )
            for _ in range(depth)
        ])

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return x


# -----------------------
# Quick sanity test
# -----------------------
if __name__ == "__main__":
    B, L, E = 4, 63, 15
    x = torch.randn(B, L, E)
    enc = TransformerEncoder(depth=3, embed_dim=15, num_heads=8, head_dim=15, dropout=0.1, ffn_dim=15, norm_type="batch")
    y = enc(x)
    print("x:", x.shape, "y:", y.shape)  # expect (4,63,15) -> (4,63,15)
