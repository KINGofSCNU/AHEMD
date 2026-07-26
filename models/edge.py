"""Target Edge Network (TEN)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerEncoderBlock


class EdgeCNNExtractor(nn.Module):
    """
    TEN CNN extractor for multi-channel fNIRS input.
    """
    def __init__(
        self,
        input_ch: int = 72,
        embed_dim: int = 15,
        leaky_slope: float = 0.01,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_ch = input_ch

        # Temporal Convolution
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(1, 3),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
        )
        self.act = nn.LeakyReLU(negative_slope=leaky_slope, inplace=True)
        self.pool = nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8))

        # Channel Merge Layer
        self.merge_conv = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=(input_ch, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=True,
        )

        self.bn = nn.BatchNorm2d(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, channels, dynamic_time)
        """
        if x.dim() != 3:
            raise ValueError(
                f"Expected fNIRS input (B, C, T), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.input_ch:
            raise ValueError(
                f"Expected {self.input_ch} fNIRS channels, got {x.shape[1]}"
            )
        x = x.unsqueeze(1)

        x = self.conv(x)        # (B, 15, ch, 510)
        x = self.act(x)
        x = self.pool(x)
        x = self.merge_conv(x)
        x = self.bn(x)
        x = self.drop(x)

        x = x.squeeze(2).transpose(1, 2).contiguous()
        return x


class TargetEdgeNetwork(nn.Module):
    """
    Unimodal fNIRS Target Edge Network (TEN) from the paper.
    """
    def __init__(
        self,
        gsr_ch: int | None = None,
        embed_dim: int = 15,
        num_heads: int = 8,
        head_dim: int = 15,
        dropout_tf: float = 0.1,
        ffn_dim: int = 15,
        norm_type: str = "batch",
        num_classes: int = 2,
        *,
        fnirs_ch: int | None = None,
    ):
        super().__init__()
        if gsr_ch is None and fnirs_ch is None:
            fnirs_ch = 72
        elif fnirs_ch is None:
            fnirs_ch = gsr_ch
        elif gsr_ch is not None and gsr_ch != fnirs_ch:
            raise ValueError(
                f"Conflicting fNIRS channel counts: gsr_ch={gsr_ch}, "
                f"fnirs_ch={fnirs_ch}"
            )
        assert fnirs_ch is not None
        self.embed_dim = embed_dim

        # CNN Extractor
        self.cnn = EdgeCNNExtractor(
            input_ch=fnirs_ch,
            embed_dim=embed_dim,
            dropout=0.25,
        )

        # Transformer Encoder
        self.transformer = TransformerEncoderBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout_tf,
            ffn_dim=ffn_dim,
            norm_type=norm_type,
        )

        # Classifier
        self.fc30 = nn.Linear(embed_dim, 30)
        self.fc_out = nn.Linear(30, num_classes)

    def forward(self, fnirs: torch.Tensor) -> dict:
        """
        fnirs: (B, fnirs_ch, time)

        Returns dict:
            logits      (B, C)
            probs       (B, C)
            edge_features (B, dynamic_length, 15)
            feat_pooled (B, 15)
            cnn_feat      (B, dynamic_length, 15)
        """
        # CNN 提取
        cnn_feat = self.cnn(fnirs)

        # Transformer 编码
        edge_features = self.transformer(cnn_feat)

        # 分类
        pooled = edge_features.mean(dim=1)
        h = F.silu(pooled)
        h = self.fc30(h)                    # (B, 30)
        logits = self.fc_out(h)             # (B, C)
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "edge_features": edge_features,
            "Fs": edge_features,
            "feat_pooled": pooled,
            "cnn_feat": cnn_feat,
        }


# Backward-compatible name used by historical scripts.
EmotionNetStudent = TargetEdgeNetwork
StudentCNNExtractor = EdgeCNNExtractor


# -----------------------
# 测试代码
# -----------------------
if __name__ == "__main__":
    B = 4
    nirs_ch = 72
    fnirs = torch.randn(B, nirs_ch, 500)

    model = TargetEdgeNetwork(fnirs_ch=nirs_ch)
    out = model(fnirs)

    print("✅ Test Results:")
    print(f"  Input shape:  {fnirs.shape}")
    print(f"  Logits:       {out['logits'].shape}")        # (4, 2)
    print(f"  Fs:           {out['Fs'].shape}")
    print(f"  feat_pooled:  {out['feat_pooled'].shape}")   # (4, 15)

    # 测试梯度反向传播
    loss = out["logits"].sum() + out["Fs"].sum()
    loss.backward()
    print("✅ Backward pass successful!")
