"""Single-modality oracle used for paper variants V4 and V5."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .extractor import MultiScaleCNNExtractor
from .transformer import TransformerEncoderBlock


class UnimodalOracleNetwork(nn.Module):
    """
    Single-modality oracle corresponding to V4/V5.

    Args:
        modality : "fnirs" → Variant 4
                   "eeg"   → Variant 5
        ch       : 该模态的通道数
        seq_len  : compatibility argument; convolution supports dynamic length
    """

    def __init__(
        self,
        modality: str,
        ch: int,                # 对应模态的通道数
        seq_len: int = 512,
        embed_dim: int = 15,
        num_heads: int = 8,
        head_dim: int = 15,
        dropout: float = 0.5,
        ffn_dim: int = 15,
        norm_type: str = "batch",
        num_classes: int = 2,
    ):
        super().__init__()

        modality = modality.lower()
        if modality == "gsr":
            modality = "fnirs"
        if modality not in ("fnirs", "eeg"):
            raise ValueError(
                f"modality must be 'fnirs' or 'eeg', got '{modality}'"
            )
        self.modality = modality
        self.embed_dim = embed_dim

        self.extractor = MultiScaleCNNExtractor(
            ch=ch, seq_len=seq_len, embed_dim=embed_dim
        )

        def make_enc():
            return TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                dropout=dropout,
                ffn_dim=ffn_dim,
                norm_type=norm_type,
            )

        self.t1 = make_enc()
        self.t2 = make_enc()
        self.t3 = make_enc()

        self.fc30 = nn.Linear(embed_dim, 30)
        self.fc_out = nn.Linear(30, num_classes)

    def forward(self, x: torch.Tensor) -> dict:
        """
        x : 单模态输入张量 (B, ch, seq_len)

        调用时直接传对应模态的数据：
          Variant 4: forward(fnirs)
          Variant 5: forward(eeg)
        """
        feat = self.extractor(x)

        h = self.t1(feat)
        h = self.t2(h)
        h = self.t3(h)

        # Classifier
        pooled = h.mean(dim=1)     # (B, 15)
        out = F.silu(pooled)
        out = self.fc30(out)       # (B, 30)
        logits = self.fc_out(out)  # (B, num_classes)
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "oracle_features": h,
            "Ft": h,
            "feat_pooled": pooled,
        }


# Backward-compatible name used by historical scripts.
EmotionNetTeacherUnimodal = UnimodalOracleNetwork


# -----------------------
# 测试代码
# -----------------------
if __name__ == "__main__":
    B = 4

    # Variant 4: fNIRS only
    model_v4 = UnimodalOracleNetwork(modality="fnirs", ch=102)
    fnirs = torch.randn(B, 102, 500)
    out = model_v4(fnirs)
    print(f"Variant 4 (fNIRS-only): logits={out['logits'].shape}, Ft={out['Ft'].shape}")

    # Variant 5: EEG only
    model_v5 = UnimodalOracleNetwork(modality="eeg", ch=64)
    eeg = torch.randn(B, 64, 500)
    out = model_v5(eeg)
    print(f"Variant 5 (EEG-only): logits={out['logits'].shape}, Ft={out['Ft'].shape}")
