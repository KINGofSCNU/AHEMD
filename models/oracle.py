"""Source Oracle Network (SON)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .extractor import MultiScaleCNNExtractor
from .transformer import TransformerEncoderBlock
from .ncm import NeuroCouplingModule


class SourceOracleNetwork(nn.Module):
    """Dual-stream EEG/fNIRS Source Oracle Network (SON)."""

    def __init__(
        self,
        eeg_ch: int = 30,
        gsr_ch: int | None = None,
        seq_len: int = 512,
        embed_dim: int = 15,
        num_heads: int = 8,
        head_dim: int = 15,
        dropout: float = 0.5,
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

        # Extractors (Table 1)
        # The extractor accepts input shaped as (batch, channels, time).
        self.eeg_extractor = MultiScaleCNNExtractor(ch=eeg_ch, seq_len=seq_len, embed_dim=embed_dim)
        # Attribute name retained for compatibility with published checkpoints.
        self.gsr_extractor = MultiScaleCNNExtractor(
            ch=fnirs_ch, seq_len=seq_len, embed_dim=embed_dim
        )

        # 3 Transformer encoders per modality (same block repeated; Table 1 describes one)
        def make_enc():
            return TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                dropout=dropout,
                ffn_dim=ffn_dim,
                norm_type=norm_type,
            )

        self.eeg_t1, self.eeg_t2, self.eeg_t3 = make_enc(), make_enc(), make_enc()
        self.gsr_t1, self.gsr_t2, self.gsr_t3 = make_enc(), make_enc(), make_enc()

        # Three NCM stages. Attribute names retain checkpoint compatibility.
        self.imf01 = NeuroCouplingModule(embed_dim=embed_dim, use_fuse_proj=True)
        self.imf12 = NeuroCouplingModule(embed_dim=embed_dim, use_fuse_proj=True)
        self.imf23 = NeuroCouplingModule(embed_dim=embed_dim, use_fuse_proj=True)

        # Classifier (Table 1)
        self.fc30 = nn.Linear(embed_dim, 30)
        self.fc_out = nn.Linear(30, num_classes)

    def forward(self, eeg: torch.Tensor, fnirs: torch.Tensor) -> dict:
        """
        Inputs are ``(batch, channels, time)``. Time length is dynamic:
        500 for the processed MIND arrays and 256 for HYGRIP.
        """
        eeg0 = self.eeg_extractor(eeg)
        fnirs0 = self.gsr_extractor(fnirs)

        eeg_1 = self.eeg_t1(eeg0)
        fnirs_1 = self.gsr_t1(fnirs0)

        eeg_2 = self.eeg_t2(eeg_1)
        fnirs_2 = self.gsr_t2(fnirs_1)

        eeg_3 = self.eeg_t3(eeg_2)
        fnirs_3 = self.gsr_t3(fnirs_2)

        ncm01 = self.imf01(eeg0, fnirs0, eeg_1, fnirs_1)["ncm_feature"]
        ncm12 = self.imf12(eeg_1, fnirs_1, eeg_2, fnirs_2)["ncm_feature"]
        ncm23 = self.imf23(eeg_2, fnirs_2, eeg_3, fnirs_3)["ncm_feature"]
        oracle_features = ncm01 + ncm12 + ncm23

        pooled = oracle_features.mean(dim=1)
        h = F.silu(pooled)
        h = self.fc30(h)
        logits = self.fc_out(h)
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "oracle_features": oracle_features,
            "Ft": oracle_features,
            "eeg_1": eeg_1, "eeg_2": eeg_2, "eeg_3": eeg_3,
            "fnirs_1": fnirs_1, "fnirs_2": fnirs_2, "fnirs_3": fnirs_3,
            # Historical keys.
            "gsr_1": fnirs_1, "gsr_2": fnirs_2, "gsr_3": fnirs_3,
        }


# Backward-compatible name used by historical scripts.
EmotionNetTeacher = SourceOracleNetwork
