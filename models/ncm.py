"""Neuro-Coupling Module (NCM)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .ncm_gate import NeuroCouplingGate


class NeuroCouplingModule(nn.Module):
    """
    Paper NCM operating on two adjacent EEG/fNIRS feature levels.

    The internal attribute names are retained so the published checkpoints
    remain loadable.
    """
    def __init__(self, embed_dim: int = 15, use_fuse_proj: bool = True):
        super().__init__()
        self.use_fuse_proj = use_fuse_proj

        self.ie1 = NeuroCouplingGate(input_dim=embed_dim * 2)
        self.ie2 = NeuroCouplingGate(input_dim=embed_dim * 2)

        if use_fuse_proj:
            self.fuse_proj = nn.Linear(embed_dim * 2, embed_dim)

    def forward(
        self,
        eeg_1: torch.Tensor,
        fnirs_1: torch.Tensor,
        eeg_2: torch.Tensor,
        fnirs_2: torch.Tensor,
    ) -> dict:

        x13 = torch.cat([fnirs_1, eeg_1], dim=-1)
        x24 = torch.cat([fnirs_2, eeg_2], dim=-1)

        out13, score13 = self.ie1(x13)
        out24, score24 = self.ie2(x24)

        ncm_feature = out13 + out24

        if self.use_fuse_proj:
            ncm_feature = self.fuse_proj(ncm_feature)

        return {
            "imf_13": out13,
            "score_13": score13,
            "imf_24": out24,
            "score_24": score24,
            "ncm_feature": ncm_feature,
            # Historical output key.
            "imf_feature": ncm_feature,
        }


# Backward-compatible name used by historical imports.
IMFModule = NeuroCouplingModule
