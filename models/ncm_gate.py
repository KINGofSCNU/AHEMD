"""Gating block used inside the Neuro-Coupling Module."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class NeuroCouplingGate(nn.Module):
    """
    Gating block inside the paper's Neuro-Coupling Module (NCM).

    Input -> FC -> BN -> ReLU -> FC -> BN -> SoftSign -> Hadamard gate.
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.bn1 = nn.BatchNorm1d(input_dim)

        self.fc2 = nn.Linear(input_dim, input_dim)
        self.bn2 = nn.BatchNorm1d(input_dim)

    def _bn(self, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, E) -> BN expects (B, E, L)
        x = x.transpose(1, 2)
        x = bn(x)
        x = x.transpose(1, 2)
        return x

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, L, input_dim), normally 30 after EEG/fNIRS concatenation.
        returns:
          out: (B, L, input_dim)
          score: (B, L, input_dim)
        """
        s = self.fc1(x)
        s = self._bn(self.bn1, s)
        s = F.relu(s)

        s = self.fc2(s)
        s = self._bn(self.bn2, s)
        score = F.softsign(s)

        out = x * score
        return out, score


# Backward-compatible name used by historical checkpoints/scripts.
InteractivityExtractor = NeuroCouplingGate
