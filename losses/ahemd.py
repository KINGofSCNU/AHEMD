"""AHEMD task, logit, feature, and TPRA losses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def sequence_to_vector(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """
    Handles length mismatch by pooling: (B, L, E) -> (B, E).
    Used for Feature Loss Eq.(10).
    """
    if x.dim() != 3:
        raise ValueError(f"Expected (B,L,E). Got {tuple(x.shape)}")

    if mode == "mean":
        return x.mean(dim=1)
    elif mode == "max":
        return x.max(dim=1)[0]
    elif mode == "cls":
        return x[:, 0, :]
    else:
        raise ValueError(f"Unknown pool mode: {mode}")


def cosine_similarity_matrix(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Computes Eq.(8): A_ij = cosine(x_i, x_j).
    Args:
        v: (B, E) Feature vectors
    Returns:
        (B, B) Cosine similarity matrix with values in [-1, 1]
    """
    if v.dim() != 2:
        raise ValueError(f"Expected (B,E). Got {tuple(v.shape)}")

    # F.normalize computes v / max(norm(v), eps), handling the division safely
    v_norm = F.normalize(v, p=2, dim=1, eps=eps)  # (B, E)

    # Matrix multiplication: (B, E) @ (E, B) -> (B, B)
    return torch.mm(v_norm, v_norm.t())


@dataclass(frozen=True)
class DistillationWeights:
    """
    Weights for Eq.(11): L_s = L_CE + λ1*L_CE_distill? + λ2*L_KL + λ3*L_MSE + λ4*L_SIM

    NOTE: Paper Eq.(11) actually mixes notation slightly.
    Based on typical distillation and paper description:
    - lambda1: Hard Label CE (User task loss)
    - lambda2: KL Divergence (Logit distillation) [cite: 361]
    - lambda3: Feature MSE (Intermediate layer) [cite: 367]
    - lambda4: Similarity Matrix MSE [cite: 372]
    """
    lambda_ce: float = 1.0     # Task Loss
    lambda_kl: float = 0.1     # Eq.(9)
    lambda_mse: float = 5.0    # Eq.(10) Feature
    lambda_sim: float = 5.0    # Eq.(8) Relation (Similarity)


class AHEMDLoss(nn.Module):
    def __init__(
        self,
        weights: DistillationWeights | None = None,
        temperature: float = 6.0,
        pool_mode: str = "mean",
    ):
        super().__init__()
        self.w = weights if weights is not None else DistillationWeights()
        self.T = float(temperature)
        self.pool_mode = pool_mode

        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def kl_divergence(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """
        Eq.(9): KL Divergence for logit distillation.
        """
        # P_student = log_softmax(s / T)
        log_p_s = F.log_softmax(student_logits / self.T, dim=-1)
        # P_teacher = softmax(t / T)
        p_t = F.softmax(teacher_logits / self.T, dim=-1)

        # Note: 'batchmean' reduction is mathematically correct for KL
        loss = F.kl_div(log_p_s, p_t, reduction="batchmean")
        return loss * (self.T ** 2)

    def forward(
        self,
        student_logits: torch.Tensor,     # (B, C)
        teacher_logits: torch.Tensor,     # (B, C)
        Fs: torch.Tensor,                 # (B, L_e, E) TEN feature
        Ft: torch.Tensor,                 # (B, L_o, E) SON NCM feature
        y: torch.Tensor,                  # (B,) Ground Truth
        *,
        detach_oracle: bool = True,
    ) -> Dict[str, torch.Tensor]:

        # 1. Classification Loss (Hard Label)
        l_ce = self.ce_loss(student_logits, y)

        oracle_logits = teacher_logits.detach() if detach_oracle else teacher_logits
        l_kl = self.kl_divergence(student_logits, oracle_logits)

        # Pre-process features for MSE & Sim
        oracle_features = Ft.detach() if detach_oracle else Ft
        ft_vec = sequence_to_vector(oracle_features, mode=self.pool_mode)
        fs_vec = sequence_to_vector(Fs, mode=self.pool_mode)           # (B, E)

        # 3. Intermediate Feature Loss (MSE) - Eq.(10) [cite: 367]
        l_mse = self.mse_loss(fs_vec, ft_vec)

        # 4. Similarity Relation Loss (Matrix MSE) - Eq.(8) + Eq.(11) part [cite: 372]
        # Calculate cosine similarity matrices
        A_t = cosine_similarity_matrix(ft_vec) # (B, B) target
        A_s = cosine_similarity_matrix(fs_vec) # (B, B) student
        l_sim = self.mse_loss(A_s, A_t)

        # Total Loss Eq.(11) [cite: 370-372]
        # L = λ1*L_CE + λ2*L_KL + λ3*L_MSE + λ4*L_SIM
        total = (
            self.w.lambda_ce * l_ce +
            self.w.lambda_kl * l_kl +
            self.w.lambda_mse * l_mse +
            self.w.lambda_sim * l_sim
        )

        return {
            "total": total,
            "loss_ce": l_ce.detach(),
            "loss_kl": l_kl.detach(),
            "loss_mse": l_mse.detach(),
            "loss_sim": l_sim.detach(),
        }


# Compatibility aliases for pre-cleanup scripts and checkpoints.
DistillWeights = DistillationWeights
CMEKDLoss = AHEMDLoss

# Sanity Check
if __name__ == "__main__":
    B, C = 4, 2
    loss_fn = AHEMDLoss()

    s_logits = torch.randn(B, C, requires_grad=True)
    t_logits = torch.randn(B, C)
    Fs = torch.randn(B, 63, 15, requires_grad=True)
    Ft = torch.randn(B, 89, 15) # Assuming updated dim=-1 logic
    y = torch.tensor([0, 1, 0, 1])

    ret = loss_fn(s_logits, t_logits, Fs, Ft, y)
    print("Total Loss:", ret["total"].item())
    ret["total"].backward()
    print("Backward pass successful.")
