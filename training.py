"""Training primitives shared by the AHEMD entry points."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call

from losses import AHEMDLoss


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_state_dict(path: str | Path, device: torch.device) -> Mapping[str, torch.Tensor]:
    """Load either a raw state dict or a checkpoint containing one."""

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0 compatibility
        checkpoint = torch.load(path, map_location=device)
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if "student_state_dict" in checkpoint:
        return checkpoint["student_state_dict"]
    return checkpoint


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    modality: str,
) -> dict[str, object]:
    """Evaluate SON, TEN, or a unimodal oracle and return raw predictions."""

    model.eval()
    labels: list[int] = []
    predictions: list[int] = []
    for eeg, fnirs, target in loader:
        eeg = eeg.to(device, non_blocking=True)
        fnirs = fnirs.to(device, non_blocking=True)
        if modality == "both":
            output = model(eeg, fnirs)
        elif modality == "eeg":
            output = model(eeg)
        elif modality == "fnirs":
            output = model(fnirs)
        else:
            raise ValueError(f"Unknown modality {modality!r}")
        predictions.extend(output["logits"].argmax(dim=1).cpu().tolist())
        labels.extend(target.tolist())
    return {"labels": labels, "predictions": predictions}


def train_oracle_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    modality: str,
    *,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    count = 0
    for eeg, fnirs, target in loader:
        eeg = eeg.to(device, non_blocking=True)
        fnirs = fnirs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if modality == "both":
            output = model(eeg, fnirs)
        elif modality == "eeg":
            output = model(eeg)
        elif modality == "fnirs":
            output = model(fnirs)
        else:
            raise ValueError(f"Unknown modality {modality!r}")

        loss = criterion(output["logits"], target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = len(target)
        loss_sum += float(loss.detach()) * batch_size
        correct += int((output["logits"].argmax(dim=1) == target).sum())
        count += batch_size
    return {"loss": loss_sum / count, "accuracy": correct / count}


def train_edge_epoch(
    oracle: nn.Module,
    edge: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: AHEMDLoss,
    device: torch.device,
    *,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Conventional Oracle-to-Edge teaching stage."""

    oracle.eval()
    edge.train()
    totals = {"total": 0.0, "ce": 0.0, "kl": 0.0, "mse": 0.0, "sim": 0.0}
    correct = 0
    count = 0
    batches = 0
    for eeg, fnirs, target in loader:
        eeg = eeg.to(device, non_blocking=True)
        fnirs = fnirs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.no_grad():
            oracle_output = oracle(eeg, fnirs)
        edge_output = edge(fnirs)
        losses = loss_fn(
            student_logits=edge_output["logits"],
            teacher_logits=oracle_output["logits"],
            Fs=edge_output["edge_features"],
            Ft=oracle_output["oracle_features"],
            y=target,
        )

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(edge.parameters(), grad_clip)
        optimizer.step()

        totals["total"] += float(losses["total"].detach())
        for name in ("ce", "kl", "mse", "sim"):
            totals[name] += float(losses[f"loss_{name}"])
        correct += int((edge_output["logits"].argmax(dim=1) == target).sum())
        count += len(target)
        batches += 1
    return {
        **{name: value / batches for name, value in totals.items()},
        "accuracy": correct / count,
    }


def target_aware_feedback_step(
    oracle: nn.Module,
    edge: nn.Module,
    eeg: torch.Tensor,
    fnirs: torch.Tensor,
    target: torch.Tensor,
    oracle_optimizer: torch.optim.Optimizer,
    loss_fn: AHEMDLoss,
    *,
    inner_lr: float,
    oracle_ce_weight: float = 1.0,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Perform one differentiable Temporary-TEN feedback update.

    The temporary TEN parameters are updated functionally, so its post-update
    classification loss retains a meta-gradient to the SON outputs used in the
    simulated distillation step. This is the gradient path missing from the
    original scripts.
    """

    oracle.train()
    edge.train()
    temp_params = {
        name: parameter.detach().clone().requires_grad_(True)
        for name, parameter in edge.named_parameters()
    }
    temp_buffers = {
        name: buffer.detach().clone() for name, buffer in edge.named_buffers()
    }

    oracle_output = oracle(eeg, fnirs)
    temp_output = functional_call(edge, (temp_params, temp_buffers), (fnirs,))
    inner_losses = loss_fn(
        student_logits=temp_output["logits"],
        teacher_logits=oracle_output["logits"],
        Fs=temp_output["edge_features"],
        Ft=oracle_output["oracle_features"],
        y=target,
        detach_oracle=False,
    )
    inner_gradients = torch.autograd.grad(
        inner_losses["total"],
        tuple(temp_params.values()),
        create_graph=True,
    )
    updated_params = {
        name: parameter - inner_lr * gradient
        for (name, parameter), gradient in zip(
            temp_params.items(), inner_gradients
        )
    }
    updated_output = functional_call(
        edge,
        (updated_params, temp_buffers),
        (fnirs,),
    )

    temporary_edge_ce = nn.functional.cross_entropy(
        updated_output["logits"], target
    )
    oracle_ce = nn.functional.cross_entropy(oracle_output["logits"], target)
    outer_loss = temporary_edge_ce + oracle_ce_weight * oracle_ce

    oracle_optimizer.zero_grad(set_to_none=True)
    outer_loss.backward()
    gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(oracle.parameters(), grad_clip)
    )
    oracle_optimizer.step()
    return {
        "outer_loss": float(outer_loss.detach()),
        "temporary_edge_ce": float(temporary_edge_ce.detach()),
        "oracle_ce": float(oracle_ce.detach()),
        "oracle_gradient_norm": gradient_norm,
    }


def run_feedback_epoch(
    oracle: nn.Module,
    edge: nn.Module,
    loader,
    oracle_optimizer: torch.optim.Optimizer,
    loss_fn: AHEMDLoss,
    device: torch.device,
    *,
    rounds: int,
    inner_lr: float,
    oracle_ce_weight: float = 1.0,
) -> dict[str, float]:
    """Run target-aware feedback only on training subjects."""

    totals = {
        "outer_loss": 0.0,
        "temporary_edge_ce": 0.0,
        "oracle_ce": 0.0,
        "oracle_gradient_norm": 0.0,
    }
    steps = 0
    for eeg, fnirs, target in loader:
        eeg = eeg.to(device, non_blocking=True)
        fnirs = fnirs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        for _ in range(rounds):
            metrics = target_aware_feedback_step(
                oracle,
                edge,
                eeg,
                fnirs,
                target,
                oracle_optimizer,
                loss_fn,
                inner_lr=inner_lr,
                oracle_ce_weight=oracle_ce_weight,
            )
            for name, value in metrics.items():
                totals[name] += value
            steps += 1
    return {name: value / steps for name, value in totals.items()}
