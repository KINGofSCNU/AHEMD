"""Train AHEMD distillation variants V1-V3."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import REPO_ROOT, get_dataset_config
from data_loader import build_dataloaders
from losses import AHEMDLoss, DistillationWeights
from models import SourceOracleNetwork, TargetEdgeNetwork
from training import (
    evaluate_model,
    load_state_dict,
    run_feedback_epoch,
    set_seed,
    train_edge_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("MIND", "HYGRIP"), required=True)
    parser.add_argument("--variant", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--oracle-checkpoint", type=Path)
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--teaching-epochs", type=int)
    parser.add_argument("--feedback-rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--protocol",
        choices=("corrected", "published"),
        default="corrected",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def variant_settings(
    variant: int,
    cfg,
) -> tuple[DistillationWeights, bool]:
    full = DistillationWeights(
        lambda_ce=cfg.lambda_ce,
        lambda_kl=cfg.lambda_kl,
        lambda_mse=cfg.lambda_mse,
        lambda_sim=cfg.lambda_sim,
    )
    if variant == 1:
        return (
            DistillationWeights(
                lambda_ce=cfg.lambda_ce,
                lambda_kl=cfg.lambda_kl,
                lambda_mse=0.0,
                lambda_sim=0.0,
            ),
            True,
        )
    if variant == 2:
        return full, False
    return full, True


def main() -> None:
    args = parse_args()
    cfg = get_dataset_config(args.dataset)
    seed = cfg.train_seed if args.seed is None else args.seed
    cycles = cfg.distill_cycles if args.cycles is None else args.cycles
    teaching_epochs = (
        cfg.teaching_epochs
        if args.teaching_epochs is None
        else args.teaching_epochs
    )
    feedback_rounds = (
        cfg.feedback_rounds
        if args.feedback_rounds is None
        else args.feedback_rounds
    )
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(seed)
    train_loader, heldout_loader, split = build_dataloaders(
        cfg.name,
        batch_size=cfg.distill_batch_size,
        protocol=args.protocol,
        num_workers=args.num_workers,
        loader_seed=seed,
    )

    oracle = SourceOracleNetwork(
        eeg_ch=cfg.eeg_channels,
        fnirs_ch=cfg.fnirs_channels,
        num_classes=cfg.num_classes,
    ).to(device)
    edge = TargetEdgeNetwork(
        fnirs_ch=cfg.fnirs_channels,
        num_classes=cfg.num_classes,
    ).to(device)
    oracle_checkpoint = args.oracle_checkpoint or cfg.reported_oracle_checkpoint
    if not oracle_checkpoint.exists():
        raise FileNotFoundError(
            f"Oracle checkpoint not found: {oracle_checkpoint}. "
            "Run train_oracle.py --variant 6 or provide --oracle-checkpoint."
        )
    oracle.load_state_dict(load_state_dict(oracle_checkpoint, device))

    weights, use_feedback = variant_settings(args.variant, cfg)
    loss_fn = AHEMDLoss(weights=weights, temperature=6.0).to(device)
    edge_optimizer = torch.optim.Adam(
        edge.parameters(),
        lr=cfg.edge_lr,
        weight_decay=cfg.weight_decay,
    )
    oracle_optimizer = (
        torch.optim.Adam(oracle.parameters(), lr=cfg.oracle_feedback_lr)
        if use_feedback
        else None
    )
    if not use_feedback:
        for parameter in oracle.parameters():
            parameter.requires_grad_(False)

    output = args.output or (
        REPO_ROOT
        / "checkpoints"
        / "runs"
        / f"v{args.variant}_{cfg.name.lower()}_seed{seed}.pth"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"AHEMD V{args.variant} | dataset={cfg.name} | seed={seed} | "
        f"protocol={args.protocol} | feedback={use_feedback} | device={device}"
    )
    print(
        f"train_subjects={list(split.train_subjects)} | "
        f"heldout_subjects={list(split.heldout_subjects)} | "
        f"train={split.train_samples} heldout={split.heldout_samples}"
    )

    best_accuracy = -1.0
    for cycle in range(1, cycles + 1):
        for epoch in range(1, teaching_epochs + 1):
            metrics = train_edge_epoch(
                oracle,
                edge,
                train_loader,
                edge_optimizer,
                loss_fn,
                device,
            )
            print(
                f"cycle={cycle:02d}/{cycles} teach={epoch:02d}/"
                f"{teaching_epochs} loss={metrics['total']:.4f} "
                f"acc={metrics['accuracy']:.4f}"
            )

        if use_feedback:
            assert oracle_optimizer is not None
            feedback = run_feedback_epoch(
                oracle,
                edge,
                # Training subjects only: no held-out label leakage.
                train_loader,
                oracle_optimizer,
                loss_fn,
                device,
                rounds=feedback_rounds,
                inner_lr=cfg.edge_lr,
            )
            print(
                f"cycle={cycle:02d} feedback_outer="
                f"{feedback['outer_loss']:.4f} meta_grad_norm="
                f"{feedback['oracle_gradient_norm']:.4f}"
            )

        evaluation = evaluate_model(edge, heldout_loader, device, "fnirs")
        labels = torch.tensor(evaluation["labels"])
        predictions = torch.tensor(evaluation["predictions"])
        accuracy = float((labels == predictions).float().mean())
        print(f"cycle={cycle:02d} heldout_acc={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "model_state_dict": edge.state_dict(),
                    "oracle_state_dict": (
                        oracle.state_dict() if use_feedback else None
                    ),
                    "dataset": cfg.name,
                    "variant": args.variant,
                    "seed": seed,
                    "protocol": args.protocol,
                    "split_seed": split.split_seed,
                    "heldout_subjects": split.heldout_subjects,
                    "best_heldout_accuracy": best_accuracy,
                    "cycle": cycle,
                },
                output,
            )
    print(f"best_heldout_accuracy={best_accuracy:.4f} checkpoint={output}")


if __name__ == "__main__":
    main()
