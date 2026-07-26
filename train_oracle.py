"""Train the Source Oracle Network and modality ablations (V4-V6)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import REPO_ROOT, get_dataset_config
from data_loader import build_dataloaders
from models import SourceOracleNetwork, UnimodalOracleNetwork
from training import evaluate_model, set_seed, train_oracle_epoch


VARIANTS = {
    4: ("fnirs", "fNIRS-only oracle"),
    5: ("eeg", "EEG-only oracle"),
    6: ("both", "dual-stream SON with NCM"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("MIND", "HYGRIP"), required=True)
    parser.add_argument("--variant", type=int, choices=VARIANTS, default=6)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--protocol",
        choices=("corrected", "published"),
        default="corrected",
        help="Corrected excludes offline-augmented HYGRIP held-out copies.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_dataset_config(args.dataset)
    seed = cfg.train_seed if args.seed is None else args.seed
    epochs = cfg.oracle_epochs if args.epochs is None else args.epochs
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(seed)
    train_loader, heldout_loader, split = build_dataloaders(
        cfg.name,
        batch_size=cfg.oracle_batch_size,
        protocol=args.protocol,
        num_workers=args.num_workers,
        loader_seed=seed,
    )

    modality, description = VARIANTS[args.variant]
    if modality == "both":
        model = SourceOracleNetwork(
            eeg_ch=cfg.eeg_channels,
            fnirs_ch=cfg.fnirs_channels,
            num_classes=cfg.num_classes,
        )
    else:
        channels = (
            cfg.eeg_channels if modality == "eeg" else cfg.fnirs_channels
        )
        model = UnimodalOracleNetwork(
            modality=modality,
            ch=channels,
            num_classes=cfg.num_classes,
        )
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.oracle_lr,
        weight_decay=cfg.weight_decay,
    )
    output = args.output or (
        REPO_ROOT
        / "checkpoints"
        / "runs"
        / f"v{args.variant}_{cfg.name.lower()}_seed{seed}.pth"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"{description} | dataset={cfg.name} | seed={seed} | "
        f"protocol={args.protocol} | device={device}"
    )
    print(
        f"train_subjects={list(split.train_subjects)} | "
        f"heldout_subjects={list(split.heldout_subjects)} | "
        f"train={split.train_samples} heldout={split.heldout_samples}"
    )
    best_accuracy = -1.0
    for epoch in range(1, epochs + 1):
        train_metrics = train_oracle_epoch(
            model, train_loader, optimizer, device, modality
        )
        evaluation = evaluate_model(model, heldout_loader, device, modality)
        labels = torch.tensor(evaluation["labels"])
        predictions = torch.tensor(evaluation["predictions"])
        heldout_accuracy = float((labels == predictions).float().mean())
        print(
            f"epoch={epoch:03d}/{epochs} "
            f"loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"heldout_acc={heldout_accuracy:.4f}"
        )
        if heldout_accuracy > best_accuracy:
            best_accuracy = heldout_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": cfg.name,
                    "variant": args.variant,
                    "seed": seed,
                    "protocol": args.protocol,
                    "split_seed": split.split_seed,
                    "heldout_subjects": split.heldout_subjects,
                    "best_heldout_accuracy": best_accuracy,
                    "epoch": epoch,
                },
                output,
            )
    print(f"best_heldout_accuracy={best_accuracy:.4f} checkpoint={output}")


if __name__ == "__main__":
    main()
