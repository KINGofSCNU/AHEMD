"""Train the EEGNet or M2NN comparison baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from config import REPO_ROOT, get_dataset_config
from data_loader import build_dataloaders
from models.baselines import EEGNet, M2NN
from training import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("eegnet", "m2nn"), required=True)
    parser.add_argument("--dataset", choices=("MIND", "HYGRIP"), required=True)
    parser.add_argument(
        "--protocol",
        choices=("corrected", "reported"),
        default="corrected",
        help="Reported recreates each baseline's paper split; corrected uses "
        "the shared AHEMD split and original-only HYGRIP held-out trials.",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


@torch.inference_mode()
def evaluate(model, loader, device, model_name):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    for eeg, fnirs, target in loader:
        eeg = eeg.to(device)
        fnirs = fnirs.to(device)
        target = target.to(device)
        if model_name == "eegnet":
            logits = model(fnirs)
            loss = F.cross_entropy(logits, target)
        else:
            logits, center_loss = model(eeg, fnirs, target)
            loss = 2.5 * F.cross_entropy(logits, target) + 5.0 * center_loss
        loss_sum += float(loss) * len(target)
        correct += int((logits.argmax(1) == target).sum())
        count += len(target)
    return loss_sum / count, correct / count


def main() -> None:
    args = parse_args()
    cfg = get_dataset_config(args.dataset)
    if args.protocol == "reported":
        default_seed = cfg.train_seed if args.model == "eegnet" else 42
        split_seed = (
            args.split_seed
            if args.split_seed is not None
            else default_seed
        )
        split_rng = "random_state" if args.model == "eegnet" else "default_rng"
        data_protocol = "published"
    else:
        default_seed = cfg.train_seed
        split_seed = (
            args.split_seed
            if args.split_seed is not None
            else cfg.split_seed
        )
        split_rng = "random_state"
        data_protocol = "corrected"
    seed = default_seed if args.seed is None else args.seed
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(seed)

    if args.model == "eegnet":
        epochs = args.epochs or 75
        batch_size = 128
        learning_rate = 1e-3
        patience = epochs
        model = EEGNet(
            nb_classes=cfg.num_classes,
            channels=cfg.fnirs_channels,
            samples=cfg.time_points,
            dropout_rate=0.5,
            kernel_length=16,
        )
    else:
        epochs = args.epochs or 200
        batch_size = 16
        learning_rate = 1e-4
        patience = 50
        model = M2NN(
            eeg_channels=cfg.eeg_channels,
            fnirs_channels=cfg.fnirs_channels,
            time_points=cfg.time_points,
            num_classes=cfg.num_classes,
        )
    model.to(device)
    train_loader, heldout_loader, split = build_dataloaders(
        cfg.name,
        batch_size=batch_size,
        split_seed=split_seed,
        split_rng=split_rng,
        protocol=data_protocol,
        num_workers=args.num_workers,
        loader_seed=seed,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output = args.output or (
        REPO_ROOT
        / "checkpoints"
        / "runs"
        / f"{args.model}_{cfg.name.lower()}_{args.protocol}.pth"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"{args.model} | dataset={cfg.name} | protocol={args.protocol} | "
        f"train_seed={seed} | split_seed={split_seed}/{split_rng}"
    )
    print(
        f"train_subjects={list(split.train_subjects)} | "
        f"heldout_subjects={list(split.heldout_subjects)} | "
        f"train={split.train_samples} heldout={split.heldout_samples}"
    )

    best_accuracy = -1.0
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for eeg, fnirs, target in train_loader:
            eeg = eeg.to(device)
            fnirs = fnirs.to(device)
            target = target.to(device)
            if args.model == "eegnet":
                logits = model(fnirs)
                loss = F.cross_entropy(logits, target)
            else:
                logits, center_loss = model(eeg, fnirs, target)
                loss = (
                    2.5 * F.cross_entropy(logits, target)
                    + 5.0 * center_loss
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if args.model == "eegnet":
                model.apply_max_norm()

        heldout_loss, heldout_accuracy = evaluate(
            model, heldout_loader, device, args.model
        )
        print(
            f"epoch={epoch:03d}/{epochs} heldout_loss={heldout_loss:.4f} "
            f"heldout_acc={heldout_accuracy:.4f}"
        )
        if heldout_accuracy > best_accuracy:
            best_accuracy = heldout_accuracy
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model": args.model,
                    "dataset": cfg.name,
                    "protocol": args.protocol,
                    "seed": seed,
                    "split_seed": split_seed,
                    "split_rng": split_rng,
                    "heldout_subjects": split.heldout_subjects,
                    "best_heldout_accuracy": best_accuracy,
                    "epoch": epoch,
                },
                output,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print(f"early_stopping epoch={epoch} patience={patience}")
            break
    print(f"best_heldout_accuracy={best_accuracy:.4f} checkpoint={output}")


if __name__ == "__main__":
    main()
