"""Evaluate AHEMD models, ablations, and baselines with explicit protocols."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import REPO_ROOT, get_dataset_config
from data_loader import build_dataloaders
from models import SourceOracleNetwork, TargetEdgeNetwork, UnimodalOracleNetwork
from models.baselines import EEGNet, M2NN
from training import load_state_dict


MODEL_CHOICES = (
    "ten",
    "son",
    "v1",
    "v2",
    "v4",
    "v5",
    "eegnet",
    "m2nn",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_CHOICES, required=True)
    parser.add_argument("--dataset", choices=("MIND", "HYGRIP"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--protocol",
        choices=("reported", "corrected"),
        default="reported",
        help="Reported reproduces the paper's model-specific split. Corrected "
        "uses one shared split and original-only HYGRIP held-out trials.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--plot", type=Path)
    return parser.parse_args()


def reported_checkpoint(model_name: str, dataset: str) -> Path:
    return (
        REPO_ROOT
        / "checkpoints"
        / "reported"
        / f"{model_name}_{dataset.lower()}.pth"
    )


def split_settings(model_name: str, cfg, protocol: str):
    if protocol == "corrected":
        return cfg.split_seed, "random_state", "corrected"
    if model_name == "eegnet":
        return cfg.train_seed, "random_state", "published"
    if model_name == "m2nn":
        return 42, "default_rng", "published"
    return cfg.split_seed, "random_state", "published"


def build_model(model_name: str, cfg):
    if model_name in ("ten", "v1", "v2"):
        return TargetEdgeNetwork(
            fnirs_ch=cfg.fnirs_channels,
            num_classes=cfg.num_classes,
        )
    if model_name == "son":
        return SourceOracleNetwork(
            eeg_ch=cfg.eeg_channels,
            fnirs_ch=cfg.fnirs_channels,
            num_classes=cfg.num_classes,
        )
    if model_name == "v4":
        return UnimodalOracleNetwork(
            modality="fnirs",
            ch=cfg.fnirs_channels,
            num_classes=cfg.num_classes,
        )
    if model_name == "v5":
        return UnimodalOracleNetwork(
            modality="eeg",
            ch=cfg.eeg_channels,
            num_classes=cfg.num_classes,
        )
    if model_name == "eegnet":
        return EEGNet(
            nb_classes=cfg.num_classes,
            channels=cfg.fnirs_channels,
            samples=cfg.time_points,
            dropout_rate=0.5,
            kernel_length=16,
        )
    return M2NN(
        eeg_channels=cfg.eeg_channels,
        fnirs_channels=cfg.fnirs_channels,
        time_points=cfg.time_points,
        num_classes=cfg.num_classes,
    )


def predict(model, model_name, loader, device):
    model.eval()
    labels: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for eeg, fnirs, target in loader:
            eeg = eeg.to(device)
            fnirs = fnirs.to(device)
            if model_name in ("ten", "v1", "v2", "v4"):
                logits = model(fnirs)["logits"]
            elif model_name == "v5":
                logits = model(eeg)["logits"]
            elif model_name == "son":
                logits = model(eeg, fnirs)["logits"]
            elif model_name == "eegnet":
                logits = model(fnirs)
            else:
                logits, _ = model(eeg, fnirs)
            labels.extend(target.tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    return labels, predictions


def main() -> None:
    args = parse_args()
    cfg = get_dataset_config(args.dataset)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.protocol == "corrected" and args.checkpoint is None:
        raise ValueError(
            "The bundled checkpoints were trained with the reported protocol. "
            "Corrected evaluation requires an explicit --checkpoint produced "
            "by the corrected training path."
        )
    checkpoint = args.checkpoint or reported_checkpoint(args.model, cfg.name)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Supply --checkpoint for a "
            "custom run; the MIND EEGNet paper checkpoint is not present."
        )

    split_seed, split_rng, data_protocol = split_settings(
        args.model, cfg, args.protocol
    )
    _, heldout_loader, split = build_dataloaders(
        cfg.name,
        batch_size=args.batch_size,
        split_seed=split_seed,
        split_rng=split_rng,
        protocol=data_protocol,
        drop_last=False,
    )
    model = build_model(args.model, cfg).to(device)
    model.load_state_dict(load_state_dict(checkpoint, device))
    labels, predictions = predict(
        model, args.model, heldout_loader, device
    )

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    matrix = confusion_matrix(
        labels, predictions, labels=list(range(cfg.num_classes))
    )
    print(
        f"model={args.model} dataset={cfg.name} protocol={args.protocol} "
        f"checkpoint={checkpoint}"
    )
    print(
        f"split_seed={split_seed}/{split_rng} "
        f"heldout_subjects={list(split.heldout_subjects)} "
        f"n={len(labels)}"
    )
    if split.excluded_augmented_heldout_samples:
        print(
            "excluded_augmented_heldout_samples="
            f"{split.excluded_augmented_heldout_samples}"
        )
    print(f"accuracy={accuracy * 100:.2f}%")
    print(f"macro_f1={f1 * 100:.2f}")
    print("confusion_matrix=")
    print(matrix)
    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(cfg.num_classes)),
            digits=4,
            zero_division=0,
        )
    )

    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"{args.model.upper()} on {cfg.name}")
        plt.tight_layout()
        plt.savefig(args.plot, dpi=200)
        plt.close()
        print(f"plot={args.plot}")


if __name__ == "__main__":
    main()
