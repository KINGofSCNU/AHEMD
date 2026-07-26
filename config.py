"""Central configuration for the AHEMD experiments.

The values below reflect the arrays and training scripts that produced the
reported checkpoints.  In particular, the processed arrays contain 500 time
points for MIND and 256 for HYGRIP; the paper's 512-point architecture tables
are schematic and do not match the saved experiment inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    data_dir: Path
    eeg_channels: int
    fnirs_channels: int
    time_points: int
    num_classes: int
    train_seed: int
    split_seed: int
    oracle_batch_size: int
    oracle_epochs: int
    oracle_lr: float
    distill_batch_size: int
    distill_cycles: int
    teaching_epochs: int
    feedback_rounds: int
    oracle_feedback_lr: float
    edge_lr: float
    weight_decay: float
    lambda_ce: float
    lambda_kl: float
    lambda_mse: float
    lambda_sim: float

    @property
    def corrected_data_dir(self) -> Path:
        """Separate output directory for corrected preprocessing."""

        return self.data_dir.parent / "processed_corrected"

    @property
    def reported_oracle_checkpoint(self) -> Path:
        return (
            REPO_ROOT
            / "checkpoints"
            / "reported"
            / f"son_{self.name.lower()}.pth"
        )

    @property
    def reported_edge_checkpoint(self) -> Path:
        return (
            REPO_ROOT
            / "checkpoints"
            / "reported"
            / f"ten_{self.name.lower()}.pth"
        )


DATASETS = {
    "MIND": DatasetConfig(
        name="MIND",
        data_dir=REPO_ROOT / "data" / "data_MIND" / "processed",
        eeg_channels=64,
        fnirs_channels=102,
        time_points=500,
        num_classes=2,
        train_seed=2021,
        # The original shared loader used 2021 for both datasets.
        split_seed=2021,
        oracle_batch_size=8,
        oracle_epochs=200,
        oracle_lr=1e-3,
        distill_batch_size=16,
        distill_cycles=10,
        teaching_epochs=25,
        feedback_rounds=4,
        oracle_feedback_lr=1e-3,
        edge_lr=1e-3,
        weight_decay=1e-3,
        # The experiment code used CE=10; the paper reports the other three
        # coefficients as 1.0 and does not state the CE coefficient.
        lambda_ce=10.0,
        lambda_kl=1.0,
        lambda_mse=1.0,
        lambda_sim=1.0,
    ),
    "HYGRIP": DatasetConfig(
        name="HYGRIP",
        data_dir=REPO_ROOT / "data" / "data_HYGRIP" / "processed",
        eeg_channels=24,
        fnirs_channels=48,
        time_points=256,
        num_classes=2,
        train_seed=2023,
        split_seed=2021,
        oracle_batch_size=8,
        oracle_epochs=200,
        oracle_lr=1e-3,
        distill_batch_size=16,
        distill_cycles=10,
        teaching_epochs=20,
        feedback_rounds=4,
        oracle_feedback_lr=5e-5,
        edge_lr=1e-3,
        weight_decay=1e-3,
        lambda_ce=10.0,
        lambda_kl=1.0,
        lambda_mse=2.5,
        lambda_sim=2.5,
    ),
}


def get_dataset_config(name: str) -> DatasetConfig:
    """Return a dataset configuration by case-insensitive name."""

    key = name.upper()
    if key not in DATASETS:
        choices = ", ".join(DATASETS)
        raise ValueError(f"Unknown dataset {name!r}; choose one of: {choices}")
    return DATASETS[key]
