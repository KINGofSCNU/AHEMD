"""Shared data loading and subject-level splitting for all experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import DatasetConfig, get_dataset_config


Protocol = Literal["corrected", "published"]


@dataclass(frozen=True)
class SplitInfo:
    train_subjects: tuple[int, ...]
    heldout_subjects: tuple[int, ...]
    train_samples: int
    heldout_samples: int
    protocol: Protocol
    split_seed: int
    split_rng: str
    data_dir: Path
    excluded_augmented_heldout_samples: int = 0
    replaced_offline_augmented_train_samples: int = 0


class MotorImageryDataset(Dataset):
    """EEG/fNIRS motor-imagery trials stored as ``(channels, time)``."""

    def __init__(
        self,
        eeg: np.ndarray,
        fnirs: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        *,
        augment: bool = False,
        sampling_rate: int | None = None,
    ) -> None:
        self.eeg = eeg
        self.fnirs = fnirs
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.sampling_rate = sampling_rate
        if augment and sampling_rate is None:
            raise ValueError("sampling_rate is required when augment=True")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        # Copies avoid writable-array warnings for memory-mapped inputs.
        eeg = torch.from_numpy(np.array(self.eeg[index], dtype=np.float32, copy=True))
        fnirs = torch.from_numpy(
            np.array(self.fnirs[index], dtype=np.float32, copy=True)
        )
        if self.augment:
            assert self.sampling_rate is not None
            max_shift = int(round(0.1 * self.sampling_rate))
            shift = int(
                torch.randint(-max_shift, max_shift + 1, size=(1,)).item()
            )
            scale = float(torch.empty(1).uniform_(0.95, 1.05).item())
            if shift:
                eeg = torch.roll(eeg, shifts=shift, dims=-1)
                fnirs = torch.roll(fnirs, shifts=shift, dims=-1)
            eeg.mul_(scale)
            fnirs.mul_(scale)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return eeg, fnirs, label


def _load_arrays(data_dir: Path, cfg: DatasetConfig) -> dict[str, np.ndarray]:
    paths = {
        "eeg": data_dir / "train_eeg.npy",
        "fnirs": data_dir / "train_nirs.npy",
        "labels": data_dir / "train_labels.npy",
        "subjects": data_dir / "train_subjects.npy",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing processed arrays: " + ", ".join(missing))

    arrays = {name: np.load(path, mmap_mode="r") for name, path in paths.items()}
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Array lengths do not match: {lengths}")

    eeg = arrays["eeg"]
    fnirs = arrays["fnirs"]
    labels = arrays["labels"]
    if eeg.ndim != 3 or eeg.shape[1:] != (cfg.eeg_channels, cfg.time_points):
        raise ValueError(
            f"{cfg.name} EEG must have shape (N, {cfg.eeg_channels}, "
            f"{cfg.time_points}); got {eeg.shape}"
        )
    if fnirs.ndim != 3 or fnirs.shape[1:] != (
        cfg.fnirs_channels,
        cfg.time_points,
    ):
        raise ValueError(
            f"{cfg.name} fNIRS must have shape (N, {cfg.fnirs_channels}, "
            f"{cfg.time_points}); got {fnirs.shape}"
        )
    unique_labels = set(np.unique(labels).tolist())
    expected_labels = set(range(cfg.num_classes))
    if not unique_labels <= expected_labels:
        raise ValueError(
            f"Unexpected labels for {cfg.name}: {sorted(unique_labels)}; "
            f"expected a subset of {sorted(expected_labels)}"
        )
    return arrays


def _select_data_dir(cfg: DatasetConfig, protocol: Protocol) -> Path:
    """Prefer separately generated corrected arrays without mixing directories."""

    if protocol == "published":
        return cfg.data_dir
    if protocol != "corrected":
        raise ValueError("protocol must be 'corrected' or 'published'")

    filenames = (
        "train_eeg.npy",
        "train_nirs.npy",
        "train_labels.npy",
        "train_subjects.npy",
    )
    present = [
        (cfg.corrected_data_dir / filename).exists() for filename in filenames
    ]
    if all(present):
        return cfg.corrected_data_dir
    if any(present):
        missing = [
            filename for filename, exists in zip(filenames, present) if not exists
        ]
        raise FileNotFoundError(
            f"Incomplete corrected data in {cfg.corrected_data_dir}: "
            + ", ".join(missing)
        )
    # Backward-compatible fallback: apply corrected split/augmentation rules to
    # the preserved published arrays until corrected preprocessing is generated.
    return cfg.data_dir


def subject_split(
    subjects: np.ndarray,
    *,
    heldout_ratio: float = 0.2,
    seed: int = 2021,
    rng_kind: Literal["random_state", "default_rng"] = "random_state",
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Reproduce the paper code's subject-disjoint 80/20 split."""

    if not 0.0 < heldout_ratio < 1.0:
        raise ValueError("heldout_ratio must be strictly between 0 and 1")
    subject_ids = np.unique(subjects)
    if rng_kind == "random_state":
        rng = np.random.RandomState(seed)
    elif rng_kind == "default_rng":
        rng = np.random.default_rng(seed)
    else:
        raise ValueError("rng_kind must be 'random_state' or 'default_rng'")
    rng.shuffle(subject_ids)
    split_at = int(len(subject_ids) * (1.0 - heldout_ratio))
    if split_at <= 0 or split_at >= len(subject_ids):
        raise ValueError("heldout_ratio leaves an empty train or held-out split")

    train_subjects = tuple(int(v) for v in subject_ids[:split_at])
    heldout_subjects = tuple(int(v) for v in subject_ids[split_at:])
    train_indices = np.flatnonzero(np.isin(subjects, train_subjects))
    heldout_indices = np.flatnonzero(np.isin(subjects, heldout_subjects))
    return train_indices, heldout_indices, train_subjects, heldout_subjects


def _paired_augmentation_mask(
    labels: np.ndarray,
    subjects: np.ndarray,
    eeg: np.ndarray,
) -> np.ndarray | None:
    """Identify HYGRIP's ``original, augmented`` interleaving if present."""

    if len(labels) % 2:
        return None
    if not np.array_equal(labels[0::2], labels[1::2]):
        return None
    if not np.array_equal(subjects[0::2], subjects[1::2]):
        return None
    # Offline augmentation used only a shared circular shift and scalar
    # multiplier, so every augmented EEG trial has near-perfect cosine
    # similarity to its preceding original after undoing a shift of <= 0.1 s.
    correlations = []
    max_pairs = min(len(labels) // 2, 32)
    max_shift = max(1, int(round(0.1 * eeg.shape[-1] / 4.0)))
    for pair in range(max_pairs):
        original = np.asarray(eeg[2 * pair], dtype=np.float64)
        augmented = np.asarray(eeg[2 * pair + 1], dtype=np.float64)
        denominator = np.linalg.norm(original) * np.linalg.norm(augmented)
        if denominator == 0:
            return None
        best = max(
            float(
                np.sum(original * np.roll(augmented, shift, axis=-1))
                / denominator
            )
            for shift in range(-max_shift, max_shift + 1)
        )
        correlations.append(best)
    if not correlations or float(np.median(correlations)) < 0.999:
        return None
    mask = np.zeros(len(labels), dtype=bool)
    mask[0::2] = True
    return mask


def build_dataloaders(
    dataset: str,
    *,
    batch_size: int | None = None,
    heldout_ratio: float = 0.2,
    split_seed: int | None = None,
    split_rng: Literal["random_state", "default_rng"] = "random_state",
    loader_seed: int | None = None,
    protocol: Protocol = "corrected",
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = True,
) -> tuple[DataLoader, DataLoader, SplitInfo]:
    """Build subject-disjoint train and held-out loaders.

    ``corrected`` prefers arrays in ``processed_corrected`` and excludes any
    legacy offline-augmented HYGRIP copies from the held-out split. The
    published results used ``published``, which evaluates both original and
    augmented held-out trials.
    """

    cfg = get_dataset_config(dataset)
    data_dir = _select_data_dir(cfg, protocol)
    data = _load_arrays(data_dir, cfg)
    seed = cfg.split_seed if split_seed is None else split_seed
    size = cfg.distill_batch_size if batch_size is None else batch_size
    train_idx, heldout_idx, train_subjects, heldout_subjects = subject_split(
        data["subjects"],
        heldout_ratio=heldout_ratio,
        seed=seed,
        rng_kind=split_rng,
    )

    excluded = 0
    replaced_train = 0
    augment_train = False
    if protocol == "corrected" and cfg.name == "HYGRIP":
        originals = _paired_augmentation_mask(
            data["labels"], data["subjects"], data["eeg"]
        )
        if originals is not None:
            previous_train = len(train_idx)
            previous_heldout = len(heldout_idx)
            train_idx = train_idx[originals[train_idx]]
            heldout_idx = heldout_idx[originals[heldout_idx]]
            replaced_train = previous_train - len(train_idx)
            excluded = previous_heldout - len(heldout_idx)
        augment_train = True
    train_dataset = MotorImageryDataset(
        data["eeg"],
        data["fnirs"],
        data["labels"],
        train_idx,
        augment=augment_train,
        sampling_rate=64 if cfg.name == "HYGRIP" else None,
    )
    heldout_dataset = MotorImageryDataset(
        data["eeg"], data["fnirs"], data["labels"], heldout_idx
    )
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed if loader_seed is None else loader_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    heldout_loader = DataLoader(
        heldout_dataset,
        batch_size=size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    info = SplitInfo(
        train_subjects=train_subjects,
        heldout_subjects=heldout_subjects,
        train_samples=len(train_dataset),
        heldout_samples=len(heldout_dataset),
        protocol=protocol,
        split_seed=seed,
        split_rng=split_rng,
        data_dir=data_dir,
        excluded_augmented_heldout_samples=excluded,
        replaced_offline_augmented_train_samples=replaced_train,
    )
    return train_loader, heldout_loader, info


def load_data(
    data_dir: str | Path,
    batch_size: int = 128,
    val_ratio: float = 0.2,
    task_type: str = "MIND",
):
    """Compatibility wrapper for historical scripts and checkpoints."""

    cfg = get_dataset_config(task_type)
    requested = Path(data_dir).resolve()
    if requested != cfg.data_dir.resolve():
        raise ValueError(
            f"data_dir {requested} does not match the configured {cfg.name} "
            f"directory {cfg.data_dir.resolve()}"
        )
    train_loader, heldout_loader, info = build_dataloaders(
        cfg.name,
        batch_size=batch_size,
        heldout_ratio=val_ratio,
        protocol="published",
    )
    print(
        f"{cfg.name}: train={info.train_samples}, heldout={info.heldout_samples}, "
        f"heldout_subjects={list(info.heldout_subjects)}"
    )
    return train_loader, heldout_loader
