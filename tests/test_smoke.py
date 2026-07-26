"""Fast synthetic and metadata checks for the cleaned AHEMD code."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from config import REPO_ROOT, get_dataset_config
from data_loader import build_dataloaders
from losses import AHEMDLoss, DistillationWeights
from models import SourceOracleNetwork, TargetEdgeNetwork
from training import target_aware_feedback_step


class AHEMDSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_actual_sequence_lengths_are_dynamic(self) -> None:
        expected = {
            "MIND": ((2, 86, 15), (2, 62, 15)),
            "HYGRIP": ((2, 41, 15), (2, 31, 15)),
        }
        for name, (son_shape, ten_shape) in expected.items():
            cfg = get_dataset_config(name)
            son = SourceOracleNetwork(
                eeg_ch=cfg.eeg_channels,
                fnirs_ch=cfg.fnirs_channels,
            ).eval()
            ten = TargetEdgeNetwork(fnirs_ch=cfg.fnirs_channels).eval()
            with torch.inference_mode():
                son_output = son(
                    torch.randn(2, cfg.eeg_channels, cfg.time_points),
                    torch.randn(2, cfg.fnirs_channels, cfg.time_points),
                )
                ten_output = ten(
                    torch.randn(2, cfg.fnirs_channels, cfg.time_points)
                )
            self.assertEqual(
                tuple(son_output["oracle_features"].shape), son_shape
            )
            self.assertEqual(
                tuple(ten_output["edge_features"].shape), ten_shape
            )

    def test_reported_and_corrected_hygrip_counts(self) -> None:
        required = (
            REPO_ROOT
            / "data"
            / "data_HYGRIP"
            / "processed"
            / "train_eeg.npy"
        )
        if not Path(required).exists():
            self.skipTest("HYGRIP arrays are not distributed with the repository")
        _, _, reported = build_dataloaders(
            "HYGRIP", protocol="published", batch_size=16
        )
        _, _, corrected = build_dataloaders(
            "HYGRIP", protocol="corrected", batch_size=16
        )
        self.assertEqual((reported.train_samples, reported.heldout_samples), (524, 132))
        self.assertEqual((corrected.train_samples, corrected.heldout_samples), (262, 66))
        if corrected.data_dir.name == "processed_corrected":
            self.assertEqual(corrected.excluded_augmented_heldout_samples, 0)
            self.assertEqual(corrected.replaced_offline_augmented_train_samples, 0)
        else:
            self.assertEqual(corrected.excluded_augmented_heldout_samples, 66)

    def test_feedback_has_meta_gradient_without_oracle_ce(self) -> None:
        son = SourceOracleNetwork(eeg_ch=4, fnirs_ch=6)
        ten = TargetEdgeNetwork(fnirs_ch=6)
        optimizer = torch.optim.SGD(son.parameters(), lr=1e-4)
        metrics = target_aware_feedback_step(
            son,
            ten,
            torch.randn(2, 4, 128),
            torch.randn(2, 6, 128),
            torch.tensor([0, 1]),
            optimizer,
            AHEMDLoss(
                DistillationWeights(
                    lambda_ce=1.0,
                    lambda_kl=1.0,
                    lambda_mse=1.0,
                    lambda_sim=1.0,
                )
            ),
            inner_lr=1e-3,
            oracle_ce_weight=0.0,
        )
        self.assertGreater(metrics["oracle_gradient_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
