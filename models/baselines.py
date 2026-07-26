"""EEGNet and M2NN baselines used in the paper."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(
        self,
        nb_classes: int,
        channels: int,
        samples: int,
        dropout_rate: float = 0.5,
        kernel_length: int = 16,
        f1: int = 8,
        depth_multiplier: int = 2,
        f2: int = 16,
        norm_rate: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm_rate = norm_rate
        self.conv1 = nn.Conv2d(
            1, f1, (1, kernel_length), padding="same", bias=False
        )
        self.batchnorm1 = nn.BatchNorm2d(f1)
        self.depthwise = nn.Conv2d(
            f1,
            f1 * depth_multiplier,
            (channels, 1),
            groups=f1,
            bias=False,
        )
        self.batchnorm2 = nn.BatchNorm2d(f1 * depth_multiplier)
        self.pooling1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        self.separable_conv = nn.Sequential(
            nn.Conv2d(
                f1 * depth_multiplier,
                f1 * depth_multiplier,
                (1, 16),
                padding="same",
                groups=f1 * depth_multiplier,
                bias=False,
            ),
            nn.Conv2d(f1 * depth_multiplier, f2, (1, 1), bias=False),
        )
        self.batchnorm3 = nn.BatchNorm2d(f2)
        self.pooling2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(f2 * (samples // 32), nb_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() == 4 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2)
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected (B,C,T) or (B,C,T,1), got {x.shape}")
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwise(x)
        x = F.elu(self.batchnorm2(x))
        x = self.dropout1(self.pooling1(x))
        x = self.separable_conv(x)
        x = F.elu(self.batchnorm3(x))
        x = self.dropout2(self.pooling2(x))
        return self.fc(x.reshape(x.size(0), -1))

    def apply_max_norm(self) -> None:
        with torch.no_grad():
            norm = self.depthwise.weight.norm(
                2, dim=(1, 2, 3), keepdim=True
            )
            self.depthwise.weight *= torch.clamp(norm, max=1.0) / (
                norm + 1e-7
            )
            norm = self.fc.weight.norm(2, dim=1, keepdim=True)
            self.fc.weight *= torch.clamp(norm, max=self.norm_rate) / (
                norm + 1e-7
            )


class EEGBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, pool_size):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size, padding=padding
        )
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size, padding=padding
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(pool_size, stride=pool_size)
        self.act = nn.ELU()

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return self.pool(self.bn(x))


class NIRSBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, pool_size):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, padding=padding
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(pool_size, stride=pool_size)
        self.act = nn.ELU()

    def forward(self, x):
        return self.pool(self.bn(self.act(self.conv(x))))


class M2NN(nn.Module):
    def __init__(
        self,
        eeg_channels: int,
        fnirs_channels: int,
        time_points: int,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.eeg_block1 = EEGBlock(1, 16, (1, 2), (1, 2))
        self.eeg_block2 = EEGBlock(16, 32, (1, 2), (1, 2))
        self.eeg_block3 = EEGBlock(32, 32, (4, 1), (4, 1))
        self.eeg_block4 = EEGBlock(32, 64, (4, 1), (4, 1))
        self.nirs_block1 = NIRSBlock(1, 16, (1, 4), (1, 4))
        self.nirs_block2 = NIRSBlock(16, 32, (1, 4), (1, 2))
        self.nirs_block3 = NIRSBlock(32, 32, (2, 1), (2, 1))
        self.nirs_block4 = NIRSBlock(32, 64, (2, 1), (2, 1))

        eeg_flat = self._get_eeg_flat(eeg_channels, time_points)
        fnirs_flat = self._get_nirs_flat(fnirs_channels, time_points)
        self.fc1 = nn.Linear(eeg_flat + fnirs_flat, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.classifier = nn.Linear(64, num_classes)
        self.metric_fc = nn.Linear(64, num_classes)
        self.centers = nn.Embedding(num_classes, num_classes)

    def _get_eeg_flat(self, channels, time_points):
        with torch.no_grad():
            x = torch.zeros(1, 1, time_points, channels)
            x = self.eeg_block1(x)
            x = self.eeg_block2(x)
            x = self.eeg_block3(x)
            return self.eeg_block4(x).numel()

    def _get_nirs_flat(self, channels, time_points):
        with torch.no_grad():
            x = torch.zeros(1, 1, time_points, channels)
            x = self.nirs_block1(x)
            x = self.nirs_block2(x)
            x = self.nirs_block3(x)
            return self.nirs_block4(x).numel()

    @staticmethod
    def _to_model_input(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            # (B,C,T) -> (B,1,T,C)
            return x.transpose(1, 2).unsqueeze(1)
        if x.dim() == 4 and x.shape[-1] == 1:
            # Historical (B,T,C,1) format.
            return x.permute(0, 3, 1, 2)
        raise ValueError(f"Unsupported M2NN input shape {tuple(x.shape)}")

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eeg = self._to_model_input(eeg)
        fnirs = self._to_model_input(fnirs)
        eeg = self.eeg_block4(
            self.eeg_block3(self.eeg_block2(self.eeg_block1(eeg)))
        )
        fnirs = self.nirs_block4(
            self.nirs_block3(self.nirs_block2(self.nirs_block1(fnirs)))
        )
        features = torch.cat(
            [eeg.reshape(eeg.size(0), -1), fnirs.reshape(fnirs.size(0), -1)],
            dim=1,
        )
        features = torch.sigmoid(self.fc1(features))
        features = torch.sigmoid(self.fc2(features))
        features = torch.sigmoid(self.fc3(features))
        logits = self.classifier(features)

        center_loss = torch.tensor(0.0, device=features.device)
        if labels is not None:
            metric_features = torch.sigmoid(self.metric_fc(features))
            centers = self.centers(labels)
            center_loss = (
                0.5
                * ((metric_features - centers) ** 2).sum(dim=1).mean()
            )
        return logits, center_loss
