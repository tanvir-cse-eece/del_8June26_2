from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = nn.GroupNorm(1, channels)
        self.expand = nn.Conv1d(channels, channels * 4, kernel_size=1)
        self.project = nn.Conv1d(channels * 4, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((1, channels, 1), 1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.project(x)
        return residual + self.layer_scale * x


class SignalBranch(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        channels = (width, width * 2, width * 4)
        self.stem = nn.Sequential(
            nn.Conv1d(2, channels[0], kernel_size=15, stride=2, padding=7),
            nn.GroupNorm(1, channels[0]),
            nn.GELU(),
        )
        stages: list[nn.Module] = []
        for stage_index, channel_count in enumerate(channels):
            if stage_index:
                stages.extend(
                    [
                        nn.Conv1d(
                            channels[stage_index - 1],
                            channel_count,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                        ),
                        nn.GroupNorm(1, channel_count),
                    ]
                )
            block_count = 2 if stage_index < 2 else 4
            stages.extend(
                ConvNeXtBlock1D(channel_count, dropout=dropout) for _ in range(block_count)
            )
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        return self.pool(x).squeeze(-1)


class SpectralTemporalEncoder(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        embedding_dim: int,
        dropout: float,
        branch_mode: str = "both",
    ) -> None:
        super().__init__()
        if branch_mode not in {"both", "time", "frequency"}:
            raise ValueError(f"Unsupported branch mode: {branch_mode}")
        self.branch_mode = branch_mode
        self.time_branch = SignalBranch(width, dropout) if branch_mode in {"both", "time"} else None
        self.frequency_branch = (
            SignalBranch(width, dropout) if branch_mode in {"both", "frequency"} else None
        )
        branch_dim = width * 4
        fusion_input = branch_dim * (2 if branch_mode == "both" else 1)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = (
            nn.Sequential(nn.Linear(branch_dim * 2, 2), nn.Softmax(dim=-1))
            if branch_mode == "both"
            else None
        )

    @staticmethod
    def _frequency_view(x: torch.Tensor) -> torch.Tensor:
        complex_signal = torch.complex(x[:, 0].float(), x[:, 1].float())
        spectrum = torch.fft.fftshift(torch.fft.fft(complex_signal, dim=-1), dim=-1)
        spectrum = spectrum / math.sqrt(x.shape[-1])
        return torch.stack((spectrum.real, spectrum.imag), dim=1).to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.branch_mode == "time":
            return self.fusion(self.time_branch(x))
        frequency = self._frequency_view(x)
        if self.branch_mode == "frequency":
            return self.fusion(self.frequency_branch(frequency))

        time_features = self.time_branch(x)
        frequency_features = self.frequency_branch(frequency)
        gate = self.gate(torch.cat((time_features, frequency_features), dim=-1))
        gated = torch.cat(
            (
                time_features * gate[:, 0:1],
                frequency_features * gate[:, 1:2],
            ),
            dim=-1,
        )
        return self.fusion(gated)


class TimeCNNEncoder(nn.Module):
    def __init__(self, width: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.branch = SignalBranch(width, dropout)
        self.head = nn.Sequential(
            nn.Linear(self.branch.output_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.branch(x))


def build_encoder(model_cfg: dict) -> nn.Module:
    name = model_cfg["name"]
    common = {
        "width": int(model_cfg["width"]),
        "embedding_dim": int(model_cfg["embedding_dim"]),
        "dropout": float(model_cfg["dropout"]),
    }
    if name == "stemrf":
        return SpectralTemporalEncoder(
            **common, branch_mode=str(model_cfg.get("branch_mode", "both"))
        )
    if name == "time_cnn":
        return TimeCNNEncoder(**common)
    raise ValueError(f"Unknown model: {name}")
