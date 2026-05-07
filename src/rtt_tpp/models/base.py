from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseScoreNetwork(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        noisy_inter_arrivals: torch.Tensor,
        marks: torch.Tensor,
        spatial_coords: torch.Tensor,
        noise_level: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the score or denoised target conditioned on history."""
