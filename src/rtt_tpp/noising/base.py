from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class BaseNoisingProcess(ABC):
    @abstractmethod
    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample a diffusion time or noise level."""

    @abstractmethod
    def perturb(
        self,
        clean_inter_arrivals: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply forward noising and return noisy values with the target score signal."""

    @abstractmethod
    def marginal_prob(self, clean_inter_arrivals: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and std of q(x_t | x_0)."""

    @abstractmethod
    def prior_sampling(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Sample from the terminal prior."""
