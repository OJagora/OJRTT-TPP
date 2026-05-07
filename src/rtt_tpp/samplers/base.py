from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from rtt_tpp.models.base import BaseScoreNetwork
from rtt_tpp.noising.base import BaseNoisingProcess


class BaseSampler(ABC):
    @abstractmethod
    def sample(
        self,
        score_network: BaseScoreNetwork,
        noising_process: BaseNoisingProcess,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Run the reverse process from prior noise to a generated sequence."""
