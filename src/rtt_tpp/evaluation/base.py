from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from rtt_tpp.types import EventBatch


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, batch: EventBatch, outputs: dict[str, Any]) -> dict[str, float]:
        """Evaluate model outputs on a held-out batch."""
