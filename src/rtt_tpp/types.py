from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class EventSequence:
    timestamps: torch.Tensor
    marks: torch.Tensor
    spatial_coords: torch.Tensor
    sequence_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EventBatch:
    timestamps: torch.Tensor
    inter_arrivals: torch.Tensor
    marks: torch.Tensor
    spatial_coords: torch.Tensor
    mask: torch.Tensor
    sequence_ids: list[str]
    metadata: list[dict[str, Any]]

    def to(self, device):
        """Move all tensors in the batch to the specified device."""
        return EventBatch(
            timestamps=self.timestamps.to(device),
            inter_arrivals=self.inter_arrivals.to(device),
            marks=self.marks.to(device),
            spatial_coords=self.spatial_coords.to(device),
            mask=self.mask.to(device),
            sequence_ids=self.sequence_ids,
            metadata=self.metadata,
        )
