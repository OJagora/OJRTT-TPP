from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from rtt_tpp.types import EventBatch, EventSequence


class BaseDataset(Dataset[EventSequence], ABC):
    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split
        self.sequences: list[EventSequence] = []

    @abstractmethod
    def load_raw_data(self) -> Any:
        """Load raw source data from disk or remote storage."""

    @abstractmethod
    def preprocess(self, raw_data: Any) -> Any:
        """Transform raw data into a standardized intermediate representation."""

    @abstractmethod
    def build_sequences(self, processed_data: Any) -> list[EventSequence]:
        """Convert processed data into event sequences."""

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> EventSequence:
        return self.sequences[index]


def collate_event_sequences(batch: list[EventSequence]) -> EventBatch:
    max_len = max(item.timestamps.shape[0] for item in batch)
    batch_size = len(batch)
    mark_dim = batch[0].marks.shape[-1] if batch[0].marks.ndim > 1 else 1
    spatial_dim = batch[0].spatial_coords.shape[-1]

    timestamps = torch.zeros(batch_size, max_len, dtype=torch.float32)
    inter_arrivals = torch.zeros(batch_size, max_len, dtype=torch.float32)
    marks = torch.zeros(batch_size, max_len, mark_dim, dtype=torch.float32)
    spatial_coords = torch.zeros(batch_size, max_len, spatial_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    sequence_ids: list[str] = []
    metadata: list[dict[str, Any]] = []

    for row, sequence in enumerate(batch):
        length = sequence.timestamps.shape[0]
        timestamps[row, :length] = sequence.timestamps.float()
        deltas = torch.diff(sequence.timestamps.float(), prepend=sequence.timestamps[:1].float())
        inter_arrivals[row, :length] = deltas.clamp_min(0.0)

        sequence_marks = sequence.marks.float()
        if sequence_marks.ndim == 1:
            sequence_marks = sequence_marks.unsqueeze(-1)
        marks[row, :length] = sequence_marks
        spatial_coords[row, :length] = sequence.spatial_coords.float()
        mask[row, :length] = True
        sequence_ids.append(sequence.sequence_id)
        metadata.append(sequence.metadata)

    return EventBatch(
        timestamps=timestamps,
        inter_arrivals=inter_arrivals,
        marks=marks,
        spatial_coords=spatial_coords,
        mask=mask,
        sequence_ids=sequence_ids,
        metadata=metadata,
    )
