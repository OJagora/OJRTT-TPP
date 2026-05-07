from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from rtt_tpp.data.base import BaseDataset
from rtt_tpp.types import EventSequence

_TWO_PI = 2.0 * np.pi


def _sample_ginibre_eigenvalues(n_events: int, rng: np.random.Generator) -> np.ndarray:
    """Return eigenvalues of an n_events x n_events Ginibre matrix on D(0, sqrt(n)).

    The standard (unscaled) complex Ginibre ensemble has matrix entries
    ``G_ij = (X + iY) / sqrt(2)`` with ``X, Y ~ N(0,1)``, i.e. the complex
    entry has variance 1. By the circular law, the eigenvalues are
    asymptotically uniform on the disk D(0, sqrt(n)). The first ``n``
    eigenvalues of the Ginibre kernel restricted to D(0, sqrt(n)) are very
    close to 1, matching this expected count of ``n`` points.

    Working on the natural disk D(0, sqrt(n)) (rather than rescaling to
    D(0, 1)) keeps the generated configurations consistent with the kernel
    used by ``GinibreDisk(R=sqrt(n))`` in training and sampling. Otherwise
    the data would correspond to a process with O(1) expected points while
    the kernel modelled O(n) of them.

    A small fraction of eigenvalues may escape D(0, sqrt(n)) (edge of the
    spectrum). Those are scaled in to keep all coordinates inside the disk
    used by the model.

    Returns
    -------
    eigenvalues : complex ndarray of shape (n_events,) inside D(0, sqrt(n_events)).
    """
    # Standard complex Gaussian entries (variance 1 per complex entry).
    real_part = rng.standard_normal((n_events, n_events))
    imag_part = rng.standard_normal((n_events, n_events))
    G = (real_part + 1j * imag_part) / np.sqrt(2.0)

    eigenvalues = np.linalg.eigvals(G)

    # Clip stragglers back into the natural disk D(0, sqrt(n)).
    target_radius = np.sqrt(float(n_events))
    spectral_radius = np.abs(eigenvalues).max()
    if spectral_radius > target_radius:
        eigenvalues = eigenvalues * (target_radius / spectral_radius)
    return eigenvalues


def _build_sequence(
    eigenvalues: np.ndarray,
    sequence_id: str,
    n_marks: int,
    observation_window: float,
) -> EventSequence:
    """Convert a set of Ginibre eigenvalues into an EventSequence.

    Eigenvalues are sorted by their complex argument in ``[-π, π)``.  Sorted
    angles are linearly mapped to timestamps in ``[0, observation_window]``.
    Marks encode the angular sector (0-indexed).  Spatial coordinates are the
    (real, imaginary) components of the normalized eigenvalue.

    Parameters
    ----------
    eigenvalues:
        Complex array of eigenvalues, expected to lie within the unit disk.
    sequence_id:
        Unique string identifier for the sequence.
    n_marks:
        Number of distinct angular sectors used as event marks.
    observation_window:
        Duration of the observation window in arbitrary time units.
    """
    angles = np.angle(eigenvalues)  # in [-π, π)
    angles_positive = angles % _TWO_PI  # map to [0, 2π)
    order = np.argsort(angles_positive)

    sorted_angles = angles_positive[order]
    sorted_eigenvalues = eigenvalues[order]

    timestamps = (sorted_angles / _TWO_PI) * observation_window
    marks = np.floor(sorted_angles / (_TWO_PI / n_marks)).astype(np.int64) % n_marks

    spatial_coords = np.column_stack(
        [sorted_eigenvalues.real, sorted_eigenvalues.imag]
    ).astype(np.float32)

    return EventSequence(
        timestamps=torch.tensor(timestamps, dtype=torch.float32),
        marks=torch.tensor(marks, dtype=torch.float32),
        spatial_coords=torch.tensor(spatial_coords, dtype=torch.float32),
        sequence_id=sequence_id,
        metadata={
            "dataset": "ginibre",
            "n_events": len(eigenvalues),
            "n_marks": n_marks,
            "observation_window": observation_window,
        },
    )


class GinibreDataset(BaseDataset):
    """Synthetic Temporal Point Process dataset based on the Ginibre ensemble.

    Each sequence is a realization of the **Ginibre point process**: the
    eigenvalues of a random complex Gaussian matrix (GinUE).  By the circular
    law, the points are distributed (approximately) uniformly on the unit disk
    in the complex plane.

    Temporal ordering is defined by the complex argument of each eigenvalue.
    Sorted arguments in ``[0, 2π)`` are mapped linearly to
    ``[0, observation_window]`` to produce monotonically increasing timestamps.

    Spatial coordinates are the real and imaginary parts of the (normalized)
    eigenvalue, placing every event inside the unit disk.

    Marks are assigned by dividing the circle into ``n_marks`` equal sectors.

    Parameters
    ----------
    n_sequences:
        Total number of sequences to generate before splitting.
    n_events:
        Number of events (= matrix size) in each sequence.
    n_marks:
        Number of mark categories (angular sectors).  Defaults to 4.
    observation_window:
        Duration of the observation window in arbitrary time units.  All
        timestamps are in ``[0, observation_window)``.  Defaults to 1.0.
    train_fraction:
        Fraction of sequences assigned to the training split.
    val_fraction:
        Fraction of sequences assigned to the validation split.  The remainder
        goes to the test split.
    seed:
        Random seed for reproducibility.  Defaults to 0.
    split:
        One of ``"train"``, ``"val"``, or ``"test"``.
    """

    def __init__(
        self,
        n_sequences: int,
        n_events: int,
        split: str = "train",
        n_marks: int = 4,
        observation_window: float = 1.0,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        seed: int = 0,
    ) -> None:
        super().__init__(root=Path("."), split=split)
        self.n_sequences = n_sequences
        self.n_events = n_events
        self.n_marks = n_marks
        self.observation_window = observation_window
        self.train_fraction = train_fraction
        self.val_fraction = val_fraction
        self.seed = seed

        raw = self.load_raw_data()
        processed = self.preprocess(raw)
        all_sequences = self.build_sequences(processed)
        self.sequences = self._split_sequences(all_sequences)

    # ------------------------------------------------------------------
    # BaseDataset interface
    # ------------------------------------------------------------------

    def load_raw_data(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def preprocess(self, raw_data: np.random.Generator) -> np.random.Generator:
        return raw_data

    def build_sequences(self, processed_data: Any) -> list[EventSequence]:
        rng: np.random.Generator = processed_data
        sequences: list[EventSequence] = []
        for index in range(self.n_sequences):
            eigenvalues = _sample_ginibre_eigenvalues(self.n_events, rng)
            sequence = _build_sequence(
                eigenvalues=eigenvalues,
                sequence_id=f"ginibre_{index:06d}",
                n_marks=self.n_marks,
                observation_window=self.observation_window,
            )
            sequences.append(sequence)
        return sequences

    # ------------------------------------------------------------------
    # Train / val / test split
    # ------------------------------------------------------------------

    def _split_sequences(self, sequences: list[EventSequence]) -> list[EventSequence]:
        total = len(sequences)
        if total == 0:
            return []

        train_end = max(1, int(total * self.train_fraction))
        val_end = min(total, train_end + int(total * self.val_fraction))

        if self.split == "train":
            return sequences[:train_end]
        if self.split == "val":
            return sequences[train_end:val_end]
        if self.split == "test":
            return sequences[val_end:]
        raise ValueError(f"Unknown split: {self.split!r}. Expected 'train', 'val', or 'test'.")
