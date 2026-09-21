from __future__ import annotations

import pytest
import torch

from rtt_tpp.data.datasets.ginibre import GinibreDataset


@pytest.fixture
def default_dataset() -> GinibreDataset:
    return GinibreDataset(n_sequences=20, n_events=16, split="train", seed=42)


def test_ginibre_dataset_train_length(default_dataset: GinibreDataset) -> None:
    expected = max(1, int(20 * 0.8))
    assert len(default_dataset) == expected


def test_ginibre_dataset_val_length() -> None:
    dataset = GinibreDataset(n_sequences=20, n_events=16, split="val", seed=42)
    expected = int(20 * 0.1)
    assert len(dataset) == expected


def test_ginibre_dataset_test_length() -> None:
    train = GinibreDataset(n_sequences=20, n_events=16, split="train", seed=42)
    val = GinibreDataset(n_sequences=20, n_events=16, split="val", seed=42)
    test = GinibreDataset(n_sequences=20, n_events=16, split="test", seed=42)
    assert len(train) + len(val) + len(test) == 20


def test_ginibre_dataset_sequence_shapes(default_dataset: GinibreDataset) -> None:
    sample = default_dataset[0]
    n = 16

    assert sample.timestamps.shape == (n,), "timestamps shape mismatch"
    assert sample.marks.shape == (n,), "marks shape mismatch"
    assert sample.spatial_coords.shape == (n, 2), "spatial_coords shape mismatch"


def test_ginibre_dataset_timestamps_are_sorted(default_dataset: GinibreDataset) -> None:
    for seq in default_dataset:
        diffs = torch.diff(seq.timestamps)
        assert (diffs >= 0).all(), "timestamps are not monotonically non-decreasing"


def test_ginibre_dataset_timestamps_in_observation_window() -> None:
    window = 2.5
    dataset = GinibreDataset(n_sequences=10, n_events=16, observation_window=window, seed=0)
    for seq in dataset:
        assert seq.timestamps.min() >= 0.0
        assert seq.timestamps.max() < window


def test_ginibre_dataset_spatial_coords_in_natural_disk(default_dataset: GinibreDataset) -> None:
    """Eigenvalues live on D(0, sqrt(n)), the disk the circular law fills.

    The dataset deliberately does *not* rescale to the unit disk: the kernel
    used in training and sampling is GinibreDisk(R=sqrt(N)), and a unit-disk
    dataset would describe a process with O(1) expected points while the model
    assumed O(N). See ``_sample_ginibre_eigenvalues``.
    """
    n_events = 16
    radius = n_events ** 0.5
    for seq in default_dataset:
        radii = seq.spatial_coords.norm(dim=-1)
        assert (radii <= radius + 1e-4).all(), "eigenvalues should lie within D(0, sqrt(n))"


def test_ginibre_dataset_marks_are_valid() -> None:
    n_marks = 6
    dataset = GinibreDataset(n_sequences=10, n_events=32, n_marks=n_marks, seed=0)
    for seq in dataset:
        assert seq.marks.min() >= 0
        assert seq.marks.max() < n_marks


def test_ginibre_dataset_marks_dtype(default_dataset: GinibreDataset) -> None:
    sample = default_dataset[0]
    assert sample.marks.dtype == torch.float32


def test_ginibre_dataset_sequence_ids_are_unique(default_dataset: GinibreDataset) -> None:
    ids = [seq.sequence_id for seq in default_dataset]
    assert len(ids) == len(set(ids)), "sequence IDs are not unique"


def test_ginibre_dataset_reproducibility() -> None:
    ds1 = GinibreDataset(n_sequences=5, n_events=8, seed=99)
    ds2 = GinibreDataset(n_sequences=5, n_events=8, seed=99)
    for s1, s2 in zip(ds1, ds2):
        assert torch.allclose(s1.timestamps, s2.timestamps)
        assert torch.allclose(s1.spatial_coords, s2.spatial_coords)


def test_ginibre_dataset_different_seeds_differ() -> None:
    ds1 = GinibreDataset(n_sequences=5, n_events=8, seed=1)
    ds2 = GinibreDataset(n_sequences=5, n_events=8, seed=2)
    any_different = any(
        not torch.allclose(s1.timestamps, s2.timestamps) for s1, s2 in zip(ds1, ds2)
    )
    assert any_different, "different seeds should produce different sequences"


def test_ginibre_dataset_invalid_split_raises() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        GinibreDataset(n_sequences=10, n_events=8, split="bogus")


def test_ginibre_dataset_metadata_keys(default_dataset: GinibreDataset) -> None:
    sample = default_dataset[0]
    for key in ("dataset", "n_events", "n_marks", "observation_window"):
        assert key in sample.metadata


def test_ginibre_dataset_collate_compatible() -> None:
    from rtt_tpp.data.base import collate_event_sequences

    n_events = 16
    dataset = GinibreDataset(n_sequences=6, n_events=n_events, split="train", seed=0)
    sequences = [dataset[i] for i in range(3)]

    assert all(seq.timestamps.shape[0] == n_events for seq in sequences), (
        "all sampled sequences must have n_events events before collation"
    )

    batch = collate_event_sequences(sequences)

    assert batch.timestamps.shape == (3, n_events)
    assert batch.inter_arrivals.shape == (3, n_events)
    assert batch.marks.shape == (3, n_events, 1)
    assert batch.spatial_coords.shape == (3, n_events, 2)
    assert batch.mask.shape == (3, n_events)
    assert batch.mask.all(), "all positions should be valid (no padding for same-length sequences)"
