from __future__ import annotations

import numpy as np
import pytest

from rtt_tpp.utils.fano import (
    compute_fano_factor,
    fano_factor_arbitrary_space,
    fano_factor_unit_disk,
    fano_factor_unit_disk_checked,
)


def _sample_uniform_unit_disk(n_points: int, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_points)
    r = np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])


def test_compute_fano_factor_known_values():
    counts = np.array([1, 2, 3, 4, 5], dtype=float)
    fano = compute_fano_factor(counts)
    assert fano == pytest.approx(np.var(counts) / np.mean(counts))


def test_fano_factor_arbitrary_space_uniform_poisson_like_is_near_one():
    rng = np.random.default_rng(123)
    n_points = int(rng.poisson(5000))
    points = rng.uniform(0.0, 1.0, size=(n_points, 2))

    fano = fano_factor_arbitrary_space(points, bins=(20, 20), bounds=[(0.0, 1.0), (0.0, 1.0)])
    assert 0.6 < fano < 1.4


def test_fano_factor_arbitrary_space_clustered_is_larger_than_one():
    rng = np.random.default_rng(321)
    n1, n2 = 2500, 2500

    c1 = rng.normal(loc=(0.30, 0.30), scale=0.06, size=(n1, 2))
    c2 = rng.normal(loc=(0.70, 0.70), scale=0.06, size=(n2, 2))
    points = np.vstack([c1, c2])
    points = np.clip(points, 0.0, 1.0)

    fano = fano_factor_arbitrary_space(points, bins=(20, 20), bounds=[(0.0, 1.0), (0.0, 1.0)])
    assert fano > 1.5


def test_fano_factor_unit_disk_uniform_poisson_like_is_near_one():
    rng = np.random.default_rng(222)
    n_points = int(rng.poisson(7000))
    points = _sample_uniform_unit_disk(n_points, rng)

    fano = fano_factor_unit_disk(points, grid_size=20, subgrid_size=20)
    assert 0.6 < fano < 1.4


def test_fano_factor_unit_disk_rejects_out_of_disk_points():
    points = np.array([[0.0, 0.0], [1.1, 0.0]], dtype=float)
    with pytest.raises(ValueError, match="unit disk"):
        _ = fano_factor_unit_disk(points)


def test_fano_factor_unit_disk_clip_accepts_out_of_disk_points():
    """on_overflow="clip" projects stragglers onto the boundary instead."""
    rng = np.random.default_rng(555)
    points = _sample_uniform_unit_disk(2000, rng)
    points[0] = [1.05, 0.0]

    fano = fano_factor_unit_disk(
        points, grid_size=10, subgrid_size=10, on_overflow="clip"
    )
    assert np.isfinite(fano)


def test_fano_factor_unit_disk_disk_radius_is_the_principled_route():
    """Scaling by a known R is data-independent; rescaling by the max is not.

    The same configuration on D(0, R) must give the same answer as its exact
    image in the unit disk. ``on_overflow="rescale"`` cannot: it normalises by
    the largest observed radius, so it moves every point by a random amount.
    """
    rng = np.random.default_rng(777)
    unit = _sample_uniform_unit_disk(4000, rng)
    radius = 3.0
    scaled = unit * radius

    ref = fano_factor_unit_disk(unit, grid_size=10, subgrid_size=10)
    via_radius = fano_factor_unit_disk(
        scaled, grid_size=10, subgrid_size=10, disk_radius=radius
    )
    assert via_radius == pytest.approx(ref, rel=1e-9)


def test_fano_factor_unit_disk_rejects_unknown_overflow_mode():
    points = np.array([[0.0, 0.0], [1.1, 0.0]], dtype=float)
    with pytest.raises(ValueError, match="on_overflow"):
        _ = fano_factor_unit_disk(points, on_overflow="shrug")


def test_fano_factor_unit_disk_accepts_tiny_boundary_overflow():
    points = np.array(
        [
            [1.0 + 5e-8, 0.0],
            [0.0, 1.0],
            [-0.5, 0.5],
            [0.2, -0.1],
        ],
        dtype=float,
    )
    fano = fano_factor_unit_disk(points, grid_size=6, subgrid_size=8)
    assert np.isfinite(fano)


def test_fano_factor_unit_disk_checked_returns_nan_for_too_few_points():
    points = np.array([[0.2, 0.3]], dtype=float)
    fano = fano_factor_unit_disk_checked(points, min_points=2)
    assert np.isnan(fano)


def test_fano_factor_unit_disk_rejects_non_positive_tol():
    points = np.array([[0.0, 0.0], [0.2, 0.1]], dtype=float)
    with pytest.raises(ValueError, match="tol"):
        _ = fano_factor_unit_disk(points, tol=0.0)
