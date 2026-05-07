from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_fano_factor(counts: np.ndarray) -> float:
    """Compute Fano factor from non-negative counts."""
    counts_arr = np.asarray(counts, dtype=float).reshape(-1)
    if counts_arr.size == 0:
        raise ValueError("counts must contain at least one element")
    if np.any(counts_arr < 0):
        raise ValueError("counts must be non-negative")

    mean_count = float(np.mean(counts_arr))
    if mean_count <= 0:
        raise ValueError("counts mean must be strictly positive")

    return float(np.var(counts_arr, ddof=0) / mean_count)


def _validate_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points must have shape (n_points, n_dims)")
    if pts.shape[0] == 0:
        raise ValueError("points must contain at least one point")
    if not np.isfinite(pts).all():
        raise ValueError("points must be finite")
    return pts


def _normalize_bins(bins: int | Sequence[int], n_dims: int) -> tuple[int, ...]:
    if isinstance(bins, int):
        if bins <= 0:
            raise ValueError("bins must be strictly positive")
        return (bins,) * n_dims

    bins_tuple = tuple(int(b) for b in bins)
    if len(bins_tuple) != n_dims:
        raise ValueError("bins sequence length must match points dimension")
    if any(b <= 0 for b in bins_tuple):
        raise ValueError("all bins must be strictly positive")
    return bins_tuple


def fano_factor_arbitrary_space(
    points: np.ndarray,
    bins: int | Sequence[int] = 10,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> float:
    """
    Estimate spatial Fano factor in an arbitrary bounded space.

    The domain is partitioned into equal-volume hyperrectangular quadrats,
    then Fano factor is computed over quadrat counts.
    """
    pts = _validate_points(points)
    n_dims = pts.shape[1]
    bins_tuple = _normalize_bins(bins, n_dims)

    if bounds is None:
        lo = np.min(pts, axis=0)
        hi = np.max(pts, axis=0)
        span = np.maximum(hi - lo, 1e-9)
        hi = lo + span
        range_per_dim = [(float(lo[d]), float(hi[d])) for d in range(n_dims)]
    else:
        if len(bounds) != n_dims:
            raise ValueError("bounds length must match points dimension")
        range_per_dim = []
        for d, (low, high) in enumerate(bounds):
            if not np.isfinite(low) or not np.isfinite(high):
                raise ValueError("bounds must be finite")
            if high <= low:
                raise ValueError(f"bounds[{d}] must satisfy high > low")
            range_per_dim.append((float(low), float(high)))

    counts, _ = np.histogramdd(pts, bins=bins_tuple, range=range_per_dim)
    return compute_fano_factor(counts)


def fano_factor_unit_disk(
    points: np.ndarray,
    grid_size: int = 20,
    subgrid_size: int = 20,
    tol: float = 1e-6,
    disk_radius: float | None = None,
) -> float:
    """
    Estimate area-corrected spatial Fano factor inside the unit disk.

    The partition uses equal-area polar quadrats inside the disk:
    - `grid_size` radial bands with edges `r_k = sqrt(k / grid_size)`
    - `subgrid_size` angular sectors.

    This avoids biased dispersion estimates from partial boundary cells.
    """
    pts = _validate_points(points)
    if pts.shape[1] != 2:
        raise ValueError("unit disk Fano factor expects 2D points")

    # Numerical trig/rounding can place a point infinitesimally outside the
    # boundary (e.g., r^2 = 1 + 1e-9). We project those tiny overflows back.
    if tol <= 0:
        raise ValueError("tol must be strictly positive")
    pts_safe = np.array(pts, copy=True)
    # If a disk radius is provided, scale coordinates into the unit disk.
    if disk_radius is not None:
        if disk_radius <= 0.0:
            raise ValueError("disk_radius must be strictly positive")
        pts_safe = pts_safe / float(disk_radius)

    radii_sq = pts_safe[:, 0] ** 2 + pts_safe[:, 1] ** 2
    max_r2 = float(np.max(radii_sq))
    # If points lie on a larger disk (max_r2 > 1 + tol) treat that as a
    # scale mismatch and map points into the unit disk by uniform scaling.
    if max_r2 > 1.0 + tol:
        scale_down = np.sqrt(max_r2)
        pts_safe = pts_safe / scale_down
        radii_sq = pts_safe[:, 0] ** 2 + pts_safe[:, 1] ** 2

    # Minor numeric overflows are projected back inside the unit circle.
    overflow = radii_sq > 1.0
    if np.any(overflow):
        scale = np.sqrt(radii_sq[overflow])
        pts_safe[overflow] = pts_safe[overflow] / scale[:, None]
        pts_safe[overflow] *= 1.0 - 1e-12
        radii_sq = pts_safe[:, 0] ** 2 + pts_safe[:, 1] ** 2

    if grid_size <= 0:
        raise ValueError("grid_size must be strictly positive")
    if subgrid_size <= 0:
        raise ValueError("subgrid_size must be strictly positive")

    radii = np.sqrt(radii_sq)
    angles = np.mod(np.arctan2(pts_safe[:, 1], pts_safe[:, 0]), 2.0 * np.pi)

    radial_edges = np.sqrt(np.linspace(0.0, 1.0, grid_size + 1))
    radial_idx = np.searchsorted(radial_edges, radii, side="right") - 1
    radial_idx = np.clip(radial_idx, 0, grid_size - 1)

    angle_width = 2.0 * np.pi / subgrid_size
    angular_idx = np.floor(angles / angle_width).astype(int)
    angular_idx = np.clip(angular_idx, 0, subgrid_size - 1)

    counts = np.zeros((grid_size, subgrid_size), dtype=float)
    np.add.at(counts, (radial_idx, angular_idx), 1.0)
    return compute_fano_factor(counts)


def fano_factor_unit_disk_checked(
    points: np.ndarray,
    grid_size: int = 20,
    subgrid_size: int = 20,
    min_points: int = 2,
    tol: float = 1e-6,
    disk_radius: float | None = None,
) -> float:
    """
    Convenience wrapper for robust unit-disk Fano evaluation.

    Returns ``nan`` when there are fewer than ``min_points`` points and otherwise
    delegates to ``fano_factor_unit_disk`` with the provided tolerance.
    """
    if min_points <= 0:
        raise ValueError("min_points must be strictly positive")

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (n_points, 2)")
    if pts.shape[0] < min_points:
        return float("nan")

    return fano_factor_unit_disk(
        pts,
        grid_size=grid_size,
        subgrid_size=subgrid_size,
        tol=tol,
        disk_radius=disk_radius,
    )
