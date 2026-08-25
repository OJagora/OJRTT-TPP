"""
Generate N=25 ginibres using the backward sampler, save them, and validate
by computing metrics (pairwise distance, Fano factor) and comparing against
true ginibres generated via ginibre.py.
Runs with 
python scripts/generate_and_validate_ginibres.py --n-samples 25 --n-points 64
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rtt_tpp.noising.janossy_core import GinibreDisk
from rtt_tpp.samplers.glauber_backward import (
    load_gnn_score_fn,
    thinning_backward,
)
from rtt_tpp.data.datasets.ginibre import GinibreDataset, _sample_ginibre_eigenvalues
from rtt_tpp.utils.fano import fano_factor_unit_disk_checked


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Compute all pairwise distances between complex points.
    
    Parameters
    ----------
    points : np.ndarray
        Complex array of shape (n,)
        
    Returns
    -------
    distances : np.ndarray
        Upper triangle of pairwise distance matrix, shape (n*(n-1)/2,)
    """
    if len(points) <= 1:
        return np.array([], dtype=np.float64)
    
    dists = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dists.append(np.abs(points[i] - points[j]))
    return np.array(dists, dtype=np.float64)


def min_pairwise_distance(points: np.ndarray) -> float:
    """Compute minimum pairwise distance."""
    if len(points) <= 1:
        return 0.0
    dists = pairwise_distances(points)
    return float(np.min(dists)) if len(dists) > 0 else 0.0


def mean_pairwise_distance(points: np.ndarray) -> float:
    """Compute mean pairwise distance."""
    if len(points) <= 1:
        return 0.0
    dists = pairwise_distances(points)
    return float(np.mean(dists)) if len(dists) > 0 else 0.0


def compute_metrics(points: np.ndarray, disk_radius: float) -> dict:
    """Compute metrics for a point configuration.
    
    Parameters
    ----------
    points : np.ndarray
        Complex array of eigenvalues/points.
    disk_radius : float
        Radius of the disk for Fano factor calculation.
        
    Returns
    -------
    metrics : dict
        Dictionary with keys:
        - n_points: int, number of points
        - min_dist: float, minimum pairwise distance
        - mean_dist: float, mean pairwise distance
        - max_dist: float, maximum pairwise distance
        - fano_factor: float, spatial Fano factor
    """
    n = len(points)
    min_d = min_pairwise_distance(points)
    mean_d = mean_pairwise_distance(points)
    
    dists = pairwise_distances(points)
    max_d = float(np.max(dists)) if len(dists) > 0 else 0.0
    
    # Convert to (x, y) coordinates for Fano computation
    spatial_coords = np.column_stack([np.real(points), np.imag(points)])
    fano = fano_factor_unit_disk_checked(
        spatial_coords,
        grid_size=20,
        subgrid_size=20,
        min_points=5,
        disk_radius=disk_radius,
        # A few Ginibre eigenvalues sit just outside D(0, sqrt(N)) (edge of the
        # spectrum). Project those onto the boundary, as the dataset does --
        # never rescale by the sample maximum, which would make the statistic
        # depend on an extreme order statistic.
        on_overflow="clip",
    )
    
    return {
        "n_points": int(n),
        "min_dist": float(min_d),
        "mean_dist": float(mean_d),
        "max_dist": float(max_d),
        "fano_factor": float(fano),
    }


def generate_ginibres(
    n_samples: int,
    n_points: int,
    checkpoint_path: Path,
    output_path: Path,
    device: str = "cpu",
    seed: int = 42,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Generate ginibres using the backward sampler and save incrementally.
    
    Parameters
    ----------
    n_samples : int
        Number of ginibres to generate.
    n_points : int
        Target number of points per ginibre.
    checkpoint_path : Path
        Path to the trained GNN checkpoint.
    output_path : Path
        Path to save ginibres incrementally.
    device : str
        Device for GNN inference.
    seed : int
        Random seed.
    rng : np.random.Generator or None
        Random number generator. If None, a new one is created.
        
    Returns
    -------
    ginibres : list of np.ndarray
        List of generated complex eigenvalue arrays.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    
    print(f"Loading checkpoint from {checkpoint_path}...")
    score_fn = load_gnn_score_fn(
        checkpoint_path=checkpoint_path,
        max_eta=30,  # must match training config; 2*n_points was 16x too large → OOM
        device=device,
    )
    
    disk_radius = float(np.sqrt(n_points))
    gd = GinibreDisk(R=disk_radius)
    
    ginibres = []
    print(f"Generating {n_samples} ginibres with target {n_points} points each...")
    print(f"Saving incrementally to {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    for i in range(n_samples):
        # Clear GPU memory between iterations to avoid accumulation
        if device.lower().startswith('cuda'):
            torch.cuda.empty_cache()

        t0 = perf_counter()
        
        eta, _ = thinning_backward(
            gd,
            score_fn,
            T=2.0,
            N=n_points,
            R=disk_radius,
            n_birth_proposals=100,
            rng=rng,
            record_trajectory=False,
            dt_max=0.2,
            majorant_scale=1.5,
            max_steps=5000,
        )
        
        elapsed = perf_counter() - t0
        print(f"  Sample {i+1}/{n_samples}: |η|={len(eta)} (target={n_points}), t={elapsed:.2f}s")
        ginibres.append(eta)
        
        # Save incrementally
        _save_ginibres_incremental(ginibres, output_path)

    return ginibres


def _save_ginibres_incremental(ginibres: list[np.ndarray], output_path: Path) -> None:
    """Save ginibres to file (overwrites to update with latest samples)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to list of real/imag for serialization
    data = {f"ginibre_{i}_real": np.real(g) for i, g in enumerate(ginibres)}
    data.update({f"ginibre_{i}_imag": np.imag(g) for i, g in enumerate(ginibres)})
    
    np.savez_compressed(output_path, **data)
    print(f"    [checkpoint] Saved {len(ginibres)} samples to {output_path.name}")


def generate_true_ginibres(
    n_samples: int,
    n_points: int,
    seed: int = 42,
) -> list[np.ndarray]:
    """Generate true ginibres using GinibreDataset.
    
    This matches the approach in ginibre_e2e.ipynb: creates a GinibreDataset
    and extracts spatial coordinates (point clouds) from generated sequences.
    
    Parameters
    ----------
    n_samples : int
        Number of ginibres to generate.
    n_points : int
        Number of points per ginibre.
    seed : int
        Random seed.
        
    Returns
    -------
    ginibres : list of np.ndarray
        List of true ginibre point clouds (complex coordinates), shape (n_points,).
    """
    print(f"Generating {n_samples} true ginibres with {n_points} points each using GinibreDataset...")
    
    # Create dataset following the notebook's approach
    dataset = GinibreDataset(
        n_sequences=n_samples,
        n_events=n_points,
        n_marks=4,
        observation_window=1.0,
        split="train",
        seed=seed,
    )
    
    true_ginibres = []
    
    # Extract point clouds from dataset sequences
    for i in range(len(dataset)):
        sequence = dataset[i]
        
        # spatial_coords are (Re, Im) pairs representing points in the disk
        spatial_coords = sequence.spatial_coords.numpy()  # shape (n_points, 2)
        
        # Convert to complex representation for consistency with backward sampler output
        point_cloud = spatial_coords[:, 0] + 1j * spatial_coords[:, 1]
        
        true_ginibres.append(point_cloud)
    
    return true_ginibres


def save_ginibres(ginibres: list[np.ndarray], output_path: Path) -> None:
    """Save ginibres to a compressed numpy file.
    
    Parameters
    ----------
    ginibres : list of np.ndarray
        List of ginibre arrays to save.
    output_path : Path
        Output file path (will be .npz).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to list of real/imag for serialization
    data = {f"ginibre_{i}_real": np.real(g) for i, g in enumerate(ginibres)}
    data.update({f"ginibre_{i}_imag": np.imag(g) for i, g in enumerate(ginibres)})
    
    np.savez_compressed(output_path, **data)
    print(f"Saved {len(ginibres)} ginibres to {output_path}")



def load_ginibres(input_path: Path) -> list[np.ndarray]:
    """Load ginibres from a compressed numpy file.
    
    Parameters
    ----------
    input_path : Path
        Input .npz file path.
        
    Returns
    -------
    ginibres : list of np.ndarray
        List of loaded ginibre arrays.
    """
    data = np.load(input_path)
    
    # Reconstruct complex arrays
    i = 0
    ginibres = []
    while f"ginibre_{i}_real" in data:
        real_part = data[f"ginibre_{i}_real"]
        imag_part = data[f"ginibre_{i}_imag"]
        ginibres.append(real_part + 1j * imag_part)
        i += 1
    
    print(f"Loaded {len(ginibres)} ginibres from {input_path}")
    return ginibres


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and validate ginibres using backward sampler."
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=25,
        help="Number of ginibres to generate.",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=64,
        help="Target number of points per ginibre.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Path to trained GNN checkpoint. If None, will try to find one.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for GNN inference.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "generated_ginibres",
        help="Output directory for saved ginibres and metrics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip generation and load from file instead.",
    )
    parser.add_argument(
        "--skip-true-ginibres",
        action="store_true",
        help="Skip generating true ginibres for comparison.",
    )
    
    args = parser.parse_args()
    
    # Find checkpoint if not provided
    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        # Try to find a checkpoint
        search_paths = [
            ROOT / "experiments" / "runs" / "very_big" / "checkpoints" / "best.ckpt",
        ]
        for p in search_paths:
            if p.exists():
                checkpoint_path = p
                break
        
        if checkpoint_path is None:
            print("Error: Could not find checkpoint. Please specify with --checkpoint-path")
            sys.exit(1)
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)
    
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    disk_radius = float(np.sqrt(args.n_points))
    rng = np.random.default_rng(args.seed)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Generate or load backward-sampled ginibres
    # ─────────────────────────────────────────────────────────────────────────
    
    backward_path = output_dir / f"backward_ginibres_n{args.n_samples}_p{args.n_points}.npz"
    
    if not args.skip_generation and not backward_path.exists():
        backward_ginibres = generate_ginibres(
            n_samples=args.n_samples,
            n_points=args.n_points,
            checkpoint_path=checkpoint_path,
            output_path=backward_path,
            device=args.device,
            seed=args.seed,
            rng=rng,
        )
    else:
        backward_ginibres = load_ginibres(backward_path)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Generate true ginibres
    # ─────────────────────────────────────────────────────────────────────────
    
    if not args.skip_true_ginibres:
        true_ginibres = generate_true_ginibres(
            n_samples=args.n_samples,
            n_points=args.n_points,
            seed=args.seed + 1000,
        )
        true_path = output_dir / f"true_ginibres_n{args.n_samples}_p{args.n_points}.npz"
        save_ginibres(true_ginibres, true_path)
    else:
        true_path = output_dir / f"true_ginibres_n{args.n_samples}_p{args.n_points}.npz"
        if true_path.exists():
            true_ginibres = load_ginibres(true_path)
        else:
            print("Skipping true ginibre generation and comparison.")
            true_ginibres = None
    
    # ─────────────────────────────────────────────────────────────────────────
    # Compute metrics
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n" + "="*70)
    print("Computing metrics for backward-sampled ginibres...")
    print("="*70)
    
    backward_metrics = []
    for i, g in enumerate(backward_ginibres):
        metrics = compute_metrics(g, disk_radius)
        backward_metrics.append(metrics)
        print(f"  Sample {i+1}: n={metrics['n_points']}, min_d={metrics['min_dist']:.4f}, "
              f"mean_d={metrics['mean_dist']:.4f}, fano={metrics['fano_factor']:.4f}")
    
    if true_ginibres is not None:
        print("\n" + "="*70)
        print("Computing metrics for true ginibres...")
        print("="*70)
        
        true_metrics = []
        for i, g in enumerate(true_ginibres):
            metrics = compute_metrics(g, disk_radius)
            true_metrics.append(metrics)
            print(f"  Sample {i+1}: n={metrics['n_points']}, min_d={metrics['min_dist']:.4f}, "
                  f"mean_d={metrics['mean_dist']:.4f}, fano={metrics['fano_factor']:.4f}")
    else:
        true_metrics = None
    
    # ─────────────────────────────────────────────────────────────────────────
    # Statistics and comparison
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    def stats_from_metrics(metrics: list[dict], name: str) -> dict:
        n_points = np.array([m["n_points"] for m in metrics])
        min_dists = np.array([m["min_dist"] for m in metrics])
        mean_dists = np.array([m["mean_dist"] for m in metrics])
        max_dists = np.array([m["max_dist"] for m in metrics])
        fanos = np.array([m["fano_factor"] for m in metrics])
        
        # Filter out NaNs for Fano
        fanos_valid = fanos[~np.isnan(fanos)]
        
        stats = {
            "name": name,
            "n_samples": len(metrics),
            "n_points": {
                "mean": float(np.mean(n_points)),
                "std": float(np.std(n_points)),
                "min": float(np.min(n_points)),
                "max": float(np.max(n_points)),
            },
            "min_dist": {
                "mean": float(np.mean(min_dists)),
                "std": float(np.std(min_dists)),
                "min": float(np.min(min_dists)),
                "max": float(np.max(min_dists)),
            },
            "mean_dist": {
                "mean": float(np.mean(mean_dists)),
                "std": float(np.std(mean_dists)),
                "min": float(np.min(mean_dists)),
                "max": float(np.max(mean_dists)),
            },
            "max_dist": {
                "mean": float(np.mean(max_dists)),
                "std": float(np.std(max_dists)),
                "min": float(np.min(max_dists)),
                "max": float(np.max(max_dists)),
            },
            "fano_factor": {
                "n_valid": int(len(fanos_valid)),
                "mean": float(np.mean(fanos_valid)) if len(fanos_valid) > 0 else np.nan,
                "std": float(np.std(fanos_valid)) if len(fanos_valid) > 0 else np.nan,
                "min": float(np.min(fanos_valid)) if len(fanos_valid) > 0 else np.nan,
                "max": float(np.max(fanos_valid)) if len(fanos_valid) > 0 else np.nan,
            },
        }
        return stats
    
    backward_stats = stats_from_metrics(backward_metrics, "Backward-sampled ginibres")
    
    print("\n" + "─"*70)
    print("BACKWARD-SAMPLED GINIBRES")
    print("─"*70)
    print(f"Number of points: {backward_stats['n_points']['mean']:.2f} ± {backward_stats['n_points']['std']:.2f} "
          f"(range: {backward_stats['n_points']['min']:.0f}–{backward_stats['n_points']['max']:.0f})")
    print(f"Min pairwise distance: {backward_stats['min_dist']['mean']:.4f} ± {backward_stats['min_dist']['std']:.4f}")
    print(f"Mean pairwise distance: {backward_stats['mean_dist']['mean']:.4f} ± {backward_stats['mean_dist']['std']:.4f}")
    print(f"Max pairwise distance: {backward_stats['max_dist']['mean']:.4f} ± {backward_stats['max_dist']['std']:.4f}")
    print(f"Fano factor: {backward_stats['fano_factor']['mean']:.4f} ± {backward_stats['fano_factor']['std']:.4f} "
          f"(n={backward_stats['fano_factor']['n_valid']})")
    
    if true_metrics is not None:
        true_stats = stats_from_metrics(true_metrics, "True ginibres")
        
        print("\n" + "─"*70)
        print("TRUE GINIBRES (for comparison)")
        print("─"*70)
        print(f"Number of points: {true_stats['n_points']['mean']:.2f} ± {true_stats['n_points']['std']:.2f} "
              f"(range: {true_stats['n_points']['min']:.0f}–{true_stats['n_points']['max']:.0f})")
        print(f"Min pairwise distance: {true_stats['min_dist']['mean']:.4f} ± {true_stats['min_dist']['std']:.4f}")
        print(f"Mean pairwise distance: {true_stats['mean_dist']['mean']:.4f} ± {true_stats['mean_dist']['std']:.4f}")
        print(f"Max pairwise distance: {true_stats['max_dist']['mean']:.4f} ± {true_stats['max_dist']['std']:.4f}")
        print(f"Fano factor: {true_stats['fano_factor']['mean']:.4f} ± {true_stats['fano_factor']['std']:.4f} "
              f"(n={true_stats['fano_factor']['n_valid']})")
        
        print("\n" + "─"*70)
        print("COMPARISON")
        print("─"*70)
        
        def relative_diff(backward_val: float, true_val: float) -> float:
            if abs(true_val) < 1e-10:
                return 0.0
            return abs(backward_val - true_val) / abs(true_val) * 100
        
        print(f"Min distance rel. diff: {relative_diff(backward_stats['min_dist']['mean'], true_stats['min_dist']['mean']):.2f}%")
        print(f"Mean distance rel. diff: {relative_diff(backward_stats['mean_dist']['mean'], true_stats['mean_dist']['mean']):.2f}%")
        print(f"Fano factor rel. diff: {relative_diff(backward_stats['fano_factor']['mean'], true_stats['fano_factor']['mean']):.2f}%")
        
        all_stats = [backward_stats, true_stats]
    else:
        all_stats = [backward_stats]
    
    # Save summary to JSON
    summary_path = output_dir / f"metrics_summary_n{args.n_samples}_p{args.n_points}.json"
    with open(summary_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSummary saved to {summary_path}")
    
    # Save detailed metrics
    detailed_path = output_dir / f"metrics_detailed_n{args.n_samples}_p{args.n_points}.json"
    detailed = {
        "backward_metrics": backward_metrics,
        "true_metrics": true_metrics if true_metrics is not None else [],
    }
    with open(detailed_path, "w") as f:
        json.dump(detailed, f, indent=2)
    print(f"Detailed metrics saved to {detailed_path}")


if __name__ == "__main__":
    main()