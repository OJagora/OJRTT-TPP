from __future__ import annotations

"""Generate birth/death heatmaps for a fixed configuration on the Ginibre disk.

The birth panel evaluates the backward birth rate on a spatial grid over the disk.
The death panel shows a smoothed visualization of pointwise death rates assigned to
the points in the current configuration, since the backward death rate is only
defined on existing points.

Usage examples
--------------
    python scripts/plot_glauber_heatmaps.py --t-min 0.0 --t-max 5.0 --n-t-values 8
  python scripts/plot_glauber_heatmaps.py --config-path outputs/config.npz --score-mode gnn \
      --checkpoint-path experiments/runs/.../checkpoints/best.ckpt

The score source is chosen with ``--score-mode``:

``oracle``
    Exact f^* from :mod:`rtt_tpp.noising.oracle` -- the analytic Schur
    complement of the Janossy kernel.  Ground truth, no checkpoint, no
    training.  The finite Ginibre ensemble is a projection DPP, so the
    Janossy kernel diverges as t -> 0; times below ``--oracle-t-min`` are
    raised to it and the substitution is reported.
``gnn``
    A trained Janossy GNN checkpoint (``--checkpoint-path``).
``zero``
    f^* = 0, i.e. the bare Poisson term (1 - e^{-t}) sigma.  A baseline, not
    the backward field.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rtt_tpp.samplers.glauber_backward import (  # noqa: E402
    GinibreDisk,
    all_rates,
    load_gnn_score_fn,
    sample_poisson_config,
)
from rtt_tpp.noising.oracle import make_oracle_score_fn  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot birth and death heatmaps over the Ginibre disk for a configuration."
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Optional .npy/.npz file containing a complex configuration.",
    )
    parser.add_argument(
        "--n-events",
        type=int,
        default=64,
        help="Number of points to sample when no configuration file is provided.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Disk radius. Defaults to sqrt(n_events).",
    )
    parser.add_argument(
        "--t-min",
        type=float,
        default=0.0,
        help="Minimum backward time used when generating a time grid.",
    )
    parser.add_argument(
        "--t-max",
        type=float,
        default=5.0,
        help="Maximum backward time used when generating a time grid.",
    )
    parser.add_argument(
        "--n-t-values",
        type=int,
        default=8,
        help="Number of time values between t_min and t_max.",
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=None,
        help="Optional explicit backward times that override the generated time grid.",
    )
    parser.add_argument("--grid-size", type=int, default=128, help="Grid resolution per axis.")
    parser.add_argument(
        "--plot-scale",
        choices=("linear", "log"),
        default="linear",
        help="Color scale used for the rendered rate maps.",
    )
    parser.add_argument(
        "--death-bandwidth",
        type=float,
        default=None,
        help="Gaussian smoothing bandwidth for the death-rate point cloud. Defaults to 0.08 * radius.",
    )
    parser.add_argument(
        "--score-mode",
        choices=("zero", "gnn", "oracle"),
        default="gnn",
        help="Score source used by the backward rates: exact oracle, trained GNN, or zero.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=ROOT / "experiments" / "runs" / "very_big" / "checkpoints" / "best.ckpt",
        help="Optional Janossy GNN checkpoint used when --score-mode=gnn.",
    )
    parser.add_argument(
        "--max-eta",
        type=int,
        default=7,
        help="Maximum configuration size expected by the GNN score adapter.",
    )
    parser.add_argument(
        "--oracle-t-min",
        type=float,
        default=1.0e-3,
        help=(
            "Smallest diffusion time the exact oracle will accept (--score-mode=oracle). "
            "Requested times below it are raised to it."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device for the optional GNN score adapter.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for sampling.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory where the rendered figure will be saved.",
    )
    parser.add_argument(
        "--figure-name",
        type=str,
        default="glauber_heatmaps.png",
        help="Output figure filename.",
    )
    parser.add_argument(
        "--config-json",
        type=str,
        default=None,
        help="Optional inline JSON array of [real, imag] pairs for a configuration.",
    )
    return parser.parse_args()


def load_configuration(args: argparse.Namespace, radius: float, rng: np.random.Generator) -> np.ndarray:
    if args.config_json is not None:
        raw_points = json.loads(args.config_json)
        points = np.asarray([complex(float(real), float(imag)) for real, imag in raw_points], dtype=complex)
        return points

    if args.config_path is not None:
        loaded = np.load(args.config_path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            for key in ("eta", "points", "config", "x"):
                if key in loaded.files:
                    array = loaded[key]
                    break
            else:
                array = loaded[loaded.files[0]]
        else:
            array = loaded

        array = np.asarray(array)
        if array.ndim == 2 and array.shape[1] == 2:
            return array[:, 0].astype(np.float64) + 1j * array[:, 1].astype(np.float64)
        return array.astype(np.complex128, copy=False)

    return sample_poisson_config(args.n_events, radius, rng)


def build_score_fn(args: argparse.Namespace, gd: GinibreDisk, n_reference: int):
    if args.score_mode == "oracle":
        # OracleScoreFn satisfies the sampler's ScoreFn protocol and exposes
        # batch_scores, so all_rates() takes the batched path unchanged.
        return make_oracle_score_fn(gd, n_points=n_reference, t_min=float(args.oracle_t_min))

    if args.score_mode == "gnn":
        if args.checkpoint_path is None:
            raise ValueError("--checkpoint-path is required when --score-mode=gnn")
        if not Path(args.checkpoint_path).is_file():
            raise FileNotFoundError(
                f"no checkpoint at {args.checkpoint_path}. Point --checkpoint-path at a "
                "trained run, or use --score-mode=oracle for the exact Ginibre rates "
                "(no checkpoint needed)."
            )
        return load_gnn_score_fn(
            checkpoint_path=args.checkpoint_path,
            max_eta=args.max_eta,
            device=args.device,
        )

    def zero_score_fn(*_args, **_kwargs) -> float:
        return 0.0

    return zero_score_fn


def make_grid(radius: float, grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(-radius, radius, grid_size, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
    mask = grid_x * grid_x + grid_y * grid_y <= radius * radius
    grid_points = grid_x.ravel() + 1j * grid_y.ravel()
    return grid_x, grid_y, mask, grid_points


def smooth_death_rates(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    if len(points) == 0:
        return np.zeros_like(grid_x, dtype=np.float32)

    dx = grid_x[..., None] - np.real(points)[None, None, :]
    dy = grid_y[..., None] - np.imag(points)[None, None, :]
    dist2 = dx * dx + dy * dy
    kernel = np.exp(-0.5 * dist2 / max(bandwidth * bandwidth, 1e-12))
    smoothed = np.sum(kernel * weights[None, None, :], axis=-1)
    normalizer = 2.0 * math.pi * max(bandwidth * bandwidth, 1e-12)
    return (smoothed / normalizer).astype(np.float32)


def apply_plot_scale(rate_map: np.ndarray, scale: str) -> np.ndarray:
    if scale == "log":
        floor = np.finfo(np.float32).tiny
        return np.log(np.maximum(rate_map, floor)).astype(np.float32)
    return rate_map


def compute_heatmaps(
    gd: GinibreDisk,
    eta: np.ndarray,
    times: list[float],
    grid_points: np.ndarray,
    grid_shape: tuple[int, int],
    n_reference: int,
    radius: float,
    score_fn,
    death_bandwidth: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    birth_maps: list[np.ndarray] = []
    death_maps: list[np.ndarray] = []

    grid_x = np.real(grid_points).reshape(grid_shape)
    grid_y = np.imag(grid_points).reshape(grid_shape)

    for t in times:
        rates = all_rates(gd, eta, float(t), n_reference, radius, score_fn, grid_points)
        birth_map = np.asarray(rates["birth_rates"], dtype=np.float32).reshape(grid_shape)
        death_points = np.asarray(rates["death_rates"], dtype=np.float32)
        death_map = smooth_death_rates(
            grid_x=grid_x,
            grid_y=grid_y,
            points=eta,
            weights=death_points,
            bandwidth=death_bandwidth,
        )

        birth_maps.append(birth_map)
        death_maps.append(death_map)

    return birth_maps, death_maps


def plot_heatmaps(
    eta: np.ndarray,
    times: list[float],
    mask: np.ndarray,
    birth_maps: list[np.ndarray],
    death_maps: list[np.ndarray],
    radius: float,
    plot_scale: str,
    output_path: Path,
) -> None:
    n_times = len(times)
    fig, axes = plt.subplots(
        2,
        n_times,
        figsize=(4.0 * n_times, 7.5),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    if n_times == 1:
        axes = np.asarray(axes).reshape(2, 1)

    display_birth_maps = [apply_plot_scale(birth_map, plot_scale) for birth_map in birth_maps]
    display_death_maps = [apply_plot_scale(death_map, plot_scale) for death_map in death_maps]

    birth_vmax = max(float(np.nanmax(birth_map[mask])) for birth_map in display_birth_maps) if display_birth_maps else 1.0
    death_vmax = max(float(np.nanmax(death_map[mask])) for death_map in display_death_maps) if display_death_maps else 1.0
    birth_vmax = birth_vmax if birth_vmax > 0 else 1.0
    death_vmax = death_vmax if death_vmax > 0 else 1.0
    birth_vmin = min(float(np.nanmin(birth_map[mask])) for birth_map in display_birth_maps) if display_birth_maps else 0.0
    death_vmin = min(float(np.nanmin(death_map[mask])) for death_map in display_death_maps) if display_death_maps else 0.0

    image_handles = {"birth": None, "death": None}

    for col, t in enumerate(times):
        birth_ax = axes[0, col]
        death_ax = axes[1, col]

        birth_img = np.ma.masked_where(~mask, display_birth_maps[col])
        death_img = np.ma.masked_where(~mask, display_death_maps[col])

        image_handles["birth"] = birth_ax.imshow(
            birth_img,
            origin="lower",
            extent=(-radius, radius, -radius, radius),
            cmap="magma",
            vmin=birth_vmin,
            vmax=birth_vmax,
            interpolation="bilinear",
        )
        image_handles["death"] = death_ax.imshow(
            death_img,
            origin="lower",
            extent=(-radius, radius, -radius, radius),
            cmap="viridis",
            vmin=death_vmin,
            vmax=death_vmax,
            interpolation="bilinear",
        )

        if len(eta) > 0:
            birth_ax.scatter(np.real(eta), np.imag(eta), s=16, c="#f8f8f2", edgecolors="#111111", linewidths=0.3)
            death_ax.scatter(np.real(eta), np.imag(eta), s=16, c="#f8f8f2", edgecolors="#111111", linewidths=0.3)

        for ax in (birth_ax, death_ax):
            ax.set_xlim(-radius, radius)
            ax.set_ylim(-radius, radius)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            circle = plt.Circle((0.0, 0.0), radius, fill=False, color="white", linewidth=0.8, alpha=0.65)
            ax.add_patch(circle)

        scale_label = "log" if plot_scale == "log" else "linear"
        birth_ax.set_title(f"Birth density ({scale_label})\n$t={t:.2f}$")
        death_ax.set_title(f"Death density ({scale_label})\n$t={t:.2f}$")

    colorbar_label = "birth rate" if plot_scale == "linear" else "log birth rate"
    fig.colorbar(image_handles["birth"], ax=axes[0, :].ravel().tolist(), shrink=0.88, pad=0.02, label=colorbar_label)
    colorbar_label = "smoothed death rate" if plot_scale == "linear" else "log smoothed death rate"
    fig.colorbar(image_handles["death"], ax=axes[1, :].ravel().tolist(), shrink=0.88, pad=0.02, label=colorbar_label)

    axes[0, 0].set_ylabel("Birth")
    axes[1, 0].set_ylabel("Death")
    fig.suptitle("Backward Glauber rate heatmaps over the disk", fontsize=15)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    radius = float(args.radius) if args.radius is not None else math.sqrt(float(args.n_events))
    eta = load_configuration(args, radius, rng)
    gd = GinibreDisk(R=radius)
    n_reference = len(eta) if (args.config_path is not None or args.config_json is not None) else int(args.n_events)
    score_fn = build_score_fn(args, gd, n_reference)

    if args.times is not None:
        times = [float(value) for value in args.times]
    else:
        times = list(np.linspace(float(args.t_min), float(args.t_max), int(args.n_t_values), dtype=np.float32))

    if args.score_mode == "oracle":
        t_min = float(args.oracle_t_min)
        raised = [float(t) for t in times if float(t) < t_min]
        if raised:
            print(
                f"[oracle] {len(raised)} requested time(s) below t_min={t_min:g} raised to it: "
                + ", ".join(f"{t:g}" for t in raised)
            )
        times = [max(float(t), t_min) for t in times]
    grid_x, grid_y, mask, grid_points = make_grid(radius, int(args.grid_size))
    death_bandwidth = float(args.death_bandwidth) if args.death_bandwidth is not None else 0.08 * radius

    birth_maps, death_maps = compute_heatmaps(
        gd=gd,
        eta=eta,
        times=times,
        grid_points=grid_points,
        grid_shape=grid_x.shape,
        n_reference=n_reference,
        radius=radius,
        score_fn=score_fn,
        death_bandwidth=death_bandwidth,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / args.figure_name
    plot_heatmaps(
        eta=eta,
        times=times,
        mask=mask,
        birth_maps=birth_maps,
        death_maps=death_maps,
        radius=radius,
        plot_scale=args.plot_scale,
        output_path=output_path,
    )

    print(f"Saved heatmap figure to {output_path}")
    print(f"Configuration size: {len(eta)} points; reference N={n_reference}; radius={radius:.4f}; times={times}")


if __name__ == "__main__":
    main()
