from __future__ import annotations

"""Sample Ginibre point clouds, corrupt them, and plot delta vs corruption.

This script reuses the repo's Ginibre dataset generator, the custom spatial
perturbation operator, and the Janossy delta target used in training. It is
meant as an exploratory tool for understanding how the target distribution
changes as the corruption level t increases.
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtt_tpp.data.datasets.ginibre import GinibreDataset
from rtt_tpp.noising.custom import CustomPointProcessNoising
from rtt_tpp.noising.janossy_core import GinibreDisk, sample_one_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Ginibre delta samples versus corruption level.")
    parser.add_argument("--n-sequences", type=int, default=64, help="Number of Ginibre sequences to sample.")
    parser.add_argument("--n-events", type=int, default=64, help="Number of points per Ginibre sequence.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--n-t-values", type=int, default=12, help="Number of corruption levels to evaluate.")
    parser.add_argument("--t-min", type=float, default=0.05, help="Minimum corruption level.")
    parser.add_argument("--t-max", type=float, default=5.0, help="Maximum corruption level.")
    parser.add_argument("--queries-per-sequence", type=int, default=1, help="Number of delta samples per sequence and t.")
    parser.add_argument(
        "--query-mode",
        choices=("birth", "death", "both"),
        default="both",
        help="Whether to sample birth queries, death queries, or both.",
    )
    parser.add_argument(
        "--sampling-method",
        choices=("l_ensemble", "gibbs"),
        default="l_ensemble",
        help="Subset sampler used inside sample_one_delta.",
    )
    parser.add_argument(
        "--disk-radius",
        type=float,
        default=None,
        help="Birth disk radius. Defaults to sqrt(n_events) to match the Ginibre scale.",
    )
    parser.add_argument("--kill-probability", type=float, default=0.25, help="Base kill probability used by the noising process.")
    parser.add_argument("--birth-rate", type=float, default=0.15, help="Base birth rate used by the noising process.")
    parser.add_argument("--max-sequences", type=int, default=None, help="Optional cap on how many sequences to evaluate.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="Directory for plots and raw samples.")
    parser.add_argument("--figure-name", type=str, default="ginibre_delta_distribution.png", help="Output plot filename.")
    parser.add_argument("--samples-name", type=str, default="ginibre_delta_samples.npz", help="Output sample archive filename.")
    return parser.parse_args()


def sample_uniform_disk_complex(rng: np.random.Generator, radius: float) -> complex:
    r = radius * float(np.sqrt(rng.random()))
    theta = 2.0 * math.pi * float(rng.random())
    return complex(r * math.cos(theta), r * math.sin(theta))


def sequence_to_point_cloud(sequence) -> tuple[torch.Tensor, torch.Tensor]:
    coords = sequence.spatial_coords.to(torch.float32).unsqueeze(0)
    alive = torch.ones((1, coords.shape[1]), dtype=torch.bool)
    return coords, alive


def collect_delta_samples(
    dataset: GinibreDataset,
    noising: CustomPointProcessNoising,
    gd: GinibreDisk,
    t_values: np.ndarray,
    rng: np.random.Generator,
    *,
    queries_per_sequence: int,
    query_mode: str,
    sampling_method: str,
    disk_radius: float,
    max_sequences: int | None,
) -> dict[str, np.ndarray]:
    all_t: list[float] = []
    all_delta: list[float] = []
    all_mode: list[str] = []
    all_n_noisy: list[int] = []

    sequences = list(dataset)
    if max_sequences is not None:
        sequences = sequences[:max_sequences]

    sigma_uniform = float(dataset.n_events) / (math.pi * disk_radius * disk_radius)

    for t in t_values:
        t_tensor = torch.tensor([float(t)], dtype=torch.float32)
        for sequence in sequences:
            clean_coords, clean_alive = sequence_to_point_cloud(sequence)
            noisy_coords, noisy_alive, _ = noising.perturb_point_cloud(
                clean_coords,
                clean_alive,
                t_tensor,
                birth_disk_radius=disk_radius,
                compact=True,
            )
            del noisy_alive
            noisy_np = noisy_coords.detach().cpu().numpy()
            noisy_complex = noisy_np[:, 0] + 1j * noisy_np[:, 1]

            if len(noisy_complex) == 0:
                continue

            for _ in range(queries_per_sequence):
                if query_mode in {"birth", "both"}:
                    x = sample_uniform_disk_complex(rng, disk_radius)
                    delta, _ = sample_one_delta(
                        gd=gd,
                        omega=noisy_complex,
                        x=x,
                        t=float(t),
                        sigma_uniform=sigma_uniform,
                        method=sampling_method,
                        rng=rng,
                    )
                    all_t.append(float(t))
                    all_delta.append(float(delta))
                    all_mode.append("birth")
                    all_n_noisy.append(int(len(noisy_complex)))

                if query_mode in {"death", "both"} and len(noisy_complex) > 0:
                    query_index = int(rng.integers(len(noisy_complex)))
                    x = complex(noisy_complex[query_index])
                    context = np.delete(noisy_complex, query_index)
                    delta, _ = sample_one_delta(
                        gd=gd,
                        omega=context,
                        x=x,
                        t=float(t),
                        sigma_uniform=sigma_uniform,
                        method=sampling_method,
                        rng=rng,
                    )
                    all_t.append(float(t))
                    all_delta.append(float(delta))
                    all_mode.append("death")
                    all_n_noisy.append(int(len(noisy_complex)))

    return {
        "t": np.asarray(all_t, dtype=np.float32),
        "delta": np.asarray(all_delta, dtype=np.float64),
        "mode": np.asarray(all_mode, dtype="U8"),
        "n_noisy": np.asarray(all_n_noisy, dtype=np.int32),
    }


def plot_samples(samples: dict[str, np.ndarray], output_path: Path) -> None:
    t = samples["t"]
    delta = samples["delta"]
    mode = samples["mode"]

    mode_colors = {"birth": "#1f77b4", "death": "#d62728"}
    fig, (ax_scatter, ax_summary) = plt.subplots(2, 1, figsize=(11, 9), sharex=True, constrained_layout=True)

    for current_mode, color in mode_colors.items():
        mask = mode == current_mode
        if not np.any(mask):
            continue
        ax_scatter.scatter(t[mask], delta[mask], s=14, alpha=0.28, color=color, label=current_mode)

    ax_scatter.set_yscale("log")
    ax_scatter.set_ylabel("delta")
    ax_scatter.set_title("Ginibre delta samples versus corruption level")
    ax_scatter.legend(loc="best")
    ax_scatter.grid(True, which="both", alpha=0.2)

    unique_t = np.unique(t)
    medians = []
    q25 = []
    q75 = []
    means = []
    for t_val in unique_t:
        vals = delta[t == t_val]
        medians.append(float(np.median(vals)))
        q25.append(float(np.quantile(vals, 0.25)))
        q75.append(float(np.quantile(vals, 0.75)))
        means.append(float(np.mean(vals)))

    ax_summary.plot(unique_t, means, marker="o", color="#111111", linewidth=1.5, label="mean")
    ax_summary.fill_between(unique_t, q25, q75, color="#7f7f7f", alpha=0.25, label="IQR")
    ax_summary.set_yscale("log")
    ax_summary.set_xlabel("corruption level t")
    ax_summary.set_ylabel("delta summary")
    ax_summary.grid(True, which="both", alpha=0.2)
    ax_summary.legend(loc="best")

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    disk_radius = float(args.disk_radius) if args.disk_radius is not None else math.sqrt(float(args.n_events))
    dataset = GinibreDataset(
        n_sequences=args.n_sequences,
        n_events=args.n_events,
        split="train",
        train_fraction=1.0,
        val_fraction=0.0,
        seed=args.seed,
    )
    noising = CustomPointProcessNoising(
        kill_probability=float(args.kill_probability),
        birth_rate=float(args.birth_rate),
        birth_disk_radius=disk_radius,
    )
    gd = GinibreDisk(R=disk_radius)

    t_values = np.linspace(float(args.t_min), float(args.t_max), int(args.n_t_values), dtype=np.float32)
    samples = collect_delta_samples(
        dataset=dataset,
        noising=noising,
        gd=gd,
        t_values=t_values,
        rng=rng,
        queries_per_sequence=int(args.queries_per_sequence),
        query_mode=str(args.query_mode),
        sampling_method=str(args.sampling_method),
        disk_radius=disk_radius,
        max_sequences=args.max_sequences,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_path = args.output_dir / args.samples_name
    figure_path = args.output_dir / args.figure_name

    np.savez_compressed(samples_path, **samples)
    plot_samples(samples, figure_path)

    print(f"Saved {len(samples['delta'])} delta samples to {samples_path}")
    print(f"Saved plot to {figure_path}")


if __name__ == "__main__":
    main()