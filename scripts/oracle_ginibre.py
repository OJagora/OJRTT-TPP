#!/usr/bin/env python
"""The Ginibre oracle: exact backward rates, and what to do with them.

For a determinantal model the backward rates of the Glauber diffusion are
analytic -- f^*(t, x, eta) is a Schur complement of the Janossy kernel, see
``rtt_tpp.noising.oracle``.  That does not make the learning pipeline
pointless; it makes the Ginibre experiment an *oracle*: ground truth against
which the general-purpose learned pipeline can be validated pointwise, at
every t, separately on the birth and the death branch.  No competing method
can produce that.

Subcommands
-----------
validate
    Self-test of the oracle: closed form vs. the literal 2^{|eta|} sum, the
    structural identities, and the GNZ residuals of the exact field.
sample
    Run the *same* backward sampler with the exact score. These are ground
    truth samples: any gap between them and a model's samples is attributable
    to the learned score alone, not to the thinning scheme or to t_min.
diagnose
    Compare a trained checkpoint against the oracle: GNZ residuals and
    pointwise relative error as a function of t, |eta| and distance to the
    configuration, reported separately for birth and death queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtt_tpp.evaluation.gnz import (  # noqa: E402
    OraclePapangelou,
    ScoreFnPapangelou,
    gnz_residuals,
    oracle_pointwise_error,
    sample_ginibre_config,
    sample_q_t,
    summarise_residuals,
)
from rtt_tpp.noising.janossy_core import GinibreDisk  # noqa: E402
from rtt_tpp.noising.oracle import (  # noqa: E402
    GinibreOracle,
    OracleScoreFn,
    brute_force_conditional_expectation,
)
from rtt_tpp.samplers.glauber_backward import generate_samples  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def build_oracle(n_points: int, t_min: float) -> tuple[GinibreDisk, GinibreOracle, float]:
    """Kernel, oracle and radius for the natural Ginibre window D(0, sqrt(N))."""
    R = float(np.sqrt(n_points))
    gd = GinibreDisk(R=R)
    return gd, GinibreOracle(gd, n_points=n_points, t_min=t_min), R


def config_metrics(points: np.ndarray, R: float) -> dict:
    pts = np.asarray(points, dtype=np.complex128)
    out = {"n_points": float(pts.size)}
    if pts.size > 1:
        gram = np.abs(pts[:, None] - pts[None, :])
        np.fill_diagonal(gram, np.inf)
        out["min_pairwise"] = float(gram.min())
        out["mean_nn"] = float(gram.min(axis=1).mean())
    out["mean_radius"] = float(np.abs(pts).mean()) if pts.size else float("nan")
    out["frac_outside"] = float(np.mean(np.abs(pts) > R)) if pts.size else 0.0
    return out


def _summarise(values: list[dict]) -> dict:
    keys = sorted({k for v in values for k in v})
    return {
        k: {
            "mean": float(np.nanmean([v[k] for v in values if k in v])),
            "std": float(np.nanstd([v[k] for v in values if k in v])),
        }
        for k in keys
    }


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def cmd_validate(args: argparse.Namespace) -> None:
    R = 2.0
    gd = GinibreDisk(R=R)
    sigma = 4.0 / (np.pi * R ** 2)
    orc = GinibreOracle(gd, sigma=sigma, t_min=1.0e-6)
    rng = np.random.default_rng(args.seed)

    print("== closed form vs. the literal 2^n sum ==")
    worst = 0.0
    for t in (0.1, 0.5, 2.0):
        for n in range(0, args.max_n + 1):
            omega = (rng.uniform(-1.4, 1.4, n) + 1j * rng.uniform(-1.4, 1.4, n)).astype(
                np.complex128
            )
            x = complex(rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2))
            exact = float(orc.f_star(omega, t, np.array([x]))[0])
            brute = brute_force_conditional_expectation(gd, omega, x, t, sigma)
            rel = abs(exact - brute) / max(abs(brute), 1.0e-30)
            worst = max(worst, rel)
            print(f"  t={t:<5g} |eta|={n:<3d} exact={exact:.12g} brute={brute:.12g} rel={rel:.2e}")
    print(f"  worst relative error: {worst:.3e}\n")

    print("== structural identities ==")
    omega = (rng.uniform(-1.4, 1.4, 6) + 1j * rng.uniform(-1.4, 1.4, 6)).astype(np.complex128)
    x, y, t = complex(0.3, -0.4), complex(-0.5, 0.6), 0.7
    lhs = float(np.log(orc.papangelou(omega, t, np.array([x]))[0]))
    rhs = orc.energy(omega, t) - orc.energy(np.append(omega, x), t)
    print(f"  log c(x,eta) vs H(eta)-H(eta u x):  {lhs:.12g}  {rhs:.12g}   |diff|={abs(lhs-rhs):.2e}")
    a = orc.papangelou(omega, t, np.array([x]))[0] * orc.papangelou(np.append(omega, x), t, np.array([y]))[0]
    b = orc.papangelou(omega, t, np.array([y]))[0] * orc.papangelou(np.append(omega, y), t, np.array([x]))[0]
    print(f"  cocycle:                            {a:.12g}  {b:.12g}   rel={abs(a-b)/a:.2e}")
    fast = orc.f_star_reduced(omega, t)
    slow = np.array([float(orc.f_star(np.delete(omega, j), t, np.array([omega[j]]))[0]) for j in range(omega.size)])
    print(f"  diag(M^-1) vs leave-one-out:        max rel={np.max(np.abs(fast-slow)/np.abs(slow)):.2e}\n")

    print("== GNZ residuals of the exact field (should be mean zero) ==")
    gd2, orc2, R2 = build_oracle(args.n_points, args.t_min)
    field = OraclePapangelou(orc2)
    for t in args.times:
        configs = sample_q_t(args.n_configs, args.n_points, t, orc2.sigma, R2, rng)
        res = gnz_residuals(field, configs, t, R2, n_quad=args.n_quad, rng=rng)
        line = "  ".join(
            f"{s.name}: z={s.z:+.2f}" for s in summarise_residuals(res)
        )
        print(f"  t={t:<6g} mean|eta|={res['n_points'].mean():6.2f}   {line}")


def plot_configs(
    oracle_configs: list[np.ndarray],
    truth_configs: list[np.ndarray],
    R: float,
    n_cols: int,
    output: Path,
) -> None:
    """Oracle backward samples over true Ginibre draws, same window, same scale.

    The point of the panel is that the two rows should be indistinguishable by
    eye: the same window filling, the same exclusion hole around each point.
    Any visible difference is a defect of the sampler -- the thinning scheme or
    the t_min truncation -- not of a learned score, since the score here is
    exact.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = max(1, min(int(n_cols), len(oracle_configs), len(truth_configs)))
    fig, axes = plt.subplots(2, n_cols, figsize=(3.0 * n_cols, 6.4), constrained_layout=True)
    axes = np.asarray(axes).reshape(2, n_cols)

    rows = (
        ("oracle backward", oracle_configs, "#c2410c"),
        ("true Ginibre", truth_configs, "#1d4ed8"),
    )
    for row, (label, configs, colour) in enumerate(rows):
        for col in range(n_cols):
            ax = axes[row, col]
            pts = np.asarray(configs[col], dtype=np.complex128)
            ax.scatter(np.real(pts), np.imag(pts), s=18, c=colour, edgecolors="white", linewidths=0.4)
            ax.add_patch(plt.Circle((0.0, 0.0), R, fill=False, color="#444444", linewidth=0.8))
            ax.set_xlim(-1.08 * R, 1.08 * R)
            ax.set_ylim(-1.08 * R, 1.08 * R)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"$|\\eta| = {pts.size}$", fontsize=9)
            if col == 0:
                ax.set_ylabel(label, fontsize=11)

    fig.suptitle(f"Ginibre configurations on $D(0, {R:.3g})$ -- exact backward score", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------


def cmd_sample(args: argparse.Namespace) -> None:
    gd, orc, R = build_oracle(args.n_points, args.t_min)
    score_fn = OracleScoreFn(orc)
    rng = np.random.default_rng(args.seed)

    print(
        f"Exact backward sampling: N={args.n_points}  R={R:.4f}  T={args.T}  "
        f"t_min={args.t_min}  n_samples={args.n_samples}"
    )
    t0 = perf_counter()
    samples = generate_samples(
        gd,
        score_fn,
        T=args.T,
        N=args.n_points,
        R=R,
        n_samples=args.n_samples,
        rng=rng,
        t_min=args.t_min,
        n_birth_proposals=args.n_birth_proposals,
        dt_max=args.dt_max,
        majorant_scale=args.majorant_scale,
    )
    elapsed = perf_counter() - t0
    configs = samples[0] if isinstance(samples, tuple) else samples
    configs = [np.asarray(c, dtype=np.complex128) for c in configs]

    oracle_stats = _summarise([config_metrics(c, R) for c in configs])
    # Same generator as the dataset (edge stragglers clipped back into
    # D(0, sqrt(N))), so the comparison is like for like.
    truth = [sample_ginibre_config(args.n_points, rng) for _ in range(args.n_samples)]
    truth_stats = _summarise([config_metrics(c, R) for c in truth])

    print(f"  elapsed {elapsed:.1f}s ({elapsed / max(args.n_samples,1):.2f}s/sample)")
    print(f"  {'metric':<14s} {'oracle backward':>20s} {'true Ginibre':>20s}")
    for k in sorted(set(oracle_stats) | set(truth_stats)):
        o = oracle_stats.get(k, {}).get("mean", float("nan"))
        u = truth_stats.get(k, {}).get("mean", float("nan"))
        print(f"  {k:<14s} {o:>20.4f} {u:>20.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            **{f"config_{i}": c for i, c in enumerate(configs)},
        )
        meta = args.output.with_suffix(".json")
        meta.write_text(json.dumps({"oracle": oracle_stats, "truth": truth_stats}, indent=2))
        print(f"  wrote {args.output} and {meta}")

    if args.plot is not None:
        plot_configs(configs, truth, R, args.plot_configs, args.plot)
        print(f"  wrote {args.plot}")


# ---------------------------------------------------------------------------
# diagnose
# ---------------------------------------------------------------------------


def cmd_diagnose(args: argparse.Namespace) -> None:
    gd, orc, R = build_oracle(args.n_points, args.t_min)
    rng = np.random.default_rng(args.seed)

    if args.score_type == "energy":
        from rtt_tpp.models.kernel_energy import load_energy_score_fn

        learned = load_energy_score_fn(
            args.checkpoint,
            disk_radius=R,
            sigma=orc.sigma,
            device=args.device,
            feature_net=args.feature_net,
            angular_modes=args.angular_modes,
            channels=args.kernel_channels,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_rbf=args.kernel_n_rbf,
            time_frequencies=args.kernel_time_frequencies,
        )
    else:
        from rtt_tpp.samplers.glauber_backward import load_gnn_score_fn

        learned = load_gnn_score_fn(str(args.checkpoint), max_eta=args.max_eta, device=args.device)

    field = ScoreFnPapangelou(learned, gd, orc.sigma, R)

    rows = []
    print(f"{'t':>8s} {'GNZ raw z':>10s} {'inv z':>8s} {'pear z':>8s} "
          f"{'rel(birth)':>11s} {'rel(death)':>11s} {'bias(birth)':>12s} {'bias(death)':>12s}")
    for t in args.times:
        configs = sample_q_t(args.n_configs, args.n_points, t, orc.sigma, R, rng)
        res = gnz_residuals(field, configs, t, R, n_quad=args.n_quad, rng=rng)
        summ = {s.name: s for s in summarise_residuals(res)}

        err = oracle_pointwise_error(
            field, orc, configs[: args.n_error_configs], t, R,
            n_queries=args.n_queries, rng=rng,
        )
        birth = err["is_death"] == 0.0
        death = ~birth
        row = {
            "t": float(t),
            "gnz_raw_z": summ["raw"].z,
            "gnz_inverse_z": summ["inverse"].z,
            "gnz_pearson_z": summ["pearson"].z,
            "rel_birth": float(np.mean(err["rel"][birth])) if birth.any() else float("nan"),
            "rel_death": float(np.mean(err["rel"][death])) if death.any() else float("nan"),
            # signed log-ratio: a systematic over/under-estimate, not just scatter
            "logbias_birth": float(np.mean(err["log_ratio"][birth])) if birth.any() else float("nan"),
            "logbias_death": float(np.mean(err["log_ratio"][death])) if death.any() else float("nan"),
        }
        rows.append(row)
        print(f"{row['t']:>8.3f} {row['gnz_raw_z']:>10.2f} {row['gnz_inverse_z']:>8.2f} "
              f"{row['gnz_pearson_z']:>8.2f} {row['rel_birth']:>11.4f} {row['rel_death']:>11.4f} "
              f"{row['logbias_birth']:>12.4f} {row['logbias_death']:>12.4f}")

    print(
        "\nReading this table: |z| >~ 2 rejects the GNZ identity, i.e. the learned\n"
        "field is not a Papangelou intensity of q_t at that t. rel_* is the mean\n"
        "relative error against the exact rate; logbias_* is its signed version --\n"
        "a negative death bias with a near-zero birth bias is the signature of the\n"
        "cardinality deficit, since the two branches are queried at different\n"
        "input distributions and only the death branch sees points inside holes."
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n-points", type=int, default=16, help="N, the Ginibre size (window is D(0, sqrt(N))).")
    common.add_argument("--t-min", type=float, default=1.0e-2,
                        help="Backward stopping time. The finite Ginibre is a projection DPP; "
                             "the Janossy kernel diverges at t = 0.")
    common.add_argument("--seed", type=int, default=0)

    v = sub.add_parser("validate", parents=[common], help="Self-test the oracle.")
    v.add_argument("--max-n", type=int, default=8, help="Largest |eta| for the 2^n brute-force check.")
    v.add_argument("--times", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    v.add_argument("--n-configs", type=int, default=300)
    v.add_argument("--n-quad", type=int, default=1500)
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("sample", parents=[common], help="Ground-truth backward samples.")
    s.add_argument("--T", type=float, default=5.0)
    s.add_argument("--n-samples", type=int, default=20)
    s.add_argument("--n-birth-proposals", type=int, default=200)
    s.add_argument("--dt-max", type=float, default=0.05)
    s.add_argument("--majorant-scale", type=float, default=2.0)
    s.add_argument("--output", type=Path, default=None)
    s.add_argument("--plot", type=Path, default=None,
                   help="Write a scatter panel of the sampled configurations, over true "
                        "Ginibre draws for comparison, to this path.")
    s.add_argument("--plot-configs", type=int, default=4,
                   help="Number of configurations shown per row in --plot.")
    s.set_defaults(func=cmd_sample)

    d = sub.add_parser("diagnose", parents=[common], help="Score a checkpoint against the oracle.")
    d.add_argument("--checkpoint", type=Path, required=True)
    d.add_argument("--score-type", type=str, choices=["gnn", "energy"], default="gnn",
                   help="Which parametrisation the checkpoint holds. The hyper-parameters "
                        "below must match the training run; they are not stored in the "
                        "checkpoint.")
    d.add_argument("--max-eta", type=int, default=64)
    d.add_argument("--feature-net", type=str, choices=["isotropic", "generic"], default="isotropic")
    d.add_argument("--angular-modes", type=int, default=48)
    d.add_argument("--kernel-channels", type=int, default=4)
    d.add_argument("--hidden-dim", type=int, default=128)
    d.add_argument("--n-layers", type=int, default=3)
    d.add_argument("--kernel-n-rbf", type=int, default=24)
    d.add_argument("--kernel-time-frequencies", type=int, default=8)
    d.add_argument("--device", type=str, default="cpu")
    d.add_argument("--times", type=float, nargs="+", default=[0.05, 0.1, 0.3, 1.0, 2.0, 4.0])
    d.add_argument("--n-configs", type=int, default=200)
    d.add_argument("--n-error-configs", type=int, default=40)
    d.add_argument("--n-queries", type=int, default=128)
    d.add_argument("--n-quad", type=int, default=1024)
    d.add_argument("--output", type=Path, default=None)
    d.set_defaults(func=cmd_diagnose)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
