#!/usr/bin/env python
"""Learning the Papangelou intensity from samples alone, and checking it.

The regression pipeline (``scripts/janossy_train_eval.py``) can only be run on
the Ginibre ensemble: its target is a Schur complement of the Ginibre Janossy
kernel in ``target_mode="exact"``, and an L-ensemble draw from that same kernel
in ``target_mode="mc"``.  This script trains the same object -- the backward
birth rate, equivalently the Papangelou conditional intensity of q_t -- with a
target that needs *configurations only*: a classifier separating the reduced
Campbell measure from a dummy Poisson reference.  See
:mod:`rtt_tpp.training.logistic_papangelou` for the identity it rests on.

The sanity ladder, in the order it should be climbed
----------------------------------------------------
poisson
    c is the constant lambda.  The classifier *cannot beat chance* here -- by
    Slivnyak-Mecke the two classes are identically distributed -- and that is
    the point: the recovered constant tests the mandatory -log rho offset, and
    nothing else does.  A run that returns a wrong constant with a loss of
    log 2 is a run whose offset is broken.
strauss
    c(x, omega) = beta gamma^{n_R}, not determinantal, with a pairwise
    interaction the model can represent exactly.  The fitted potential is
    compared against the step log gamma * 1{r <= R_int} -- a shape check, not
    just a scalar one.
ginibre
    Trained with no kernel anywhere in the target, then scored pointwise
    against the exact oracle.  This is the experiment the repo did not have:
    every previous number compared the oracle against a pipeline that had
    already been handed the oracle's own formula.

Examples
--------
    python scripts/logistic_papangelou.py fit --process poisson
    python scripts/logistic_papangelou.py fit --process strauss --plot outputs/strauss_phi.png
    python scripts/logistic_papangelou.py fit --process ginibre --diffusion \\
        --n-points 16 --n-configs 400 --n-steps 4000 --plot outputs/ginibre_logistic.png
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
sys.path.insert(0, str(ROOT / "src"))

from rtt_tpp.data.datasets.strauss import (  # noqa: E402
    sample_strauss_configs,
    strauss_papangelou,
)
from rtt_tpp.evaluation.gnz import (  # noqa: E402
    gnz_residuals,
    oracle_pointwise_error,
    sample_ginibre_config,
    sample_q_t,
    summarise_residuals,
)
from rtt_tpp.models.pair_potential import PairPotentialScore  # noqa: E402
from rtt_tpp.noising.janossy_core import GinibreDisk  # noqa: E402
from rtt_tpp.noising.oracle import GinibreOracle  # noqa: E402
from rtt_tpp.training.logistic_papangelou import (  # noqa: E402
    LearnedPapangelou,
    calibrate_level,
    fit_logistic,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _uniform_disk(n: int, R: float, rng: np.random.Generator) -> np.ndarray:
    rad = R * np.sqrt(rng.random(n))
    ang = 2.0 * np.pi * rng.random(n)
    return (rad * np.exp(1j * ang)).astype(np.complex128)


def make_configs(args: argparse.Namespace, rng: np.random.Generator) -> tuple[list, float, dict]:
    """Training configurations, the window radius, and the model's own facts."""
    if args.process == "poisson":
        R = float(np.sqrt(args.n_points))
        lam = float(args.n_points) / (np.pi * R ** 2)
        configs = [
            _uniform_disk(int(rng.poisson(lam * np.pi * R ** 2)), R, rng)
            for _ in range(args.n_configs)
        ]
        return configs, R, {"lambda": lam}

    if args.process == "strauss":
        R = float(np.sqrt(args.n_points))
        configs = sample_strauss_configs(
            args.n_configs,
            args.beta,
            args.gamma,
            args.r_int,
            R,
            rng=rng,
            n_steps=args.mcmc_steps,
            thin_steps=args.mcmc_thin,
        )
        return configs, R, {"beta": args.beta, "gamma": args.gamma, "r_int": args.r_int}

    if args.process == "ginibre":
        R = float(np.sqrt(args.n_points))
        configs = [sample_ginibre_config(args.n_points, rng) for _ in range(args.n_configs)]
        return configs, R, {}

    raise ValueError(f"unknown process {args.process!r}")


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def closed_form_error(
    field: LearnedPapangelou,
    configs: list,
    R: float,
    facts: dict,
    process: str,
    rng: np.random.Generator,
    n_queries: int = 300,
) -> dict:
    """Relative error against c, where c is known in closed form (t = 0)."""
    rel, logr = [], []
    for omega in configs:
        q = _uniform_disk(n_queries, R, rng)
        if process == "poisson":
            c_true = np.full(q.shape, facts["lambda"])
        else:
            c_true = strauss_papangelou(
                q, omega, facts["beta"], facts["gamma"], facts["r_int"]
            )
        c_hat = field.full(omega, 0.0, q)
        good = c_true > 0.0
        rel.append(np.abs(c_hat[good] - c_true[good]) / c_true[good])
        logr.append(np.log(np.maximum(c_hat[good], 1e-30) / c_true[good]))
    rel = np.concatenate(rel)
    logr = np.concatenate(logr)
    return {
        "rel_mean": float(rel.mean()),
        "rel_median": float(np.median(rel)),
        "log_bias": float(logr.mean()),
    }


def report_gnz(field, configs: list, t: float, R: float, n_quad: int, rng) -> dict:
    res = gnz_residuals(field, configs, t, R, n_quad=n_quad, rng=rng)
    return {s.name: s.z for s in summarise_residuals(res)}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_potential(model, facts: dict, process: str, output: Path, t: float = 0.0) -> None:
    """The fitted pair potential over the truth -- the shape check."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the model may live on mps/cuda by now, so build the inputs where it is
    dev = next(model.parameters()).device
    r = torch.linspace(1.0e-3, model.rbf.r_max, 200, device=dev)
    with torch.no_grad():
        phi = model.pair_potential(torch.full((200,), float(t), device=dev), r).cpu().numpy()
    r = r.cpu()

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.plot(r.numpy(), phi, color="#c2410c", lw=2, label=r"fitted $\hat\varphi(r)$")
    if process == "strauss":
        truth = np.where(r.numpy() <= facts["r_int"], math.log(facts["gamma"]), 0.0)
        ax.plot(r.numpy(), truth, color="#1d4ed8", lw=1.6, ls="--",
                label=r"truth $\log\gamma\,\mathbf{1}\{r\leq R\}$")
    elif process == "poisson":
        ax.axhline(0.0, color="#1d4ed8", lw=1.6, ls="--", label="truth (no interaction)")
    ax.axhline(0.0, color="#999999", lw=0.6)
    ax.set_xlabel("$r$")
    ax.set_ylabel(r"$\varphi(r)$")
    ax.set_title(f"Learned pair potential -- {process}")
    ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_oracle_error(rows: list, output: Path) -> None:
    """Relative error against the Ginibre oracle as a function of t."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = [r["t"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].plot(ts, [r["rel_birth"] for r in rows], "o-", color="#c2410c", label="birth")
    axes[0].plot(ts, [r["rel_death"] for r in rows], "s-", color="#1d4ed8", label="death")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel(r"mean $|\hat c - c| / c$")
    axes[0].set_title("Pointwise error against the exact oracle")
    axes[0].legend()

    for name, colour in (("raw", "#c2410c"), ("inverse", "#1d4ed8"), ("pearson", "#15803d")):
        axes[1].plot(ts, [r[f"gnz_{name}_z"] for r in rows], "o-", color=colour, label=name)
    axes[1].axhspan(-2.0, 2.0, color="#cccccc", alpha=0.4, label=r"$|z|\leq 2$")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel("GNZ $z$")
    axes[1].set_title("GNZ residuals (sampler-free)")
    axes[1].legend()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


def cmd_fit(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    t0 = perf_counter()
    configs, R, facts = make_configs(args, rng)
    mean_n = float(np.mean([c.size for c in configs]))
    sigma = float(args.n_points) / (np.pi * R ** 2)
    rho = args.rho if args.rho is not None else mean_n / (np.pi * R ** 2)
    print(
        f"{args.process}: {len(configs)} configurations, mean |omega| = {mean_n:.2f}, "
        f"R = {R:.3f}, rho = {rho:.4f}  ({perf_counter() - t0:.1f}s)"
    )
    if args.diffusion:
        print(f"  diffusion mode: t log-uniform on [{args.t_min:g}, {args.t_max:g}], sigma = {sigma:.4f}")

    model = PairPotentialScore(
        disk_radius=R,
        r_max=args.r_max,
        n_rbf=args.n_rbf,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        log_beta_init=float(np.log(max(rho, 1e-12))),
    )

    t0 = perf_counter()
    fit_logistic(
        model,
        configs,
        R=R,
        rho=rho,
        static=not args.diffusion,
        sigma=sigma,
        t_min=args.t_min,
        t_max=args.t_max,
        n_steps=args.n_steps,
        configs_per_step=args.configs_per_step,
        lr=args.lr,
        erosion=args.erosion,
        device=args.device,
        rng=rng,
        log_every=args.log_every,
    )
    offset = calibrate_level(
        model, configs, R=R, rho=rho, static=not args.diffusion, sigma=sigma,
        t_min=args.t_min, t_max=args.t_max, n_configs=min(len(configs), 400),
        erosion=args.erosion, device=args.device, rng=rng,
    )
    print(f"  trained in {perf_counter() - t0:.1f}s; level calibration shifted log c by {offset:+.4f}")

    field = LearnedPapangelou(model, device=args.device)
    summary: dict = {"process": args.process, "R": R, "rho": rho, "facts": facts}

    # ---- static ladder: closed form + GNZ at t = 0 --------------------
    if not args.diffusion:
        held, _, _ = make_configs(
            argparse.Namespace(**{**vars(args), "n_configs": args.n_eval_configs}), rng
        )
        err = closed_form_error(field, held, R, facts, args.process, rng)
        z = report_gnz(field, held, 0.0, R, args.n_quad, rng)
        print(f"  vs closed form: mean rel {err['rel_mean']:.4f}  median {err['rel_median']:.4f}  "
              f"log-bias {err['log_bias']:+.4f}")
        print(f"  GNZ z: " + "  ".join(f"{k}={v:+.2f}" for k, v in z.items()))
        summary["closed_form"] = err
        summary["gnz"] = z
        if args.plot is not None:
            plot_potential(model, facts, args.process, args.plot)
            print(f"  wrote {args.plot}")

    # ---- diffusion: oracle comparison at several t --------------------
    else:
        if args.process != "ginibre":
            raise SystemExit("--diffusion currently reports against the Ginibre oracle only")
        gd = GinibreDisk(R=R)
        orc = GinibreOracle(gd, n_points=args.n_points, t_min=min(args.t_min, 1e-3))
        rows = []
        print(f"{'t':>8s} {'rel(birth)':>11s} {'rel(death)':>11s} {'raw z':>8s} "
              f"{'inv z':>8s} {'pear z':>8s}")
        for t in args.times:
            cfgs = sample_q_t(args.n_eval_configs, args.n_points, t, orc.sigma, R, rng)
            z = report_gnz(field, cfgs, t, R, args.n_quad, rng)
            err = oracle_pointwise_error(
                field, orc, cfgs[: args.n_error_configs], t, R,
                n_queries=args.n_queries, rng=rng,
            )
            birth = err["is_death"] == 0.0
            row = {
                "t": float(t),
                "rel_birth": float(np.mean(err["rel"][birth])),
                "rel_death": float(np.mean(err["rel"][~birth])) if (~birth).any() else float("nan"),
                "gnz_raw_z": z["raw"],
                "gnz_inverse_z": z["inverse"],
                "gnz_pearson_z": z["pearson"],
            }
            rows.append(row)
            print(f"{row['t']:>8.3f} {row['rel_birth']:>11.4f} {row['rel_death']:>11.4f} "
                  f"{row['gnz_raw_z']:>8.2f} {row['gnz_inverse_z']:>8.2f} {row['gnz_pearson_z']:>8.2f}")
        summary["oracle"] = rows
        print(
            "\nReading this table: the target used no kernel, so rel_* is an honest\n"
            "out-of-model error -- part of it is the estimator, and part is the\n"
            "pairwise hypothesis class, which cannot represent the higher-order\n"
            "structure of -log det(Jan + D) exactly."
        )
        if args.plot is not None:
            plot_oracle_error(rows, args.plot)
            print(f"  wrote {args.plot}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # store on the CPU so a checkpoint trained on mps/cuda loads anywhere
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "summary": summary,
            },
            args.output,
        )
        meta = args.output.with_suffix(".json")
        meta.write_text(json.dumps(summary, indent=2))
        print(f"  wrote {args.output} and {meta}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit", help="Fit c by classification and score it.")
    f.add_argument("--process", choices=("poisson", "strauss", "ginibre"), default="strauss")
    f.add_argument("--diffusion", action="store_true",
                   help="Learn c_t of q_t over a range of t instead of c of the data process.")
    f.add_argument("--n-points", type=int, default=16,
                   help="N: sets the window D(0, sqrt(N)) and the reference intensity.")
    f.add_argument("--n-configs", type=int, default=400)
    f.add_argument("--rho", type=float, default=None,
                   help="Dummy-point intensity. Defaults to the empirical intensity, which is "
                        "the variance-sensible choice (Baddeley et al. 2014).")
    f.add_argument("--erosion", type=float, default=0.0,
                   help="Restrict training queries to D(0, R - erosion) to remove edge bias.")
    # Strauss
    f.add_argument("--beta", type=float, default=0.6)
    f.add_argument("--gamma", type=float, default=0.2)
    f.add_argument("--r-int", type=float, default=0.7)
    f.add_argument("--mcmc-steps", type=int, default=20000)
    f.add_argument("--mcmc-thin", type=int, default=4000)
    # model
    f.add_argument("--r-max", type=float, default=2.0)
    f.add_argument("--n-rbf", type=int, default=24)
    f.add_argument("--hidden-dim", type=int, default=64)
    f.add_argument("--n-layers", type=int, default=2)
    # optimisation
    f.add_argument("--n-steps", type=int, default=1500)
    f.add_argument("--configs-per-step", type=int, default=16)
    f.add_argument("--lr", type=float, default=1.0e-2)
    f.add_argument("--device", type=str, default="cpu",
                   help='torch device: "cpu", "mps", "cuda", or "auto". The batches here are '
                        'small and the pair construction is numpy on the host, so a GPU is '
                        'usually no faster unless --configs-per-step is raised a lot.')
    f.add_argument("--log-every", type=int, default=0)
    # diffusion / evaluation
    f.add_argument("--t-min", type=float, default=1.0e-2)
    f.add_argument("--t-max", type=float, default=5.0)
    f.add_argument("--times", type=float, nargs="+", default=[0.05, 0.2, 1.0, 3.0])
    f.add_argument("--n-eval-configs", type=int, default=60)
    f.add_argument("--n-error-configs", type=int, default=20)
    f.add_argument("--n-queries", type=int, default=128)
    f.add_argument("--n-quad", type=int, default=512)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--output", type=Path, default=None)
    f.add_argument("--plot", type=Path, default=None)
    f.set_defaults(func=cmd_fit)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
