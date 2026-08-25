"""Georgii--Nguyen--Zessin diagnostics for the learned backward score.

Why not just look at the samples
--------------------------------
Fano factors, pairwise-distance histograms and point counts evaluate the
*end-to-end sampler*, which confounds three different errors: the score error,
the thinning scheme, and the t_min truncation.  They also cannot localise a
failure in t, in |eta|, or in distance to the configuration.

There is a much sharper test.  The backward birth rate

    b_t(x, eta) = (1 - e^{-t}) sigma(x) + f^*(t, x, eta)

*is* the Papangelou conditional intensity c_t of q_t, the law of the forward
process at time t -- and q_t is free to sample (thin the Ginibre by e^{-t} and
superpose a Poisson).  Every Papangelou intensity satisfies the GNZ identity:
for any test function h >= 0,

    E[ sum_{x in omega} h(x, omega\\{x}) ]  =  E[ int_D h(x, omega) c(x, omega) dx ].

So for a candidate field c_hat the residual

    R_t(h) = sum_{x in omega} h(x, omega\\{x}) - int_D h(x, omega) c_hat(x, omega) dx,
    omega ~ q_t,

has mean zero for every h if and only if c_hat = c_t, q_t-a.e.  This is
unbiased, sampler-free, available at every t, and it needs no ground truth.
Standard choices (Baddeley, Turner, Moller & Hazelton 2005; Coeurjolly &
Lavancier 2013):

    h = 1            raw residual       R = |omega| - int c_hat
    h = 1 / c_hat    inverse residual   R = sum 1/c_hat(x, omega\\x) - |D|
    h = 1 / sqrt(c_hat)  Pearson residual
    h = g(dist(x, omega))               probes the repulsion scale specifically

And because the Ginibre case has an exact oracle
(:mod:`rtt_tpp.noising.oracle`), the same configurations also give the
*pointwise* relative error |c_hat - c_t| / c_t as a function of t, |eta| and
distance to the nearest point -- the plot a reviewer will ask for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from rtt_tpp.noising.janossy_core import GinibreDisk
from rtt_tpp.noising.oracle import GinibreOracle

__all__ = [
    "PapangelouField",
    "OraclePapangelou",
    "ScoreFnPapangelou",
    "sample_ginibre_config",
    "forward_noise_config",
    "sample_q_t",
    "gnz_residuals",
    "summarise_residuals",
    "oracle_pointwise_error",
]


# ---------------------------------------------------------------------------
# Sampling q_t
# ---------------------------------------------------------------------------


def sample_ginibre_config(n: int, rng: np.random.Generator) -> np.ndarray:
    """Eigenvalues of an n x n complex Ginibre matrix, on D(0, sqrt(n))."""
    G = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2.0)
    ev = np.linalg.eigvals(G)
    radius = np.sqrt(float(n))
    peak = np.abs(ev).max()
    if peak > radius:
        ev = ev * (radius / peak)
    return ev.astype(np.complex128)


def forward_noise_config(
    omega0: np.ndarray,
    t: float,
    sigma: float,
    R: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One draw of X_t = e^{-t} o X_0 + (1 - e^{-t}) o N_sigma given X_0 = omega0.

    Exactly the Glauber superposition the forward process realises: independent
    e^{-t}-thinning of the data configuration, plus an independent Poisson of
    intensity (1 - e^{-t}) sigma on D(0, R).
    """
    omega0 = np.asarray(omega0, dtype=np.complex128)
    keep = rng.random(omega0.shape[0]) < float(np.exp(-float(t)))
    survivors = omega0[keep]

    area = np.pi * R ** 2
    n_born = rng.poisson((1.0 - float(np.exp(-float(t)))) * float(sigma) * area)
    if n_born > 0:
        rad = R * np.sqrt(rng.random(n_born))
        ang = 2.0 * np.pi * rng.random(n_born)
        born = rad * np.exp(1j * ang)
        return np.concatenate([survivors, born.astype(np.complex128)])
    return survivors


def sample_q_t(
    n_configs: int,
    n_points: int,
    t: float,
    sigma: float,
    R: float,
    rng: Optional[np.random.Generator] = None,
) -> list[np.ndarray]:
    """``n_configs`` independent draws from q_t (fresh Ginibre each time)."""
    if rng is None:
        rng = np.random.default_rng()
    return [
        forward_noise_config(sample_ginibre_config(n_points, rng), t, sigma, R, rng)
        for _ in range(n_configs)
    ]


# ---------------------------------------------------------------------------
# The field being tested
# ---------------------------------------------------------------------------


class PapangelouField:
    """A candidate Papangelou intensity c_hat(x, omega), evaluable two ways.

    ``full``    : c_hat(x, omega) at arbitrary query points x (the birth branch)
    ``reduced`` : c_hat(z, omega\\{z}) for every z in omega (the death branch)

    The two branches are queried at *very different* input distributions -- the
    birth branch at points independent of omega, the death branch at points
    sitting inside a hole of omega -- so they are reported separately
    throughout. A death-branch error is invisible in an aggregate loss
    dominated by birth queries, and it is exactly what shows up as cardinality
    drift in the generated samples.
    """

    def full(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        raise NotImplementedError


class OraclePapangelou(PapangelouField):
    """Ground truth."""

    def __init__(self, oracle: GinibreOracle) -> None:
        self.oracle = oracle

    def full(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        return self.oracle.papangelou(omega, t, queries)

    def reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        return self.oracle.papangelou_reduced(omega, t)


class ScoreFnPapangelou(PapangelouField):
    """A learned score wrapped as a Papangelou intensity.

    ``score_fn`` follows the sampler protocol ``(gd, context, x, t, is_death)
    -> f^*``; the Poisson part (1 - e^{-t}) sigma(x) is added here, exactly as
    the backward rates do.
    """

    def __init__(
        self,
        score_fn,
        gd: GinibreDisk,
        sigma: float,
        R: float,
    ) -> None:
        self.score_fn = score_fn
        self.gd = gd
        self.sigma = float(sigma)
        self.R = float(R)

    def _sigma_of(self, pts: np.ndarray) -> np.ndarray:
        return np.where(np.abs(pts) <= self.R, self.sigma, 0.0)

    def _scores(self, queries: list) -> np.ndarray:
        if hasattr(self.score_fn, "batch_scores"):
            return np.asarray(self.score_fn.batch_scores(self.gd, queries), dtype=float)
        return np.array(
            [float(self.score_fn(self.gd, ctx, x, t, d)) for (ctx, x, t, d) in queries]
        )

    def full(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        queries = np.atleast_1d(np.asarray(queries, dtype=np.complex128))
        omega = np.asarray(omega, dtype=np.complex128)
        scores = self._scores([(omega, x, float(t), False) for x in queries])
        return (1.0 - np.exp(-float(t))) * self._sigma_of(queries) + np.maximum(scores, 0.0)

    def reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        if omega.size == 0:
            return np.zeros(0)
        qs = [(np.delete(omega, j), omega[j], float(t), True) for j in range(omega.size)]
        scores = self._scores(qs)
        return (1.0 - np.exp(-float(t))) * self._sigma_of(omega) + np.maximum(scores, 0.0)


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------


@dataclass
class ResidualSummary:
    name: str
    mean: float
    std: float
    n: int

    @property
    def stderr(self) -> float:
        return self.std / np.sqrt(max(self.n, 1))

    @property
    def z(self) -> float:
        """Standardised statistic; |z| >~ 2 flags a rejected GNZ identity."""
        se = self.stderr
        return float(self.mean / se) if se > 0 else float("nan")

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "mean": self.mean,
            "std": self.std,
            "stderr": self.stderr,
            "z": self.z,
            "n": self.n,
        }


def _quadrature_points(R: float, n_quad: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform points on D(0, R). The integral estimator is area * mean."""
    rad = R * np.sqrt(rng.random(n_quad))
    ang = 2.0 * np.pi * rng.random(n_quad)
    return (rad * np.exp(1j * ang)).astype(np.complex128)


def gnz_residuals(
    field: PapangelouField,
    configs: Sequence[np.ndarray],
    t: float,
    R: float,
    n_quad: int = 1024,
    rng: Optional[np.random.Generator] = None,
    eps: float = 1.0e-12,
) -> dict[str, np.ndarray]:
    """Per-configuration GNZ residuals for the raw, inverse and Pearson h's.

    Each entry is an array of length ``len(configs)``; under the null
    (c_hat = c_t) every one of them has mean zero.  The Monte-Carlo integral
    uses ``n_quad`` uniform points on D(0, R), so its own variance is O(1/n_quad)
    and must be small compared with the residual you are trying to detect --
    raise ``n_quad`` before believing a null result.
    """
    if rng is None:
        rng = np.random.default_rng()
    area = float(np.pi * R ** 2)

    raw, inverse, pearson, counts = [], [], [], []
    for omega in configs:
        omega = np.asarray(omega, dtype=np.complex128)
        quad = _quadrature_points(R, n_quad, rng)

        c_quad = np.asarray(field.full(omega, t, quad), dtype=float)
        c_red = (
            np.asarray(field.reduced(omega, t), dtype=float)
            if omega.size
            else np.zeros(0)
        )
        c_red = np.maximum(c_red, eps)

        # h = 1
        raw.append(float(omega.size) - area * float(c_quad.mean()))
        # h = 1 / c_hat  ->  the integral is exactly |D|, no quadrature needed
        inverse.append(float(np.sum(1.0 / c_red)) - area)
        # h = 1 / sqrt(c_hat)
        pearson.append(
            float(np.sum(1.0 / np.sqrt(c_red)))
            - area * float(np.mean(np.sqrt(np.maximum(c_quad, 0.0))))
        )
        counts.append(float(omega.size))

    return {
        "raw": np.asarray(raw),
        "inverse": np.asarray(inverse),
        "pearson": np.asarray(pearson),
        "n_points": np.asarray(counts),
    }


def summarise_residuals(residuals: dict[str, np.ndarray]) -> list[ResidualSummary]:
    """Mean, standard error and z-statistic per residual type."""
    out = []
    for name in ("raw", "inverse", "pearson"):
        if name not in residuals:
            continue
        r = np.asarray(residuals[name], dtype=float)
        out.append(
            ResidualSummary(
                name=name,
                mean=float(r.mean()) if r.size else float("nan"),
                std=float(r.std(ddof=1)) if r.size > 1 else float("nan"),
                n=int(r.size),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pointwise error against the oracle
# ---------------------------------------------------------------------------


def oracle_pointwise_error(
    field: PapangelouField,
    oracle: GinibreOracle,
    configs: Sequence[np.ndarray],
    t: float,
    R: float,
    n_queries: int = 256,
    rng: Optional[np.random.Generator] = None,
    include_death_branch: bool = True,
) -> dict[str, np.ndarray]:
    """Exact relative error of ``field`` against the oracle, with covariates.

    Returns flat arrays over all (configuration, query) pairs:

        rel        |c_hat - c| / c
        log_ratio  log(c_hat / c)          -- signed, symmetric, plots better
        c_true     the oracle value
        c_hat      the candidate value
        dist       distance from the query point to the nearest point of the
                   conditioning configuration -- the covariate that exposes a
                   mis-learned repulsion scale
        n_eta      |eta|, the covariate that exposes a capacity limit
        is_death   0 for birth queries, 1 for death queries

    Splitting on ``is_death`` matters: the two branches see different input
    distributions (uniform x vs. x in a hole of eta), and the death branch is
    the one that maps onto cardinality drift.
    """
    if rng is None:
        rng = np.random.default_rng()

    rel, logr, ctrue, chat, dist, neta, isdeath = [], [], [], [], [], [], []

    for omega in configs:
        omega = np.asarray(omega, dtype=np.complex128)

        # birth branch: queries independent of omega
        quad = _quadrature_points(R, n_queries, rng)
        c_true = np.asarray(oracle.papangelou(omega, t, quad), dtype=float)
        c_hat = np.asarray(field.full(omega, t, quad), dtype=float)
        d = (
            np.min(np.abs(quad[:, None] - omega[None, :]), axis=1)
            if omega.size
            else np.full(quad.shape, np.inf)
        )
        rel.append(np.abs(c_hat - c_true) / np.maximum(c_true, 1.0e-12))
        logr.append(np.log(np.maximum(c_hat, 1.0e-30) / np.maximum(c_true, 1.0e-30)))
        ctrue.append(c_true)
        chat.append(c_hat)
        dist.append(d)
        neta.append(np.full(quad.shape, float(omega.size)))
        isdeath.append(np.zeros(quad.shape))

        if include_death_branch and omega.size:
            c_true_d = np.asarray(oracle.papangelou_reduced(omega, t), dtype=float)
            c_hat_d = np.asarray(field.reduced(omega, t), dtype=float)
            if omega.size > 1:
                gram = np.abs(omega[:, None] - omega[None, :])
                np.fill_diagonal(gram, np.inf)
                d_d = gram.min(axis=1)
            else:
                d_d = np.full(omega.shape, np.inf)
            rel.append(np.abs(c_hat_d - c_true_d) / np.maximum(c_true_d, 1.0e-12))
            logr.append(
                np.log(np.maximum(c_hat_d, 1.0e-30) / np.maximum(c_true_d, 1.0e-30))
            )
            ctrue.append(c_true_d)
            chat.append(c_hat_d)
            dist.append(d_d)
            neta.append(np.full(omega.shape, float(omega.size - 1)))
            isdeath.append(np.ones(omega.shape))

    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    return {
        "rel": cat(rel),
        "log_ratio": cat(logr),
        "c_true": cat(ctrue),
        "c_hat": cat(chat),
        "dist": cat(dist),
        "n_eta": cat(neta),
        "is_death": cat(isdeath),
    }
