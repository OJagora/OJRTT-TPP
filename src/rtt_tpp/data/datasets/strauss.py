"""The Strauss process on a disk: the first non-determinantal model in the repo.

Why this one
------------
The Ginibre ensemble is a determinantal process, and for a DPP the backward
rates are analytic (:mod:`rtt_tpp.noising.oracle`), so nothing about a learning
pipeline is really tested by it -- the target is a closed form the pipeline
could have called instead.  The Strauss process is the smallest departure from
that world which is still fully checkable:

    c(x, omega) = beta * gamma^{ n_R(x, omega) },
    n_R(x, omega) = #{ y in omega : |x - y| <= R_int },

with gamma in [0, 1] (gamma = 1 is Poisson(beta), gamma = 0 is the hard core at
range R_int).  It has a Papangelou conditional intensity in closed form, it is
*not* determinantal, and its interaction is exactly the pairwise form the
learned potential in :mod:`rtt_tpp.models.pair_potential` can represent -- so a
fitted log-potential can be plotted against a step of height log gamma.

Note that gamma <= 1 is required for the density to be integrable (Kelly &
Ripley 1976): for gamma > 1 the process is not well defined on a bounded window
with unbounded cardinality, and the sampler below would drift to ever larger
configurations.

Sampling
--------
Birth-death Metropolis-Hastings (Geyer & Moller 1994).  With density
f(omega) = beta^{|omega|} gamma^{s(omega)} with respect to the unit-rate
Poisson process on the window, propose with probability 1/2

    birth : y ~ Unif(D),  accept with min(1, c(y, omega) |D| / (n + 1))
    death : z ~ Unif(omega), accept with min(1, n / (c(z, omega \\ z) |D|))

which satisfies detailed balance for f.  The chain is geometrically ergodic for
gamma <= 1 (Geyer & Moller 1994, Prop. 2); ``n_steps`` should be a few hundred
times the expected cardinality.  No perfect simulation here -- if you need it,
dominated CFTP (Kendall & Moller 2000) applies to this density unchanged.

References
----------
F. P. Kelly, B. D. Ripley (1976). A note on Strauss's model for clustering.
    Biometrika 63(2), 357-360.
C. J. Geyer, J. Moller (1994). Simulation procedures and likelihood inference
    for spatial point processes. Scand. J. Statist. 21(4), 359-373.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = [
    "strauss_papangelou",
    "strauss_n_neighbours",
    "sample_strauss",
    "sample_strauss_configs",
]


def strauss_n_neighbours(
    queries: np.ndarray, omega: np.ndarray, r_int: float
) -> np.ndarray:
    """n_R(x, omega) for every query point, as a float array."""
    queries = np.atleast_1d(np.asarray(queries, dtype=np.complex128))
    omega = np.asarray(omega, dtype=np.complex128)
    if omega.size == 0:
        return np.zeros(queries.shape[0], dtype=float)
    d = np.abs(queries[:, None] - omega[None, :])
    return (d <= float(r_int)).sum(axis=1).astype(float)


def strauss_papangelou(
    queries: np.ndarray,
    omega: np.ndarray,
    beta: float,
    gamma: float,
    r_int: float,
) -> np.ndarray:
    """Exact c(x, omega) = beta gamma^{n_R(x, omega)}.

    This is the ground truth the learned field is scored against, and it plays
    for the Strauss process the role :class:`~rtt_tpp.noising.oracle.GinibreOracle`
    plays for the Ginibre ensemble.
    """
    n = strauss_n_neighbours(queries, omega, r_int)
    return float(beta) * np.power(float(gamma), n)


def strauss_papangelou_reduced(
    omega: np.ndarray, beta: float, gamma: float, r_int: float
) -> np.ndarray:
    """c(z, omega \\ {z}) for every z in omega -- the death branch."""
    omega = np.asarray(omega, dtype=np.complex128)
    if omega.size == 0:
        return np.zeros(0)
    d = np.abs(omega[:, None] - omega[None, :])
    np.fill_diagonal(d, np.inf)
    n = (d <= float(r_int)).sum(axis=1).astype(float)
    return float(beta) * np.power(float(gamma), n)


def _uniform_disk(n: int, R: float, rng: np.random.Generator) -> np.ndarray:
    rad = R * np.sqrt(rng.random(n))
    ang = 2.0 * np.pi * rng.random(n)
    return (rad * np.exp(1j * ang)).astype(np.complex128)


def sample_strauss(
    beta: float,
    gamma: float,
    r_int: float,
    R: float,
    rng: Optional[np.random.Generator] = None,
    n_steps: int = 20000,
    init: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One approximate draw from Strauss(beta, gamma, r_int) on D(0, R).

    Birth-death Metropolis-Hastings run for ``n_steps`` proposals from a
    Poisson(beta) start.  ``gamma`` must be in [0, 1].
    """
    if rng is None:
        rng = np.random.default_rng()
    beta = float(beta)
    gamma = float(gamma)
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(
            f"gamma={gamma:g} outside [0, 1]: the Strauss density is not integrable "
            "for gamma > 1 (Kelly & Ripley 1976), and this chain would not converge"
        )
    area = float(np.pi * R ** 2)

    if init is None:
        n0 = rng.poisson(beta * area)
        omega = _uniform_disk(int(n0), R, rng)
    else:
        omega = np.asarray(init, dtype=np.complex128)

    for _ in range(int(n_steps)):
        n = omega.size
        if rng.random() < 0.5:
            # birth
            y = _uniform_disk(1, R, rng)[0]
            c = float(strauss_papangelou(np.array([y]), omega, beta, gamma, r_int)[0])
            if rng.random() < min(1.0, c * area / (n + 1.0)):
                omega = np.append(omega, y)
        else:
            # death
            if n == 0:
                continue
            j = int(rng.integers(n))
            reduced = np.delete(omega, j)
            c = float(
                strauss_papangelou(omega[j : j + 1], reduced, beta, gamma, r_int)[0]
            )
            # c = 0 (hard core violated) means the point should never have been
            # there; killing it is always accepted.
            accept = 1.0 if c <= 0.0 else min(1.0, n / (c * area))
            if rng.random() < accept:
                omega = reduced

    return omega.astype(np.complex128)


def sample_strauss_configs(
    n_configs: int,
    beta: float,
    gamma: float,
    r_int: float,
    R: float,
    rng: Optional[np.random.Generator] = None,
    n_steps: int = 20000,
    thin_steps: Optional[int] = None,
) -> list[np.ndarray]:
    """``n_configs`` draws, the chain being continued and thinned between them.

    The first costs ``n_steps`` proposals; each subsequent one costs
    ``thin_steps`` (default ``n_steps // 4``) continued from the previous state.
    Successive configurations are therefore *not* independent -- adequate for
    training data, and the reason the diagnostics below always re-run a fresh
    chain for held-out configurations.
    """
    if rng is None:
        rng = np.random.default_rng()
    thin = int(thin_steps) if thin_steps is not None else max(1, int(n_steps) // 4)

    out: list[np.ndarray] = []
    omega = sample_strauss(beta, gamma, r_int, R, rng=rng, n_steps=n_steps)
    out.append(omega)
    for _ in range(int(n_configs) - 1):
        omega = sample_strauss(
            beta, gamma, r_int, R, rng=rng, n_steps=thin, init=omega
        )
        out.append(omega)
    return out
