"""The oracle is only useful if it is exactly right. These tests pin that down.

The central check is ``test_exact_matches_brute_force``: the closed form is
compared against the literal 2^{|eta|} sum it replaces. Everything else checks
a structural property that the closed form gets for free and a learned model
does not (range, cocycle, energy consistency, birth/death coherence).
"""

from __future__ import annotations

import numpy as np
import pytest

from rtt_tpp.evaluation.gnz import (
    OraclePapangelou,
    gnz_residuals,
    sample_q_t,
    summarise_residuals,
)
from rtt_tpp.noising.janossy_core import GinibreDisk, sample_one_delta
from rtt_tpp.noising.oracle import (
    GinibreOracle,
    OracleScoreFn,
    brute_force_conditional_expectation,
    conditional_expectation_exact,
)

R_SMALL = 2.0
SIGMA_SMALL = 4.0 / (np.pi * R_SMALL ** 2)


def _oracle() -> GinibreOracle:
    return GinibreOracle(GinibreDisk(R=R_SMALL), sigma=SIGMA_SMALL, t_min=1.0e-6)


def _random_config(n: int, rng: np.random.Generator) -> np.ndarray:
    return (
        rng.uniform(-1.4, 1.4, n) + 1j * rng.uniform(-1.4, 1.4, n)
    ).astype(np.complex128)


# ---------------------------------------------------------------------------
# The central identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.1, 0.5, 2.0])
@pytest.mark.parametrize("n", [0, 1, 3, 6, 8])
def test_exact_matches_brute_force(t: float, n: int) -> None:
    """f^* in closed form == sum over all 2^n sub-configurations."""
    rng = np.random.default_rng(1000 * n + int(100 * t))
    orc = _oracle()
    omega = _random_config(n, rng)
    x = complex(rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2))

    exact = float(orc.f_star(omega, t, np.array([x]))[0])
    brute = brute_force_conditional_expectation(orc.gd, omega, x, t, SIGMA_SMALL)

    assert np.isclose(exact, brute, rtol=1.0e-9, atol=1.0e-12)


def test_free_function_matches_oracle() -> None:
    rng = np.random.default_rng(7)
    orc = _oracle()
    omega = _random_config(5, rng)
    x = complex(0.2, -0.1)
    assert np.isclose(
        conditional_expectation_exact(orc.gd, omega, x, 0.6, SIGMA_SMALL),
        float(orc.f_star(omega, 0.6, np.array([x]))[0]),
        rtol=1.0e-12,
    )


# ---------------------------------------------------------------------------
# Structural properties -- free for the oracle, not for a generic GNN head
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.05, 0.5, 4.0])
def test_range_bound(t: float) -> None:
    """0 <= f^*(t, x, eta) <= Jan_t(x, x), by construction, not by rounding."""
    rng = np.random.default_rng(int(1000 * t))
    orc = _oracle()
    omega = _random_config(9, rng)
    xs = _random_config(64, rng)

    f = orc.f_star(omega, t, xs)
    upper = orc.janossy_diagonal(t, xs)
    assert np.all(f >= 0.0)
    assert np.all(f <= upper * (1.0 + 1.0e-9) + 1.0e-15)


def test_cocycle() -> None:
    """c(x, w) c(y, w u x) == c(y, w) c(x, w u y): the Gibbs cocycle."""
    rng = np.random.default_rng(11)
    orc = _oracle()
    omega = _random_config(5, rng)
    x, y = complex(0.3, -0.4), complex(-0.5, 0.6)
    t = 0.7

    left = orc.papangelou(omega, t, np.array([x]))[0] * orc.papangelou(
        np.append(omega, x), t, np.array([y])
    )[0]
    right = orc.papangelou(omega, t, np.array([y]))[0] * orc.papangelou(
        np.append(omega, y), t, np.array([x])
    )[0]
    assert np.isclose(left, right, rtol=1.0e-10)


def test_energy_difference_is_log_papangelou() -> None:
    """log c_t(x, eta) == H_t(eta) - H_t(eta u {x}) with H = -log det M."""
    rng = np.random.default_rng(13)
    orc = _oracle()
    omega = _random_config(6, rng)
    x = complex(0.1, 0.2)
    t = 0.9

    lhs = float(np.log(orc.papangelou(omega, t, np.array([x]))[0]))
    rhs = orc.energy(omega, t) - orc.energy(np.append(omega, x), t)
    assert np.isclose(lhs, rhs, rtol=1.0e-10, atol=1.0e-12)


# ---------------------------------------------------------------------------
# Birth / death coherence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.2, 1.0])
def test_reduced_matches_leave_one_out(t: float) -> None:
    """The diag-of-inverse shortcut equals recomputing f^* on eta \\ {z}."""
    rng = np.random.default_rng(int(100 * t) + 5)
    orc = _oracle()
    omega = _random_config(7, rng)

    fast = orc.f_star_reduced(omega, t)
    slow = np.array(
        [
            float(orc.f_star(np.delete(omega, j), t, np.array([omega[j]]))[0])
            for j in range(omega.size)
        ]
    )
    assert np.allclose(fast, slow, rtol=1.0e-9, atol=1.0e-14)


def test_death_rate_is_sigma_over_reduced_papangelou() -> None:
    """d_t(z, eta) = sigma(z) / c_t(z, eta\\{z}). The sigma factor is not 1."""
    rng = np.random.default_rng(17)
    orc = _oracle()
    omega = _random_config(6, rng)
    t = 0.4

    rates = orc.death_rates(omega, t)
    expected = orc.sigma_of(omega) / orc.papangelou_reduced(omega, t)
    assert np.allclose(rates, expected, rtol=1.0e-12)
    assert not np.isclose(SIGMA_SMALL, 1.0)  # otherwise the test proves nothing


def test_batch_scores_matches_single_queries() -> None:
    """The grouped batch path is exactly the per-query path."""
    rng = np.random.default_rng(19)
    orc = _oracle()
    gd = orc.gd
    score_fn = OracleScoreFn(orc)

    eta = _random_config(6, rng)
    cands = _random_config(5, rng)
    t = 0.4

    queries = [(eta, c, t, False) for c in cands]
    queries += [(np.delete(eta, j), eta[j], t, True) for j in range(eta.size)]

    batched = score_fn.batch_scores(gd, queries)
    single = np.array([score_fn(gd, q[0], q[1], q[2], q[3]) for q in queries])
    assert np.allclose(batched, single, rtol=1.0e-10, atol=1.0e-14)


# ---------------------------------------------------------------------------
# The oracle vs. the Monte-Carlo target it replaces
# ---------------------------------------------------------------------------


def test_monte_carlo_target_converges_to_the_oracle() -> None:
    """Averaging many delta_t(x, I) draws must approach the closed form.

    This is the consistency check on the *estimator*: it is unbiased, so the
    average converges -- slowly, and with a heavy tail, which is precisely the
    argument for using the closed form as the training target.
    """
    rng = np.random.default_rng(23)
    orc = _oracle()
    omega = _random_config(6, rng)
    x = complex(0.15, -0.25)
    t = 0.8

    exact = float(orc.f_star(omega, t, np.array([x]))[0])
    draws = np.array(
        [
            sample_one_delta(orc.gd, omega, x, t, SIGMA_SMALL, rng=rng)[0]
            for _ in range(4000)
        ]
    )
    stderr = draws.std(ddof=1) / np.sqrt(draws.size)
    assert abs(draws.mean() - exact) < 5.0 * stderr + 1.0e-9


# ---------------------------------------------------------------------------
# End-to-end: the oracle satisfies the GNZ identity it will be used to test
# ---------------------------------------------------------------------------


def test_oracle_passes_its_own_gnz_test() -> None:
    """GNZ residuals of the exact field are mean-zero on samples from q_t.

    This checks the oracle, the sigma convention and the forward superposition
    together: if any of them were inconsistent the residuals would not vanish.
    """
    n_points = 10
    R = float(np.sqrt(n_points))
    gd = GinibreDisk(R=R)
    orc = GinibreOracle(gd, n_points=n_points, t_min=1.0e-4)
    rng = np.random.default_rng(29)

    t = 1.0
    configs = sample_q_t(300, n_points, t, orc.sigma, R, rng)
    residuals = gnz_residuals(OraclePapangelou(orc), configs, t, R, n_quad=1500, rng=rng)

    for summary in summarise_residuals(residuals):
        assert abs(summary.z) < 4.0, f"{summary.name} residual rejected: z={summary.z:.2f}"
