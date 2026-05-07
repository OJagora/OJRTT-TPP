from __future__ import annotations

import numpy as np

from rtt_tpp.noising.janossy_core import (
    GinibreDisk,
    compute_janossy_ratio,
    janossy_ratio_exact,
    janossy_ratio_schur,
)


def test_janossy_ratio_empty_configuration_matches_jxx() -> None:
    gd = GinibreDisk(R=1.0)

    t = 0.7
    x = 0.2 + 0.3j
    points = np.array([], dtype=np.complex128)
    ratio = compute_janossy_ratio(gd, points, x, t)

    mu = gd.janossy_eigenvalues(t)
    hx = gd.feature_vector(x)
    jxx = float(np.real(np.dot(mu, hx * hx.conj())))
    assert np.isclose(ratio, jxx, rtol=1.0e-6, atol=1.0e-9)


def test_janossy_ratio_exact_matches_schur_for_small_random_configuration() -> None:
    gd = GinibreDisk(R=1.0)

    rng = np.random.default_rng(1)
    omega = (rng.uniform(-0.8, 0.8, size=4) + 1j * rng.uniform(-0.8, 0.8, size=4)).astype(np.complex128)
    x = complex(0.1, -0.2)
    ratio_exact = janossy_ratio_exact(gd, omega, x, t=1.0)
    ratio_schur = janossy_ratio_schur(gd, omega, x, t=1.0)

    assert np.isfinite(ratio_exact)
    assert np.isfinite(ratio_schur)
    assert np.isclose(ratio_exact, ratio_schur, rtol=1.0e-6, atol=1.0e-8)
