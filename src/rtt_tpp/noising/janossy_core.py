"""Core numerical helpers for Ginibre-based Janossy ratio computation.

The Janossy density of the thinned Ginibre process e^{-t} o X_0 (the data
component of the forward Glauber dynamics) is determinantal with kernel

    J_t = e^{-t} K (I - e^{-t} K)^{-1},

so its spectral eigenvalues are

    mu_k(t) = e^{-t} lambda_k / (1 - e^{-t} lambda_k),

where {lambda_k} are the eigenvalues of the Ginibre kernel K restricted to
D(0, R) (incomplete gamma weights). This file implements those Janossy
quantities exactly, plus samplers from the subset distribution pi_{eta, t}.

NOTE. The conditional expectation f^*(t, x, eta) = E_{I ~ pi}[delta_t(x, I)]
does **not** have to be estimated by sampling: it is a Schur complement of the
Janossy kernel and is available in closed form. See ``rtt_tpp.noising.oracle``,
which is the reference implementation and the ground truth for evaluating any
learned score. The samplers below are retained as benchmarks and as the
generic (non-determinantal) fallback.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.special import factorial, gammainc, gammaln


class GinibreDisk:
    """Spectral decomposition of the Ginibre kernel restricted to D(0, R)."""

    def __init__(self, R: float = 1.0, tol: float = 1.0e-9, mu_clip: float = 1.0e-12) -> None:
        self.R = float(R)
        self.R2 = self.R * self.R
        self.mu_clip = float(mu_clip)

        ks: list[int] = []
        lams: list[float] = []
        k = 0
        while True:
            lam = float(gammainc(k + 1, self.R2))
            ks.append(k)
            lams.append(lam)
            k += 1
            if lam < tol and k > int(self.R2) + 8:
                break

        self.K = len(lams)
        self.ks = np.asarray(ks, dtype=float)
        self.lambdas = np.asarray(lams, dtype=float)
        self.factorials = np.asarray([factorial(int(kk), exact=False) for kk in ks], dtype=float)
        self.norms = np.sqrt(np.pi * self.lambdas * self.factorials)
        # log ||z^k e^{-|z|^2/2}|| = 0.5 (log pi + log lambda_k + log k!), used by
        # the overflow-free feature evaluation below. For R^2 = 64 the mode count
        # reaches K ~ 117 and k! ~ 1e192: inside float64 range, but with no
        # headroom for larger windows, hence the log-space form.
        with np.errstate(divide="ignore"):
            self.log_norms = 0.5 * (
                np.log(np.pi)
                + np.log(np.maximum(self.lambdas, 1.0e-300))
                + gammaln(self.ks + 1.0)
            )

    # ------------------------------------------------------------------
    # Spectral building blocks
    # ------------------------------------------------------------------

    def feature_vector(self, z: complex) -> np.ndarray:
        """phi_k(z) = z^k e^{-|z|^2/2} / sqrt(pi lambda_k k!)."""
        return self.feature_matrix(np.array([z], dtype=np.complex128))[0]

    def feature_matrix(self, points: np.ndarray) -> np.ndarray:
        """Vectorised, overflow-free evaluation of the feature map.

        Computed in log-polar form,

            log|phi_k(z)| = k log|z| - |z|^2 / 2 - log_norms[k],
            arg  phi_k(z) = k arg(z),

        so neither z^k (which reaches 1e105 at |z| = 8, k = 117) nor k! is ever
        formed explicitly, and the whole configuration is evaluated in one shot
        instead of a Python loop over points.
        """
        pts = np.asarray(points, dtype=np.complex128).ravel()
        if pts.size == 0:
            return np.zeros((0, self.K), dtype=np.complex128)

        r = np.abs(pts)[:, np.newaxis]            # (m, 1)
        theta = np.angle(pts)[:, np.newaxis]      # (m, 1)
        ks = self.ks[np.newaxis, :]               # (1, K)

        with np.errstate(divide="ignore", invalid="ignore"):
            log_mag = ks * np.log(r) - 0.5 * r ** 2 - self.log_norms[np.newaxis, :]

        # z = 0 is a removable singularity: phi_0(0) = 1 / norms[0], phi_k(0) = 0.
        zero = r == 0.0
        if np.any(zero):
            log_mag = np.where(zero & (ks > 0), -np.inf, log_mag)
            log_mag = np.where(zero & (ks == 0), -self.log_norms[np.newaxis, :], log_mag)

        return np.exp(log_mag) * np.exp(1j * ks * theta)

    # ------------------------------------------------------------------
    # Untimed Ginibre kernel K (used for stable GNN features)
    # ------------------------------------------------------------------

    def kernel_eval(self, x: complex, y: complex) -> complex:
        hx = self.feature_vector(x)
        hy = self.feature_vector(y)
        return complex(np.dot(self.lambdas * hx, hy.conj()))

    def kernel_matrix(self, points: np.ndarray) -> np.ndarray:
        if len(points) == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        H = self.feature_matrix(points)
        return (H * self.lambdas[np.newaxis, :]) @ H.conj().T

    # ------------------------------------------------------------------
    # Janossy kernel J_t = e^{-t} K (I - e^{-t} K)^{-1}
    # ------------------------------------------------------------------

    def janossy_eigenvalues(self, t: float) -> np.ndarray:
        """Eigenvalues of the Janossy kernel J_t of the e^{-t}-thinned Ginibre.

        mu_k(t) = e^{-t} lambda_k / (1 - e^{-t} lambda_k).

        The denominator can be very small when lambda_k is close to 1 (bulk
        eigenvalues for R^2 large). We floor it at ``self.mu_clip`` to avoid
        divisions by zero.

        This is not a numerical detail but the signature of a genuine
        singularity. The dataset is the *finite* Ginibre ensemble -- the
        eigenvalues of an N x N complex Gaussian matrix -- which is a rank-N
        projection DPP: lambda_k = 1 to machine precision for k well below
        R^2 = N, so mu_k(t) ~ (1 - e^{-t})^{-1} -> infinity as t -> 0, and the
        law of X_0 is carried by the stratum {|omega| = N} where no Janossy
        density exists in the non-degenerate sense. Backward simulation must
        stop at some t_min > 0; see ``GinibreOracle.t_min``. Two principled
        alternatives, if the divergence is unacceptable: use a beta-thinned
        Ginibre kernel (Lavancier, Moller & Rubak 2015), whose eigenvalues stay
        bounded away from 1, or condition the sampler on |omega| = N.
        """
        scaled = self.lambdas * float(np.exp(-float(t)))
        denom = np.maximum(1.0 - scaled, self.mu_clip)
        return scaled / denom

    def janossy_matrix(self, points: np.ndarray, t: float) -> np.ndarray:
        if len(points) == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        mu = self.janossy_eigenvalues(t)
        H = self.feature_matrix(points)
        return (H * mu[np.newaxis, :]) @ H.conj().T

    def janossy_kernel_eval(self, x: complex, y: complex, t: float) -> complex:
        mu = self.janossy_eigenvalues(t)
        hx = self.feature_vector(x)
        hy = self.feature_vector(y)
        return complex(np.dot(mu * hx, hy.conj()))


def janossy_ratio_exact(
    gd: GinibreDisk,
    points_I: np.ndarray,
    x: complex,
    t: float,
    eps: float = 1.0e-15,
) -> float:
    """Exact delta_t(x, I) = det(J_{I cup {x}}) / det(J_I) by direct determinants."""
    if len(points_I) == 0:
        return float(np.real(gd.janossy_kernel_eval(x, x, t)))

    all_pts = np.append(points_I, x)
    J_full = gd.janossy_matrix(all_pts, t)
    J_I = gd.janossy_matrix(points_I, t)

    det_full = np.linalg.det(J_full)
    det_I = np.linalg.det(J_I)

    if abs(det_I) < eps:
        return 1e-12

    ratio = float(np.real(det_full / det_I))
    return max(ratio, 1e-12)


def janossy_ratio_schur(
    gd: GinibreDisk,
    points_I: np.ndarray,
    x: complex,
    t: float,
) -> float:
    """delta_t(x, I) via the Schur complement of the Janossy kernel J_t.

    delta_t(x, I) = J_t(x, x) - J_t(x, I)^* J_t(I, I)^{-1} J_t(I, x).

    Numerically more stable than computing two determinants.
    """
    d = gd.janossy_kernel_eval(x, x, t)
    n = len(points_I)

    if n == 0:
        return max(float(np.real(d)), 1e-12)

    J_I = gd.janossy_matrix(points_I, t)
    c = np.array([gd.janossy_kernel_eval(xi, x, t) for xi in points_I])

    try:
        v = np.linalg.solve(J_I, c)
        schur = float(np.real(d)) - float(np.real(np.dot(c.conj(), v)))
    except np.linalg.LinAlgError:
        schur = 0.0

    return max(schur, 1e-12)


def compute_janossy_ratio(
    gd: GinibreDisk,
    points_I: np.ndarray,
    x: complex,
    t: float,
    method: str = "schur",
) -> float:
    """Dispatcher for delta_t(x, I)."""
    if method == "exact":
        return janossy_ratio_exact(gd, points_I, x, t)
    return janossy_ratio_schur(gd, points_I, x, t)


# ---------------------------------------------------------------------------
# Exact L-ensemble sampler for pi_{omega, t}
# ---------------------------------------------------------------------------
#
# BENCHMARK / FALLBACK ONLY. The training target f^* = E_pi[delta_t(x, I)] is
# available in closed form (``rtt_tpp.noising.oracle``); drawing I and using
# delta_t(x, I) as a per-sample target is unbiased but carries an irreducible,
# heavy-tailed variance floor (delta is a ratio of determinants). Keep these
# samplers for benchmarking the variance of the Monte-Carlo target, and for
# models where no closed form exists.
#
# Setup. From Appendix C of the paper,
#     pi_{omega, t}(I) ∝ alpha_{omega, t}(I)
#                      = det(J_{t, I}) * prod_{w in omega \ I} c_w,
# with c_w = (1 - e^{-t}) sigma(w). Setting L_ij = J_t(omega_i, omega_j) /
# sqrt(c_i c_j) (a Hermitian |omega| x |omega| matrix), the standard
# L-ensemble identity
#     alpha(I) = (prod_{w in omega} c_w) * det(L_I)
# shows that pi(I) is exactly the L-ensemble on omega with kernel L. The
# Hough-Krishnapur-Peres-Virag (2006) / Kulesza-Taskar (2012, Alg. 1)
# algorithm samples it exactly in O(|omega|^3): no MCMC, no enumeration.
# This is strictly better than the Gibbs sampler we used previously --
# Gibbs was approximate (mixing-time dependent) and slower per draw.


def _project_out_row(V: np.ndarray, idx: int) -> np.ndarray:
    """Orthonormal basis for {v in colspan(V) : v[idx] = 0}.

    V is assumed orthonormal, n x k, complex. Returns an n x (k-1) matrix.
    Uses a rank-1 cancellation followed by a QR re-orthonormalization to
    keep V numerically orthonormal across the projection-DPP loop.
    """
    n, k = V.shape
    if k == 0:
        return V
    row = V[idx, :]
    if not np.any(np.abs(row) > 1.0e-15):
        return V[:, :-1]
    j = int(np.argmax(np.abs(row)))
    pivot = V[idx, j]
    factors = V[idx, :] / pivot                # (k,)
    Vnew = V - np.outer(V[:, j], factors)
    Vnew = np.delete(Vnew, j, axis=1)
    if Vnew.shape[1] == 0:
        return Vnew
    Q, _ = np.linalg.qr(Vnew)
    return Q


def _projection_dpp_sample(
    V: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    """Sample a |J|-element point set from the projection DPP onto colspan(V).

    Inner loop of Kulesza-Taskar Algorithm 1.
    """
    n, k = V.shape
    if k == 0:
        return np.array([], dtype=int)
    selected: list[int] = []
    Vcur = V
    for _ in range(k):
        row_sq = np.sum(np.abs(Vcur) ** 2, axis=1).real
        total = float(row_sq.sum())
        if total <= 1.0e-30:
            break
        probs = np.clip(row_sq / total, 0.0, None)
        s = float(probs.sum())
        if s <= 0.0:
            break
        probs = probs / s
        idx = int(rng.choice(n, p=probs))
        selected.append(idx)
        Vcur = _project_out_row(Vcur, idx)
    return np.array(selected, dtype=int)


def sample_subconfiguration_l_ensemble(
    gd: GinibreDisk,
    omega: np.ndarray,
    t: float,
    sigma_uniform: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Exact draw of I ~ pi_{omega, t} via the L-ensemble representation.

    O(|omega|^3) -- no MCMC, no 2^|omega| enumeration. See module-level
    comment for the derivation pi(I) ∝ det(L_I).
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(omega)
    if n == 0:
        return omega.copy()

    c = (1.0 - float(np.exp(-float(t)))) * float(sigma_uniform)
    if c <= 0.0:
        # t -> 0 limit: every eigenvalue of L diverges, every mode is included
        # (lambda / (1 + lambda) -> 1), so I = omega almost surely.
        return omega.copy()

    J = gd.janossy_matrix(omega, float(t))
    J = (J + J.conj().T) / 2.0   # numerical Hermitization
    L = J / c

    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals = np.maximum(np.real(eigvals), 0.0)

    p = eigvals / (1.0 + eigvals)
    incl = rng.random(n) < p
    if not incl.any():
        return omega[:0].copy()

    V = eigvecs[:, incl]
    idx = _projection_dpp_sample(V, rng)
    return omega[idx]


def sample_one_delta(
    gd: GinibreDisk,
    omega: np.ndarray,
    x: complex,
    t: float,
    sigma_uniform: float,
    method: str = "l_ensemble",
    rng: Optional[np.random.Generator] = None,
    gibbs_burnin: int = 50,
    gibbs_thin: int = 5,
) -> Tuple[float, np.ndarray]:
    """Draw I ~ pi_{omega, t} and return (delta_t(x, I), I).

    The L^2 projection theorem makes this an unbiased per-sample target for
    f^*(t, x, omega) = E[delta_t(x, I) | X_t = omega], so SGD on the MSE
    against (delta, x, omega) converges to f^* without ever evaluating the
    2^|omega| sum that defines the conditional expectation.

    Default sampler is the exact L-ensemble algorithm (O(|omega|^3)). Gibbs
    is kept for benchmarking via ``method="gibbs"``.
    """
    if rng is None:
        rng = np.random.default_rng()
    if method == "l_ensemble":
        I = sample_subconfiguration_l_ensemble(gd, omega, t, sigma_uniform, rng=rng)
    elif method == "gibbs":
        I = sample_subconfiguration_gibbs(
            gd, omega, t, sigma_uniform,
            burnin=gibbs_burnin, thin=gibbs_thin, rng=rng,
        )
    else:
        raise ValueError(f"unknown sampling method: {method!r}")
    return janossy_ratio_schur(gd, I, x, t), I


# ---------------------------------------------------------------------------
# Gibbs sampler (kept for benchmarking; not used by the training loop)
# ---------------------------------------------------------------------------


def _gibbs_sweep(
    gd: GinibreDisk,
    omega: np.ndarray,
    t: float,
    sigma_uniform: float,
    mask: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> None:
    """Single-site Gibbs steps targeting pi_{omega, t}(I) ∝ alpha_{omega, t}(I).

    Conditional inclusion probability:
        P(y in I | I_{-y}) = delta_t(y, I_{-y}) / [delta_t(y, I_{-y}) + (1 - e^{-t}) sigma(y)].

    ``mask`` is updated in place.
    """
    n = len(omega)
    if n == 0:
        return
    factor = (1.0 - float(np.exp(-float(t)))) * float(sigma_uniform)
    for _ in range(n_steps):
        j = int(rng.integers(0, n))
        y = omega[j]
        mask[j] = False
        I_minus_y = omega[mask]
        r = janossy_ratio_schur(gd, I_minus_y, y, t)
        denom = r + factor
        prob_in = r / denom if denom > 0.0 else 0.0
        mask[j] = bool(rng.random() < prob_in)


def sample_subconfiguration_gibbs(
    gd: GinibreDisk,
    omega: np.ndarray,
    t: float,
    sigma_uniform: float,
    burnin: int = 50,
    thin: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Approximate draw of I ~ pi_{omega, t} via single-site Gibbs.

    Provided as a benchmark / fallback. The exact L-ensemble sampler
    (``sample_subconfiguration_l_ensemble``) is preferred for both speed and
    correctness.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(omega)
    if n == 0:
        return omega.copy()
    mask = rng.random(n) < 0.5
    _gibbs_sweep(gd, omega, t, sigma_uniform, mask, burnin + thin, rng)
    return omega[mask]


def estimate_conditional_expectancy_gibbs(
    gd: GinibreDisk,
    omega: np.ndarray,
    x: complex,
    t: float,
    sigma_uniform: float,
    num_samples: int = 50,
    burnin: int = 200,
    thin: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """MC estimate of E[delta_t(x, I) | X_t = omega] under pi_{omega, t}.

    Diagnostic only. The training loop never computes this expectation:
    SGD on the per-sample MSE against ``sample_one_delta`` already converges
    to f^* by the L^2 projection theorem (see Section 2 of the paper).
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(omega)
    if n == 0:
        return float(janossy_ratio_schur(gd, omega, x, t))

    mask = rng.random(n) < 0.5
    _gibbs_sweep(gd, omega, t, sigma_uniform, mask, burnin, rng)

    samples = []
    for _ in range(num_samples):
        _gibbs_sweep(gd, omega, t, sigma_uniform, mask, thin, rng)
        I = omega[mask]
        samples.append(janossy_ratio_schur(gd, I, x, t))

    return float(np.mean(samples))