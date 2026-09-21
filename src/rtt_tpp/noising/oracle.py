"""Exact ("oracle") backward rates for the Ginibre--Glauber diffusion.

Why this module exists
----------------------
The forward process is the Glauber superposition

    X_t  =d=  e^{-t} o X_0  +  (1 - e^{-t}) o N_sigma,

i.e. every point of the Ginibre configuration X_0 is killed at rate 1 and new
points are born at rate sigma(x) dx.  Its Janossy density is the superposition
of a determinantal part (kernel Jan_t = e^{-t} K (I - e^{-t} K)^{-1}) and an
independent Poisson part of intensity c(x) = (1 - e^{-t}) sigma(x):

    j_t(eta) = gamma_K(t) * sum_{I subset eta} det(Jan_{t,I}) prod_{y in eta\\I} c(y).

That sum over 2^{|eta|} sub-configurations is what the training pipeline
approximates by Monte-Carlo.  **It does not need to be approximated.**  By
multilinearity of the determinant in its columns, for any matrix A and any
diagonal D = diag(c_y),

    sum_{I subset S} det(A_I) prod_{y in S\\I} c_y  =  det(A_S + D_S),

so

    j_t(eta) = gamma_K(t) * det(M_eta),     M_eta := Jan_{t,eta} + D_{t,eta},
                                            D_{t,eta} = diag((1 - e^{-t}) sigma(y)).

Everything the backward sampler needs is a ratio of such determinants.

Exact backward rates
--------------------
Write c = (1 - e^{-t}) sigma and v_x = (Jan_t(y, x))_{y in eta}.  The
Papangelou conditional intensity of q_t (= the law of X_t) is, by the
Schur-complement formula for a bordered determinant,

    c_t(x, eta) = det(M_{eta u x}) / det(M_eta)
                = c(x) + [ Jan_t(x,x) - v_x^* M_eta^{-1} v_x ]
                = c(x) + f^*(t, x, eta),

which identifies the regression target of the paper,

    f^*(t, x, eta) = E_{I ~ pi_{eta,t}}[ delta_t(x, I) ]
                   = Jan_t(x,x) - v_x^* M_eta^{-1} v_x,

as a **Schur complement of the Janossy kernel** -- no sum, no Monte Carlo, no
network.  The backward (time-reversed) rates of a birth-death process whose
forward birth rate is sigma(x) and whose forward death rate is 1 are

    b_t(x, eta) = 1 * c_t(x, eta)               = c(x) + f^*(t, x, eta)
    d_t(x, eta) = sigma(x) / c_t(x, eta\\{x})    = sigma(x) * (M_eta^{-1})_{xx},

the last equality because the cofactor formula gives
(M_eta^{-1})_{xx} = det(M_{eta\\x}) / det(M_eta) = 1 / c_t(x, eta\\{x}).
So *all* death rates of a configuration come from the diagonal of a single
inverse, and all birth rates from triangular solves against the same
factorisation: one O(|eta|^3) factorisation per (eta, t) serves the whole
thinning step.

Note the sigma(x) factor in d_t.  It is 1 only when the reference Poisson
intensity is 1; here sigma = N / (pi R^2), so dropping it rescales every death
rate by 1/sigma.  (This is the (2.5) vs (2.9) discrepancy in the notes; the
derivation above -- reversal of a birth-death process -- settles it.)

Numerical formulation
---------------------
We never form M_eta explicitly.  With H the (n x K) matrix of Ginibre features
and mu_k(t) the Janossy eigenvalues, set

    A = H diag(sqrt(mu))        (n x K),        b_x = diag(sqrt(mu)) conj(h_x),

so that Jan_{t,eta} = A A^*, Jan_t(y,x) = (A b_x)_y and Jan_t(x,x) = ||b_x||^2.
With the thin SVD A = U S W^*,

    f^*(t,x,eta) = || b_x - W W^* b_x ||^2
                   + sum_i  ( c / (s_i^2 + c) ) | (W^* b_x)_i |^2,
    (M_eta^{-1})_{zz} = sum_i |U_{zi}|^2 / (s_i^2 + c)
                        + ( 1 - sum_i |U_{zi}|^2 ) / c,
    log det M_eta = sum_i log(s_i^2 + c) + (n - r) log c.

Both terms of f^* are non-negative, so the theoretical bound

    0 <= f^*(t, x, eta) <= Jan_t(x, x)

holds *by construction* rather than up to rounding, and there is no
catastrophic cancellation between two large determinants.

The t -> 0 divergence
---------------------
The dataset is the *finite* Ginibre ensemble (eigenvalues of a 64x64 complex
Gaussian matrix), a rank-N projection DPP: the leading eigenvalues of K are
numerically 1, hence mu_k(t) = e^{-t} lambda_k / (1 - e^{-t} lambda_k) blows up
like (1 - e^{-t})^{-1} as t -> 0, and the law of X_0 is carried by the stratum
{|omega| = N}, where no Janossy density in the non-degenerate sense exists.
The oracle stays exact for every t > 0 and the formulation above degrades
gracefully (the coefficients c/(s^2+c) and 1/(s^2+c) simply go to 0), but the
*process* is genuinely singular at t = 0.  Backward simulation must therefore
stop at t_min > 0; ``GinibreOracle.t_min`` records that floor and
``GinibreOracle.check_time`` enforces it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

from rtt_tpp.noising.janossy_core import GinibreDisk, janossy_ratio_schur

__all__ = [
    "GinibreOracle",
    "OracleScoreFn",
    "make_oracle_score_fn",
    "conditional_expectation_exact",
    "brute_force_conditional_expectation",
]


# ---------------------------------------------------------------------------
# Factorisation cache entry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Factorisation:
    """Thin SVD of A = Jan_t^{1/2} restricted to a configuration."""

    omega: np.ndarray      # (n,)   the configuration, in the order given
    U: np.ndarray          # (n, r) left singular vectors of A
    s2: np.ndarray         # (r,)   squared singular values
    W: np.ndarray          # (K, r) right singular vectors of A
    c: float               # (1 - e^{-t}) sigma
    t: float

    @property
    def n(self) -> int:
        return int(self.omega.shape[0])


def _config_key(omega: np.ndarray) -> bytes:
    """Order-independent hashable key for a configuration."""
    if omega.size == 0:
        return b""
    arr = np.ascontiguousarray(omega, dtype=np.complex128)
    order = np.lexsort((arr.imag, arr.real))
    return arr[order].tobytes()


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------


class GinibreOracle:
    """Exact f^*, Papangelou intensity and backward rates for the Ginibre case.

    Parameters
    ----------
    gd
        Spectral decomposition of the Ginibre kernel on D(0, R).
    n_points
        Expected number of points N.  Used only to derive the reference Poisson
        intensity sigma = N / (pi R^2) when ``sigma`` is not given directly.
    sigma
        Reference Poisson intensity.  Overrides ``n_points`` if given.
    t_min
        Smallest diffusion time the oracle will accept.  The finite Ginibre
        ensemble is a projection DPP, so the Janossy kernel diverges as
        t -> 0 (see the module docstring); simulation must stop at t_min > 0.
    cache_size
        Number of (configuration, t) factorisations kept.  The thinning loop
        evaluates the same configuration at two times per step, so 4 is
        already enough to make the cache effective.
    """

    def __init__(
        self,
        gd: GinibreDisk,
        n_points: Optional[int] = None,
        sigma: Optional[float] = None,
        t_min: float = 1.0e-3,
        cache_size: int = 8,
    ) -> None:
        self.gd = gd
        self.R = float(gd.R)
        self.area = float(np.pi * self.R ** 2)
        if sigma is None:
            if n_points is None:
                raise ValueError("give either n_points or sigma")
            sigma = float(n_points) / self.area
        self.sigma = float(sigma)
        self.n_points = int(round(self.sigma * self.area)) if n_points is None else int(n_points)
        self.t_min = float(t_min)
        self._cache: dict[tuple[bytes, float], _Factorisation] = {}
        self._cache_order: list[tuple[bytes, float]] = []
        self._cache_size = int(cache_size)

    # ------------------------------------------------------------------
    # Elementary quantities
    # ------------------------------------------------------------------

    def check_time(self, t: float, rtol: float = 1.0e-9) -> float:
        """Reject t below t_min, up to a relative tolerance.

        The tolerance exists because callers reach t_min by subtraction
        (``t - tau``) and can land a few ulps short of it; that is a rounding
        artefact, not a request to evaluate outside the valid range.
        """
        t = float(t)
        if self.t_min > 0.0 and self.t_min * (1.0 - rtol) <= t < self.t_min:
            return self.t_min
        if t < self.t_min:
            raise ValueError(
                f"t={t:g} is below t_min={self.t_min:g}. The finite Ginibre ensemble "
                "is a projection DPP: the Janossy kernel diverges like (1-e^{-t})^{-1} "
                "as t -> 0 and the law of X_0 has no Janossy density. Stop the backward "
                "process at t_min > 0, or lower GinibreOracle(t_min=...) knowingly."
            )
        return t

    def poisson_weight(self, t: float) -> float:
        """c = (1 - e^{-t}) sigma, the Poisson part of the Papangelou intensity."""
        return float((1.0 - np.exp(-float(t))) * self.sigma)

    def sigma_of(self, points: np.ndarray) -> np.ndarray:
        """sigma(x) = N/(pi R^2) inside D(0,R), 0 outside."""
        pts = np.asarray(points, dtype=np.complex128)
        return np.where(np.abs(pts) <= self.R, self.sigma, 0.0)

    def _amplitudes(self, points: np.ndarray, t: float) -> np.ndarray:
        """A = H diag(sqrt(mu_k(t))), shape (n, K)."""
        pts = np.asarray(points, dtype=np.complex128)
        if pts.size == 0:
            return np.zeros((0, self.gd.K), dtype=np.complex128)
        mu = self.gd.janossy_eigenvalues(t)
        H = self.gd.feature_matrix(pts)
        return H * np.sqrt(np.maximum(mu, 0.0))[np.newaxis, :]

    def _query_amplitudes(self, points: np.ndarray, t: float) -> np.ndarray:
        """B with columns b_x = diag(sqrt(mu)) conj(h_x), shape (K, m)."""
        pts = np.asarray(points, dtype=np.complex128)
        if pts.size == 0:
            return np.zeros((self.gd.K, 0), dtype=np.complex128)
        mu = self.gd.janossy_eigenvalues(t)
        H = self.gd.feature_matrix(pts)                       # (m, K)
        return (H.conj() * np.sqrt(np.maximum(mu, 0.0))[np.newaxis, :]).T

    # ------------------------------------------------------------------
    # Factorisation
    # ------------------------------------------------------------------

    def factorise(self, omega: np.ndarray, t: float) -> _Factorisation:
        """Thin SVD of A_omega, cached on (configuration, t)."""
        t = self.check_time(t)
        omega = np.asarray(omega, dtype=np.complex128)
        key = (_config_key(omega), float(t))
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        c = self.poisson_weight(t)
        A = self._amplitudes(omega, t)
        if A.shape[0] == 0:
            fac = _Factorisation(
                omega=omega,
                U=np.zeros((0, 0), dtype=np.complex128),
                s2=np.zeros(0),
                W=np.zeros((self.gd.K, 0), dtype=np.complex128),
                c=c,
                t=float(t),
            )
        else:
            U, s, Wh = np.linalg.svd(A, full_matrices=False)
            fac = _Factorisation(
                omega=omega,
                U=U,
                s2=np.maximum(s, 0.0) ** 2,
                W=Wh.conj().T,
                c=c,
                t=float(t),
            )

        self._cache[key] = fac
        self._cache_order.append(key)
        while len(self._cache_order) > self._cache_size:
            self._cache.pop(self._cache_order.pop(0), None)
        return fac

    # ------------------------------------------------------------------
    # f^*, Papangelou intensity, energy
    # ------------------------------------------------------------------

    def f_star(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        """f^*(t, x, omega) = Jan_t(x,x) - v_x^* M_omega^{-1} v_x, for each query x.

        Exactly the conditional expectation E_{I ~ pi_{omega,t}}[delta_t(x,I)]
        the GNN is trained to regress -- computed in closed form.
        """
        queries = np.atleast_1d(np.asarray(queries, dtype=np.complex128))
        if queries.size == 0:
            return np.zeros(0)

        fac = self.factorise(omega, t)
        B = self._query_amplitudes(queries, t)                # (K, m)

        if fac.n == 0:
            return np.sum(np.abs(B) ** 2, axis=0).real        # = Jan_t(x,x)

        P = fac.W.conj().T @ B                                # (r, m)
        resid = B - fac.W @ P                                 # (K, m)
        term_perp = np.sum(np.abs(resid) ** 2, axis=0).real
        weights = fac.c / (fac.s2 + fac.c)                    # (r,) in (0, 1]
        term_par = (weights[:, np.newaxis] * np.abs(P) ** 2).sum(axis=0).real
        return term_perp + term_par

    def papangelou(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        """c_t(x, omega) = (1-e^{-t}) sigma(x) + f^*(t, x, omega)."""
        queries = np.atleast_1d(np.asarray(queries, dtype=np.complex128))
        free = (1.0 - np.exp(-float(t))) * self.sigma_of(queries)
        return free + self.f_star(omega, t, queries)

    def janossy_diagonal(self, t: float, queries: np.ndarray) -> np.ndarray:
        """Jan_t(x, x) -- the theoretical upper bound on f^*."""
        B = self._query_amplitudes(np.atleast_1d(np.asarray(queries)), t)
        return np.sum(np.abs(B) ** 2, axis=0).real

    def log_det_M(self, omega: np.ndarray, t: float) -> float:
        """log det(Jan_{t,omega} + D_{t,omega}); j_t(omega) = gamma_K(t) det(M)."""
        fac = self.factorise(omega, t)
        if fac.n == 0:
            return 0.0
        r = fac.s2.shape[0]
        return float(np.sum(np.log(fac.s2 + fac.c)) + (fac.n - r) * np.log(fac.c))

    def energy(self, omega: np.ndarray, t: float) -> float:
        """H_t(omega) = -log det M_omega, so log c_t(x,eta) = H(eta) - H(eta u x).

        This is the exact energy the paper's learned model should parametrise:
        an energy difference satisfies the Papangelou cocycle and heredity by
        construction, which a free-form GNN head does not.
        """
        return -self.log_det_M(omega, t)

    # ------------------------------------------------------------------
    # Reduced (leave-one-out) quantities -- the death branch
    # ------------------------------------------------------------------

    def inverse_diagonal(self, omega: np.ndarray, t: float) -> np.ndarray:
        """diag(M_omega^{-1}); equals det(M_{omega\\z}) / det(M_omega) at z."""
        fac = self.factorise(omega, t)
        if fac.n == 0:
            return np.zeros(0)
        u2 = np.abs(fac.U) ** 2                               # (n, r)
        inv = u2 @ (1.0 / (fac.s2 + fac.c))
        leftover = np.clip(1.0 - u2.sum(axis=1), 0.0, None)   # rank deficiency
        return inv + leftover / fac.c

    def papangelou_reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        """c_t(z, omega\\{z}) for every z in omega, from one factorisation.

        Uses (M^{-1})_{zz} = det(M_{omega\\z}) / det(M_omega) = 1 / c_t(z, omega\\z).
        """
        diag = self.inverse_diagonal(omega, t)
        return np.where(diag > 0.0, 1.0 / np.maximum(diag, 1.0e-300), 0.0)

    def f_star_reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        """f^*(t, z, omega\\{z}) for every z in omega -- the death-query target."""
        omega = np.asarray(omega, dtype=np.complex128)
        free = (1.0 - np.exp(-float(t))) * self.sigma_of(omega)
        return np.clip(self.papangelou_reduced(omega, t) - free, 0.0, None)

    # ------------------------------------------------------------------
    # Backward rates
    # ------------------------------------------------------------------

    def birth_rates(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        """b_t(x, omega) = c_t(x, omega)."""
        return self.papangelou(omega, t, queries)

    def death_rates(self, omega: np.ndarray, t: float) -> np.ndarray:
        """d_t(z, omega) = sigma(z) / c_t(z, omega\\{z}) = sigma(z) (M^{-1})_{zz}."""
        omega = np.asarray(omega, dtype=np.complex128)
        if omega.size == 0:
            return np.zeros(0)
        return self.sigma_of(omega) * self.inverse_diagonal(omega, t)

    def all_rates(
        self,
        omega: np.ndarray,
        t: float,
        birth_locs: np.ndarray,
    ) -> dict:
        """Both rate vectors from a single O(|omega|^3) factorisation."""
        b = self.birth_rates(omega, t, birth_locs)
        d = self.death_rates(omega, t)
        total_birth = float(b.mean() * self.area) if b.size else 0.0
        total_death = float(d.sum()) if d.size else 0.0
        return {
            "birth_rates": b,
            "death_rates": d,
            "birth_locs": np.asarray(birth_locs),
            "total_birth": total_birth,
            "total_death": total_death,
            "total": total_birth + total_death,
        }


# ---------------------------------------------------------------------------
# ScoreFn adapter -- drop-in replacement for GNNScoreAdapter
# ---------------------------------------------------------------------------


class OracleScoreFn:
    """Exposes :class:`GinibreOracle` through the sampler's ScoreFn protocol.

    Implements both the single-query call ``(gd, eta, x, t, is_death) -> f^*``
    and the batched ``batch_scores``.  ``batch_scores`` groups queries by the
    configuration ``omega = context u {x}`` (births keep ``omega = context``,
    deaths recover ``omega = context u {x}``), so the standard thinning step --
    ``n_birth_proposals`` birth queries against eta plus one death query per
    point of eta -- costs a *single* factorisation instead of one per query.
    """

    def __init__(self, oracle: GinibreOracle) -> None:
        self.oracle = oracle

    # single query -------------------------------------------------------
    def __call__(
        self,
        gd: GinibreDisk,
        eta: np.ndarray,
        x: complex,
        t: float,
        is_death: bool = False,
    ) -> float:
        del gd, is_death  # the oracle carries its own kernel; context is already reduced
        return float(self.oracle.f_star(np.asarray(eta), t, np.array([x]))[0])

    # batched ------------------------------------------------------------
    def batch_scores(
        self,
        gd: GinibreDisk,
        queries: Sequence[tuple[np.ndarray, complex, float, bool]],
    ) -> np.ndarray:
        del gd
        out = np.zeros(len(queries), dtype=np.float64)
        if len(queries) == 0:
            return out

        groups: dict[tuple[bytes, float], list[int]] = {}
        omegas: dict[tuple[bytes, float], np.ndarray] = {}
        for i, (context, x, t, is_death) in enumerate(queries):
            ctx = np.asarray(context, dtype=np.complex128)
            omega = np.append(ctx, np.complex128(x)) if is_death else ctx
            key = (_config_key(omega), float(t))
            groups.setdefault(key, []).append(i)
            omegas.setdefault(key, omega)

        for key, idxs in groups.items():
            omega = omegas[key]
            t = key[1]
            births = [i for i in idxs if not queries[i][3]]
            deaths = [i for i in idxs if queries[i][3]]

            if births:
                xs = np.array([np.complex128(queries[i][1]) for i in births])
                # births share the context; the group's omega *is* that context
                vals = self.oracle.f_star(np.asarray(queries[births[0]][0]), t, xs)
                out[np.asarray(births)] = vals

            if deaths:
                reduced = self.oracle.f_star_reduced(omega, t)
                for i in deaths:
                    z = np.complex128(queries[i][1])
                    j = int(np.argmin(np.abs(omega - z)))
                    out[i] = reduced[j]

        return np.maximum(out, 0.0)


def make_oracle_score_fn(
    gd: GinibreDisk,
    n_points: Optional[int] = None,
    sigma: Optional[float] = None,
    t_min: float = 1.0e-3,
) -> OracleScoreFn:
    """Convenience constructor: exact score function for the Ginibre case."""
    return OracleScoreFn(GinibreOracle(gd, n_points=n_points, sigma=sigma, t_min=t_min))


# ---------------------------------------------------------------------------
# Free functions: exact target, and the brute-force reference
# ---------------------------------------------------------------------------


def conditional_expectation_exact(
    gd: GinibreDisk,
    omega: np.ndarray,
    x: complex,
    t: float,
    sigma_uniform: float,
    t_min: float = 0.0,
) -> float:
    """Exact f^*(t, x, omega) -- drop-in replacement for a Monte-Carlo estimate.

    Kept as a free function so the training module can call it without holding
    an oracle instance.  Prefer :class:`GinibreOracle` when scoring many query
    points against the same configuration: it reuses the factorisation.
    """
    oracle = GinibreOracle(gd, sigma=sigma_uniform, t_min=t_min)
    return float(oracle.f_star(np.asarray(omega), t, np.array([x]))[0])


def brute_force_conditional_expectation(
    gd: GinibreDisk,
    omega: np.ndarray,
    x: complex,
    t: float,
    sigma_uniform: float,
) -> float:
    """Reference implementation: the literal 2^{|omega|} sum.

    f^*(t,x,omega) = sum_I pi_{omega,t}(I) delta_t(x,I),
    pi_{omega,t}(I) propto det(Jan_{t,I}) prod_{y in omega\\I} c(y).

    Exponential cost -- for tests on |omega| <= ~12 only.
    """
    omega = np.asarray(omega, dtype=np.complex128)
    n = int(omega.shape[0])
    c = (1.0 - float(np.exp(-float(t)))) * float(sigma_uniform)

    total_w = 0.0
    total_wf = 0.0
    for k in range(n + 1):
        for subset in combinations(range(n), k):
            idx = np.array(subset, dtype=int)
            points_I = omega[idx] if k > 0 else omega[:0]
            det_I = 1.0 if k == 0 else float(np.real(np.linalg.det(gd.janossy_matrix(points_I, t))))
            w = det_I * (c ** (n - k))
            if w <= 0.0:
                continue
            total_w += w
            total_wf += w * janossy_ratio_schur(gd, points_I, x, t)
    if total_w <= 0.0:
        return 0.0
    return float(total_wf / total_w)
