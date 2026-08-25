"""Energy parametrisation of the backward rates: a learned kernel + log-determinant.

The problem with a free-form head
---------------------------------
A GNN that maps (t, x, eta) to a scalar returns an arbitrary measurable
function. A genuine Papangelou conditional intensity is not arbitrary: if
q_t << pi_1 with hereditary density f, then c_t(x, eta) = f(eta u x) / f(eta),
which forces the **cocycle**

    c(x, eta) c(y, eta u {x}) = c(y, eta) c(x, eta u {y})      (a.e. x != y)

and heredity. Cocycle + heredity + GNZ characterise Gibbs measures (Georgii
1976; Nguyen-Zessin 1979). A free head satisfies none of it, and -- worse for
this sampler -- nothing ties the birth head to the death head, even though the
death rate evaluates the *same* function at eta \\ {x} and inverts it.

Parametrise the energy instead:

    log b_theta(t, x, eta) = H_theta(t, eta) - H_theta(t, eta u {x}),

and cocycle and heredity hold identically, for free, at every parameter value
-- including at random initialisation. Both branches now come from one object.

Which energy?
-------------
For the Ginibre-Glauber diffusion the exact energy is known
(``rtt_tpp.noising.oracle``):

    H_t(eta) = -log det( Jan_{t,eta} + D_{t,eta} ),

so the right hypothesis class is a **learned kernel plus a log-determinant**:
a Hermitian-by-construction kernel k_theta(t, z, z') = phi_theta(t,z)
phi_theta(t,z')^*, and

    H_theta(t, eta) = -log det( k_theta(t, eta) + D_{t,eta} ),

with D the *known* Poisson part, D = diag((1 - e^{-t}) sigma(y)) -- not
learned. This class contains the Ginibre solution exactly (take
phi_j = sqrt(mu_j(t)) varphi_j, which is what
:class:`GinibreAnalyticFeatures` returns), is permutation-invariant by
construction, and the normalising constant cancels in the energy difference,
so unlike generic NCE for energy-based models there is no free log Z.

The algebra (and why it is cheap)
---------------------------------
Write Phi in C^{n x m} for the features of the configuration, phi(x) in C^m
(a row) for a query, D = diag(c_y), and

    W = Phi^* D^{-1} Phi   in C^{m x m},        A = (I_m + W)^{-1}.

Then, with M = Phi Phi^* + D = k_theta(eta) + D,

    f^*(t, x, eta)   = k(x,x) - v_x^* M^{-1} v_x = phi(x) A phi(x)^*
    (M^{-1})_{zz}    = (1/c_z) ( 1 - phi(z) A phi(z)^* / c_z )
    f^*(t, z, eta\\z) = c_z q(z) / (c_z - q(z)),   q(z) := phi(z) A phi(z)^*
    log det M        = sum_y log c_y + log det(I_m + W)

by the push-through / Woodbury identities. Three consequences:

1. **Both branches are one quadratic form** q(z) = ||L^{-1} phi(z)^*||^2, with
   L the Cholesky factor of I_m + W. The birth and death heads cannot drift
   apart because there are no two heads.
2. **Cost is O(n m^2 + m^3), independent of |eta|^3.** One m x m Cholesky per
   configuration serves every birth proposal and every death in a thinning
   step.
3. **The range bound is structural.** A ⪯ I gives 0 < f^* <= k(x,x)
   identically, and q(z) < c_z for z in eta because M^{-1} is positive
   definite -- so heredity and the bound survive at any parameter value,
   rather than being learned and then violated off-distribution.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

__all__ = [
    "TimeEncoding",
    "build_kernel_energy_model",
    "load_energy_score_fn",
    "IsotropicFeatureNet",
    "GenericFeatureNet",
    "GinibreAnalyticFeatures",
    "KernelEnergyScore",
    "KernelEnergyScoreFn",
]


# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------


class TimeEncoding(nn.Module):
    """Sinusoidal encoding of log t, plus the two Glauber mixing weights.

    log t rather than t because the diffusion time spans decades (t_min ~ 1e-2
    to T ~ 5) and everything interesting happens near the bottom of that range;
    e^{-t} and 1 - e^{-t} are appended because they are the coefficients that
    actually enter the forward superposition, so the network never has to learn
    them.
    """

    def __init__(self, n_frequencies: int = 8, log_t_scale: float = 1.0) -> None:
        super().__init__()
        self.n_frequencies = int(n_frequencies)
        freqs = torch.exp(torch.linspace(0.0, math.log(32.0), self.n_frequencies))
        self.register_buffer("freqs", freqs)
        self.log_t_scale = float(log_t_scale)

    @property
    def out_dim(self) -> int:
        return 2 * self.n_frequencies + 3

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (...,) -> (..., out_dim)."""
        t = t.clamp_min(1.0e-12)
        log_t = torch.log(t) * self.log_t_scale
        ang = log_t[..., None] * self.freqs
        return torch.cat(
            [
                torch.sin(ang),
                torch.cos(ang),
                log_t[..., None],
                torch.exp(-t)[..., None],
                (1.0 - torch.exp(-t))[..., None],
            ],
            dim=-1,
        )


class _RadialEncoding(nn.Module):
    """Gaussian RBFs in u = |z|^2 / R^2 in [0, 1], plus u itself.

    |z|^2 rather than |z| because the Ginibre modes are naturally indexed by
    |z|^2 (mode k peaks at |z|^2 = k), and because it keeps the map smooth at
    the origin.
    """

    def __init__(self, n_rbf: int = 16, width: float = 1.5) -> None:
        super().__init__()
        centres = torch.linspace(0.0, 1.0, n_rbf)
        self.register_buffer("centres", centres)
        self.gamma = float(width * n_rbf) ** 2
        self.n_rbf = int(n_rbf)

    @property
    def out_dim(self) -> int:
        return self.n_rbf + 1

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        d = u[..., None] - self.centres
        return torch.cat([torch.exp(-self.gamma * d * d), u[..., None]], dim=-1)


def _mlp(in_dim: int, hidden: int, out_dim: int, layers: int) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(max(layers - 1, 0)):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


# ---------------------------------------------------------------------------
# Feature maps  phi_theta(t, z) in C^m
# ---------------------------------------------------------------------------


class IsotropicFeatureNet(nn.Module):
    """Rotation-equivariant features: phi_{k,l}(t, z) = a_{k,l}(t, |z|^2) e^{i k theta}.

    The resulting kernel

        k(x, y) = sum_{k,l} a_{k,l}(|x|) a_{k,l}(|y|) e^{i k (theta_x - theta_y)}

    is Hermitian and depends only on (|x|, |y|, theta_x - theta_y): exactly the
    symmetry of an isotropic process, and exactly the form of the Ginibre
    Janossy kernel, whose own features are varphi_k(z) = rho_k(|z|) e^{i k theta}.
    One channel per angular mode (``channels=1``) with the right radial
    profiles reproduces it outright.

    ``angular_modes`` is the number of modes k = 0 .. angular_modes; a Ginibre
    of N points needs k up to roughly N + 6 sqrt(N) for an exact fit, so treat
    this as the main capacity knob.
    """

    def __init__(
        self,
        disk_radius: float,
        angular_modes: int = 32,
        channels: int = 4,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_rbf: int = 16,
        time_frequencies: int = 8,
        include_negative_modes: bool = False,
    ) -> None:
        super().__init__()
        self.R = float(disk_radius)
        self.channels = int(channels)
        modes = list(range(int(angular_modes) + 1))
        if include_negative_modes:
            modes += [-k for k in range(1, int(angular_modes) + 1)]
        self.register_buffer("modes", torch.tensor(modes, dtype=torch.float32))
        self.n_modes = len(modes)

        self.radial = _RadialEncoding(n_rbf=n_rbf)
        self.time = TimeEncoding(n_frequencies=time_frequencies)
        self.net = _mlp(
            self.radial.out_dim + self.time.out_dim,
            hidden_dim,
            self.n_modes * self.channels,
            n_layers,
        )

    @property
    def n_features(self) -> int:
        return self.n_modes * self.channels

    def forward(self, t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        """t: (B,)  pts: (B, n, 2) real (x, y)  ->  (B, n, m) complex."""
        x, y = pts[..., 0], pts[..., 1]
        r2 = x * x + y * y
        theta = torch.atan2(y, x)
        u = (r2 / (self.R ** 2)).clamp(0.0, 4.0)

        feats = torch.cat(
            [self.radial(u), self.time(t)[:, None, :].expand(-1, pts.shape[1], -1)],
            dim=-1,
        )
        amps = self.net(feats)                                    # (B, n, n_modes*C)
        amps = amps.reshape(*amps.shape[:-1], self.n_modes, self.channels)

        phase = theta[..., None] * self.modes                     # (B, n, n_modes)
        rot = torch.polar(torch.ones_like(phase), phase)          # e^{i k theta}
        phi = amps.to(rot.dtype) * rot[..., None]                 # (B, n, n_modes, C)
        return phi.reshape(*phi.shape[:-2], self.n_features)


class GenericFeatureNet(nn.Module):
    """Features from raw coordinates -- no symmetry assumed.

    Use when the process is not isotropic. Strictly more general than
    :class:`IsotropicFeatureNet` and strictly harder to fit.
    """

    def __init__(
        self,
        disk_radius: float,
        n_features: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_fourier: int = 8,
        time_frequencies: int = 8,
    ) -> None:
        super().__init__()
        self.R = float(disk_radius)
        self._n_features = int(n_features)
        self.time = TimeEncoding(n_frequencies=time_frequencies)
        freqs = torch.exp(torch.linspace(0.0, math.log(16.0), n_fourier))
        self.register_buffer("freqs", freqs)
        in_dim = 3 + 4 * n_fourier + self.time.out_dim
        self.net = _mlp(in_dim, hidden_dim, 2 * self._n_features, n_layers)

    @property
    def n_features(self) -> int:
        return self._n_features

    def forward(self, t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        xy = pts / self.R
        r2 = (xy * xy).sum(-1, keepdim=True)
        ang = xy[..., None] * self.freqs                            # (B, n, 2, F)
        ang = ang.reshape(*xy.shape[:-1], -1)
        feats = torch.cat(
            [
                xy,
                r2,
                torch.sin(ang),
                torch.cos(ang),
                self.time(t)[:, None, :].expand(-1, pts.shape[1], -1),
            ],
            dim=-1,
        )
        out = self.net(feats)
        re, im = out[..., : self._n_features], out[..., self._n_features :]
        return torch.complex(re, im)


class GinibreAnalyticFeatures(nn.Module):
    """The exact Ginibre features, phi_k(t, z) = sqrt(mu_k(t)) varphi_k(z).

    Not learned. Its purpose is to pin down that the hypothesis class of
    :class:`KernelEnergyScore` *contains the truth*: driving the energy head
    with these features must reproduce :class:`~rtt_tpp.noising.oracle.GinibreOracle`
    to machine precision. Also usable as a warm start or as a fixed component
    to be corrected by a learned block.
    """

    def __init__(self, gd) -> None:
        super().__init__()
        self.gd = gd
        self._n_features = int(gd.K)

    @property
    def n_features(self) -> int:
        return self._n_features

    def forward(self, t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        device = pts.device
        z = (pts[..., 0] + 1j * pts[..., 1]).detach().cpu().numpy().astype(np.complex128)
        t_np = t.detach().cpu().numpy().astype(float)

        out = np.zeros(z.shape + (self._n_features,), dtype=np.complex128)
        for b in range(z.shape[0]):
            mu = self.gd.janossy_eigenvalues(float(t_np[b]))
            H = self.gd.feature_matrix(z[b])
            out[b] = H * np.sqrt(np.maximum(mu, 0.0))[None, :]
        return torch.from_numpy(out).to(device=device, dtype=torch.complex128)


# ---------------------------------------------------------------------------
# The energy head
# ---------------------------------------------------------------------------


class KernelEnergyScore(nn.Module):
    """H_theta(t, eta) = -log det(k_theta(t, eta) + D_{t,eta}), and its differences.

    Parameters
    ----------
    feature_net
        Any module with ``n_features`` and ``forward(t, pts) -> (B, n, m)``
        complex.
    sigma
        Reference Poisson intensity; D = diag((1 - e^{-t}) sigma(y)). Known,
        not learned -- keeping it fixed is what makes the model identified.
    disk_radius
        Window radius; sigma(z) = 0 outside D(0, R), so points outside would
        make D singular. Queries outside the disk get f^* from the kernel but a
        zero Poisson part, exactly as in the oracle.
    solve_dtype
        The m x m algebra runs in this dtype (complex128 by default). Rate
        ratios are determinant ratios; the extra precision costs nothing at
        m ~ 100 and removes a whole class of silent failures.
    """

    def __init__(
        self,
        feature_net: nn.Module,
        sigma: float,
        disk_radius: float,
        solve_dtype: torch.dtype = torch.complex128,
        jitter: float = 0.0,
        eps: float = 1.0e-12,
    ) -> None:
        super().__init__()
        self.feature_net = feature_net
        self.sigma = float(sigma)
        self.R = float(disk_radius)
        self.solve_dtype = solve_dtype
        self.jitter = float(jitter)
        self.eps = float(eps)

    # -- known Poisson part ------------------------------------------------

    def poisson_weight(self, t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        """c(t, z) = (1 - e^{-t}) sigma(z),  (B, n)."""
        inside = (pts * pts).sum(-1) <= self.R ** 2
        c = (1.0 - torch.exp(-t))[:, None] * self.sigma
        return torch.where(inside, c.expand_as(inside.float()), torch.zeros_like(inside.float()))

    # -- resolvent ---------------------------------------------------------

    def resolvent(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cholesky factor L of I_m + Phi^* D^{-1} Phi, and log det M.

        ``context``: (B, n, 2); ``context_mask``: (B, n) bool, True = present.
        Padded rows contribute nothing, so a batch may mix configuration sizes.
        """
        B = context.shape[0]
        m = self.feature_net.n_features

        phi = self.feature_net(t, context).to(self.solve_dtype)        # (B, n, m)
        c = self.poisson_weight(t, context).clamp_min(self.eps)        # (B, n)
        mask = context_mask.to(phi.real.dtype)

        # rows of Phi scaled by 1/sqrt(c_y); dead rows zeroed
        scale = (mask / torch.sqrt(c)).to(self.solve_dtype)
        phi_w = phi * scale[..., None]

        W = phi_w.conj().transpose(-2, -1) @ phi_w                     # (B, m, m)
        eye = torch.eye(m, dtype=self.solve_dtype, device=context.device)
        A = eye * (1.0 + self.jitter) + W
        A = 0.5 * (A + A.conj().transpose(-2, -1))                     # exact Hermitian

        L = torch.linalg.cholesky(A)

        log_det_I_W = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).real).sum(-1)
        log_det_D = (mask * torch.log(c)).sum(-1)
        log_det_M = log_det_D.to(log_det_I_W.dtype) + log_det_I_W
        assert L.shape[0] == B
        return L, log_det_M

    # -- the single quadratic form both branches use -----------------------

    def _q(self, L: torch.Tensor, phi_q: torch.Tensor) -> torch.Tensor:
        """q(z) = phi(z) (I + W)^{-1} phi(z)^*  = || L^{-1} phi(z)^* ||^2.

        Non-negative and free of cancellation by construction.
        """
        rhs = phi_q.conj().transpose(-2, -1)                           # (B, m, nq)
        sol = torch.linalg.solve_triangular(L, rhs, upper=False)
        return (sol.abs() ** 2).sum(-2)                                # (B, nq)

    # -- public API --------------------------------------------------------

    def kernel_diagonal(self, t: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """k_theta(x, x) -- the structural upper bound on f^*."""
        phi = self.feature_net(t, queries).to(self.solve_dtype)
        return (phi.abs() ** 2).sum(-1)

    def f_star(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        queries: torch.Tensor,
        L: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """f^*(t, x, eta) for query points x not in eta. (B, nq), > 0."""
        if L is None:
            L, _ = self.resolvent(t, context, context_mask)
        phi_q = self.feature_net(t, queries).to(self.solve_dtype)
        return self._q(L, phi_q)

    def f_star_reduced(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        L: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """f^*(t, z, eta \\ {z}) for every z in eta, from the same factorisation.

        Uses (M^{-1})_{zz} = (1/c_z)(1 - q(z)/c_z); positive definiteness of
        M^{-1} guarantees q(z) < c_z, so the denominator is positive on the
        nose -- it is clamped only against rounding.
        """
        if L is None:
            L, _ = self.resolvent(t, context, context_mask)
        phi = self.feature_net(t, context).to(self.solve_dtype)
        q = self._q(L, phi)                                            # (B, n)
        c = self.poisson_weight(t, context).clamp_min(self.eps).to(q.dtype)
        denom = (c - q).clamp_min(self.eps)
        return c * q / denom

    def papangelou(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        queries: torch.Tensor,
        L: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """c_t(x, eta) = (1 - e^{-t}) sigma(x) + f^*(t, x, eta) -- the birth rate."""
        f = self.f_star(t, context, context_mask, queries, L=L)
        return self.poisson_weight(t, queries).to(f.dtype) + f

    def energy(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """H_theta(t, eta) = -log det M. log c_t(x,eta) = H(eta) - H(eta u x)."""
        _, log_det_M = self.resolvent(t, context, context_mask)
        return -log_det_M

    def log_papangelou_from_energy(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """log c_t(x, eta) computed the slow way, as an energy difference.

        Identical to ``log(papangelou(...))`` up to rounding; kept because it is
        the definition, and because a test that the two agree is a test that the
        Woodbury shortcut is the energy difference it claims to be.

        ``query``: (B, 2), one query per batch element.
        """
        aug = torch.cat([context, query[:, None, :]], dim=1)
        aug_mask = torch.cat(
            [context_mask, torch.ones_like(context_mask[:, :1])], dim=1
        )
        return self.energy(t, context, context_mask) - self.energy(t, aug, aug_mask)


# ---------------------------------------------------------------------------
# Sampler adapter
# ---------------------------------------------------------------------------


class KernelEnergyScoreFn:
    """Exposes :class:`KernelEnergyScore` through the sampler's ScoreFn protocol.

    Same grouping trick as
    :class:`~rtt_tpp.noising.oracle.OracleScoreFn`: queries are bucketed by the
    configuration ``omega = context u {x}`` (births keep ``omega = context``,
    deaths recover it), so one thinning step costs a single m x m Cholesky
    rather than one per query -- and the birth and death answers are guaranteed
    mutually consistent because they come from the same factorisation.
    """

    def __init__(
        self,
        model: KernelEnergyScore,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.eval().to(device)
        self.device = torch.device(device)
        # Feed points at the model's own precision. Down-casting to float32 in
        # front of a double model costs ~1e-7 in the coordinates, which the
        # death branch amplifies through the c/(c - q) cancellation -- enough
        # to make the birth and death paths visibly disagree on a quantity
        # they compute exactly.
        self.dtype = next(
            (p.dtype for p in self.model.parameters() if p.is_floating_point()),
            torch.float64,
        )

    # -- helpers -----------------------------------------------------------

    def _to_tensor(self, pts: np.ndarray) -> torch.Tensor:
        arr = np.asarray(pts, dtype=np.complex128)
        return torch.tensor(
            np.stack([arr.real, arr.imag], axis=-1), dtype=self.dtype, device=self.device
        )

    def _eval_group(
        self,
        omega: np.ndarray,
        t: float,
        birth_pts: np.ndarray,
        want_death: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        t_t = torch.tensor([float(t)], dtype=self.dtype, device=self.device)
        ctx = self._to_tensor(omega)[None, ...]
        mask = torch.ones(ctx.shape[:2], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            L, _ = self.model.resolvent(t_t, ctx, mask)
            births = np.zeros(0)
            if len(birth_pts):
                q = self._to_tensor(birth_pts)[None, ...]
                births = self.model.f_star(t_t, ctx, mask, q, L=L)[0].cpu().numpy()
            deaths = np.zeros(0)
            if want_death and omega.size:
                deaths = self.model.f_star_reduced(t_t, ctx, mask, L=L)[0].cpu().numpy()
        return np.real(births), np.real(deaths)

    # -- ScoreFn protocol --------------------------------------------------

    def __call__(self, gd, eta: np.ndarray, x: complex, t: float, is_death: bool = False) -> float:
        del gd, is_death   # the context handed in is already the reduced one
        births, _ = self._eval_group(np.asarray(eta), t, np.array([x]), want_death=False)
        return float(max(births[0], 0.0))

    def batch_scores(
        self,
        gd,
        queries: Sequence[tuple[np.ndarray, complex, float, bool]],
    ) -> np.ndarray:
        del gd
        out = np.zeros(len(queries), dtype=np.float64)
        if not len(queries):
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
            omega, t = omegas[key], key[1]
            births = [i for i in idxs if not queries[i][3]]
            deaths = [i for i in idxs if queries[i][3]]
            birth_pts = np.array(
                [np.complex128(queries[i][1]) for i in births], dtype=np.complex128
            )
            b_vals, d_vals = self._eval_group(omega, t, birth_pts, want_death=bool(deaths))
            if births:
                out[np.asarray(births)] = b_vals
            for i in deaths:
                j = int(np.argmin(np.abs(omega - np.complex128(queries[i][1]))))
                out[i] = d_vals[j]

        return np.maximum(out, 0.0)


def _config_key(omega: np.ndarray) -> bytes:
    if omega.size == 0:
        return b""
    arr = np.ascontiguousarray(omega, dtype=np.complex128)
    order = np.lexsort((arr.imag, arr.real))
    return arr[order].tobytes()


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def build_kernel_energy_model(
    disk_radius: float,
    sigma: float,
    feature_net: str = "isotropic",
    angular_modes: int = 48,
    channels: int = 4,
    hidden_dim: int = 128,
    n_layers: int = 3,
    n_rbf: int = 24,
    time_frequencies: int = 8,
) -> KernelEnergyScore:
    """Construct the energy model from plain hyper-parameters.

    Kept separate from checkpoint loading so the training script and the
    diagnostic script build byte-identical architectures from the same
    arguments; a silent architecture mismatch between the two would show up as
    a mysteriously bad score rather than as an error.
    """
    if feature_net == "isotropic":
        net: nn.Module = IsotropicFeatureNet(
            disk_radius=disk_radius,
            angular_modes=angular_modes,
            channels=channels,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_rbf=n_rbf,
            time_frequencies=time_frequencies,
        )
    elif feature_net == "generic":
        net = GenericFeatureNet(
            disk_radius=disk_radius,
            n_features=angular_modes * channels,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            time_frequencies=time_frequencies,
        )
    else:
        raise ValueError(f"unknown feature_net {feature_net!r}")
    return KernelEnergyScore(net, sigma=sigma, disk_radius=disk_radius)


def load_energy_score_fn(
    checkpoint_path,
    disk_radius: float,
    sigma: float,
    device: str = "cpu",
    **model_kwargs,
) -> "KernelEnergyScoreFn":
    """Load a trained energy model and wrap it for the backward sampler."""
    model = build_kernel_energy_model(disk_radius=disk_radius, sigma=sigma, **model_kwargs)
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    state = ckpt.get("state_dict", ckpt)
    inner = {k.replace("model.", "", 1): v for k, v in state.items() if k.startswith("model.")}
    model.load_state_dict(inner if inner else state, strict=False)
    return KernelEnergyScoreFn(model, device=device)
