"""A pairwise-interaction energy for the Papangelou intensity.

    log c_theta(t, x, eta) = log beta_theta(t, |x|) + sum_{y in eta} phi_theta(t, |x - y|)

This is the minimal architecture that is *correct by construction* rather than
by training, and it is deliberately not a message-passing network:

* **Cocycle and heredity hold identically.** log c is an energy difference
  H(eta) - H(eta u {x}) of the pair energy H(eta) = -sum_{i<j} phi(|z_i - z_j|)
  - sum_i log beta(z_i), so the Georgii / Nguyen-Zessin characterisation of a
  Gibbs field is satisfied for every value of theta.  A network emitting
  log c directly satisfies it for no value of theta, and nothing then ties the
  birth branch to the death branch.
* **Permutation invariance and variable |eta|** come from the sum.
* **Interpretability.** For a pairwise process phi_theta *is* the interaction
  potential, on the same axes as the truth: for Strauss(beta, gamma, R) the
  target is the step -log gamma * 1{r <= R}, and the fitted curve can be
  plotted over it.  Nothing about a GNN's weights can be read that way.

The class is nonparametric in the physically meaningful direction (the shape of
phi in r) and parametric in the direction where extra freedom only adds
variance.  It is exact for pairwise-interaction models (Strauss, hard core,
piecewise-constant potentials) and an approximation for anything with genuine
higher-order interaction -- including the Ginibre case, whose energy
-log det(Jan_eta + D_eta) is not a sum over pairs.  That is intentional: the
gap between this class and the Ginibre oracle is a *measurable* statement about
how much higher-order structure the determinant carries, and it is measured by
``scripts/logistic_papangelou.py diagnose``.

Time enters both terms because the object being learned is the Papangelou
intensity c_t of q_t at every diffusion time, not a single fixed field; in the
static case (learning c of a Gibbs process directly) t is held at 0 and the
time encoding contributes a constant.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from rtt_tpp.models.kernel_energy import TimeEncoding

__all__ = ["PairPotentialScore", "RadialBasis"]


class RadialBasis(nn.Module):
    """Gaussian RBF expansion of a distance, with a smooth finite cutoff.

    The cutoff is what makes the model a *local* one: phi is identically zero
    beyond ``r_max``, so the Ripley-Kelly Markov property of range r_max holds
    by construction and far-away points cannot contribute spurious gradients.
    Choose r_max larger than the interaction range you expect to find; the
    fitted phi will simply be flat at zero past it.
    """

    def __init__(self, n_rbf: int = 24, r_max: float = 2.0) -> None:
        super().__init__()
        self.r_max = float(r_max)
        centres = torch.linspace(0.0, self.r_max, int(n_rbf))
        self.register_buffer("centres", centres)
        width = self.r_max / max(int(n_rbf) - 1, 1)
        self.gamma = 1.0 / (2.0 * width ** 2)

    @property
    def out_dim(self) -> int:
        return int(self.centres.numel())

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """r: (...,) -> (..., n_rbf), zero outside [0, r_max]."""
        z = torch.exp(-self.gamma * (r[..., None] - self.centres) ** 2)
        # smooth cosine cutoff, C^1 at r_max
        u = (r / self.r_max).clamp(0.0, 1.0)
        cut = 0.5 * (1.0 + torch.cos(math.pi * u))
        return z * cut[..., None]


def _mlp(in_dim: int, hidden: int, n_layers: int, out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(max(int(n_layers), 1)):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class PairPotentialScore(nn.Module):
    """log c_theta(t, x, eta) as a log-activity plus a sum of pair potentials.

    Parameters
    ----------
    disk_radius
        R of the observation window D(0, R).  Only used to normalise |x|.
    r_max
        Cutoff of the pair potential.
    log_beta_init
        Initial value of the constant part of log beta.  Setting it to
        log(expected intensity) puts the model at the Poisson answer at step 0,
        which is the right starting point: the classifier then only has to
        learn the departure from Poisson.
    """

    def __init__(
        self,
        disk_radius: float,
        r_max: float = 2.0,
        n_rbf: int = 24,
        hidden_dim: int = 64,
        n_layers: int = 2,
        time_frequencies: int = 8,
        log_beta_init: float = 0.0,
        radial_beta: bool = True,
    ) -> None:
        super().__init__()
        self.R = float(disk_radius)
        self.radial_beta = bool(radial_beta)
        self.time = TimeEncoding(n_frequencies=int(time_frequencies))
        self.rbf = RadialBasis(n_rbf=n_rbf, r_max=r_max)

        self.phi = _mlp(self.rbf.out_dim + self.time.out_dim, hidden_dim, n_layers, 1)
        beta_in = self.time.out_dim + (2 if self.radial_beta else 0)
        self.log_beta_net = _mlp(beta_in, hidden_dim, n_layers, 1)
        self.log_beta_bias = nn.Parameter(torch.tensor(float(log_beta_init)))

        # Start at the Poisson field: phi = 0 and log beta = log_beta_init.
        nn.init.zeros_(self.phi[-1].weight)
        nn.init.zeros_(self.phi[-1].bias)
        nn.init.zeros_(self.log_beta_net[-1].weight)
        nn.init.zeros_(self.log_beta_net[-1].bias)

    # ------------------------------------------------------------------

    def pair_potential(self, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """phi_theta(t, r) for broadcastable t and r; shape of r is preserved."""
        te = self.time(t)
        if te.dim() < r.dim() + 1:
            te = te.reshape(te.shape[0], *([1] * (r.dim() - 1)), te.shape[-1])
        te = te.expand(*r.shape, te.shape[-1])
        return self.phi(torch.cat([self.rbf(r), te], dim=-1))[..., 0]

    def log_activity(self, t: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """log beta_theta(t, |x|)."""
        feats = [self.time(t)]
        if self.radial_beta:
            rad = query.norm(dim=-1) / self.R
            feats.append(torch.stack([rad, rad * rad], dim=-1))
        return self.log_beta_net(torch.cat(feats, dim=-1))[..., 0] + self.log_beta_bias

    def forward(
        self,
        t: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """log c_theta(t, x, eta).

        t       : (B,)
        context : (B, n, 2)   right-padded
        mask    : (B, n)      True on real points
        query   : (B, 2)
        returns : (B,)
        """
        r = (context - query[:, None, :]).norm(dim=-1)          # (B, n)
        phi = self.pair_potential(t, r)                          # (B, n)
        phi = phi * mask.to(phi.dtype)
        return self.log_activity(t, query) + phi.sum(dim=-1)

    def log_c(self, *args, **kwargs) -> torch.Tensor:
        """Alias for :meth:`forward`, for call sites that read better that way."""
        return self.forward(*args, **kwargs)
