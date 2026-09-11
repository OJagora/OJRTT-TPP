"""Learning the Papangelou intensity by classification -- no kernel required.

What this is for
----------------
:class:`~rtt_tpp.training.janossy_regression_module.JanossyRegressionModule`
regresses f^* against a target that is only available for the Ginibre model:
``target_mode="exact"`` calls the oracle, and ``target_mode="mc"`` draws
I ~ pi_{eta,t} from the L-ensemble of the *Ginibre* Janossy kernel and returns
a Schur ratio of that same kernel.  Both need the true kernel in closed form,
so neither can be run on a process for which the kernel is unknown -- which is
every process the pipeline is supposed to be *for*.

This module removes that dependency.  It needs configurations and nothing else.

The identity it rests on
------------------------
For a point process with law P on a window D, the reduced Campbell measure

    C^!(B x F) = E[ sum_{x in Phi} 1_B(x) 1_F(Phi \\ {x}) ]

is absolutely continuous with respect to lambda x P exactly when a Papangelou
conditional intensity exists, and then c = dC^!/d(lambda x P) (Papangelou 1974;
Matthes-Warmuth-Mecke 1979; Nguyen-Zessin 1979).  A density ratio between two
measures we can sample from is a classification problem:

    positives  (x, omega \\ {x}),  x in omega ~ P            ~ C^!
    negatives  (y, omega),         y ~ Poisson(rho), omega ~ P   ~ rho lambda x P

The Bayes-optimal posterior is p*(x, omega) = c / (c + rho), i.e.

    logit p*(x, omega) = log c(x, omega) - log rho.

So a network emitting ``log c`` trained with binary cross-entropy **and the
fixed offset -log rho** recovers c.  This is the logistic composite likelihood
of Baddeley, Coeurjolly, Rubak & Waagepetersen (2014), for which consistency
and asymptotic normality are known in the parametric case; as rho -> infinity
it degenerates to the Poisson pseudolikelihood of Besag / Jensen-Moller.

Three details that are easy to get wrong, and are pinned by tests
-----------------------------------------------------------------
1. **The point must be removed from the positive's context.**  Presenting
   (x, omega) with x in omega discriminates the *non-reduced* Campbell measure
   from lambda x P; those are mutually singular (P(x in Phi) = 0 for fixed x),
   the classifier scores 100% with the rule "is the query already in the set",
   and learns nothing.
2. **The offset is mandatory.**  Dropping -log rho, or balancing the classes,
   multiplies c_hat by an arbitrary constant.  In the near-Poisson regime that
   constant *is* the whole answer.
3. **Use every point of each configuration as a positive.**  Taking one point
   uniformly at random re-weights the induced measure by 1 / N(omega): GNZ with
   h(x,omega)/(N(omega)+1) shows the classifier then converges to
   c(x,omega)/(N(omega)+1), not c.

Applying it at every diffusion time
-----------------------------------
The backward birth rate of the Glauber diffusion *is* the Papangelou intensity
of q_t (this is the observation the GNZ diagnostics in
:mod:`rtt_tpp.evaluation.gnz` already exploit), and q_t is free to sample:
thin the data by e^{-t} and superpose a Poisson of intensity (1-e^{-t}) sigma.
So run the construction above with P = q_t and a t drawn per configuration, and
the learned field is the backward birth rate at every t:

    b_t(x, eta) = c_t(x, eta),   f^*(t, x, eta) = c_t(x, eta) - (1-e^{-t}) sigma(x).

``static=True`` skips the noising and learns the Papangelou intensity of the
data process itself -- the sanity ladder (Poisson, Strauss) lives there.

Known limitation: edge effects.  c(x, omega) for x near the boundary depends on
points outside D, which are not simulated.  Training on all x in D therefore
estimates a version of c conditioned on "nothing outside D".  For the disk
window used here that bias is confined to a band of width r_max around |x| = R;
``erosion`` restricts the training queries (positives and negatives alike) to
the eroded window, which removes it at the cost of the outer band.

References
----------
A. Baddeley, J.-F. Coeurjolly, E. Rubak, R. Waagepetersen (2014). Logistic
    regression for spatial Gibbs point processes. Biometrika 101(2), 377-392.
M. Gutmann, A. Hyvarinen (2012). Noise-contrastive estimation. JMLR 13, 307-361.
F. Papangelou (1974). The conditional intensity of general point processes.
    Z. Wahrsch. verw. Gebiete 28, 207-226.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from rtt_tpp.evaluation.gnz import PapangelouField, forward_noise_config

__all__ = [
    "LogisticPairs",
    "resolve_device",
    "calibrate_level",
    "build_pairs",
    "pairs_to_tensors",
    "logistic_loss",
    "fit_logistic",
    "LearnedPapangelou",
]


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------


@dataclass
class LogisticPairs:
    """A training batch: contexts, queries, labels and times, in numpy."""

    contexts: list = field(default_factory=list)   # list of complex arrays
    queries: list = field(default_factory=list)    # list of complex scalars
    labels: list = field(default_factory=list)     # 1.0 positive, 0.0 negative
    times: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.queries)

    def extend(self, other: "LogisticPairs") -> None:
        self.contexts += other.contexts
        self.queries += other.queries
        self.labels += other.labels
        self.times += other.times


def resolve_device(device: str = "auto") -> torch.device:
    """Turn a device string into a torch device, with ``"auto"`` picking the best.

    A word of warning about GPUs here.  The per-step work is a two-layer MLP over a
    few hundred pairs, while the *pair construction* is numpy on the CPU; the
    accelerator therefore spends its time waiting for host-side work and for one
    transfer per step, and on this workload "mps" or "cuda" is typically no faster
    than "cpu", sometimes slower.  It pays off only once ``configs_per_step`` (or
    the configuration size) is large enough that the matmuls dominate -- raise the
    batch before reaching for the GPU, not after.
    """
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _uniform_disk(n: int, R: float, rng: np.random.Generator) -> np.ndarray:
    rad = R * np.sqrt(rng.random(n))
    ang = 2.0 * np.pi * rng.random(n)
    return (rad * np.exp(1j * ang)).astype(np.complex128)


def build_pairs(
    omega: np.ndarray,
    t: float,
    R: float,
    rho: float,
    rng: np.random.Generator,
    erosion: float = 0.0,
) -> LogisticPairs:
    """Positives and negatives from one configuration.

    ``omega`` is already at the right time: q_t for the diffusion case, the raw
    data configuration in the static case.  Queries are restricted to the eroded
    window D(0, R - erosion) on both sides, so the two classes stay comparable;
    the *contexts* always keep every point of omega, including those in the
    outer band, because they are what x interacts with.
    """
    omega = np.asarray(omega, dtype=np.complex128)
    R_q = float(R) - float(erosion)
    if R_q <= 0.0:
        raise ValueError(f"erosion {erosion:g} exceeds the window radius {R:g}")

    out = LogisticPairs()

    # positives: every point, with itself removed from the context
    keep = np.abs(omega) <= R_q
    for j in np.flatnonzero(keep):
        out.contexts.append(np.delete(omega, j))
        out.queries.append(complex(omega[j]))
        out.labels.append(1.0)
        out.times.append(float(t))

    # negatives: a dummy Poisson of rate rho on the eroded window, full context
    n_dummy = int(rng.poisson(float(rho) * math.pi * R_q ** 2))
    for y in _uniform_disk(n_dummy, R_q, rng):
        out.contexts.append(omega)
        out.queries.append(complex(y))
        out.labels.append(0.0)
        out.times.append(float(t))

    return out


def pairs_to_tensors(
    pairs: LogisticPairs, device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(t, context, mask, query, label) with contexts right-padded."""
    B = len(pairs)
    n_max = max(1, max((c.size for c in pairs.contexts), default=1))

    context = torch.zeros(B, n_max, 2, device=device, dtype=dtype)
    mask = torch.zeros(B, n_max, device=device, dtype=torch.bool)
    query = torch.zeros(B, 2, device=device, dtype=dtype)

    for i, (ctx, x) in enumerate(zip(pairs.contexts, pairs.queries)):
        n = int(ctx.size)
        if n:
            context[i, :n, 0] = torch.as_tensor(ctx.real, dtype=dtype, device=device)
            context[i, :n, 1] = torch.as_tensor(ctx.imag, dtype=dtype, device=device)
            mask[i, :n] = True
        query[i, 0] = float(x.real)
        query[i, 1] = float(x.imag)

    t = torch.as_tensor(pairs.times, dtype=dtype, device=device)
    label = torch.as_tensor(pairs.labels, dtype=dtype, device=device)
    return t, context, mask, query, label


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def logistic_loss(
    log_c: torch.Tensor,
    label: torch.Tensor,
    rho: float,
    normaliser: Optional[float] = None,
) -> torch.Tensor:
    """Binary cross-entropy on logit = log c - log rho.

    The offset is not cosmetic: it is what fixes the scale of c.  Without it the
    minimiser is c / (arbitrary constant), and no amount of data recovers the
    constant.

    ``normaliser`` divides the *sum* of the per-pair losses.  Pass the number of
    configurations in the batch, not ``None``: a batch drawn from configurations
    contributes a random number of pairs, correlated with the configurations
    themselves (a configuration with more points contributes more positives), so
    dividing by that random count re-weights each configuration by 1/N(omega) --
    a soft version of the "pick one point per configuration" mistake, which
    converges to c/(N+1) rather than c.  Dividing by a count fixed in advance
    keeps the objective an unbiased estimate of the population one.  ``None``
    reproduces the plain mean.
    """
    logit = log_c - math.log(float(rho))
    total = torch.nn.functional.binary_cross_entropy_with_logits(
        logit, label, reduction="sum"
    )
    denom = float(normaliser) if normaliser is not None else float(label.numel())
    return total / max(denom, 1.0)


# ---------------------------------------------------------------------------
# Level calibration
# ---------------------------------------------------------------------------


def calibrate_level(
    model: torch.nn.Module,
    configs: Sequence[np.ndarray],
    R: float,
    rho: float,
    *,
    static: bool = True,
    sigma: float = 0.0,
    t_min: float = 1.0e-2,
    t_max: float = 5.0,
    n_configs: int = 200,
    erosion: float = 0.0,
    device: str = "cpu",
    rng: Optional[np.random.Generator] = None,
    n_newton: int = 12,
) -> float:
    """Solve the same objective for one scalar: an additive constant on log c.

    Why this is worth doing separately.  The direction the stochastic gradient
    handles worst is the overall *level* of log c -- it is a single number
    informed by every pair, so its gradient is a sum of many small terms and
    Adam random-walks around the optimum with an amplitude of order the step
    size.  In the near-Poisson regime that level is the entire answer.  Profiling
    the objective over that one direction is a 1-D convex problem: Newton solves
    it to machine precision in a dozen iterations, on the same loss, with no
    extra assumption.  The shape of c comes from the network, the level from
    here.

    The offset is folded into ``model.log_beta_bias`` and also returned.  The
    configurations passed in should be held out from training if you intend to
    quote the calibrated model as an out-of-sample fit.
    """
    if rng is None:
        rng = np.random.default_rng()
    if not hasattr(model, "log_beta_bias"):
        raise AttributeError(
            "calibrate_level needs a scalar level parameter named log_beta_bias"
        )
    dev = resolve_device(device)
    model.to(dev).eval()

    batch = LogisticPairs()
    n_cfg = len(configs)
    for _ in range(int(n_configs)):
        omega0 = np.asarray(configs[int(rng.integers(n_cfg))], dtype=np.complex128)
        if static:
            t, omega = 0.0, omega0
        else:
            t = float(np.exp(rng.uniform(math.log(t_min), math.log(t_max))))
            omega = forward_noise_config(omega0, t, sigma, R, rng)
        batch.extend(build_pairs(omega, t, R, rho, rng, erosion=erosion))

    t_b, ctx, mask, query, label = pairs_to_tensors(batch, dev)
    with torch.no_grad():
        logit = model(t_b, ctx, mask, query) - math.log(float(rho))

    # The Newton solve runs in float64 on the CPU whatever ``device`` is: it is a
    # handful of scalar reductions, and Apple's MPS backend has no float64 at all.
    a = torch.zeros((), dtype=torch.float64)
    logit = logit.to("cpu", torch.float64)
    label = label.to("cpu", torch.float64)
    for _ in range(int(n_newton)):
        p_hat = torch.sigmoid(logit + a)
        grad = (p_hat - label).sum()
        hess = (p_hat * (1.0 - p_hat)).sum().clamp_min(1.0e-12)
        step = grad / hess
        a = a - step
        if torch.abs(step) < 1.0e-12:
            break

    with torch.no_grad():
        model.log_beta_bias.add_(float(a))
    return float(a)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def fit_logistic(
    model: torch.nn.Module,
    configs: Sequence[np.ndarray],
    R: float,
    rho: float,
    *,
    static: bool = True,
    sigma: float = 0.0,
    t_min: float = 1.0e-2,
    t_max: float = 5.0,
    n_steps: int = 2000,
    configs_per_step: int = 8,
    lr: float = 3.0e-3,
    lr_final_frac: float = 0.02,
    polyak_frac: float = 0.5,
    weight_decay: float = 0.0,
    erosion: float = 0.0,
    device: str = "cpu",
    rng: Optional[np.random.Generator] = None,
    log_every: int = 0,
    log_fn: Callable[[str], None] = print,
) -> dict:
    """Fit ``model`` (emitting log c) by the offset logistic objective.

    Two things make the *level* of c come out right, which in the near-Poisson
    regime is the entire answer.  The learning rate is cosine-annealed to
    ``lr_final_frac * lr``, and the returned weights are the plain average of the
    iterates over the last ``polyak_frac`` of training (Polyak-Ruppert; set to 0
    to disable and keep the final iterate).  Near the
    optimum the stochastic gradient is pure noise and Adam random-walks with an
    amplitude of order the step size -- on a Poisson target that walk was
    several percent in c, an order of magnitude above the statistical error of
    the estimator itself.  Averaging removes it; annealing alone does not, it
    just freezes the walk wherever it happened to be.  This is not
    decoration: at constant step size the iterate keeps wandering around the
    optimum with an amplitude set by the gradient noise, and in the near-Poisson
    regime -- where the whole answer is the *level* of c -- that wandering is
    several times the statistical error of the estimator itself.

    ``static=True``  : learn c of the data process; t is held at 0.
    ``static=False`` : learn c_t of q_t for t ~ log-uniform on [t_min, t_max],
                       with q_t realised by :func:`forward_noise_config`.  A
                       log-uniform t spends its samples where the backward
                       process does its delicate work, rather than uniformly
                       over a range whose top half is nearly Poisson.

    Returns a history dict; the model is modified in place.
    """
    if rng is None:
        rng = np.random.default_rng()
    dev = resolve_device(device)
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(int(n_steps), 1), eta_min=float(lr) * float(lr_final_frac)
    )

    # Polyak-Ruppert averaging over the tail of the run.  Averaging from step 0
    # would drag the estimate back towards the initialisation, which is exactly
    # what an EMA started at the initial weights does.
    avg_from = (
        int(n_steps) - max(1, int(float(polyak_frac) * int(n_steps)))
        if float(polyak_frac) > 0.0
        else None
    )
    avg: dict = {}
    n_avg = 0

    history = {"step": [], "loss": []}
    n_cfg = len(configs)

    for step in range(int(n_steps)):
        batch = LogisticPairs()
        for _ in range(int(configs_per_step)):
            omega0 = np.asarray(configs[int(rng.integers(n_cfg))], dtype=np.complex128)
            if static:
                t = 0.0
                omega = omega0
            else:
                log_t = rng.uniform(math.log(t_min), math.log(t_max))
                t = float(np.exp(log_t))
                omega = forward_noise_config(omega0, t, sigma, R, rng)
            batch.extend(build_pairs(omega, t, R, rho, rng, erosion=erosion))

        if len(batch) == 0:
            continue

        t_b, ctx, mask, query, label = pairs_to_tensors(batch, dev)
        log_c = model(t_b, ctx, mask, query)
        loss = logistic_loss(log_c, label, rho, normaliser=float(configs_per_step))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if avg_from is not None and step >= avg_from:
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if not v.is_floating_point():
                        avg[k] = v.detach().cpu().clone()
                    elif k not in avg:
                        avg[k] = v.detach().to("cpu", torch.float64)
                    else:
                        avg[k] += v.detach().to("cpu", torch.float64)
            n_avg += 1

        history["step"].append(step)
        history["loss"].append(float(loss.detach()))
        if log_every and (step % log_every == 0 or step == int(n_steps) - 1):
            log_fn(f"  step {step:>6d}  loss {float(loss.detach()):.5f}")

    if n_avg > 1:
        state = model.state_dict()
        model.load_state_dict(
            {
                k: (v / n_avg).to(state[k].dtype) if v.is_floating_point() else v
                for k, v in avg.items()
            }
        )
    model.eval()
    return history


# ---------------------------------------------------------------------------
# Adapter into the GNZ machinery
# ---------------------------------------------------------------------------


class LearnedPapangelou(PapangelouField):
    """The trained model wrapped as a :class:`PapangelouField`.

    Both branches call the *same* function -- the death branch simply hands over
    the context with the point removed -- so the coherence between births and
    deaths is a property of the parametrisation, not something the training had
    to enforce.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_log_c: float = 30.0,
    ) -> None:
        self.model = model
        self.device = resolve_device(device)
        self.dtype = dtype
        self.max_log_c = float(max_log_c)
        self.model.to(self.device).eval()

    def _eval(
        self, contexts: list, queries: np.ndarray, t: float
    ) -> np.ndarray:
        pairs = LogisticPairs(
            contexts=list(contexts),
            queries=[complex(q) for q in queries],
            labels=[0.0] * len(queries),
            times=[float(t)] * len(queries),
        )
        t_b, ctx, mask, query, _ = pairs_to_tensors(pairs, self.device, self.dtype)
        with torch.no_grad():
            log_c = self.model(t_b, ctx, mask, query).clamp(-self.max_log_c, self.max_log_c)
        return torch.exp(log_c).cpu().numpy().astype(float)

    def full(self, omega: np.ndarray, t: float, queries: np.ndarray) -> np.ndarray:
        queries = np.atleast_1d(np.asarray(queries, dtype=np.complex128))
        omega = np.asarray(omega, dtype=np.complex128)
        return self._eval([omega] * queries.size, queries, t)

    def reduced(self, omega: np.ndarray, t: float) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        if omega.size == 0:
            return np.zeros(0)
        contexts = [np.delete(omega, j) for j in range(omega.size)]
        return self._eval(contexts, omega, t)
