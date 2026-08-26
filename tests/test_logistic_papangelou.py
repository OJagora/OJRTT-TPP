"""The three ways the classification target silently gives the wrong answer.

Each of the first three tests pins one of the failure modes described in
:mod:`rtt_tpp.training.logistic_papangelou`: they are all cases where training
converges happily to something that is not the Papangelou intensity, so nothing
but an explicit test catches them.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtt_tpp.data.datasets.strauss import (  # noqa: E402
    sample_strauss_configs,
    strauss_papangelou,
    strauss_papangelou_reduced,
)
from rtt_tpp.models.pair_potential import PairPotentialScore  # noqa: E402
from rtt_tpp.training.logistic_papangelou import (  # noqa: E402
    LearnedPapangelou,
    build_pairs,
    calibrate_level,
    fit_logistic,
    logistic_loss,
    pairs_to_tensors,
)

R = 4.0


def uniform_disk(n, radius, rng):
    rad = radius * np.sqrt(rng.random(n))
    ang = 2.0 * np.pi * rng.random(n)
    return (rad * np.exp(1j * ang)).astype(np.complex128)


def poisson_configs(n_configs, lam, rng, radius=R):
    return [
        uniform_disk(int(rng.poisson(lam * math.pi * radius ** 2)), radius, rng)
        for _ in range(n_configs)
    ]


# ---------------------------------------------------------------------------
# 1. The positive's context must have the point removed
# ---------------------------------------------------------------------------


def test_positives_are_reduced_and_negatives_are_not():
    """(x, omega) as a positive would be separable by "is x already in the set".

    The reduced and non-reduced Campbell measures differ by exactly this, and
    the non-reduced one is mutually singular with lambda x P -- a classifier
    trained on it reaches 100% accuracy and learns nothing about c.
    """
    rng = np.random.default_rng(0)
    omega = uniform_disk(12, R, rng)
    pairs = build_pairs(omega, 0.0, R, rho=0.3, rng=rng)

    positives = [(c, q) for c, q, l in zip(pairs.contexts, pairs.queries, pairs.labels) if l == 1.0]
    negatives = [(c, q) for c, q, l in zip(pairs.contexts, pairs.queries, pairs.labels) if l == 0.0]

    assert len(positives) == omega.size          # every point, not one per configuration
    for ctx, q in positives:
        assert ctx.size == omega.size - 1
        assert np.min(np.abs(ctx - q)) > 0.0     # the query is not in its own context
    for ctx, _ in negatives:
        assert ctx.size == omega.size            # negatives keep the whole configuration


def test_every_point_is_used_as_a_positive():
    """Sampling one point per configuration converges to c/(N+1), not c."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        omega = uniform_disk(int(rng.integers(1, 20)), R, rng)
        pairs = build_pairs(omega, 0.0, R, rho=0.3, rng=rng)
        assert sum(1 for l in pairs.labels if l == 1.0) == omega.size


# ---------------------------------------------------------------------------
# 2. The -log rho offset sets the scale
# ---------------------------------------------------------------------------


class _ConstantLogC(torch.nn.Module):
    """log c = theta, the exactly-solvable case."""

    def __init__(self, init: float = 0.0) -> None:
        super().__init__()
        self.log_beta_bias = torch.nn.Parameter(torch.tensor(float(init)))

    def forward(self, t, context, mask, query):
        return self.log_beta_bias.expand(query.shape[0])


@pytest.mark.parametrize("rho_factor", [0.5, 1.0, 4.0])
def test_offset_recovers_the_poisson_level_for_any_rho(rho_factor):
    """c_hat must come out at lambda whatever dummy intensity was used.

    This is the sharpest available check of the offset: for a Poisson process
    the two classes are identically distributed (Slivnyak-Mecke), the classifier
    cannot beat chance, and the *only* thing the fit can get right or wrong is
    the level.
    """
    rng = np.random.default_rng(2)
    lam = 0.4
    configs = poisson_configs(300, lam, rng)
    rho = rho_factor * lam

    model = _ConstantLogC(init=0.0)
    offset = calibrate_level(model, configs, R=R, rho=rho, static=True, n_configs=300, rng=rng)
    c_hat = math.exp(float(model.log_beta_bias.detach()))

    # float32 parameter, float64 Newton solve: agreement to ~1e-7 is exact here
    assert offset == pytest.approx(math.log(c_hat), abs=1e-6)
    assert c_hat == pytest.approx(lam, rel=0.08)


def test_dropping_the_offset_biases_the_level_by_log_rho():
    """Without the offset the fitted log c is off by exactly log rho."""
    rng = np.random.default_rng(3)
    lam, rho = 0.4, 1.7
    configs = poisson_configs(200, lam, rng)

    pairs = build_pairs(configs[0], 0.0, R, rho, rng)
    for omega in configs[1:]:
        pairs.extend(build_pairs(omega, 0.0, R, rho, rng))
    _, ctx, mask, query, label = pairs_to_tensors(pairs, torch.device("cpu"))

    def fit_scalar(rho_used: float) -> float:
        theta = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([theta], max_iter=60, tolerance_grad=1e-12)

        def closure():
            opt.zero_grad()
            loss = logistic_loss(
                theta.expand(label.shape[0]), label.to(torch.float64), rho_used
            )
            loss.backward()
            return loss

        opt.step(closure)
        return float(theta.detach())

    with_offset = fit_scalar(rho)
    without_offset = fit_scalar(1.0)          # rho = 1 means no offset at all
    assert with_offset - without_offset == pytest.approx(math.log(rho), abs=1e-3)
    assert math.exp(with_offset) == pytest.approx(lam, rel=0.1)


# ---------------------------------------------------------------------------
# 3. The parametrisation is a Gibbs field by construction
# ---------------------------------------------------------------------------


def test_model_satisfies_the_cocycle_identity():
    """c(x,w) c(y,w u x) = c(y,w) c(x,w u y), for every theta, exactly.

    A network emitting log c directly satisfies this for no theta; it is the
    reason the birth and death branches stay coherent without being tied
    together by the loss.
    """
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    model = PairPotentialScore(disk_radius=R, r_max=2.0)
    # move off the initialisation, where phi = 0 makes the identity trivial
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))

    field = LearnedPapangelou(model)
    omega = uniform_disk(9, R, rng)
    x, y = complex(0.3, -0.4), complex(-0.5, 0.6)

    lhs = field.full(omega, 0.0, np.array([x]))[0] * field.full(
        np.append(omega, x), 0.0, np.array([y])
    )[0]
    rhs = field.full(omega, 0.0, np.array([y]))[0] * field.full(
        np.append(omega, y), 0.0, np.array([x])
    )[0]
    assert lhs == pytest.approx(rhs, rel=1e-5)


def test_reduced_branch_is_the_full_branch_on_a_reduced_context():
    """The death branch is not a second head; it is the same function."""
    torch.manual_seed(1)
    rng = np.random.default_rng(5)
    model = PairPotentialScore(disk_radius=R, r_max=2.0, log_beta_init=-0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.2 * torch.randn_like(p))

    field = LearnedPapangelou(model)
    omega = uniform_disk(7, R, rng)
    reduced = field.reduced(omega, 0.0)
    by_hand = np.array(
        [field.full(np.delete(omega, j), 0.0, omega[j : j + 1])[0] for j in range(omega.size)]
    )
    assert np.allclose(reduced, by_hand, rtol=1e-5)


# ---------------------------------------------------------------------------
# The Strauss reference itself
# ---------------------------------------------------------------------------


def test_strauss_papangelou_matches_its_definition():
    rng = np.random.default_rng(6)
    beta, gamma, r_int = 0.6, 0.2, 0.7
    omega = uniform_disk(15, R, rng)
    q = uniform_disk(50, R, rng)

    c = strauss_papangelou(q, omega, beta, gamma, r_int)
    for i, x in enumerate(q):
        n = int(np.sum(np.abs(omega - x) <= r_int))
        assert c[i] == pytest.approx(beta * gamma ** n)

    red = strauss_papangelou_reduced(omega, beta, gamma, r_int)
    for j in range(omega.size):
        other = np.delete(omega, j)
        n = int(np.sum(np.abs(other - omega[j]) <= r_int))
        assert red[j] == pytest.approx(beta * gamma ** n)


def test_strauss_sampler_satisfies_gnz_against_its_own_closed_form():
    """The chain's stationary law is the Strauss process, or this z blows up."""
    rng = np.random.default_rng(7)
    beta, gamma, r_int = 0.6, 0.2, 0.7
    configs = sample_strauss_configs(
        40, beta, gamma, r_int, R, rng=rng, n_steps=15000, thin_steps=4000
    )
    area = math.pi * R ** 2
    raw = []
    for omega in configs:
        q = uniform_disk(3000, R, rng)
        raw.append(omega.size - area * strauss_papangelou(q, omega, beta, gamma, r_int).mean())
    raw = np.asarray(raw)
    z = raw.mean() / (raw.std(ddof=1) / math.sqrt(raw.size))
    assert abs(z) < 3.0

    # and it is genuinely inhibited, not Poisson(beta)
    assert np.mean([c.size for c in configs]) < 0.85 * beta * area


# ---------------------------------------------------------------------------
# End to end, small
# ---------------------------------------------------------------------------


def test_fit_recovers_a_poisson_intensity():
    rng = np.random.default_rng(8)
    torch.manual_seed(0)
    lam = 0.4
    configs = poisson_configs(200, lam, rng)
    model = PairPotentialScore(disk_radius=R, r_max=2.0, log_beta_init=math.log(lam))
    fit_logistic(
        model, configs, R=R, rho=lam, static=True,
        n_steps=300, configs_per_step=8, lr=1e-2, rng=rng,
    )
    calibrate_level(model, configs, R=R, rho=lam, static=True, n_configs=200, rng=rng)

    field = LearnedPapangelou(model)
    omega = configs[0]
    q = uniform_disk(400, R, rng)
    c = field.full(omega, 0.0, q)
    assert np.mean(np.abs(c - lam)) / lam < 0.15
    # no interaction should have been invented
    assert float(np.std(c)) < 0.1 * lam
