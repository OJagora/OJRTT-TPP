"""The energy parametrisation: does it contain the truth, and are its
structural identities really structural?

Two kinds of test here, and the distinction matters.

*Expressiveness.* Driving the energy head with the exact Ginibre features must
reproduce :class:`~rtt_tpp.noising.oracle.GinibreOracle` to machine precision.
That is what "the class contains the solution" means operationally: no amount of
training can be blamed for a gap that the hypothesis class cannot close.

*Structure.* The cocycle, heredity, the range bound and birth/death coherence
must hold at **random initialisation**, in double precision, to ~1e-15. They
are consequences of the parametrisation, not of fitting; a test that only
checked them after training would be checking the optimiser instead.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rtt_tpp.models.kernel_energy import (
    GinibreAnalyticFeatures,
    IsotropicFeatureNet,
    KernelEnergyScore,
    KernelEnergyScoreFn,
)
from rtt_tpp.noising.janossy_core import GinibreDisk
from rtt_tpp.noising.oracle import GinibreOracle

R_SMALL = 2.0
N_SMALL = 4
SIGMA_SMALL = N_SMALL / (np.pi * R_SMALL ** 2)


def _oracle() -> GinibreOracle:
    return GinibreOracle(GinibreDisk(R=R_SMALL), sigma=SIGMA_SMALL, t_min=1.0e-6)


def _pts(values: np.ndarray) -> torch.Tensor:
    """Complex ndarray -> (1, n, 2) float64 tensor."""
    arr = np.atleast_1d(np.asarray(values, dtype=np.complex128))
    return torch.tensor(np.stack([arr.real, arr.imag], axis=-1), dtype=torch.float64)[None]


def _mask(ctx: torch.Tensor) -> torch.Tensor:
    return torch.ones(ctx.shape[:2], dtype=torch.bool)


def _random_config(n: int, rng: np.random.Generator) -> np.ndarray:
    return (rng.uniform(-1.4, 1.4, n) + 1j * rng.uniform(-1.4, 1.4, n)).astype(np.complex128)


def _learned_model(seed: int = 0) -> KernelEnergyScore:
    """A randomly initialised model, in double precision.

    Double so the structural identities can be asserted at 1e-12 rather than at
    float32 noise: they hold exactly, and rounding is the only thing between
    the assertion and the truth.
    """
    torch.manual_seed(seed)
    net = IsotropicFeatureNet(
        disk_radius=R_SMALL, angular_modes=6, channels=2, hidden_dim=32, n_layers=2
    ).double()
    return KernelEnergyScore(net, sigma=SIGMA_SMALL, disk_radius=R_SMALL)


# ---------------------------------------------------------------------------
# Expressiveness: the class contains the exact solution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t_val", [0.1, 0.7, 3.0])
@pytest.mark.parametrize("n", [0, 1, 4, 7])
def test_analytic_features_reproduce_the_oracle(t_val: float, n: int) -> None:
    rng = np.random.default_rng(100 * n + int(10 * t_val))
    orc = _oracle()
    model = KernelEnergyScore(
        GinibreAnalyticFeatures(orc.gd), sigma=SIGMA_SMALL, disk_radius=R_SMALL
    )

    omega = _random_config(n, rng)
    queries = _random_config(5, rng)

    t = torch.tensor([t_val], dtype=torch.float64)
    ctx = _pts(omega) if n else torch.zeros(1, 0, 2, dtype=torch.float64)
    mask = _mask(ctx)

    L, log_det_M = model.resolvent(t, ctx, mask)

    f_model = model.f_star(t, ctx, mask, _pts(queries), L=L)[0].numpy()
    f_oracle = orc.f_star(omega, t_val, queries)
    assert np.allclose(f_model, f_oracle, rtol=1.0e-10, atol=1.0e-14)

    assert float(log_det_M[0]) == pytest.approx(orc.log_det_M(omega, t_val), rel=1e-10, abs=1e-12)

    if n:
        red_model = model.f_star_reduced(t, ctx, mask, L=L)[0].numpy()
        red_oracle = orc.f_star_reduced(omega, t_val)
        assert np.allclose(red_model, red_oracle, rtol=1.0e-9, atol=1.0e-13)


def test_analytic_features_reproduce_the_oracle_papangelou() -> None:
    rng = np.random.default_rng(5)
    orc = _oracle()
    model = KernelEnergyScore(
        GinibreAnalyticFeatures(orc.gd), sigma=SIGMA_SMALL, disk_radius=R_SMALL
    )
    omega = _random_config(6, rng)
    queries = _random_config(8, rng)
    t_val = 0.45
    t = torch.tensor([t_val], dtype=torch.float64)
    ctx = _pts(omega)

    got = model.papangelou(t, ctx, _mask(ctx), _pts(queries))[0].numpy()
    want = orc.papangelou(omega, t_val, queries)
    assert np.allclose(got, want, rtol=1.0e-10, atol=1.0e-14)


# ---------------------------------------------------------------------------
# Structure: true at random initialisation, not learned
# ---------------------------------------------------------------------------


def test_cocycle_holds_at_random_initialisation() -> None:
    """c(x, w) c(y, w u x) == c(y, w) c(x, w u y).

    The reason for the whole parametrisation. A free-form head satisfies this
    only by accident; here it is an identity between determinants.
    """
    rng = np.random.default_rng(11)
    model = _learned_model()
    omega = _random_config(5, rng)
    x, y = complex(0.3, -0.4), complex(-0.5, 0.6)
    t = torch.tensor([0.5], dtype=torch.float64)

    def c(cfg: np.ndarray, q: complex) -> float:
        ctx = _pts(cfg)
        return float(model.papangelou(t, ctx, _mask(ctx), _pts(np.array([q])))[0, 0])

    left = c(omega, x) * c(np.append(omega, x), y)
    right = c(omega, y) * c(np.append(omega, y), x)
    assert left == pytest.approx(right, rel=1.0e-12)


def test_energy_difference_equals_the_woodbury_shortcut() -> None:
    """log c_t(x, eta) == H(eta) - H(eta u {x}).

    Confirms the O(m^3) shortcut really is the energy difference it claims to
    be, rather than a separate head that happens to look similar.
    """
    rng = np.random.default_rng(13)
    model = _learned_model()
    omega = _random_config(6, rng)
    x = np.array([complex(0.2, 0.1)])
    t = torch.tensor([0.8], dtype=torch.float64)
    ctx = _pts(omega)

    fast = float(torch.log(model.papangelou(t, ctx, _mask(ctx), _pts(x)))[0, 0])
    slow = float(model.log_papangelou_from_energy(t, ctx, _mask(ctx), _pts(x)[0])[0])
    assert fast == pytest.approx(slow, rel=1.0e-11, abs=1.0e-12)


@pytest.mark.parametrize("t_val", [0.05, 0.5, 4.0])
def test_range_and_heredity_bounds_at_random_initialisation(t_val: float) -> None:
    """0 < f^* <= k_theta(x, x), identically, for any parameters."""
    rng = np.random.default_rng(int(100 * t_val) + 3)
    model = _learned_model()
    omega = _random_config(9, rng)
    queries = _random_config(64, rng)
    t = torch.tensor([t_val], dtype=torch.float64)
    ctx = _pts(omega)

    f = model.f_star(t, ctx, _mask(ctx), _pts(queries))[0]
    upper = model.kernel_diagonal(t, _pts(queries))[0]
    assert bool((f > 0).all())
    assert bool((f <= upper * (1.0 + 1.0e-12)).all())


def test_birth_and_death_branches_are_the_same_function() -> None:
    """f_star_reduced(eta)[j] == f_star(eta \\ {z_j}, z_j), exactly.

    The GNN parametrisation has nothing tying its birth head to its death head;
    here they are two evaluations of one object, and the reduced form is only a
    way to get all of them from a single factorisation.
    """
    rng = np.random.default_rng(17)
    model = _learned_model()
    omega = _random_config(7, rng)
    t = torch.tensor([0.35], dtype=torch.float64)
    ctx = _pts(omega)

    fast = model.f_star_reduced(t, ctx, _mask(ctx))[0].detach().numpy()
    slow = np.array(
        [
            float(
                model.f_star(
                    t,
                    _pts(np.delete(omega, j)),
                    _mask(_pts(np.delete(omega, j))),
                    _pts(np.array([omega[j]])),
                )[0, 0]
            )
            for j in range(omega.size)
        ]
    )
    assert np.allclose(fast, slow, rtol=1.0e-10, atol=1.0e-14)


def test_padding_is_invisible() -> None:
    """Masked-out slots must not change the answer -- batches mix |eta|."""
    rng = np.random.default_rng(19)
    model = _learned_model()
    omega = _random_config(5, rng)
    queries = _random_config(12, rng)
    t = torch.tensor([0.6], dtype=torch.float64)

    ctx = _pts(omega)
    plain = model.f_star(t, ctx, _mask(ctx), _pts(queries))[0].detach()

    padded_cfg = np.append(omega, [5.0 + 5.0j, -6.0 + 6.0j])
    ctx_pad = _pts(padded_cfg)
    mask_pad = _mask(ctx_pad).clone()
    mask_pad[0, -2:] = False
    padded = model.f_star(t, ctx_pad, mask_pad, _pts(queries))[0].detach()

    assert torch.allclose(plain, padded, rtol=1.0e-12, atol=1.0e-15)


def test_batch_scores_matches_single_queries() -> None:
    rng = np.random.default_rng(23)
    model = _learned_model()
    score_fn = KernelEnergyScoreFn(model)

    eta = _random_config(6, rng)
    cands = _random_config(5, rng)
    t = 0.4
    queries = [(eta, c, t, False) for c in cands]
    queries += [(np.delete(eta, j), eta[j], t, True) for j in range(eta.size)]

    batched = score_fn.batch_scores(None, queries)
    single = np.array([score_fn(None, q[0], q[1], q[2], q[3]) for q in queries])
    # the death entries go through f_star_reduced in the batched path and
    # f_star on the reduced context in the single path -- they must agree
    assert np.allclose(batched, single, rtol=1.0e-8, atol=1.0e-12)


# ---------------------------------------------------------------------------
# It also has to train
# ---------------------------------------------------------------------------


def test_short_fit_against_the_oracle_reduces_the_loss() -> None:
    """Gradients flow through the Cholesky and the model can fit the oracle.

    Deliberately an overfitting check on one fixed batch: the question is
    whether the complex Cholesky / triangular-solve path is differentiable and
    well-conditioned enough to optimise, not whether the model generalises.
    """
    rng = np.random.default_rng(29)
    orc = _oracle()
    model = _learned_model(seed=1)

    omega = _random_config(6, rng)
    queries = _random_config(24, rng)
    t_val = 0.5
    t = torch.tensor([t_val], dtype=torch.float64)
    ctx = _pts(omega)
    mask = _mask(ctx)
    target = torch.tensor(orc.f_star(omega, t_val, queries), dtype=torch.float64)

    def loss_fn() -> torch.Tensor:
        pred = model.f_star(t, ctx, mask, _pts(queries))[0]
        return torch.nn.functional.mse_loss(
            torch.log(pred.clamp_min(1e-30)), torch.log(target)
        )

    opt = torch.optim.Adam(model.parameters(), lr=3.0e-3)
    initial = float(loss_fn())
    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
    final = float(loss_fn())

    assert np.isfinite(initial) and np.isfinite(final)
    assert final < 0.5 * initial, f"loss did not improve: {initial:.4g} -> {final:.4g}"


def test_energy_regression_module_training_step_runs() -> None:
    from rtt_tpp.data.base import collate_event_sequences
    from rtt_tpp.data.datasets.ginibre import GinibreDataset
    from rtt_tpp.noising.custom import CustomPointProcessNoising
    from rtt_tpp.training.kernel_energy_module import KernelEnergyRegressionModule

    torch.manual_seed(0)
    n_events = 16
    radius = float(np.sqrt(n_events))
    sigma = n_events / (np.pi * radius ** 2)

    dataset = GinibreDataset(n_sequences=8, n_events=n_events, split="train", seed=0)
    batch = collate_event_sequences([dataset[i] for i in range(3)])

    noising = CustomPointProcessNoising(
        kill_probability=0.8,
        birth_rate=0.8,
        birth_time_scale=0.016,
        birth_coord_min=(-radius, -radius),
        birth_coord_max=(radius, radius),
        birth_disk_radius=radius,
    )
    net = IsotropicFeatureNet(
        disk_radius=radius, angular_modes=6, channels=2, hidden_dim=32, n_layers=2
    )
    model = KernelEnergyScore(net, sigma=sigma, disk_radius=radius)
    module = KernelEnergyRegressionModule(
        model=model,
        noising_process=noising,
        optimizer_config={"lr": 1.0e-3, "weight_decay": 0.0},
        scheduler_config={"warmup_steps": 10},
        disk_radius=radius,
        max_config_size=6,
        target_n_points=n_events,
    )

    loss = module.training_step(batch, batch_idx=0)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_energy_module_rejects_a_sigma_mismatch() -> None:
    """D is known, not learned: a mismatch must be an error, not a silent bias."""
    from rtt_tpp.noising.custom import CustomPointProcessNoising
    from rtt_tpp.training.kernel_energy_module import KernelEnergyRegressionModule

    radius = 4.0
    net = IsotropicFeatureNet(
        disk_radius=radius, angular_modes=4, channels=1, hidden_dim=16, n_layers=2
    )
    model = KernelEnergyScore(net, sigma=123.0, disk_radius=radius)
    with pytest.raises(ValueError, match="sigma"):
        KernelEnergyRegressionModule(
            model=model,
            noising_process=CustomPointProcessNoising(),
            optimizer_config={"lr": 1.0e-3, "weight_decay": 0.0},
            scheduler_config={},
            disk_radius=radius,
            target_n_points=16,
        )
