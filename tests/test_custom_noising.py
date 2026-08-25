from __future__ import annotations

import torch

from rtt_tpp.noising.custom import CustomPointProcessNoising


def test_custom_noising_perturb_shapes_and_mask():
    torch.manual_seed(0)
    process = CustomPointProcessNoising(kill_probability=0.3, birth_rate=0.2, birth_time_scale=1.0)

    clean = torch.rand(3, 8)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [True, True, True, True, True, True, False, False],
            [True, True, False, False, False, False, False, False],
        ]
    )
    t = torch.full((3,), 0.8)

    noisy, target = process.perturb(clean, t, mask)

    assert noisy.shape == clean.shape
    assert target.shape == clean.shape
    assert torch.isfinite(noisy).all()
    assert torch.isfinite(target).all()
    assert torch.all(noisy[~mask] == 0)
    assert torch.all(target[~mask] == 0)


def test_custom_noising_full_kill_no_birth_zeros_valid_points():
    torch.manual_seed(0)
    process = CustomPointProcessNoising(kill_probability=1.0, birth_rate=0.0, birth_time_scale=1.0)

    clean = torch.rand(2, 6)
    mask = torch.ones(2, 6, dtype=torch.bool)
    t = torch.ones(2)

    noisy, _ = process.perturb(clean, t, mask)

    assert torch.all(noisy == 0)


def test_custom_noising_birth_adds_values_when_all_killed():
    torch.manual_seed(1)
    process = CustomPointProcessNoising(kill_probability=1.0, birth_rate=1.0, birth_time_scale=2.0)

    clean = torch.rand(2, 20)
    mask = torch.ones(2, 20, dtype=torch.bool)
    t = torch.ones(2)

    noisy, _ = process.perturb(clean, t, mask)

    assert torch.any(torch.ne(noisy, clean))


def test_custom_noising_perturb_point_cloud_compact_mode_returns_only_alive_points():
    torch.manual_seed(0)
    process = CustomPointProcessNoising(birth_disk_radius=2.0)

    spatial_coords = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [6.0, 6.0]]],
        dtype=torch.float32,
    )
    alive_mask = torch.tensor([[True, False, False, False]])
    # t must be small enough that survival is certain in practice: this test is
    # about compact mode dropping dead padding slots, not about the killing.
    # At t = 0.5 the single alive point survives with probability e^{-0.5} = 0.61,
    # so the assertions below depended on the torch RNG stream and broke across
    # torch versions even with manual_seed(0). Survival here is 1 - 1e-9.
    t = torch.tensor([1.0e-9], dtype=torch.float32)

    noisy_coords, noisy_alive, born_mask = process.perturb_point_cloud(
        spatial_coords,
        alive_mask,
        t,
        birth_disk_radius=2.0,
        birth_density=0.0,
        compact=True,
    )

    assert noisy_coords.shape == (1, 2)
    assert noisy_alive.shape == (1,)
    assert born_mask.shape == (1,)
    assert torch.allclose(noisy_coords[0], spatial_coords[0, 0])
    assert torch.all(noisy_alive)
    assert not torch.any(born_mask)
