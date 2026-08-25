from __future__ import annotations

import torch

from rtt_tpp.data.base import collate_event_sequences
from rtt_tpp.janossy_graph import NODE_FEAT_DIM
from rtt_tpp.data.datasets.ginibre import GinibreDataset
from rtt_tpp.models.janossy_gnn_predictor import JanossyGNNPredictor
from rtt_tpp.noising.custom import CustomPointProcessNoising
from rtt_tpp.training.janossy_regression_module import JanossyRegressionModule


def test_janossy_regression_training_step_runs() -> None:
    torch.manual_seed(0)

    dataset = GinibreDataset(n_sequences=8, n_events=16, split="train", seed=0)
    batch = collate_event_sequences([dataset[i] for i in range(3)])

    noising = CustomPointProcessNoising(
        kill_probability=0.8,
        birth_rate=0.8,
        birth_time_scale=0.016,
        birth_coord_min=(-1.0, -1.0),
        birth_coord_max=(1.0, 1.0),
    )
    model = JanossyGNNPredictor(node_in_dim=NODE_FEAT_DIM, hidden_dim=32, num_layers=2)
    module = JanossyRegressionModule(
        model=model,
        noising_process=noising,
        optimizer_config={"lr": 1.0e-3, "weight_decay": 0.0},
        scheduler_config={"warmup_steps": 10},
        disk_radius=1.0,
        max_config_size=6,
    )

    loss = module.training_step(batch, batch_idx=0)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_janossy_regression_mc_target_runs() -> None:
    """The Monte-Carlo target path (target_mode="mc") must stay usable."""
    torch.manual_seed(0)

    dataset = GinibreDataset(n_sequences=8, n_events=16, split="train", seed=0)
    batch = collate_event_sequences([dataset[i] for i in range(3)])

    noising = CustomPointProcessNoising(
        kill_probability=0.8,
        birth_rate=0.8,
        birth_time_scale=0.016,
        birth_coord_min=(-1.0, -1.0),
        birth_coord_max=(1.0, 1.0),
    )
    model = JanossyGNNPredictor(node_in_dim=NODE_FEAT_DIM, hidden_dim=32, num_layers=2)
    module = JanossyRegressionModule(
        model=model,
        noising_process=noising,
        optimizer_config={"lr": 1.0e-3, "weight_decay": 0.0},
        scheduler_config={"warmup_steps": 10},
        disk_radius=1.0,
        max_config_size=6,
        target_mode="mc",
    )
    assert module.loss_type == "bregman_kl"

    loss = module.training_step(batch, batch_idx=0)
    assert loss.shape == ()
    assert torch.isfinite(loss)
