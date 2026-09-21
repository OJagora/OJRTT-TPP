from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import lightning as L
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rtt_tpp.data.base import collate_event_sequences
from rtt_tpp.data.datasets.ginibre import GinibreDataset
from rtt_tpp.models.janossy_gnn_predictor import JanossyGNNPredictor
from rtt_tpp.noising.custom import CustomPointProcessNoising
from rtt_tpp.models.kernel_energy import (
    GenericFeatureNet,
    IsotropicFeatureNet,
    KernelEnergyScore,
)
from rtt_tpp.training.janossy_regression_module import JanossyRegressionModule
from rtt_tpp.training.kernel_energy_module import KernelEnergyRegressionModule
from rtt_tpp.types import EventBatch


@dataclass
class ExperimentConfig:
    seed: int = 42
    train_sequences: int = 8192
    val_sequences: int = 1024
    test_sequences: int = 4096
    train_events: int = 64
    val_events: int = 64
    test_events: int = 64
    batch_size: int = 64
    max_epochs: int = 1000
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    warmup_steps: int = 200
    hidden_dim: int = 128
    num_layers: int = 4
    # disk_radius is the natural Ginibre disk radius sqrt(N), where N matches
    # the number of generated eigenvalues per sample; data, training and the
    # backward sampler must agree on this radius. Set to None to auto-derive
    # from train_events.
    disk_radius: float | None = None
    max_config_size: int = 30
    ratio_eps: float = 1.0e-40
    use_fast_approx: bool = True
    # kill_probability and birth_rate retained for backward compatibility but
    # no longer used by the regression module (forward Glauber is now driven
    # by exp(-t) survival and (1-e^{-t}) sigma area births inline).
    kill_probability: float = 1.0
    birth_rate: float = 1.0
    birth_time_scale: float = 0.016
    birth_coord_min: tuple[float, float] | None = None
    birth_coord_max: tuple[float, float] | None = None
    birth_disk_radius: float | None = None
    death_fraction: float = 0.5
    # "exact": regress the closed-form f^* (zero-variance target).
    # "mc":    regress one draw delta_t(x, I) -- the general-purpose
    #          estimator, kept so the two can be compared head to head.
    target_mode: str = "exact"
    loss_type: str = "auto"
    # "gnn":    a free-form head emitting log f^* directly.
    # "energy": log b_theta = H_theta(t, eta) - H_theta(t, eta u {x}) with
    #           H_theta = -log det(k_theta + D). Cocycle, heredity and
    #           birth/death coherence hold by construction, and the class
    #           contains the exact Ginibre solution.
    parametrisation: str = "gnn"
    feature_net: str = "isotropic"
    angular_modes: int = 48
    kernel_channels: int = 4
    kernel_n_rbf: int = 24
    kernel_time_frequencies: int = 8
    num_workers: int = 0
    accelerator: str = "auto"
    devices: int = 1
    t_min: float = 0.05
    t_max: float = 5
    t_sampling_power: float = 2.0
    t_steps: int = 12
    fixed_batch_seed: int = 1234
    lr_scheduler_patience: int = 10
    lr_scheduler_factor: float = 0.5
    lr_scheduler_min_lr: float = 1.0e-6

    def resolved_disk_radius(self) -> float:
        if self.disk_radius is not None:
            return float(self.disk_radius)
        return float(math.sqrt(self.train_events))

    def resolved_birth_box(self) -> tuple[tuple[float, float], tuple[float, float], float]:
        radius = self.resolved_disk_radius()
        box_min = self.birth_coord_min if self.birth_coord_min is not None else (-radius, -radius)
        box_max = self.birth_coord_max if self.birth_coord_max is not None else (radius, radius)
        birth_radius = self.birth_disk_radius if self.birth_disk_radius is not None else radius
        return tuple(box_min), tuple(box_max), float(birth_radius)


@dataclass
class AggregateMetrics:
    mse: float
    rmse: float
    mae: float
    corr: float
    r2: float


def build_parser() -> argparse.ArgumentParser:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Train and evaluate Janossy GNN; export monitoring curves and test report."
    )
    parser.add_argument("--run-name", type=str, default=None, help="Optional run folder name.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments" / "runs")

    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--train-sequences", type=int, default=defaults.train_sequences)
    parser.add_argument("--val-sequences", type=int, default=defaults.val_sequences)
    parser.add_argument("--test-sequences", type=int, default=defaults.test_sequences)
    parser.add_argument("--train-events", type=int, default=defaults.train_events)
    parser.add_argument("--val-events", type=int, default=defaults.val_events)
    parser.add_argument("--test-events", type=int, default=defaults.test_events)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)

    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)

    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--num-layers", type=int, default=defaults.num_layers)
    parser.add_argument("--disk-radius", type=float, default=defaults.disk_radius)
    parser.add_argument("--max-config-size", type=int, default=defaults.max_config_size)
    parser.add_argument("--ratio-eps", type=float, default=defaults.ratio_eps)
    parser.add_argument("--use-fast-approx", action="store_true", default=defaults.use_fast_approx)
    parser.add_argument("--no-fast-approx", action="store_false", dest="use_fast_approx")

    parser.add_argument("--kill-probability", type=float, default=defaults.kill_probability)
    parser.add_argument("--birth-rate", type=float, default=defaults.birth_rate)
    parser.add_argument("--birth-time-scale", type=float, default=defaults.birth_time_scale)
    parser.add_argument("--birth-disk-radius", type=float, default=defaults.birth_disk_radius)
    parser.add_argument("--death-fraction", type=float, default=defaults.death_fraction)
    parser.add_argument("--target-mode", type=str, choices=["exact", "mc"], default=defaults.target_mode,
                        help="exact: closed-form f^*; mc: single-draw delta_t(x, I).")
    parser.add_argument("--loss-type", type=str, choices=["auto", "log_mse", "bregman_kl"],
                        default=defaults.loss_type)
    parser.add_argument("--parametrisation", type=str, choices=["gnn", "energy"],
                        default=defaults.parametrisation,
                        help="gnn: free-form head; energy: learned kernel + log-determinant.")
    parser.add_argument("--feature-net", type=str, choices=["isotropic", "generic"],
                        default=defaults.feature_net)
    parser.add_argument("--angular-modes", type=int, default=defaults.angular_modes)
    parser.add_argument("--kernel-channels", type=int, default=defaults.kernel_channels)
    parser.add_argument("--kernel-n-rbf", type=int, default=defaults.kernel_n_rbf)
    parser.add_argument("--kernel-time-frequencies", type=int,
                        default=defaults.kernel_time_frequencies)

    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--accelerator", type=str, default=defaults.accelerator)
    parser.add_argument("--devices", type=int, default=defaults.devices)

    parser.add_argument("--t-min", type=float, default=defaults.t_min)
    parser.add_argument("--t-max", type=float, default=defaults.t_max)
    parser.add_argument("--t-sampling-power", type=float, default=defaults.t_sampling_power)
    parser.add_argument("--t-steps", type=int, default=defaults.t_steps)
    parser.add_argument("--fixed-batch-seed", type=int, default=defaults.fixed_batch_seed)
    parser.add_argument("--lr-scheduler-patience", type=int, default=defaults.lr_scheduler_patience)
    parser.add_argument("--lr-scheduler-factor", type=float, default=defaults.lr_scheduler_factor)
    parser.add_argument("--lr-scheduler-min-lr", type=float, default=defaults.lr_scheduler_min_lr)

    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        seed=args.seed,
        train_sequences=args.train_sequences,
        val_sequences=args.val_sequences,
        test_sequences=args.test_sequences,
        train_events=args.train_events,
        val_events=args.val_events,
        test_events=args.test_events,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        disk_radius=args.disk_radius,
        max_config_size=args.max_config_size,
        ratio_eps=args.ratio_eps,
        use_fast_approx=args.use_fast_approx,
        kill_probability=args.kill_probability,
        birth_rate=args.birth_rate,
        birth_time_scale=args.birth_time_scale,
        birth_disk_radius=args.birth_disk_radius,
        death_fraction=args.death_fraction,
        target_mode=args.target_mode,
        loss_type=args.loss_type,
        parametrisation=args.parametrisation,
        feature_net=args.feature_net,
        angular_modes=args.angular_modes,
        kernel_channels=args.kernel_channels,
        kernel_n_rbf=args.kernel_n_rbf,
        kernel_time_frequencies=args.kernel_time_frequencies,
        num_workers=args.num_workers,
        accelerator=args.accelerator,
        devices=args.devices,
        t_min=args.t_min,
        t_max=args.t_max,
        t_sampling_power=args.t_sampling_power,
        t_steps=args.t_steps,
        fixed_batch_seed=args.fixed_batch_seed,
        lr_scheduler_patience=args.lr_scheduler_patience,
        lr_scheduler_factor=args.lr_scheduler_factor,
        lr_scheduler_min_lr=args.lr_scheduler_min_lr,
    )


def create_run_dir(output_root: Path, run_name: str | None) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_name = run_name or f"janossy_train_eval_{timestamp}"
    run_dir = output_root / final_name
    if run_dir.exists():
        run_dir = output_root / f"{final_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    L.seed_everything(seed, workers=True)


def build_dataloaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    print("="*20)
    print("Building datasets and dataloaders with config:")
    print(json.dumps(asdict(config), indent=2))
    print("-"*20)
    train_ds = GinibreDataset(
        n_sequences=config.train_sequences,
        n_events=config.train_events,
        split="train",
        seed=config.seed,
    )
    val_ds = GinibreDataset(
        n_sequences=config.val_sequences,
        n_events=config.val_events,
        split="val",
        seed=config.seed + 1,
    )
    test_ds = GinibreDataset(
        n_sequences=config.test_sequences,
        n_events=config.test_events,
        split="test",
        seed=config.seed + 2,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_event_sequences,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_event_sequences,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_event_sequences,
    )
    print(f"Train sequences: {len(train_ds)}, Val sequences: {len(val_ds)}, Test sequences: {len(test_ds)}")
    return train_loader, val_loader, test_loader


def build_module(config: ExperimentConfig) -> JanossyRegressionModule:
    box_min, box_max, birth_radius = config.resolved_birth_box()
    noising = CustomPointProcessNoising(
        kill_probability=config.kill_probability,
        birth_rate=config.birth_rate,
        birth_time_scale=config.birth_time_scale,
        birth_coord_min=box_min,
        birth_coord_max=box_max,
        birth_disk_radius=birth_radius,
        t_max=config.t_max,
        t_sampling_power=config.t_sampling_power,
    )

    radius = config.resolved_disk_radius()
    sigma = float(config.train_events) / (math.pi * radius ** 2)

    if config.parametrisation == "energy":
        if config.feature_net == "isotropic":
            feature_net = IsotropicFeatureNet(
                disk_radius=radius,
                angular_modes=config.angular_modes,
                channels=config.kernel_channels,
                hidden_dim=config.hidden_dim,
                n_layers=config.num_layers,
                n_rbf=config.kernel_n_rbf,
                time_frequencies=config.kernel_time_frequencies,
            )
        else:
            feature_net = GenericFeatureNet(
                disk_radius=radius,
                n_features=config.angular_modes * config.kernel_channels,
                hidden_dim=config.hidden_dim,
                n_layers=config.num_layers,
                time_frequencies=config.kernel_time_frequencies,
            )
        model = KernelEnergyScore(feature_net, sigma=sigma, disk_radius=radius)
        module_cls = KernelEnergyRegressionModule
    else:
        model = JanossyGNNPredictor(
            node_in_dim=22,
            edge_in_dim=3,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
        )
        module_cls = JanossyRegressionModule

    module = module_cls(
        model=model,
        noising_process=noising,
        optimizer_config={"lr": config.lr, "weight_decay": config.weight_decay},
        scheduler_config={
            "warmup_steps": config.warmup_steps,
            "plateau_patience": config.lr_scheduler_patience,
            "plateau_factor": config.lr_scheduler_factor,
            "plateau_min_lr": config.lr_scheduler_min_lr,
        },
        disk_radius=config.resolved_disk_radius(),
        max_config_size=config.max_config_size,
        ratio_eps=config.ratio_eps,
        death_fraction=config.death_fraction,
        target_n_points=config.train_events,
        target_mode=config.target_mode,
        loss_type=config.loss_type,
    )
    return module


def load_best_checkpoint_if_available(module: JanossyRegressionModule, ckpt_path: str) -> None:
    if not ckpt_path:
        return
    state = torch.load(ckpt_path, map_location=module.device)
    state_dict = state.get("state_dict", state)
    module.load_state_dict(state_dict)


def corr_safe(a: np.ndarray, b: np.ndarray) -> float:
    if a.size <= 1 or b.size <= 1:
        return float("nan")
    if np.allclose(a.std(), 0.0) or np.allclose(b.std(), 0.0):
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def aggregate_metrics(pred: np.ndarray, tgt: np.ndarray) -> AggregateMetrics:
    residuals = pred - tgt
    mse = float(np.mean(np.square(residuals)))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    corr = corr_safe(pred, tgt)

    ss_res = float(np.sum(np.square(residuals)))
    ss_tot = float(np.sum(np.square(tgt - np.mean(tgt))))
    r2 = float("nan") if np.isclose(ss_tot, 0.0) else float(1.0 - (ss_res / ss_tot))
    return AggregateMetrics(mse=mse, rmse=rmse, mae=mae, corr=corr, r2=r2)


def evaluate_over_loader(module: JanossyRegressionModule, loader: DataLoader) -> dict[str, Any]:
    all_pred: list[np.ndarray] = []
    all_tgt: list[np.ndarray] = []
    all_orc: list[np.ndarray] = []
    batch_rows: list[dict[str, float]] = []

    module.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = batch.to(module.device)
            loss, pred_log, target, target_oracle = module._step(batch)
            pred = pred_log.detach().cpu().numpy()
            tgt = np.log(np.clip(target.detach().cpu().numpy(), 1.0e-30, None))
            # Ground truth: the exact f^*, not the (possibly noisy) training target.
            orc = np.log(np.clip(target_oracle.detach().cpu().numpy(), 1.0e-30, None))

            batch_metrics = aggregate_metrics(pred, tgt)
            oracle_metrics = aggregate_metrics(pred, orc)
            batch_rows.append(
                {
                    "batch_idx": float(batch_idx),
                    "loss": float(loss.item()),
                    "mse": batch_metrics.mse,
                    "rmse": batch_metrics.rmse,
                    "mae": batch_metrics.mae,
                    "corr": batch_metrics.corr,
                    "r2": batch_metrics.r2,
                    "oracle_mse": oracle_metrics.mse,
                    "oracle_mae": oracle_metrics.mae,
                    "oracle_r2": oracle_metrics.r2,
                    "n_samples": float(pred.size),
                }
            )
            all_pred.append(pred)
            all_tgt.append(tgt)
            all_orc.append(orc)

    pred_all = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.float32)
    tgt_all = np.concatenate(all_tgt) if all_tgt else np.array([], dtype=np.float32)
    global_metrics = aggregate_metrics(pred_all, tgt_all) if pred_all.size > 0 else AggregateMetrics(
        mse=float("nan"),
        rmse=float("nan"),
        mae=float("nan"),
        corr=float("nan"),
        r2=float("nan"),
    )

    orc_all = np.concatenate(all_orc) if all_orc else np.array([], dtype=np.float32)
    oracle_global = (
        aggregate_metrics(pred_all, orc_all)
        if pred_all.size > 0
        else AggregateMetrics(mse=float("nan"), rmse=float("nan"), mae=float("nan"),
                              corr=float("nan"), r2=float("nan"))
    )

    return {
        "pred": pred_all,
        "tgt": tgt_all,
        "tgt_oracle": orc_all,
        "global": asdict(global_metrics),
        "oracle_global": asdict(oracle_global),
        "per_batch": batch_rows,
    }


def evaluate_fixed_batch_across_t(
    module: JanossyRegressionModule,
    test_loader: DataLoader,
    config: ExperimentConfig,
) -> dict[str, Any]:
    t_grid = np.linspace(config.t_min, config.t_max, config.t_steps)

    fixed_batch = next(iter(test_loader))
    fixed_batch_tensors = {
        "timestamps": fixed_batch.timestamps.to(module.device),
        "inter_arrivals": fixed_batch.inter_arrivals.to(module.device),
        "spatial_coords": fixed_batch.spatial_coords.to(module.device),
        "mask": fixed_batch.mask.to(module.device),
    }

    all_pred: list[np.ndarray] = []
    all_tgt: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    rows: list[dict[str, float]] = []

    module.eval()
    with torch.no_grad():
        for t_value in t_grid:
            torch.manual_seed(config.fixed_batch_seed)
            t = torch.full(
                (fixed_batch_tensors["timestamps"].shape[0],),
                float(t_value),
                device=module.device,
            )

            pairs = module.sample_training_pairs(
                clean_spatial_coords=fixed_batch_tensors["spatial_coords"],
                clean_mask=fixed_batch_tensors["mask"],
                t=t,
            )
            _target, target_oracle = module.pair_targets(pairs, module.device)
            predicted_log = module.predict_from_pairs(
                pairs, module.device, fixed_batch_tensors["spatial_coords"].dtype
            )

            pred_np = predicted_log.detach().cpu().numpy()
            # Sweeping t against the *exact* f^* isolates score error from
            # target noise: any structure left in (pred - tgt) as a function of
            # t is a genuine failure of the network, not Monte-Carlo scatter.
            tgt_np = np.log(np.clip(target_oracle.detach().cpu().numpy(), 1.0e-30, None))

            metrics = aggregate_metrics(pred_np, tgt_np)
            rows.append(
                {
                    "t": float(t_value),
                    "mse": metrics.mse,
                    "rmse": metrics.rmse,
                    "mae": metrics.mae,
                    "corr": metrics.corr,
                    "r2": metrics.r2,
                    "n_samples": float(pred_np.size),
                }
            )

            all_pred.append(pred_np)
            all_tgt.append(tgt_np)
            all_t.append(np.full_like(pred_np, float(t_value), dtype=float))

    pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.float32)
    tgt = np.concatenate(all_tgt) if all_tgt else np.array([], dtype=np.float32)
    t_values = np.concatenate(all_t) if all_t else np.array([], dtype=np.float32)
    overall = aggregate_metrics(pred, tgt) if pred.size > 0 else AggregateMetrics(
        mse=float("nan"),
        rmse=float("nan"),
        mae=float("nan"),
        corr=float("nan"),
        r2=float("nan"),
    )

    return {
        "pred": pred,
        "tgt": tgt,
        "t": t_values,
        "per_t": rows,
        "overall": asdict(overall),
    }


def save_training_curves(metrics_csv: Path, out_dir: Path) -> dict[str, str]:
    df = pd.read_csv(metrics_csv)
    artifacts: dict[str, str] = {}

    if "epoch" in df.columns:
        epoch_df = df[["epoch", "train/loss_epoch", "val/loss"]].dropna(how="all", subset=["train/loss_epoch", "val/loss"]).copy()
        if not epoch_df.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            if epoch_df["train/loss_epoch"].notna().any():
                ax.plot(epoch_df["epoch"], epoch_df["train/loss_epoch"], marker="o", label="train/loss_epoch")
            if epoch_df["val/loss"].notna().any():
                ax.plot(epoch_df["epoch"], epoch_df["val/loss"], marker="o", label="val/loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title("Training and validation loss")
            ax.grid(alpha=0.3)
            ax.legend()
            out_path = out_dir / "loss_curves.png"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            artifacts["loss_curves"] = str(out_path)

    val_cols = ["val/loss", "val/mae", "val/rel"]
    available = [col for col in val_cols if col in df.columns]
    if available and "epoch" in df.columns:
        val_df = df[["epoch", *available]].dropna(how="all", subset=available).copy()
        if not val_df.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            for col in available:
                if val_df[col].notna().any():
                    ax.plot(val_df["epoch"], val_df[col], marker="o", label=col)
            ax.set_xlabel("Epoch")
            ax.set_title("Validation metrics")
            ax.grid(alpha=0.3)
            ax.legend()
            out_path = out_dir / "val_metrics_curves.png"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            artifacts["val_metrics_curves"] = str(out_path)

    summary_cols = [col for col in ["epoch", "step", "train/loss_epoch", "val/loss", "val/mae", "val/rel"] if col in df.columns]
    if summary_cols:
        summary_df = df[summary_cols].dropna(how="all", subset=[c for c in summary_cols if c not in {"epoch", "step"}])
        summary_csv = out_dir / "training_metrics_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        artifacts["training_metrics_summary"] = str(summary_csv)

    return artifacts


def save_test_diagnostic_plots(loader_eval: dict[str, Any], fixed_eval: dict[str, Any], out_dir: Path) -> dict[str, str]:
    artifacts: dict[str, str] = {}

    pred = loader_eval["pred"]
    tgt = loader_eval["tgt"]
    if pred.size > 0:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(tgt, pred, alpha=0.35, s=10)
        mn = float(min(tgt.min(), pred.min()))
        mx = float(max(tgt.max(), pred.max()))
        ax.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1.0)
        ax.set_xlabel("Target log conditional-expectancy ratio")
        ax.set_ylabel("Predicted log conditional-expectancy ratio")
        ax.set_title("Test set: target vs prediction")
        ax.grid(alpha=0.3)
        out_path = out_dir / "test_scatter.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        artifacts["test_scatter"] = str(out_path)

        fig, ax = plt.subplots(figsize=(7, 4))
        residuals = pred - tgt
        ax.hist(residuals, bins=50, alpha=0.85)
        ax.set_xlabel("Residual (pred - target)")
        ax.set_ylabel("Count")
        ax.set_title("Test residual distribution")
        ax.grid(alpha=0.3)
        out_path = out_dir / "test_residual_hist.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        artifacts["test_residual_hist"] = str(out_path)

    per_t = pd.DataFrame(fixed_eval["per_t"])
    if not per_t.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(per_t["t"], per_t["mse"], marker="o", label="MSE")
        ax.plot(per_t["t"], per_t["mae"], marker="o", label="MAE")
        ax.set_xlabel("Corruption level t")
        ax.set_title("Fixed-batch error across corruption levels")
        ax.grid(alpha=0.3)
        ax.legend()
        out_path = out_dir / "fixed_batch_error_vs_t.png"
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        artifacts["fixed_batch_error_vs_t"] = str(out_path)

        if per_t["corr"].notna().any():
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(per_t["t"], per_t["corr"], marker="o", color="tab:green")
            ax.set_xlabel("Corruption level t")
            ax.set_ylabel("Correlation")
            ax.set_title("Fixed-batch correlation across corruption levels")
            ax.grid(alpha=0.3)
            out_path = out_dir / "fixed_batch_corr_vs_t.png"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            artifacts["fixed_batch_corr_vs_t"] = str(out_path)

        pred_fixed = fixed_eval["pred"]
        tgt_fixed = fixed_eval["tgt"]
        t_fixed = fixed_eval["t"]
        if pred_fixed.size > 0:
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(tgt_fixed, pred_fixed, c=t_fixed, cmap="magma", alpha=0.3, s=18, linewidths=0)
            mn = float(min(tgt_fixed.min(), pred_fixed.min()))
            mx = float(max(tgt_fixed.max(), pred_fixed.max()))
            ax.plot([mn, mx], [mn, mx], linestyle="--", color="black", linewidth=1, alpha=0.7)
            ax.set_xlabel("Target log conditional-expectancy ratio")
            ax.set_ylabel("Predicted log conditional-expectancy ratio")
            ax.set_title("Fixed test batch across corruption levels")
            cbar = fig.colorbar(sc)
            cbar.set_label("corruption level t")
            out_path = out_dir / "fixed_batch_scatter_colored_by_t.png"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            artifacts["fixed_batch_scatter_colored_by_t"] = str(out_path)

    return artifacts


def write_markdown_report(
    run_dir: Path,
    config: ExperimentConfig,
    train_artifacts: dict[str, str],
    test_artifacts: dict[str, str],
    loader_eval: dict[str, Any],
    fixed_eval: dict[str, Any],
    best_ckpt: str,
) -> Path:
    report_path = run_dir / "report.md"

    global_metrics = loader_eval["global"]
    fixed_metrics = fixed_eval["overall"]

    lines = [
        "# Janossy GNN Train + Test Report",
        "",
        "## Run Overview",
        f"- Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"- Best checkpoint: {best_ckpt if best_ckpt else 'N/A'}",
        f"- Output directory: {run_dir}",
        "",
        "## Configuration",
        "```json",
        json.dumps(asdict(config), indent=2),
        "```",
        "",
        "## Test Metrics (All Test Batches)",
        "| Metric | Value |",
        "|---|---:|",
        f"| MSE | {global_metrics['mse']:.6f} |",
        f"| RMSE | {global_metrics['rmse']:.6f} |",
        f"| MAE | {global_metrics['mae']:.6f} |",
        f"| Correlation | {global_metrics['corr']:.6f} |",
        f"| R^2 | {global_metrics['r2']:.6f} |",
        "",
        "## Fixed-Batch Metrics Across Corruption Levels",
        "| Metric | Value |",
        "|---|---:|",
        f"| Overall MSE | {fixed_metrics['mse']:.6f} |",
        f"| Overall RMSE | {fixed_metrics['rmse']:.6f} |",
        f"| Overall MAE | {fixed_metrics['mae']:.6f} |",
        f"| Overall Correlation | {fixed_metrics['corr']:.6f} |",
        f"| Overall R^2 | {fixed_metrics['r2']:.6f} |",
        "",
        "## Per-t Metrics",
    ]

    per_t_df = pd.DataFrame(fixed_eval["per_t"])
    if not per_t_df.empty:
        lines.extend([
            "| t | MSE | RMSE | MAE | Corr | R^2 | N |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for _, row in per_t_df.iterrows():
            lines.append(
                "| "
                f"{row['t']:.3f} | {row['mse']:.6f} | {row['rmse']:.6f} | {row['mae']:.6f} | "
                f"{row['corr']:.6f} | {row['r2']:.6f} | {int(row['n_samples'])} |"
            )
    else:
        lines.append("No per-t metrics available.")

    lines.extend([
        "",
        "## Generated Artifacts",
        "",
        "### Training Monitoring",
    ])
    if train_artifacts:
        for name, path in train_artifacts.items():
            lines.append(f"- {name}: {path}")
    else:
        lines.append("- No training artifacts generated.")

    lines.extend(["", "### Test Diagnostics"])
    if test_artifacts:
        for name, path in test_artifacts.items():
            lines.append(f"- {name}: {path}")
    else:
        lines.append("- No test artifacts generated.")

    def _to_report_rel(path_str: str) -> str:
        try:
            return str(Path(path_str).resolve().relative_to(run_dir.resolve())).replace("\\", "/")
        except Exception:
            return str(Path(path_str)).replace("\\", "/")

    training_plot_keys = ["loss_curves", "val_metrics_curves"]
    test_plot_keys = [
        "test_scatter",
        "test_residual_hist",
        "fixed_batch_error_vs_t",
        "fixed_batch_corr_vs_t",
        "fixed_batch_scatter_colored_by_t",
    ]

    available_training_plots = [k for k in training_plot_keys if k in train_artifacts]
    available_test_plots = [k for k in test_plot_keys if k in test_artifacts]

    if available_training_plots or available_test_plots:
        lines.extend(["", "## Figures"])

    if available_training_plots:
        lines.extend(["", "### Training Figures"])
        for key in available_training_plots:
            rel = _to_report_rel(train_artifacts[key])
            title = key.replace("_", " ").title()
            lines.extend(["", f"#### {title}", f"![{title}]({rel})"])

    if available_test_plots:
        lines.extend(["", "### Test Figures"])
        for key in available_test_plots:
            rel = _to_report_rel(test_artifacts[key])
            title = key.replace("_", " ").title()
            lines.extend(["", f"#### {title}", f"![{title}]({rel})"])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_raw_metrics(
    run_dir: Path,
    loader_eval: dict[str, Any],
    fixed_eval: dict[str, Any],
    train_artifacts: dict[str, str],
    test_artifacts: dict[str, str],
) -> None:
    per_batch_df = pd.DataFrame(loader_eval["per_batch"])
    per_batch_df.to_csv(run_dir / "metrics" / "test_per_batch_metrics.csv", index=False)

    per_t_df = pd.DataFrame(fixed_eval["per_t"])
    per_t_df.to_csv(run_dir / "metrics" / "fixed_batch_per_t_metrics.csv", index=False)

    global_payload = {
        "test_global": loader_eval["global"],
        "fixed_batch_overall": fixed_eval["overall"],
        "training_artifacts": train_artifacts,
        "test_artifacts": test_artifacts,
    }
    (run_dir / "metrics" / "summary_metrics.json").write_text(
        json.dumps(global_payload, indent=2, default=to_serializable),
        encoding="utf-8",
    )


def run_experiment(config: ExperimentConfig, run_dir: Path) -> dict[str, Any]:
    set_seed(config.seed)

    train_loader, val_loader, test_loader = build_dataloaders(config)
    module = build_module(config)

    logger = CSVLogger(save_dir=str(run_dir), name="logs")
    checkpoint_cb = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        filename="best",
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/loss",
        mode="min",
        patience=30,
        verbose=True,
    )
    callbacks = [LearningRateMonitor(logging_interval="step"), checkpoint_cb, early_stop_cb]

    trainer = L.Trainer(
        max_epochs=config.max_epochs,
        accelerator=config.accelerator,
        devices=config.devices,
        log_every_n_steps=10,
        logger=logger,
        callbacks=callbacks,
        default_root_dir=str(run_dir),
    )

    trainer.fit(module, train_loader, val_loader)

    load_best_checkpoint_if_available(module, checkpoint_cb.best_model_path)

    loader_eval = evaluate_over_loader(module, test_loader)
    fixed_eval = evaluate_fixed_batch_across_t(module, test_loader, config)

    metrics_csv = Path(logger.log_dir) / "metrics.csv"
    train_artifacts = save_training_curves(metrics_csv, run_dir / "plots") if metrics_csv.exists() else {}
    test_artifacts = save_test_diagnostic_plots(loader_eval, fixed_eval, run_dir / "plots")

    save_raw_metrics(run_dir, loader_eval, fixed_eval, train_artifacts, test_artifacts)

    report_path = write_markdown_report(
        run_dir=run_dir,
        config=config,
        train_artifacts=train_artifacts,
        test_artifacts=test_artifacts,
        loader_eval=loader_eval,
        fixed_eval=fixed_eval,
        best_ckpt=checkpoint_cb.best_model_path,
    )

    return {
        "run_dir": str(run_dir),
        "report": str(report_path),
        "best_ckpt": checkpoint_cb.best_model_path,
        "test_metrics": loader_eval["global"],
        "fixed_batch_metrics": fixed_eval["overall"],
    }


def main() -> None:
    # run with `python scripts/janossy_train_eval.py --run-name janossy_gibbs`
    parser = build_parser()
    args = parser.parse_args()
    config = config_from_args(args)

    run_dir = create_run_dir(args.output_root, args.run_name)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    result = run_experiment(config, run_dir)

    print("Run completed.")
    print(f"Run directory: {result['run_dir']}")
    print(f"Report: {result['report']}")
    print(f"Best checkpoint: {result['best_ckpt']}")
    print("Test metrics:")
    for key, value in result["test_metrics"].items():
        print(f"  {key}: {value:.6f}")
    print("Fixed-batch metrics:")
    for key, value in result["fixed_batch_metrics"].items():
        print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
