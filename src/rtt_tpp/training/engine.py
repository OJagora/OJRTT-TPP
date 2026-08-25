from __future__ import annotations

from pathlib import Path

import hydra
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from rtt_tpp.data import collate_event_sequences
from rtt_tpp.data.datasets import GinibreDataset


def _not_implemented(name: str):
    """Placeholder for a dataset loader referenced here but absent from the repo.

    ``build_dataset`` below branches on six loaders that were never added to
    ``rtt_tpp.data.datasets``; importing them directly made *any* import of
    ``rtt_tpp.training`` fail with an ImportError, which took the whole test
    suite down with it. Binding them to a placeholder keeps the module
    importable and turns the failure into a clear error at the point of use.
    """

    def _raise(*_args, **_kwargs):
        raise NotImplementedError(
            f"{name} is not implemented in this repository; only GinibreDataset is available."
        )

    return _raise


ChicagoCrimesDataset = _not_implemented("ChicagoCrimesDataset")
CRCNSSpikesDataset = _not_implemented("CRCNSSpikesDataset")
GDELTDataset = _not_implemented("GDELTDataset")
LOBSTERDataset = _not_implemented("LOBSTERDataset")
MIMICIVDataset = _not_implemented("MIMICIVDataset")
SCEDCEarthquakesDataset = _not_implemented("SCEDCEarthquakesDataset")

from rtt_tpp.noising.custom import CustomPointProcessNoising
from rtt_tpp.training.janossy_regression_module import JanossyRegressionModule


def build_dataset(config: DictConfig, split: str):
    if config.name == "ginibre":
        return GinibreDataset(
            n_sequences=config.n_sequences,
            n_events=config.n_events,
            split=split,
            n_marks=config.n_marks,
            observation_window=config.observation_window,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
            seed=config.seed,
        )
    if config.name == "chicago_crimes":
        return ChicagoCrimesDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    if config.name == "scedc_earthquakes":
        return SCEDCEarthquakesDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    if config.name == "crcns_spikes":
        return CRCNSSpikesDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    if config.name == "lobster":
        return LOBSTERDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    if config.name == "gdelt":
        return GDELTDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    if config.name == "mimic_iv":
        return MIMICIVDataset(
            path=config.path,
            split=split,
            processed_path=config.processed_path,
            timestamp_column=config.timestamp_column,
            mark_column=config.mark_column,
            latitude_column=config.latitude_column,
            longitude_column=config.longitude_column,
            groupby_column=config.groupby_column,
            resample_window=config.resample_window,
            min_sequence_length=config.min_sequence_length,
            max_sequence_length=config.max_sequence_length,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
        )
    raise ValueError(f"Dataset not implemented yet: {config.name}")


def build_noising_process(config: DictConfig):
    if config.name == "gaussian_vpsde":
        return GaussianVPSDE(beta_min=config.beta_min, beta_max=config.beta_max, eps=config.eps)
    if config.name == "sub_vpsde":
        return SubVPSDE(beta_min=config.beta_min, beta_max=config.beta_max, eps=config.eps)
    if config.name == "custom_process":
        birth_coord_min = None
        birth_coord_max = None
        if "birth_coord_min" in config and "birth_coord_max" in config:
            birth_coord_min = tuple(float(v) for v in config.birth_coord_min)
            birth_coord_max = tuple(float(v) for v in config.birth_coord_max)
        return CustomPointProcessNoising(
            kill_probability=float(config.get("kill_probability", 0.25)),
            birth_rate=float(config.get("birth_rate", 0.15)),
            birth_time_scale=float(config.get("birth_time_scale", 1.0)),
            birth_coord_min=birth_coord_min,
            birth_coord_max=birth_coord_max,
            eps=float(config.get("eps", 1.0e-4)),
            t_max=float(config.get("t_max", 1.0)),
        )
    raise ValueError(f"Unknown noising process: {config.name}")


def build_logger(config: DictConfig):
    save_dir = Path(config.logging.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if config.logging.backend == "wandb":
        return WandbLogger(project=config.project.name, save_dir=str(save_dir))
    return TensorBoardLogger(save_dir=str(save_dir), name=config.experiment.name)


# Compute absolute path to configs directory
_CONFIG_PATH = str((Path(__file__).resolve().parent.parent.parent.parent / "configs").resolve())


@hydra.main(version_base=None, config_path=_CONFIG_PATH, config_name="config")
def main(config: DictConfig) -> None:
    L.seed_everything(config.project.seed, workers=True)

    train_dataset = build_dataset(config.dataset, split="train")
    val_dataset = build_dataset(config.dataset, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=collate_event_sequences,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        collate_fn=collate_event_sequences,
    )

    noising_process = build_noising_process(config.noising)
    optimizer_config = {
        "lr": config.training.lr,
        "weight_decay": config.training.weight_decay,
    }
    scheduler_config = OmegaConf.to_container(config.training.scheduler, resolve=True)

    pipeline = config.training.get("pipeline", "diffusion")
    if pipeline == "scalar_regression":
        gnn_model = build_gnn_scalar_predictor(config.model)
        module: L.LightningModule = GNNScalarRegressionModule(
            model=gnn_model,
            noising_process=noising_process,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
        )
    elif pipeline == "janossy_regression":
        janossy_model = build_janossy_gnn_predictor(config.model)
        module = JanossyRegressionModule(
            model=janossy_model,
            noising_process=noising_process,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            disk_radius=float(config.training.get("disk_radius", 1.0)),
            max_config_size=int(config.training.get("max_config_size", 7)),
        )
    else:
        history_encoder = build_history_encoder(config.model.history_encoder)
        score_network = build_score_network(config.model.score_network, history_encoder)
        module = PointProcessDiffusionModule(
            score_network=score_network,
            noising_process=noising_process,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            log_backend=config.logging.backend,
        )

    logger = build_logger(config)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(dirpath="models", monitor="val/loss", mode="min", save_top_k=1),
    ]
    trainer = L.Trainer(
        accelerator=config.training.accelerator,
        devices=config.training.devices,
        max_epochs=config.training.max_epochs,
        precision=config.training.precision,
        gradient_clip_val=config.training.gradient_clip_val,
        logger=logger,
        callbacks=callbacks,
        default_root_dir="experiments",
        log_every_n_steps=1,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()
