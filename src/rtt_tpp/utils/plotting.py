from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from rtt_tpp.types import EventBatch


def build_training_visuals(
    batch: EventBatch, denoised_inter_arrivals: torch.Tensor
) -> dict[str, plt.Figure]:
    figures: dict[str, plt.Figure] = {}

    figure_intensity, axis_intensity = plt.subplots(figsize=(6, 4))
    target = batch.inter_arrivals[0][batch.mask[0]].detach().cpu().numpy()
    predicted = denoised_inter_arrivals[0][batch.mask[0]].detach().cpu().numpy()
    axis_intensity.plot(target, label="target")
    axis_intensity.plot(predicted, label="denoised")
    axis_intensity.set_title("Inter-arrival reconstruction")
    axis_intensity.legend()
    figures["plots/inter_arrival_reconstruction"] = figure_intensity

    figure_qq, axis_qq = plt.subplots(figsize=(4, 4))
    quantiles = torch.linspace(0.05, 0.95, 19)
    target_q = torch.quantile(torch.tensor(target), quantiles).numpy()
    pred_q = torch.quantile(torch.tensor(predicted), quantiles).numpy()
    axis_qq.scatter(target_q, pred_q)
    axis_qq.plot([target_q.min(), target_q.max()], [target_q.min(), target_q.max()], linestyle="--")
    axis_qq.set_title("QQ plot")
    axis_qq.set_xlabel("Observed quantiles")
    axis_qq.set_ylabel("Predicted quantiles")
    figures["plots/qq_plot"] = figure_qq

    figure_spatial, axis_spatial = plt.subplots(figsize=(5, 4))
    coords = batch.spatial_coords[0][batch.mask[0]].detach().cpu().numpy()
    axis_spatial.scatter(coords[:, 1], coords[:, 0], s=12, alpha=0.7)
    axis_spatial.set_title("Spatial event density")
    axis_spatial.set_xlabel("Longitude")
    axis_spatial.set_ylabel("Latitude")
    figures["plots/spatial_density"] = figure_spatial

    return figures