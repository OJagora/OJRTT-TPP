from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from rtt_tpp.evaluation.base import BaseEvaluator
from rtt_tpp.types import EventBatch


class TPPEvaluator(BaseEvaluator):
    def evaluate(self, batch: EventBatch, outputs: dict[str, Any]) -> dict[str, float]:
        target_inter_arrivals = batch.inter_arrivals[batch.mask].detach().cpu().numpy()
        predicted_inter_arrivals = outputs.get("denoised_inter_arrivals")
        if predicted_inter_arrivals is None:
            predicted_flat = np.zeros_like(target_inter_arrivals)
        else:
            predicted_flat = predicted_inter_arrivals[batch.mask].detach().cpu().numpy()

        wasserstein = float(wasserstein_distance(target_inter_arrivals, predicted_flat))
        intensity_mae = float(np.mean(np.abs(target_inter_arrivals - predicted_flat)))
        nll = float(outputs.get("nll", np.nan))

        return {
            "nll": nll,
            "intensity_mae": intensity_mae,
            "wasserstein_inter_arrival": wasserstein,
            "qq_abs_mean": self._qq_abs_mean(target_inter_arrivals, predicted_flat),
        }

    def _qq_abs_mean(self, observed: np.ndarray, predicted: np.ndarray) -> float:
        if observed.size == 0 or predicted.size == 0:
            return float("nan")
        observed_q = np.quantile(observed, np.linspace(0.05, 0.95, 19))
        predicted_q = np.quantile(predicted, np.linspace(0.05, 0.95, 19))
        return float(np.mean(np.abs(observed_q - predicted_q)))


def negative_log_likelihood_from_log_intensity(
    log_intensity: torch.Tensor, inter_arrivals: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    masked_log_intensity = log_intensity[mask]
    masked_inter_arrivals = inter_arrivals[mask]
    return -(masked_log_intensity - masked_inter_arrivals).mean()
