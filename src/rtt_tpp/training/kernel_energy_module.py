"""Training the energy parametrisation of the backward score.

Same statistical setup as :class:`~rtt_tpp.training.janossy_regression_module.
JanossyRegressionModule` -- same forward noising, same birth/death query split,
same targets, same losses, same metrics -- with one thing swapped: instead of a
GNN emitting log f^* directly, the prediction comes from an energy difference,

    log b_theta(t, x, eta) = H_theta(t, eta) - H_theta(t, eta u {x}),
    H_theta(t, eta) = -log det( k_theta(t, eta) + D_{t,eta} ).

See :mod:`rtt_tpp.models.kernel_energy` for why (cocycle and heredity hold by
construction, the birth and death branches are the same function rather than
two heads, and the class contains the Ginibre solution exactly).

Because only ``predict_from_pairs`` differs, the comparison between the two
parametrisations is clean: any difference in ``val/oracle_rel`` is attributable
to the hypothesis class, not to a different data pipeline.

A note on the query point. Both branches use the *same* call,
``f_star(t, context, x)``: for a death query the context handed over is already
eta \\ {x}, so the birth formula evaluated there is by definition
f^*(t, x, eta \\ {x}). The ``f_star_reduced`` shortcut in the model exists only
to get all |eta| of them from one factorisation at sampling time; the two agree
identically, which is the point of the parametrisation and is pinned by a test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rtt_tpp.models.kernel_energy import KernelEnergyScore
from rtt_tpp.training.janossy_regression_module import JanossyRegressionModule


class KernelEnergyRegressionModule(JanossyRegressionModule):
    """Lightning module for :class:`~rtt_tpp.models.kernel_energy.KernelEnergyScore`."""

    def __init__(self, model: KernelEnergyScore, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, *args, **kwargs)
        if not isinstance(model, KernelEnergyScore):
            raise TypeError(
                "KernelEnergyRegressionModule expects a KernelEnergyScore; "
                f"got {type(model).__name__}"
            )
        if not np.isclose(model.sigma, self.sigma_uniform):
            raise ValueError(
                f"model sigma {model.sigma:g} disagrees with the module's "
                f"{self.sigma_uniform:g}: the Poisson part D of the energy is a "
                "known quantity and must match the forward noising, or the "
                "learned kernel will silently absorb the mismatch"
            )

    # ------------------------------------------------------------------
    # Pairs -> padded point sets
    # ------------------------------------------------------------------

    def pairs_to_tensors(
        self, pairs: list[dict[str, Any]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(t, context, context_mask, query) with contexts right-padded.

        Padded slots are masked out of the Gram matrix, so a batch may mix
        configuration sizes freely; the model's output is invariant to the
        padding (pinned by a test).
        """
        param_dtype = next(
            (p.dtype for p in self.model.parameters() if p.is_floating_point()),
            torch.float32,
        )
        B = len(pairs)
        n_max = max(1, max(len(p["context"]) for p in pairs))

        context = torch.zeros(B, n_max, 2, device=device, dtype=param_dtype)
        mask = torch.zeros(B, n_max, device=device, dtype=torch.bool)
        query = torch.zeros(B, 2, device=device, dtype=param_dtype)
        t = torch.zeros(B, device=device, dtype=param_dtype)

        for i, pair in enumerate(pairs):
            ctx = np.asarray(pair["context"], dtype=np.complex128)
            n = int(ctx.shape[0])
            if n:
                context[i, :n, 0] = torch.as_tensor(ctx.real, dtype=param_dtype, device=device)
                context[i, :n, 1] = torch.as_tensor(ctx.imag, dtype=param_dtype, device=device)
                mask[i, :n] = True
            x = complex(pair["x"])
            query[i, 0] = float(x.real)
            query[i, 1] = float(x.imag)
            t[i] = float(pair["t"])

        return t, context, mask, query

    # ------------------------------------------------------------------
    # The one method that differs from the GNN parametrisation
    # ------------------------------------------------------------------

    def predict_from_pairs(
        self,
        pairs: list[dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        del dtype  # the model's own parameter dtype governs
        t, context, mask, query = self.pairs_to_tensors(pairs, device)
        f = self.model.f_star(t, context, mask, query[:, None, :])[:, 0]
        return torch.log(f.clamp_min(self.ratio_eps)).to(torch.float32)
