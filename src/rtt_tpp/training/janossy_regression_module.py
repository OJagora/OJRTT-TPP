from __future__ import annotations

from typing import Any

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from rtt_tpp.janossy_graph import NODE_FEAT_DIM, TIME_EMB_DIM, build_adjacency, build_edge_features, build_node_features
from rtt_tpp.models.janossy_gnn_predictor import JanossyGNNPredictor
from rtt_tpp.noising.custom import CustomPointProcessNoising
from rtt_tpp.noising.janossy_core import GinibreDisk, sample_one_delta
from rtt_tpp.noising.oracle import GinibreOracle
from rtt_tpp.types import EventBatch


class JanossyRegressionModule(L.LightningModule):
    """Train a query-node GNN to regress f^*(t, x, eta) = E[delta_t(x, I) | X_t=eta].

    TARGET.  f^* is available **in closed form** for this (determinantal)
    model -- it is a Schur complement of the Janossy kernel,

        f^*(t, x, eta) = Jan_t(x,x) - v_x^* (Jan_{t,eta} + D_{t,eta})^{-1} v_x,

    see :mod:`rtt_tpp.noising.oracle`.  ``target_mode="exact"`` (the default)
    regresses against that, which removes the Monte-Carlo variance floor
    entirely; the network then only has to fit a deterministic function.
    ``target_mode="mc"`` keeps the original per-sample target delta_t(x, I),
    I ~ pi_{eta,t}, which is what a general (non-determinantal) model would
    have to use.  Keep it to benchmark the estimator you would actually deploy.

    LOSS.  The original objective was

        L(theta) = E[ ( log f_theta(t, x, X_t) - log delta_t(x, I) )^2 ],

    which is *not* consistent for f^* when the target is a Monte-Carlo draw:
    the minimiser of an L^2 loss in log-space is E[log delta], not
    log E[delta], and the gap is the Jensen bias of a heavy-tailed ratio of
    determinants.  Two ways out, both implemented:

      * ``target_mode="exact"``: the target is already the conditional mean,
        so log-space MSE is legitimate (and better conditioned than raw MSE,
        since f^* spans orders of magnitude over t).
      * ``loss_type="bregman_kl"``: the generalised-KL Bregman divergence
        d(delta, f) = delta log(delta/f) - delta + f.  *Every* Bregman
        divergence has the conditional expectation as its unique minimiser
        (Banerjee, Guo & Wang 2005), so this stays consistent for f^* with a
        noisy target while still penalising relative rather than absolute
        error.  It is the right loss whenever ``target_mode="mc"``.

    ``loss_type="auto"`` picks log_mse for exact targets and bregman_kl for
    Monte-Carlo targets.

    Forward noising follows the Glauber superposition formula
        X_t =d= e^{-t} o X_0 + (1 - e^{-t}) o N_sigma,
    realized inline in numpy per batch item (the padded torch tensor in the
    batch caps capacity at L = N, which is too tight for the Poisson birth
    rate (1 - e^{-t}) sigma(E) when L is close to N).

    Two query types are sampled in each batch:

    BIRTH query  (is_death=False):
        x is sampled uniformly on D(0, R), NOT part of the configuration eta.
        Context = eta.  Target = delta_t(x, I), I ~ pi_{eta, t}.
        Used at simulation time for the birth rate:
            b_bar_t(x, eta) = (1 - e^{-t}) sigma(x) + f_theta(t, x, eta).

    DEATH query  (is_death=True):
        x is sampled from eta (one of the existing points).
        Context = eta \\ {x}.  Target = delta_t(x, I), I ~ pi_{eta\\{x}, t}.
        Used at simulation time for the death rate:
            d_bar_t(x, eta) = 1 / [(1 - e^{-t}) sigma(x) + f_theta(t, x, eta\\{x})].

    The GNN sees the same graph structure in both cases (context cup {x}) with
    x flagged as the query node, and a binary feature signalling birth vs.
    death so the same network can learn the two regimes.

    Node features (22-dim):
        [Re(z), Im(z), |z|^2, K(z, z), is_query, time_emb(16), is_death_query]

    Note: features now use the (untimed) Ginibre kernel K rather than the
    Janossy kernel J_t, which is much better behaved numerically -- the
    correct J_t eigenvalues mu_k(t) = e^{-t} lambda_k / (1 - e^{-t} lambda_k)
    can become very large near t -> 0 or for bulk lambda_k close to 1, and
    were never the recommended GNN feature in the paper.

    Sampling I ~ pi_{eta, t} is done exactly via the L-ensemble algorithm
    (no MCMC, no 2^|eta| enumeration); see ``janossy_core.sample_one_delta``.

    Parameters
    ----------
    death_fraction : float in [0, 1]
        Fraction of batch items trained as death queries.
    sampling_method : {"l_ensemble", "gibbs"}
        How to draw I ~ pi for the per-sample target. Default is the exact
        L-ensemble sampler.
    """

    def __init__(
        self,
        model: JanossyGNNPredictor,
        noising_process: CustomPointProcessNoising,
        optimizer_config: dict[str, Any],
        scheduler_config: dict[str, Any],
        disk_radius: float = 1.0,
        max_config_size: int = 30,
        ratio_eps: float = 1.0e-40,
        death_fraction: float = 0.5,
        sampling_method: str = "l_ensemble",
        target_n_points: int | None = None,
        target_mode: str = "exact",
        loss_type: str = "auto",
        oracle_t_min: float = 1.0e-6,
        log_clamp: float = 20.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.noising_process = noising_process
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config
        self.disk_radius = float(disk_radius)
        self.max_config_size = int(max_config_size)
        self.ratio_eps = float(ratio_eps)
        self.death_fraction = float(death_fraction)
        self.sampling_method = str(sampling_method)

        if target_mode not in ("exact", "mc"):
            raise ValueError(f"target_mode must be 'exact' or 'mc', got {target_mode!r}")
        if loss_type not in ("auto", "log_mse", "bregman_kl"):
            raise ValueError(f"unknown loss_type {loss_type!r}")
        self.target_mode = str(target_mode)
        self.loss_type = "log_mse" if loss_type == "auto" and target_mode == "exact" else (
            "bregman_kl" if loss_type == "auto" else str(loss_type)
        )
        self.oracle_t_min = float(oracle_t_min)
        self.log_clamp = float(log_clamp)

        self.time_emb_dim = TIME_EMB_DIM

        self.gd = GinibreDisk(R=self.disk_radius)

        # sigma is the Poisson reference intensity entering both the forward
        # superposition and the L-ensemble normalization (c_w = (1 - e^{-t}) sigma).
        # For a Ginibre on D(0, R) with target_n_points expected points,
        # sigma = N / (pi R^2).
        if target_n_points is None:
            target_n_points = int(round(np.pi * self.disk_radius ** 2 / np.pi))
        self.target_n_points = int(target_n_points)
        self.sigma_uniform = float(self.target_n_points) / (np.pi * self.disk_radius ** 2)
        self.disk_area = float(np.pi * self.disk_radius ** 2)

        # Exact f^*. Used as the training target when target_mode == "exact",
        # and as a validation diagnostic in every mode: val/oracle_rel is the
        # error against ground truth, not against a noisy sample.
        self.oracle = GinibreOracle(
            self.gd, sigma=self.sigma_uniform, t_min=self.oracle_t_min
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sample_uniform_disk_complex(self, rng: np.random.Generator) -> complex:
        r = self.disk_radius * float(np.sqrt(rng.random()))
        theta = 2.0 * np.pi * float(rng.random())
        return complex(r * np.cos(theta), r * np.sin(theta))

    def _coords_to_complex(self, coords: torch.Tensor, alive_mask: torch.Tensor) -> np.ndarray:
        alive_coords = coords[alive_mask.bool()]
        if alive_coords.numel() == 0:
            return np.zeros(0, dtype=np.complex128)
        alive_np = alive_coords.detach().cpu().numpy()
        return alive_np[:, 0] + 1j * alive_np[:, 1]

    def _select_context_nearest(
        self, pool: np.ndarray, x: complex,
    ) -> np.ndarray:
        """Select up to max_config_size nearest neighbors of x from pool.

        Nearest-neighbor selection ensures the GNN always sees x's local
        neighborhood. This is critical for birth queries where x is sampled
        uniformly on the disk: with random subsampling the 7-30 context
        points are typically far from x, so the GNN has no information about
        local structure and predicts f* ~ 0 everywhere, producing flat
        (uniform) birth rates.
        """
        n = len(pool)
        if n <= self.max_config_size:
            return pool

        dists = np.abs(pool - x)
        k = self.max_config_size
        idx = np.argsort(dists, kind="stable")[:k]
        return pool[idx]



    def _build_single_graph(
        self,
        context: np.ndarray,   # complex (n,)
        x_complex: complex,
        t_val: float,
        is_death: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Padded graph tensors for one (context, query, t) triple.

        Node features (22-dim):
            0: Re(z)
            1: Im(z)
            2: |z|^2
            3: K(z, z)            diagonal of (untimed) Ginibre kernel
            4: is_query            1 for x, 0 for context points
            5: time embedding      16-dim sinusoidal embedding of t
            6: is_death_query      1 for death queries, 0 for birth queries
        Edge features carry K(z, w) (real, imag, abs).
        """
        max_n = self.max_config_size + 1
        all_pts = np.append(context, x_complex)
        n_real = len(all_pts)
        query_idx = n_real - 1

        K_mat = self.gd.kernel_matrix(all_pts)  # (n_real, n_real)

        node_feats = torch.zeros((max_n, NODE_FEAT_DIM), device=device, dtype=dtype)
        edge_feats = torch.zeros((max_n, max_n, 3), device=device, dtype=dtype)
        adj        = torch.zeros((max_n, max_n), device=device, dtype=dtype)

        node_np = build_node_features(
            points=all_pts,
            kernel_matrix=K_mat,
            t=t_val,
            is_query_idx=query_idx,
            is_death=is_death,
            node_feat_dim=NODE_FEAT_DIM,
            time_emb_dim=self.time_emb_dim,
        )
        edge_np = build_edge_features(K_mat)
        adj_np = build_adjacency(n_real)

        node_feats[:n_real] = torch.as_tensor(node_np, device=device, dtype=dtype)
        edge_feats[:n_real, :n_real] = torch.as_tensor(edge_np, device=device, dtype=dtype)
        adj[:n_real, :n_real] = torch.as_tensor(adj_np, device=device, dtype=dtype)

        return {
            "node_feats": node_feats,
            "edge_feats": edge_feats,
            "adj":        adj,
            "query_idx":  torch.tensor(query_idx, device=device, dtype=torch.long),
        }

    # ------------------------------------------------------------------
    # Graph batch + per-sample target
    # ------------------------------------------------------------------

    def _graph_batch_from_pairs(
        self,
        pairs: list[dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Turn training pairs into the batched graph the GNN consumes."""
        node_list, edge_list, adj_list, qidx_list = [], [], [], []
        for pair in pairs:
            graph = self._build_single_graph(
                context=pair["context"],
                x_complex=pair["x"],
                t_val=pair["t"],
                is_death=pair["is_death"],
                device=device,
                dtype=dtype,
            )
            node_list.append(graph["node_feats"])
            edge_list.append(graph["edge_feats"])
            adj_list.append(graph["adj"])
            qidx_list.append(graph["query_idx"])

        return {
            "node_feats": torch.stack(node_list, dim=0),
            "edge_feats": torch.stack(edge_list, dim=0),
            "adj":        torch.stack(adj_list,  dim=0),
            "query_idx":  torch.stack(qidx_list, dim=0),
        }

    def pair_targets(
        self, pairs: list[dict[str, Any]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(training target, exact f^*) on the natural scale, both (B,)."""
        target = torch.tensor(
            [p["target"] for p in pairs], device=device, dtype=torch.float32
        )
        target_oracle = torch.tensor(
            [p["f_exact"] for p in pairs], device=device, dtype=torch.float32
        )
        return target, target_oracle

    def predict_from_pairs(
        self,
        pairs: list[dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """log f_theta for each pair. The one method a parametrisation overrides.

        Everything upstream (forward noising, query sampling, targets) and
        everything downstream (loss, metrics) is shared, so swapping the
        parametrisation changes exactly this.
        """
        return self.model(self._graph_batch_from_pairs(pairs, device, dtype))

    def _build_graph_batch(
        self,
        clean_spatial_coords: torch.Tensor,  # (B, L, 2)
        clean_mask: torch.Tensor,            # (B, L) bool
        t: torch.Tensor,                     # (B,)
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Sample pairs and return (graph batch, target, exact f^*).

        Retained for callers that want the GNN input explicitly; the training
        step goes through ``sample_training_pairs`` + ``predict_from_pairs``
        instead, which is parametrisation-agnostic.
        """
        device = clean_spatial_coords.device
        dtype = clean_spatial_coords.dtype
        pairs = self.sample_training_pairs(clean_spatial_coords, clean_mask, t)
        target, target_oracle = self.pair_targets(pairs, device)
        return self._graph_batch_from_pairs(pairs, device, dtype), target, target_oracle

    def sample_training_pairs(
        self,
        clean_spatial_coords: torch.Tensor,  # (B, L, 2)
        clean_mask: torch.Tensor,            # (B, L) bool
        t: torch.Tensor,                     # (B,)
    ) -> list[dict[str, Any]]:
        """Forward-noise, pick a query point, and compute the target.

        Representation-free on purpose: this is the statistical core of the
        training step -- the forward superposition, the birth/death query
        split, the context truncation and the target -- and it is shared by
        every parametrisation. The GNN turns each pair into a graph; the
        energy model (:mod:`rtt_tpp.training.kernel_energy_module`) turns the
        same pairs into padded point sets. Anything that differs between the
        two below this line would be a confound in their comparison.

        Each entry has keys ``context`` (complex ndarray), ``x`` (complex),
        ``is_death``, ``t``, ``target`` and ``f_exact``.
        """
        B = clean_spatial_coords.shape[0]
        rng = np.random.default_rng()
        pairs: list[dict[str, Any]] = []

        for i in range(B):
            t_val     = float(t[i].item())

            # 1) Forward Glauber noising of the clean configuration via the
            #    shared point-cloud noiser.
            noisy_coords, noisy_alive, _born_mask = self.noising_process.perturb_point_cloud(
                clean_spatial_coords[i : i + 1],
                clean_mask[i : i + 1],
                t[i : i + 1],
                birth_disk_radius=self.disk_radius,
                birth_density=self.sigma_uniform,
                compact=True,
            )
            omega_full = self._coords_to_complex(noisy_coords, noisy_alive)

            # 2) Pick query point x (birth or death) from the full noised
            #    configuration BEFORE context sub-selection, so that the
            #    nearest-neighbor context always surrounds x.
            use_death = (len(omega_full) > 0) and (rng.random() < self.death_fraction)

            # 3.1) Decide birth vs death query.
            if use_death:
                k = int(rng.integers(0, len(omega_full)))
                x_complex = complex(omega_full[k])
                pool = np.delete(omega_full, k)
                is_death = True
            else:
                x_complex = self._sample_uniform_disk_complex(rng)
                pool = omega_full
                is_death = False

            # 3.1) Select nearest neighbors of x as context.
            context = self._select_context_nearest(pool, x_complex)

            # 4) Regression target f^*(t, x, context) = E_{I ~ pi}[delta_t(x, I)].
            #    Closed form: a Schur complement of the Janossy kernel. Costs one
            #    O(|context|^3) SVD, i.e. microseconds at these sizes, and has
            #    zero variance -- unlike the single-draw Monte-Carlo target,
            #    whose noise floor is heavy-tailed (delta is a ratio of
            #    determinants) and never averages out at one draw per pair.
            f_exact = float(
                self.oracle.f_star(context, t_val, np.array([x_complex]))[0]
            )
            if self.target_mode == "exact":
                target_val = max(f_exact, self.ratio_eps)
            else:
                delta_sample, _ = sample_one_delta(
                    gd=self.gd,
                    omega=context,
                    x=x_complex,
                    t=t_val,
                    sigma_uniform=self.sigma_uniform,
                    method=self.sampling_method,
                    rng=rng,
                )
                target_val = max(float(delta_sample), self.ratio_eps)

            pairs.append(
                {
                    "context": context,
                    "x": x_complex,
                    "is_death": is_death,
                    "t": t_val,
                    "target": target_val,
                    "f_exact": max(f_exact, self.ratio_eps),
                }
            )

        return pairs

    # ------------------------------------------------------------------
    # Lightning interface
    # ------------------------------------------------------------------

    def _loss(self, predicted_log: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Loss on log f_theta against a linear-scale target.

        log_mse
            (log f_theta - log target)^2. Consistent for f^* only when the
            target is itself the conditional mean (target_mode="exact"):
            with a noisy target its minimiser is exp(E[log delta]).
        bregman_kl
            d(delta, f) = delta log(delta/f) - delta + f, the generalised-KL
            Bregman divergence. Minimised at f = E[delta] for *any* target
            distribution (Banerjee, Guo & Wang 2005), so it stays consistent
            under Monte-Carlo targets, while weighting relative error -- which
            matters because f^* spans orders of magnitude between t ~ 0 and
            t ~ T and a raw L^2 loss puts all its gradient on large t.
        """
        target = target.clamp_min(1.0e-30)
        if self.loss_type == "log_mse":
            return F.mse_loss(predicted_log, torch.log(target))
        pred = torch.exp(predicted_log.clamp(max=self.log_clamp))
        return (pred - target * predicted_log + target * torch.log(target) - target).mean()

    def _step(
        self, batch: EventBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.noising_process.sample_time(batch.timestamps.shape[0], self.device).to(torch.float32)
        t = torch.clamp(t, min=1e-4)

        pairs = self.sample_training_pairs(
            clean_spatial_coords=batch.spatial_coords,
            clean_mask=batch.mask,
            t=t,
        )
        target, target_oracle = self.pair_targets(pairs, batch.spatial_coords.device)
        predicted_log = self.predict_from_pairs(
            pairs, batch.spatial_coords.device, batch.spatial_coords.dtype
        )
        loss = self._loss(predicted_log, target)
        return loss, predicted_log, target, target_oracle

    def training_step(self, batch: EventBatch, batch_idx: int) -> torch.Tensor:
        del batch_idx
        loss, _, _, _ = self._step(batch)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: EventBatch, batch_idx: int) -> None:
        del batch_idx
        loss, predicted_log, target, target_oracle = self._step(batch)

        predicted = torch.exp(predicted_log.clamp(max=self.log_clamp))
        target_log = torch.log(target.clamp_min(1.0e-30))
        oracle_log = torch.log(target_oracle.clamp_min(1.0e-30))

        mae = F.l1_loss(predicted_log, target_log)
        rel = ((predicted - target).abs() / target.clamp_min(1.0e-8)).mean()

        # The diagnostic that matters: error against the *exact* f^*, not
        # against a noisy draw. In mc mode val/rel is floored by the target
        # variance while val/oracle_rel is not.
        oracle_rel = (
            (predicted - target_oracle).abs() / target_oracle.clamp_min(1.0e-8)
        ).mean()
        oracle_log_mse = F.mse_loss(predicted_log, oracle_log)

        self.log("val/loss",       loss,           prog_bar=True, on_epoch=True)
        self.log("val/mae",        mae,            on_epoch=True)
        self.log("val/rel",        rel,            on_epoch=True)
        self.log("val/oracle_rel", oracle_rel,     prog_bar=True, on_epoch=True)
        self.log("val/oracle_mse", oracle_log_mse, on_epoch=True)

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.optimizer_config["lr"],
            weight_decay=self.optimizer_config["weight_decay"],
        )
        
        # ReduceLROnPlateau scheduler with patience and decay factor
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.scheduler_config.get("plateau_factor", 0.5),
            patience=self.scheduler_config.get("plateau_patience", 10),
            min_lr=self.scheduler_config.get("plateau_min_lr", 1.0e-6),
            # `verbose` was deprecated in torch 2.2 and removed later; passing
            # it raises a TypeError on current versions. Lightning already logs
            # the learning rate via LearningRateMonitor.
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "monitor": "val/loss",
            },
        }