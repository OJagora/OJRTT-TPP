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
from rtt_tpp.types import EventBatch


class JanossyRegressionModule(L.LightningModule):
    """Train a query-node GNN to regress f^*(t, x, eta) = E[delta_t(x, I) | X_t=eta].

    The training target is optimized in log-space with the per-sample paper
    objective (eq. 10) represented as:

        L(theta) = E_{t, X_0, X_t, x, I}[ ( log f_theta(t, x, X_t) - log delta_t(x, I) )^2 ]

    where I is drawn exactly from pi_{X_t, t} via the L-ensemble algorithm
    (Hough et al. 2006; Kulesza-Taskar 2012, Alg. 1) -- pi has the form
    pi(I) ∝ det(L_I) with L_ij = J_t(omega_i, omega_j) / sqrt(c_i c_j),
    c_w = (1 - e^{-t}) sigma(w), so it is exactly an L-ensemble. By the L^2
    projection theorem the minimizer is f^*; in practice we regress log f^*
    against noisy log-delta samples for numerical stability.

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

    def _build_graph_batch(
        self,
        clean_spatial_coords: torch.Tensor,  # (B, L, 2)
        clean_mask: torch.Tensor,            # (B, L) bool
        t: torch.Tensor,                     # (B,)
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Forward-noise each clean config, draw one (x, I) pair, build graph
        and per-sample target log(delta_t(x, I)).
        """
        B = clean_spatial_coords.shape[0]
        device = clean_spatial_coords.device
        dtype  = clean_spatial_coords.dtype

        rng = np.random.default_rng()

        node_list, edge_list, adj_list, qidx_list = [], [], [], []
        target_log = torch.empty(B, device=device, dtype=torch.float32)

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

            # 4) Per-sample paper target: I ~ pi_{context, t} (exact, via the
            #    L-ensemble representation), target = delta_t(x, I). The L^2
            #    projection theorem makes this an unbiased target for f^*
            #    without requiring the 2^|context| sum that would define it.
            delta_sample, _ = sample_one_delta(
                gd=self.gd,
                omega=context,
                x=x_complex,
                t=t_val,
                sigma_uniform=self.sigma_uniform,
                method=self.sampling_method,
                rng=rng,
            )
            target_log[i] = float(np.log(max(delta_sample, self.ratio_eps)))

            # 5) Build graph features for the GNN.
            graph = self._build_single_graph(
                context=context,
                x_complex=x_complex,
                t_val=t_val,
                is_death=is_death,
                device=device,
                dtype=dtype,
            )
            node_list.append(graph["node_feats"])
            edge_list.append(graph["edge_feats"])
            adj_list.append(graph["adj"])
            qidx_list.append(graph["query_idx"])

        graph_batch = {
            "node_feats": torch.stack(node_list,  dim=0),
            "edge_feats": torch.stack(edge_list,  dim=0),
            "adj":        torch.stack(adj_list,   dim=0),
            "query_idx":  torch.stack(qidx_list,  dim=0),
        }

        # Bound extreme targets to keep optimization stable while preserving
        # enough dynamic range for non-constant regression.
        #target_log = target_log.clamp(max=0.5)
        return graph_batch, target_log

    # ------------------------------------------------------------------
    # Lightning interface
    # ------------------------------------------------------------------

    def _step(self, batch: EventBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.noising_process.sample_time(batch.timestamps.shape[0], self.device).to(torch.float32)
        t = torch.clamp(t, min=1e-4)

        graph_batch, target_log = self._build_graph_batch(
            clean_spatial_coords=batch.spatial_coords,
            clean_mask=batch.mask,
            t=t,
        )
        predicted_log = self.model(graph_batch)
        loss = F.mse_loss(predicted_log, target_log)
        return loss, predicted_log, target_log

    def training_step(self, batch: EventBatch, batch_idx: int) -> torch.Tensor:
        del batch_idx
        loss, _, _ = self._step(batch)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch: EventBatch, batch_idx: int) -> None:
        del batch_idx
        loss, predicted_log, target_log = self._step(batch)
        mae = F.l1_loss(predicted_log, target_log)
        predicted = torch.exp(predicted_log)
        target = torch.exp(target_log)
        denom = target.clamp_min(1.0e-8)
        rel = ((predicted - target).abs() / denom).mean()
        self.log("val/loss",   loss, prog_bar=True, on_epoch=True)
        self.log("val/mae",    mae,  on_epoch=True)
        self.log("val/rel",    rel,  on_epoch=True)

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
            verbose=True,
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