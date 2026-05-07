from __future__ import annotations

from typing import TypedDict

import torch
from torch import nn


class JanossyGraphBatch(TypedDict):
    node_feats: torch.Tensor
    edge_feats: torch.Tensor
    adj: torch.Tensor
    query_idx: torch.Tensor


class _JanossyMPLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.msg_net = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_upd = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_upd = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape

        hi = h.unsqueeze(2).expand(B, N, N, d)
        hj = h.unsqueeze(1).expand(B, N, N, d)
        msg = self.msg_net(torch.cat([hi, hj, e], dim=-1))

        agg = (msg * adj.unsqueeze(-1)).sum(dim=2)
        h_new = self.node_upd(torch.cat([h, agg], dim=-1))
        h_new = self.node_norm(h + h_new)

        e_new = self.edge_upd(torch.cat([e, msg], dim=-1))
        e_new = self.edge_norm(e + e_new)

        return h_new, e_new


class JanossyGNNPredictor(nn.Module):
    """GNN predictor for f^*(t, x, eta) = E[delta_t(x, I) | X_t = eta].

    The network returns an unconstrained scalar interpreted as
    log f^*(t, x, eta). Training modules that optimize in log-space can use
    this output directly, while inference code that needs f^* in ratio space
    should apply exp() before plugging it into backward rates

        b_bar_t(x, eta) = (1 - e^{-t}) sigma(x) + f_theta(t, x, eta),
        d_bar_t(x, eta) = 1 / [ (1 - e^{-t}) sigma(x) + f_theta(t, x, eta\\{x}) ].

    The training target may be represented either in ratio space (delta_t)
    or in log-ratio space (log delta_t), depending on the module.
    """

    def __init__(
        self,
        node_in_dim: int = 22,
        edge_in_dim: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([_JanossyMPLayer(hidden_dim) for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, batch: JanossyGraphBatch) -> torch.Tensor:
        node_feats = batch["node_feats"]
        edge_feats = batch["edge_feats"]
        adj = batch["adj"]
        query_idx = batch["query_idx"]

        h = self.node_enc(node_feats)
        e = self.edge_enc(edge_feats)
        for layer in self.layers:
            h, e = layer(h, e, adj)

        B = h.shape[0]
        q_h = h[torch.arange(B, device=h.device), query_idx]
        return self.readout(q_h).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
