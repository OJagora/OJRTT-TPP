from __future__ import annotations

import numpy as np
import torch

NODE_FEAT_DIM = 22
TIME_EMB_DIM = 16
TIME_EMB_MAX_PERIOD = 10.0


def time_embedding(t: float, dim: int = TIME_EMB_DIM, max_period: float = TIME_EMB_MAX_PERIOD) -> np.ndarray:
    """Return the sinusoidal time embedding used by Janossy graph models."""
    half_dim = dim // 2
    frequencies = np.exp(
        -np.log(max_period)
        * np.arange(0, half_dim, dtype=np.float32)
        / float(half_dim)
    )
    args = float(t) * frequencies
    emb = np.concatenate([np.sin(args), np.cos(args)]).astype(np.float32)
    if dim % 2 == 1:
        emb = np.pad(emb, (0, 1))
    return emb


def build_node_features(
    points: np.ndarray,
    kernel_matrix: np.ndarray,
    t: float,
    is_query_idx: int,
    is_death: bool,
    node_feat_dim: int = NODE_FEAT_DIM,
    time_emb_dim: int = TIME_EMB_DIM,
) -> np.ndarray:
    """Build the shared Janossy node feature matrix for one graph."""
    n_real = len(points)
    feats = np.zeros((n_real, node_feat_dim), dtype=np.float32)
    t_emb = time_embedding(t, dim=time_emb_dim)
    feats[:, 0] = np.real(points)
    feats[:, 1] = np.imag(points)
    feats[:, 2] = np.abs(points) ** 2
    feats[:, 3] = np.real(np.diag(kernel_matrix))
    feats[is_query_idx, 4] = 1.0
    feats[:, 5 : 5 + time_emb_dim] = t_emb
    feats[:, 5 + time_emb_dim] = 1.0 if is_death else 0.0
    return feats


def build_edge_features(kernel_matrix: np.ndarray) -> np.ndarray:
    """Build the shared Janossy edge feature tensor [Re, Im, Abs]."""
    k_sub = kernel_matrix.copy()
    np.fill_diagonal(k_sub, 0.0)
    return np.stack([
        np.real(k_sub).astype(np.float32),
        np.imag(k_sub).astype(np.float32),
        np.abs(k_sub).astype(np.float32),
    ], axis=-1)


def build_adjacency(n_real: int) -> np.ndarray:
    """Build the fully connected adjacency matrix without self-loops."""
    mask = np.ones((n_real, n_real), dtype=np.float32)
    np.fill_diagonal(mask, 0.0)
    return mask


def to_torch_batch(array: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert a NumPy batch tensor to torch without changing dtype."""
    tensor = torch.from_numpy(array)
    return tensor.to(device) if device is not None else tensor