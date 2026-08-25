"""
backward_simulation.py
======================
Implements the backward Ginibre-Glauber process (thinning-based).

Backward rates:
    b_bar_t(x, η) = (1−e^{−t})σ(x) + E_{I~Π}[δ_t(x,I)  | X_t=η]
    d_bar_t(x, η) = σ(x) / [(1−e^{−t})σ(x) + E_{I~Π}[δ_t(x,I) | X_t=η\{x}]]

CORRECTION (σ in the death rate).  The forward process kills each point at
rate 1 and gives birth at rate σ(x)dx.  Reversing a birth-death process
exchanges the two: the backward birth rate is (forward death rate) × the
Papangelou intensity c_t(x,η) of q_t, i.e. 1 · c_t(x,η); the backward death
rate is (forward birth rate) / c_t(x,η\{x}), i.e. σ(x) / c_t(x,η\{x}).  The
earlier code dropped the σ(x) factor, which is 1 only if the reference Poisson
has unit intensity — here σ = N/(πR²) = 1/π on D(0,√N), so every death rate
was inflated by a factor π.  This is the (2.5) vs (2.9) discrepancy in the
notes; the reversal argument settles it in favour of (2.5).

An exact scorer is available: see ``make_oracle_backward_score_fn`` below and
``rtt_tpp.noising.oracle``.  Run the identical sampler with it to obtain
ground-truth backward dynamics.

where
    δ_t(x,I) = det_α_t(Jan_{I∪{x}}) / det_α_t(Jan_I)   (α-det ratio, eq 3.1)
    σ(x)     = N/(π R²)  uniform Poisson intensity on D(0,R)
    Π = π_{X_t, t}  the MCMC subset distribution from page 4

Score can be provided by:
    - The trained ScoreGNN  (fast, used during generation)

One thinning_backward: inhomogeneous thinning (Ogata/Lewis-Shedler)

KEY OPTIMISATION (vs original):
    Original: ~2*(n_birth_proposals + |η|) separate batch=1 GNN forward passes per
              thinning step, each paying full CUDA kernel-launch overhead.
    New:      2 batched GNN forward passes per step (one at time t, one at t_new).
              Additional win: graph construction is fully vectorised with NumPy
              instead of Python for-loops.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from rtt_tpp.janossy_graph import NODE_FEAT_DIM, build_adjacency, build_edge_features, build_node_features
from rtt_tpp.noising.janossy_core import GinibreDisk
from rtt_tpp.noising.oracle import GinibreOracle, OracleScoreFn, make_oracle_score_fn
from rtt_tpp.models.janossy_gnn_predictor import JanossyGNNPredictor


# ─────────────────────────────────────────────────────────────────────────────
# Types
# ─────────────────────────────────────────────────────────────────────────────

# A score function: (gd, eta, x, t, is_death) → E[δ_t(x,I)|X_t=eta]   (scalar ≥ 0)
ScoreFn = Callable[[GinibreDisk, np.ndarray, complex, float, bool], float]

# Trajectory record
@dataclass
class Trajectory:
    times:  List[float]       = field(default_factory=list)   # backward time stamps
    configs: List[np.ndarray] = field(default_factory=list)   # point configs at each time
    events: List[str]         = field(default_factory=list)   # 'birth'/'death'/'none'

    def append(self, t, eta, event):
        self.times.append(t)
        self.configs.append(eta.copy())
        self.events.append(event)


@dataclass
class TimingStats:
    """Accumulate runtime measurements for the backward sampler."""

    step_loop: float = 0.0
    candidate_sampling: float = 0.0
    step1_rate_estimate: float = 0.0
    step2_majorant: float = 0.0
    step3_waiting_time: float = 0.0
    step5_acceptance: float = 0.0
    step6_event_selection: float = 0.0
    score_total: float = 0.0
    score_graph: float = 0.0
    score_model: float = 0.0
    score_calls: int = 0


def _format_timing_report(stats: TimingStats, n_steps: int) -> str:
    if n_steps <= 0:
        return ""

    def avg_ms(value: float) -> float:
        return 1000.0 * value / n_steps

    avg_score = 1000.0 * stats.score_total / max(stats.score_calls, 1)
    avg_graph = 1000.0 * stats.score_graph / max(stats.score_calls, 1)
    avg_model = 1000.0 * stats.score_model / max(stats.score_calls, 1)

    return (
        "  [timing] "
        f"step={avg_ms(stats.step_loop):.2f}ms  "
        f"cand={avg_ms(stats.candidate_sampling):.2f}ms  "
        f"step1={avg_ms(stats.step1_rate_estimate):.2f}ms  "
        f"step2={avg_ms(stats.step2_majorant):.2f}ms  "
        f"step3={avg_ms(stats.step3_waiting_time):.2f}ms  "
        f"step5={avg_ms(stats.step5_acceptance):.2f}ms  "
        f"step6={avg_ms(stats.step6_event_selection):.2f}ms  "
        f"score={avg_score:.2f}ms/call  "
        f"graph={avg_graph:.2f}ms/call  "
        f"model={avg_model:.2f}ms/call"
    )


# ─────────────────────────────────────────────────────────────────────────────
# σ: Poisson intensity
# ─────────────────────────────────────────────────────────────────────────────

def sigma(x: complex, N: int, R: float) -> float:
    """Uniform intensity σ(x) = N/(π R²) inside D(0,R), else 0."""
    return float(N / (np.pi * R**2)) if abs(x) <= R else 0.0


def sigma_arr(pts: np.ndarray, N: int, R: float) -> np.ndarray:
    return np.where(np.abs(pts) <= R, N / (np.pi * R**2), 0.0)


def sample_poisson_config(N: int, R: float,
                          rng: np.random.Generator) -> np.ndarray:
    """
    Sample Poi(σ) on D(0,R): total count ~ Poi(N), locations uniform.
    Starting configuration for the backward process.
    """
    n = rng.poisson(N)
    if n == 0:
        return np.array([], dtype=complex)
    r = R * np.sqrt(rng.random(n))
    theta = 2 * np.pi * rng.random(n)
    return r * np.exp(1j * theta)


def sample_uniform_disk(R: float, rng: np.random.Generator) -> complex:
    """Sample one point uniformly in D(0,R)."""
    r = R * np.sqrt(rng.random())
    return r * np.exp(1j * 2 * np.pi * rng.random())


# ─────────────────────────────────────────────────────────────────────────────
# Graph construction — vectorised helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fill_graph_into_batch(
    node_feats: torch.Tensor,   # (B, max_eta+1, 7)  — pre-allocated output
    edge_feats: torch.Tensor,   # (B, max_eta+1, max_eta+1, 3)
    adj:        torch.Tensor,   # (B, max_eta+1, max_eta+1)
    query_idxs: torch.Tensor,   # (B,) long
    batch_idx:  int,
    gd:         GinibreDisk,
    context:    np.ndarray,
    x:          complex,
    t:          float,
    is_death:   bool,
    max_eta:    int,
) -> None:
    """
    Fill slot ``batch_idx`` of the pre-allocated batch tensors.

    Graph construction is fully vectorised with NumPy (no Python for-loops),
    saving significant time compared to the original scalar loop.
    """
    if len(context) > max_eta:
        dists = np.abs(context - x)
        idx = np.argpartition(dists, max_eta)[:max_eta]
        context = context[idx]

    all_pts = np.append(context, x)          # shape (n_real,)
    n_real  = len(all_pts)
    q_idx   = n_real - 1

    K_mat = gd.kernel_matrix(all_pts)        # (n_real, n_real) complex

    # ── Node features (vectorised) ──────────────────────────────────────────
    node_np = build_node_features(
        points=all_pts,
        kernel_matrix=K_mat,
        t=t,
        is_query_idx=q_idx,
        is_death=is_death,
        node_feat_dim=NODE_FEAT_DIM,
    )
    node_feats[batch_idx, :n_real, :] = torch.from_numpy(node_np)

    # ── Edge features (vectorised) ──────────────────────────────────────────
    # [Re(K[a,b]), Im(K[a,b]), |K[a,b]|]  for a≠b, zeros on diagonal
    edge_np = build_edge_features(K_mat)
    edge_feats[batch_idx, :n_real, :n_real, :] = torch.from_numpy(edge_np)

    # ── Adjacency (fully connected, no self-loops) ──────────────────────────
    adj_np = build_adjacency(n_real)
    adj[batch_idx, :n_real, :n_real] = torch.from_numpy(adj_np)

    query_idxs[batch_idx] = q_idx


def _build_janossy_graph(
    gd: GinibreDisk,
    context: np.ndarray,
    x: complex,
    t: float,
    is_death: bool,
    max_eta: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Build a single-sample graph batch (kept for backward-compat / diagnostics).

    Internally delegates to the vectorised helper.
    """
    B = 1
    node_feats = torch.zeros((B, max_eta + 1, NODE_FEAT_DIM),      device=device, dtype=torch.float32)
    edge_feats = torch.zeros((B, max_eta + 1, max_eta + 1, 3),     device=device, dtype=torch.float32)
    adj        = torch.zeros((B, max_eta + 1, max_eta + 1),        device=device, dtype=torch.float32)
    query_idxs = torch.zeros(B,                                     device=device, dtype=torch.long)

    _fill_graph_into_batch(
        node_feats, edge_feats, adj, query_idxs,
        batch_idx=0,
        gd=gd, context=context, x=x, t=t, is_death=is_death, max_eta=max_eta,
    )
    return {
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "adj":        adj,
        "query_idx":  query_idxs,
    }


def _build_janossy_graph_batch(
    gd: GinibreDisk,
    queries: list[tuple[np.ndarray, complex, float, bool]],
    max_eta: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Build a batched graph for *multiple* queries in one shot.

    Parameters
    ----------
    queries : list of (context, x, t, is_death) tuples
        - context  : current point configuration (may be clipped to max_eta)
        - x        : the query point
        - t        : backward time
        - is_death : True → death query (context = η \ {x})

    Returns
    -------
    Dict of tensors with leading batch dimension B = len(queries).
    """
    B = len(queries)
    # Allocate on CPU first, then transfer once — avoids many small GPU transfers.
    node_feats = torch.zeros((B, max_eta + 1, NODE_FEAT_DIM),   dtype=torch.float32)
    edge_feats = torch.zeros((B, max_eta + 1, max_eta + 1, 3), dtype=torch.float32)
    adj        = torch.zeros((B, max_eta + 1, max_eta + 1),    dtype=torch.float32)
    query_idxs = torch.zeros(B,                                 dtype=torch.long)

    for i, (context, x, t, is_death) in enumerate(queries):
        _fill_graph_into_batch(
            node_feats, edge_feats, adj, query_idxs,
            batch_idx=i,
            gd=gd, context=context, x=x, t=t, is_death=is_death, max_eta=max_eta,
        )

    return {
        "node_feats": node_feats.to(device),
        "edge_feats": edge_feats.to(device),
        "adj":        adj.to(device),
        "query_idx":  query_idxs.to(device),
    }


# ─────────────────────────────────────────────────────────────────────────────
# GNN-based score adapter
# ─────────────────────────────────────────────────────────────────────────────

class GNNScoreAdapter:
    """
    Wraps a trained JanossyGNNPredictor as both:
      - a single-query ScoreFn (``__call__``) for backward-compat / diagnostics
      - a *batched* scorer (``batch_scores``) used by the thinning loop

    The model outputs log f^*(t, x, eta), and this adapter converts back to
    score space with exp() before returning values to the rate formulas.
    """

    def __init__(
        self,
        model: "JanossyGNNPredictor",
        max_eta: int,
        device: torch.device,
        verbose: bool = False,
        timing_stats: Optional[TimingStats] = None,
    ) -> None:
        self.model        = model.eval().to(device)
        self.max_eta      = max_eta
        self.device       = device
        self.verbose      = verbose
        self.timing_stats = timing_stats
        self._call_count  = 0
        self._score_samples: list[float] = []
        self._first_call  = True

    # ── Single-query API (backward-compat) ────────────────────────────────

    def __call__(
        self,
        gd: GinibreDisk,
        eta: np.ndarray,
        x: complex,
        t: float,
        is_death: bool = False,
    ) -> float:
        """Score a single (eta, x, t) query.  Kept for diagnostics / rate checks."""
        if self._first_call:
            self._first_call = False
            print(f"  [debug] score_fn device: {self.device}  "
                  f"model device: {next(self.model.parameters()).device}")

        graph_t0 = perf_counter()
        batch    = _build_janossy_graph(gd, eta, x, t, is_death, self.max_eta, self.device)
        graph_dt = perf_counter() - graph_t0

        model_t0 = perf_counter()
        with torch.no_grad():
            log_score = float(self.model(batch).item())
            score = float(np.exp(log_score))
        model_dt = perf_counter() - model_t0

        if self.timing_stats is not None:
            self.timing_stats.score_total  += graph_dt + model_dt
            self.timing_stats.score_graph  += graph_dt
            self.timing_stats.score_model  += model_dt
            self.timing_stats.score_calls  += 1

        self._call_count += 1
        if self.verbose and self._call_count <= 20:
            self._score_samples.append(score)
            if self._call_count % 5 == 0:
                avg = float(np.mean(self._score_samples))
                print(
                    f"  [gnn_score] sample={score:.6f} avg={avg:.6f} "
                    f"graph={1000*graph_dt:.2f}ms model={1000*model_dt:.2f}ms"
                )
        return max(score, 0.0)

    # ── Batched API (used by thinning loop) ───────────────────────────────

    def batch_scores(
        self,
        gd: GinibreDisk,
        queries: list[tuple[np.ndarray, complex, float, bool]],
    ) -> np.ndarray:
        """
        Score *all* (context, x, t, is_death) queries in a single forward pass.

        Parameters
        ----------
        queries : list of (context, x, t, is_death)

        Returns
        -------
        scores : np.ndarray, shape (len(queries),), clipped to ≥ 0
        """
        if len(queries) == 0:
            return np.array([], dtype=np.float32)

        graph_t0 = perf_counter()
        batch    = _build_janossy_graph_batch(gd, queries, self.max_eta, self.device)
        graph_dt = perf_counter() - graph_t0

        model_t0 = perf_counter()
        with torch.no_grad():
            log_scores = self.model(batch).cpu().numpy().ravel()   # (B,)
            scores = np.exp(log_scores)
        model_dt = perf_counter() - model_t0

        if self.timing_stats is not None:
            n = len(queries)
            self.timing_stats.score_total += graph_dt + model_dt
            self.timing_stats.score_graph += graph_dt
            self.timing_stats.score_model += model_dt
            self.timing_stats.score_calls += n   # count individual "logical" calls

        return np.maximum(scores, 0.0)


def make_gnn_score_fn(
    model,
    max_eta: int,
    device: str = "cpu",
    verbose: bool = False,
    timing_stats: Optional[TimingStats] = None,
) -> GNNScoreAdapter:
    """Wrap a trained JanossyGNNPredictor as a :class:`GNNScoreAdapter`."""
    return GNNScoreAdapter(
        model=model,
        max_eta=max_eta,
        device=torch.device(device),
        verbose=verbose,
        timing_stats=timing_stats,
    )


def make_oracle_backward_score_fn(
    gd: GinibreDisk,
    N: int,
    t_min: float = 1.0e-2,
) -> OracleScoreFn:
    """Exact score function: no network, no Monte Carlo.

    Running :func:`thinning_backward` with this scorer produces the *ground
    truth* backward dynamics of the Ginibre-Glauber diffusion, which is what
    makes the Ginibre experiment an oracle: same sampler, same thinning scheme,
    same t_min, the only difference being an exact score.  Any gap between
    these samples and those of a trained model is then attributable to the
    learned score alone.

    ``t_min`` should match the ``thinning_backward`` stopping time: the finite
    Ginibre ensemble is a projection DPP and the Janossy kernel diverges at
    t = 0 (see :mod:`rtt_tpp.noising.oracle`).
    """
    return make_oracle_score_fn(gd, n_points=N, t_min=t_min)


def load_gnn_score_fn(
    checkpoint_path: str | Path,
    max_eta: int,
    device: str = "cpu",
    timing_stats: Optional[TimingStats] = None,
    hidden_dim: Optional[int] = None,
    num_layers: Optional[int] = None,
) -> GNNScoreAdapter:
    """Load a trained Janossy GNN checkpoint and wrap it as a :class:`GNNScoreAdapter`."""
    print(f"  [debug] torch.cuda.is_available() = {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  [debug] torch.cuda.device_count() = {torch.cuda.device_count()}")
        print(f"  [debug] cuda device name = {torch.cuda.get_device_name(0)}")

    ckpt = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model_state = {
        key.replace("model.", "", 1): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }

    # Infer the architecture from the checkpoint rather than hard-coding it:
    # hidden_dim and num_layers were pinned at 128/4 here, so any run trained
    # at another width failed to load with a wall of shape mismatches.
    if hidden_dim is None:
        w = model_state.get("readout.0.weight")
        if w is None:
            raise KeyError("checkpoint has no readout.0.weight; cannot infer hidden_dim")
        hidden_dim = int(w.shape[0])
    if num_layers is None:
        idxs = {
            int(k.split(".")[1])
            for k in model_state
            if k.startswith("layers.") and k.split(".")[1].isdigit()
        }
        num_layers = (max(idxs) + 1) if idxs else 4

    model = JanossyGNNPredictor(
        node_in_dim=NODE_FEAT_DIM,
        edge_in_dim=3,
        hidden_dim=int(hidden_dim),
        num_layers=int(num_layers),
    )
    model.load_state_dict(model_state)
    print(
        f"  [debug] loaded checkpoint into JanossyGNNPredictor("
        f"node_in_dim={NODE_FEAT_DIM}, hidden_dim={hidden_dim}, num_layers={num_layers})"
    )
    return make_gnn_score_fn(
        model,
        max_eta=max_eta,
        device=device,
        verbose=True,
        timing_stats=timing_stats,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Backward rates
# ─────────────────────────────────────────────────────────────────────────────

def birth_rate(gd: GinibreDisk, eta: np.ndarray, x: complex,
               t: float, N: int, R: float,
               score_fn: ScoreFn) -> float:
    """
    b_bar_t(x, η) = (1−e^{−t})σ(x) + E[δ_t(x,I)|X_t=η]
    """
    free    = (1.0 - np.exp(-t)) * sigma(x, N, R)
    learned = score_fn(gd, eta, x, t, False)
    return float(free + max(learned, 0.0))


def death_rate(gd: GinibreDisk, eta: np.ndarray, x: complex,
               t: float, N: int, R: float,
               score_fn: ScoreFn) -> float:
    """
    d_bar_t(x, η) = σ(x) / [(1−e^{−t})σ(x) + E[δ_t(x,I)|X_t=η\\{x}]]

    See the module docstring for the σ(x) numerator (it is *not* 1 here).
    """
    if len(eta) == 0 or x not in eta:
        return 0.0
    eta_minus = eta[eta != x]
    sig   = sigma(x, N, R)
    free  = (1.0 - np.exp(-t)) * sig
    learned = score_fn(gd, eta_minus, x, t, True)
    denom = free + max(learned, 0.0)
    return sig / denom if denom > 1e-30 else 0.0


def _compute_all_rates_batched(
    gd:        GinibreDisk,
    score_fn,          # anything exposing .batch_scores (GNNScoreAdapter, OracleScoreFn)
    eta:       np.ndarray,
    cands:     np.ndarray,
    t:         float,
    N:         int,
    R:         float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute birth rates for all candidates and death rates for all η points
    using a **single** batched GNN forward pass.

    Returns
    -------
    b_vals : (n_cands,)   birth rate at each candidate location
    d_vals : (|η|,)       death rate for each existing point
    """
    one_minus_et = 1.0 - np.exp(-t)

    # ── assemble queries ──────────────────────────────────────────────────
    # Birth queries: context = eta, query = cand_i, is_death = False
    birth_queries: list[tuple[np.ndarray, complex, float, bool]] = [
        (eta, x, t, False) for x in cands
    ]
    # Death queries: context = eta \ {z_i}, query = z_i, is_death = True
    death_queries: list[tuple[np.ndarray, complex, float, bool]] = [
        (eta[eta != z], z, t, True) for z in eta
    ]

    all_queries = birth_queries + death_queries     # length = n_cands + |eta|

    # ── ONE forward pass ─────────────────────────────────────────────────
    all_scores = score_fn.batch_scores(gd, all_queries)   # (n_cands + |eta|,)

    n_cands = len(cands)
    birth_scores = all_scores[:n_cands]
    death_scores = all_scores[n_cands:]

    # ── birth rates: b_bar = (1-e^{-t}) σ(x) + score ────────────────────
    free_births = one_minus_et * sigma_arr(cands, N, R).astype(np.float32)
    b_vals      = free_births + birth_scores                # already ≥ 0

    # ── death rates: d_bar = σ(z) / ((1-e^{-t}) σ(z) + score) ──────────
    if len(eta) > 0:
        sig_eta     = sigma_arr(eta, N, R).astype(np.float64)
        free_deaths = one_minus_et * sig_eta
        denoms      = free_deaths + death_scores
        d_vals      = np.where(denoms > 1e-30, sig_eta / np.maximum(denoms, 1e-30), 0.0)
    else:
        d_vals = np.array([], dtype=np.float32)

    return b_vals, d_vals


def all_rates(gd: GinibreDisk, eta: np.ndarray,
              t: float, N: int, R: float,
              score_fn: ScoreFn,
              birth_locs: np.ndarray) -> Dict:
    """
    Compute all rates at once for a fixed configuration η.
    Uses batched GNN call when score_fn is a GNNScoreAdapter,
    falls back to per-point evaluation otherwise.

    Returns dict with keys:
        'birth_rates'  : array (n_locs,)
        'death_rates'  : array (|η|,)
        'total_birth'  : float
        'total_death'  : float
        'total'        : float
    """
    area = np.pi * R**2
    if hasattr(score_fn, "batch_scores"):
        b, d = _compute_all_rates_batched(gd, score_fn, eta, birth_locs, t, N, R)
    else:
        b = np.array([birth_rate(gd, eta, x, t, N, R, score_fn) for x in birth_locs])
        d = np.array([death_rate(gd, eta, z, t, N, R, score_fn) for z in eta]) \
            if len(eta) > 0 else np.array([])

    total_birth = float(b.mean() * area) if len(b) > 0 else 0.0
    total_death = float(d.sum())         if len(d) > 0 else 0.0

    return {
        "birth_rates":  b,
        "death_rates":  d,
        "birth_locs":   birth_locs,
        "total_birth":  total_birth,
        "total_death":  total_death,
        "total":        total_birth + total_death,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Strategy B: Inhomogeneous thinning (Ogata / Lewis-Shedler)
# ─────────────────────────────────────────────────────────────────────────────

def thinning_backward(
    gd: GinibreDisk,
    score_fn,                        # GNNScoreAdapter (or any legacy ScoreFn)
    T: float,
    N: int,
    R: float,
    majorant_scale: float = 2.0,
    n_birth_proposals: int = 100,
    dt_max: float = 0.05,
    max_steps: Optional[int] = None,
    t_min: float = 1.0e-6,
    progress_every: Optional[int] = None,
    timing_every: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    record_trajectory: bool = False,
) -> Tuple[np.ndarray, Optional[Trajectory]]:
    """
    Inhomogeneous thinning backward simulation (Ogata 1981 method).

    Algorithm:
      While t > 0:
        1. Estimate total rate Λ(t,η) via MC over birth proposals + Σ deaths.
        2. Set majorant Λ̄ = majorant_scale · Λ(t,η)  (≥ Λ over [t−Δ, t]).
        3. Draw waiting time τ ~ Exp(Λ̄).
        4. If t − τ < 0: stop.
        5. Accept event at t−τ with prob Λ(t−τ,η)/Λ̄.
        6. If accepted: sample event type proportionally to individual rates.
        7. Update t ← t−τ, update η if event occurred.

    GNN calls per step (original vs optimised)
    ------------------------------------------
    Original : 2 × (n_birth_proposals + |η|)   individual batch-1 forward passes
    Optimised: 2                                 batched forward passes
    """
    # Any scorer exposing .batch_scores gets the batched path: the trained GNN
    # (one forward pass per step) and the exact oracle (one matrix factorisation
    # per step, since OracleScoreFn groups its queries by configuration).
    use_batched = hasattr(score_fn, "batch_scores")

    # The exact scorer refuses to evaluate below its own t_min (the Janossy
    # kernel of a projection DPP diverges at t = 0); honour it here rather than
    # blowing up mid-trajectory.
    _oracle = getattr(score_fn, "oracle", None)
    if _oracle is not None:
        t_min = max(float(t_min), float(_oracle.t_min))

    if rng is None:
        rng = np.random.default_rng()

    area         = np.pi * R**2
    timing_stats = TimingStats()
    report_every = timing_every if timing_every is not None else progress_every

    # Start from Poisson at t=T
    eta  = sample_poisson_config(N, R, rng)
    t    = T
    traj = Trajectory() if record_trajectory else None

    if traj:
        traj.append(t, eta, "init")

    step             = 0
    score_diagnostics: dict = {}

    while t > t_min:
        step_t0 = perf_counter()
        step   += 1
        if max_steps is not None and step > max_steps:
            if traj:
                traj.append(t, eta, "max_steps")
            timing_stats.step_loop += perf_counter() - step_t0
            print(f"  Reached max_steps={max_steps}; stopping early at t={t:.4f} with |η|={len(eta)}")
            break

        if progress_every is not None and progress_every > 0 and step % progress_every == 0:
            print(f"  step={step:04d}  t={t:.4f}  |η|={len(eta)}")

            if len(eta) > 0:
                sample_x = sample_uniform_disk(R, rng)
                b_diag   = birth_rate(gd, eta, sample_x, t, N, R, score_fn)
                sample_z = eta[rng.integers(0, len(eta))]
                d_diag   = death_rate(gd, eta, sample_z, t, N, R, score_fn)
                print(f"  [diagnostic] b_bar(sample)={b_diag:.6f}  d_bar(sample)={d_diag:.6f}")
                ratio = d_diag / b_diag if b_diag > 1e-10 else float("inf")
                score_diagnostics[step] = {"b": b_diag, "d": d_diag, "d/b": ratio}

        # ── Step 1: estimate Λ(t, η) ────────────────────────────────────
        cand_t0 = perf_counter()
        cands   = np.array(
            [sample_uniform_disk(R, rng) for _ in range(n_birth_proposals)],
            dtype=complex,
        )
        timing_stats.candidate_sampling += perf_counter() - cand_t0

        rates_t0 = perf_counter()
        if use_batched:
            # ↓ ONE batched forward pass for all births + all deaths at time t
            b_vals, d_vals = _compute_all_rates_batched(
                gd, score_fn, eta, cands, t, N, R
            )
        else:
            b_vals = np.array([birth_rate(gd, eta, x, t, N, R, score_fn) for x in cands])
            d_vals = np.array([death_rate(gd, eta, z, t, N, R, score_fn) for z in eta]) \
                if len(eta) > 0 else np.array([])
        timing_stats.step1_rate_estimate += perf_counter() - rates_t0

        total_b = float(b_vals.mean() * area) if len(b_vals) > 0 else 0.0
        total_d = float(d_vals.sum())          if len(d_vals) > 0 else 0.0
        Lambda  = total_b + total_d
        # (double-add of timer removed from original — was a bug)

        if Lambda < 1e-12:
            timing_stats.step_loop += perf_counter() - step_t0
            break

        # ── Step 2: majorant ─────────────────────────────────────────────
        step2_t0   = perf_counter()
        Lambda_bar = majorant_scale * Lambda
        timing_stats.step2_majorant += perf_counter() - step2_t0

        # ── Step 3: candidate waiting time ───────────────────────────────
        step3_t0 = perf_counter()
        tau      = rng.exponential(1.0 / Lambda_bar)
        # Clamp to t_min, not to 0: the acceptance step below re-evaluates the
        # rates at t_new, so letting t_new fall below the stopping time queries
        # the score outside its valid range (and, with the exact oracle, past
        # the projection-DPP divergence at t = 0). The loop guard alone is not
        # enough -- it only sees t, never t_new.
        tau      = min(tau, dt_max, max(t - t_min, 0.0))
        # max(...) rather than t - tau: rounding in the subtraction can land a
        # few ulps below t_min, which the exact scorer rejects outright.
        t_new    = max(t - tau, t_min)
        timing_stats.step3_waiting_time += perf_counter() - step3_t0

        # ── Step 5: acceptance ───────────────────────────────────────────
        step5_t0 = perf_counter()
        if use_batched:
            # ↓ ONE batched forward pass for all births + all deaths at time t_new
            b2, d2 = _compute_all_rates_batched(
                gd, score_fn, eta, cands, t_new, N, R
            )
        else:
            b2 = np.array([birth_rate(gd, eta, x, t_new, N, R, score_fn) for x in cands])
            d2 = np.array([death_rate(gd, eta, z, t_new, N, R, score_fn) for z in eta]) \
                if len(eta) > 0 else np.array([])

        total_b2 = float(b2.mean() * area) if len(b2) > 0 else 0.0
        total_d2 = float(d2.sum())          if len(d2) > 0 else 0.0
        Lambda2  = total_b2 + total_d2

        accept_prob = min(Lambda2 / Lambda_bar, 1.0)
        t = t_new     # advance time regardless (thinning moves time forward)
        timing_stats.step5_acceptance += perf_counter() - step5_t0

        if rng.random() > accept_prob:
            if traj:
                traj.append(t, eta, "none")
            timing_stats.step_loop += perf_counter() - step_t0
            if report_every is not None and report_every > 0 and step % report_every == 0:
                print(_format_timing_report(timing_stats, step))
            continue

        # ── Step 6: sample event type ────────────────────────────────────
        step6_t0  = perf_counter()
        w_births  = b2 * area / n_birth_proposals   # (n_cands,)
        w_deaths  = d2                               # (|η|,)

        all_weights = np.concatenate([w_births, w_deaths])
        total_w     = all_weights.sum()
        if total_w < 1e-30:
            if traj:
                traj.append(t, eta, "none")
            timing_stats.step_loop += perf_counter() - step_t0
            if report_every is not None and report_every > 0 and step % report_every == 0:
                print(_format_timing_report(timing_stats, step))
            continue

        probs  = all_weights / total_w
        choice = rng.choice(len(all_weights), p=probs)

        n_cands = len(cands)
        if choice < n_cands:
            eta   = np.append(eta, cands[choice])
            event = "birth"
        else:
            eta   = np.delete(eta, choice - n_cands)
            event = "death"
        timing_stats.step6_event_selection += perf_counter() - step6_t0

        if traj:
            traj.append(t, eta, event)

        timing_stats.step_loop += perf_counter() - step_t0

        if report_every is not None and report_every > 0 and step % report_every == 0:
            print(_format_timing_report(timing_stats, step))

    return eta, traj


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: run multiple backward samples
# ─────────────────────────────────────────────────────────────────────────────

def generate_samples(
    gd: GinibreDisk,
    score_fn,
    T: float,
    N: int,
    R: float,
    n_samples: int = 10,
    rng: Optional[np.random.Generator] = None,
    **kwargs,
) -> List[np.ndarray]:
    """
    Generate n_samples approximate Ginibre samples via backward simulation.
    """
    if rng is None:
        rng = np.random.default_rng()

    results = []
    for i in range(n_samples):
        print(f"  Sample {i+1}/{n_samples}...", end="\r")
        eta_final, _ = thinning_backward(gd, score_fn, T, N, R, rng=rng, **kwargs)
        results.append(eta_final)

    print(f"  Generated {n_samples} samples.        ")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Quick demo (ground-truth score, small N)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from rtt_tpp.noising.janossy_core import GinibreDisk
    from rtt_tpp.data.datasets.ginibre import _sample_ginibre_eigenvalues
    import matplotlib.pyplot as plt

    N = 100
    R = np.sqrt(N)
    gd  = GinibreDisk(R=R)
    T   = 5.0
    rng = np.random.default_rng(42)

    print(f"\n[CUDA Diagnostic]")
    print(f"  torch.cuda.is_available() = {torch.cuda.is_available()}")
    try:
        if torch.cuda.is_available():
            print(f"  torch.cuda.device_count() = {torch.cuda.device_count()}")
            print(f"  Current CUDA device = {torch.cuda.current_device()}")
            print(f"  Device name = {torch.cuda.get_device_name()}")
        else:
            print("  ⚠ CUDA not detected by PyTorch")
    except Exception as e:
        print(f"  Error checking CUDA: {e}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nSelected device for demo: {device}")

    # The header promises a ground-truth run, and the oracle delivers one with
    # no checkpoint at all: the backward rates are analytic for a determinantal
    # model. Pass a checkpoint path as argv[1] to run the learned score instead
    # and compare the two under an identical sampler.
    t_min = 1.0e-2
    ckpt_arg = sys.argv[1] if len(sys.argv) > 1 else None
    if ckpt_arg:
        print(f"Loading GNN score function from {ckpt_arg} on {device}...")
        score_fn = load_gnn_score_fn(ckpt_arg, max_eta=30, device=device)
    else:
        print("Using the exact oracle score (pass a checkpoint path to use a model).")
        score_fn = make_oracle_backward_score_fn(gd, N=N, t_min=t_min)

    poisson_start = sample_poisson_config(N, R=R, rng=rng)
    true_ginibre  = _sample_ginibre_eigenvalues(N, rng)

    x       = sample_uniform_disk(R, rng=rng)
    t_check = 1.0
    b = birth_rate(gd, poisson_start, x, t_check, N, R, score_fn=score_fn)
    print(f"\nRate check (|η|={len(poisson_start)}, t={t_check}):")
    print(f"  b_bar({t_check:.1f}) = {b:.4f}")
    if len(poisson_start) > 0:
        d = death_rate(gd, poisson_start, poisson_start[0], t_check, N, R, score_fn=score_fn)
        print(f"  d_bar({t_check:.1f}) = {d:.4f}")

    print("\nRunning thinning backward (demo run with GNN score, recording trajectory)...")
    eta0, traj = thinning_backward(
        gd,
        score_fn,
        T=T,
        N=N,
        R=R,
        n_birth_proposals=100,
        rng=rng,
        record_trajectory=True,
        t_min=t_min,
        dt_max=0.2,
        majorant_scale=1.5,
        max_steps=2000,
        progress_every=50,
    )

    print(f"  Final |η| = {len(eta0)}  (target ≈ {N})")

    # Visualise reverse trajectory from t=T to t=0 with two intermediate snapshots.
    # Desired layout: [t=T] [intermediate 1] [intermediate 2] [t≈0]
    theta = np.linspace(0, 2 * np.pi, 200)

    snapshots = []
    labels = []

    if traj is not None and len(traj.configs) >= 4:
        n = len(traj.configs)
        # pick start (t=T), two intermediates (≈1/3 and 2/3), and final (≈0)
        idx_start = 0
        idx_mid1 = max(1, n // 3)
        idx_mid2 = max(1, (2 * n) // 3)
        idx_final = n - 1

        snapshots = [traj.configs[idx_start], traj.configs[idx_mid1], traj.configs[idx_mid2], traj.configs[idx_final]]
        labels = [f"t={traj.times[idx_start]:.2f}", f"t={traj.times[idx_mid1]:.2f}", f"t={traj.times[idx_mid2]:.2f}", f"t={traj.times[idx_final]:.2f}"]
    else:
        # Fallback: show poisson start, an intermediate (if any), final and target Ginibre
        snapshots = [poisson_start, eta0, true_ginibre]
        labels = ["t=T", "t=0", "Ginibre target"]

    n_plots = len(snapshots)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    for ax, pts, lbl in zip(axes, snapshots, labels):
        if len(pts) == 0:
            ax.set_title(f"{lbl}\n(empty)")
        else:
            ax.scatter(np.real(pts), np.imag(pts), s=20, c='steelblue', alpha=0.85)
            # unit / sampling disk boundary
            ax.plot(np.cos(theta) * R, np.sin(theta) * R, 'k--', linewidth=0.8)
            ax.set_title(lbl, fontsize=28)

        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_aspect('equal')
        # suppress ticks for a cleaner look
        ax.set_xticks([])
        ax.set_yticks([])
        # remove spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

    plt.tight_layout()
    plt.show()