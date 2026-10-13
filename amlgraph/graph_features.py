"""Leakage-safe graph features and the feature sets used by the tabular models.

Every feature here is computed from the transaction graph and the node features only; no function takes labels,
except :func:`neighbour_label_share`, which exists to demonstrate label leakage and is never used by the main
models. Each time step of the Elliptic graph is its own connected component (no edge links two time steps), and
PageRank is computed per time step, so a transaction's features depend only on transactions from its own time step:
nothing from later time steps can leak in. :func:`check_no_future_leakage` verifies this by recomputing the features
on graphs truncated at a time step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from amlgraph.data import AGG_NAMES, LOCAL_NAMES, Elliptic

STRUCTURAL = ["g_in_degree", "g_out_degree", "g_pagerank", "g_two_hop"]


def adjacency(n: int, src: np.ndarray, dst: np.ndarray) -> csr_matrix:
    """Binary directed adjacency matrix with A[src, dst] = 1 (BTC flows from src to dst)."""
    a = csr_matrix((np.ones(len(src), dtype=np.float64), (src, dst)), shape=(n, n))
    a.data[:] = 1.0
    return a


def pagerank(a: csr_matrix, damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """PageRank of a directed graph by power iteration; dangling nodes spread their mass uniformly.

    Returns scores that sum to 1 over the nodes of ``a``.
    """
    n = a.shape[0]
    out_deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, out_deg, out=np.zeros(n), where=out_deg > 0)
    p = (diags(inv) @ a).T.tocsr()  # column-stochastic transition matrix (except dangling columns)
    dangling = out_deg == 0
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        r_new = damping * (p @ r + r[dangling].sum() / n) + (1 - damping) / n
        if np.abs(r_new - r).sum() < tol:
            return r_new
        r = r_new
    return r


def neighbour_mean(a: csr_matrix, x: np.ndarray) -> np.ndarray:
    """Row i = mean of ``x`` over the nodes j with A[i, j] = 1 (zeros where node i has no such neighbour)."""
    deg = np.asarray(a.sum(axis=1)).ravel()
    s = np.asarray(a @ x)
    return np.divide(s, deg[:, None], out=np.zeros_like(s), where=deg[:, None] > 0)


def graph_features(timestep: np.ndarray, src: np.ndarray, dst: np.ndarray, x_local: np.ndarray) -> pd.DataFrame:
    """Structural features plus in-/out-neighbour means of the local features, one row per transaction.

    - ``g_in_degree`` / ``g_out_degree``: number of transactions paying into / receiving from this one.
    - ``g_pagerank``: PageRank inside the node's own time step, times that time step's node count (mean 1).
    - ``g_two_hop``: distinct transactions within two undirected hops, excluding the node itself.
    - ``in_mean_local_k`` / ``out_mean_local_k``: mean local feature k of the funding (in) and receiving (out)
      transactions; 0 when there are none (the degree columns tell the two cases apart).

    Raises ``ValueError`` if an edge links two time steps, because the per-time-step guarantee would then fail.
    """
    if (timestep[src] != timestep[dst]).any():
        raise ValueError("edges between time steps: neighbour aggregates could mix time steps")
    n = len(timestep)
    a = adjacency(n, src, dst)
    in_deg = np.asarray(a.sum(axis=0)).ravel()
    out_deg = np.asarray(a.sum(axis=1)).ravel()
    pr = np.zeros(n)
    for t in np.unique(timestep):
        idx = np.flatnonzero(timestep == t)
        sub = a[idx][:, idx]
        pr[idx] = pagerank(sub) * len(idx)
    u = ((a + a.T) > 0).astype(np.float64)
    within2 = ((u + u @ u) > 0).astype(np.int8)
    two_hop = np.asarray(within2.sum(axis=1)).ravel() - within2.diagonal()
    x = x_local.astype(np.float64)
    in_mean = neighbour_mean(a.T.tocsr(), x)
    out_mean = neighbour_mean(a, x)
    cols = {"g_in_degree": in_deg, "g_out_degree": out_deg, "g_pagerank": pr, "g_two_hop": two_hop}
    df = pd.DataFrame(cols)
    df_in = pd.DataFrame(in_mean, columns=[f"in_mean_{c}" for c in LOCAL_NAMES])
    df_out = pd.DataFrame(out_mean, columns=[f"out_mean_{c}" for c in LOCAL_NAMES])
    return pd.concat([df, df_in, df_out], axis=1).astype(np.float32)


def check_no_future_leakage(d: Elliptic, features: pd.DataFrame, cut_timesteps: list[int]) -> pd.DataFrame:
    """Recompute the graph features on the graph truncated after each cut time step t and compare the rows of t.

    A feature that used information from later time steps would change when they are removed; the maximum absolute
    difference must be 0 (up to float rounding).
    """
    rows = []
    for t in cut_timesteps:
        keep = d.timestep <= t
        sub = d.subset(keep)
        g = graph_features(sub.timestep, sub.src, sub.dst, sub.x_local)
        at_t = sub.timestep == t
        full = features.to_numpy()[keep][at_t]
        diff = float(np.abs(g.to_numpy()[at_t] - full).max())
        rows.append({"cut_timestep": t, "transactions_compared": int(at_t.sum()), "max_abs_difference": diff})
    return pd.DataFrame(rows)


def neighbour_label_share(src: np.ndarray, dst: np.ndarray, y: np.ndarray, known: np.ndarray) -> pd.DataFrame:
    """Share of labelled neighbours (either direction) that are illicit, using the labels where ``known`` is True.

    Only used to demonstrate leakage: with ``known`` covering the test time steps this feature reads test labels.
    """
    n = len(y)
    a = adjacency(n, src, dst)
    u = ((a + a.T) > 0).astype(np.float64)
    lab = (known & (y >= 0)).astype(np.float64)
    ill = (known & (y == 1)).astype(np.float64)
    n_lab = u @ lab
    n_ill = u @ ill
    share = np.divide(n_ill, n_lab, out=np.full(n, -1.0), where=n_lab > 0)  # -1 = no labelled neighbour
    return pd.DataFrame({"nb_labelled": n_lab, "nb_illicit": n_ill, "nb_illicit_share": share}).astype(np.float32)


def feature_sets(d: Elliptic, g: pd.DataFrame) -> dict[str, tuple[np.ndarray, list[str]]]:
    """The four feature sets compared in the project (time step excluded from all of them).

    LF = 93 local features, AF = LF + Elliptic's 72 aggregated features, and "+G" adds the graph features above.
    """
    g_names = list(g.columns)
    g_x = g.to_numpy(np.float32)
    return {
        "LF": (d.x_local, LOCAL_NAMES),
        "AF": (np.hstack([d.x_local, d.x_agg]), LOCAL_NAMES + AGG_NAMES),
        "LF+G": (np.hstack([d.x_local, g_x]), LOCAL_NAMES + g_names),
        "AF+G": (np.hstack([d.x_local, d.x_agg, g_x]), LOCAL_NAMES + AGG_NAMES + g_names),
    }


def feature_group(name: str) -> str:
    """Group of a feature column: local, aggregated (Elliptic), graph structure or neighbour mean."""
    if name.startswith("local_"):
        return "Local"
    if name.startswith("agg_"):
        return "Aggregated (Elliptic)"
    if name in STRUCTURAL:
        return "Graph structure"
    return "Neighbour means"
