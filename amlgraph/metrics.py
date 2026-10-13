"""Illicit-class metrics, per-time-step tables and bootstrap statistics over test time steps."""

from __future__ import annotations

import numpy as np
import pandas as pd


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    """Precision, recall and F1 from counts (0 where undefined)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return p, r, f1


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision-recall curve as average precision (same definition as scikit-learn).

    AP = sum_k (R_k - R_{k-1}) P_k over the distinct score thresholds, highest first.
    """
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score), kind="mergesort")
    s = np.asarray(score)[order]
    tp = np.cumsum(y[order])
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each distinct score
    tp = tp[last]
    precision = tp / (last + 1)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def summary(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Illicit precision, recall, F1 at ``threshold``, average precision and the micro-averaged F1 (accuracy)."""
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    p, r, f1 = prf(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f1, "ap": average_precision(y == 1, score),
            "micro_f1": float((pred == (y == 1)).mean()), "tp": tp, "fp": fp, "fn": fn}


def per_timestep(y: np.ndarray, score: np.ndarray, ts: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Counts, precision, recall, F1 and AP for every time step in ``ts``."""
    rows = []
    for t in np.unique(ts):
        m = ts == t
        s = summary(y[m], score[m], threshold)
        rows.append({"timestep": int(t), "labelled": int(m.sum()), "illicit": int((y[m] == 1).sum()), **s})
    return pd.DataFrame(rows)


def timestep_draws(n_timesteps: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Bootstrap resamples of time-step positions, shape (n_boot, n_timesteps)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_timesteps, size=(n_boot, n_timesteps))


def bootstrap_f1(counts: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """F1 for each bootstrap draw of time steps.

    ``counts`` has shape (n_seeds, n_timesteps, 3) holding TP, FP, FN per time step; a model trained with several
    seeds gets the mean F1 over its seeds in every draw. Returns an array of shape (n_boot,).
    """
    summed = counts[:, draws, :].sum(axis=2)  # (seeds, boot, 3)
    tp, fp, fn = summed[..., 0], summed[..., 1], summed[..., 2]
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(tp.shape, dtype=float), where=(2 * tp + fp + fn) > 0)
    return f1.mean(axis=0)


def bootstrap_ap(y: np.ndarray, scores: list[np.ndarray], ts: np.ndarray, draws: np.ndarray, chunk: int = 200) -> np.ndarray:
    """Average precision for each bootstrap draw of time steps (mean over the seeds in ``scores``).

    A draw that picks time step t k times is the same as weighting every transaction of t by k, so each score array
    is sorted once and AP is computed for many draws at a time from weighted cumulative sums. This gives exactly the
    AP of the concatenated resample (ties are grouped by score as in :func:`average_precision`).
    """
    steps = np.unique(ts)
    step_of = np.searchsorted(steps, ts)
    weights = np.stack([np.bincount(d, minlength=len(steps)) for d in draws]).astype(float)  # (n_boot, n_steps)
    out = np.zeros(len(draws))
    for score in scores:
        order = np.argsort(-score, kind="mergesort")
        s_sorted, pos, where_step = score[order], (y[order] == 1).astype(float), step_of[order]
        last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
        for b0 in range(0, len(draws), chunk):
            w = weights[b0 : b0 + chunk][:, where_step]
            tp = np.cumsum(w * pos, axis=1)[:, last]
            n = np.cumsum(w, axis=1)[:, last]
            total = tp[:, -1:]
            precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
            recall = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
            out[b0 : b0 + chunk] += (np.diff(recall, axis=1, prepend=0.0) * precision).sum(axis=1)
    return out / len(scores)


def paired_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a paired difference being zero (floored at 1 / n_boot)."""
    p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
    return float(min(1.0, max(p, 1.0 / len(diff))))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
