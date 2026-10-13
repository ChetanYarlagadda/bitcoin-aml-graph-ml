"""Concept drift around the dark-market shutdown (time step 43): pre/post metrics, how the new illicit transactions
sit relative to the training data, which features shifted, and whether retraining with fresh labels helps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from amlgraph.metrics import per_timestep, prf
from amlgraph.models import fit_predict

SHUTDOWN = 43  # first time step after the dark-market closure (Weber et al., 2019)


def period(ts: np.ndarray, shutdown: int = SHUTDOWN) -> np.ndarray:
    """'before' for time steps < shutdown, 'after' otherwise."""
    return np.where(np.asarray(ts) < shutdown, "before", "after")


def pre_post(per_ts: pd.DataFrame, shutdown: int = SHUTDOWN) -> pd.DataFrame:
    """Pool per-time-step TP/FP/FN of every model (and seed) before and after the shutdown.

    ``per_ts`` needs columns model, features, seed, timestep, illicit, tp, fp, fn. Seeds are averaged after pooling.
    """
    df = per_ts.assign(period=period(per_ts.timestep, shutdown))
    g = df.groupby(["model", "features", "seed", "period"], as_index=False)[["illicit", "tp", "fp", "fn"]].sum()
    vals = g.apply(lambda r: pd.Series(prf(r.tp, r.fp, r.fn), index=["precision", "recall", "f1"]), axis=1)
    g = pd.concat([g, vals], axis=1)
    return g.groupby(["model", "features", "period"], as_index=False).agg(
        illicit=("illicit", "first"), precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"))


def knn_illicit_share(x_ref: np.ndarray, y_ref: np.ndarray, x_query: np.ndarray, k: int = 10) -> np.ndarray:
    """Share of illicit transactions among the k nearest labelled reference transactions of each query.

    Features are standardised on the reference set; Euclidean distance.
    """
    scaler = StandardScaler().fit(x_ref)
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute", n_jobs=2).fit(scaler.transform(x_ref))
    _, idx = nn.kneighbors(scaler.transform(x_query))
    return (y_ref[idx] == 1).mean(axis=1)


def ks_shift(x_a: np.ndarray, x_b: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Two-sample Kolmogorov-Smirnov statistic of every feature between samples a and b, largest first."""
    rows = [{"feature": n, "ks": ks_2samp(x_a[:, j], x_b[:, j]).statistic} for j, n in enumerate(names)]
    return pd.DataFrame(rows).sort_values("ks", ascending=False, ignore_index=True)


def retrain_simulation(name: str, params: dict | None, x: np.ndarray, y: np.ndarray, ts: np.ndarray,
                       test_steps: list[int], delay: int = 1, seed: int = 0) -> pd.DataFrame:
    """Refit before every test time step t on all labelled transactions with time step <= t - delay.

    ``x``, ``y`` and ``ts`` cover labelled transactions only. Returns per-time-step metrics plus the training size.
    """
    rows = []
    for t in test_steps:
        tr = ts <= t - delay
        te = ts == t
        _, p = fit_predict(name, x[tr], y[tr], x[te], params, seed)
        row = per_timestep(y[te], p, ts[te]).iloc[0].to_dict()
        row.update({"train_transactions": int(tr.sum()), "train_illicit": int((y[tr] == 1).sum())})
        rows.append(row)
    return pd.DataFrame(rows)
