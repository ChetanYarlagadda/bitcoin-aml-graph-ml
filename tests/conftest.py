import numpy as np
import pytest

from amlgraph.data import N_AGG, N_LOCAL, Elliptic


def toy_graph(n_steps: int = 3, per_step: int = 30, seed: int = 0) -> Elliptic:
    """Random Elliptic-shaped graph: edges only inside a time step, ~10% illicit, ~40% unlabelled."""
    rng = np.random.default_rng(seed)
    n = n_steps * per_step
    ts = np.repeat(np.arange(1, n_steps + 1), per_step).astype(np.int16)
    src, dst = [], []
    for t in range(n_steps):
        base = t * per_step
        for i in range(1, per_step):  # a random tree keeps each step connected, plus a few extra edges
            j = rng.integers(0, i)
            src.append(base + j)
            dst.append(base + i)
        for _ in range(per_step // 3):
            a, b = rng.choice(per_step, size=2, replace=False)
            src.append(base + a)
            dst.append(base + b)
    pairs = np.unique(np.array([src, dst]).T, axis=0)
    y = np.where(rng.random(n) < 0.4, -1, (rng.random(n) < 0.15).astype(int)).astype(np.int8)
    return Elliptic(tx_id=np.arange(1000, 1000 + n, dtype=np.int64), timestep=ts,
                    x_local=rng.normal(size=(n, N_LOCAL)).astype(np.float32),
                    x_agg=rng.normal(size=(n, N_AGG)).astype(np.float32), y=y,
                    src=pairs[:, 0].astype(np.int64), dst=pairs[:, 1].astype(np.int64))


@pytest.fixture
def graph() -> Elliptic:
    return toy_graph()
