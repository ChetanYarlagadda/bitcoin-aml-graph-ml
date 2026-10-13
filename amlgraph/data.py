"""Download, verify and load the Elliptic Bitcoin transaction graph (Weber et al., 2019).

The original release is on Kaggle (``ellipticco/elliptic-data-set``), which needs an API key. The same three CSV
files are mirrored by PyTorch Geometric (``EllipticBitcoinDataset``) at ``data.pyg.org``; this module downloads the
zips from there, checks them against pinned SHA-256 digests and compares the parsed graph with the statistics
published in the paper.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MIRROR_URL = "https://data.pyg.org/datasets/elliptic"
FILES = {
    "elliptic_txs_features.csv.zip": "d33d62159e64b5e889f1a7ea880227c612775b58d409598855e0c4400fa52b3e",
    "elliptic_txs_edgelist.csv.zip": "a2f9f6b67a39da2d8cf87fe77b9db89571ba6d880e5dd5b5991dc45c80fa34ec",
    "elliptic_txs_classes.csv.zip": "4ca957f0ceffd5dd164e255c7d5ad9ee69a6fa64ae1dd94d6f113e5ebf3b07ba",
}

# Statistics stated in Weber et al. (2019), section 2.1, used as a cross-check of the mirror.
PUBLISHED = {
    "transactions (nodes)": 203_769,
    "payment flows (edges)": 234_355,
    "illicit": 4_545,
    "licit": 42_019,
    "features per node": 166,
    "local features (incl. time step)": 94,
    "aggregated features": 72,
    "time steps": 49,
    "edges between different time steps": 0,
}

N_LOCAL = 93  # local features after the time step column
N_AGG = 72
LOCAL_NAMES = [f"local_{i:02d}" for i in range(1, N_LOCAL + 1)]
AGG_NAMES = [f"agg_{i:02d}" for i in range(1, N_AGG + 1)]
CLASS_CODE = {"1": 1, "2": 0, "unknown": -1}  # 1 = illicit, 0 = licit, -1 = unlabelled


@dataclass
class Elliptic:
    """The transaction graph: one row per transaction, edges as node-index pairs (BTC flows src -> dst)."""

    tx_id: np.ndarray  # int64 (n,)
    timestep: np.ndarray  # int16 (n,), 1..49
    x_local: np.ndarray  # float32 (n, 93): local features without the time step
    x_agg: np.ndarray  # float32 (n, 72): Elliptic's one-hop aggregated features
    y: np.ndarray  # int8 (n,): 1 illicit, 0 licit, -1 unlabelled
    src: np.ndarray  # int64 (m,)
    dst: np.ndarray  # int64 (m,)

    @property
    def n(self) -> int:
        """Number of transactions."""
        return len(self.tx_id)

    def subset(self, keep: np.ndarray) -> "Elliptic":
        """Induced subgraph on the boolean node mask ``keep``, with edges re-indexed."""
        new_index = np.full(self.n, -1, dtype=np.int64)
        new_index[keep] = np.arange(int(keep.sum()))
        e = keep[self.src] & keep[self.dst]
        return Elliptic(
            self.tx_id[keep], self.timestep[keep], self.x_local[keep], self.x_agg[keep], self.y[keep],
            new_index[self.src[e]], new_index[self.dst[e]],
        )


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(raw_dir: Path) -> dict[str, str]:
    """Download the three zips into ``raw_dir`` (once) and verify their SHA-256 digests."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, expected in FILES.items():
        path = raw_dir / name
        if not path.exists():
            with requests.get(f"{MIRROR_URL}/{name}", stream=True, timeout=60) as r:
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                tmp.replace(path)
        digests[name] = sha256(path)
        if digests[name] != expected:
            raise ValueError(f"{name}: SHA-256 {digests[name]} does not match the pinned {expected}")
    return digests


def _read_zip_csv(path: Path, **kwargs) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        (member,) = z.namelist()
        with z.open(member) as f:
            return pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"), **kwargs)


def parse(raw_dir: Path) -> Elliptic:
    """Parse the three CSV files into an :class:`Elliptic` graph (rows in the features file's order)."""
    feats = _read_zip_csv(raw_dir / "elliptic_txs_features.csv.zip", header=None)
    classes = _read_zip_csv(raw_dir / "elliptic_txs_classes.csv.zip", dtype={"txId": np.int64, "class": str})
    edges = _read_zip_csv(raw_dir / "elliptic_txs_edgelist.csv.zip", dtype=np.int64)
    tx_id = feats[0].to_numpy(np.int64)
    if feats.shape[1] != 2 + N_LOCAL + N_AGG:
        raise ValueError(f"expected {2 + N_LOCAL + N_AGG} columns, got {feats.shape[1]}")
    index = pd.Series(np.arange(len(tx_id)), index=tx_id)
    if not index.index.is_unique:
        raise ValueError("duplicate transaction ids")
    y = np.full(len(tx_id), -1, dtype=np.int8)
    y[index.loc[classes.txId].to_numpy()] = classes["class"].map(CLASS_CODE).to_numpy(np.int8)
    return Elliptic(
        tx_id=tx_id,
        timestep=feats[1].to_numpy(np.int16),
        x_local=feats.iloc[:, 2 : 2 + N_LOCAL].to_numpy(np.float32),
        x_agg=feats.iloc[:, 2 + N_LOCAL :].to_numpy(np.float32),
        y=y,
        src=index.loc[edges.txId1].to_numpy(np.int64),
        dst=index.loc[edges.txId2].to_numpy(np.int64),
    )


def load(raw_dir: Path, cache_dir: Path) -> Elliptic:
    """Parse once, then reload from an ``.npz`` cache keyed by the features file's digest."""
    key = FILES["elliptic_txs_features.csv.zip"][:12]
    path = cache_dir / f"elliptic-{key}.npz"
    if path.exists():
        z = np.load(path)
        return Elliptic(**{k: z[k] for k in z.files})
    d = parse(raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d.__dict__)
    return d


def components_per_timestep(d: Elliptic) -> pd.Series:
    """Number of weakly connected components inside each time step."""
    a = coo_matrix((np.ones(len(d.src)), (d.src, d.dst)), shape=(d.n, d.n)).tocsr()
    _, comp = connected_components(a, directed=True, connection="weak")
    return pd.Series(comp).groupby(d.timestep).nunique().rename("components")


def crosscheck(d: Elliptic) -> pd.DataFrame:
    """Published dataset statistics next to the ones observed in the parsed mirror."""
    observed = {
        "transactions (nodes)": d.n,
        "payment flows (edges)": len(d.src),
        "illicit": int((d.y == 1).sum()),
        "licit": int((d.y == 0).sum()),
        "features per node": 1 + d.x_local.shape[1] + d.x_agg.shape[1],
        "local features (incl. time step)": 1 + d.x_local.shape[1],
        "aggregated features": d.x_agg.shape[1],
        "time steps": int(len(np.unique(d.timestep))),
        "edges between different time steps": int((d.timestep[d.src] != d.timestep[d.dst]).sum()),
    }
    rows = [{"statistic": k, "published": v, "observed": observed[k], "match": v == observed[k]} for k, v in PUBLISHED.items()]
    return pd.DataFrame(rows)


def timestep_table(d: Elliptic) -> pd.DataFrame:
    """Transactions, labels and edges per time step."""
    df = pd.DataFrame({"timestep": d.timestep, "illicit": d.y == 1, "licit": d.y == 0, "unlabelled": d.y == -1})
    out = df.groupby("timestep").agg(transactions=("illicit", "size"), illicit=("illicit", "sum"), licit=("licit", "sum"),
                                     unlabelled=("unlabelled", "sum"))
    out["edges"] = pd.Series(d.timestep[d.src]).value_counts().reindex(out.index, fill_value=0)
    out["components"] = components_per_timestep(d)
    out["illicit_share_of_labelled"] = out.illicit / (out.illicit + out.licit)
    return out.reset_index()
