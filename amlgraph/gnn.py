"""Two-layer graph neural networks (GCN, GraphSAGE, GAT) and a graph-free MLP control, trained full-batch in PyG.

Training is inductive: models are fitted on the subgraph of the training time steps and applied to the separate
subgraph of the test time steps (the Elliptic time steps share no edges, so nothing about the test graph is seen
during training). The number of epochs is chosen by early stopping on validation time steps, then the model is
refitted on all training time steps for that many epochs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from amlgraph.metrics import average_precision

KINDS = ["MLP", "GCN", "GraphSAGE", "GAT"]


@dataclass(frozen=True)
class GNNConfig:
    """Architecture and training settings shared by every graph model."""

    hidden: int = 100  # embedding size used by Weber et al. (2019)
    heads: int = 4  # GAT attention heads in the first layer (hidden / heads units each)
    dropout: float = 0.3
    lr: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 300
    patience: int = 40
    class_weight: tuple[float, float] = (0.3, 0.7)  # licit / illicit cross-entropy weights, as in the paper


class Net(nn.Module):
    """Two layers of the chosen kind; the first layer's ReLU output is the node embedding."""

    def __init__(self, kind: str, n_in: int, cfg: GNNConfig) -> None:
        super().__init__()
        self.kind = kind
        self.dropout = cfg.dropout
        if kind == "MLP":
            self.l1, self.l2 = nn.Linear(n_in, cfg.hidden), nn.Linear(cfg.hidden, 2)
        elif kind == "GCN":
            self.l1, self.l2 = GCNConv(n_in, cfg.hidden), GCNConv(cfg.hidden, 2)
        elif kind == "GraphSAGE":
            self.l1, self.l2 = SAGEConv(n_in, cfg.hidden), SAGEConv(cfg.hidden, 2)
        elif kind == "GAT":
            self.l1 = GATConv(n_in, cfg.hidden // cfg.heads, heads=cfg.heads)
            self.l2 = GATConv(cfg.hidden // cfg.heads * cfg.heads, 2, heads=1)
        else:
            raise ValueError(f"unknown kind {kind}")

    def _layer(self, layer: nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return layer(x) if self.kind == "MLP" else layer(x, edge_index)

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """First-layer node embeddings."""
        return torch.relu(self._layer(self.l1, x, edge_index))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = nn.functional.dropout(self.embed(x, edge_index), self.dropout, self.training)
        return self._layer(self.l2, h, edge_index)


@dataclass
class Graph:
    """Tensors for one (sub)graph on the training device."""

    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor  # 1 illicit, 0 licit, -1 unlabelled


def make_graph(x: np.ndarray, src: np.ndarray, dst: np.ndarray, y: np.ndarray, device: torch.device) -> Graph:
    """Graph with undirected edges (both flow directions are treated as neighbours)."""
    ei = torch.as_tensor(np.vstack([src, dst]), dtype=torch.long)
    ei = to_undirected(ei, num_nodes=len(x))
    return Graph(torch.as_tensor(x, dtype=torch.float32, device=device), ei.to(device),
                 torch.as_tensor(y, dtype=torch.long, device=device))


def predict(model: Net, g: Graph) -> np.ndarray:
    """Illicit probability for every node of ``g``."""
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(g.x, g.edge_index), dim=1)[:, 1].float().cpu().numpy()


def train(kind: str, g: Graph, train_mask: np.ndarray, cfg: GNNConfig, seed: int, val_mask: np.ndarray | None = None,
          epochs: int | None = None) -> tuple[Net, int, list[float]]:
    """Full-batch training with weighted cross-entropy.

    With ``val_mask`` the model keeps the epoch with the best validation average precision and stops after
    ``cfg.patience`` epochs without improvement; with ``epochs`` it trains exactly that many epochs.
    Returns the model, the chosen epoch count and the validation AP history.

    Raises ``ValueError`` if ``val_mask`` selects no labelled illicit node, because validation AP is then undefined.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = g.x.device
    model = Net(kind, g.x.shape[1], cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cfg.class_weight, device=device))
    tr = torch.as_tensor(train_mask, device=device)
    y_val = g.y.cpu().numpy()[val_mask] if val_mask is not None else None
    if y_val is not None and not (y_val == 1).any():
        raise ValueError("val_mask selects no labelled illicit node: validation AP and early stopping are undefined")
    best_ap, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, (epochs or cfg.max_epochs) + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(g.x, g.edge_index)[tr], g.y[tr])
        loss.backward()
        opt.step()
        if val_mask is None:
            continue
        ap = average_precision(y_val == 1, predict(model, g)[val_mask])
        history.append(ap)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            break
    if val_mask is None:
        return model, epochs or cfg.max_epochs, history
    model.load_state_dict(best_state)
    return model, best_epoch, history


def fit_predict(kind: str, train_graph: Graph, ts_train: np.ndarray, test_graph: Graph, cfg: GNNConfig, seed: int,
                val_start: int, want_embeddings: bool = False, fixed_epochs: int | None = None) -> dict:
    """Select the epoch count on the validation time steps, refit on all training time steps, score the test graph.

    ``train_graph`` holds the nodes of the training time steps (``ts_train`` their time steps); validation uses the
    labelled nodes with ``ts_train >= val_start``. With ``fixed_epochs`` there is no early stopping: both the
    validation model and the final model train for exactly that many epochs. Returns validation and test
    probabilities, the epoch count, training seconds and (optionally) first-layer embeddings of both graphs.
    """
    labelled = train_graph.y.cpu().numpy() >= 0
    fit_mask, val_mask = labelled & (ts_train < val_start), labelled & (ts_train >= val_start)
    t0 = time.perf_counter()
    if fixed_epochs:
        model, best_epoch, history = train(kind, train_graph, fit_mask, cfg, seed, epochs=fixed_epochs)
        history = [np.nan] * fixed_epochs
    else:
        model, best_epoch, history = train(kind, train_graph, fit_mask, cfg, seed, val_mask=val_mask)
    val_prob = predict(model, train_graph)[val_mask]
    final, _, _ = train(kind, train_graph, labelled, cfg, seed, epochs=max(best_epoch, 1))
    test_prob = predict(final, test_graph)
    if train_graph.x.is_cuda:
        torch.cuda.synchronize()
    out = {"val_prob": val_prob, "test_prob": test_prob, "best_epoch": best_epoch, "epochs_run": len(history),
           "seconds": time.perf_counter() - t0}
    if want_embeddings:
        final.eval()
        with torch.no_grad():
            out["emb_train"] = final.embed(train_graph.x, train_graph.edge_index).cpu().numpy()
            out["emb_test"] = final.embed(test_graph.x, test_graph.edge_index).cpu().numpy()
    return out
