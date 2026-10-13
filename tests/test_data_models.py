import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import torch

from amlgraph import drift, gnn
from amlgraph.data import parse
from amlgraph.explain import tree_shap
from amlgraph.models import fit_predict, make_model


def _write_zip(path, name, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, text)


def test_parse_maps_classes_and_edges(tmp_path):
    rows = [[11, 1] + [0.1] * 165, [22, 1] + [0.2] * 165, [33, 2] + [0.3] * 165]
    _write_zip(tmp_path / "elliptic_txs_features.csv.zip", "elliptic_txs_features.csv",
               "\n".join(",".join(map(str, r)) for r in rows))
    _write_zip(tmp_path / "elliptic_txs_classes.csv.zip", "elliptic_txs_classes.csv", "txId,class\n11,1\n22,unknown\n33,2")
    _write_zip(tmp_path / "elliptic_txs_edgelist.csv.zip", "elliptic_txs_edgelist.csv", "txId1,txId2\n22,11")
    d = parse(tmp_path)
    assert d.y.tolist() == [1, -1, 0]  # class 1 = illicit, 2 = licit
    assert d.timestep.tolist() == [1, 1, 2]
    assert (d.src.tolist(), d.dst.tolist()) == ([1], [0])
    assert d.x_local.shape == (3, 93) and d.x_agg.shape == (3, 72)
    sub = d.subset(np.array([True, True, False]))
    assert sub.n == 2 and (sub.src.tolist(), sub.dst.tolist()) == ([1], [0])


def test_tabular_models_are_thread_capped_and_return_probabilities():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 60)).astype(np.float32)
    y = (x[:, 0] + 0.3 * rng.normal(size=300) > 1).astype(int)
    assert make_model("Random forest").n_jobs == 2
    assert make_model("XGBoost").get_params()["n_jobs"] == 2
    assert make_model("LightGBM").get_params()["num_threads"] == 2
    for name in ["Logistic regression", "Random forest", "XGBoost", "LightGBM"]:
        _, p = fit_predict(name, x[:200], y[:200], x[200:], {"n_estimators": 20} if name in ("XGBoost", "LightGBM") else None)
        assert p.shape == (100,) and ((p >= 0) & (p <= 1)).all()
        assert np.corrcoef(p, y[200:])[0, 1] > 0.5


def test_shap_values_add_up_to_the_lightgbm_margin():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 8))
    y = (x[:, 0] - x[:, 1] > 0).astype(int)
    model = lgb.LGBMClassifier(n_estimators=30, num_threads=2, verbose=-1).fit(x, y)
    values, base = tree_shap(model, x[:50])
    margin = model.predict(x[:50], raw_score=True)
    assert values.shape == (50, 8)
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-6)


@pytest.mark.parametrize("kind", gnn.KINDS)
def test_graph_models_have_the_right_shapes_and_fit_a_simple_rule(kind, graph):
    torch.set_num_threads(2)
    x = graph.x_local[:, :8].copy()
    g = gnn.make_graph(x, graph.src, graph.dst, np.zeros(graph.n, dtype=int), torch.device("cpu"))
    pairs = {frozenset(e) for e in zip(graph.src.tolist(), graph.dst.tolist())}
    assert g.edge_index.shape[1] == 2 * len(pairs)  # both flow directions, reciprocal flows merged
    net = gnn.Net(kind, 8, gnn.GNNConfig(hidden=16, heads=2))
    assert net(g.x, g.edge_index).shape == (graph.n, 2)
    assert net.embed(g.x, g.edge_index).shape == (graph.n, 16)
    y = (x[:, 0] > 0).astype(int)
    g.y = torch.as_tensor(y)
    mask = np.ones(graph.n, dtype=bool)
    model, epochs, _ = gnn.train(kind, g, mask, gnn.GNNConfig(hidden=16, heads=2, dropout=0.0), seed=0, epochs=60)
    acc = ((gnn.predict(model, g) >= 0.5) == y).mean()
    # label = sign of the node's own first feature. MLP and GraphSAGE have a separate weight for the node itself and
    # learn the rule; GCN and GAT average the node into its neighbourhood and only get part of the way there.
    assert epochs == 60 and acc > (0.95 if kind in ("MLP", "GraphSAGE") else 0.75) > y.mean()


def test_retraining_uses_only_past_labels(graph):
    lab = graph.y >= 0
    x, y, ts = graph.x_local[lab], graph.y[lab].astype(int), graph.timestep[lab].astype(int)
    y[:5] = 1  # make sure the earliest steps contain both classes
    out = drift.retrain_simulation("Logistic regression", None, x, y, ts, [2, 3], delay=1)
    assert out.train_transactions.tolist() == [int((ts <= 1).sum()), int((ts <= 2).sum())]
    assert out.labelled.tolist() == [int((ts == 2).sum()), int((ts == 3).sum())]


def test_knn_share_and_pre_post_pooling():
    ref = np.array([[0.0], [0.1], [5.0], [5.1]])
    share = drift.knn_illicit_share(ref, np.array([1, 1, 0, 0]), np.array([[0.05], [5.05]]), k=2)
    assert share.tolist() == [1.0, 0.0]
    per_ts = pd.DataFrame({"model": "m", "features": "AF", "seed": 0, "timestep": [42, 43, 44], "illicit": [4, 2, 2],
                           "tp": [3, 0, 1], "fp": [1, 1, 0], "fn": [1, 2, 1]})
    pp = drift.pre_post(per_ts).set_index("period")
    assert pp.loc["before", "f1"] == pytest.approx(0.75)
    assert pp.loc["after", "recall"] == pytest.approx(0.25) and pp.loc["after", "illicit"] == 4
