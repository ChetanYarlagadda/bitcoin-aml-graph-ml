import numpy as np
import pytest
import torch

from amlgraph import gnn
from amlgraph.metrics import average_precision

CPU = torch.device("cpu")


def _noisy_rule(graph, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """First 8 local features and a noisy label on them, so validation AP rises and falls between epochs."""
    rng = np.random.default_rng(seed)
    x = graph.x_local[:, :8].copy()
    return x, (x[:, 0] + rng.normal(size=graph.n) > 1).astype(int)


@pytest.mark.parametrize("kind", gnn.KINDS)
def test_early_stopping_returns_the_weights_of_the_best_validation_epoch(kind, graph):
    torch.set_num_threads(2)
    x, y = _noisy_rule(graph)
    g = gnn.make_graph(x, graph.src, graph.dst, y, CPU)
    fit, val = graph.timestep < 3, graph.timestep == 3
    cfg = gnn.GNNConfig(hidden=16, heads=2, max_epochs=100, patience=5)
    model, best_epoch, history = gnn.train(kind, g, fit, cfg, seed=0, val_mask=val)
    assert best_epoch == int(np.argmax(history)) + 1  # the first epoch with the highest validation AP
    assert len(history) == best_epoch + cfg.patience < cfg.max_epochs  # stopped `patience` epochs after it
    prob = gnn.predict(model, g)
    assert average_precision(y[val] == 1, prob[val]) == pytest.approx(history[best_epoch - 1])
    # the returned weights are those after `best_epoch` epochs, not after the last epoch run
    rerun, _, _ = gnn.train(kind, g, fit, cfg, seed=0, epochs=best_epoch)
    assert np.allclose(gnn.predict(rerun, g), prob, atol=1e-6)


def test_fit_predict_refits_on_every_training_step_for_the_chosen_epochs(graph):
    torch.set_num_threads(2)
    x, rule = _noisy_rule(graph)
    y = np.where(graph.y < 0, -1, rule)  # keep the toy graph's unlabelled transactions
    tr, te = graph.timestep <= 2, graph.timestep == 3
    sub_tr, sub_te = graph.subset(tr), graph.subset(te)
    g_tr = gnn.make_graph(x[tr], sub_tr.src, sub_tr.dst, y[tr], CPU)
    g_te = gnn.make_graph(x[te], sub_te.src, sub_te.dst, y[te], CPU)
    ts_tr, labelled = graph.timestep[tr], y[tr] >= 0
    cfg = gnn.GNNConfig(hidden=16, max_epochs=100, patience=5)
    out = gnn.fit_predict("GraphSAGE", g_tr, ts_tr, g_te, cfg, seed=0, val_start=2)
    assert out["val_prob"].shape == (int((labelled & (ts_tr >= 2)).sum()),)
    assert out["test_prob"].shape == (int(te.sum()),)
    assert out["epochs_run"] == out["best_epoch"] + cfg.patience
    # the final model is trained on the labelled nodes of both the fitting and the validation steps
    final, _, _ = gnn.train("GraphSAGE", g_tr, labelled, cfg, seed=0, epochs=int(out["best_epoch"]))
    assert np.allclose(gnn.predict(final, g_te), out["test_prob"], atol=1e-6)


def test_early_stopping_needs_an_illicit_validation_node(graph):
    x, y = _noisy_rule(graph)
    val = graph.timestep == 3
    y[val] = 0
    g = gnn.make_graph(x, graph.src, graph.dst, y, CPU)
    with pytest.raises(ValueError, match="no labelled illicit"):
        gnn.train("MLP", g, graph.timestep < 3, gnn.GNNConfig(hidden=16), seed=0, val_mask=val)
