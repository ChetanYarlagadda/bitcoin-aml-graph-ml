import networkx as nx
import numpy as np
import pytest

from amlgraph.graph_features import (
    adjacency, check_no_future_leakage, feature_sets, graph_features, neighbour_label_share, pagerank,
)


def test_structural_features_on_a_hand_checked_graph():
    # time step 1: 0 -> 1, 0 -> 2, 2 -> 3 ; time step 2: 4 -> 5
    ts = np.array([1, 1, 1, 1, 2, 2])
    src, dst = np.array([0, 0, 2, 4]), np.array([1, 2, 3, 5])
    x = np.zeros((6, 93), dtype=np.float32)
    x[:, 0] = [10, 20, 30, 40, 50, 60]
    g = graph_features(ts, src, dst, x)
    assert g.g_in_degree.tolist() == [0, 1, 1, 1, 0, 1]
    assert g.g_out_degree.tolist() == [2, 0, 1, 0, 1, 0]
    assert g.g_two_hop.tolist() == [3, 2, 3, 2, 1, 1]  # node 0 reaches 1, 2 and (via 2) 3
    assert g.in_mean_local_01.tolist() == [0, 10, 10, 30, 0, 50]  # mean of the funding transactions
    assert g.out_mean_local_01.tolist() == [25, 0, 40, 0, 60, 0]  # mean of the receiving transactions
    pr = g.g_pagerank.to_numpy()
    assert pr[:4].sum() == pytest.approx(4) and pr[4:].sum() == pytest.approx(2)  # scaled per time step


def test_pagerank_matches_networkx():
    rng = np.random.default_rng(1)
    edges = {(int(a), int(b)) for a, b in rng.integers(0, 40, size=(120, 2)) if a != b}
    src, dst = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    ours = pagerank(adjacency(40, src, dst))
    graph = nx.DiGraph()
    graph.add_nodes_from(range(40))
    graph.add_edges_from(edges)
    ref = nx.pagerank(graph, alpha=0.85, tol=1e-12, max_iter=500)
    assert np.allclose(ours, [ref[i] for i in range(40)], atol=1e-8)


def test_features_do_not_depend_on_later_time_steps(graph):
    g = graph_features(graph.timestep, graph.src, graph.dst, graph.x_local)
    check = check_no_future_leakage(graph, g, [1, 2])
    assert (check.max_abs_difference < 1e-6).all() and check.transactions_compared.gt(0).all()
    # scrambling the last time step's features and wiring leaves earlier rows untouched
    later = graph.timestep == 3
    x2 = graph.x_local.copy()
    x2[later] = np.random.default_rng(5).normal(size=(int(later.sum()), x2.shape[1]))
    g2 = graph_features(graph.timestep, graph.src, graph.dst, x2)
    assert np.allclose(g2.to_numpy()[~later], g.to_numpy()[~later])
    assert not np.allclose(g2.to_numpy()[later], g.to_numpy()[later])


def test_edges_across_time_steps_are_rejected():
    with pytest.raises(ValueError, match="between time steps"):
        graph_features(np.array([1, 2]), np.array([0]), np.array([1]), np.zeros((2, 93), dtype=np.float32))


def test_graph_features_take_no_labels_but_the_leaky_feature_does(graph):
    g = graph_features(graph.timestep, graph.src, graph.dst, graph.x_local)
    sets = feature_sets(graph, g)
    assert [len(v[1]) for v in sets.values()] == [93, 165, 93 + g.shape[1], 165 + g.shape[1]]
    known = graph.timestep <= 2
    leak = neighbour_label_share(graph.src, graph.dst, graph.y, known)
    flipped = graph.y.copy()
    flipped[~known & (flipped >= 0)] = 1 - flipped[~known & (flipped >= 0)]
    same = neighbour_label_share(graph.src, graph.dst, flipped, known)
    assert np.array_equal(leak.to_numpy(), same.to_numpy())  # labels outside `known` are never read
    everything = neighbour_label_share(graph.src, graph.dst, flipped, graph.y >= 0)
    assert not np.array_equal(leak.to_numpy(), everything.to_numpy())
