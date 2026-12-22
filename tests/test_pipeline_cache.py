import numpy as np

from scripts.run_pipeline import array_digest, cached


def test_array_digest_depends_on_values_shape_and_dtype_but_not_memory_layout():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    changed = x.copy()
    changed[2, 3] += 1e-3
    others = [changed, x.reshape(4, 3), x.astype(np.float64)]
    assert len({array_digest(a) for a in [x, *others]}) == 4
    assert array_digest(np.asfortranarray(x)) == array_digest(x.copy())


def test_predictions_are_recomputed_when_the_embeddings_they_were_fitted_on_change(tmp_path):
    calls = []

    def predict(emb: np.ndarray) -> np.ndarray:
        def fn() -> dict:
            calls.append(1)
            return {"test_prob": emb.sum(axis=1)}
        return cached(tmp_path, "Random forest-AF+NE", {"seed": 0, "embeddings": array_digest(emb)}, fn)["test_prob"]

    first, second = np.ones((4, 2), dtype=np.float32), np.full((4, 2), 2.0, dtype=np.float32)
    assert predict(first).tolist() == predict(first.copy()).tolist() == [2.0] * 4
    assert len(calls) == 1  # same embeddings: read from the cache
    assert predict(second).tolist() == [4.0] * 4  # e.g. after a change of the GNN settings
    assert len(calls) == 2
