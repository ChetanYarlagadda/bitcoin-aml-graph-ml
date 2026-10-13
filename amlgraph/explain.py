"""SHAP explanations of a fitted tree model (TreeExplainer)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap

from amlgraph.graph_features import feature_group


def tree_shap(model, x: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values for the illicit class, shape (n, n_features), and the explainer's expected value."""
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # notice that LightGBM binary output is now a per-class list
        values = explainer.shap_values(x)
    base = np.atleast_1d(explainer.expected_value)
    if isinstance(values, list):  # older shap: one array per class
        values, base = values[1], base[1:]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values, base = values[..., 1], base[1:]
    return values, float(base[-1])


def importance(values: np.ndarray, names: list[str], top: int | None = None) -> pd.DataFrame:
    """Mean |SHAP| per feature with its group, largest first."""
    df = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    df["group"] = df.feature.map(feature_group)
    df = df.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return df.head(top) if top else df


def group_contributions(values: np.ndarray, names: list[str], labels: pd.DataFrame) -> pd.DataFrame:
    """Mean summed SHAP contribution of each feature group for every combination of the columns in ``labels``."""
    groups = pd.Series(names).map(feature_group).to_numpy()
    per_group = pd.DataFrame({g: values[:, groups == g].sum(axis=1) for g in pd.unique(groups)})
    df = pd.concat([labels.reset_index(drop=True), per_group], axis=1)
    keys = list(labels.columns)
    out = df.groupby(keys).mean().reset_index().melt(id_vars=keys, var_name="group", value_name="mean_shap")
    return out.merge(df.groupby(keys).size().rename("transactions").reset_index(), on=keys)
