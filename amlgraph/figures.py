"""All report figures, drawn from the result tables in reports/results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from amlgraph import plotting
from amlgraph.plotting import GROUP_COLOR, INK, INK_2, MODEL_COLOR, MUTED, SERIES

FS_MARKER = {"LF": "o", "AF": "s", "LF+G": "^", "AF+G": "D", "AF+NE": "P"}
FS_LABEL = {"LF": "local (LF)", "AF": "local + aggregated (AF)", "LF+G": "LF + graph features", "AF+G": "AF + graph features",
            "AF+NE": "AF + GCN embeddings"}
SHUTDOWN_COLOR = SERIES[7]


def _suptitle(fig: plt.Figure, text: str, gap_in: float = 0.3) -> None:
    """Left-aligned takeaway title placed ``gap_in`` inches above the top of the axes."""
    fig.suptitle(text, x=0.01, y=fig.subplotpars.top + gap_in / fig.get_figheight(), ha="left", va="bottom", fontsize=12,
                 fontweight="bold", color=INK)


def _label(model: str, fs: str) -> str:
    return f"{model} ({fs})"


def _shutdown(ax: plt.Axes, shutdown: int, text: bool = True) -> None:
    ax.axvline(shutdown - 0.5, color=SHUTDOWN_COLOR, lw=1.2, ls="--", zorder=1)
    if text:
        ax.text(shutdown - 0.35, 0.98, "dark-market\nshutdown", transform=ax.get_xaxis_transform(), va="top", ha="left",
                fontsize=8, color=SHUTDOWN_COLOR)


def headline_models(res: pd.DataFrame, meta: dict) -> list[tuple[str, str]]:
    """Models shown in the per-time-step figure: best tree, paper RF, best GNN (by validation AP), LR on AF."""
    tree = (meta["best_tree_model"]["model"], meta["best_tree_model"]["features"])
    gnn = res[res.family.isin(["GCN", "GraphSAGE", "GAT"])].sort_values("val_ap", ascending=False).iloc[0]
    out = [tree, ("Random forest", "AF"), (gnn.model, gnn.features), ("Logistic regression", "AF")]
    return list(dict.fromkeys(out))


def fig_per_timestep(per_ts: pd.DataFrame, res: pd.DataFrame, meta: dict, path: Path, title: str) -> Path:
    """Illicit F1 per test time step for the headline models, above the number of illicit transactions."""
    shutdown = meta["settings"]["shutdown"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.08})
    for model, fs in headline_models(res, meta):
        g = per_ts[(per_ts.model == model) & (per_ts.features == fs)].groupby("timestep").f1.mean()
        family = res[(res.model == model) & (res.features == fs)].family.iloc[0]
        r = res[(res.model == model) & (res.features == fs)].iloc[0]
        ax.plot(g.index, g.values, marker=FS_MARKER.get(fs, "o"), ms=5, lw=1.8, color=MODEL_COLOR[family],
                label=f"{_label(model, fs)}: F1 {r.f1:.2f} overall, {r.f1_before_shutdown:.2f} before, {r.f1_after_shutdown:.2f} after")
    _shutdown(ax, shutdown)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Illicit-class F1")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5, columnspacing=1.5)
    steps = per_ts.drop_duplicates("timestep").set_index("timestep").sort_index()
    ax2.bar(steps.index, steps.illicit, color=[SHUTDOWN_COLOR if t >= shutdown else MUTED for t in steps.index], width=0.7)
    for t, v in steps.illicit.items():
        ax2.text(t, v, f"{v}", ha="center", va="bottom", fontsize=7.5, color=INK_2)
    _shutdown(ax2, shutdown, text=False)
    ax2.set_ylabel("Illicit\ntransactions")
    ax2.set_xlabel("Test time step (about two weeks each)")
    ax2.set_xticks(steps.index)
    ax2.set_ylim(0, steps.illicit.max() * 1.25)
    _suptitle(fig, title, gap_in=0.62)
    plotting.save(fig, path)
    return path


def fig_model_comparison(res: pd.DataFrame, path: Path, title: str) -> Path:
    """Test F1 and average precision with time-step bootstrap CIs for every model and feature set."""
    order = ["Logistic regression", "Random forest", "XGBoost", "LightGBM", "MLP", "GCN", "GraphSAGE", "GAT"]
    r = res[~res.model.str.contains("default")].copy()
    r["rank"] = r.family.map({m: i for i, m in enumerate(order)})
    fs_order = list(FS_MARKER)
    r["fs_rank"] = r.features.map({f: i for i, f in enumerate(fs_order)})
    r = r.sort_values(["rank", "fs_rank"])
    y = np.arange(len(r))[::-1].astype(float)
    # small gaps between families
    gaps = np.cumsum(np.r_[0, (r["rank"].to_numpy()[1:] != r["rank"].to_numpy()[:-1]).astype(float)]) * 0.6
    y = y - gaps + gaps.max()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.27 * len(r) + 1.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, m, label in [(axes[0], "f1", "Illicit F1 at threshold 0.5"), (axes[1], "ap", "Average precision (PR-AUC)")]:
        for yy, row in zip(y, r.itertuples()):
            c = MODEL_COLOR[row.family]
            ax.hlines(yy, getattr(row, f"{m}_ci_low"), getattr(row, f"{m}_ci_high"), color=c, lw=2, alpha=0.45)
            ax.scatter(getattr(row, m), yy, color=c, marker=FS_MARKER[row.features], s=40, zorder=3, edgecolor="white", lw=0.5)
            ax.text(getattr(row, f"{m}_ci_high") + 0.01, yy, f"{getattr(row, m):.3f}", va="center", fontsize=7.5, color=INK_2)
        ax.set_xlabel(label)
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{row.model}  {row.features}" for row in r.itertuples()], fontsize=8.5)
    handles = [Line2D([], [], marker=FS_MARKER[f], ls="", color=INK_2, label=FS_LABEL[f]) for f in fs_order if f in set(r.features)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    _suptitle(fig, title)
    plotting.save(fig, path)
    return path


def fig_message_passing(res: pd.DataFrame, path: Path, title: str) -> Path:
    """What each source of neighbourhood information adds: LF vs AF for every model (slope chart, test F1 and AP)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.3})
    fams = ["Logistic regression", "Random forest", "XGBoost", "LightGBM", "MLP", "GCN", "GraphSAGE", "GAT"]
    cols = ["LF", "LF+G", "AF", "AF+G"]
    for ax, m, label in [(axes[0], "f1", "Illicit F1"), (axes[1], "ap", "Average precision")]:
        for fam in fams:
            g = res[(res.model == fam)].set_index("features")
            xs = [i for i, c in enumerate(cols) if c in g.index]
            vals = [g.loc[cols[i], m] for i in xs]
            ls = "--" if fam in ("MLP", "GCN", "GraphSAGE", "GAT") else "-"
            ax.plot(xs, vals, color=MODEL_COLOR[fam], marker="o", ls=ls, lw=1.6, ms=5, label=fam)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["local\n(LF)", "LF + graph\nfeatures", "local + aggregated\n(AF)", "AF + graph\nfeatures"], fontsize=8.5)
        ax.set_ylabel(label + " (test, time steps 35-49)")
        ax.set_xlim(-0.3, len(cols) - 0.7)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5, title="dashed = neural\n(GNNs: no +G sets)",
                   title_fontsize=8)
    _suptitle(fig, title)
    plotting.save(fig, path)
    return path


def fig_drift(nb: pd.DataFrame, retrain: pd.DataFrame, meta: dict, path: Path, title: str) -> Path:
    """Left: where test illicit transactions sit among labelled training transactions. Right: frozen vs retrained."""
    shutdown = meta["settings"]["shutdown"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.38})
    order = ["Training illicit (1-34)", "Test illicit before shutdown", "Test illicit after shutdown",
             "Test licit before shutdown", "Test licit after shutdown"]
    g = nb.set_index("group").reindex(order)
    colors = [SERIES[1], SERIES[1], SHUTDOWN_COLOR, SERIES[0], SERIES[0]]
    yy = np.arange(len(order))[::-1]
    ax.barh(yy, g.mean_illicit_share, color=colors, alpha=0.9, height=0.6)
    for y0, row in zip(yy, g.itertuples()):
        ax.text(row.mean_illicit_share + 0.02, y0, f"{row.mean_illicit_share:.2f}  (n={row.transactions:,})", va="center", fontsize=8,
                color=INK_2)
    ax.set_yticks(yy)
    ax.set_yticklabels(order, fontsize=8.5)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"Mean share of illicit among the {meta['settings']['knn_k']} nearest\nlabelled training transactions (AF features)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Nearest training neighbours", loc="left", fontsize=10)
    for strat, c, mk in zip(retrain.strategy.unique(), [MUTED, SERIES[0]], ["o", "s"]):
        s = retrain[retrain.strategy == strat].sort_values("timestep")
        ax2.plot(s.timestep, s.f1, marker=mk, color=c, lw=1.8, ms=5, label=strat.replace(" (", "\n("))
    _shutdown(ax2, shutdown)
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_xlabel("Test time step")
    ax2.set_ylabel("Illicit F1")
    ax2.set_title(f"{retrain.model.iloc[0]}: frozen vs retrained", loc="left", fontsize=10)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=8.5)
    _suptitle(fig, title, gap_in=0.55)
    plotting.save(fig, path)
    return path


def fig_shap(imp: pd.DataFrame, contrib: pd.DataFrame, path: Path, title: str, top: int = 15) -> Path:
    """Mean |SHAP| of the top features (coloured by group) and group contributions before/after the shutdown."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.45})
    t = imp.head(top).iloc[::-1]
    ax.barh(range(len(t)), t.mean_abs_shap, color=[GROUP_COLOR[g] for g in t.group], height=0.65)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.feature, fontsize=8.5)
    ax.set_xlabel("Mean |SHAP| on test transactions (log-odds)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Top {top} features, {imp.model.iloc[0]}", loc="left", fontsize=10)
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items() if g in set(imp.group)], loc="lower right", fontsize=8)
    c = contrib[contrib.level == "group"]
    cases = [("illicit", "before"), ("illicit", "after"), ("licit", "before"), ("licit", "after")]
    groups = [g for g in GROUP_COLOR if g in set(c.group)]
    width = 0.8 / len(groups)
    for k, grp in enumerate(groups):
        vals = [c[(c.label == lab) & (c.period == per) & (c.group == grp)].mean_shap.sum() for lab, per in cases]
        ax2.bar(np.arange(len(cases)) + (k - (len(groups) - 1) / 2) * width, vals, width=width, color=GROUP_COLOR[grp], label=grp)
    n = {(lab, per): int(c[(c.label == lab) & (c.period == per)].transactions.iloc[0]) for lab, per in cases
         if len(c[(c.label == lab) & (c.period == per)])}
    ax2.set_xticks(range(len(cases)))
    ax2.set_xticklabels([f"{lab}\n{per}\nshutdown\n(n={n.get((lab, per), 0):,})" for lab, per in cases], fontsize=8.5)
    ax2.axhline(0, color=INK_2, lw=0.8)
    ax2.set_ylabel("Mean summed SHAP of the group (log-odds)")
    ax2.set_title("Where the illicit score comes from", loc="left", fontsize=10)
    ax2.grid(axis="x", visible=False)
    _suptitle(fig, title, gap_in=0.55)
    plotting.save(fig, path)
    return path


def fig_pitfalls(pit: pd.DataFrame, repro: pd.DataFrame | None, path: Path, title: str) -> Path:
    """Left: F1 under the temporal split, a random split and with a leaky label feature. Right: paper reproduction."""
    fig, axes = plt.subplots(1, 2 if repro is not None else 1, figsize=(12, 4.2), squeeze=False,
                             gridspec_kw={"wspace": 0.35})
    ax = axes[0, 0]
    settings = list(dict.fromkeys(pit.setting))
    models = list(dict.fromkeys(zip(pit.model, pit.features)))
    width = 0.8 / len(models)
    colors = [MUTED, SERIES[1], SHUTDOWN_COLOR]
    for k, (m, fs) in enumerate(models):
        g = pit[(pit.model == m) & (pit.features == fs)].set_index("setting").reindex(settings)
        xs = np.arange(len(settings)) + (k - (len(models) - 1) / 2) * width
        bars = ax.bar(xs, g.f1, width=width * 0.92, color=colors, alpha=1.0 if k == 0 else 0.6,
                      edgecolor=INK_2 if k else "none", hatch="//" if k else None, lw=0.5)
        for b, v in zip(bars, g.f1):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels(["Temporal split\n(honest)", "Random 70/30\nsplit", "Temporal + neighbour\nlabels (leaky)"], fontsize=8.5)
    ax.set_ylabel("Illicit F1")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK_2, hatch="//" if k else None, label=_label(m, fs))
                       for k, (m, fs) in enumerate(models)], loc="upper left", fontsize=8)
    ax.set_title("How evaluation shortcuts inflate F1", loc="left", fontsize=10)
    if repro is not None:
        ax = axes[0, 1]
        short = {"scikit-learn": "LR\nlbfgs", "liblinear": "LR\nliblinear", "50 trees": "RF\n3 seeds"}
        lab = [next(v for k, v in short.items() if r.variant.startswith(k)) + "\n" + r.features for r in repro.itertuples()]
        xs = np.arange(len(repro))
        ax.bar(xs - 0.2, repro.paper_f1, width=0.38, color=MUTED, label="Weber et al. (2019), Table 1")
        ax.bar(xs + 0.2, repro.f1, width=0.38, color=SERIES[0], label="this project, same settings")
        multi = (repro.seeds > 1).to_numpy()
        err = np.vstack([repro.f1 - repro.f1_min, repro.f1_max - repro.f1])[:, multi]
        ax.errorbar(xs[multi] + 0.2, repro.f1[multi], yerr=err, fmt="none", ecolor=INK_2, lw=1, capsize=2)
        for x0, a, b in zip(xs, repro.paper_f1, repro.f1):
            ax.text(x0 - 0.2, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.5, color=INK_2)
            ax.text(x0 + 0.2, b + 0.015, f"{b:.2f}", ha="center", fontsize=7.5, color=INK_2)
        ax.set_xticks(xs)
        ax.set_xticklabels(lab, fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Illicit F1 (test 35-49)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("Reproducing the published baselines (time step included)", loc="left", fontsize=10)
    _suptitle(fig, title, gap_in=0.55)
    plotting.save(fig, path)
    return path


def fig_data(steps: pd.DataFrame, meta: dict, path: Path, title: str) -> Path:
    """Labelled transactions per time step and the train / validation / test split."""
    s = meta["settings"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.1})
    ax.bar(steps.timestep, steps.licit, color=SERIES[0], alpha=0.45, label="licit", width=0.8)
    ax.bar(steps.timestep, steps.illicit, bottom=steps.licit, color=SERIES[1], label="illicit", width=0.8)
    ax.set_ylabel("Labelled\ntransactions")
    top = steps[["licit", "illicit"]].sum(axis=1).max() * 1.25
    ax.set_ylim(0, top)
    for lo, hi, name in [(0.5, s["val_start"] - 0.5, "train (fit)"), (s["val_start"] - 0.5, s["train_end"] + 0.5, "validation"),
                         (s["train_end"] + 0.5, 49.5, "test")]:
        ax.annotate("", xy=(lo, top * 0.93), xytext=(hi, top * 0.93), arrowprops=dict(arrowstyle="<->", color=INK_2, lw=0.9))
        ax.text((lo + hi) / 2, top * 0.95, name, ha="center", va="bottom", fontsize=8.5, color=INK_2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.6, 0.86), fontsize=8.5, ncol=2)
    ax2.plot(steps.timestep, steps.illicit_share_of_labelled, color=INK_2, lw=1.4, marker="o", ms=3)
    ax2.set_ylabel("Illicit share\nof labelled")
    ax2.set_xlabel("Time step (about two weeks each)")
    ax2.set_ylim(0, steps.illicit_share_of_labelled.max() * 1.15)
    for a in (ax, ax2):
        _shutdown(a, s["shutdown"], text=False)
    ax2.text(s["shutdown"] - 0.35, 0.97, "dark-market shutdown", transform=ax2.get_xaxis_transform(), va="top", fontsize=8,
             color=SHUTDOWN_COLOR)
    _suptitle(fig, title)
    plotting.save(fig, path)
    return path


# Takeaway titles, written after reading the results (keys = figure files).
TITLES = {
    "00_data.png": "11.6% of labelled training transactions are illicit; after the shutdown at step 43 the share drops to 0.3-2.6% for five steps",
    "01_per_timestep_f1.png": "Every model collapses after the dark-market shutdown: the best tree model scores F1 0.91 before step 43 and 0.03 after",
    "02_model_comparison.png": "Gradient-boosted trees lead (F1 0.82, average precision 0.81); the best GNN, GraphSAGE, trails by 0.15 F1",
    "03_message_passing.png": "Graph features lift trees on local features to the AF level (+0.03 to +0.04 F1) but add under 0.01 on top of AF",
    "04_drift.png": "After the shutdown illicit transactions look licit, and retraining on fresh labels only recovers from step 48",
    "05_shap.png": "The best model's illicit evidence comes mostly from local features and vanishes after the shutdown",
    "06_pitfalls.png": "A random split inflates F1 from 0.82 to 0.95 and leaked neighbour labels add 0.04; the paper's RF baseline reproduces",
}


def make_all(results: Path, figures: Path) -> list[Path]:
    """Redraw every figure from the CSV/JSON tables in ``results``."""
    plotting.apply_style()
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    res = pd.read_csv(results / "model_results.csv")
    per_ts = pd.read_csv(results / "per_timestep.csv")
    repro_path = results / "paper_reproduction.csv"
    repro = pd.read_csv(repro_path) if repro_path.exists() and not meta.get("quick") else None
    out = [
        fig_data(pd.read_csv(results / "timesteps.csv"), meta, figures / "00_data.png", TITLES["00_data.png"]),
        fig_per_timestep(per_ts, res, meta, figures / "01_per_timestep_f1.png", TITLES["01_per_timestep_f1.png"]),
        fig_model_comparison(res, figures / "02_model_comparison.png", TITLES["02_model_comparison.png"]),
        fig_message_passing(res, figures / "03_message_passing.png", TITLES["03_message_passing.png"]),
        fig_drift(pd.read_csv(results / "drift_neighbours.csv"), pd.read_csv(results / "retraining.csv"), meta,
                  figures / "04_drift.png", TITLES["04_drift.png"]),
        fig_shap(pd.read_csv(results / "shap_importance.csv"), pd.read_csv(results / "shap_contributions.csv"),
                 figures / "05_shap.png", TITLES["05_shap.png"]),
        fig_pitfalls(pd.read_csv(results / "evaluation_pitfalls.csv"), repro, figures / "06_pitfalls.png", TITLES["06_pitfalls.png"]),
    ]
    return out
