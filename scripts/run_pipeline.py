"""Run every experiment end to end.

Writes reports/results/*.csv|json and reports/figures/*.png and logs every model to MLflow (./mlruns). Predictions,
graph features and GNN outputs are cached in data/cache/ under keys that include their settings and the data, so
re-runs only recompute what changed.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --quick    # smoke test on time steps 20-45 with tiny budgets; outputs go to data/cache/smoke/
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import torch_geometric  # noqa: E402
import xgboost  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from amlgraph import drift, explain, gnn  # noqa: E402
from amlgraph.data import AGG_NAMES, LOCAL_NAMES, PUBLISHED, crosscheck, download, load, timestep_table  # noqa: E402
from amlgraph.figures import make_all  # noqa: E402
from amlgraph.graph_features import (  # noqa: E402
    check_no_future_leakage, feature_group, feature_sets, graph_features, neighbour_label_share,
)
from amlgraph.metrics import (  # noqa: E402
    bootstrap_ap, bootstrap_f1, holm, paired_p, per_timestep, summary, timestep_draws,
)
from amlgraph.models import LGB_DEFAULT, RF_PAPER, TABULAR, XGB_DEFAULT, fit_predict, make_model, tune  # noqa: E402
from amlgraph.tracking import init_mlflow, log_result  # noqa: E402

torch.set_num_threads(2)

CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw"
VERSION = "v1"  # bump to invalidate every cached prediction

# Weber et al. (2019), Table 1: illicit precision / recall / F1 and micro-averaged F1 on test time steps 35-49.
PAPER_TABLE = {
    ("Logistic regression", "LF"): (0.348, 0.668, 0.457, 0.920),
    ("Logistic regression", "AF"): (0.404, 0.593, 0.481, 0.931),
    ("Random forest", "LF"): (0.803, 0.611, 0.694, 0.966),
    ("Random forest", "AF"): (0.956, 0.670, 0.788, 0.977),
    ("Random forest", "AF+NE"): (0.971, 0.675, 0.796, 0.978),
    ("GCN", "AF"): (0.812, 0.512, 0.628, 0.961),
}


@dataclass(frozen=True)
class Settings:
    """Split boundaries and compute budgets of one run."""

    first_ts: int = 1
    last_ts: int = 49
    val_start: int = 25  # validation = time steps val_start..train_end (model selection and tuning only)
    train_end: int = 34  # train = 1..34, test = 35..49 (Weber et al.)
    shutdown: int = drift.SHUTDOWN
    n_trials: int = 15
    seeds: tuple[int, ...] = (0, 1, 2)
    gnn: gnn.GNNConfig = field(default_factory=gnn.GNNConfig)
    # Weber et al.'s GCN schedule (Adam, lr 0.001, 1000 epochs; no dropout or weight decay is stated, so none)
    paper_gcn: gnn.GNNConfig = field(default_factory=lambda: gnn.GNNConfig(lr=0.001, dropout=0.0, weight_decay=0.0, max_epochs=1000))
    n_boot: int = 2000
    n_boot_ap: int = 2000
    knn_k: int = 10
    retrain_delay: int = 1
    shap_licit: int = 1500
    leak_cuts: tuple[int, ...] = (10, 34, 43)


QUICK = Settings(first_ts=20, last_ts=45, val_start=29, n_trials=3, seeds=(0,),
                 gnn=gnn.GNNConfig(max_epochs=30, patience=10),
                 paper_gcn=gnn.GNNConfig(lr=0.001, dropout=0.0, weight_decay=0.0, max_epochs=30),
                 n_boot=200, n_boot_ap=200, shap_licit=200, leak_cuts=(34,))


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


class Timer:
    """Wall-clock seconds per stage; GPU stages are listed separately."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self.gpu: set[str] = set()

    def run(self, name: str, fn: Callable, gpu: bool = False):
        t0 = time.perf_counter()
        out = fn()
        self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t0
        if gpu and torch.cuda.is_available():
            self.gpu.add(name)
        return out


def cached(cache_dir: Path, name: str, spec: dict, fn: Callable[[], dict]) -> dict:
    """Arrays returned by ``fn``, stored as .npz under a hash of ``spec`` (everything that changes the output)."""
    key = hashlib.sha1(json.dumps({**spec, "version": VERSION}, sort_keys=True, default=str).encode()).hexdigest()[:12]
    path = cache_dir / "preds" / f"{name.replace(' ', '_').replace('+', 'p').replace(',', '')}-{key}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def array_digest(x: np.ndarray) -> str:
    """Short SHA-256 of an array's dtype, shape and values, for cache keys of models fitted on computed inputs."""
    h = hashlib.sha256(f"{x.dtype.str}{x.shape}".encode())
    h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test on a subset with tiny budgets")
    args = ap.parse_args()
    S = QUICK if args.quick else Settings()
    results = CACHE / "smoke" / "results" if args.quick else ROOT / "reports" / "results"
    figures = CACHE / "smoke" / "figures" if args.quick else ROOT / "reports" / "figures"
    results.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = datetime.now(timezone.utc)

    # ------------------------------------------------------------------ data, checks, graph features
    digests = timer.run("download", lambda: download(RAW))
    full = timer.run("load", lambda: load(RAW, CACHE))
    cross = crosscheck(full)
    log(f"data: {full.n:,} transactions, {len(full.src):,} edges; published statistics matched: {int(cross.match.sum())}/{len(cross)}")
    steps = timestep_table(full)
    d = full.subset((full.timestep >= S.first_ts) & (full.timestep <= S.last_ts))
    data_spec = {"features_sha": digests["elliptic_txs_features.csv.zip"][:16], "ts": [S.first_ts, S.last_ts]}

    g = timer.run("graph features", lambda: pd.DataFrame(cached(
        CACHE, "graph_features", {**data_spec, "fn": "graph_features"},
        lambda: graph_features(d.timestep, d.src, d.dst, d.x_local).to_dict("series"))))
    leak = timer.run("leakage check", lambda: check_no_future_leakage(d, g, list(S.leak_cuts)))
    log(f"graph features: {g.shape[1]} columns; max change when later time steps are removed: {leak.max_abs_difference.max():.2e}")
    fsets = feature_sets(d, g)

    ts, y = d.timestep.astype(int), d.y.astype(int)
    lab = y >= 0
    fit_m = lab & (ts < S.val_start)
    val_m = lab & (ts >= S.val_start) & (ts <= S.train_end)
    train_m = lab & (ts <= S.train_end)
    test_m = lab & (ts > S.train_end)
    y_val, y_test, ts_test = y[val_m], y[test_m], ts[test_m]
    test_steps = sorted(np.unique(ts_test).tolist())
    split_spec = {**data_spec, "val_start": S.val_start, "train_end": S.train_end}

    def tabular(name: str, fs: str, x: np.ndarray, params: dict | None, seed: int = 0, val: bool = True, scale: bool = True,
                inputs: dict | None = None) -> dict:
        """Cached fit and predictions; ``inputs`` identifies columns of ``x`` that the data digest does not determine."""
        def fn() -> dict:
            out = {}
            if val:
                t0 = time.perf_counter()
                out["val_prob"] = fit_predict(name, x[fit_m], y[fit_m], x[val_m], params, seed, scale)[1]
                out["val_seconds"] = np.array(time.perf_counter() - t0)
            t0 = time.perf_counter()
            out["test_prob"] = fit_predict(name, x[train_m], y[train_m], x[test_m], params, seed, scale)[1]
            out["test_seconds"] = np.array(time.perf_counter() - t0)
            return out
        spec = {**split_spec, "model": name, "fs": fs, "n_features": x.shape[1], "params": params, "seed": seed, "val": val, "scale": scale, **(inputs or {})}
        return cached(CACHE, f"{name}-{fs}", spec, fn)

    records: list[dict] = []  # one per (model, features, seed)

    def add(model: str, family: str, fs: str, seed: int, out: dict, **extra) -> None:
        records.append({"model": model, "family": family, "features": fs, "seed": seed, "val_prob": out.get("val_prob"),
                        "test_prob": out["test_prob"], **extra})

    # ------------------------------------------------------------------ 1. reproduction of the paper's table (time step included as a feature)
    def reproduce() -> pd.DataFrame:
        x94 = np.hstack([ts[:, None].astype(np.float32), d.x_local])
        x166 = np.hstack([x94, d.x_agg])
        variants = [("Logistic regression", "scikit-learn 1.9 defaults (lbfgs solver)", None, [0]),
                    ("Logistic regression", "liblinear solver (the scikit-learn default in 2019)", {"solver": "liblinear"}, [0]),
                    ("Random forest", "50 trees, 50 features per split (3 seeds)", None, [0, 1, 2])]
        rows = []
        for name, variant, p, seeds in variants:
            for fs, x in [("LF", x94), ("AF", x166)]:
                runs = [summary(y_test, tabular(name, f"paper-{fs}", x, p, seed=sd, val=False, scale=False)["test_prob"]) for sd in seeds]
                paper = PAPER_TABLE[(name, fs)]
                rows.append({"model": name, "features": fs, "variant": variant, "seeds": len(seeds),
                             **{m: float(np.mean([r[m] for r in runs])) for m in ["precision", "recall", "f1", "micro_f1"]},
                             "f1_min": min(r["f1"] for r in runs), "f1_max": max(r["f1"] for r in runs),
                             "paper_precision": paper[0], "paper_recall": paper[1], "paper_f1": paper[2], "paper_micro_f1": paper[3]})
        return pd.DataFrame(rows)

    repro = timer.run("paper reproduction", reproduce) if not args.quick else pd.DataFrame()
    if len(repro):
        log("reproduction F1 (paper): " + ", ".join(f"{r.model} {r.features} {r.variant[:9]} {r.f1:.3f} ({r.paper_f1:.3f})"
                                                     for r in repro.itertuples()))

    # ------------------------------------------------------------------ 2. Optuna tuning of the boosters on AF (validation time steps only)
    x_af = fsets["AF"][0]
    tuned, trials = {}, []
    for name in ["XGBoost", "LightGBM"]:
        def run_tune(name: str = name) -> dict:
            best, tr = tune(name, x_af[fit_m], y[fit_m], x_af[val_m], y_val, S.n_trials)
            return {"best": np.array(json.dumps(best)), "trials": np.array(tr.to_json(orient="records"))}
        res = timer.run("optuna", lambda: cached(CACHE, f"optuna-{name}", {**split_spec, "model": name, "trials": S.n_trials,
                                                                         "space": "v1"}, run_tune))
        tuned[name] = json.loads(str(res["best"]))
        trials.append(pd.read_json(io.StringIO(str(res["trials"]))))
        log(f"optuna {name}: best validation AP {trials[-1].val_ap.max():.3f} with {tuned[name]}")
    pd.concat(trials).to_csv(results / "tuning_trials.csv", index=False)

    # ------------------------------------------------------------------ 3. tabular grid: 4 models x 4 feature sets
    params = {"Logistic regression": None, "Random forest": None, "XGBoost": tuned["XGBoost"], "LightGBM": tuned["LightGBM"]}

    def grid() -> None:
        for name in TABULAR:
            for fs, (x, _) in fsets.items():
                add(name, name, fs, 0, tabular(name, fs, x, params[name]))
        add("XGBoost, default settings", "XGBoost", "AF", 0, tabular("XGBoost", "AF", x_af, {}))
        add("LightGBM, default settings", "LightGBM", "AF", 0, tabular("LightGBM", "AF", x_af, {}))

    timer.run("tabular models", grid)
    log(f"tabular grid done: {len(records)} configurations")

    # ------------------------------------------------------------------ 4. graph neural networks and the MLP control (GPU)
    tr_nodes, te_nodes = ts <= S.train_end, ts > S.train_end
    sub_tr, sub_te = d.subset(tr_nodes), d.subset(te_nodes)
    embeddings = {}

    def graphs() -> None:
        for fs in ["LF", "AF"]:
            x = fsets[fs][0]
            g_tr = gnn.make_graph(x[tr_nodes], sub_tr.src, sub_tr.dst, sub_tr.y, device)
            g_te = gnn.make_graph(x[te_nodes], sub_te.src, sub_te.dst, sub_te.y, device)
            for kind in gnn.KINDS:
                for seed in S.seeds:
                    want = kind == "GCN" and fs == "AF" and seed == S.seeds[0]
                    spec = {**split_spec, "kind": kind, "fs": fs, "seed": seed, "cfg": asdict(S.gnn), "emb": want}
                    out = cached(CACHE, f"gnn-{kind}-{fs}-s{seed}", spec, lambda: gnn.fit_predict(
                        kind, g_tr, ts[tr_nodes], g_te, S.gnn, seed, S.val_start, want_embeddings=want))
                    if want:
                        embeddings["train"], embeddings["test"] = out["emb_train"], out["emb_test"]
                    lab_te = sub_te.y >= 0
                    add(kind, kind, fs, seed, {"val_prob": out["val_prob"], "test_prob": out["test_prob"][lab_te]},
                        best_epoch=int(out["best_epoch"]), train_seconds=float(out["seconds"]))
                    log(f"{kind:9s} {fs}: seed {seed} best epoch {int(out['best_epoch'])}, {float(out['seconds']):.1f} s")
            if fs == "AF":  # the paper's GCN training schedule, to check the GCN result is not a tuning artefact
                for seed in S.seeds:
                    spec = {**split_spec, "kind": "GCN", "fs": fs, "seed": seed, "cfg": asdict(S.paper_gcn), "fixed": True}
                    out = cached(CACHE, f"gnn-GCN-paper-{fs}-s{seed}", spec, lambda: gnn.fit_predict(
                        "GCN", g_tr, ts[tr_nodes], g_te, S.paper_gcn, seed, S.val_start, fixed_epochs=S.paper_gcn.max_epochs))
                    add("GCN, paper schedule", "GCN", fs, seed, {"val_prob": out["val_prob"], "test_prob": out["test_prob"][sub_te.y >= 0]},
                        best_epoch=int(out["best_epoch"]), train_seconds=float(out["seconds"]))
                    log(f"GCN paper schedule {fs}: seed {seed}, {float(out['seconds']):.1f} s")

    timer.run("graph neural networks", graphs, gpu=True)

    # Random forest on AF + GCN node embeddings (the paper's AF+NE); no validation score because the
    # embeddings were trained with the validation labels.
    def with_embeddings() -> None:
        emb = np.zeros((d.n, embeddings["train"].shape[1]), dtype=np.float32)
        emb[tr_nodes], emb[te_nodes] = embeddings["train"], embeddings["test"]
        x = np.hstack([x_af, emb])
        add("Random forest", "Random forest", "AF+NE", 0, tabular("Random forest", "AF+NE", x, None, val=False,
                                                                       inputs={"embeddings": array_digest(emb)}))

    timer.run("tabular models", with_embeddings)

    # ------------------------------------------------------------------ 5. evaluation: metrics, bootstrap, significance
    def evaluate() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
        per_ts_rows, rows = [], []
        draws = timestep_draws(len(test_steps), S.n_boot, seed=0)
        draws_ap = draws[: S.n_boot_ap]
        configs = pd.DataFrame([{k: r[k] for k in ("model", "family", "features")} for r in records]).drop_duplicates()
        boot_f1, boot_ap = {}, {}
        for c in configs.itertuples(index=False):
            recs = [r for r in records if (r["model"], r["features"]) == (c.model, c.features)]
            counts = []
            for r in recs:
                pt = per_timestep(y_test, r["test_prob"], ts_test)
                per_ts_rows.append(pt.assign(model=c.model, family=c.family, features=c.features, seed=r["seed"]))
                counts.append(pt[["tp", "fp", "fn"]].to_numpy())
            key = (c.model, c.features)
            boot_f1[key] = bootstrap_f1(np.stack(counts), draws)
            boot_ap[key] = bootstrap_ap(y_test, [r["test_prob"] for r in recs], ts_test, draws_ap)
            tests = [summary(y_test, r["test_prob"]) for r in recs]
            vals = [summary(y_val, r["val_prob"]) for r in recs if r["val_prob"] is not None]
            row = {"model": c.model, "family": c.family, "features": c.features, "seeds": len(recs),
                   "val_ap": np.mean([v["ap"] for v in vals]) if vals else np.nan,
                   "val_f1": np.mean([v["f1"] for v in vals]) if vals else np.nan}
            for m in ["precision", "recall", "f1", "ap", "micro_f1"]:
                row[m] = float(np.mean([t[m] for t in tests]))
            row["f1_seed_sd"] = float(np.std([t["f1"] for t in tests])) if len(recs) > 1 else np.nan
            row["ap_seed_sd"] = float(np.std([t["ap"] for t in tests])) if len(recs) > 1 else np.nan
            row["f1_ci_low"], row["f1_ci_high"] = np.percentile(boot_f1[key], [2.5, 97.5])
            row["ap_ci_low"], row["ap_ci_high"] = np.percentile(boot_ap[key], [2.5, 97.5])
            if "best_epoch" in recs[0]:
                row["best_epoch"] = float(np.mean([r["best_epoch"] for r in recs]))
                row["train_seconds"] = float(np.mean([r["train_seconds"] for r in recs]))
            rows.append(row)
        res = pd.DataFrame(rows)
        per_ts = pd.concat(per_ts_rows, ignore_index=True)
        pp = drift.pre_post(per_ts, S.shutdown)
        for period_name in ["before", "after"]:
            sub = pp[pp.period == period_name].set_index(["model", "features"])
            res[f"f1_{period_name}_shutdown"] = [sub.f1.get((m, f), np.nan) for m, f in zip(res.model, res.features)]
            res[f"recall_{period_name}_shutdown"] = [sub.recall.get((m, f), np.nan) for m, f in zip(res.model, res.features)]
        ref = res.loc[res.val_ap.idxmax()]
        ref_key = (ref.model, ref.features)
        sig = []
        for key in boot_f1:
            if key == ref_key:
                continue
            row = res.set_index(["model", "features"]).loc[key]
            sig.append({"model": key[0], "features": key[1], "f1": row.f1, "f1_diff_vs_reference": row.f1 - ref.f1,
                        "f1_diff_ci_low": np.percentile(boot_f1[key] - boot_f1[ref_key], 2.5),
                        "f1_diff_ci_high": np.percentile(boot_f1[key] - boot_f1[ref_key], 97.5),
                        "f1_p": paired_p(boot_f1[key] - boot_f1[ref_key]),
                        "ap": row.ap, "ap_diff_vs_reference": row.ap - ref.ap,
                        "ap_diff_ci_low": np.percentile(boot_ap[key] - boot_ap[ref_key], 2.5),
                        "ap_diff_ci_high": np.percentile(boot_ap[key] - boot_ap[ref_key], 97.5),
                        "ap_p": paired_p(boot_ap[key] - boot_ap[ref_key])})
        sig = pd.DataFrame(sig)
        sig["f1_p_holm"] = holm(sig.f1_p.tolist())
        sig["ap_p_holm"] = holm(sig.ap_p.tolist())
        sig.insert(0, "reference", f"{ref.model} ({ref.features})")
        return res, per_ts, sig, f"{ref.model}|{ref.features}"

    res, per_ts, sig, ref_id = timer.run("evaluation", evaluate)
    ref_model, ref_fs = ref_id.split("|")
    ref_family = res.set_index(["model", "features"]).loc[(ref_model, ref_fs), "family"]
    log(f"reference (best validation AP): {ref_model} on {ref_fs}")
    res.sort_values("val_ap", ascending=False).to_csv(results / "model_results.csv", index=False)
    per_ts.drop(columns=["micro_f1"]).to_csv(results / "per_timestep.csv", index=False)
    sig.to_csv(results / "significance.csv", index=False)
    drift.pre_post(per_ts, S.shutdown).to_csv(results / "pre_post_shutdown.csv", index=False)

    # best tree model by validation AP (the SHAP and retraining subject)
    trees = res[res.family.isin(["Random forest", "XGBoost", "LightGBM"]) & res.val_ap.notna() & ~res.model.str.contains("default")]
    best_tree = trees.loc[trees.val_ap.idxmax()]
    tree_name, tree_fs = best_tree.family, best_tree.features
    x_tree, names_tree = fsets[tree_fs]
    log(f"best tree model (validation AP): {tree_name} on {tree_fs}")

    # ------------------------------------------------------------------ 6. evaluation pitfalls: random split, label leakage
    def pitfalls() -> pd.DataFrame:
        rows = []
        idx = np.flatnonzero(lab)
        tr_i, te_i = train_test_split(idx, test_size=0.3, stratify=y[idx], random_state=0)
        leaky = neighbour_label_share(d.src, d.dst, y, known=lab).to_numpy()
        for name, fs in dict.fromkeys([("Random forest", "AF"), (tree_name, tree_fs)]):
            x, p = fsets[fs][0], params.get(name)
            temporal = res.set_index(["model", "features"]).loc[(name, fs)]
            rows.append({"model": name, "features": fs, "setting": "Temporal split (train 1-34, test 35-49)",
                         "f1": temporal.f1, "ap": temporal.ap, "precision": temporal.precision, "recall": temporal.recall})
            out = cached(CACHE, f"random-split-{name}-{fs}", {**split_spec, "model": name, "fs": fs, "params": p},
                         lambda: {"prob": fit_predict(name, x[tr_i], y[tr_i], x[te_i], p)[1]})
            s = summary(y[te_i], out["prob"])
            rows.append({"model": name, "features": fs, "setting": "Random 70/30 split of labelled transactions",
                         "f1": s["f1"], "ap": s["ap"], "precision": s["precision"], "recall": s["recall"]})
            xl = np.hstack([x, leaky])
            out = cached(CACHE, f"leaky-{name}-{fs}", {**split_spec, "model": name, "fs": fs, "params": p},
                         lambda: {"prob": fit_predict(name, xl[train_m], y[train_m], xl[test_m], p)[1]})
            s = summary(y_test, out["prob"])
            rows.append({"model": name, "features": fs, "setting": "Temporal split + illicit-neighbour share from all labels (leaky)",
                         "f1": s["f1"], "ap": s["ap"], "precision": s["precision"], "recall": s["recall"]})
        return pd.DataFrame(rows)

    pit = timer.run("pitfalls", pitfalls)
    pit.to_csv(results / "evaluation_pitfalls.csv", index=False)

    # ------------------------------------------------------------------ 7. drift: neighbourhoods, feature shift, retraining
    def drift_analysis() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        ref_x, ref_y = x_af[train_m], y[train_m]
        groups = {
            "Training illicit (1-34)": train_m & (y == 1),
            "Test illicit before shutdown": test_m & (y == 1) & (ts < S.shutdown),
            "Test illicit after shutdown": test_m & (y == 1) & (ts >= S.shutdown),
            "Test licit before shutdown": test_m & (y == 0) & (ts < S.shutdown),
            "Test licit after shutdown": test_m & (y == 0) & (ts >= S.shutdown),
        }
        tree_rec = next(r for r in records if (r["model"], r["features"]) == (tree_name, tree_fs))
        score = np.full(d.n, np.nan)
        score[test_m] = tree_rec["test_prob"]
        nb_rows = []
        for gname, m in groups.items():
            if gname.startswith("Training"):  # leave-one-out: drop each transaction's own match
                share = drift.knn_illicit_share(ref_x, ref_y, x_af[m], k=S.knn_k + 1)
                share = (share * (S.knn_k + 1) - 1) / S.knn_k
            else:
                share = drift.knn_illicit_share(ref_x, ref_y, x_af[m], k=S.knn_k)
            nb_rows.append({"group": gname, "transactions": int(m.sum()), "mean_illicit_share": share.mean(),
                            "median_illicit_share": float(np.median(share)), "share_majority_licit": float((share < 0.5).mean()),
                            "share_no_illicit_neighbour": float((share == 0).mean()),
                            "flagged_by_best_tree": float((score[m] >= 0.5).mean()) if not gname.startswith("Training") else np.nan})
        nb = pd.DataFrame(nb_rows)
        names = LOCAL_NAMES + AGG_NAMES
        before = drift.ks_shift(x_af[groups["Training illicit (1-34)"]], x_af[groups["Test illicit before shutdown"]], names)
        after = drift.ks_shift(x_af[groups["Training illicit (1-34)"]], x_af[groups["Test illicit after shutdown"]], names)
        licit = drift.ks_shift(x_af[train_m & (y == 0)], x_af[groups["Test licit after shutdown"]], names)
        ks = before.rename(columns={"ks": "ks_illicit_before"}).merge(after.rename(columns={"ks": "ks_illicit_after"}), on="feature")
        ks = ks.merge(licit.rename(columns={"ks": "ks_licit_after"}), on="feature")
        ks["group"] = ks.feature.map(feature_group)
        ks = ks.sort_values("ks_illicit_after", ascending=False, ignore_index=True)
        x_lab, y_lab, ts_lab = x_tree[lab], y[lab], ts[lab]
        retr = cached(CACHE, f"retrain-{tree_name}-{tree_fs}", {**split_spec, "model": tree_name, "fs": tree_fs, "params": params[tree_name],
                                                                 "delay": S.retrain_delay, "steps": test_steps},
                      lambda: drift.retrain_simulation(tree_name, params[tree_name], x_lab, y_lab, ts_lab, test_steps,
                                                       S.retrain_delay).to_dict("series"))
        retr = pd.DataFrame(retr).assign(strategy=f"Retrained before every step (labels up to t-{S.retrain_delay})")
        frozen = per_ts[(per_ts.model == tree_name) & (per_ts.features == tree_fs)].assign(strategy="Frozen (trained on 1-34)")
        cols = ["strategy", "timestep", "labelled", "illicit", "tp", "fp", "fn", "precision", "recall", "f1", "ap"]
        retrain = pd.concat([frozen[cols], retr[cols + ["train_transactions", "train_illicit"]]], ignore_index=True)
        retrain.insert(0, "model", f"{tree_name} ({tree_fs})")
        return nb, ks, retrain

    nb, ks, retrain = timer.run("drift", drift_analysis)
    nb.to_csv(results / "drift_neighbours.csv", index=False)
    ks.to_csv(results / "drift_feature_shift.csv", index=False)
    retrain.to_csv(results / "retraining.csv", index=False)
    log("kNN illicit share: " + ", ".join(f"{r.group} {r.mean_illicit_share:.2f}" for r in nb.itertuples()))

    # ------------------------------------------------------------------ 8. SHAP for the best tree model
    def explain_best() -> tuple[pd.DataFrame, pd.DataFrame]:
        model = make_model(tree_name, params[tree_name], seed=0)
        model.fit(x_tree[train_m], y[train_m])
        rng = np.random.default_rng(0)
        ill = np.flatnonzero(test_m & (y == 1))
        lic = rng.choice(np.flatnonzero(test_m & (y == 0)), size=min(S.shap_licit, int((test_m & (y == 0)).sum())), replace=False)
        idx = np.sort(np.r_[ill, lic])
        values, base = explain.tree_shap(model, x_tree[idx])
        imp = explain.importance(values, names_tree)
        labels = pd.DataFrame({"label": np.where(y[idx] == 1, "illicit", "licit"), "period": drift.period(ts[idx], S.shutdown)})
        grp = explain.group_contributions(values, names_tree, labels)
        top = imp.feature.head(10).tolist()
        cols = [names_tree.index(f) for f in top]
        per = pd.DataFrame(values[:, cols], columns=top).assign(**labels).groupby(["label", "period"]).mean().reset_index()
        per = per.melt(id_vars=["label", "period"], var_name="feature", value_name="mean_shap")
        grp.insert(0, "model", f"{tree_name} ({tree_fs})")
        imp.insert(0, "model", f"{tree_name} ({tree_fs})")
        return imp.assign(base_value=base), pd.concat([grp.assign(level="group"), per.rename(columns={"feature": "group"}).assign(level="feature")])

    imp, grp = timer.run("shap", explain_best)
    imp.to_csv(results / "shap_importance.csv", index=False)
    grp.to_csv(results / "shap_contributions.csv", index=False)
    log("top SHAP features: " + ", ".join(imp.feature.head(5)))

    # ------------------------------------------------------------------ 9. tables, metadata, MLflow, figures
    cross_rows = cross.assign(check="published statistic")
    leak_rows = pd.DataFrame({"statistic": [f"graph features of time step {r.cut_timestep} after removing later steps: max |change|"
                                            for r in leak.itertuples()],
                              "published": 0, "observed": leak.max_abs_difference, "match": leak.max_abs_difference < 1e-5,
                              "check": "leakage"})
    comp = pd.DataFrame([{"statistic": "time steps that are one connected component", "published": 49,
                          "observed": int((steps.components == 1).sum()), "match": int((steps.components == 1).sum()) == 49,
                          "check": "published statistic"}])
    pd.concat([cross_rows, comp, leak_rows], ignore_index=True).to_csv(results / "data_crosscheck.csv", index=False)
    steps.to_csv(results / "timesteps.csv", index=False)
    if len(repro):
        repro.to_csv(results / "paper_reproduction.csv", index=False)

    init_mlflow(ROOT if not args.quick else CACHE / "smoke")
    for r in res.itertuples():
        log_result(f"{r.model} | {r.features}", {"model": r.model, "features": r.features, "seeds": r.seeds,
                                                 "params": params.get(r.family) if "default" not in r.model else "default"},
                   {k: getattr(r, k) for k in ["val_ap", "f1", "ap", "precision", "recall", "f1_before_shutdown", "f1_after_shutdown"]})

    meta = {
        "started_utc": started.isoformat(timespec="seconds"),
        "quick": args.quick,
        "settings": {k: v for k, v in asdict(S).items() if k != "gnn"},
        "gnn_config": asdict(S.gnn),
        "data": {"source": "data.pyg.org/datasets/elliptic (PyTorch Geometric mirror of the Kaggle Elliptic Data Set)",
                 "sha256": digests, "transactions": full.n, "edges": int(len(full.src)), "published": PUBLISHED,
                 "train_labelled": int(train_m.sum()), "train_illicit": int((y[train_m] == 1).sum()),
                 "validation_labelled": int(val_m.sum()), "test_labelled": int(test_m.sum()),
                 "test_illicit": int((y_test == 1).sum()),
                 "test_illicit_after_shutdown": int(((y_test == 1) & (ts_test >= S.shutdown)).sum())},
        "feature_sets": {k: len(v[1]) for k, v in fsets.items()},
        "tuned_params": tuned, "default_params": {"XGBoost": XGB_DEFAULT, "LightGBM": LGB_DEFAULT, "Random forest": RF_PAPER},
        "reference_model": {"model": ref_model, "family": ref_family, "features": ref_fs},
        "best_tree_model": {"model": tree_name, "features": tree_fs},
        "timings_s": {k: round(v, 1) for k, v in timer.stages.items()},
        "gpu_stages": sorted(timer.gpu),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                     "optuna": optuna.__version__, "shap": shap.__version__, "torch": torch.__version__,
                     "torch_geometric": torch_geometric.__version__},
    }
    (results / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    for p in make_all(results, figures):
        log(f"wrote {p.name}")
    log(f"done; stage seconds: {meta['timings_s']}")


if __name__ == "__main__":
    main()
