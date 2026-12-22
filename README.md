<!-- header:start -->
<div align="center">

<img src=".github/assets/banner.png" alt="Boosted trees beat graph neural nets on Bitcoin Tree models and graph neural networks compared on 203,769 Bitcoin transactions, split by time." width="100%">

<br>

[![CI](https://github.com/ChetanYarlagadda/bitcoin-aml-graph-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ChetanYarlagadda/bitcoin-aml-graph-ml/actions/workflows/ci.yml)
![models: LightGBM + XGBoost](https://img.shields.io/badge/models-LightGBM_%2B_XGBoost-1b1b1f?style=flat-square)
![GNN: PyTorch Geometric](https://img.shields.io/badge/GNN-PyTorch_Geometric-1b1b1f?style=flat-square)
![data: Elliptic](https://img.shields.io/badge/data-Elliptic-1b1b1f?style=flat-square)
![explain: SHAP](https://img.shields.io/badge/explain-SHAP-1b1b1f?style=flat-square)
[![license: MIT](https://img.shields.io/badge/license-MIT-1b1b1f?style=flat-square)](LICENSE)

**[Key findings](#key-findings)** · **[Results](#results)** · **[Method](#method)** · **[Limitations](#validation-and-limitations)**

</div>
<!-- header:end -->

## What this is

Some Bitcoin payments come from scams, ransomware and dark markets. This project trains models on past labelled transactions and tests whether they can flag illicit ones in the weeks that follow, and whether the web of payments between transactions helps.

**Boosted tree models beat every graph neural network** (F1 0.821 against 0.672). The less flattering result is reported too: **every model stops working after a dark market shuts down** mid-test, and retraining recovers only after about ten weeks.

**Can a model trained on past Bitcoin transactions flag illicit ones in the weeks that follow, and does the
transaction graph help?** This project compares logistic regression, random forests, XGBoost and LightGBM (on local,
aggregated and leakage-safe graph features) with graph neural networks (GCN, GraphSAGE, GAT in PyTorch Geometric) on
the Elliptic data set: 203,769 Bitcoin transactions in 49 two-week time steps, 4,545 of them labelled illicit
(scams, ransomware, dark markets and similar).

It mirrors the problem of a payments fraud or AML team: models are trained on labelled history and must score
future traffic, while the criminals change behaviour. Every model is therefore trained on time steps 1-34 and
tested on 35-49, a dark-market shutdown in the test period is analysed as concept drift, and the published
baselines are reproduced before anything is compared.

![Illicit F1 per test time step for four models, collapsing after the dark-market shutdown at step 43](reports/figures/01_per_timestep_f1.png)

## Key findings

| Model (test time steps 35-49) | Features | Illicit F1 [95% CI] | Precision / recall | Average precision [95% CI] |
|---|---|---:|---:|---:|
| **LightGBM** (Optuna-tuned, best validation AP) | AF + graph | **0.821** [0.65, 0.90] | 0.956 / 0.719 | **0.809** [0.60, 0.91] |
| XGBoost (Optuna-tuned) | AF + graph | 0.823 [0.65, 0.90] | 0.950 / 0.726 | 0.809 [0.60, 0.91] |
| Random forest (paper settings) | AF | 0.805 [0.63, 0.89] | 0.905 / 0.724 | 0.783 [0.57, 0.89] |
| GraphSAGE (3 seeds) | AF | 0.672 [0.48, 0.77] | 0.824 / 0.568 | 0.693 [0.45, 0.81] |
| MLP, same training loop without edges (3 seeds) | LF | 0.623 [0.39, 0.76] | 0.542 / 0.731 | 0.615 [0.33, 0.82] |
| GAT (3 seeds) | LF | 0.587 [0.40, 0.69] | 0.536 / 0.649 | 0.649 [0.42, 0.76] |
| GCN (3 seeds) | AF | 0.427 [0.26, 0.52] | 0.409 / 0.447 | 0.342 [0.17, 0.46] |
| Logistic regression | AF + graph | 0.493 [0.30, 0.62] | 0.381 / 0.698 | 0.478 [0.22, 0.66] |

<sub>LF = 93 local transaction features, AF = LF + Elliptic's 72 aggregated neighbourhood features, "+ graph" = 190
graph features computed here. F1 at a 0.5 threshold, the paper's metric. CIs resample the 15 test time steps (2,000
draws). All 28 configurations are in [`model_results.csv`](reports/results/model_results.csv).</sub>

1. **Trees beat every graph neural network.** The reference model (LightGBM on AF + graph features, chosen by
   validation AP) reaches F1 0.821 and average precision 0.809. The best GNN, GraphSAGE, trails by 0.149 F1
   (95% CI [−0.222, −0.099]) and 0.116 AP; every GNN, MLP and logistic regression configuration is significantly
   worse (Holm-adjusted p = 0.0135, the smallest value possible with 2,000 draws and 27 comparisons).
2. **Leakage-safe graph features do the work of Elliptic's aggregated features.** Degrees, PageRank and the mean
   features of the funding and receiving transactions lift the tree models on local features from 0.770-0.782 to
   0.811-0.813 F1, the level of Elliptic's own aggregates (0.805-0.820). On top of AF they add less than 0.01.
   Recomputing them on graphs truncated after steps 10, 34 and 43 changes nothing: no future information leaks in.
3. **Message passing helps only when the node keeps its own voice.** Against an MLP trained the same way without
   edges, GraphSAGE gains (0.663 vs 0.623 F1 on LF; 0.725 vs 0.615 AP), GAT is level and GCN loses badly (0.349).
   GCN averages each transaction into its neighbourhood, and here the transaction's own features carry most of the
   signal: SHAP puts 8.8 log-odds of mean |attribution| on local features against 0.2 on graph structure.
4. **Every model collapses after the dark-market shutdown.** The reference model scores F1 0.908 on steps 35-42
   and 0.032 on 43-49 (3 of 169 illicit transactions found); no model exceeds 0.05. The new illicit transactions
   look licit: only 9% of their 10 nearest training transactions are illicit (68% before the shutdown, 7-8% for licit
   transactions), and their features moved four times as far from the training illicit class (median KS 0.415 vs
   0.105) while licit transactions barely moved (0.127).
5. **Retraining on fresh labels recovers, but late.** Refitted before every test step with all labels up to the
   previous step, the model still finds only 2 of 77 illicit transactions in steps 43-47, then 43 of 92 in steps
   48-49 (F1 0.637, vs 1 of 92 frozen). This sharpens the paper's statement that retraining does not reliably catch
   the new pattern: it does, after about five steps (ten weeks) of new labels.
6. **Shortcuts inflate the scores.** A random 70/30 split lifts the reference model from F1 0.821 to 0.952 (AP
   0.809 to 0.988); adding an illicit-neighbour share computed from all labels, a common feature that reads test
   labels, adds 0.043 F1. The published random-forest baseline reproduces (F1 0.808 over 3 seeds vs 0.788 in the
   paper).

## Results

### Reproducing the published baselines

Weber et al. (2019) report the illicit-class F1 of logistic regression and a random forest (50 trees, 50 features
per split) on the same split, with the time step included as a feature. With the same settings
([`paper_reproduction.csv`](reports/results/paper_reproduction.csv)):

| Model | Features | This project | Paper |
|---|---|---:|---:|
| Random forest (3 seeds) | AF (166) | 0.808 (0.800-0.813) | 0.788 |
| Random forest (3 seeds) | LF (94) | 0.774 (0.770-0.783) | 0.694 |
| Logistic regression, liblinear (the scikit-learn default in 2019) | AF | 0.450 | 0.481 |
| Logistic regression, liblinear | LF | 0.361 | 0.457 |
| Logistic regression, lbfgs (today's default; stops at 100 iterations) | AF / LF | 0.397 / 0.326 | 0.481 / 0.457 |
| GCN, paper schedule (lr 0.001, 1,000 epochs; 3 seeds, no time step) | AF | 0.531 | 0.628 |

The random forest matches or beats the published numbers. Logistic regression is sensitive to the solver: the
paper predates scikit-learn 0.22, when the default solver changed from liblinear to lbfgs, and switching back
recovers most of the AF gap. GCN stays below the paper even with its schedule; with early stopping it scores 0.427,
so the schedule explains part of the difference and the rest is likely in implementation details the paper does not
give.

### Model comparison

![Test F1 and average precision with confidence intervals for every model and feature set](reports/figures/02_model_comparison.png)

Paired differences against the reference model use the same time-step bootstrap draws and are Holm-corrected over
27 comparisons ([`significance.csv`](reports/results/significance.csv)). XGBoost and LightGBM on AF, AF + graph and
LF + graph, the random forest on LF + graph and AF + graph, and the default-settings boosters are all within 0.011
F1 of the reference and not significantly different on F1. Every model on local features alone, the random forest
on AF and on AF + GCN embeddings, and all neural and linear models are significantly worse. Tuning matters little: 15 Optuna trials per booster
reach validation AP 0.990-0.992, and the untuned LightGBM scores 0.819 on AF against 0.814 tuned.

Validation AP is 0.99 for the leading models but test AP only 0.81: the test period is harder, mainly because of the
shutdown.

### What graph information adds

![Test F1 and AP by feature set for every model family](reports/figures/03_message_passing.png)

| Model | LF | LF + graph | AF | AF + graph |
|---|---:|---:|---:|---:|
| Random forest | 0.770 | 0.813 | 0.805 | 0.812 |
| XGBoost | 0.782 | 0.811 | 0.820 | 0.823 |
| LightGBM | 0.771 | 0.812 | 0.814 | 0.821 |
| Logistic regression | 0.497 | 0.422 | 0.411 | 0.493 |
| MLP / GCN / GraphSAGE / GAT | 0.623 / 0.349 / 0.663 / 0.587 | | 0.613 / 0.427 / 0.672 / 0.573 | |

<sub>Illicit F1 on the test steps; neural models are 3-seed means (seed standard deviation 0.004-0.045).</sub>

For the trees, the 190 graph features computed from the public graph are as useful as Elliptic's 72 aggregated
features (the paper notes that some of the 166 features use non-public data), and the two together add little. LightGBM on LF is
0.050 F1 below the reference (Holm p = 0.0135); on LF + graph the gap is 0.009 and not significant. Appending GCN node
embeddings to AF, the paper's "AF+NE", does not help the random forest here (0.802 vs 0.805).

The neural models show why architecture matters on this graph. GraphSAGE keeps a separate weight for the node
itself and beats the edge-free MLP; GCN mixes the node's features into a degree-normalised average of its
neighbourhood and falls far below it. A unit test reproduces the mechanism on a toy graph: MLP and GraphSAGE learn a
rule on the node's own feature perfectly, GCN reaches about 80%.

### The dark-market shutdown

![Nearest-neighbour illicit share by group, and frozen vs retrained F1 per test step](reports/figures/04_drift.png)

The paper notes a dark-market closure at time step 43 after which all its methods fail. Here too: pooled over steps
43-49, the best F1 of any model is 0.048 (logistic regression) and the tree models find 3 of 169 illicit
transactions ([`pre_post_shutdown.csv`](reports/results/pre_post_shutdown.csv)). Three analyses show what changed
([`drift_neighbours.csv`](reports/results/drift_neighbours.csv), [`drift_feature_shift.csv`](reports/results/drift_feature_shift.csv)):

| Group (test steps) | Transactions | Illicit share of 10 nearest training neighbours | Licit majority | No illicit neighbour | Flagged by the reference model |
|---|---:|---:|---:|---:|---:|
| Training illicit (1-34, self excluded) | 3,462 | 0.854 | 12.0% | 2.9% | |
| Illicit before shutdown (35-42) | 914 | 0.685 | 25.1% | 10.2% | 84.9% |
| **Illicit after shutdown (43-49)** | 169 | **0.094** | **95.9%** | 58.6% | **1.8%** |
| Licit before shutdown | 9,069 | 0.082 | 93.6% | 74.2% | 0.2% |
| Licit after shutdown | 6,518 | 0.073 | 95.5% | 71.5% | 0.2% |

- **Neighbourhoods.** Post-shutdown illicit transactions sit among licit training transactions, so any model that
  learned the old illicit pattern scores them as licit.
- **Feature shift.** The median Kolmogorov-Smirnov distance to the training illicit transactions is 0.105 for test
  illicit transactions before the shutdown and 0.415 after it; licit transactions after the shutdown are 0.127 from
  the training licit ones. The illicit class changed; the licit traffic did not.
- **Retraining.** With labels arriving one step late, retraining before every step leaves steps 43-47 at 2 of 77
  found and recovers in 48-49 (43 of 92). Pooled over 43-49 it reaches F1 0.413 (precision 0.918, recall 0.266)
  against 0.032 frozen ([`retraining.csv`](reports/results/retraining.csv)).

### What the model relies on

![SHAP importance of the top features and group contributions before and after the shutdown](reports/figures/05_shap.png)

SHAP values (TreeExplainer) for the reference model on all 1,083 test illicit and 1,500 sampled test licit
transactions ([`shap_importance.csv`](reports/results/shap_importance.csv)): local features carry 8.8 log-odds of
summed mean |SHAP|, the neighbour means 4.3, Elliptic's aggregated features 4.1 and graph structure 0.2. For illicit
transactions before the shutdown the local features add 11.0 log-odds on average, the aggregated features 2.1 and the
neighbour means 2.0; after the shutdown these fall to 0.8, 0.3 and 0.6. The strongest feature, local_53, adds +1.67
to illicit transactions before the shutdown and −0.20 after it.

### How evaluation shortcuts inflate the scores

![F1 under temporal split, random split and leaky neighbour labels, and the reproduction of the published baselines](reports/figures/06_pitfalls.png)

| Setting ([`evaluation_pitfalls.csv`](reports/results/evaluation_pitfalls.csv)) | Random forest (AF) F1 / AP | LightGBM (AF + graph) F1 / AP |
|---|---:|---:|
| Temporal split, train 1-34, test 35-49 | 0.805 / 0.783 | 0.821 / 0.809 |
| Random 70/30 split of labelled transactions | 0.934 / 0.970 | 0.952 / 0.988 |
| Temporal split + illicit-neighbour share from all labels (leaky) | 0.858 / 0.863 | 0.864 / 0.891 |

A random split hides the drift and puts transactions from the same weeks in training and test. The neighbour-label
feature reads labels of test transactions; an honest version cannot exist at scoring time, because every neighbour
of a new transaction is in the same, unlabelled time step.

![Labelled transactions and illicit share per time step with the train, validation and test periods](reports/figures/00_data.png)

## Data

| | |
|---|---|
| Source | The Elliptic Data Set, released by [Elliptic](https://www.elliptic.co) with Weber et al., [*Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*](https://arxiv.org/abs/1908.02591) (KDD 2019 Workshop on Anomaly Detection in Finance). The canonical copy is on Kaggle (`ellipticco/elliptic-data-set`), which needs an API key; the pipeline downloads the same three CSV files from the PyTorch Geometric mirror (`data.pyg.org/datasets/elliptic`, used by `torch_geometric.datasets.EllipticBitcoinDataset`) and checks them against pinned SHA-256 digests |
| Graph | 203,769 Bitcoin transactions (nodes) and 234,355 directed payment flows (edges) in 49 time steps about two weeks apart; each time step is one connected component and no edge links two time steps |
| Labels | 4,545 illicit (2%), 42,019 licit (21%), the rest unlabelled. Elliptic labelled a transaction by the category of the entity that created it: scams, malware, ransomware, terrorist organisations and Ponzi schemes are illicit; exchanges, wallet providers and miners are licit |
| Features | 166 anonymised features per transaction: the time step, 93 further *local* features (inputs and outputs, fee, volume and other transaction statistics) and 72 *aggregated* features that Elliptic computed from the one-hop neighbourhood. Feature names were not released, so they appear here as `local_01..93` and `agg_01..72` |
| License | CC BY-NC-ND 4.0 (Kaggle listing). The data are not redistributed here: `data/` is git-ignored and only aggregate results (metrics, per-time-step counts, feature importances) are committed |

All nine statistics the paper states about the data (node, edge, label and feature counts, 49 time steps, no edges
between time steps) are reproduced from the mirror, and all 49 time steps are single connected components
([`data_crosscheck.csv`](reports/results/data_crosscheck.csv), per step in [`timesteps.csv`](reports/results/timesteps.csv)).

## Method

**Split.** The paper's temporal split: train on time steps 1-34 (29,894 labelled transactions, 11.6% illicit), test
on 35-49 (16,670 labelled, 1,083 illicit). Tuning and model selection use only the training period: models are
fitted on 1-24 and scored on 25-34; the final model of each configuration is refitted on 1-34 and scored once on
the test steps. Only labelled transactions are scored, with illicit as the positive class.

**Feature sets.** The time step is not a feature in the main comparison (trees cannot extrapolate it, so it would
only mark "late"); the reproduction above includes it to match the paper.

| Set | Columns | Contents |
|---|---:|---|
| LF | 93 | local transaction features |
| AF | 165 | LF + Elliptic's 72 aggregated features |
| LF + graph / AF + graph | 283 / 355 | + 190 graph features: in-degree, out-degree, PageRank within the time step (scaled to mean 1), number of transactions within two hops, and the mean of every local feature over the funding (in) and the receiving (out) transactions |

**Leakage safety.** The graph features take the graph and the node features only, never labels, and PageRank runs
inside each time step. Because no edge links two time steps, a transaction's features depend only on its own time
step. The pipeline verifies this on the real data by recomputing the features on the graph truncated after steps
10, 34 and 43 (maximum change 0), and a unit test checks that scrambling a later time step leaves earlier rows
unchanged. The neural models train inductively on the subgraph of the training steps and are applied to the
separate test subgraph.

**Models.**

| Model | Settings |
|---|---|
| Logistic regression | standardised features, L2, lbfgs (3,000 iterations) |
| Random forest | 50 trees, 50 features per split (the paper's settings) |
| XGBoost, LightGBM | 15 Optuna TPE trials each, maximising validation AP on AF; the tuned settings are reused for every feature set; default settings also reported on AF |
| MLP | 2 layers, 100 hidden units, the GNN training loop without edges |
| GCN, GraphSAGE (mean), GAT | 2 layers, 100 hidden units (GAT: 4 heads × 25), dropout 0.3, Adam (lr 0.01, weight decay 5e-4), cross-entropy weighted 0.3 / 0.7 for licit / illicit as in the paper, edges in both directions |

Neural models train full-batch on the GPU with early stopping on validation AP (patience 40, at most 300 epochs),
then are refitted on steps 1-34 for the chosen number of epochs; three seeds each. Tree models use one seed and 2
CPU threads.

**Metrics and statistics.** Illicit precision, recall and F1 at a 0.5 probability threshold, and average precision
(area under the precision-recall curve, AP = Σ (Rₖ − Rₖ₋₁) Pₖ), which needs no threshold. Confidence intervals
resample the 15 test time steps (2,000 draws), which respects the correlation of transactions within a step;
paired differences against the reference model use the same draws and are Holm-corrected. The reference is the
configuration with the best validation AP, chosen before looking at the test steps.

**Drift analysis.** For test transactions before and after step 43: the illicit share among the 10 nearest
labelled training transactions (standardised AF features, Euclidean), per-feature two-sample Kolmogorov-Smirnov
distances, SHAP contributions by feature group, and a simulation that refits the reference model before every test
step on all labels up to the previous step.

**Tracking.** Every configuration is logged as an MLflow run (local SQLite store in `mlruns/`, git-ignored).

## Validation and limitations

- **A small, drifting test set.** The test period has 1,083 illicit transactions, only 169 after the shutdown, and
  the 15 time steps differ a lot; the time-step bootstrap intervals are therefore wide (0.65-0.90 F1 for the
  reference model), and neighbouring tree configurations cannot be separated.
- **Labels.** Elliptic labelled transactions with heuristics about the creating entity; 77% are unlabelled and are
  never scored, so the results describe the labelled subset, which may be easier than the rest.
- **Preprocessed features.** The features are anonymised and were standardised by Elliptic over the whole period,
  test steps included. Six aggregated features (agg_07, 08, 10, 43, 44, 46) separate training from test
  transactions almost perfectly for both classes (KS 0.94-1.00) and behave like time stamps; none ranks in the
  reference model's top 40 SHAP features.
- **Limited tuning.** Tree models use one seed; the boosters' 15 Optuna trials were run on AF only and reused for the
  other feature sets; the GNNs were not tuned beyond early stopping, and temporal GNNs (EvolveGCN) and the paper's
  Skip-GCN were not tried. The GCN result stays below the paper's even with its training schedule.
- **Fixed threshold.** F1 uses the paper's 0.5 threshold; an operating point chosen for a review budget could rank
  models differently, which is why average precision is reported alongside.
- **Optimistic retraining.** The retraining simulation assumes labels arrive one step (two weeks) later; real AML
  labels often take months, which would delay the recovery further.
- **Leakage demonstration.** Only one leaky feature (the illicit-neighbour share) is tested; other leaks, such as
  normalising with test-period statistics, are not quantified.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
python scripts/run_pipeline.py            # full run: downloads ~153 MB once; about 12 min on a laptop (RTX 4050, 2 CPU threads)
python scripts/run_pipeline.py --quick    # smoke test on time steps 20-45 with tiny budgets; outputs go to data/cache/smoke/
python scripts/make_figures.py            # redraw figures from reports/results/
pytest
```

Graph features, every model's predictions, the Optuna studies and the GNN outputs are cached in `data/cache/` under
keys that include their settings and the data digest (plus a digest of the GCN embeddings for AF+NE), so re-runs
only recompute what changed. The GNNs take about
5 GPU-minutes in total, 2 of them for the 1,000-epoch paper-schedule GCN.

## Project structure

```
amlgraph/
  data.py            pinned download + SHA-256 check, parsing, subgraphs, check against the published statistics
  graph_features.py  leakage-safe graph features, the truncation check, feature sets, the leaky label feature (demo only)
  models.py          logistic regression, random forest, XGBoost, LightGBM (2 threads) and the Optuna study
  gnn.py             MLP, GCN, GraphSAGE and GAT in PyTorch Geometric: inductive full-batch training, early stopping
  metrics.py         illicit P/R/F1, average precision, per-time-step tables, time-step bootstrap, Holm
  drift.py           pre/post-shutdown tables, nearest-neighbour shares, KS shift, retraining simulation
  explain.py         SHAP (TreeExplainer) importances and group contributions
  tracking.py        MLflow logging
  figures.py         all report figures
  plotting.py        shared colorblind-safe styling
scripts/             run_pipeline.py (all experiments), make_figures.py
notebooks/           analysis.ipynb, the walkthrough with every table
reports/             figures/ and results/ (every number quoted above)
tests/               pytest suite (graph features and leakage, metrics and bootstrap, parsing, models, GNNs and their early stopping, SHAP, drift, prediction cache)
.github/workflows/   CI: pyflakes and the pytest suite on CPU-only PyTorch (synthetic graphs, no data download)
```

## License

MIT; see [LICENSE](LICENSE). The Elliptic Data Set is licensed CC BY-NC-ND 4.0 by Elliptic and is not
redistributed here. Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T. and Leiserson,
C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial
Forensics. KDD '19 Workshop on Anomaly Detection in Finance.

---

<div align="center">
<sub>Built by <a href="https://chetansaiyarlagadda.com">Chetan Sai Yarlagadda</a> · <a href="https://github.com/ChetanYarlagadda">more projects</a></sub>
</div>
