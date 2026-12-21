# Company Bankruptcy Prediction — cluster, then stack

Predicting which Taiwanese companies will go bankrupt from 95 financial ratios, when only **3.4 %** of
the training companies actually did. The approach groups similar companies with K-Means and trains a
separate **stacking ensemble** for each group, so the rare bankrupt companies are learned against
peers in similar condition instead of being drowned out by the whole market.

> Built as a 4-person team project for *CS 559 Machine Learning: Fundamentals and Applications*
> (Spring 2025). I owned subgroup 3: its SMOTE-balanced **SVM + KNN + Decision Tree → Logistic
> Regression** stack is the default design for every subgroup in this repo. The repo re-implements
> the whole pipeline as a tested Python package, fixes the data-leakage problems in the original
> notebooks, and scores the model on the held-out test set for the first time.

![Held-out test set confusion matrices](reports/figures/11_test_confusion.png)

## Results at a glance

Held-out test set: 1,012 companies, 22 of which went bankrupt. *acc* is the brief's score,
`TT / (TT + TF)`, i.e. the share of bankrupt companies that were caught.

| Model | Features | Bankruptcies caught (acc) | Missed | False alarms | Precision |
|---|---|---|---|---|---|
| Logistic regression (the brief's baseline) | 95 | **0 / 22 (0.00)** | 22 | 9 | 0.00 |
| **Cluster + stacking (this repo)** | **20** | **13 / 22 (0.59)** | 9 | 105 | 0.11 |

- The baseline from the brief's Table 1 is reproduced exactly: 5 (193) on train, 0 (22) on test.
- Competition rank score (0.3 · train acc + 0.4 · test acc + 0.3 · feature savings): **0.713**.
- Honest 5-fold cross-validated recall on training data is **0.64** (126 of 198). The in-sample
  "training accuracy" the brief asks for is 0.99, which shows how optimistic that number is.
- Trade-off: flagging 118 of 1,012 companies to catch 13 of 22 bankruptcies. For an early-warning
  screen, where a missed bankruptcy costs far more than a second look, that is the intended operating
  point. The threshold rule that sets it lives in `Config`.

Full tables (per-subgroup Table 3, subgroup profiles, routing on the test set) are in
[`reports/RESULTS.md`](reports/RESULTS.md); design comparison and ablation are in
[`reports/DESIGN_COMPARISON.md`](reports/DESIGN_COMPARISON.md).

## How it works

```mermaid
flowchart LR
    A[95 raw ratios] --> B[Quantile → normal]
    B --> C[Drop Spearman-collinear pairs<br/>keep higher RF importance]
    C --> D[Rank by PCA loadings<br/>keep 20 with VIF &lt; 5]
    D --> E[K-Means<br/>k by team rule]
    D --> F[XGBoost subgroup classifier]
    E -- labels --> F
    F --> G0[Subgroup 0 stack]
    F --> G1[Subgroup 1 stack]
    F --> G2[Subgroup 2 stack]
    F --> G3[Subgroup 3 stack]
    G0 & G1 & G2 & G3 --> H[Bankrupt? 0 / 1]
```

**3.1 Training data preparation** ([`features.py`](src/bankruptcy/features.py))
Each ratio is quantile-mapped to a standard normal (the brief requires every feature "in its own
Gaussian"). Pairs with Spearman |ρ| > 0.9 lose the member a random forest finds less useful
(38 dropped). The survivors are ranked by their summed PCA loadings, and the top 20 are kept as long
as the set's variance inflation factor stays below 5. The final max VIF is **3.1**. The kept columns
are still real, interpretable ratios, not principal components.

**3.2 Company characterisation** ([`clustering.py`](src/bankruptcy/clustering.py))
K-Means on the 20 features. The brief's rule: k starts at the team size (4). A cluster with no
bankruptcies gets a constant "not bankrupt" model, and k grows until every member owns a cluster
with bankruptcies. Here k = 4 already qualifies.

![Subgroups](reports/figures/05_subgroups.png)

| Subgroup | Companies | Bankrupt | What sets it apart |
|---|---|---|---|
| 0 | 1,195 | 72 (6.0 %) | Report no R&D spending at all; faster receivables turnover |
| 1 | 1,237 | 8 (0.6 %) | Strong operating funds and cash flow relative to liabilities |
| 2 | 2,282 | 19 (0.8 %) | Higher financial leverage and interest expense; the "typical" company |
| 3 | 1,093 | 99 (9.1 %) | High expenses relative to assets, weak non-operating income |

![Subgroup profiles](reports/figures/07_subgroup_profiles.png)

**3.3 Models** ([`pipeline.py`](src/bankruptcy/pipeline.py), [`models.py`](src/bankruptcy/models.py))
1. An XGBoost classifier learns to route a company to its subgroup (5-fold CV accuracy **0.96**).
2. Each subgroup gets a `StackingClassifier`: SVM (RBF), K-Nearest Neighbours and a Decision Tree
   (non-parametric, as the brief requires), combined by a logistic-regression meta-model with
   cross-validation. Every base learner is wrapped so that **SMOTE oversampling happens only inside
   the training folds**, which means synthetic companies never leak into validation.
3. Each subgroup gets its own decision threshold, tuned on out-of-fold probabilities to maximise
   F2 (recall-weighted). The threshold may never flag more than 25 % of a subgroup.

Four stacking designs the team tried are registered in `models.DESIGNS` and can be assigned per
subgroup through `Config.cluster_designs`.

**4 Generalization**: the test set goes through exactly the transforms fitted on training data, is
routed by the subgroup classifier, and is scored by that subgroup's stack. Test labels were never
released by the course. [`scripts/fetch_test_labels.py`](scripts/fetch_test_labels.py) recovers them
from the public UCI release with a verified one-to-one match (details in
[`data/README.md`](data/README.md)).

## Design comparison and ablation

`make compare` scores all four stacking designs the team explored on every subgroup (5-fold,
out-of-fold, real companies only):

| Subgroup (bankrupt) | SVM + KNN + DT → LR | ET + RF + Ada → GB | SVM + RF + XGB → RF | Ada + NB + LR → RF |
|---|---|---|---|---|
| 0 (72) | 0.65, 155 false alarms | 0.65, 227 | 0.68, 228 | 0.71, 219 |
| 1 (8)  | **0.50**, 16 | 0.00, 11 | 0.38, 15 | 0.12, 36 |
| 2 (19) | **0.58**, 147 | 0.00, 38 | 0.21, 88 | 0.26, 47 |
| 3 (99) | **0.65**, 207 | **0.65**, 202 | 0.57, 216 | 0.55, 211 |

The SVM + KNN + Decision Tree design (the subgroup-3 model) is the only one that still finds
bankruptcies in the two subgroups with fewer than 20 of them. The tree-ensemble designs collapse to
"never bankrupt" there, which is why it is the default everywhere.

**Does clustering help?** Not unambiguously. The same stack trained on all companies at once reaches
CV recall 0.71 (141 / 198) with 631 false alarms, versus 0.64 (126 / 198) with 525 false alarms for the
clustered pipeline. That is a different point on the recall / false-alarm trade-off, not a clear win
either way. The cluster-first design was a requirement of the brief. Its main practical benefit is
interpretability: each subgroup has its own profile and its own threshold.

## What changed from the original course submission

The submitted notebooks are kept unmodified in [`notebooks/original/`](notebooks/original). Rebuilding
them as a package surfaced several problems that made the reported scores look better than they were:

| Issue in the original notebooks | Effect | Fix here |
|---|---|---|
| K-Means was run on a frame that still contained the `Bankrupt?` column | Subgroups partly encoded the answer; impossible to reproduce on unlabelled data | Cluster on features only |
| SMOTE was applied to the whole subgroup **before** the train/test split | Synthetic near-copies of test companies sat in training data; subgroup 3 reported acc 1.00 [273(0)] | SMOTE inside each CV training fold |
| Scores were counted on the oversampled data | 273 "bankruptcies" in a subgroup that had 21 real ones | All metrics on real companies only |
| The test set's `QuantileTransformer` was fitted on the test data itself | Train and test features lived on different scales | Transform fitted once on train, reused |
| Multicollinearity was checked with Pearson r on raw, outlier-heavy ratios | Pairs like *Current Ratio* vs *Current Liability to Current Assets* (ρ = 0.99) survived | Spearman filter + VIF < 5 guard |
| Decision threshold hard-coded at 0.1 | Arbitrary operating point | Tuned per subgroup on out-of-fold predictions |
| No held-out evaluation | Generalization unknown | Scored on 1,012 test companies |

## Quickstart

```bash
git clone https://github.com/SurajGangwani0711/Company-Bankruptcy-Prediction.git
cd Company-Bankruptcy-Prediction
make setup          # .venv + editable install (Python 3.10+)
make labels         # optional: recover test labels from UCI (needs internet)
make all            # train -> submission.csv -> figures + RESULTS.md   (~1 min)
make compare        # optional: design comparison + no-clustering ablation (~5 min)
make test
```

Without `make`: `pip install -e ".[dev]"`, then `python -m bankruptcy train | predict | evaluate | compare`.
To use the model from Python:

```python
from bankruptcy.data import load_train, load_test
from bankruptcy.pipeline import BankruptcyPipeline

X, y, _ = load_train()
pipe = BankruptcyPipeline().fit(X, y)
X_test, index = load_test()
pipe.predict(X_test)           # 0 / 1 per company
pipe.predict_clusters(X_test)  # which subgroup each company was routed to
pipe.results_table()           # the brief's Table 3 + cross-validated metrics
```

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) runs the same steps with outputs.

## Repository layout

```
├── src/bankruptcy/
│   ├── config.py        all tunables in one dataclass (seed 42)
│   ├── data.py          loaders; strips the raw CSVs' leading-space column names
│   ├── features.py      3.1  FeatureReducer: Gaussianise, de-correlate, select (VIF-guarded)
│   ├── clustering.py    3.2  K-Means, team-rule k selection, subgroup profiles
│   ├── models.py        3.3  SmoteClassifier, ConstantClassifier, stacking designs
│   ├── pipeline.py      3.3 + 4  BankruptcyPipeline: fit / predict / save / Table 3
│   ├── metrics.py       the brief's acc, confusion notation (FF/FT/TT/TF), rank score
│   ├── report.py        figures + markdown tables
│   └── cli.py           `python -m bankruptcy train|predict|evaluate|compare|all`
├── scripts/fetch_test_labels.py
├── data/raw/            train, test and recovered test labels (see data/README.md)
├── notebooks/
│   ├── walkthrough.ipynb
│   └── original/        the notebooks as submitted in April 2025 (Google Colab)
├── reports/             RESULTS.md, DESIGN_COMPARISON.md, submission.csv, figures/
├── docs/project_brief.pdf
└── tests/               metrics, feature reducer, clustering rule, models, end-to-end
```

## Limitations

- **22 test bankruptcies is a small sample.** One more or one fewer catch moves test acc by 0.045,
  so differences of a few points between designs are noise.
- **Precision is low (0.11).** This is a screening model: it narrows 1,012 companies to 118 for a
  closer look and catches 59 % of failures.
- The routing classifier is ~96 % accurate, so a few companies are scored by a model trained on a
  different subgroup.
- `Liability-Assets Flag` is almost always 0, so after quantile mapping it carries little
  information. It is kept because the selection procedure picks it, not by hand.

## Data and credits

Data: *Taiwanese Bankruptcy Prediction*, Taiwan Economic Journal 1999–2009, via the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)
(CC BY 4.0). Project brief and train/test split: CS 559, Spring 2025.
