# Company Bankruptcy Prediction: cluster, then stack

Predicting which Taiwanese companies will go bankrupt from 95 financial ratios, when only **3.4 %** of
the training companies actually did. Similar companies are first grouped with **K-Means**. Each group
then gets its own **stacking ensemble**, so the rare bankrupt companies are learned against peers in a
similar financial condition instead of being drowned out by the whole market.

> Built as a 4-person team project for *CS 559 Machine Learning: Fundamentals and Applications*
> (Spring 2025). I owned **subgroup 3**: its SMOTE-balanced **SVM + KNN + Decision Tree → Logistic
> Regression** stack is the default design for every subgroup in this repo. The repo re-implements
> the whole pipeline as a tested Python package, fixes the data-leakage problems in the original
> notebooks, and scores the model on the held-out test set for the first time.

![Held-out test set confusion matrices](reports/figures/11_test_confusion.png)

## Contents

- [Results at a glance](#results-at-a-glance)
- [The problem](#the-problem)
- [Architecture](#architecture)
- [Step by step](#step-by-step)
  - [3.1 Training data preparation](#31-training-data-preparation)
  - [3.2 Company characterisation](#32-company-characterisation)
  - [3.3 Building the models](#33-building-the-models)
  - [4 Generalization](#4-generalization)
- [Detailed results](#detailed-results)
- [Design comparison and ablation](#design-comparison-and-ablation)
- [What changed from the original course submission](#what-changed-from-the-original-course-submission)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Tech stack](#tech-stack)
- [Limitations and next steps](#limitations-and-next-steps)
- [Data and credits](#data-and-credits)

## Results at a glance

Held-out test set: 1,012 companies, 22 of which went bankrupt.

| Model | Features | Bankruptcies caught (acc) | Missed | False alarms | Precision |
|---|---|---|---|---|---|
| Logistic regression (the brief's baseline) | 95 | **0 / 22 (0.00)** | 22 | 9 | 0.00 |
| **Cluster + stacking (this repo)** | **20** | **13 / 22 (0.59)** | 9 | 105 | 0.11 |

- **The baseline is reproduced exactly** from the brief's Table 1: 5 (193) on train, 0 (22) on test.
- **Competition rank score: 0.713**, computed as 0.3 × train acc + 0.4 × test acc + 0.3 × feature savings.
- **Honest 5-fold cross-validated recall is 0.64** (126 of 198) on the training data. The in-sample
  "training accuracy" the brief asks for is 0.99, which shows how optimistic in-sample numbers are.
- **The operating point is deliberate.** The model flags 118 of 1,012 companies to catch 13 of 22
  bankruptcies. For an early-warning screen, a missed bankruptcy costs far more than a second look.

## The problem

```mermaid
pie showData title Training companies (5,807)
    "Solvent" : 5609
    "Bankrupt" : 198
```

The brief scores a model only on the bankrupt class:

| Symbol | Meaning |
|---|---|
| **FF** | solvent, predicted solvent |
| **FT** | solvent, predicted bankrupt (*false alarm*) |
| **TT** | bankrupt, predicted bankrupt (*caught*) |
| **TF** | bankrupt, predicted solvent (*missed*) |
| **acc** | `TT / (TT + TF)`, the share of bankruptcies caught (i.e. recall) |
| **Rank** | `0.3·acc_train + 0.4·acc_test + 0.3·(50 − N_features)/50` |

Recall alone can be maximised by flagging every company, so every table in this repo also reports
false alarms and precision.

Two constraints from the brief shape the design. The final feature set must have at most 50
features, none of them multicollinear, and each one Gaussian. The model must be a two-step
"route, then classify" ensemble, and each team member owns at least one subgroup.

## Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training (train_data.csv, 5,807 companies)"]
        direction LR
        R["95 raw ratios"] --> FR["FeatureReducer<br/>(3.1)"]
        FR --> Z["20 Gaussian,<br/>non-collinear features"]
        Z --> KM["K-Means, k = 4<br/>(3.2)"]
        KM -- "subgroup labels" --> SC["XGBoost<br/>subgroup classifier"]
        Z --> SC
        KM -- "companies of subgroup c" --> ST["Stacking ensemble<br/>per subgroup (3.3)"]
        ST --> TH["Per-subgroup<br/>decision threshold"]
    end

    subgraph PREDICT["Prediction (test_data.csv, 1,012 companies)"]
        direction LR
        R2["95 raw ratios"] --> FR2["same fitted<br/>FeatureReducer"]
        FR2 --> SC2["subgroup classifier<br/>routes the company"]
        SC2 --> S0["Stack 0"] & S1["Stack 1"] & S2["Stack 2"] & S3["Stack 3"]
        S0 & S1 & S2 & S3 --> OUT["Bankrupt? 0 / 1"]
    end

    TRAIN -. "models/pipeline.joblib" .-> PREDICT
```

Everything that is fitted (quantile maps, selected columns, K-Means, the routing classifier, the four
stacks and their thresholds) lives in one `BankruptcyPipeline` object, saved as a single file. The
test set never influences any of it.

## Step by step

### 3.1 Training data preparation

Code: [`src/bankruptcy/features.py`](src/bankruptcy/features.py)

```mermaid
flowchart LR
    A["95 ratios<br/>skewed, outliers"] --> B["QuantileTransformer<br/>each ratio → N(0, 1)"]
    B --> C{"Spearman |ρ| above 0.9?"}
    C -- "yes: drop the one with<br/>lower RF importance" --> X1["38 dropped"]
    C -- "no" --> D["57 survivors"]
    D --> E["Rank by summed |loadings|<br/>on first 20 PCs"]
    E --> F{"Adding it keeps<br/>max VIF under 5?"}
    F -- "yes" --> G["keep"]
    F -- "no" --> X2["skip"]
    G --> H["20 features<br/>max VIF 3.1"]
```

| Step | Why |
|---|---|
| **Quantile → normal** | The brief requires each feature to be Gaussian. 24 of the raw ratios contain extreme outliers (up to 10¹³ times the column median). |
| **Spearman correlation filter** | Spearman equals Pearson after the quantile map. Raw Pearson is dominated by outliers and misses pairs like *Current Ratio* vs *Current Liability to Current Assets* (ρ = 0.99). |
| **Random-forest tie-breaker** | Of two near-duplicates (e.g. the three ROA variants), keep the one that is more useful for predicting bankruptcy. |
| **PCA-loading ranking** | Favour features that contribute to the main directions of variation. The kept columns are still real, interpretable ratios, not principal components. |
| **VIF guard** | Pairwise correlation cannot see multi-way collinearity, so the variance inflation factor (VIF) is checked on the whole set. |

<details>
<summary>The 20 selected features</summary>

Operating Expense Rate · Inventory Turnover Rate (times) · Current Asset Turnover Rate ·
Fixed Assets Turnover Frequency · Liability-Assets Flag · Research and development expense rate ·
Cash Turnover Rate · Accounts Receivable Turnover · Total Asset Growth Rate · Cash Reinvestment % ·
Contingent liabilities/Net worth · Cash Flow to Liability · Total expense/Assets ·
Fixed Assets to Assets · Operating Funds to Liability · Non-industry income and expenditure/revenue ·
Interest Expense Ratio · Quick Asset Turnover Rate · Degree of Financial Leverage (DFL) ·
Current Liability to Liability

</details>

| Before / after | |
|---|---|
| ![Correlation before and after](reports/figures/02_correlation_before_after.png) | ![Gaussianisation](reports/figures/03_gaussianisation.png) |

### 3.2 Company characterisation

Code: [`src/bankruptcy/clustering.py`](src/bankruptcy/clustering.py)

The brief fixes how k is chosen:

```mermaid
flowchart TD
    S(["k = team size = 4"]) --> F["Fit K-Means on the 20 features"]
    F --> Q{"Subgroups that contain<br/>at least one bankruptcy ≥ 4?"}
    Q -- "yes" --> D(["Use this k.<br/>Subgroups without bankruptcies get<br/>a constant model, h = 0"])
    Q -- "no" --> I["k = k + 1<br/>(up to 2 × team size)"]
    I --> F
```

Here k = 4 already qualifies (silhouette 0.121, the best of k = 4…8), and every subgroup contains
bankruptcies.

![k selection](reports/figures/04_k_selection.png)

| Subgroup | Companies | Solvent (y = 0) | Bankrupt (y = 1) | Rate | What sets it apart (vs. average company) |
|---|---|---|---|---|---|
| 0 | 1,195 | 1,123 | 72 | **6.0 %** | Reports **no R&D spending at all**; faster receivables turnover |
| 1 | 1,237 | 1,229 | 8 | 0.6 % | Strong operating funds and cash flow relative to liabilities, high cash reinvestment |
| 2 | 2,282 | 2,263 | 19 | 0.8 % | Higher financial leverage and interest expense; the "typical" company |
| 3 | 1,093 | 994 | 99 | **9.1 %** | High expenses relative to assets, weak non-operating income, low operating funds |

| Subgroup sizes | Subgroup profiles |
|---|---|
| ![Subgroups](reports/figures/05_subgroups.png) | ![Profiles](reports/figures/07_subgroup_profiles.png) |

![Subgroups in PCA space](reports/figures/06_subgroups_pca.png)

### 3.3 Building the models

Code: [`src/bankruptcy/pipeline.py`](src/bankruptcy/pipeline.py), [`src/bankruptcy/models.py`](src/bankruptcy/models.py)

**Step 1: routing.** An XGBoost classifier learns to predict a company's subgroup from the 20
features. Accuracy is 1.00 on train and **0.96** in 5-fold CV. The brief says overfitting is acceptable
here. *R&D expense rate* alone carries 44 % of the importance, because it separates subgroup 0.

![Subgroup classifier importance](reports/figures/08_subgroup_classifier_importance.png)

**Step 2: one stacking ensemble per subgroup.** The brief requires three or more non-parametric
base models that use the same features, combined by a meta-model with cross-validation.

```mermaid
flowchart LR
    IN["Companies in subgroup c<br/>(20 features)"] --> CV

    subgraph CV["StackingClassifier, stratified 5-fold CV"]
        direction TB
        subgraph B1["SmoteClassifier"]
            SM1["SMOTE<br/>(training fold only)"] --> SVM["SVM, RBF kernel"]
        end
        subgraph B2["SmoteClassifier"]
            SM2["SMOTE<br/>(training fold only)"] --> KNN["KNN, k = 2,<br/>distance-weighted"]
        end
        subgraph B3["SmoteClassifier"]
            SM3["SMOTE<br/>(training fold only)"] --> DT["Decision Tree,<br/>depth ≤ 10, balanced"]
        end
    end

    SVM -- "P(bankrupt), out-of-fold" --> META
    KNN -- "P(bankrupt), out-of-fold" --> META
    DT -- "P(bankrupt), out-of-fold" --> META
    META["Logistic Regression<br/>meta-model, balanced"] --> T{"P ≥ subgroup<br/>threshold?"}
    T -- "yes" --> Y1["Bankrupt"]
    T -- "no" --> Y0["Solvent"]
```

The key detail is **where SMOTE runs**. Each base model is wrapped in `SmoteClassifier`, which
oversamples only the data that model is being fitted on:

```mermaid
sequenceDiagram
    participant F as CV fold k
    participant S as SmoteClassifier
    participant M as Base model
    participant V as Validation fold (real companies)
    F->>S: fit(training fold)
    S->>S: SMOTE: synthesise bankrupt companies<br/>until classes are 1 : 1
    S->>M: fit(balanced training fold)
    V->>M: predict_proba(real, unseen companies)
    M-->>F: out-of-fold probabilities for the meta-model
```

Synthetic companies never reach a validation fold, so the meta-model and every reported CV number are
based on real companies only. With very few bankruptcies, SMOTE's `k_neighbors` and the number of
CV folds shrink automatically (subgroup 1 has only 8).

**Step 3: a threshold per subgroup.** Each subgroup gets its own cut-off. It is tuned on the
out-of-fold probabilities to maximise **F2**, a recall-weighted F-score that matches the brief's
emphasis on catching bankruptcies. The cut-off is never allowed to flag more than 25 % of a subgroup.
Thresholds are 0.61, 0.71, 0.46 and 0.56 for subgroups 0 to 3.

### 4 Generalization

The test set goes through exactly the transforms fitted on training data, is routed by the subgroup
classifier, and is scored by its subgroup's stack.

The course never released test labels. Every course row is a copy of a row in the public UCI
release, so [`scripts/fetch_test_labels.py`](scripts/fetch_test_labels.py) recovers them by
nearest-neighbour matching on all 95 features. It refuses to write anything unless the training set
matches one-to-one with 100 % label agreement. It recovers 22 bankruptcies, consistent with the
brief's Table 1. Details are in [`data/README.md`](data/README.md).

## Detailed results

**The brief's Table 3, plus honest cross-validated columns.** Generated in [`reports/RESULTS.md`](reports/RESULTS.md).

| Subgroup | Companies (bankrupt) | Avg. base acc, train [TT(TF)] | Meta acc, train [TT(TF)] | **Meta acc, 5-fold CV [TT(TF)]** | CV false alarms | Threshold | N features |
|---|---|---|---|---|---|---|---|
| 0 | 1,195 (72) | 0.94 [67(5)] | 0.99 [71(1)] | **0.65 [47(25)]** | 155 | 0.61 | 20 |
| 1 | 1,237 (8) | 0.96 [8(0)] | 0.88 [7(1)] | **0.50 [4(4)]** | 16 | 0.71 | 20 |
| 2 | 2,282 (19) | 0.96 [18(1)] | 1.00 [19(0)] | **0.58 [11(8)]** | 147 | 0.46 | 20 |
| 3 | 1,093 (99) | 0.91 [90(9)] | 1.00 [99(0)] | **0.65 [64(35)]** | 207 | 0.56 | 20 |
| **team** | 5,807 (198) | **0.93 [183(15)]** | **0.99 [196(2)]** | **0.64 [126(72)]** | 525 | | 20 |

The *train* columns are in-sample, as the brief asks. The *CV* column is out-of-fold and is the
number to trust. The gap between 0.99 and 0.64 is the overfitting the in-sample metric hides.

![CV confusion by subgroup](reports/figures/09_cv_confusion_by_subgroup.png)

**Held-out test set, by routed subgroup:**

| Subgroup | Companies routed | Bankrupt | Caught (missed) | False alarms |
|---|---|---|---|---|
| 0 | 229 | 7 | 4 (3) | 34 |
| 1 | 187 | 1 | 0 (1) | 2 |
| 2 | 402 | 1 | 1 (0) | 35 |
| 3 | 194 | 13 | 8 (5) | 34 |
| **total** | 1,012 | 22 | **13 (9)** | 105 |

Bankrupt companies in the highest-risk subgroup compared with solvent ones:

![Highest-risk subgroup features](reports/figures/10_highest_risk_subgroup_features.png)

## Design comparison and ablation

`make compare` scores all four stacking designs the team explored on every subgroup. The numbers are
5-fold, out-of-fold, on real companies only. Full output is in
[`reports/DESIGN_COMPARISON.md`](reports/DESIGN_COMPARISON.md).

| Subgroup (bankrupt) | **SVM + KNN + DT → LR** | ET + RF + Ada → GB | SVM + RF + XGB → RF | Ada + NB + LR → RF ¹ |
|---|---|---|---|---|
| 0 (72) | 0.65 · 155 FA | 0.65 · 227 FA | 0.68 · 228 FA | 0.71 · 219 FA |
| 1 (8)  | **0.50** · 16 FA | 0.00 · 11 FA | 0.38 · 15 FA | 0.12 · 36 FA |
| 2 (19) | **0.58** · 147 FA | 0.00 · 38 FA | 0.21 · 88 FA | 0.26 · 47 FA |
| 3 (99) | **0.65** · 207 FA | **0.65** · 202 FA | 0.57 · 216 FA | 0.55 · 211 FA |

CV acc · false alarms (FA). ¹ Uses parametric base models, which the brief does not allow.

The SVM + KNN + Decision Tree design (the subgroup-3 model) is the only one that still finds
bankruptcies in the two subgroups with fewer than 20 of them. The tree-ensemble designs collapse to
"never bankrupt" there, which is why it is the default everywhere.

**Does clustering help?** Not unambiguously.

| Approach | CV acc [TT(TF)] | False alarms |
|---|---|---|
| One SVM + KNN + DT stack on **all** companies | 0.71 [141(57)] | 631 |
| Cluster first, one stack per subgroup (this pipeline) | 0.64 [126(72)] | 525 |

That is a different point on the recall / false-alarm trade-off, not a clear win either way. The
cluster-first design was a requirement of the brief. Its practical benefit is interpretability: each
subgroup has its own profile, its own model and its own threshold.

## What changed from the original course submission

The submitted notebooks are kept unmodified in [`notebooks/original/`](notebooks/original).
Rebuilding them as a package surfaced several problems that made the reported scores look better
than they were:

```mermaid
flowchart LR
    subgraph BEFORE["Original notebook (leaky)"]
        direction TB
        a1["Whole subgroup"] --> a2["SMOTE<br/>(21 → 1,407 'bankrupt')"]
        a2 --> a3["train / test split"]
        a3 --> a4["Score on oversampled test<br/>acc 1.00 [273(0)]"]
    end
    subgraph AFTER["This repo"]
        direction TB
        b1["Whole subgroup"] --> b2["Stratified CV split"]
        b2 --> b3["SMOTE on the training<br/>fold only"]
        b3 --> b4["Score on real companies<br/>+ held-out test set"]
    end
    BEFORE ~~~ AFTER
```

| Issue in the original notebooks | Effect | Fix here |
|---|---|---|
| K-Means was run on a frame that still contained the `Bankrupt?` column | Subgroups partly encoded the answer and could not be reproduced on unlabelled data | Cluster on features only |
| SMOTE ran on the whole subgroup **before** the train/test split | Synthetic near-copies of test companies were in training. Subgroup 3 reported acc 1.00 [273(0)] | SMOTE inside each CV training fold |
| Scores were counted on the oversampled data | 273 "bankruptcies" in a subgroup that had 21 real ones | All metrics on real companies only |
| TT and TF were read from the wrong confusion-matrix cells (`cm[1,0]`, `cm[1,1]`) | Printed TT = 0, TF = 273 next to acc = 1.00 | Metrics computed in one tested function |
| The test set's `QuantileTransformer` was fitted on the test data itself | Train and test features lived on different scales | Transform fitted once on train, reused |
| Multicollinearity was checked with Pearson r on raw, outlier-heavy ratios | Pairs with ρ = 0.99 survived (max VIF 72) | Spearman filter + VIF under 5 |
| Decision threshold hard-coded at 0.1 | Arbitrary operating point | Tuned per subgroup on out-of-fold predictions |
| No held-out evaluation | Generalization unknown | Scored on 1,012 labelled test companies |

## Quickstart

```bash
git clone https://github.com/SurajGangwani0711/Company-Bankruptcy-Prediction.git
cd Company-Bankruptcy-Prediction
make setup          # .venv + editable install (Python 3.10+)
make labels         # optional: recover test labels from UCI (needs internet; already committed)
make all            # train → reports/submission.csv → figures + RESULTS.md   (~1 min)
make compare        # optional: design comparison + no-clustering ablation (~5 min)
make test           # 16 tests, ~10 s
```

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m bankruptcy train      # → models/pipeline.joblib, reports/training_summary.json
python -m bankruptcy predict    # → reports/submission.csv  (Index, Bankrupt?)
python -m bankruptcy evaluate   # → reports/RESULTS.md, reports/metrics.json, reports/figures/
python -m bankruptcy compare    # → reports/DESIGN_COMPARISON.md
```

Score your own CSV (same 95 columns plus `Index`):

```bash
python -m bankruptcy predict --input my_companies.csv --output my_predictions.csv
```

From Python:

```python
from bankruptcy.config import Config
from bankruptcy.data import load_train, load_test
from bankruptcy.pipeline import BankruptcyPipeline

X, y, _ = load_train()
pipe = BankruptcyPipeline(Config()).fit(X, y)

X_test, index = load_test()
pipe.predict(X_test)            # 0 / 1 per company
pipe.predict_proba(X_test)      # P(bankrupt) from the company's subgroup stack
pipe.predict_clusters(X_test)   # which subgroup each company was routed to
pipe.results_table()            # the brief's Table 3 + cross-validated metrics
pipe.save("models/pipeline.joblib")
```

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) runs the same steps with outputs.

## Configuration

Every knob lives in one dataclass, [`src/bankruptcy/config.py`](src/bankruptcy/config.py):

| Field | Default | Meaning |
|---|---|---|
| `random_state` | 42 | Seed for every random component; results are fully reproducible |
| `corr_threshold` | 0.90 | Spearman \|ρ\| above which a pair counts as collinear |
| `n_features` | 20 | Features kept (the brief allows up to 50; fewer improves the rank score) |
| `n_pca_components` | 20 | Leading PCs whose loadings rank features |
| `max_vif` | 5.0 | Variance-inflation cap for the final set |
| `team_size` | 4 | Drives the k-selection rule (k from 4 to 8) |
| `default_design` | `svm_knn_dt` | Stacking design for every subgroup |
| `cluster_designs` | `{}` | Per-subgroup override, e.g. `{0: "svm_rf_xgb"}` |
| `cv_folds` | 5 | Stacking and evaluation folds (shrinks for tiny subgroups) |
| `smote_ratio` | 1.0 | Bankrupt : solvent ratio after in-fold oversampling |
| `threshold_beta` | 2.0 | β in the F-β score used to tune thresholds (larger β puts more weight on recall) |
| `max_flag_rate` | 0.25 | A threshold may flag at most this share of a subgroup |

Available designs (`models.DESIGNS`): `svm_knn_dt`, `et_rf_ada`, `svm_rf_xgb`, `ada_nb_lr`.

## Repository layout

```
├── src/bankruptcy/
│   ├── config.py        all tunables in one dataclass (seed 42)
│   ├── data.py          loaders; strips the raw CSVs' leading-space column names
│   ├── features.py      3.1  FeatureReducer: Gaussianise, de-correlate, select (VIF-guarded)
│   ├── clustering.py    3.2  K-Means, team-rule k selection, subgroup profiles
│   ├── models.py        3.3  SmoteClassifier, ConstantClassifier, stacking designs
│   ├── pipeline.py      3.3 + 4  BankruptcyPipeline: fit / predict / save / Table 3
│   ├── metrics.py       the brief's acc, FF/FT/TT/TF notation, rank score
│   ├── report.py        figures + markdown tables
│   └── cli.py           python -m bankruptcy train | predict | evaluate | compare | all
├── scripts/fetch_test_labels.py   recover + verify test labels from UCI
├── data/
│   ├── README.md        data card: source, licence, how labels were recovered
│   └── raw/             train_data.csv, test_data.csv, test_labels.csv
├── notebooks/
│   ├── walkthrough.ipynb
│   └── original/        notebooks as submitted in April 2025 (Google Colab)
├── reports/
│   ├── RESULTS.md       all tables, regenerated by `evaluate`
│   ├── DESIGN_COMPARISON.md
│   ├── submission.csv   competition submission (Index, Bankrupt?)
│   ├── metrics.json, training_summary.json
│   └── figures/         11 figures used in this README
├── docs/project_brief.pdf
├── tests/               metrics, feature reducer, clustering rule, models, end-to-end
├── Makefile, pyproject.toml, requirements.txt
```

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ (developed on 3.12) |
| Modelling | scikit-learn (StackingClassifier, SVC, KNN, trees, K-Means, PCA, QuantileTransformer), XGBoost |
| Imbalance | imbalanced-learn (SMOTE, wrapped for in-fold use) |
| Data / plots | pandas, NumPy, SciPy, Matplotlib |
| Quality | pytest (16 tests on synthetic data), fixed seeds, pinned `requirements.txt` |

## Limitations and next steps

- **22 test bankruptcies is a small sample.** One more or one fewer catch moves test acc by 0.045,
  so differences of a few points between designs are noise.
- **Precision is low (0.11).** This is a screening model: it narrows 1,012 companies to 118 for a
  closer look and catches 59 % of failures.
- **Routing errors.** The routing classifier is ~96 % accurate, so a few companies are scored by a
  model trained on a different subgroup. Blending all stacks weighted by the router's probabilities
  is a natural next step.
- **Near-constant features.** `Liability-Assets Flag` is almost always 0, so after quantile mapping
  it carries little information. It is kept because the selection procedure picks it, not by hand.
- **Feature count.** Per-subgroup feature selection (allowed by the brief) could cut `N_features`
  below 20 and lift the rank score.

## Data and credits

Data: *Taiwanese Bankruptcy Prediction*, Taiwan Economic Journal 1999–2009, via the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)
(CC BY 4.0). Project brief and train/test split: CS 559, Spring 2025.
