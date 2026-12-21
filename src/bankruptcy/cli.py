"""Command line entry point.

    bankruptcy train      # fit the full pipeline on data/raw/train_data.csv -> models/pipeline.joblib
    bankruptcy predict    # write the competition submission file for data/raw/test_data.csv
    bankruptcy evaluate   # figures + reports/RESULTS.md (uses test labels if they were fetched)
    bankruptcy compare    # stacking designs per subgroup, and a no-clustering ablation
    bankruptcy all        # train -> predict -> evaluate
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import report
from .clustering import cluster_profiles
from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET, Config
from .data import load_test, load_test_labels, load_train
from .features import variance_inflation
from .metrics import rank_score, summarize
from .models import DESIGNS, build_stacking, n_splits_for
from .pipeline import BankruptcyPipeline, tune_threshold

log = logging.getLogger("bankruptcy")
MODEL_PATH = MODELS_DIR / "pipeline.joblib"
SUBMISSION_PATH = REPORTS_DIR / "submission.csv"


def _load_model() -> BankruptcyPipeline:
    if not MODEL_PATH.exists():
        raise SystemExit(f"{MODEL_PATH} not found -- run `bankruptcy train` first.")
    return BankruptcyPipeline.load(MODEL_PATH)


def cmd_train(_args) -> None:
    X, y, _ = load_train()
    start = time.time()
    pipe = BankruptcyPipeline(Config()).fit(X, y)
    pipe.save(MODEL_PATH)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "training_summary.json").write_text(json.dumps(pipe.summary(), indent=2, default=float))
    log.info("trained in %.0fs -> %s", time.time() - start, MODEL_PATH)
    print(pipe.results_table().drop(columns=["design"]).round(3).to_string(index=False))


def cmd_predict(args) -> None:
    pipe = _load_model()
    X, index = load_test(Path(args.input)) if args.input else load_test()
    out = Path(args.output) if args.output else SUBMISSION_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Index": index, TARGET: pipe.predict(X)}).to_csv(out, index=False)
    log.info("wrote %s (%d companies flagged as bankrupt)", out, int(pd.read_csv(out)[TARGET].sum()))


def _team_row(table: pd.DataFrame) -> dict:
    """Pooled over subgroups: TT/TF are summed and acc = sum TT / (sum TT + sum TF)."""
    row = {}
    for p in ("base", "meta", "cv"):
        tt, tf = table[f"{p}_TT"].sum(), table[f"{p}_TF"].sum()
        row.update({f"{p}_TT": tt, f"{p}_TF": tf, f"{p}_acc": tt / (tt + tf)})
    row["cv_FT"] = int(table["cv_FT"].sum())
    row["n_features"] = table.loc[table["n_features"] > 0, "n_features"].mean()
    return row


def cmd_evaluate(_args) -> None:
    pipe = _load_model()
    X, y, _ = load_train()
    X_test, test_index = load_test()
    test_labels = load_test_labels()
    Z = pipe.transform(X)
    labels = pipe.train_clusters_
    F = FIGURES_DIR

    log.info("figures")
    report.plot_class_balance(y, F / "01_class_balance.png")
    report.plot_correlation(X, Z, F / "02_correlation_before_after.png")
    report.plot_gaussianisation(X, Z, F / "03_gaussianisation.png")
    report.plot_k_selection(pipe.k_scan_, pipe.k_, pipe.config.team_size, F / "04_k_selection.png")
    report.plot_cluster_summary(pipe.cluster_summary_, F / "05_subgroups.png")
    report.plot_clusters_pca(Z, labels, y, F / "06_subgroups_pca.png")
    profiles = cluster_profiles(Z, labels)
    report.plot_cluster_profiles(profiles, F / "07_subgroup_profiles.png")
    report.plot_subgroup_importance(pipe.subgroup_clf_, pipe.features_, F / "08_subgroup_classifier_importance.png")

    table = pipe.results_table()
    panels = [(f"Subgroup {c} · CV", pipe.cluster_results_[c]["cv"]) for c in range(pipe.k_)
              if pipe.designs_[c] != "constant"]
    report.plot_confusion_grid(panels, F / "09_cv_confusion_by_subgroup.png",
                               "Meta-model, 5-fold cross-validation (real companies only)")

    # Characterise the largest-risk subgroup the way the original notebook did for subgroup 3
    risk_c = int(pipe.cluster_summary_["bankrupt"].idxmax())
    top = pipe.models_[risk_c].named_estimators_["dt"].estimator_.feature_importances_ \
        if "dt" in pipe.models_[risk_c].named_estimators_ else None
    feats = (list(pd.Series(top, index=pipe.features_).sort_values(ascending=False).index[:6])
             if top is not None else pipe.features_[:6])
    mask = labels == risk_c
    report.plot_cluster_feature_distributions(
        Z[mask], y[mask], feats, F / "10_highest_risk_subgroup_features.png",
        f"Subgroup {risk_c}: most important decision-tree features, solvent vs bankrupt")

    # Baseline from the brief (Table 1): logistic regression on all 95 raw features
    lr = LogisticRegression(max_iter=5000).fit(X, y)
    baseline = {"train": summarize(y, lr.predict(X))}

    pipeline_train = summarize(y, pipe.predict(X))
    results: dict = {"baseline_logreg": baseline, "pipeline_train_routed": pipeline_train}

    test_section = ["Test labels not available. Run `python scripts/fetch_test_labels.py` to score the test set."]
    if test_labels is not None:
        y_test = test_labels.loc[test_index].to_numpy()
        pred_test = pipe.predict(X_test)
        baseline["test"] = summarize(y_test, lr.predict(X_test))
        test = summarize(y_test, pred_test)
        results["pipeline_test"] = test
        routed = pipe.predict_clusters(X_test)
        per_cluster = []
        for c in range(pipe.k_):
            m = routed == c
            s = summarize(y_test[m], pred_test[m])
            per_cluster.append(f"| {c} | {m.sum()} | {int(y_test[m].sum())} | {s['TT']}({s['TF']}) | {s['FT']} |")
        team = _team_row(table)
        rank = rank_score(team["meta_acc"], test["acc"], len(pipe.features_))
        results["rank_score"] = rank
        report.plot_confusion_grid(
            [("Logistic regression\n(95 raw features)", baseline["test"]), ("Cluster + stacking\n(20 features)", test)],
            F / "11_test_confusion.png", "Held-out test set (1,012 companies, 22 bankrupt)")
        test_section = [
            "| Model | acc [TT(TF)] | Precision | F1 | False alarms | FF(FT) / TT(TF) |",
            "|---|---|---|---|---|---|",
            report.summary_row("Logistic regression, 95 raw features (brief's baseline)", baseline["test"]),
            report.summary_row("**Cluster + stacking pipeline, 20 features**", test),
            "",
            "Per subgroup (companies routed by the subgroup classifier):",
            "",
            "| Subgroup | Companies | Bankrupt | TT(TF) | False alarms |",
            "|---|---|---|---|---|",
            *per_cluster,
            "",
            f"**Competition rank score** = 0.3 · {team['meta_acc']:.3f} (train) + 0.4 · {test['acc']:.3f} (test) "
            f"+ 0.3 · (50 − {len(pipe.features_)})/50 = **{rank:.3f}**",
        ]

    team = _team_row(table)
    vif = variance_inflation(Z)
    profile_lines = []
    for c in profiles.index:
        row = profiles.loc[c]
        hi = ", ".join(f"{k} ({v:+.1f})" for k, v in row.sort_values(ascending=False).head(2).items())
        lo = ", ".join(f"{k} ({v:+.1f})" for k, v in row.sort_values().head(2).items())
        s = pipe.cluster_summary_.loc[c]
        profile_lines.append(f"| {c} | {int(s.companies):,} | {int(s.solvent):,} | {int(s.bankrupt)} | "
                             f"{s.bankruptcy_rate:.2%} | {hi} | {lo} |")

    md = [
        "# Results",
        "",
        "_Generated by `bankruptcy evaluate`. Every number below is reproducible from this repository "
        f"(seed {pipe.config.random_state})._",
        "",
        "## 3.1 Training data preparation",
        "",
        f"- 95 raw ratios → quantile-mapped to a standard normal → {len(pipe.reducer_.dropped_)} dropped as multicollinear "
        f"(Spearman |ρ| > {pipe.config.corr_threshold}) → ranked by PCA-loading score → top {len(pipe.features_)} kept "
        f"subject to VIF < {pipe.config.max_vif:g} ({len(pipe.reducer_.vif_rejected_)} skipped for collinearity).",
        f"- Max variance inflation factor of the final set: **{vif.max():.2f}** (below 5 means no multicollinearity).",
        "",
        "Selected features: " + ", ".join(f"`{f}`" for f in pipe.features_),
        "",
        "## 3.2 Company characterisation",
        "",
        f"k = **{pipe.k_}** (team of {pipe.config.team_size}: the smallest k in [{pipe.config.team_size}, "
        f"{2 * pipe.config.team_size}] with at least {pipe.config.team_size} subgroups containing bankruptcies).",
        "",
        "| Subgroup | Companies | y = 0 | y = 1 | Bankruptcy rate | Above average (Δz) | Below average (Δz) |",
        "|---|---|---|---|---|---|---|",
        *profile_lines,
        "",
        "## 3.3 Training models",
        "",
        f"**Subgroup classifier** (XGBoost on the 20 features): train accuracy {pipe.subgroup_train_accuracy_:.3f}, "
        f"5-fold CV accuracy {pipe.subgroup_cv_accuracy_:.3f}.",
        "",
        "**Per-subgroup stacking** (the brief's Table 3; *train* columns are in-sample as the brief asks, "
        "the *CV* column is out-of-fold and is the honest estimate):",
        "",
        report.results_markdown(table, {"team": team}),
        "",
        "Team row pools subgroups: TT and TF are summed, acc = ΣTT / (ΣTT + ΣTF).",
        "",
        "## 4 Generalization (held-out test set)",
        "",
        *test_section,
        "",
        "Training-set baseline from the brief (Table 1), reproduced: logistic regression on all raw features scores "
        f"acc = {baseline['train']['acc']:.3f} [{baseline['train']['TT']}({baseline['train']['TF']})] on the training data.",
        "",
    ]
    (REPORTS_DIR / "RESULTS.md").write_text("\n".join(md))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    log.info("wrote %s", REPORTS_DIR / "RESULTS.md")


def _cv_summary(Z, y, design, cfg):
    stack = build_stacking(design, y, cfg.cv_folds, cfg.smote_ratio, cfg.random_state)
    cv = StratifiedKFold(n_splits=n_splits_for(y, cfg.cv_folds), shuffle=True, random_state=cfg.random_state)
    oof = cross_val_predict(stack, Z, y, cv=cv, method="predict_proba")[:, 1]
    t = tune_threshold(y, oof, cfg.threshold_beta, cfg.max_flag_rate)
    return summarize(y, oof >= t), t


def cmd_compare(_args) -> None:
    """Out-of-fold comparison of every stacking design on every modelled subgroup,
    plus the same default stack trained on all companies without clustering."""
    pipe = _load_model()
    cfg = pipe.config
    X, y, _ = load_train()
    Z = pipe.transform(X)
    labels = pipe.train_clusters_

    lines = ["# Stacking design comparison", "",
             "_Generated by `bankruptcy compare`. 5-fold out-of-fold metrics on real companies, "
             "threshold tuned per design as in training._", "",
             "| Subgroup | Design | Non-parametric bases | CV acc [TT(TF)] | False alarms | Precision |",
             "|---|---|---|---|---|---|"]
    for c in range(pipe.k_):
        if pipe.designs_[c] == "constant":
            continue
        m = labels == c
        for name, (_, desc, nonparam) in DESIGNS.items():
            log.info("subgroup %d · %s", c, name)
            s, _ = _cv_summary(Z[m], y[m], name, cfg)
            lines.append(f"| {c} | {desc} | {'yes' if nonparam else 'no'} | {s['acc']:.2f} [{s['TT']}({s['TF']})] "
                         f"| {s['FT']} | {s['precision']:.2f} |")

    log.info("ablation: one stack on all companies")
    s_global, _ = _cv_summary(Z, y, cfg.default_design, cfg)
    table = pipe.results_table()
    team = _team_row(table)
    lines += ["", "## Does clustering help?", "",
              "| Approach | CV acc [TT(TF)] | False alarms |", "|---|---|---|",
              f"| One {DESIGNS[cfg.default_design][1]} stack on all companies | "
              f"{s_global['acc']:.2f} [{s_global['TT']}({s_global['TF']})] | {s_global['FT']} |",
              f"| Cluster first, one stack per subgroup (this pipeline) | "
              f"{team['cv_acc']:.2f} [{team['cv_TT']}({team['cv_TF']})] | {team['cv_FT']} |", ""]
    (REPORTS_DIR / "DESIGN_COMPARISON.md").write_text("\n".join(lines))
    log.info("wrote %s", REPORTS_DIR / "DESIGN_COMPARISON.md")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="bankruptcy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train").set_defaults(func=cmd_train)
    p = sub.add_parser("predict")
    p.add_argument("--input", help="CSV with the raw 95 features and an Index column")
    p.add_argument("--output", help=f"default: {SUBMISSION_PATH}")
    p.set_defaults(func=cmd_predict)
    sub.add_parser("evaluate").set_defaults(func=cmd_evaluate)
    sub.add_parser("compare").set_defaults(func=cmd_compare)
    a = sub.add_parser("all")
    a.set_defaults(func=lambda args: (cmd_train(args), cmd_predict(args), cmd_evaluate(args)), input=None, output=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    np.random.seed(Config().random_state)
    args.func(args)


if __name__ == "__main__":
    main()
