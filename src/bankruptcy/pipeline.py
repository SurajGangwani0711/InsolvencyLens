"""End-to-end model: features -> subgroup -> per-subgroup stacking ensemble -> bankrupt / not bankrupt."""
from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from xgboost import XGBClassifier

from .clustering import choose_k, cluster_summary, fit_kmeans
from .config import Config
from .features import FeatureReducer
from .metrics import summarize
from .models import DESIGNS, ConstantClassifier, build_stacking, n_splits_for

log = logging.getLogger(__name__)


def tune_threshold(y, proba, beta: float, max_flag_rate: float = 1.0) -> float:
    """Pick the probability cut-off that maximises F-beta on out-of-fold predictions,
    among cut-offs that flag at most ``max_flag_rate`` of the companies."""
    y = np.asarray(y)
    best_t, best_f = 0.5, -1.0
    for t in np.round(np.linspace(0.05, 0.95, 91), 2):
        pred = proba >= t
        if pred.mean() > max_flag_rate:
            continue
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        fn = np.sum(~pred & (y == 1))
        denom = (1 + beta**2) * tp + beta**2 * fn + fp
        f = (1 + beta**2) * tp / denom if denom else 0.0
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


class BankruptcyPipeline:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    # ------------------------------------------------------------------ training
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BankruptcyPipeline":
        cfg = self.config
        rs = cfg.random_state

        log.info("3.1  reducing %d raw features", X.shape[1])
        self.reducer_ = FeatureReducer(cfg.corr_threshold, cfg.n_features, cfg.n_pca_components, cfg.max_vif, rs).fit(X, y)
        Z = self.reducer_.transform(X)
        self.features_ = list(Z.columns)

        log.info("3.2  clustering (team size %d)", cfg.team_size)
        self.k_, self.k_scan_ = choose_k(Z, y, cfg.team_size, rs)
        self.kmeans_ = fit_kmeans(Z, self.k_, rs)
        labels = self.kmeans_.labels_
        self.train_clusters_ = labels
        self.cluster_summary_ = cluster_summary(labels, y)

        log.info("3.3.1 subgroup classifier")
        self.subgroup_clf_ = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                           eval_metric="mlogloss", random_state=rs, n_jobs=-1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=rs)
        self.subgroup_cv_accuracy_ = float(cross_val_score(self.subgroup_clf_, Z, labels, cv=cv).mean())
        self.subgroup_clf_.fit(Z, labels)
        self.subgroup_train_accuracy_ = float((self.subgroup_clf_.predict(Z) == labels).mean())

        log.info("3.3.2 per-cluster stacking")
        self.models_, self.thresholds_, self.designs_ = {}, {}, {}
        self.cluster_results_ = {}
        for c in range(self.k_):
            mask = labels == c
            Zc, yc = Z[mask], y[mask]
            self._fit_cluster(c, Zc, yc)
        return self

    def _fit_cluster(self, c: int, Zc: pd.DataFrame, yc: pd.Series) -> None:
        cfg = self.config
        if yc.sum() == 0:
            self.models_[c] = ConstantClassifier(0).fit(Zc, yc)
            self.thresholds_[c] = 0.5
            self.designs_[c] = "constant"
            const = summarize(yc, np.zeros(len(yc)))
            self.cluster_results_[c] = {"design": "constant", "threshold": 0.5, "cv": const,
                                        "train_meta": const, "train_bases": {}}
            log.info("  cluster %d: no bankruptcies -> constant model", c)
            return

        design = cfg.design_for(c)
        log.info("  cluster %d: %d companies, %d bankrupt, design=%s", c, len(yc), int(yc.sum()), design)
        stack = build_stacking(design, yc, cfg.cv_folds, cfg.smote_ratio, cfg.random_state)

        outer = StratifiedKFold(n_splits=n_splits_for(yc, cfg.cv_folds), shuffle=True,
                                random_state=cfg.random_state)
        oof = cross_val_predict(stack, Zc, yc, cv=outer, method="predict_proba")[:, 1]
        threshold = tune_threshold(yc, oof, cfg.threshold_beta, cfg.max_flag_rate)

        stack.fit(Zc, yc)
        train_meta = summarize(yc, stack.predict_proba(Zc)[:, 1] >= threshold)
        train_bases = {
            name: summarize(yc, est.predict(Zc))
            for name, est in zip(stack.named_estimators_.keys(), stack.estimators_)
        }

        self.models_[c] = stack
        self.thresholds_[c] = threshold
        self.designs_[c] = design
        self.cluster_results_[c] = {
            "design": design,
            "threshold": threshold,
            "cv": summarize(yc, oof >= threshold),
            "cv_proba": oof,
            "y": yc.to_numpy(),
            "train_meta": train_meta,
            "train_bases": train_bases,
        }

    # ---------------------------------------------------------------- inference
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.reducer_.transform(X)

    def predict_clusters(self, X: pd.DataFrame) -> np.ndarray:
        return self.subgroup_clf_.predict(self.transform(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.transform(X)
        clusters = self.subgroup_clf_.predict(Z)
        proba = np.zeros(len(Z))
        for c, model in self.models_.items():
            mask = clusters == c
            if mask.any():
                proba[mask] = model.predict_proba(Z[mask])[:, 1]
        return proba

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.transform(X)
        clusters = self.subgroup_clf_.predict(Z)
        pred = np.zeros(len(Z), dtype=int)
        for c, model in self.models_.items():
            mask = clusters == c
            if mask.any():
                pred[mask] = (model.predict_proba(Z[mask])[:, 1] >= self.thresholds_[c]).astype(int)
        return pred

    # ------------------------------------------------------------------ reports
    def results_table(self) -> pd.DataFrame:
        """The brief's Table 3, plus cross-validated numbers and false alarms for context."""
        rows = []
        for c in range(self.k_):
            r = self.cluster_results_[c]
            bases = list(r["train_bases"].values())
            if bases:
                base = {k: float(np.mean([b[k] for b in bases])) for k in ("acc", "TT", "TF", "FT")}
            else:
                base = {k: r["train_meta"][k] for k in ("acc", "TT", "TF", "FT")}
            rows.append({
                "subgroup": c,
                "design": "Constant" if r["design"] == "constant" else DESIGNS[r["design"]][1],
                "companies": int(self.cluster_summary_.loc[c, "companies"]),
                "bankrupt": int(self.cluster_summary_.loc[c, "bankrupt"]),
                "base_acc": base["acc"], "base_TT": base["TT"], "base_TF": base["TF"],
                "meta_acc": r["train_meta"]["acc"], "meta_TT": r["train_meta"]["TT"],
                "meta_TF": r["train_meta"]["TF"], "meta_FT": r["train_meta"]["FT"],
                "cv_acc": r["cv"]["acc"], "cv_TT": r["cv"]["TT"], "cv_TF": r["cv"]["TF"],
                "cv_FT": r["cv"]["FT"], "cv_precision": r["cv"]["precision"],
                "threshold": r["threshold"],
                "n_features": 0 if r["design"] == "constant" else len(self.features_),
            })
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        return {
            "config": asdict(self.config),
            "selected_features": self.features_,
            "dropped_multicollinear": self.reducer_.dropped_,
            "k": self.k_,
            "k_scan": self.k_scan_.to_dict(orient="records"),
            "cluster_summary": self.cluster_summary_.reset_index().to_dict(orient="records"),
            "subgroup_classifier": {"train_accuracy": self.subgroup_train_accuracy_,
                                    "cv_accuracy": self.subgroup_cv_accuracy_},
            "results_table": self.results_table().to_dict(orient="records"),
        }

    # ------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "BankruptcyPipeline":
        return joblib.load(path)
