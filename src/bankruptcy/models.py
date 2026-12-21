"""Section 3.3 -- per-cluster stacking ensembles.

Each base learner is wrapped in :class:`SmoteClassifier`, which oversamples the bankrupt class
*only on the data it is being fitted on*. Inside ``StackingClassifier``'s cross-validation that
means synthetic companies never appear in a validation fold, so the meta-model learns from
out-of-fold probabilities on real companies. (The originally submitted notebook ran SMOTE on the
whole cluster before the train/test split, so near-copies of test companies were in training.)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


class SmoteClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on SMOTE-balanced data. ``k_neighbors`` shrinks automatically for tiny minorities."""

    def __init__(self, estimator, sampling_strategy=1.0, k_neighbors=5, random_state=42):
        self.estimator = estimator
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        n_minority = int(np.bincount(y.astype(int)).min()) if len(np.unique(y)) > 1 else 0
        if n_minority >= 2:
            X, y = SMOTE(
                sampling_strategy=self.sampling_strategy,
                k_neighbors=min(self.k_neighbors, n_minority - 1),
                random_state=self.random_state,
            ).fit_resample(X, y)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class ConstantClassifier(ClassifierMixin, BaseEstimator):
    """The brief's constant model (h = 0) for subgroups with no bankrupt companies."""

    def __init__(self, value=0):
        self.value = value

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=int)

    def predict_proba(self, X):
        p = np.zeros((len(X), 2))
        p[:, self.value] = 1.0
        return p


# --------------------------------------------------------------------------------------------
# Stacking designs explored by the team. Each returns (base estimators, meta-model).
# "svm_knn_dt" is the design submitted for subgroup 3 and is the default for every cluster.
# --------------------------------------------------------------------------------------------

def _svm_knn_dt(rs):
    bases = [
        ("svm", SVC(C=0.5, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=rs)),
        ("knn", KNeighborsClassifier(n_neighbors=2, weights="distance")),
        ("dt", DecisionTreeClassifier(max_depth=10, min_samples_split=10, min_samples_leaf=5,
                                      class_weight="balanced", random_state=rs)),
    ]
    return bases, LogisticRegression(class_weight="balanced", max_iter=1000)


def _et_rf_ada(rs):
    bases = [
        ("et", ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=rs, n_jobs=-1)),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=rs, n_jobs=-1)),
        ("ada", AdaBoostClassifier(n_estimators=200, random_state=rs)),
    ]
    return bases, GradientBoostingClassifier(random_state=rs)


def _svm_rf_xgb(rs):
    bases = [
        ("svm", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=rs)),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=rs, n_jobs=-1)),
        ("xgb", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                              random_state=rs, n_jobs=-1)),
    ]
    return bases, RandomForestClassifier(n_estimators=200, max_depth=10, random_state=rs)


def _ada_nb_lr(rs):
    bases = [
        ("ada", AdaBoostClassifier(n_estimators=100, random_state=rs)),
        ("nb", GaussianNB()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]
    return bases, RandomForestClassifier(n_estimators=200, max_depth=10, random_state=rs)


DESIGNS: dict[str, tuple[Callable, str, bool]] = {
    # name: (factory, description, all bases non-parametric as the brief requires)
    "svm_knn_dt": (_svm_knn_dt, "SVM (RBF) + KNN + Decision Tree -> Logistic Regression", True),
    "et_rf_ada": (_et_rf_ada, "Extra Trees + Random Forest + AdaBoost -> Gradient Boosting", True),
    "svm_rf_xgb": (_svm_rf_xgb, "SVM (RBF) + Random Forest + XGBoost -> Random Forest", True),
    "ada_nb_lr": (_ada_nb_lr, "AdaBoost + Gaussian NB + Logistic Regression -> Random Forest", False),
}


def n_splits_for(y, requested: int) -> int:
    """Stratified CV needs at least one bankrupt company per fold."""
    n_minority = int(np.bincount(np.asarray(y).astype(int), minlength=2).min())
    return max(2, min(requested, n_minority))


def build_stacking(design: str, y, cv_folds=5, smote_ratio=1.0, random_state=42) -> StackingClassifier:
    factory, _, _ = DESIGNS[design]
    bases, meta = factory(random_state)
    wrapped = [(name, SmoteClassifier(est, sampling_strategy=smote_ratio, random_state=random_state))
               for name, est in bases]
    cv = StratifiedKFold(n_splits=n_splits_for(y, cv_folds), shuffle=True, random_state=random_state)
    return StackingClassifier(estimators=wrapped, final_estimator=meta, cv=cv,
                              stack_method="predict_proba", n_jobs=-1)
