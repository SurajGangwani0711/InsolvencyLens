"""Fast tests on a synthetic, imbalanced dataset shaped like the real one."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from bankruptcy.clustering import choose_k, cluster_summary
from bankruptcy.config import Config
from bankruptcy.features import FeatureReducer, variance_inflation
from bankruptcy.models import ConstantClassifier, SmoteClassifier, build_stacking, n_splits_for
from bankruptcy.pipeline import BankruptcyPipeline, tune_threshold


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=900, n_features=30, n_informative=8, n_redundant=6,
                               weights=[0.95], flip_y=0, random_state=0)
    X = pd.DataFrame(np.exp(X / 2), columns=[f"ratio_{i}" for i in range(X.shape[1])])  # skewed, like ratios
    X["ratio_dup"] = X["ratio_0"] * 1.01 + 1e-3  # perfectly collinear copy
    return X, pd.Series(y, name="Bankrupt?")


def test_feature_reducer_removes_collinearity_and_gaussianises(data):
    X, y = data
    r = FeatureReducer(n_features=10).fit(X, y)
    Z = r.transform(X)
    assert Z.shape == (len(X), 10)
    assert not {"ratio_0", "ratio_dup"} <= set(Z.columns)
    assert variance_inflation(Z).max() < 5
    assert abs(Z.mean().mean()) < 0.1 and abs(Z.std().mean() - 1) < 0.15


def test_feature_reducer_transform_is_stable_on_new_rows(data):
    X, y = data
    r = FeatureReducer(n_features=8).fit(X.iloc[:600], y.iloc[:600])
    full = r.transform(X)
    tail = r.transform(X.iloc[600:])
    np.testing.assert_allclose(full.iloc[600:].to_numpy(), tail.to_numpy())


def test_choose_k_respects_team_rule(data):
    X, y = data
    Z = FeatureReducer(n_features=8).fit(X, y).transform(X)
    k, scan = choose_k(Z, y, team_size=2)
    assert 2 <= k <= 4
    assert scan.loc[scan["k"] == k, "modelled_clusters"].item() >= 2 or k == 4


def test_cluster_summary_counts(data):
    _, y = data
    labels = np.arange(len(y)) % 3
    s = cluster_summary(labels, y)
    assert s["companies"].sum() == len(y) and s["bankrupt"].sum() == y.sum()


def test_smote_classifier_handles_tiny_minority():
    X = np.random.RandomState(0).normal(size=(50, 3))
    y = np.zeros(50, dtype=int)
    y[:2] = 1
    from sklearn.tree import DecisionTreeClassifier
    clf = SmoteClassifier(DecisionTreeClassifier(random_state=0)).fit(X, y)
    assert clf.predict_proba(X).shape == (50, 2)


def test_constant_classifier():
    c = ConstantClassifier().fit(np.zeros((3, 2)))
    assert c.predict(np.zeros((3, 2))).tolist() == [0, 0, 0]
    assert c.predict_proba(np.zeros((3, 2)))[:, 1].sum() == 0


def test_n_splits_never_exceeds_minority():
    assert n_splits_for([0] * 50 + [1] * 3, 5) == 3
    assert n_splits_for([0] * 50 + [1] * 30, 5) == 5


def test_stacking_builds_for_every_design(data):
    from bankruptcy.models import DESIGNS
    _, y = data
    for name in DESIGNS:
        assert len(build_stacking(name, y).estimators) == 3


def test_threshold_respects_flag_cap():
    y = np.array([0] * 95 + [1] * 5)
    proba = np.full(100, 0.9)  # uninformative: everything looks risky
    proba[:50] = 0.1
    t = tune_threshold(y, proba, beta=2, max_flag_rate=0.25)
    assert (proba >= t).mean() <= 0.25


def test_pipeline_end_to_end(data):
    X, y = data
    cfg = Config(n_features=8, team_size=2, cv_folds=3)
    pipe = BankruptcyPipeline(cfg).fit(X, y)
    pred = pipe.predict(X)
    assert pred.shape == (len(X),) and set(np.unique(pred)) <= {0, 1}
    table = pipe.results_table()
    assert len(table) == pipe.k_
    assert (table.loc[table["design"] == "Constant", "bankrupt"] == 0).all()
