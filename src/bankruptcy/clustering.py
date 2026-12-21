"""Section 3.2 -- group similar companies with K-Means and pick k by the brief's team rule.

Clustering uses the reduced features only. (The originally submitted notebook clustered a frame
that still contained the ``Bankrupt?`` column, which leaks the label into the subgroups and cannot
be reproduced at prediction time; this module fixes that.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_kmeans(Z: pd.DataFrame, k: int, random_state: int = 42) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(Z)


def scan_k(Z: pd.DataFrame, y: pd.Series, ks, random_state: int = 42) -> pd.DataFrame:
    """Silhouette, inertia and how many clusters contain at least one bankrupt company, per k."""
    rows = []
    for k in ks:
        km = fit_kmeans(Z, k, random_state)
        bankrupt_per_cluster = pd.Series(y.to_numpy()).groupby(km.labels_).sum()
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(Z, km.labels_, sample_size=min(len(Z), 5000), random_state=random_state),
                "inertia": km.inertia_,
                "modelled_clusters": int((bankrupt_per_cluster > 0).sum()),
                "constant_clusters": int((bankrupt_per_cluster == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_k(Z: pd.DataFrame, y: pd.Series, team_size: int, random_state: int = 42) -> tuple[int, pd.DataFrame]:
    """Brief rule: start at k = team size; clusters with no bankruptcies get a constant model and
    are not assigned to anyone; increase k until every member can own at least one modelled cluster."""
    scan = scan_k(Z, y, range(team_size, 2 * team_size + 1), random_state)
    ok = scan[scan["modelled_clusters"] >= team_size]
    k = int(ok["k"].iloc[0]) if len(ok) else 2 * team_size
    return k, scan


def cluster_summary(labels, y: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"cluster": np.asarray(labels), "bankrupt": y.to_numpy()})
    out = df.groupby("cluster").agg(companies=("bankrupt", "size"), bankrupt=("bankrupt", "sum"))
    out["solvent"] = out["companies"] - out["bankrupt"]
    out["bankruptcy_rate"] = out["bankrupt"] / out["companies"]
    return out[["companies", "solvent", "bankrupt", "bankruptcy_rate"]]


def cluster_profiles(Z: pd.DataFrame, labels) -> pd.DataFrame:
    """Per-cluster mean of each (standard-normal) feature minus its overall mean.

    Values far from 0 are what set a subgroup apart from the rest of the companies.
    """
    return Z.groupby(np.asarray(labels)).mean() - Z.mean()
