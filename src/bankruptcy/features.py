"""Section 3.1 -- reduce 95 raw ratios to a small, non-multicollinear, Gaussian-shaped feature set.

Steps (all fitted on training data only, then re-applied unchanged to test data):

1. **Gaussianisation** -- a ``QuantileTransformer(output_distribution="normal")`` maps each
   feature onto a standard normal (the ratios are extremely skewed with huge outliers).
2. **Pairwise multicollinearity filter** -- for every pair with Spearman |rho| > ``corr_threshold``
   drop the member with the lower random-forest importance for the bankruptcy target. Spearman is
   used because it is exactly the Pearson correlation after step 1; raw Pearson is dominated by
   outliers and misses pairs such as *Current Ratio* vs *Current Liability to Current Assets*.
3. **PCA-loading ranking** -- fit PCA on the surviving Gaussianised features and score each by the
   sum of its absolute loadings on the leading ``n_pca_components``.
4. **VIF-guarded selection** -- walk the ranking and keep a feature only if the kept set's maximum
   variance inflation factor stays below ``max_vif``, until ``n_features`` are kept.
   The kept columns are still the original, interpretable ratios (not principal components).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler


class FeatureReducer(TransformerMixin, BaseEstimator):
    def __init__(self, corr_threshold=0.90, n_features=20, n_pca_components=20, max_vif=5.0, random_state=42):
        self.corr_threshold = corr_threshold
        self.n_features = n_features
        self.n_pca_components = n_pca_components
        self.max_vif = max_vif
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        rf = RandomForestClassifier(n_estimators=300, random_state=self.random_state, n_jobs=-1)
        rf.fit(X, y)
        self.rf_importance_ = pd.Series(rf.feature_importances_, index=X.columns)

        self.quantile_ = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(X)),
            random_state=self.random_state,
        ).fit(X)
        G = pd.DataFrame(self.quantile_.transform(X), columns=X.columns, index=X.index)

        corr = X.corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        dropped: dict[str, str] = {}
        for a, b in zip(*np.where(upper.to_numpy() > self.corr_threshold)):
            col_a, col_b = upper.index[a], upper.columns[b]
            weaker, stronger = sorted((col_a, col_b), key=lambda c: self.rf_importance_[c])
            dropped.setdefault(weaker, stronger)
        self.dropped_ = dropped  # dropped feature -> the correlated feature that was kept
        survivors = [c for c in X.columns if c not in dropped]

        pca = PCA(random_state=self.random_state).fit(StandardScaler().fit_transform(G[survivors]))
        n_pc = min(self.n_pca_components, pca.n_components_)
        scores = np.abs(pca.components_[:n_pc].T).sum(axis=1)
        self.pca_scores_ = pd.Series(scores, index=survivors).sort_values(ascending=False)
        self.pca_explained_variance_ = pca.explained_variance_ratio_

        selected: list[str] = []
        self.vif_rejected_: list[str] = []
        for col in self.pca_scores_.index:
            if len(selected) == self.n_features:
                break
            if variance_inflation(G[selected + [col]]).max() < self.max_vif:
                selected.append(col)
            else:
                self.vif_rejected_.append(col)
        self.selected_features_ = selected
        self._column_pos = [list(X.columns).index(c) for c in selected]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self.quantile_.transform(X[list(self.quantile_.feature_names_in_)])[:, self._column_pos]
        return pd.DataFrame(Z, columns=self.selected_features_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


def variance_inflation(Z: pd.DataFrame) -> pd.Series:
    """VIF_i = [R^-1]_ii for the correlation matrix R; values below ~5 indicate no multicollinearity."""
    if Z.shape[1] < 2:
        return pd.Series(1.0, index=Z.columns)
    inv = np.linalg.pinv(np.corrcoef(Z.to_numpy(), rowvar=False))
    return pd.Series(np.diag(inv), index=Z.columns).sort_values(ascending=False)
