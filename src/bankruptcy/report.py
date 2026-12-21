"""Figures and the markdown results report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from .metrics import fmt_acc  # noqa: E402

# Palette (validated categorical slots + one-hue sequential + blue/red diverging with gray midpoint)
SOLVENT = "#2a78d6"
BANKRUPT = "#eb6834"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a52a2a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#f0efec", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _short(name: str, n: int = 34) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


# ---------------------------------------------------------------- 3.1 figures
def plot_class_balance(y: pd.Series, path: Path) -> Path:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Solvent (0)", "Bankrupt (1)"], counts.values, color=[SOLVENT, BANKRUPT], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,} ({v / counts.sum():.1%})", ha="center",
                va="bottom", color=INK, fontsize=9)
    ax.set_title("Training target is heavily imbalanced")
    ax.set_ylabel("Companies")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def plot_correlation(X: pd.DataFrame, Z: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, title in [(axes[0], X, f"Raw: {X.shape[1]} features"),
                            (axes[1], Z, f"Selected + Gaussianised: {Z.shape[1]} features")]:
        im = ax.imshow(data.corr().to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson r")
    fig.suptitle("Multicollinearity removed", color=INK, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_gaussianisation(X: pd.DataFrame, Z: pd.DataFrame, path: Path, n: int = 4) -> Path:
    cols = list(Z.columns[:n])
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5))
    for j, col in enumerate(cols):
        axes[0, j].hist(X[col], bins=40, color=INK_2, alpha=0.8)
        axes[0, j].set_title(_short(col, 28), fontsize=9)
        axes[1, j].hist(Z[col], bins=40, color=SOLVENT)
    axes[0, 0].set_ylabel("Raw"); axes[1, 0].set_ylabel("Quantile → normal")
    fig.suptitle("Each feature mapped to its own Gaussian", color=INK, fontweight="bold")
    return _save(fig, path)


# ---------------------------------------------------------------- 3.2 figures
def plot_k_selection(scan: pd.DataFrame, chosen_k: int, team_size: int, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(scan["k"], scan["silhouette"], color=SOLVENT, lw=2, marker="o", ms=6)
    axes[0].set_title("Silhouette score"); axes[0].set_xlabel("k")
    w = 0.38
    axes[1].bar(scan["k"] - w / 2, scan["modelled_clusters"], w, color=SOLVENT, label="has bankruptcies (modelled)")
    axes[1].bar(scan["k"] + w / 2, scan["constant_clusters"], w, color=INK_2, alpha=0.5, label="none (constant h=0)")
    axes[1].axhline(team_size, color=BANKRUPT, lw=1.2, ls="--")
    axes[1].text(scan["k"].max() + 0.45, team_size + 0.12, "team size", color=INK_2, fontsize=8, ha="right")
    axes[1].set_title("Clusters per k"); axes[1].set_xlabel("k"); axes[1].legend(loc="upper left")
    for ax in axes:
        ax.axvline(chosen_k, color=GRID, lw=6, zorder=0)
        ax.set_xticks(scan["k"])
    fig.suptitle(f"k = {chosen_k}: smallest k giving every member a cluster with bankruptcies",
                 color=INK, fontweight="bold")
    return _save(fig, path)


def plot_cluster_summary(summary: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    idx = np.arange(len(summary))
    ax.set_xticks(idx, [str(c) for c in summary.index])
    ax.bar(idx, summary["solvent"], color=SOLVENT, width=0.6, label="Solvent")
    ax.bar(idx, summary["bankrupt"], bottom=summary["solvent"] + 8, color=BANKRUPT, width=0.6, label="Bankrupt")
    for i, (_, r) in enumerate(summary.iterrows()):
        ax.text(i, r["companies"] + 30, f"{int(r['bankrupt'])} bankrupt · {r['bankruptcy_rate']:.1%}",
                ha="center", fontsize=8, color=INK)
    ax.set_xlabel("Subgroup (K-Means cluster)"); ax.set_ylabel("Companies")
    ax.set_title("Companies and bankruptcies per subgroup")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1)); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, summary["companies"].max() * 1.15)
    return _save(fig, path)


def plot_clusters_pca(Z: pd.DataFrame, labels, y: pd.Series, path: Path) -> Path:
    P = PCA(n_components=2, random_state=42).fit_transform(Z)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    fig, axes = plt.subplots(1, len(ks), figsize=(3 * len(ks), 3.2), sharex=True, sharey=True)
    for ax, c in zip(np.atleast_1d(axes), ks):
        ax.scatter(P[:, 0], P[:, 1], s=3, color=GRID, lw=0)
        m = labels == c
        ax.scatter(P[m, 0], P[m, 1], s=5, color=SOLVENT, lw=0, alpha=0.6)
        b = m & (y.to_numpy() == 1)
        ax.scatter(P[b, 0], P[b, 1], s=14, color=BANKRUPT, edgecolor=SURFACE, lw=0.8)
        ax.set_title(f"Subgroup {c}  ({b.sum()} bankrupt)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes)[0].set_ylabel("PC 2"); fig.supxlabel("PC 1", fontsize=9, color=INK_2)
    fig.suptitle("Subgroups in the first two principal components (orange = bankrupt)", color=INK, fontweight="bold")
    return _save(fig, path)


def plot_cluster_profiles(profiles: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    lim = min(1.5, float(np.abs(profiles.to_numpy()).max()))
    im = ax.imshow(profiles.T.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(profiles.shape[1]), [_short(c, 40) for c in profiles.columns])
    ax.set_xticks(range(profiles.shape[0]), [f"Subgroup {c}" for c in profiles.index])
    ax.grid(False)
    for i in range(profiles.shape[0]):
        for j in range(profiles.shape[1]):
            v = profiles.iloc[i, j]
            ax.text(i, j, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                    color=SURFACE if abs(v) > 0.6 * lim else INK)
    fig.colorbar(im, ax=ax, shrink=0.6, label="subgroup mean − overall mean (z units)")
    ax.set_title("What characterises each subgroup")
    return _save(fig, path)


# ---------------------------------------------------------------- 3.3 figures
def plot_subgroup_importance(clf, features, path: Path, top: int = 10) -> Path:
    imp = pd.Series(clf.feature_importances_, index=features).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([_short(f, 42) for f in imp.index], imp.values, color=SOLVENT, height=0.6)
    ax.set_xlabel("XGBoost gain importance"); ax.grid(axis="y", visible=False)
    ax.set_title("Features that decide which subgroup a company belongs to")
    return _save(fig, path)


def _cm_panel(ax, s: dict, title: str):
    cm = np.array([[s["FF"], s["FT"]], [s["TF"], s["TT"]]])
    ax.imshow(np.log1p(cm), cmap=SEQUENTIAL)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10,
                color=SURFACE if np.log1p(v) > 0.55 * np.log1p(cm.max()) else INK)
    ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
    ax.grid(False); ax.set_title(title, fontsize=9)


def plot_confusion_grid(panels: list[tuple[str, dict]], path: Path, suptitle: str) -> Path:
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.9))
    for ax, (title, s) in zip(np.atleast_1d(axes), panels):
        _cm_panel(ax, s, title)
    fig.suptitle(suptitle, color=INK, fontweight="bold")
    return _save(fig, path)


def plot_cluster_feature_distributions(Zc: pd.DataFrame, yc: pd.Series, features, path: Path, title: str) -> Path:
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, f in zip(axes, features):
        bins = np.linspace(Zc[f].min(), Zc[f].max(), 30)
        ax.hist(Zc.loc[yc == 0, f], bins=bins, density=True, color=SOLVENT, alpha=0.55, label="Solvent")
        ax.hist(Zc.loc[yc == 1, f], bins=bins, density=True, color=BANKRUPT, alpha=0.75, label="Bankrupt")
        ax.set_title(_short(f, 40), fontsize=9)
    for ax in axes[n:]:
        ax.remove()
    axes[0].legend()
    fig.suptitle(title, color=INK, fontweight="bold")
    return _save(fig, path)


# ---------------------------------------------------------------- markdown
def results_markdown(table: pd.DataFrame, extras: dict) -> str:
    def acc(a, tt, tf):
        return f"{a:.2f} [{tt:.0f}({tf:.0f})]"

    lines = ["| Subgroup | Companies (bankrupt) | Model | Avg. base acc, train [TT(TF)] | Meta acc, train [TT(TF)] "
             "| Meta acc, 5-fold CV [TT(TF)] | CV false alarms | Threshold | N features |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(
            f"| {r.subgroup} | {r.companies:,} ({r.bankrupt}) | {r.design} | {acc(r.base_acc, r.base_TT, r.base_TF)} "
            f"| {acc(r.meta_acc, r.meta_TT, r.meta_TF)} | {acc(r.cv_acc, r.cv_TT, r.cv_TF)} | {r.cv_FT} "
            f"| {r.threshold:.2f} | {r.n_features} |")
    t = extras["team"]
    lines.append(f"| **team** | {table.companies.sum():,} ({table.bankrupt.sum()}) | | "
                 f"**{acc(t['base_acc'], t['base_TT'], t['base_TF'])}** | **{acc(t['meta_acc'], t['meta_TT'], t['meta_TF'])}** "
                 f"| **{acc(t['cv_acc'], t['cv_TT'], t['cv_TF'])}** | {t['cv_FT']} | | {t['n_features']:.0f} |")
    return "\n".join(lines)


def summary_row(name: str, s: dict) -> str:
    return (f"| {name} | {fmt_acc(s)} | {s['precision']:.2f} | {s['f1']:.2f} | {s['FT']} | "
            f"{s['FF']}({s['FT']}) / {s['TT']}({s['TF']}) |")
