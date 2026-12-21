"""Recover ground-truth labels for the competition test set from the public UCI release.

The course split the public "Taiwanese Bankruptcy Prediction" dataset (UCI id 572, 6,819 companies,
CC BY 4.0) into 5,807 training rows and 1,012 unlabelled test rows. Every course row is a copy of a
UCI row (values differ only by float rounding), so each test company is matched to its nearest UCI
row on all 95 standardised features and inherits that row's ``Bankrupt?`` label.

The match is verified on the training set, where labels are known: it must be one-to-one and agree
on every label, otherwise the script aborts.

    python scripts/fetch_test_labels.py
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UCI_URL = "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip"
MAX_DISTANCE = 1e-3  # in standardised units; observed matches are ~1e-5


def download_uci() -> pd.DataFrame:
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    name = next(n for n in archive.namelist() if n.endswith(".csv"))
    return pd.read_csv(archive.open(name))


def match(uci: pd.DataFrame, rows: pd.DataFrame, features: list[str]) -> np.ndarray:
    scale = uci[features].std().replace(0, 1)
    nn = NearestNeighbors(n_neighbors=1).fit(uci[features] / scale)
    dist, idx = nn.kneighbors(rows[features] / scale)
    if dist.max() > MAX_DISTANCE or len(np.unique(idx)) != len(rows):
        sys.exit(f"Ambiguous match (max distance {dist.max():.2e}); refusing to write labels.")
    return idx[:, 0]


def main() -> None:
    uci = download_uci()
    train = pd.read_csv(RAW / "train_data.csv")
    test = pd.read_csv(RAW / "test_data.csv")
    features = [c for c in test.columns if c != "Index"]

    train_idx = match(uci, train, features)
    agree = (uci["Bankrupt?"].to_numpy()[train_idx] == train["Bankrupt?"].to_numpy()).mean()
    if agree != 1.0:
        sys.exit(f"Training labels agree on only {agree:.2%} of rows; refusing to write labels.")

    test_idx = match(uci, test, features)
    labels = pd.DataFrame({"Index": test["Index"], "Bankrupt?": uci["Bankrupt?"].to_numpy()[test_idx]})
    out = RAW / "test_labels.csv"
    labels.to_csv(out, index=False)
    print(f"Verified on {len(train)} training rows (100% label agreement).")
    print(f"Wrote {out.relative_to(ROOT)}: {len(labels)} rows, {int(labels['Bankrupt?'].sum())} bankrupt.")


if __name__ == "__main__":
    main()
