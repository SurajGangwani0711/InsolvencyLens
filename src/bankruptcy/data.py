"""Loading helpers. Column names in the raw CSVs carry a leading space; they are stripped here once."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import INDEX, TARGET, TEST_CSV, TEST_LABELS_CSV, TRAIN_CSV


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_train(path: Path = TRAIN_CSV) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (features, target, index) for the labelled training set."""
    df = _read(path)
    return df.drop(columns=[INDEX, TARGET]), df[TARGET].astype(int), df[INDEX]


def load_test(path: Path = TEST_CSV) -> tuple[pd.DataFrame, pd.Series]:
    """Return (features, index) for the unlabelled competition test set."""
    df = _read(path)
    return df.drop(columns=[INDEX]), df[INDEX]


def load_test_labels(path: Path = TEST_LABELS_CSV) -> pd.Series | None:
    """Test labels recovered from the public UCI release (see scripts/fetch_test_labels.py).

    Returns None when the file has not been generated, so the pipeline still runs without it.
    """
    if not Path(path).exists():
        return None
    df = _read(path)
    return df.set_index(INDEX)[TARGET].astype(int)
