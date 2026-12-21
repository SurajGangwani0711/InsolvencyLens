"""Metrics defined by the project brief, plus the standard ones needed to read them honestly.

The brief scores a model with ``acc = TT / (TT + TF)`` -- i.e. recall on the bankrupt class.
Recall alone can be maximised by predicting "bankrupt" for everyone, so every report in this
repo shows false alarms (FT) and precision next to it.
"""
from __future__ import annotations

import numpy as np


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """Counts using the brief's notation: first letter = truth, second = prediction (T = bankrupt)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "FF": int(np.sum((y_true == 0) & (y_pred == 0))),
        "FT": int(np.sum((y_true == 0) & (y_pred == 1))),
        "TT": int(np.sum((y_true == 1) & (y_pred == 1))),
        "TF": int(np.sum((y_true == 1) & (y_pred == 0))),
    }


def bankrupt_acc(y_true, y_pred) -> float:
    """Equation (1) of the brief: TT / (TT + TF). Defined as 1.0 when there are no bankrupt companies."""
    c = confusion_counts(y_true, y_pred)
    positives = c["TT"] + c["TF"]
    return c["TT"] / positives if positives else 1.0


def summarize(y_true, y_pred) -> dict[str, float]:
    c = confusion_counts(y_true, y_pred)
    flagged = c["TT"] + c["FT"]
    precision = c["TT"] / flagged if flagged else 0.0
    recall = bankrupt_acc(y_true, y_pred)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {**c, "acc": recall, "precision": precision, "f1": f1}


def fmt_acc(summary: dict) -> str:
    """Render as the brief's Table 3 does: ``0.93 [184(14)]``."""
    return f"{summary['acc']:.2f} [{summary['TT']}({summary['TF']})]"


def rank_score(acc_train: float, acc_test: float, n_features: int) -> float:
    """Competition ranking metric from Section 1.1 of the brief."""
    return 0.3 * acc_train + 0.4 * acc_test + 0.3 * (50 - n_features) / 50
