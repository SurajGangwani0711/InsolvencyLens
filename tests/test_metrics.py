import pytest

from bankruptcy.metrics import bankrupt_acc, confusion_counts, fmt_acc, rank_score, summarize


def test_confusion_counts_use_brief_notation():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 0, 1]
    assert confusion_counts(y_true, y_pred) == {"FF": 1, "FT": 1, "TT": 2, "TF": 1}


def test_bankrupt_acc_is_recall_on_bankrupt_class():
    assert bankrupt_acc([1, 1, 1, 1, 0], [1, 1, 1, 0, 0]) == pytest.approx(0.75)


def test_bankrupt_acc_is_one_without_bankruptcies():
    # Brief's Table 3: a constant subgroup reports 1.00 [0(0)]
    assert bankrupt_acc([0, 0, 0], [0, 0, 0]) == 1.0


def test_brief_table1_baseline_reproduces():
    # 5 TT and 193 TF on the training data -> 0.025
    y_true = [1] * 198
    y_pred = [1] * 5 + [0] * 193
    assert round(bankrupt_acc(y_true, y_pred), 3) == 0.025


def test_summary_precision_and_format():
    s = summarize([1, 1, 0, 0], [1, 0, 1, 1])
    assert s["precision"] == pytest.approx(1 / 3)
    assert fmt_acc(s) == "0.50 [1(1)]"


def test_rank_score_formula():
    assert rank_score(1.0, 1.0, 0) == pytest.approx(1.0)
    assert rank_score(0.5, 0.5, 25) == pytest.approx(0.15 + 0.2 + 0.15)
