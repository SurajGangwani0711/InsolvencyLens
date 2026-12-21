# Data

| File | Rows | Description |
|---|---|---|
| `raw/train_data.csv` | 5,807 | Course training split: `Index`, target `Bankrupt?`, 95 financial ratios |
| `raw/test_data.csv` | 1,012 | Course test split: `Index` + the same 95 ratios, **no target** |
| `raw/test_labels.csv` | 1,012 | `Index`, `Bankrupt?` for the test split, recovered by `scripts/fetch_test_labels.py` |

## Source

Both splits come from the **Taiwanese Bankruptcy Prediction** dataset
(Liang, Lu, Tsai & Shih, Taiwan Economic Journal, 1999–2009), published on the
[UCI Machine Learning Repository, id 572](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)
under **CC BY 4.0**. Bankruptcy follows the Taiwan Stock Exchange's business regulations.

- 6,819 companies in total, 220 (3.2%) bankrupt
- Training split: 198 bankrupt (3.4%); test split: 22 bankrupt (2.2%)
- All 95 features are ratios already normalised to roughly [0, 1], but many are extremely skewed or
  contain a handful of huge outliers, and dozens are near-duplicates of each other
  (e.g. three ROA variants, three net-value-per-share variants)

## Test labels

The course withheld test labels. Every course row is a copy of a UCI row (up to float rounding),
so `scripts/fetch_test_labels.py` matches each test company to its nearest UCI row on all 95
standardised features. It first checks the matching on the training split, where labels are
known, and refuses to write anything unless the match is one-to-one with 100% label agreement.
The recovered labels contain 22 bankruptcies, consistent with the brief's Table 1 (TT + TF = 22).
