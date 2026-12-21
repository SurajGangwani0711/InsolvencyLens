"""Central configuration: paths, seeds and modelling knobs."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_CSV = DATA_DIR / "train_data.csv"
TEST_CSV = DATA_DIR / "test_data.csv"
TEST_LABELS_CSV = DATA_DIR / "test_labels.csv"

TARGET = "Bankrupt?"
INDEX = "Index"

RANDOM_STATE = 42


@dataclass
class Config:
    """Every tunable used by the pipeline, kept in one place for reproducibility."""

    random_state: int = RANDOM_STATE

    # 3.1 Training-data preparation
    corr_threshold: float = 0.90  # |r| above this marks a pair as multicollinear
    n_features: int = 20          # features kept after PCA-loading ranking (brief allows <= 50)
    n_pca_components: int = 20    # leading components whose loadings rank the features
    max_vif: float = 5.0          # variance-inflation cap for the final feature set

    # 3.2 Company characterisation (k between team_size and 2 * team_size)
    team_size: int = 4

    # 3.3 Stacking
    default_design: str = "svm_knn_dt"
    # Optional per-cluster override, e.g. {2: "et_rf_ada"}
    cluster_designs: dict[int, str] = field(default_factory=dict)
    cv_folds: int = 5
    smote_ratio: float = 1.0      # minority : majority after oversampling (applied inside each fold)
    # Threshold is tuned on out-of-fold probabilities to maximise F-beta;
    # beta > 1 favours recall, which is what the brief's accuracy score rewards.
    threshold_beta: float = 2.0
    # Never pick a cut-off that flags more than this share of a subgroup: on clusters with only a
    # handful of bankruptcies, "flag everyone" can otherwise win F-beta and is useless in practice.
    max_flag_rate: float = 0.25

    def design_for(self, cluster_id: int) -> str:
        return self.cluster_designs.get(cluster_id, self.default_design)
