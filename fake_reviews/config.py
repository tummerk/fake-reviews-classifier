"""Central configuration: paths, hyperparameters, constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
TRAIN_CSV = DATA_PROCESSED_DIR / "train.csv"
TEST_CSV = DATA_PROCESSED_DIR / "test.csv"
COMPARISON_CSV = REPORTS_DIR / "comparison.csv"
COMPARISON_FIG = REPORTS_FIGURES_DIR / "comparison.png"
TEST_METRICS_JSON = REPORTS_DIR / "test_metrics.json"
CONFUSION_FIG = REPORTS_FIGURES_DIR / "confusion.png"

KAGGLE_DATASET = "sbhatti/fake-reviews-dataset"
RAW_CSV_FILENAME = "fake_reviews_dataset.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

MAX_FEATURES = 50000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
SUBLINEAR_TF = True

LABEL_COL = "label"
TEXT_COL = "text"
LABEL_REAL = "real"
LABEL_FAKE = "fake"
