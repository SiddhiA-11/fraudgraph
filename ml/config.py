from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Elliptic Bitcoin Dataset CSV filenames
FEATURES_FILE = DATA_RAW_DIR / "elliptic_txs_features.csv"
EDGELIST_FILE = DATA_RAW_DIR / "elliptic_txs_edgelist.csv"
CLASSES_FILE = DATA_RAW_DIR / "elliptic_txs_classes.csv"

# Temporal split on Elliptic's 49 time steps (prevents data leakage)
TRAIN_MAX_STEP = 34
VAL_MAX_STEP = 41
# Test steps: 42..49

# Model hyperparameters
HIDDEN_CHANNELS = 64
DROPOUT = 0.3
LEARNING_RATE = 0.005
WEIGHT_DECAY = 5e-4
EPOCHS = 100
RANDOM_STATE = 42
