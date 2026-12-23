import pandas as pd
from ml.config import CLASSES_FILE, EDGELIST_FILE, FEATURES_FILE, TRAIN_MAX_STEP, VAL_MAX_STEP


def main():
    for p in (FEATURES_FILE, EDGELIST_FILE, CLASSES_FILE):
        if not p.exists():
            print(f"[MISSING] {p}")
            return
        print(f"[OK] {p} ({p.stat().st_size / (1024*1024):.1f} MB)")

    feats = pd.read_csv(FEATURES_FILE, header=None)
    edges = pd.read_csv(EDGELIST_FILE)
    classes = pd.read_csv(CLASSES_FILE)

    print(f"Features shape: {feats.shape}")
    print(f"Edgelist shape: {edges.shape}")
    print(f"Classes shape : {classes.shape}")
    print("Class distribution:")
    print(classes["class"].value_counts(dropna=False))

    steps = feats[1]
    print(f"Time steps: min={steps.min()}, max={steps.max()}")
    print(
        f"Temporal split counts -> train (1-{TRAIN_MAX_STEP}): {(steps <= TRAIN_MAX_STEP).sum()}, "
        f"val ({TRAIN_MAX_STEP+1}-{VAL_MAX_STEP}): {((steps > TRAIN_MAX_STEP) & (steps <= VAL_MAX_STEP)).sum()}, "
        f"test ({VAL_MAX_STEP+1}-49): {(steps > VAL_MAX_STEP).sum()}"
    )


if __name__ == "__main__":
    main()
