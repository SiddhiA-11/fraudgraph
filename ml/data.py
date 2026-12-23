import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from ml.config import (
    CLASSES_FILE,
    EDGELIST_FILE,
    FEATURES_FILE,
    TRAIN_MAX_STEP,
    VAL_MAX_STEP,
)


def load_elliptic_data():
    """Load real Elliptic Bitcoin Dataset CSVs and build a PyG Data object."""
    for path in (FEATURES_FILE, EDGELIST_FILE, CLASSES_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Place elliptic_txs_features.csv, elliptic_txs_edgelist.csv, "
                "and elliptic_txs_classes.csv inside data/raw/."
            )

    features_df = pd.read_csv(FEATURES_FILE, header=None)
    edges_df = pd.read_csv(EDGELIST_FILE)
    classes_df = pd.read_csv(CLASSES_FILE)

    features_df.columns = ["txId", "time_step"] + [
        f"feat_{i}" for i in range(1, features_df.shape[1] - 1)
    ]

    df = features_df.merge(classes_df, on="txId", how="left")
    label_map = {"1": 1, "2": 0, 1: 1, 2: 0, "unknown": -1}
    df["y"] = df["class"].map(label_map).fillna(-1).astype(int)

    tx_ids = df["txId"].values
    id_to_idx = {int(tx_id): idx for idx, tx_id in enumerate(tx_ids)}

    src = edges_df["txId1"].map(id_to_idx)
    dst = edges_df["txId2"].map(id_to_idx)
    valid_edges = src.notna() & dst.notna()
    edge_index = torch.tensor(
        np.vstack([src[valid_edges].astype(int).values, dst[valid_edges].astype(int).values]),
        dtype=torch.long,
    )

    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    X_raw = df[feature_cols].values.astype(np.float32)
    time_steps = df["time_step"].values.astype(int)
    y = df["y"].values

    known_mask = y != -1
    train_mask = known_mask & (time_steps <= TRAIN_MAX_STEP)
    val_mask = known_mask & (time_steps > TRAIN_MAX_STEP) & (time_steps <= VAL_MAX_STEP)
    test_mask = known_mask & (time_steps > VAL_MAX_STEP)

    # Fit scaler strictly on training nodes to prevent data leakage
    scaler = StandardScaler()
    X_scaled = X_raw.copy()
    X_scaled[train_mask] = scaler.fit_transform(X_raw[train_mask])
    X_scaled[~train_mask] = scaler.transform(X_raw[~train_mask])

    data = Data(
        x=torch.tensor(X_scaled, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(y, dtype=torch.long),
        time_step=torch.tensor(time_steps, dtype=torch.long),
        train_mask=torch.tensor(train_mask, dtype=torch.bool),
        val_mask=torch.tensor(val_mask, dtype=torch.bool),
        test_mask=torch.tensor(test_mask, dtype=torch.bool),
    )

    return data, df, id_to_idx, scaler
