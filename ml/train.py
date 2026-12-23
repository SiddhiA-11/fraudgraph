import os
# Avoid macOS arm64 OpenMP (libomp) conflicts between xgboost, torch, and scikit-learn
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import joblib
import numpy as np
# Import xgboost before torch to avoid macOS arm64 OpenMP (libomp) segfault
import xgboost as xgb
import torch

from ml.config import (
    ARTIFACTS_DIR,
    DROPOUT,
    EPOCHS,
    HIDDEN_CHANNELS,
    LEARNING_RATE,
    RANDOM_STATE,
    WEIGHT_DECAY,
)
from ml.data import load_elliptic_data
from ml.gnn import FraudGraphSAGE
from ml.metrics import evaluate_predictions


def train_baseline_xgb(data):
    X = data.x.numpy()
    y = data.y.numpy()
    tr, va, te = data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()

    pos_weight = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)

    results = {
        "val": evaluate_predictions(y[va], model.predict_proba(X[va])[:, 1]),
        "test": evaluate_predictions(y[te], model.predict_proba(X[te])[:, 1]),
    }
    joblib.dump(model, ARTIFACTS_DIR / "xgb_baseline.pkl")
    with open(ARTIFACTS_DIR / "xgb_baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Baseline XGBoost Metrics:", json.dumps(results, indent=2))
    return results


def train_gnn(data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    model = FraudGraphSAGE(
        in_channels=data.num_node_features,
        hidden_channels=HIDDEN_CHANNELS,
        dropout=DROPOUT,
    ).to(device)

    y_train = data.y[data.train_mask].float()
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_pr_auc = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask].float())
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(data.x, data.edge_index)[data.val_mask]).cpu().numpy()
                val_y = data.y[data.val_mask].cpu().numpy()
                val_m = evaluate_predictions(val_y, val_probs)
                print(
                    f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
                    f"Val PR-AUC: {val_m['pr_auc']:.4f} | Val F1: {val_m['f1']:.4f}"
                )
                if val_m["pr_auc"] > best_val_pr_auc:
                    best_val_pr_auc = val_m["pr_auc"]
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    with torch.no_grad():
        embeddings = model.encode(data.x, data.edge_index).cpu().numpy()
        probs = torch.sigmoid(model(data.x, data.edge_index)).cpu().numpy()

    results = {
        "val": evaluate_predictions(
            data.y[data.val_mask].cpu().numpy(), probs[data.val_mask.cpu().numpy()]
        ),
        "test": evaluate_predictions(
            data.y[data.test_mask].cpu().numpy(), probs[data.test_mask.cpu().numpy()]
        ),
    }
    torch.save(best_state, ARTIFACTS_DIR / "graphsage_best.pt")
    np.save(ARTIFACTS_DIR / "gnn_embeddings.npy", embeddings)
    with open(ARTIFACTS_DIR / "gnn_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("GraphSAGE GNN Metrics:", json.dumps(results, indent=2))
    return embeddings, results


def train_hybrid_xgb(data, embeddings):
    X_hybrid = np.hstack([data.x.numpy(), embeddings])
    y = data.y.numpy()
    tr, va, te = data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()

    pos_weight = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_hybrid[tr], y[tr], eval_set=[(X_hybrid[va], y[va])], verbose=False)

    results = {
        "val": evaluate_predictions(y[va], model.predict_proba(X_hybrid[va])[:, 1]),
        "test": evaluate_predictions(y[te], model.predict_proba(X_hybrid[te])[:, 1]),
    }
    joblib.dump(model, ARTIFACTS_DIR / "xgb_hybrid.pkl")
    with open(ARTIFACTS_DIR / "xgb_hybrid_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Hybrid XGBoost (Tabular + GNN) Metrics:", json.dumps(results, indent=2))
    return results


def run_all():
    print("=== Loading Elliptic Dataset ===")
    data, _, _, _ = load_elliptic_data()
    print(f"Loaded graph: {data.num_nodes} nodes, {data.num_edges} edges")

    print("\n=== Step 1/3: Baseline XGBoost ===")
    train_baseline_xgb(data)

    print("\n=== Step 2/3: GraphSAGE GNN ===")
    embeddings, _ = train_gnn(data)

    print("\n=== Step 3/3: Hybrid XGBoost ===")
    train_hybrid_xgb(data, embeddings)

    print("\nAll artifacts saved to ./artifacts/")


if __name__ == "__main__":
    run_all()
