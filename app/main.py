import os
# Avoid macOS arm64 OpenMP (libomp) conflicts between xgboost, torch, and scikit-learn
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import time
from collections import deque
from typing import Dict, List

import joblib
import numpy as np
# Import xgboost before torch (via ml.data) to avoid macOS arm64 OpenMP segfault
import xgboost  # noqa: F401
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml.config import ARTIFACTS_DIR
from ml.data import load_elliptic_data

app = FastAPI(title="FraudGraph Unified API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ScoreRequest(BaseModel):
    tx_id: int


class ScoreResponse(BaseModel):
    tx_id: int
    fraud_probability: float
    risk_level: str
    latency_ms: float
    time_step: int
    direct_neighbors: List[int]


state: Dict = {
    "loaded": False,
    "id_to_idx": {},
    "idx_to_id": {},
    "X": None,
    "embeddings": None,
    "time_steps": None,
    "test_mask": None,
    "adj": None,
    "model": None,
}


def get_risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "HIGH"
    if prob >= 0.35:
        return "MEDIUM"
    return "LOW"


def score_idx(idx: int) -> float:
    features = np.hstack([state["X"][idx], state["embeddings"][idx]]).reshape(1, -1)
    return float(state["model"].predict_proba(features)[0, 1])


def load_artifacts():
    data, _, id_to_idx, _ = load_elliptic_data()
    model_path = ARTIFACTS_DIR / "xgb_hybrid.pkl"
    emb_path = ARTIFACTS_DIR / "gnn_embeddings.npy"
    if not model_path.exists() or not emb_path.exists():
        raise RuntimeError("Trained artifacts missing. Run `python -m ml.train` first.")

    src, dst = data.edge_index.numpy()
    adj = [[] for _ in range(data.num_nodes)]
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[u].append(v)
        adj[v].append(u)

    state["id_to_idx"] = id_to_idx
    state["idx_to_id"] = {v: int(k) for k, v in id_to_idx.items()}
    state["X"] = data.x.numpy()
    state["embeddings"] = np.load(emb_path)
    state["time_steps"] = data.time_step.numpy()
    state["test_mask"] = data.test_mask.numpy()
    state["adj"] = adj
    state["model"] = joblib.load(model_path)
    state["loaded"] = True


@app.on_event("startup")
def startup_event():
    try:
        load_artifacts()
    except Exception as exc:
        print(f"Warning: API started without loaded artifacts: {exc}")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["loaded"]}


@app.post("/score", response_model=ScoreResponse)
def score_transaction(req: ScoreRequest):
    if not state["loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded yet.")
    if req.tx_id not in state["id_to_idx"]:
        raise HTTPException(status_code=404, detail=f"tx_id {req.tx_id} not found.")

    start = time.perf_counter()
    idx = state["id_to_idx"][req.tx_id]
    prob = score_idx(idx)
    neighbors_idx = list(dict.fromkeys(state["adj"][idx]))[:20]
    direct_neighbors = [state["idx_to_id"][n] for n in neighbors_idx]
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return ScoreResponse(
        tx_id=req.tx_id,
        fraud_probability=round(prob, 4),
        risk_level=get_risk_level(prob),
        latency_ms=latency_ms,
        time_step=int(state["time_steps"][idx]),
        direct_neighbors=direct_neighbors,
    )


@app.get("/graph/{tx_id}")
def get_subgraph(tx_id: int, hops: int = Query(2, ge=1, le=3), max_nodes: int = Query(60, ge=5, le=120)):
    if not state["loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded yet.")
    if tx_id not in state["id_to_idx"]:
        raise HTTPException(status_code=404, detail=f"tx_id {tx_id} not found.")

    center = state["id_to_idx"][tx_id]
    visited = {center: 0}
    queue = deque([center])

    while queue and len(visited) < max_nodes:
        curr = queue.popleft()
        depth = visited[curr]
        if depth >= hops:
            continue
        for nxt in state["adj"][curr]:
            if nxt not in visited and len(visited) < max_nodes:
                visited[nxt] = depth + 1
                queue.append(nxt)

    nodes = []
    for idx, depth in visited.items():
        prob = score_idx(idx)
        nodes.append(
            {
                "id": state["idx_to_id"][idx],
                "fraud_probability": round(prob, 4),
                "risk_level": get_risk_level(prob),
                "time_step": int(state["time_steps"][idx]),
                "depth": depth,
                "is_center": idx == center,
            }
        )

    node_set = set(visited.keys())
    seen_links = set()
    links = []
    for u in node_set:
        for v in state["adj"][u]:
            if v in node_set and u != v:
                edge_key = (min(u, v), max(u, v))
                if edge_key not in seen_links:
                    seen_links.add(edge_key)
                    links.append(
                        {
                            "source": state["idx_to_id"][u],
                            "target": state["idx_to_id"][v],
                        }
                    )

    return {"center": tx_id, "nodes": nodes, "links": links}


@app.get("/metrics")
def get_metrics():
    mapping = {
        "baseline_xgb": ARTIFACTS_DIR / "xgb_baseline_metrics.json",
        "graphsage_gnn": ARTIFACTS_DIR / "gnn_metrics.json",
        "hybrid_xgb": ARTIFACTS_DIR / "xgb_hybrid_metrics.json",
    }
    output = {}
    for key, path in mapping.items():
        if path.exists():
            with open(path, "r") as f:
                output[key] = json.load(f)
        else:
            output[key] = None
    return output


@app.get("/samples")
def get_samples():
    if not state["loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded yet.")

    test_indices = np.where(state["test_mask"])[0]
    if len(test_indices) == 0:
        return {"high_risk": [], "low_risk": []}

    subset = test_indices[:500]
    X_sub = np.hstack([state["X"][subset], state["embeddings"][subset]])
    probs = state["model"].predict_proba(X_sub)[:, 1]

    order_high = np.argsort(-probs)[:5]
    order_low = np.argsort(probs)[:5]

    return {
        "high_risk": [
            {"tx_id": state["idx_to_id"][int(subset[i])], "fraud_probability": round(float(probs[i]), 4)}
            for i in order_high
        ],
        "low_risk": [
            {"tx_id": state["idx_to_id"][int(subset[i])], "fraud_probability": round(float(probs[i]), 4)}
            for i in order_low
        ],
    }
