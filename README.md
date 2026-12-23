# FraudGraph Unified Full-Stack

Combines the clean **`app/` + `ml/` + `tests/` + `artifacts/`** backend structure with the **full-stack React + TypeScript + FastAPI + GraphSAGE GNN + Hybrid XGBoost** dashboard for the real-world **Elliptic Bitcoin Dataset**.

## 1. Place Your 3 Downloaded CSVs
Put the three CSV files you downloaded from Kaggle (`ellipticco/elliptic-data-set`) into `data/raw/`:
- `data/raw/elliptic_txs_features.csv`
- `data/raw/elliptic_txs_edgelist.csv`
- `data/raw/elliptic_txs_classes.csv`

## 2. Backend & ML Setup (Terminal 1)
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Optional: verify your 3 raw CSVs
python -m tests.check_data

# Train Baseline XGBoost, GraphSAGE GNN, and Hybrid XGBoost
python -m ml.train

# Start the FastAPI server
uvicorn app.main:app --reload
```
*(You can retrain anytime with `python -m ml.retrain`.)*

## 3. Frontend Setup (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
