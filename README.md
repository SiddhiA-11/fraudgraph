# FraudGraph — Graph-Based Cryptocurrency Fraud Detection

**Detecting suspicious cryptocurrency transactions using Graph Neural Networks and Hybrid Machine Learning.**

FraudGraph is a full-stack fraud detection system designed to identify potentially illicit cryptocurrency transactions by analyzing transaction features and relationships between transactions.

Unlike traditional fraud detection approaches that evaluate transactions independently, FraudGraph incorporates graph-based learning to capture relational patterns and suspicious connections within the Bitcoin transaction network.

The system combines **XGBoost, GraphSAGE Graph Neural Networks, and a Hybrid XGBoost model** with an interactive React dashboard to support transaction-level fraud analysis.

---

## Key Features

- **Graph-Based Fraud Detection:** Uses GraphSAGE to learn representations from transaction relationships.
- **Traditional ML Baseline:** Implements XGBoost for transaction classification using engineered features.
- **Hybrid Detection Architecture:** Combines graph-derived information with machine learning for enhanced transaction analysis.
- **Transaction Relationship Analysis:** Models Bitcoin transactions as a graph to capture connected patterns.
- **Full-Stack Architecture:** Integrates a FastAPI backend with a React and TypeScript frontend.
- **Model Training Pipeline:** Supports training and retraining of the baseline, GNN, and hybrid models.
- **Interactive Dashboard:** Provides a frontend for interacting with the fraud detection system.

---

## System Architecture

```mermaid
flowchart TD
    A[Elliptic Bitcoin Dataset] --> B[Data Preprocessing]
    B --> C[Transaction Features]
    B --> D[Transaction Graph]
    
    C --> E[XGBoost Baseline]
    D --> F[GraphSAGE GNN]
    
    E --> G[Hybrid XGBoost]
    F --> G
    
    G --> H[Trained Models]
    H --> I[FastAPI Backend]
    I --> J[React + TypeScript Dashboard]
```

### Detection Pipeline

1. **Data Ingestion:** Loads transaction features, transaction relationships, and transaction labels.
2. **Preprocessing:** Prepares transaction features and graph structures for model training.
3. **Baseline Modeling:** Trains an XGBoost classifier on transaction features.
4. **Graph Learning:** Uses GraphSAGE to learn transaction representations from the graph structure.
5. **Hybrid Modeling:** Uses a hybrid XGBoost model to combine graph-based information with machine learning features.
6. **Serving:** Exposes the trained models through a FastAPI backend.
7. **Visualization:** Connects the backend to a React-based dashboard.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Pydantic |
| Machine Learning | XGBoost, Scikit-learn |
| Deep Learning | PyTorch, PyTorch Geometric |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| API Server | Uvicorn |
| Dataset | Elliptic Bitcoin Dataset |

---

## Dataset

FraudGraph uses the **Elliptic Bitcoin Transaction Dataset**, a publicly available dataset for cryptocurrency transaction classification.

The dataset contains three primary files:

| File | Description |
|---|---|
| `elliptic_txs_features.csv` | Transaction-level features |
| `elliptic_txs_edgelist.csv` | Relationships between transactions |
| `elliptic_txs_classes.csv` | Transaction class labels |

### Dataset Source

[Kaggle — Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

Download the dataset and place the three CSV files inside:

```text
data/
└── raw/
    ├── elliptic_txs_features.csv
    ├── elliptic_txs_edgelist.csv
    └── elliptic_txs_classes.csv
```

**Note:** The dataset is not included in this repository. Download it separately from Kaggle.

---

## Project Structure

```text
fraudgraph/
│
├── app/
│   └── main.py
│
├── artifacts/
│   └── Trained model artifacts
│
├── data/
│   └── raw/
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── ...
│
├── ml/
│   ├── train.py
│   └── retrain.py
│
├── tests/
│   └── check_data.py
│
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.10+
- Node.js and npm
- Git
- Dataset files from Kaggle

### 1. Clone the Repository

```bash
git clone https://github.com/SiddhiA-11/fraudgraph.git

cd fraudgraph
```

### 2. Prepare the Python Environment

```bash
python -m venv venv
```

Activate the environment:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Download the Elliptic dataset and place the three CSV files in `data/raw/`.

Verify the dataset:

```bash
python -m tests.check_data
```

### 4. Train the Machine Learning Models

Run the training pipeline:

```bash
python -m ml.train
```

To retrain the models:

```bash
python -m ml.retrain
```

### 5. Start the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

The backend will be available at:

```text
http://localhost:8000
```

FastAPI interactive API documentation:

```text
http://localhost:8000/docs
```

### 6. Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application:

```text
http://localhost:5173
```

---

## Testing

Run the dataset validation utility:

```bash
python -m tests.check_data
```

This checks whether the required dataset files are available before training.

---

## Future Enhancements

- Real-time cryptocurrency transaction monitoring.
- Advanced graph visualization and suspicious transaction tracing.
- Explainable AI using SHAP-based feature attribution.
- Model performance comparison and evaluation dashboards.
- Integration with additional blockchain transaction datasets.
- Scalable model-serving and deployment infrastructure.

---

## Project Objective

FraudGraph explores how graph representation learning and traditional machine learning can be combined to identify suspicious financial activity in complex transaction networks.

The project demonstrates the application of **Graph Neural Networks, hybrid machine learning, API development, and full-stack engineering** to a real-world financial fraud detection problem.

---

## Author

**Siddhi Agrawal**

- GitHub: [@SiddhiA-11](https://github.com/SiddhiA-11)
- LinkedIn: [Connect on LinkedIn](https://www.linkedin.com/in/siddhi-agrawal-299649350/)

---

*FraudGraph — Understanding transaction relationships to detect financial fraud.*
