# FraudGraph | Graph-Based Cryptocurrency Fraud Detection

**A hybrid AI/ML system combining Graph Neural Networks and XGBoost to detect illicit cryptocurrency transactions.**

FraudGraph is a full-stack cryptocurrency fraud detection platform built using the Elliptic Bitcoin Transaction Dataset. It combines traditional machine learning with graph representation learning to identify suspicious transaction patterns by analyzing both transaction-level features and relationships between connected transactions.

Unlike conventional fraud detection models that analyze transactions independently, FraudGraph leverages **GraphSAGE Graph Neural Networks (GNNs)** to learn structural representations of the transaction network and integrates these embeddings with original transaction features through a Hybrid XGBoost classifier.

The platform includes a React + TypeScript dashboard and a FastAPI backend for model inference, transaction graph exploration, and performance monitoring.

---

## Key Highlights

- **Hybrid ML Architecture:** Combines transaction-level features with GraphSAGE-generated graph embeddings.
- **Graph Neural Networks:** Implements GraphSAGE to learn contextual representations from transaction relationships.
- **XGBoost Baseline:** Establishes a traditional machine learning benchmark for comparison.
- **Temporal Validation:** Uses a strict chronological train-validation-test split to prevent temporal data leakage.
- **Transaction Graph Exploration:** Supports interactive 2-hop transaction relationship visualization.
- **Model Performance Dashboard:** Provides model comparison and evaluation metrics.
- **REST API:** Exposes prediction, graph exploration, health monitoring, and evaluation endpoints through FastAPI.
- **Full-Stack Implementation:** Integrates a React + TypeScript frontend with a Python-based ML backend.

---

## Model Performance

FraudGraph evaluates the baseline XGBoost model against the Hybrid XGBoost model.

\<text>Reported benchmark results\</text>

| Evaluation Metric | XGBoost Baseline | Hybrid XGBoost |
| ----------------- | ---------------: | -------------: |
| Validation PR-AUC |           0.7495 |     **0.8527** |
| Test PR-AUC       |           0.4538 |     **0.4805** |
| F1-Score          |           0.5176 |     **0.5291** |

The hybrid architecture improves the reported PR-AUC and F1-score over the baseline.

**Why PR-AUC?**

Fraud detection involves class imbalance, where illicit transactions represent a smaller proportion of the overall transaction population. Precision-Recall AUC is therefore an important evaluation metric for understanding the trade-off between identifying illicit transactions and minimizing false positives.

---

## System Architecture

```mermaid
flowchart TD
    A["Elliptic Bitcoin Dataset"] --> B["Data Preprocessing"]
    B --> C["Transaction Features"]
    B --> D["Transaction Graph"]

    C --> E["XGBoost Baseline"]
    D --> F["GraphSAGE GNN"]

    C --> G["Hybrid XGBoost"]
    F --> G

    E --> H["Model Evaluation"]
    G --> H

    H --> I["Trained Model Artifacts"]
    I --> J["FastAPI Backend"]

    J --> K["React + TypeScript Dashboard"]
```

### Architecture Components

**1. Data Processing**

Loads and preprocesses the Elliptic dataset, including transaction features, transaction relationships, and class labels.

**2. XGBoost Baseline**

Trains a gradient-boosted decision tree classifier using original transaction-level features.

**3. GraphSAGE**

Constructs graph-based representations by aggregating information from neighboring transaction nodes.

**4. Hybrid XGBoost**

Combines original transaction features with GraphSAGE embeddings to capture both feature-level and relational information.

**5. FastAPI Backend**

Serves trained models and exposes REST endpoints for transaction scoring, graph exploration, and model evaluation.

**6. React Dashboard**

Provides an interactive interface for model comparison, performance monitoring, and transaction graph visualization.

---

## Temporal Data Splitting

To maintain chronological evaluation and reduce the risk of data leakage, FraudGraph uses a strict temporal split.

| Dataset    | Time Steps | Purpose                        |
| ---------- | ---------- | ------------------------------ |
| Training   | 1–34       | Model training                 |
| Validation | 35–41      | Model validation and selection |
| Testing    | 42–49      | Final performance evaluation   |

This approach ensures that validation and test transactions belong to later time periods than the training data.

Temporal separation is particularly important in financial fraud detection because random splitting can introduce unrealistic evaluation conditions.

---

## Technology Stack

| Category          | Technologies                         |
| ----------------- | ------------------------------------ |
| Frontend          | React, TypeScript, Vite              |
| Backend           | Python, FastAPI                      |
| Machine Learning  | XGBoost, Scikit-learn                |
| Deep Learning     | PyTorch, PyTorch Geometric           |
| Graph Learning    | GraphSAGE                            |
| Data Processing   | Pandas, NumPy                        |
| Model Persistence | Joblib                               |
| API Server        | Uvicorn                              |
| Dataset           | Elliptic Bitcoin Transaction Dataset |

---

## Dataset

FraudGraph uses the **Elliptic Bitcoin Transaction Dataset**, a publicly available dataset designed for research into illicit cryptocurrency transaction detection.

The dataset contains three primary files:

| File                        | Description                |
| --------------------------- | -------------------------- |
| `elliptic_txs_features.csv` | Transaction-level features |
| `elliptic_txs_edgelist.csv` | Transaction relationships  |
| `elliptic_txs_classes.csv`  | Transaction class labels   |

**Dataset Source:** [Elliptic Bitcoin Dataset – Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

Download the dataset and place the CSV files inside:

```text
data/
└── raw/
    ├── elliptic_txs_features.csv
    ├── elliptic_txs_edgelist.csv
    └── elliptic_txs_classes.csv
```

Dataset files are not included in this repository and must be downloaded separately.

---

## API Endpoints

FraudGraph uses FastAPI to expose its machine learning and graph analysis functionality.

| Endpoint         | Description                                           |
| ---------------- | ----------------------------------------------------- |
| `/health`        | Checks backend service health                         |
| `/score`         | Scores a transaction using the fraud detection system |
| `/graph/{tx_id}` | Retrieves transaction graph information               |
| `/metrics`       | Retrieves model evaluation metrics                    |
| `/samples`       | Retrieves sample transactions for exploration         |

Interactive API documentation is available through FastAPI Swagger UI:

```text
http://localhost:8000/docs
```

---

## Project Structure

```text
fraudgraph/
│
├── app/                 # FastAPI backend
│
├── artifacts/           # Trained model artifacts
│
├── data/
│   └── raw/             # Elliptic dataset files
│
├── frontend/            # React + TypeScript dashboard
│
├── ml/                  # ML and GNN training pipelines
│
├── tests/               # Dataset validation and tests
│
├── Dockerfile           # Docker configuration
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.10+
- Node.js and npm
- Git
- Elliptic Bitcoin Transaction Dataset

### 1. Clone the Repository

```bash
git clone https://github.com/SiddhiA-11/fraudgraph.git

cd fraudgraph
```

### 2. Set Up the Backend Environment

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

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

### 3. Configure the Dataset

Download the Elliptic dataset and place the three required CSV files inside `data/raw/`.

Verify the dataset:

```bash
python -m tests.check_data
```

### 4. Train the Models

Execute the complete training pipeline:

```bash
python -m ml.train
```

This pipeline trains the baseline XGBoost model, GraphSAGE GNN, and Hybrid XGBoost model.

To retrain the models:

```bash
python -m ml.retrain
```

### 5. Start the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

Backend:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

### 6. Start the React Frontend

Open another terminal:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the dashboard:

```text
http://localhost:5173
```

---

## Testing and Evaluation

FraudGraph evaluates its models using classification metrics appropriate for imbalanced fraud detection problems.

Key evaluation metrics include:

- **PR-AUC:** Measures precision-recall performance across classification thresholds.
- **F1-Score:** Measures the balance between precision and recall.
- **Temporal Evaluation:** Evaluates model performance on later, unseen time periods.

The dashboard also provides model comparison and graph-based transaction exploration.

---

## Future Enhancements

- Real-time cryptocurrency transaction monitoring.
- Explainable AI integration for transaction-level prediction explanations.
- Advanced suspicious transaction pattern discovery.
- Integration with additional blockchain datasets.
- Scalable cloud deployment and model serving.
- Continuous model monitoring and drift detection.

---

## Why FraudGraph?

Financial fraud is rarely an isolated event. Suspicious activity can emerge through relationships and patterns across interconnected transactions.

FraudGraph explores how **Graph Neural Networks and traditional machine learning can work together** to analyze these relationships and improve cryptocurrency fraud detection.

The project demonstrates practical implementation of:

- Graph Neural Networks and representation learning.
- Hybrid machine learning architectures.
- Temporal model validation and evaluation.
- Financial fraud detection.
- REST API development using FastAPI.
- Full-stack application engineering.

---

## Author

**Siddhi Agrawal**

B.Tech – Information Technology

- GitHub: [@SiddhiA-11](https://github.com/SiddhiA-11)
- LinkedIn: [Siddhi Agrawal](https://www.linkedin.com/in/siddhi-agrawal-299649350/)

---

\<p align="center">
&#x20; \<b>FraudGraph\</b>\<br/>
&#x20; Connecting transaction intelligence with graph-based learning.
\</p>
