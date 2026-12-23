import React, { useEffect, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { Activity, Network, Search, ShieldAlert } from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

interface ScoreResult {
  tx_id: number;
  fraud_probability: number;
  risk_level: "HIGH" | "MEDIUM" | "LOW";
  latency_ms: number;
  time_step: number;
  direct_neighbors: number[];
}

interface GraphNode {
  id: number;
  fraud_probability: number;
  risk_level: "HIGH" | "MEDIUM" | "LOW";
  time_step: number;
  depth: number;
  is_center: boolean;
}

interface GraphData {
  center: number;
  nodes: GraphNode[];
  links: { source: number; target: number }[];
}

interface MetricSet {
  pr_auc: number;
  roc_auc: number;
  f1: number;
  recall_at_1pct_fpr: number;
}

interface AllMetrics {
  baseline_xgb: { val: MetricSet; test: MetricSet } | null;
  graphsage_gnn: { val: MetricSet; test: MetricSet } | null;
  hybrid_xgb: { val: MetricSet; test: MetricSet } | null;
}

interface Samples {
  high_risk: { tx_id: number; fraud_probability: number }[];
  low_risk: { tx_id: number; fraud_probability: number }[];
}

export default function App() {
  const [txInput, setTxInput] = useState("");
  const [score, setScore] = useState<ScoreResult | null>(null);
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [metrics, setMetrics] = useState<AllMetrics | null>(null);
  const [samples, setSamples] = useState<Samples>({ high_risk: [], low_risk: [] });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API_BASE}/metrics`)
      .then((r) => r.json())
      .then(setMetrics)
      .catch(() => {});

    fetch(`${API_BASE}/samples`)
      .then((r) => r.json())
      .then((data) => {
        setSamples(data);
        if (data.high_risk?.length > 0) {
          const firstId = String(data.high_risk[0].tx_id);
          setTxInput(firstId);
          inspectTx(data.high_risk[0].tx_id);
        }
      })
      .catch(() => {});
  }, []);

  async function inspectTx(id: number) {
    setError("");
    setLoading(true);
    try {
      const [scoreRes, graphRes] = await Promise.all([
        fetch(`${API_BASE}/score`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tx_id: id }),
        }),
        fetch(`${API_BASE}/graph/${id}?hops=2&max_nodes=60`),
      ]);
      if (!scoreRes.ok) {
        const err = await scoreRes.json();
        throw new Error(err.detail || "Failed to score transaction");
      }
      setScore(await scoreRes.json());
      setGraph(await graphRes.json());
    } catch (e: any) {
      setError(e.message || "Could not connect to FastAPI backend.");
    } finally {
      setLoading(false);
    }
  }

  function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    const id = Number(txInput.trim());
    if (!Number.isInteger(id)) {
      setError("Please enter a valid numeric tx_id.");
      return;
    }
    inspectTx(id);
  }

  function nodeColor(node: any) {
    if (node.is_center) return "#3b82f6";
    if (node.risk_level === "HIGH") return "#ef4444";
    if (node.risk_level === "MEDIUM") return "#f59e0b";
    return "#10b981";
  }

  return (
    <div className="container">
      <header>
        <div className="brand">
          <ShieldAlert size={28} color="#3b82f6" />
          <div>
            <h1>FraudGraph</h1>
            <div className="subtitle">
              Real-Time GraphSAGE + Hybrid XGBoost Fraud Ring Detector (Elliptic Dataset)
            </div>
          </div>
        </div>
      </header>

      <form className="search-bar" onSubmit={handleSearch}>
        <input
          type="text"
          placeholder="Enter Elliptic transaction ID (tx_id)..."
          value={txInput}
          onChange={(e) => setTxInput(e.target.value)}
        />
        <button className="btn" type="submit" disabled={loading}>
          <Search size={16} />
          {loading ? "Scoring..." : "Analyze"}
        </button>
      </form>

      {(samples.high_risk.length > 0 || samples.low_risk.length > 0) && (
        <div className="samples">
          <span>Try high-risk:</span>
          {samples.high_risk.map((s) => (
            <button
              key={s.tx_id}
              className="chip high"
              onClick={() => {
                setTxInput(String(s.tx_id));
                inspectTx(s.tx_id);
              }}
            >
              {s.tx_id} ({(s.fraud_probability * 100).toFixed(0)}%)
            </button>
          ))}
          <span style={{ marginLeft: 8 }}>low-risk:</span>
          {samples.low_risk.map((s) => (
            <button
              key={s.tx_id}
              className="chip low"
              onClick={() => {
                setTxInput(String(s.tx_id));
                inspectTx(s.tx_id);
              }}
            >
              {s.tx_id} ({(s.fraud_probability * 100).toFixed(0)}%)
            </button>
          ))}
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <div className="grid">
        <div className="card">
          <h2>
            <Activity size={18} color="#3b82f6" /> Risk Assessment
          </h2>
          {score ? (
            <>
              <div className="stat-row">
                <span>Transaction ID</span>
                <strong>{score.tx_id}</strong>
              </div>
              <div className="stat-row">
                <span>Fraud Probability</span>
                <strong>{(score.fraud_probability * 100).toFixed(2)}%</strong>
              </div>
              <div className="stat-row">
                <span>Risk Level</span>
                <span className={`badge ${score.risk_level}`}>{score.risk_level}</span>
              </div>
              <div className="stat-row">
                <span>Time Step</span>
                <strong>{score.time_step} / 49</strong>
              </div>
              <div className="stat-row">
                <span>Direct Neighbors</span>
                <strong>{score.direct_neighbors.length}</strong>
              </div>
              <div className="stat-row">
                <span>Inference Latency</span>
                <strong>{score.latency_ms} ms</strong>
              </div>
            </>
          ) : (
            <div className="subtitle">Search or select a sample transaction to inspect.</div>
          )}
        </div>

        <div className="card">
          <h2>
            <Network size={18} color="#3b82f6" /> 2-Hop Fraud Ring Subgraph (click any node)
          </h2>
          <div className="graph-box">
            {graph && (
              <ForceGraph2D
                graphData={graph}
                width={760}
                height={420}
                backgroundColor="#070a12"
                nodeColor={nodeColor}
                nodeVal={(n: any) => (n.is_center ? 8 : 4)}
                nodeLabel={(n: any) =>
                  `tx: ${n.id} | ${n.risk_level} (${(n.fraud_probability * 100).toFixed(1)}%)`
                }
                linkColor={() => "rgba(156,163,175,0.45)"}
                onNodeClick={(n: any) => {
                  setTxInput(String(n.id));
                  inspectTx(Number(n.id));
                }}
              />
            )}
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Model Benchmark Comparison (Test Split: Time Steps 42–49)</h2>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>PR-AUC</th>
              <th>ROC-AUC</th>
              <th>F1 Score</th>
              <th>Recall @ 1% FPR</th>
            </tr>
          </thead>
          <tbody>
            {[
              { label: "Baseline XGBoost (Tabular)", data: metrics?.baseline_xgb?.test },
              { label: "GraphSAGE GNN (PyTorch Geometric)", data: metrics?.graphsage_gnn?.test },
              { label: "Hybrid XGBoost + GNN Embeddings", data: metrics?.hybrid_xgb?.test },
            ].map((row) => (
              <tr key={row.label}>
                <td>{row.label}</td>
                <td>{row.data ? row.data.pr_auc.toFixed(4) : "—"}</td>
                <td>{row.data ? row.data.roc_auc.toFixed(4) : "—"}</td>
                <td>{row.data ? row.data.f1.toFixed(4) : "—"}</td>
                <td>{row.data ? row.data.recall_at_1pct_fpr.toFixed(4) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
