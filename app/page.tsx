"use client";

import { useEffect, useMemo, useState } from "react";
import RouteMap from "./components/RouteMap";
import AccidentLookup from "./components/AccidentLookup";
import { Activity, AlertTriangle, ArrowUpRight, BarChart3, BrainCircuit, CheckCircle2, Clock3, Database, Gauge, Loader2, MapPin, ShieldAlert, Sparkles } from "lucide-react";

type Metadata = {
  best_model: string;
  labels: string[];
  metrics: Array<Record<string, number | string>>;
  train_rows: number;
  test_rows: number;
  feature_columns: string[];
  confusion_matrix: number[][];
};
type Prediction = {
  predicted_severity_class: string;
  interpretation: string;
  class_probabilities?: Record<string, number>;
};

const API_URL = (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/$/, "");
const pretty = (value: string) => value.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());

export default function Home() {
  const [meta, setMeta] = useState<Metadata | null>(null);
  const [health, setHealth] = useState<{ status: string; model_ready: boolean } | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!API_URL) {
      setError("Backend URL is not configured. Add NEXT_PUBLIC_API_URL in Vercel project settings after deploying the Render API.");
      setLoading(false);
      return;
    }
    // Load metadata independently: a blocked health probe must not prevent the UI from loading.
    fetch(`${API_URL}/health`)
      .then((r) => { if (!r.ok) throw new Error("API health check failed"); return r.json(); })
      .then(setHealth)
      .catch(() => setHealth(null));

    fetch(`${API_URL}/metadata`)
      .then((r) => { if (!r.ok) throw new Error("Model metadata is not ready. Check the Render deployment logs."); return r.json(); })
      .then((m) => {
        setMeta(m);
        const initial: Record<string, string> = {};
        (m.feature_columns || []).forEach((column: string) => { initial[column] = column === "Accident_Location_A_Chainage_km" ? "100" : ""; });
        setValues(initial);
      })
      .catch((e) => setError(e.message || "Could not connect to the ML API."))
      .finally(() => setLoading(false));
  }, []);

  const sortedMetrics = useMemo(() => meta?.metrics || [], [meta]);

  async function runPrediction(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!API_URL || !meta) return;
    setPredicting(true); setPrediction(null); setError("");
    const features: Record<string, string | number | null> = {};
    meta.feature_columns.forEach((column) => {
      const raw = values[column] ?? "";
      features[column] = column === "Accident_Location_A_Chainage_km" ? (raw.trim() === "" ? null : Number(raw)) : (raw.trim() || null);
    });
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ features }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction request failed.");
      setPrediction(data);
    } catch (e) { setError(e instanceof Error ? e.message : "Prediction failed."); }
    finally { setPredicting(false); }
  }

  return (
    <main>
      <nav className="nav shell">
        <a className="brand" href="#"><span className="brand-mark"><Activity size={21}/></span><span>Roadwise<span className="brand-dot">.</span></span></a>
        <div className="nav-links"><a href="#insights">Insights</a><a href="#models">Model performance</a><a href="#map">Road map</a></div>
        <a className="source-link" href="https://zenodo.org/records/16946653" target="_blank" rel="noreferrer">Dataset source <ArrowUpRight size={14}/></a>
      </nav>

      <section className="hero shell">
        <div className="hero-copy">
          <div className="eyebrow"><span className="pulse"/> DATA-DRIVEN ROAD SAFETY RESEARCH</div>
          <h1>Understand the road.<br/><em>Learn from every incident.</em></h1>
          <p className="hero-sub">An interactive intelligence dashboard for exploring Indian highway accident records and comparing machine-learning severity classifiers.</p>
          <div className="hero-actions"><a className="btn-primary" href="#insights">Explore insights <ArrowUpRight size={16}/></a><a className="btn-quiet" href="#map">Explore real roads</a></div>
          <div className="hero-foot"><span><Database size={15}/> Zenodo open dataset</span><span><ShieldAlert size={15}/> Research use only</span></div>
        </div>
        <div className="hero-visual" aria-label="Road analytics illustration">
          <div className="visual-grid"/>
          <div className="orbit orbit-one"/><div className="orbit orbit-two"/>
          <div className="road"><div className="road-line"/></div>
          <div className="pin pin-a"><MapPin size={18}/></div><div className="pin pin-b"><MapPin size={18}/></div><div className="pin pin-c"><MapPin size={18}/></div>
          <div className="visual-card"><span className="visual-card-icon"><Gauge size={17}/></span><div><b>ML insights</b><small>Patterns · Classification · Evaluation</small></div><span className="live-dot"/></div>
          <div className="visual-label">INDIAN HIGHWAY NETWORK <span>● LIVE MODEL STATUS BELOW</span></div>
        </div>
      </section>

      <section className="status-strip shell">
        <div className="status-left"><span className={health?.model_ready ? "status-dot good" : "status-dot"}/><span>{loading ? "Connecting to model service…" : meta ? (health?.model_ready ? "ML API connected · Model ready" : "ML API reachable · Metadata loaded") : "Model service not connected"}</span></div>
        <span className="status-note">{API_URL ? "Render API" : "Backend URL pending configuration"}</span>
      </section>

      <section className="section shell" id="insights">
        <div className="section-heading"><div><div className="eyebrow dark">THE DATASET</div><h2>Accident intelligence, <em>in context.</em></h2></div><p>Explore the underlying dataset and understand how recorded incidents vary across locations, time and conditions.</p></div>
        <div className="stats-grid">
          <article className="stat-card"><span className="stat-icon"><Database size={19}/></span><strong>8,116</strong><b>Accident records</b><small>Published open dataset</small></article>
          <article className="stat-card"><span className="stat-icon"><MapPin size={19}/></span><strong>4</strong><b>Highway stretches</b><small>Selected Indian projects</small></article>
          <article className="stat-card"><span className="stat-icon"><BrainCircuit size={19}/></span><strong>3</strong><b>Classifiers compared</b><small>Baseline · Logistic · Forest</small></article>
          <article className="stat-card"><span className="stat-icon"><Clock3 size={19}/></span><strong>{meta ? meta.train_rows.toLocaleString() : "—"}</strong><b>Training samples</b><small>{meta ? `${meta.test_rows.toLocaleString()} held-out test rows` : "Available after API connects"}</small></article>
        </div>
      </section>

      <section className="section models-section" id="models"><div className="shell">
        <div className="section-heading"><div><div className="eyebrow dark">MODEL EVALUATION</div><h2>Compare the <em>classifiers.</em></h2></div><p>Metrics are generated from a stratified holdout evaluation. Macro-F1 helps account for class imbalance.</p></div>
        {loading ? <div className="loading-panel"><Loader2 className="spin"/> Loading evaluation metrics…</div> : meta ? <>
          <div className="model-highlight"><div className="winner-icon"><Sparkles size={20}/></div><div><small>TOP MODEL BY MACRO-F1</small><b>{meta.best_model}</b></div><span className="winner-tag"><CheckCircle2 size={14}/> Evaluated</span></div>
          <div className="table-wrap"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Balanced accuracy</th><th>Macro-F1</th><th>Weighted-F1</th></tr></thead><tbody>{sortedMetrics.map((row, i) => <tr key={String(row.model)}><td><span className="model-name">{i === 0 ? <BrainCircuit size={16}/> : <BarChart3 size={16}/>} {row.model}</span></td><td>{Number(row.accuracy).toFixed(3)}</td><td>{Number(row.balanced_accuracy).toFixed(3)}</td><td><b>{Number(row.macro_f1).toFixed(3)}</b></td><td>{Number(row.weighted_f1).toFixed(3)}</td></tr>)}</tbody></table></div>
          <p className="table-caption">Metrics above are read live from the trained backend model artifact. They are not hard-coded demo values.</p>
        </> : <div className="empty-panel"><AlertTriangle size={20}/><div><b>Evaluation is not available yet</b><span>{error || "Deploy the backend service to load model evaluation metrics."}</span></div></div>}
      </div></section>

      <AccidentLookup />
      <RouteMap />

      <section className="disclaimer shell"><ShieldAlert size={20}/><div><b>Data coverage and accuracy</b><p>The map uses real OpenStreetMap roads and a public driving-route service. The accident dataset contains historical records with highway location codes and chainage, but does not provide verified GPS coordinates for each incident. Accident pins are intentionally not fabricated. The map is for exploration, not an emergency-response or operational road-safety system.</p></div></section>
      {error && <div className="error-toast shell"><AlertTriangle size={16}/>{error}</div>}
      <footer className="footer shell"><a className="brand" href="#"><span className="brand-mark"><Activity size={19}/></span><span>Roadwise<span className="brand-dot">.</span></span></a><span>Built for data exploration and ML research · Dataset attribution: Zenodo 16946653</span><a href="https://github.com/furrysachin/highway-accident-intelligence" target="_blank" rel="noreferrer">View source <ArrowUpRight size={13}/></a></footer>
    </main>
  );
}
