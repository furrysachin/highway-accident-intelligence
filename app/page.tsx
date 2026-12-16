"use client";

import { useEffect, useMemo, useState } from "react";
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
        <div className="nav-links"><a href="#insights">Insights</a><a href="#models">Model performance</a><a href="#predict">Try prediction</a></div>
        <a className="source-link" href="https://zenodo.org/records/16946653" target="_blank" rel="noreferrer">Dataset source <ArrowUpRight size={14}/></a>
      </nav>

      <section className="hero shell">
        <div className="hero-copy">
          <div className="eyebrow"><span className="pulse"/> DATA-DRIVEN ROAD SAFETY RESEARCH</div>
          <h1>Understand the road.<br/><em>Learn from every incident.</em></h1>
          <p className="hero-sub">An interactive intelligence dashboard for exploring Indian highway accident records and comparing machine-learning severity classifiers.</p>
          <div className="hero-actions"><a className="btn-primary" href="#insights">Explore insights <ArrowUpRight size={16}/></a><a className="btn-quiet" href="#predict">Try the ML model</a></div>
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

      <section className="section shell predict-section" id="predict">
        <div className="section-heading"><div><div className="eyebrow dark">INTERACTIVE MACHINE LEARNING</div><h2>Explore a severity <em>estimate.</em></h2></div><p>Enter a record's feature values to see the model's predicted source severity class.</p></div>
        <div className="predict-layout">
          <div className="predict-intro"><div className="predict-icon"><BrainCircuit size={25}/></div><h3>Model inference</h3><p>The trained pipeline applies the same preprocessing used during model development and returns a class estimate with probabilities.</p><div className="mini-feature"><CheckCircle2 size={16}/> Trained preprocessing pipeline</div><div className="mini-feature"><CheckCircle2 size={16}/> Unknown categories handled safely</div><div className="mini-feature"><CheckCircle2 size={16}/> Class probability output</div></div>
          <form className="predict-form" onSubmit={runPrediction}>
            <div className="form-top">
              <div><span className="form-kicker">MODEL INPUT</span><b>Accident record</b><small>Enter the information available in the source record. Leave unknown fields blank.</small></div>
              <span className="feature-count">{meta?.feature_columns.length ?? 0} features</span>
            </div>
            {meta ? (() => {
              const groups = [
                { title: "Time of incident", description: "When was the accident recorded?", icon: <Clock3 size={16}/>, fields: ["Day_of_Week", "Accident_Month", "Accident_Year", "Accident_Hour", "Accident_Minute"] },
                { title: "Road & location", description: "Where did the incident take place?", icon: <MapPin size={16}/>, fields: ["Accident_Location_A", "Accident_Location_A_Chainage_km", "Accident_Location_A_Chainage_km_RoadSide", "Road_Feature_E", "Road_Condition_F"] },
                { title: "Accident conditions", description: "What conditions and vehicles were involved?", icon: <ShieldAlert size={16}/>, fields: ["Causes_D", "Weather_Conditions_H", "Vehicle_Type_Involved_J_V1", "Vehicle_Type_Involved_J_V2"] }
              ];
              const used = new Set(groups.flatMap((group) => group.fields));
              const renderField = (column: string) => {
                const numeric = ["Accident_Location_A_Chainage_km", "Accident_Month", "Accident_Year", "Accident_Hour", "Accident_Minute"].includes(column);
                const placeholders: Record<string, string> = {
                  Day_of_Week: "e.g. Monday",
                  Accident_Location_A: "Enter recorded location",
                  Accident_Location_A_Chainage_km: "e.g. 120.5",
                  Accident_Location_A_Chainage_km_RoadSide: "Enter roadside code / value",
                  Causes_D: "Enter source category or code",
                  Road_Feature_E: "Enter source category or code",
                  Road_Condition_F: "Enter source category or code",
                  Weather_Conditions_H: "Enter source category or code",
                  Vehicle_Type_Involved_J_V1: "Enter vehicle category or code",
                  Vehicle_Type_Involved_J_V2: "Enter vehicle category or code",
                  Accident_Month: "1–12",
                  Accident_Year: "e.g. 2024",
                  Accident_Hour: "0–23",
                  Accident_Minute: "0–59"
                };
                return <label className="field-control" key={column}><span>{pretty(column)}</span><input type={numeric ? "number" : "text"} step={column === "Accident_Location_A_Chainage_km" ? "any" : "1"} min={column === "Accident_Month" ? 1 : column === "Accident_Hour" || column === "Accident_Minute" ? 0 : undefined} max={column === "Accident_Month" ? 12 : column === "Accident_Hour" ? 23 : column === "Accident_Minute" ? 59 : undefined} value={values[column] ?? ""} onChange={(e) => setValues((oldValues) => ({...oldValues, [column]: e.target.value}))} placeholder={placeholders[column] || "Enter source value"} /></label>;
              };
              return <div className="form-groups">{groups.map((group) => {
                const fields = group.fields.filter((field) => meta.feature_columns.includes(field));
                return fields.length ? <section className="input-group" key={group.title}><div className="input-group-heading"><span className="input-group-icon">{group.icon}</span><div><b>{group.title}</b><small>{group.description}</small></div></div><div className="field-grid">{fields.map(renderField)}</div></section> : null;
              })}{meta.feature_columns.filter((column) => !used.has(column)).length > 0 && <section className="input-group"><div className="input-group-heading"><span className="input-group-icon"><Database size={16}/></span><div><b>Additional model features</b><small>Other fields used by the trained model.</small></div></div><div className="field-grid">{meta.feature_columns.filter((column) => !used.has(column)).map(renderField)}</div></section>}</div>;
            })() : <div className="form-placeholder">{loading ? "Waiting for the backend model…" : "Prediction form appears after the ML API is connected."}</div>}
            <div className="form-actions"><button className="btn-secondary" type="button" onClick={() => { setValues(Object.fromEntries((meta?.feature_columns || []).map((column) => [column, ""]))); setPrediction(null); setError(""); }}>Clear fields</button><button className="btn-primary submit-btn" type="submit" disabled={!meta || predicting}>{predicting ? <><Loader2 className="spin"/> Estimating…</> : <>Estimate severity class <ArrowUpRight size={16}/></>}</button></div>
            {prediction && <div className="prediction-result"><div className="result-heading"><div><small>MODEL OUTPUT</small><h4>Estimated source severity class</h4></div><span className="result-chip">Class {prediction.predicted_severity_class}</span></div><strong>{prediction.predicted_severity_class}</strong><p>{prediction.interpretation}</p>{prediction.class_probabilities && <div className="prob-list">{Object.entries(prediction.class_probabilities).sort((a,b) => b[1]-a[1]).map(([label, probability]) => <div className="prob-row" key={label}><span>Class {label}</span><div><i style={{width: `${probability*100}%`}}/></div><b>{(probability*100).toFixed(1)}%</b></div>)}</div>}</div>}
          </form>
        </div>
      </section>

      <section className="disclaimer shell"><ShieldAlert size={20}/><div><b>Important scientific limitation</b><p>This dataset contains historical accident records, not continuous pre-crash traffic telemetry. The model estimates a recorded severity class from accident-record fields; it is not a real-time crash predictor, warning system, causal model or operational road-safety tool. Source code labels should not be interpreted as severity names without the official codebook.</p></div></section>
      {error && <div className="error-toast shell"><AlertTriangle size={16}/>{error}</div>}
      <footer className="footer shell"><a className="brand" href="#"><span className="brand-mark"><Activity size={19}/></span><span>Roadwise<span className="brand-dot">.</span></span></a><span>Built for data exploration and ML research · Dataset attribution: Zenodo 16946653</span><a href="https://github.com/furrysachin/highway-accident-intelligence" target="_blank" rel="noreferrer">View source <ArrowUpRight size={13}/></a></footer>
    </main>
  );
}
