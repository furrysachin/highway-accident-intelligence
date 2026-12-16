"use client";

import { useState } from "react";
import { Search, MapPin, AlertTriangle } from "lucide-react";

const API_URL = (process.env.NEXT_PUBLIC_API_URL || "https://highway-accident-intelligence-api.onrender.com").replace(/\/$/, "");

type Result = {
  searched_location: string;
  matched_location: string;
  accidents: number;
  year: number;
  geographic_level: string;
  data_source: string;
  note: string;
};

export default function AccidentLookup() {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function search() {
    if (query.trim().length < 3) {
      setError("Enter at least 3 characters (city, district, state or place).");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/map/accidents?q=${encodeURIComponent(query.trim())}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not load accident statistics.");
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Accident lookup failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="section shell" id="accident-lookup">
      <div className="section-heading">
        <div><div className="eyebrow dark">INDIA-WIDE ACCIDENT DATA</div><h2>Search a place, <em>see its record.</em></h2></div>
        <p>Search anywhere in India. Official city totals are shown for 50 million-plus cities; other locations fall back to their matched State/UT total.</p>
      </div>
      <div className="route-panel" style={{ padding: 24 }}>
        <div className="route-input" style={{ maxWidth: 720 }}>
          <input value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === "Enter" && search()} placeholder="Search any Indian place — e.g. Pune, Jaipur, Assam, Delhi" aria-label="Search Indian place for accident statistics" />
          <button type="button" onClick={search} disabled={loading} aria-label="Search accident statistics"><Search size={17}/></button>
        </div>
        {error && <div className="route-message"><AlertTriangle size={15}/> {error}</div>}
        {loading && <div className="route-message">Finding location and loading official accident data…</div>}
        {result && <div className="route-summary" style={{ marginTop: 20 }}>
          <div><small>OFFICIAL ACCIDENT TOTAL · {result.year}</small><b>{result.accidents.toLocaleString("en-IN")}</b></div>
          <div><small>{result.geographic_level === "million_plus_city" ? "OFFICIAL CITY" : "MATCHED STATE / UT"}</small><b>{result.matched_location}</b></div>
          <span><MapPin size={14}/> {result.searched_location}</span>
        </div>}
        {result && <div className="map-note" style={{ marginTop: 16 }}><AlertTriangle size={16}/><p><b>Geographic coverage:</b> {result.note} Source: {result.data_source}. This is not a live or incident-by-incident count.</p></div>}
      </div>
    </section>
  );
}
