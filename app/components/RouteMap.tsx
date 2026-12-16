"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowLeftRight, LocateFixed, MapPin, Route, Search } from "lucide-react";

type Place = { name: string; lat: number; lon: number; type?: string };
type RouteStep = { instruction: string; road: string; distance_m: number; duration_min: number; type: string; modifier: string };
type Blackspot = { name: string; area: string; road: string; lat: number; lon: number; accidents: number; fatalities: number; distance_from_route_km: number };
type RouteInfo = { distance_km: number; duration_min: number; source: string };

declare global {
  interface Window { L: any }
}

const API_URL = (process.env.NEXT_PUBLIC_API_URL || "https://highway-accident-intelligence-api.onrender.com").replace(/\/$/, "");
function simplifyRouteSteps(steps: RouteStep[]): RouteStep[] {
  const result: RouteStep[] = [];
  for (const step of steps) {
    const previous = result[result.length - 1];
    const sameRoad = previous && previous.road.trim().toLowerCase() === step.road.trim().toLowerCase();
    const lowValueContinuation = step.type === "continue" || step.type === "new name";
    if (sameRoad && lowValueContinuation) {
      previous.distance_m += step.distance_m;
      previous.duration_min += step.duration_min;
      continue;
    }
    result.push({ ...step });
  }
  return result;
}


export default function RouteMap() {
  const mapElement = useRef<HTMLDivElement>(null);
  const map = useRef<any>(null);
  const routeLayer = useRef<any>(null);
  const startMarker = useRef<any>(null);
  const endMarker = useRef<any>(null);
  const blackspotLayer = useRef<any>(null);
  const [mapReady, setMapReady] = useState(false);
  const [fromText, setFromText] = useState("");
  const [toText, setToText] = useState("");
  const [fromPlaces, setFromPlaces] = useState<Place[]>([]);
  const [toPlaces, setToPlaces] = useState<Place[]>([]);
  const [fromPlace, setFromPlace] = useState<Place | null>(null);
  const [toPlace, setToPlace] = useState<Place | null>(null);
  const [activeSearch, setActiveSearch] = useState<"from" | "to" | null>(null);
  const [searching, setSearching] = useState(false);
  const [routing, setRouting] = useState(false);
  const [message, setMessage] = useState("");
  const [routeInfo, setRouteInfo] = useState<RouteInfo | null>(null);
  const [steps, setSteps] = useState<RouteStep[]>([]);
  const [blackspots, setBlackspots] = useState<Blackspot[]>([]);
  const displaySteps = simplifyRouteSteps(steps);
  const blackspotRoads = Array.from(blackspots.reduce((groups, spot) => {
    const key = spot.road || "Road not identified";
    const current = groups.get(key) || { road: key, locations: 0, accidents: 0, fatalities: 0 };
    current.locations += 1;
    current.accidents += spot.accidents;
    current.fatalities += spot.fatalities;
    groups.set(key, current);
    return groups;
  }, new Map<string, { road: string; locations: number; accidents: number; fatalities: number }>()).values());


  useEffect(() => {
    if (!mapElement.current) return;
    const cssId = "roadwise-leaflet-css";
    if (!document.getElementById(cssId)) {
      const link = document.createElement("link");
      link.id = cssId;
      link.rel = "stylesheet";
      link.href = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
      document.head.appendChild(link);
    }
    const existing = document.getElementById("roadwise-leaflet-js") as HTMLScriptElement | null;
    const initialize = () => {
      if (!mapElement.current || map.current || !window.L) return;
      const L = window.L;
      map.current = L.map(mapElement.current, { scrollWheelZoom: true }).setView([22.8, 79.0], 5);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      }).addTo(map.current);
      setMapReady(true);
    };
    if (window.L) initialize();
    else if (existing) existing.addEventListener("load", initialize, { once: true });
    else {
      const script = document.createElement("script");
      script.id = "roadwise-leaflet-js";
      script.src = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";
      script.async = true;
      script.onload = initialize;
      script.onerror = () => setMessage("Map library could not load. Please refresh the page.");
      document.body.appendChild(script);
    }
    return () => {
      if (map.current) {
        map.current.remove();
        map.current = null;
      }
    };
  }, []);

  async function searchPlaces(which: "from" | "to") {
    const query = (which === "from" ? fromText : toText).trim();
    if (query.length < 3) {
      setMessage("Please type at least 3 characters to search a location.");
      return;
    }
    setSearching(true);
    setMessage("");
    setActiveSearch(which);
    try {
      const response = await fetch(`${API_URL}/map/search?q=${encodeURIComponent(query)}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Location search failed.");
      if (which === "from") setFromPlaces(data);
      else setToPlaces(data);
      if (!data.length) setMessage("No matching places found. Try a nearby town, city or landmark.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Location search failed.");
    } finally {
      setSearching(false);
    }
  }

  useEffect(() => {
    if (!activeSearch) return;
    const query = (activeSearch === "from" ? fromText : toText).trim();
    if (query.length < 3) {
      if (activeSearch === "from") setFromPlaces([]);
      else setToPlaces([]);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setSearching(true);
      setMessage("");
      try {
        const response = await fetch(`${API_URL}/map/search?q=${encodeURIComponent(query)}`, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Location search failed.");
        if (activeSearch === "from") setFromPlaces(data);
        else setToPlaces(data);
      } catch (error) {
        if (!controller.signal.aborted) setMessage(error instanceof Error ? error.message : "Location search failed.");
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    }, 450);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [fromText, toText, activeSearch]);

  function clearRouteDisplay() {
    if (map.current && routeLayer.current) map.current.removeLayer(routeLayer.current);
    if (map.current && startMarker.current) map.current.removeLayer(startMarker.current);
    if (map.current && endMarker.current) map.current.removeLayer(endMarker.current);
    if (map.current && blackspotLayer.current) map.current.removeLayer(blackspotLayer.current);
    routeLayer.current = null;
    startMarker.current = null;
    endMarker.current = null;
    blackspotLayer.current = null;
    setRouteInfo(null);
    setSteps([]);
    setBlackspots([]);
  }

  function choosePlace(which: "from" | "to", place: Place) {
    clearRouteDisplay();
    if (which === "from") {
      setFromPlace(place);
      setFromText(place.name.split(",").slice(0, 3).join(","));
      setFromPlaces([]);
    } else {
      setToPlace(place);
      setToText(place.name.split(",").slice(0, 3).join(","));
      setToPlaces([]);
    }
    setActiveSearch(null);
    setMessage("");
  }

  async function showRoute() {
    if (!fromPlace || !toPlace) {
      setMessage("Search any place and select a starting point and destination.");
      return;
    }
    if (!map.current || !mapReady) {
      setMessage("Map is still loading. Please try again in a moment.");
      return;
    }
    setRouting(true);
    setMessage("");
    clearRouteDisplay();
    try {
      const params = new URLSearchParams({
        start_lat: String(fromPlace.lat), start_lon: String(fromPlace.lon),
        end_lat: String(toPlace.lat), end_lon: String(toPlace.lon),
      });
      const response = await fetch(`${API_URL}/map/route?${params.toString()}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not find a driving route.");
      const L = window.L;
      if (routeLayer.current) map.current.removeLayer(routeLayer.current);
      if (startMarker.current) map.current.removeLayer(startMarker.current);
      if (endMarker.current) map.current.removeLayer(endMarker.current);
      if (blackspotLayer.current) map.current.removeLayer(blackspotLayer.current);
      routeLayer.current = L.geoJSON(data.geometry, {
        style: { color: "#087f73", weight: 6, opacity: 0.88, lineCap: "round", lineJoin: "round" },
      }).addTo(map.current);
      const startPopup = document.createElement("div");
      startPopup.textContent = `Start: ${fromPlace.name}`;
      const endPopup = document.createElement("div");
      endPopup.textContent = `Destination: ${toPlace.name}`;
      startMarker.current = L.circleMarker([fromPlace.lat, fromPlace.lon], {
        radius: 9, color: "#ffffff", weight: 3, fillColor: "#15966f", fillOpacity: 1,
      }).bindPopup(startPopup).addTo(map.current);
      endMarker.current = L.circleMarker([toPlace.lat, toPlace.lon], {
        radius: 9, color: "#ffffff", weight: 3, fillColor: "#e18a45", fillOpacity: 1,
      }).bindPopup(endPopup).addTo(map.current);
      blackspotLayer.current = L.layerGroup().addTo(map.current);
      const mappedBlackspots: Blackspot[] = data.blackspots || [];
      mappedBlackspots.forEach((spot) => {
        const popup = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = spot.name;
        const detail = document.createElement("div");
        detail.textContent = `${spot.area} · ${spot.road}`;
        const count = document.createElement("div");
        count.textContent = `2021–2023: ${spot.accidents} reported accidents, ${spot.fatalities} fatalities`;
        popup.append(title, detail, count);
        L.circleMarker([spot.lat, spot.lon], {
          radius: 8, color: "#ffffff", weight: 2, fillColor: "#d33b36", fillOpacity: 0.95,
        }).bindPopup(popup).addTo(blackspotLayer.current);
      });
      const visibleBounds = routeLayer.current.getBounds();
      mappedBlackspots.forEach((spot) => visibleBounds.extend([spot.lat, spot.lon]));
      map.current.fitBounds(visibleBounds, { padding: [35, 35] });
      setRouteInfo({ distance_km: data.distance_km, duration_min: data.duration_min, source: data.source });
      setSteps(data.steps || []);
      setBlackspots(mappedBlackspots);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Route lookup failed.");
    } finally {
      setRouting(false);
    }
  }

  function swapLocations() {
    setFromText(toText); setToText(fromText);
    setFromPlace(toPlace); setToPlace(fromPlace);
    setFromPlaces([]); setToPlaces([]);
    clearRouteDisplay();
  }

  return (
    <section className="section shell route-section" id="map">
      <div className="section-heading">
        <div><div className="eyebrow dark">REAL-WORLD ROAD MAP</div><h2>Find your route, <em>see the roads.</em></h2></div>
        <p>Search real places, view mapped roads and get a driving route between your selected locations.</p>
      </div>
      <div className="route-panel">
        <div className="route-controls">
          <div className="route-search-row">
            <div className="route-input-wrap">
              <label htmlFor="route-from"><span className="route-point start"/>From</label>
              <div className="route-input"><input id="route-from" value={fromText} onFocus={() => setActiveSearch("from")} onChange={(e) => { setFromText(e.target.value); setFromPlace(null); setActiveSearch("from"); clearRouteDisplay(); }} onKeyDown={(e) => e.key === "Enter" && searchPlaces("from")} placeholder="Search any city, town, village or landmark"/><button type="button" aria-label="Search starting location" onClick={() => searchPlaces("from")}><Search size={17}/></button></div>
              {activeSearch === "from" && fromPlaces.length > 0 && <div className="place-results">{fromPlaces.map((place, i) => <button type="button" key={`${place.lat}-${place.lon}-${i}`} onClick={() => choosePlace("from", place)}><MapPin size={15}/><span>{place.name}</span></button>)}</div>}
            </div>
            <button className="swap-route" type="button" onClick={swapLocations} aria-label="Swap start and destination"><ArrowLeftRight size={17}/></button>
            <div className="route-input-wrap">
              <label htmlFor="route-to"><span className="route-point end"/>To</label>
              <div className="route-input"><input id="route-to" value={toText} onFocus={() => setActiveSearch("to")} onChange={(e) => { setToText(e.target.value); setToPlace(null); setActiveSearch("to"); clearRouteDisplay(); }} onKeyDown={(e) => e.key === "Enter" && searchPlaces("to")} placeholder="Search any destination"/><button type="button" aria-label="Search destination" onClick={() => searchPlaces("to")}><Search size={17}/></button></div>
              {activeSearch === "to" && toPlaces.length > 0 && <div className="place-results">{toPlaces.map((place, i) => <button type="button" key={`${place.lat}-${place.lon}-${i}`} onClick={() => choosePlace("to", place)}><MapPin size={15}/><span>{place.name}</span></button>)}</div>}
            </div>
          </div>
          <div className="route-actions"><button className="btn-primary" type="button" onClick={showRoute} disabled={routing || searching || !fromPlace || !toPlace}>{routing ? "Finding route…" : <><Route size={16}/> Show real road route</>}</button><span><LocateFixed size={14}/> Search places worldwide · OpenStreetMap road network</span></div>
          {!message && !routeInfo && <div className="route-message">Search and select both the starting point and destination first.</div>}{message && <div className="route-message">{message}</div>}
          {routeInfo && <div className="route-summary"><div><small>ROAD DISTANCE</small><b>{routeInfo.distance_km} km</b></div><div><small>ESTIMATED DRIVE</small><b>{routeInfo.duration_min >= 60 ? `${Math.floor(routeInfo.duration_min / 60)}h ${routeInfo.duration_min % 60}m` : `${routeInfo.duration_min} min`}</b></div><span>Route data: {routeInfo.source}</span></div>}
          {routeInfo && <div className="route-legend"><span><i className="legend-route"/> Driving route</span><span><i className="legend-blackspot"/> Official accident blackspot</span><span><i className="legend-start"/> Start / destination</span></div>}
          {routeInfo && <div className="route-details-grid">
            <div className="route-directions"><h3>Turn-by-turn directions</h3>{displaySteps.length ? <ol>{displaySteps.map((step, index) => <li key={index}><b>{step.instruction}</b><small>{step.road} · {step.distance_m >= 1000 ? `${(step.distance_m / 1000).toFixed(1)} km` : `${step.distance_m} m`}</small></li>)}</ol> : <p>Detailed directions are not available for this route.</p>}</div>
            <div className="route-blackspots"><h3>Verified accident blackspots near this route</h3><p className="blackspot-result-count">{blackspots.length > 0 ? `${blackspots.length} matching locations found` : "No matching locations found in the available report"}</p>{blackspots.length ? <><p>Road-wise figures below are totals reported at the listed Maharashtra blackspot locations within 5 km of this route (2021–2023), not a count of every crash on the road.</p><ul>{blackspotRoads.map((road) => <li key={road.road}><b>{road.road}</b><small>{road.locations} listed blackspot location(s)</small><small>{road.accidents} reported accidents · {road.fatalities} fatalities at these locations</small></li>)}</ul><ul>{blackspots.map((spot) => <li key={spot.name}><b>{spot.name}</b><small>{spot.area} · {spot.distance_from_route_km} km from route · {spot.road}</small><small>{spot.accidents} accidents · {spot.fatalities} fatalities (2021–2023)</small></li>)}</ul></> : <p>No matching location from the available Maharashtra Highway Traffic Police 2021–2023 blackspot report was found within 5 km. Accident counts for other states and roads are not available in this report; this must not be read as zero accidents.</p>}</div>
          </div>}
        </div>
        <div className="route-map-wrap"><div ref={mapElement} className="route-map" aria-label="Interactive road map"/></div>
      </div>
      <div className="map-note"><MapPin size={16}/><p><b>Accident marker data:</b> Red markers show officially published Maharashtra Highway Traffic Police blackspots for 2021–2023, only where verified coordinates fall within 5 km of the selected route. These are historical high-accident locations, not live crash alerts or a complete list of every accident. Source: <a href="https://cdnbbsr.s3waas.gov.in/s35dec707028b05bcbd3a1db5640f842c5/uploads/2025/01/202501241645153799.pdf" target="_blank" rel="noreferrer">Maharashtra Black Spot Report 2021–2023</a>.</p></div>
      <p className="map-attribution">Map © OpenStreetMap contributors · Place search: Nominatim · Driving route: OSRM</p>
    </section>
  );
}
