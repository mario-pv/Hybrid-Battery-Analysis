import React, { useState, useEffect, useRef } from 'react';

export default function App() {
  const [sessions, setSessions] = useState([]);
  const [currentSession, setCurrentSession] = useState('');
  const [telemetry, setTelemetry] = useState(null);
  const [diagnosis, setDiagnosis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    fetchSessions();
  }, []);

  const fetchSessions = async () => {
    try {
      const res = await fetch('/api/sessions');
      const data = await res.json();
      setSessions(data);
      if (data.length > 0 && !currentSession) {
        loadSession(data[0].session_id);
      }
    } catch (err) {
      console.error('Failed to load sessions:', err);
    }
  };

  const loadSession = async (sessionId) => {
    if (!sessionId) return;
    setCurrentSession(sessionId);
    setLoading(true);
    try {
      const [telRes, diagRes] = await Promise.all([
        fetch(`/api/telemetry/${sessionId}?max_points=350`),
        fetch(`/api/diagnose/${sessionId}`, { method: 'POST' }),
      ]);
      const telData = await telRes.json();
      const diagData = await diagRes.json();
      setTelemetry(telData);
      setDiagnosis(diagData);
    } catch (err) {
      console.error('Error loading session data:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleSimulate = async (scenario) => {
    setLoading(true);
    try {
      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario: scenario, duration_minutes: 20 }),
      });
      const result = await res.json();
      await fetchSessions();
      loadSession(result.session_id);
    } catch (err) {
      console.error('Simulation failed:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);

    setUploading(true);
    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const result = await res.json();
      await fetchSessions();
      loadSession(result.session_id);
    } catch (err) {
      alert('Error uploading FORScan CSV: ' + err.message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const isCritical =
    diagnosis?.diagnosis_label?.includes('Failure') ||
    diagnosis?.diagnosis_label?.includes('Degradation');
  const isWarning =
    diagnosis?.diagnosis_label?.includes('12V') ||
    diagnosis?.diagnosis_label?.includes('Cold');

  return (
    <div className="max-w-7xl mx-auto px-4 py-6">
      {/* Header */}
      <header className="flex flex-col md:flex-row md:items-center md:justify-between border-b border-slate-800 pb-5 mb-6">
        <div>
          <div className="flex items-center space-x-3">
            <span className="text-3xl">⚡</span>
            <h1 className="text-2xl font-bold tracking-tight text-white">
              Hybrid Battery Fault Isolator
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              React + FastAPI
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            2022 Ford Escape SE Hybrid | Separating cold-weather 12V brownouts from High-Voltage cell degradation.
          </p>
        </div>

        {/* Action Buttons */}
        <div className="flex flex-wrap gap-2 mt-4 md:mt-0">
          <button
            onClick={() => handleSimulate('cold_morning')}
            disabled={loading}
            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 text-white transition"
          >
            ❄️ 20°F Cold Morning (-6°C)
          </button>
          <button
            onClick={() => handleSimulate('cell_failure')}
            disabled={loading}
            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-rose-600 hover:bg-rose-500 text-white transition"
          >
            ⚠️ HV Cell Failure
          </button>
          <button
            onClick={() => handleSimulate('healthy_warm')}
            disabled={loading}
            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 text-white transition"
          >
            ✅ Healthy Warm Drive
          </button>
          <label className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-700 hover:bg-slate-600 text-slate-200 transition cursor-pointer">
            📁 {uploading ? 'Uploading...' : 'Upload CSV'}
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileUpload}
              accept=".csv,.txt"
              className="hidden"
            />
          </label>
        </div>
      </header>

      {/* Session Selector */}
      <div className="flex items-center justify-between bg-slate-800/60 p-3 rounded-lg border border-slate-700/50 mb-6">
        <div className="flex items-center space-x-3">
          <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold">Active Session:</span>
          <select
            value={currentSession}
            onChange={(e) => loadSession(e.target.value)}
            className="bg-slate-900 border border-slate-700 text-slate-200 rounded px-3 py-1 text-sm focus:outline-none focus:border-blue-500 font-mono"
          >
            {sessions.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_id} ({s.duration_seconds ? `${Math.round(s.duration_seconds / 60)}m` : 'log'})
              </option>
            ))}
          </select>
        </div>
        {loading && <span className="text-xs text-blue-400 animate-pulse font-medium">Processing Diagnostic Engine...</span>}
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-6">
        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl">
          <div className="text-xs text-slate-400 mb-1">Min 12V Startup Voltage</div>
          <div className={`text-xl font-bold font-mono ${telemetry?.metadata?.min_12v_v < 11.5 ? 'text-amber-400' : 'text-emerald-400'}`}>
            {telemetry?.metadata?.min_12v_v ? `${telemetry.metadata.min_12v_v.toFixed(2)} V` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">Floor: 11.5 V</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl">
          <div className="text-xs text-slate-400 mb-1">Peak Cell Spread (ΔV)</div>
          <div className={`text-xl font-bold font-mono ${telemetry?.metadata?.max_cell_delta_mv >= 60 ? 'text-rose-400' : 'text-emerald-400'}`}>
            {telemetry?.metadata?.max_cell_delta_mv ? `${telemetry.metadata.max_cell_delta_mv.toFixed(1)} mV` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">DTC Limit: 60 mV</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl">
          <div className="text-xs text-slate-400 mb-1">Battery Pack Temp</div>
          <div className="text-xl font-bold font-mono text-slate-200">
            {telemetry?.metadata ? `${telemetry.metadata.start_pack_temp_c}°C → ${telemetry.metadata.end_pack_temp_c}°C` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">Ambient: {telemetry?.metadata?.mean_ambient_temp_c}°C</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl">
          <div className="text-xs text-slate-400 mb-1">Peak Pack Resistance</div>
          <div className="text-xl font-bold font-mono text-purple-400">
            {telemetry?.metadata?.max_internal_resistance_mohm ? `${Math.round(telemetry.metadata.max_internal_resistance_mohm)} mΩ` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">Warm Base: ~115 mΩ</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl col-span-2 md:col-span-1">
          <div className="text-xs text-slate-400 mb-1">Model Confidence</div>
          <div className="text-xl font-bold font-mono text-cyan-400">
            {diagnosis?.confidence_pct ? `${diagnosis.confidence_pct}%` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1 truncate">{diagnosis?.diagnosis_label || 'Evaluating...'}</div>
        </div>
      </div>

      {/* Executive Diagnosis Banner */}
      {diagnosis && (
        <div
          className={`rounded-xl border p-5 mb-6 transition ${
            isCritical
              ? 'bg-rose-950/40 border-rose-800/60'
              : isWarning
              ? 'bg-amber-950/40 border-amber-800/60'
              : 'bg-emerald-950/40 border-emerald-800/60'
          }`}
        >
          <div className="flex flex-col md:flex-row md:items-center justify-between pb-3 border-b border-slate-800/60 mb-3">
            <div className="flex items-center space-x-3">
              <span
                className={`px-2.5 py-1 rounded-md text-xs font-bold uppercase tracking-wider ${
                  isCritical ? 'bg-rose-600 text-white' : isWarning ? 'bg-amber-500 text-slate-900' : 'bg-emerald-600 text-white'
                }`}
              >
                {diagnosis.confidence_pct}% PROBABLE
              </span>
              <h2 className="text-lg md:text-xl font-bold text-slate-100">{diagnosis.diagnosis_label}</h2>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-2">
            <div className="bg-slate-900/60 rounded-lg p-3 border border-slate-800/60">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">12V System (BCM):</div>
              <p className="text-sm text-slate-300 leading-relaxed">{diagnosis.v_12v_system?.details}</p>
            </div>
            <div className="bg-slate-900/60 rounded-lg p-3 border border-slate-800/60">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">High-Voltage Pack (BECM):</div>
              <p className="text-sm text-slate-300 leading-relaxed">{diagnosis.hv_battery_pack?.details}</p>
            </div>
          </div>
        </div>
      )}

      {/* Probability & SHAP Attribution Breakdown */}
      {diagnosis && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
          <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">🧠 Root-Cause Probability Distribution</h3>
            <div className="space-y-3">
              {Object.entries(diagnosis.probability_breakdown || {}).map(([key, prob]) => (
                <div key={key}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-300">{key}</span>
                    <span className="font-mono font-semibold text-slate-200">{prob.toFixed(1)}%</span>
                  </div>
                  <div className="w-full bg-slate-700/60 rounded-full h-2">
                    <div
                      className={`h-2 rounded-full ${
                        key.includes('Failure') ? 'bg-rose-500' : key.includes('12V') ? 'bg-blue-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, prob))}%` }}
                    ></div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">🔍 Key Physical Drivers (SHAP Attribution)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-700">
                    <th className="pb-2 font-medium">Feature</th>
                    <th className="pb-2 font-medium">Observed Value</th>
                    <th className="pb-2 font-medium">Impact</th>
                    <th className="pb-2 font-medium">Direction</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-700/50">
                  {(diagnosis.shap_attribution || []).slice(0, 5).map((item, idx) => (
                    <tr key={idx}>
                      <td className="py-2 font-mono text-slate-300">{item.feature}</td>
                      <td className="py-2 font-mono text-slate-200">{item.value}</td>
                      <td className="py-2 font-mono font-bold text-slate-200">{item.impact > 0 ? `+${item.impact}` : item.impact}</td>
                      <td className="py-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                            item.direction === 'supports' ? 'bg-emerald-500/20 text-emerald-400' : 'bg-rose-500/20 text-rose-400'
                          }`}
                        >
                          {item.direction}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Footer */}
      <footer className="text-center text-xs text-slate-500 py-6 border-t border-slate-800">
        Open HEV Diagnostics | Ford Recall 23S33 & BECM Calibrated | Running on FastAPI
      </footer>
    </div>
  );
}
