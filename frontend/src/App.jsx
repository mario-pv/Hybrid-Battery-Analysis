import React, { useState, useEffect, useRef } from 'react';
import Chart from 'chart.js/auto';
import { formatMetric, processChartData, severityFor, startupVoltage } from './diagnosticView.js';
import { buildTelemetryConfig } from './telemetryChart.js';

function InfoTooltip({ text, size = 'sm', children }) {
  const parts = typeof text === 'string' ? text.split(' | ') : [];
  const sizeClass = size === 'md' ? 'w-5 h-5 text-xs' : 'w-4 h-4 text-[10px]';
  return (
    <div className="relative group inline-flex items-center">
      <span className={`cursor-help text-slate-500 hover:text-slate-300 transition-colors ${sizeClass} rounded-full border border-slate-600/70 flex items-center justify-center font-sans font-semibold select-none`}>
        i
      </span>
      <div className="pointer-events-none absolute right-0 top-6 z-50 hidden group-hover:block w-80 p-2.5 bg-slate-900/95 border border-slate-700 text-slate-200 text-xs rounded-lg shadow-2xl backdrop-blur-md leading-relaxed font-normal normal-case">
        {children ? (
          children
        ) : parts.length === 2 ? (
          <div>
            <div className="text-slate-200 font-medium">{parts[0]}</div>
            <div className="text-slate-400 mt-1 pt-1 border-t border-slate-800 text-[11px]">
              {parts[1]}
            </div>
          </div>
        ) : (
          text
        )}
      </div>
    </div>
  );
}

const DIAGNOSIS_COLORS = {
  "Normal Operating Condition (No issues detected)": "#10b981",
  "Weak 12V Battery Readings at startup": "#3b82f6",
  "Minor Imbalance Detected / Early Degradation": "#f59e0b",
  "Severe Imbalance Detected / Evident Degradation": "#ef4444",
};

function TelemetryChart(props) {
  const canvasRef = useRef(null);
  const chartInstanceRef = useRef(null);
  useEffect(() => {
    if (!canvasRef.current || !props.labels?.length) return undefined;
    chartInstanceRef.current?.destroy();
    chartInstanceRef.current = new Chart(canvasRef.current.getContext('2d'), buildTelemetryConfig(props));
    return () => chartInstanceRef.current?.destroy();
  }, [props.labels, props.data, props.threshold, props.warningThreshold, props.secondaryData, props.sparse]);
  return (
    <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4 shadow-md">
      <div className="flex justify-between items-center mb-2">
        <h3 className="text-sm font-semibold text-slate-200">{props.title}</h3>
        {props.unit && <span className="text-xs px-2 py-0.5 rounded bg-slate-700 text-slate-300 font-mono">{props.unit}</span>}
      </div>
      {props.description && <p className="text-xs text-slate-400 mb-2">{props.description}</p>}
      <div style={{ height: `${props.height || 230}px` }}><canvas ref={canvasRef} /></div>
    </div>
  );
}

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

  const chartPoints = processChartData(telemetry?.data);
  const timeLabels = chartPoints.map((d) => d.time);
  const v12Data = chartPoints.map((d) => d.v12);
  const deltaData = chartPoints.map((d) => d.cellDelta);
  const currentData = chartPoints.map((d) => d.packCurrent);
  const packTempData = chartPoints.map((d) => d.packTemp);
  const rIntData = chartPoints.map((d) => d.resistance);
  const startupMin = startupVoltage(diagnosis, telemetry?.metadata);

  // Colors come only from the deterministic HV rule status (never from the ML label).
  const hvSeverity = severityFor(diagnosis);
  const isCritical = hvSeverity === 'critical';
  const v12Status = diagnosis?.v_12v_system?.status || '';
  const isWarning = hvSeverity === 'warning' || v12Status.includes('DIP') || v12Status.includes('BROWNOUT');
  const hvPack = diagnosis?.hv_battery_pack;
  const typicalGap = hvPack?.session_median_delta_mv;
  const peakGap = hvPack?.max_cell_delta_mv ?? telemetry?.metadata?.max_cell_delta_mv;
  const badgeText = isCritical ? 'SEVERE' : hvSeverity === 'warning' ? 'WARNING' : isWarning ? '12V WARNING' : hvSeverity === 'healthy' ? 'HEALTHY' : 'INSUFFICIENT DATA';

  return (
    <div className="max-w-7xl mx-auto px-4 py-6">
      <header className="flex flex-col lg:flex-row lg:items-center lg:justify-between border-b border-slate-800 pb-5 mb-6 gap-4">
        <div className="max-w-2xl min-w-0">
          <div className="flex items-center space-x-3">
            <span className="text-3xl">⚡</span>
            <h1 className="text-2xl font-bold tracking-tight text-white">
              Hybrid Battery Fault Isolator
            </h1>
          </div>
          <p className="text-sm text-slate-400 mt-1 leading-snug">
            Reading timestamped multi-module sensor telemetry from hybrid vehicles, using deterministic rules with a supervised multi-class RandomForestClassifier to estimate the condition of the high-voltage battery pack and 12V battery.
          </p>
        </div>

        <div className="flex flex-col items-start gap-1.5 no-print shrink-0">
          <div className="flex items-center gap-1.5 flex-nowrap">
            <span className="text-xs uppercase tracking-wider text-slate-400 font-semibold shrink-0">Simulations:</span>
            <button
              onClick={() => handleSimulate('cold_morning')}
              disabled={loading}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 text-white transition flex items-center space-x-1 shrink-0"
            >
              <span>❄️ 20°F Cold Morning (-6°C)</span>
            </button>
            <button
              onClick={() => handleSimulate('cell_failure')}
              disabled={loading}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-rose-600 hover:bg-rose-500 text-white transition flex items-center space-x-1 shrink-0"
            >
              <span>⚠️ HV Cell Failure</span>
            </button>
            <button
              onClick={() => handleSimulate('healthy_warm')}
              disabled={loading}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 text-white transition flex items-center space-x-1 shrink-0"
            >
              <span>✅ Healthy Warm Drive</span>
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-xs uppercase tracking-wider font-semibold invisible shrink-0 select-none" aria-hidden="true">
              Simulations:
            </span>
            <label className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-700 hover:bg-slate-600 text-slate-200 transition cursor-pointer flex items-center space-x-1">
              <span>📁 {uploading ? 'Uploading...' : 'Upload CSV'}</span>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileUpload}
                accept=".csv,.txt"
                className="hidden"
              />
            </label>
            <button
              onClick={() => window.print()}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center space-x-1"
              title="Print or export diagnostic summary as PDF"
            >
              <span>🖨️ Print Report</span>
            </button>
          </div>
        </div>
      </header>

      <div className="flex items-center justify-between bg-slate-800/60 p-3 rounded-lg border border-slate-700/50 mb-6 no-print">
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
        <div className="flex items-center gap-3">
          {loading && <span className="text-xs text-blue-400 animate-pulse font-medium">Processing Diagnostic Engine...</span>}
          <InfoTooltip size="md">
            The included configuration and module selection (<code className="font-mono text-slate-300">config/vehicle_profile.json</code> and <code className="font-mono text-slate-300">config/pid_schema.json</code>) is set up for a <strong className="font-semibold text-white">2022 Ford Escape Hybrid</strong>; other Hybrids require a different vehicle profile and PID mapping.
          </InfoTooltip>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-6">
        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl flex flex-col justify-between">
          <div className="flex items-start justify-between gap-1 mb-1">
            <div className="text-xs text-slate-400 font-medium">12V startup voltage (minimum)</div>
            <InfoTooltip text="Minimum voltage recorded for the 12V auxiliary battery at startup | The 11.5V floor represents the baseline required to prevent vehicle microcontroller brownouts." />
          </div>
          <div
            className={`text-xl font-bold font-mono ${
              startupMin !== null && startupMin < 11.5 ? 'text-amber-400' : startupMin !== null ? 'text-emerald-400' : 'text-slate-400'
            }`}
          >
            {startupMin !== null ? `${startupMin.toFixed(2)} V` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">Floor: 11.5 V</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl flex flex-col justify-between">
          <div className="flex items-start justify-between gap-1 mb-1">
            <div className="text-xs text-slate-400 font-medium">Typical Cell Spread (median ΔV)</div>
            <InfoTooltip text="Median measured cell-voltage spread across available samples | The backend rule engine evaluates current, temperature, persistence, and startup evidence; the 60 mV reference is a fault-code threshold, not a standalone session diagnosis." />
          </div>
          <div
            className={`text-xl font-bold font-mono ${
              isCritical ? 'text-rose-400' : typicalGap > 60 ? 'text-amber-400' : 'text-emerald-400'
            }`}
          >
            {Number.isFinite(typicalGap) ? `${typicalGap.toFixed(1)} mV` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Peak: {Number.isFinite(peakGap) ? `${peakGap.toFixed(1)} mV` : '--'} · Fault-code reference: 60 mV
          </div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl flex flex-col justify-between">
          <div className="flex items-start justify-between gap-1 mb-1">
            <div className="text-xs text-slate-400 font-medium">Battery Pack Temp</div>
            <InfoTooltip text="High-voltage battery pack internal temperature at startup vs. after operating | Cold soak (<0°C) reduces available battery power until cells self-warm." />
          </div>
          <div className="text-xl font-bold font-mono text-slate-200">
            {telemetry?.metadata
              ? `${telemetry.metadata.start_pack_temp_c}°C → ${telemetry.metadata.end_pack_temp_c}°C`
              : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1">Ambient: {telemetry?.metadata?.mean_ambient_temp_c}°C</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl flex flex-col justify-between">
          <div className="flex items-start justify-between gap-1 mb-1">
            <div className="text-xs text-slate-400 font-medium">Peak Pack Resistance</div>
            <InfoTooltip text="Internal resistance opposing electrical current flow through cell chemistry | Freezing temperatures thicken the liquid electrolyte and spike transient resistance." />
          </div>
          <div className="text-xl font-bold font-mono text-purple-400">
            {formatMetric(telemetry?.metadata?.max_internal_resistance_mohm, 0, ' mΩ')}
          </div>
          <div className="text-xs text-slate-500 mt-1">Warm Base: ~115 mΩ</div>
        </div>

        <div className="bg-slate-800/70 border border-slate-700/70 p-4 rounded-xl col-span-2 md:col-span-1 flex flex-col justify-between">
          <div className="flex items-start justify-between gap-1 mb-1">
            <div className="text-xs text-slate-400 font-medium">Model Confidence</div>
            <InfoTooltip text="Random Forest classification certainty across physical telemetry signals | Combines electro-thermal physics models with OEM rule filters to isolate fault origin." />
          </div>
          <div className="text-xl font-bold font-mono text-cyan-400">
            {Number.isFinite(diagnosis?.ml_confidence_pct) ? `${diagnosis.ml_confidence_pct.toFixed(0)}%` : '--'}
          </div>
          <div className="text-xs text-slate-500 mt-1 truncate" title="Advisory ML estimate; the alert color comes from the rules">
            {diagnosis?.ml_diagnosis_label ? `ML: ${diagnosis.ml_diagnosis_label}` : 'Evaluating...'}
          </div>
        </div>
      </div>

      {diagnosis && (
        <div
          className={`rounded-xl border p-5 mb-6 transition shadow-lg ${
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
                {badgeText}
              </span>
              <h2 className="text-lg md:text-xl font-bold text-slate-100">{diagnosis.diagnosis_label}</h2>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-2">
            <div className="bg-slate-900/60 rounded-lg p-3 border border-slate-800/60">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">12V System (BCM):</div>
              <p className="text-sm text-slate-300 leading-relaxed">{diagnosis.v_12v_system?.summary || diagnosis.v_12v_system?.details}</p>
            </div>
            <div className="bg-slate-900/60 rounded-lg p-3 border border-slate-800/60">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">High-Voltage Pack (BECM):</div>
              <p className="text-sm text-slate-300 leading-relaxed">{diagnosis.hv_battery_pack?.summary || diagnosis.hv_battery_pack?.details}</p>
            </div>
          </div>
        </div>
      )}

      {chartPoints.length === 0 ? (
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-8 mb-6 text-center" role="status">
          <h2 className="text-base font-semibold text-slate-200">No telemetry to chart</h2>
          <p className="text-sm text-slate-400 mt-2">Select a session with sensor readings, upload a CSV, or run a simulation to view the battery traces.</p>
        </div>
      ) : (
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
        <TelemetryChart
          title="12V startup voltage"
          label="12V Battery Voltage"
          labels={timeLabels}
          data={v12Data}
          xMin={timeLabels[0]}
          xMax={timeLabels[0] + 15}
          description="Startup window: first 15 seconds. Dashed line marks the 11.5 V stability floor."
          threshold={11.5}
          thresholdLabel="11.5 V stability floor"
          color="#3B82F6"
          unit="Volts"
        />
        <TelemetryChart
          title="HV cell-voltage spread and pack current"
          label="Cell Delta (mV)"
          labels={timeLabels}
          data={deltaData}
          description="Rule status accounts for temperature, current, persistence, and startup evidence; no single plotted line represents that decision."
          color="#10B981"
          unit="mV"
          secondaryData={currentData}
          secondaryLabel="Pack Current (A)"
          secondaryColor="#94A3B8"
          secondaryUnit="Amps (A)"
        />
        <TelemetryChart
          title="HV pack temperature"
          label="Pack Temperature"
          labels={timeLabels}
          data={packTempData}
          color="#F59E0B"
          unit="°C"
        />
        <TelemetryChart
          title="HV internal-resistance estimates"
          label="Internal Resistance"
          labels={timeLabels}
          data={rIntData}
          description="Only measured resistance estimates are shown; gaps are not interpolated."
          threshold={320.0}
          thresholdLabel="320 mΩ reference"
          color="#A855F7"
          unit="mΩ"
          sparse
        />
      </div>
      )}

      {diagnosis && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
          <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-md">
            <h3 className="text-sm font-semibold text-slate-200 mb-3 flex items-center space-x-2">
              <span>🧠</span>
              <span>Root-Cause Probability Distribution</span>
            </h3>
            <div className="space-y-3">
              {Object.entries(diagnosis.probability_breakdown || {}).map(([key, prob]) => {
                const color =
                  DIAGNOSIS_COLORS[key] ||
                  (key.includes('Failure') || key.includes('Severe')
                    ? '#ef4444'
                    : key.includes('Degradation') || key.includes('Imbalance') || key.includes('Minor')
                    ? '#f59e0b'
                    : key.includes('12V')
                    ? '#3b82f6'
                    : '#10b981');
                return (
                  <div key={key}>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-300 flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-full inline-block shrink-0"
                          style={{ backgroundColor: color }}
                        ></span>
                        {key}
                      </span>
                      <span className="font-mono font-semibold text-slate-200">{prob.toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-700/60 rounded-full h-2 overflow-hidden">
                      <div
                        className="h-2 rounded-full transition-all duration-500"
                        style={{
                          width: `${Math.min(100, Math.max(0, prob))}%`,
                          backgroundColor: color,
                        }}
                      ></div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-md">
            <h3 className="text-sm font-semibold text-slate-200 mb-3 flex items-center space-x-2">
              <span>🔍</span>
              <span>Key Contributing Physics Drivers (SHAP Attribution)</span>
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-700">
                    <th className="pb-2 font-medium">Physical Feature</th>
                    <th className="pb-2 font-medium">Observed Value</th>
                    <th className="pb-2 font-medium">Impact</th>
                    <th className="pb-2 font-medium">Direction</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-700/50">
                  {(diagnosis.shap_attribution || []).slice(0, 6).map((item, idx) => (
                    <tr key={idx}>
                      <td className="py-2 font-mono text-slate-300">{item.feature}</td>
                      <td className="py-2 font-mono text-slate-200">{item.value}</td>
                      <td className="py-2 font-mono font-bold text-slate-200">
                        {item.impact > 0 ? `+${item.impact}` : item.impact}
                      </td>
                      <td className="py-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                            item.direction === 'supports'
                              ? 'bg-emerald-500/20 text-emerald-400'
                              : 'bg-rose-500/20 text-rose-400'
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

      <footer className="text-center text-xs text-slate-500 py-6 border-t border-slate-800">
        Vite React + FastAPI Containerized Architecture | Open HEV Diagnostics
      </footer>
    </div>
  );
}
