import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, expect, test, vi } from 'vitest';
import App from './App.jsx';

const chartConfigs = vi.hoisted(() => []);
vi.mock('chart.js/auto', () => ({
  default: class MockChart {
    constructor(_context, config) {
      chartConfigs.push(config);
    }
    destroy() {}
  },
}));

let root;
let container;

afterEach(() => {
  if (root) act(() => root.unmount());
  root = null;
  container?.remove();
  container = null;
  chartConfigs.length = 0;
  vi.restoreAllMocks();
});

test('mounted dashboard explains the empty telemetry state and keeps unavailable KPIs blank', async () => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => [] })));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root.render(<App />);
  });

  expect(container.textContent).toContain('No telemetry to chart');
  expect(container.textContent).toContain('Select a session with sensor readings');
  expect(container.textContent).toContain('12V startup voltage (minimum)');
  expect(container.textContent).toContain('Peak Pack Resistance');
  expect(container.querySelectorAll('canvas')).toHaveLength(0);
});

test('mounted charts preserve irregular telemetry times, gaps, thresholds, sparse estimates, and startup zoom', async () => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({});
  const telemetry = {
    data: [
      { timestamp_s: 37.25, v_12v_battery: 12.4, hv_cell_delta_mv: 22, hv_pack_current_a: -4, hv_pack_temp_c: 18, hv_internal_resistance_mohm: null },
      { timestamp_s: 37.41, v_12v_battery: 12.1, hv_cell_delta_mv: null, hv_pack_current_a: null, hv_pack_temp_c: null, hv_internal_resistance_mohm: 210 },
      { timestamp_s: 40.9, v_12v_battery: null, hv_cell_delta_mv: 31, hv_pack_current_a: 2, hv_pack_temp_c: 19, hv_internal_resistance_mohm: null },
      { timestamp_s: 53.8, v_12v_battery: 11.8, hv_cell_delta_mv: 28, hv_pack_current_a: 0, hv_pack_temp_c: 20, hv_internal_resistance_mohm: 260 },
    ],
    metadata: { max_internal_resistance_mohm: 260 },
  };
  const diagnosis = {
    diagnosis_label: 'Normal Operating Condition (No issues detected)',
    hv_battery_pack: { status: 'HEALTHY', summary: 'No rule alert.' },
    v_12v_system: { status: 'OK', summary: 'No 12V rule alert.', startup_dip_v: 11.8 },
    probability_breakdown: {},
    shap_attribution: [],
  };
  vi.stubGlobal('fetch', vi.fn(async (url) => {
    if (url === '/api/sessions') return { ok: true, json: async () => [{ session_id: 'irregular-session', duration_seconds: 60 }] };
    if (url.startsWith('/api/telemetry/')) return { ok: true, json: async () => telemetry };
    if (url.startsWith('/api/diagnose/')) return { ok: true, json: async () => diagnosis };
    throw new Error(`Unexpected fetch: ${url}`);
  }));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root.render(<App />);
  });

  expect(chartConfigs).toHaveLength(4);
  expect(container.textContent).toContain('12V startup voltage');
  expect(container.textContent).toContain('HV cell-voltage spread and pack current');
  expect(container.textContent).toContain('HV pack temperature');
  expect(container.textContent).toContain('HV internal-resistance estimates');

  const [voltage, spread, temperature, resistance] = chartConfigs;
  expect(voltage.data.labels).toEqual([37.25, 37.41, 40.9, 53.8]);
  expect(voltage.options.scales.x).toMatchObject({ type: 'linear', min: 37.25, max: 52.25 });
  expect(voltage.data.datasets[0].data).toEqual([
    { x: 37.25, y: 12.4 }, { x: 37.41, y: 12.1 }, { x: 40.9, y: null }, { x: 53.8, y: 11.8 },
  ]);
  expect(voltage.data.datasets[1]).toMatchObject({ label: '11.5 V stability floor', data: [
    { x: 37.25, y: 11.5 }, { x: 37.41, y: 11.5 }, { x: 40.9, y: 11.5 }, { x: 53.8, y: 11.5 },
  ] });

  expect(spread.data.datasets.map(({ label }) => label)).toEqual(['Cell Delta (mV)', 'Pack Current (A)']);
  expect(spread.data.datasets[0].data).toEqual([
    { x: 37.25, y: 22 }, { x: 37.41, y: null }, { x: 40.9, y: 31 }, { x: 53.8, y: 28 },
  ]);
  expect(spread.data.datasets[1].data[1]).toEqual({ x: 37.41, y: null });
  expect(temperature.data.datasets[0].data[1]).toEqual({ x: 37.41, y: null });
  expect(resistance.data.datasets[0]).toMatchObject({
    label: 'Internal Resistance', pointRadius: 2.5, showLine: false, spanGaps: false,
  });
  expect(resistance.data.datasets[0].data).toEqual([
    { x: 37.25, y: null }, { x: 37.41, y: 210 }, { x: 40.9, y: null }, { x: 53.8, y: 260 },
  ]);
  expect(resistance.data.datasets[1]).toMatchObject({ label: '320 mΩ reference' });
  expect(resistance.options.scales.y.min).toBeUndefined();
  expect(resistance.options.scales.y.max).toBeUndefined();
});
