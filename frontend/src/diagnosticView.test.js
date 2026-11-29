import test from 'node:test';
import assert from 'node:assert/strict';
import { severityFor, processChartData, formatMetric, startupVoltage } from './diagnosticView.js';

test('chart keeps exact irregular time and signed canonical current', () => {
  const rows = [
    { timestamp_s: 0.014, hv_pack_current_a: -2, BAT_CURRENT: 90, hv_cell_delta_mv: 71 },
    { timestamp_s: 0.026, hv_pack_current_a: 0, BAT_CURRENT: 90, hv_cell_delta_mv: 0 },
    { timestamp_s: 8.999, hv_pack_current_a: 10 },
  ];
  const points = processChartData(rows);
  assert.deepEqual(points.map(p => p.time), [0.014, 0.026, 8.999]);
  assert.deepEqual(points.map(p => p.packCurrent), [-2, 0, 10]);
  assert.deepEqual(points.map(p => p.earlyDegradationLimit), [65, 60, 85]);
});

test('missing and invalid channels remain gaps, never synthetic zero or warning limits', () => {
  const points = processChartData([
    { timestamp_s: 1 },
    { timestamp_s: 2, hv_pack_current_a: null, BAT_CURRENT: 20, hv_cell_delta_mv: null, HEV_BAT_VAR_V: 0.09 },
    { timestamp_s: 3, hv_pack_current_a: '', hv_cell_delta_mv: NaN },
    { timestamp_s: 4, hv_pack_current_a: Infinity, hv_cell_delta_mv: false },
  ]);
  assert.deepEqual(points.map(p => p.packCurrent), [null, null, null, null]);
  assert.deepEqual(points.map(p => p.cellDelta), [null, null, null, null]);
  assert.deepEqual(points.map(p => p.earlyDegradationLimit), [null, null, null, null]);
});

test('legacy aliases convert units but invalid timestamps are not invented', () => {
  const points = processChartData([
    { 'time(ms)': 125, IBAT: -4, HEV_BAT_VAR_V: 0.08 },
    { time_ms: 1000, 'BECM.IBAT': 3, hv_cell_delta_v: 0.07 },
    { timestamp_s: null, time_ms: 2000 },
    { hv_cell_delta_mv: 60 },
  ]);
  assert.deepEqual(points.map(p => p.time), [0.125, 1]);
  assert.deepEqual(points.map(p => p.cellDelta), [80, 70]);
  assert.deepEqual(points.map(p => p.packCurrent), [-4, 3]);
});

test('rule status alone controls HV severity, not model wording or peak spread', () => {
  for (const [status, expected] of [
    ['CRITICAL_CELL_FAILURE', 'critical'], ['EARLY_DEGRADATION', 'warning'],
    ['INSUFFICIENT_DATA', 'unknown'], ['HEALTHY_NOMINAL', 'healthy'],
    ['HEALTHY_COLD_RECOVERED', 'healthy'], ['NEW_STATUS', 'unknown'], [undefined, 'unknown'],
  ]) {
    const report = { hv_battery_pack: { status, max_cell_delta_mv: 350 }, diagnosis_label: 'Severe Failure' };
    assert.equal(severityFor(report), expected, status);
    assert.equal(severityFor({ ...report, diagnosis_label: 'Normal' }), expected, status);
  }
});

test('KPI metrics preserve zero and render unavailable values as --', () => {
  for (const value of [null, undefined, NaN, Infinity, '', false]) assert.equal(formatMetric(value, 1, '°C'), '--');
  assert.equal(formatMetric(0, 1, '°C'), '0.0°C');
  assert.equal(formatMetric(-6, 1, '°C'), '-6.0°C');
});

test('startup KPI uses the diagnosed startup window, never session minimum', () => {
  assert.equal(startupVoltage({ v_12v_system: { startup_dip_v: 12.3 } }, { min_12v_v: 8 }), 12.3);
  assert.equal(startupVoltage({ v_12v_system: { startup_dip_v: null } }, { min_12v_v: 8 }), null);
  assert.equal(startupVoltage(null, { min_12v_v: 8 }), null);
});
