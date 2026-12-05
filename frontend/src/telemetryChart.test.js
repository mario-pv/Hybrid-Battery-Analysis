import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTelemetryConfig } from './telemetryChart.js';

test('every chart dataset uses exact numeric x and gaps, on a linear axis', () => {
  const config = buildTelemetryConfig({
    labels: [0.014, 0.026, 9], data: [80, null, 70], color: '#10B981',
    secondaryData: [-3, null, 0], warningThreshold: [67.5, null, 60], threshold: 100,
  });
  assert.equal(config.options.scales.x.type, 'linear');
  assert.deepEqual(config.data.datasets.map(d => d.data), [
    [{ x: 0.014, y: 80 }, { x: 0.026, y: null }, { x: 9, y: 70 }],
    [{ x: 0.014, y: -3 }, { x: 0.026, y: null }, { x: 9, y: 0 }],
    [{ x: 0.014, y: 67.5 }, { x: 0.026, y: null }, { x: 9, y: 60 }],
    [{ x: 0.014, y: 100 }, { x: 0.026, y: 100 }, { x: 9, y: 100 }],
  ]);
  for (const dataset of config.data.datasets) {
    assert.equal(dataset.spanGaps, false);
    assert.equal(dataset.tension, 0);
  }
  assert.notEqual(config.data.datasets.at(-1).borderColor.toUpperCase(), '#EF4444');
});

test('sparse resistance estimates draw points only, never an interpolated line', () => {
  const config = buildTelemetryConfig({
    labels: [0, 1, 2, 3], data: [null, 210, null, 260], color: '#A855F7', threshold: 320, sparse: true,
  });
  const [resistance, limit] = config.data.datasets;
  assert.ok(resistance.pointRadius > 0);
  assert.equal(resistance.showLine, false);
  assert.equal(resistance.spanGaps, false);
  assert.equal(limit.spanGaps, false);
});
