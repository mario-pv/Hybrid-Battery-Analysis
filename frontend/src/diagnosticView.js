// Presentation helpers extracted from the dashboard for behavioral testing.
export function severityFor(diagnosis) {
  const status = diagnosis?.hv_battery_pack?.status;
  if (status === 'CRITICAL_CELL_FAILURE') return 'critical';
  if (status === 'EARLY_DEGRADATION') return 'warning';
  if (['HEALTHY', 'HEALTHY_NOMINAL', 'HEALTHY_COLD_RECOVERED'].includes(status)) return 'healthy';
  return 'unknown';
}

export function finiteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

// Presence, not truthiness: a canonical null is an intentional missing sample.
function channel(row, aliases) {
  for (const [key, scale = 1] of aliases) {
    if (Object.hasOwn(row, key)) {
      const value = finiteNumber(row[key]);
      return value === null ? null : value * scale;
    }
  }
  return null;
}

export function processChartData(data) {
  if (!Array.isArray(data)) return [];
  return data.filter(row => row && typeof row === 'object').map(row => {
    const time = channel(row, [['timestamp_s'], ['time_s'], ['time(ms)', 0.001], ['time_ms', 0.001]]);
    const packCurrent = channel(row, [
      ['hv_pack_current_a'], ['BAT_CURRENT'], ['BAT_CURRENT(A)'], ['pack_current_a'],
      ['IBAT'], ['BECM.IBAT'], ['BECM.BAT_CURRENT'], ['BCM.BAT_CURRENT'],
    ]);
    const cellDelta = channel(row, [
      ['hv_cell_delta_mv'], ['cell_voltage_spread_mv'], ['hv_cell_delta_v', 1000],
      ['HEV_BAT_VAR_V', 1000], ['BECM.HEV_BAT_VAR_V', 1000],
    ]);
    return {
      time, cellDelta, packCurrent,
      earlyDegradationLimit: packCurrent === null ? null : 60 + 2.5 * Math.abs(packCurrent),
      v12: finiteNumber(row.v_12v_battery),
      packTemp: finiteNumber(row.hv_pack_temp_c),
      resistance: finiteNumber(row.hv_internal_resistance_mohm),
    };
  }).filter(point => point.time !== null);
}

export function formatMetric(value, digits = 1, unit = '') {
  const n = finiteNumber(value);
  return n === null ? '--' : `${n.toFixed(digits)}${unit}`;
}

export function startupVoltage(diagnosis, metadata) {
  // Use diagnosis startup_dip_v if diagnosis object is present (even if startup_dip_v is null/undefined)
  if (diagnosis) {
    return finiteNumber(diagnosis?.v_12v_system?.startup_dip_v);
  }
  return null;
}
