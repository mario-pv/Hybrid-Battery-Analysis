import { finiteNumber } from './diagnosticView.js';

export function buildTelemetryConfig({
  title,
  label,
  labels,
  data,
  threshold,
  thresholdLabel,
  warningThreshold,
  warningThresholdLabel,
  warningThresholdColor = '#F59E0B',
  color,
  unit,
  height = 230,
  secondaryData,
  secondaryLabel,
  secondaryColor,
  secondaryUnit,
  sparse = false,
  xMin,
  xMax,
}) {
    const datasets = [
      {
        label: label,
        data: data,
        borderColor: color,
        backgroundColor: color + '22',
        borderWidth: 2,
        pointRadius: 0,
        tension: 0.1,
        fill: true,
        yAxisID: 'y',
      },
    ];

    if (secondaryData && secondaryData.length > 0) {
      datasets.push({
        label: secondaryLabel || 'Current (A)',
        data: secondaryData,
        borderColor: secondaryColor || '#94A3B8',
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        borderDash: [3, 3],
        pointRadius: 0,
        tension: 0.1,
        fill: false,
        yAxisID: 'y1',
      });
    }

    if (warningThreshold !== undefined && warningThreshold !== null) {
      datasets.push({
        label: warningThresholdLabel || 'Warning Threshold',
        data: Array.isArray(warningThreshold) ? warningThreshold : Array(labels.length).fill(warningThreshold),
        borderColor: warningThresholdColor,
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        borderDash: [4, 4],
        pointRadius: 0,
        tension: 0.1,
        fill: false,
        yAxisID: 'y',
      });
    }

    if (threshold !== undefined && threshold !== null) {
      datasets.push({
        label: thresholdLabel || 'Threshold',
        data: Array.isArray(threshold) ? threshold : Array(labels.length).fill(threshold),
        borderColor: '#94A3B8',
        backgroundColor: 'transparent',
        borderWidth: 1.5,
        borderDash: [6, 4],
        pointRadius: 0,
        fill: false,
        yAxisID: 'y',
      });
    }

    for (const dataset of datasets) {
      dataset.data = labels.map((x, i) => ({ x, y: finiteNumber(dataset.data[i]) }));
      dataset.spanGaps = false;
      dataset.tension = 0;
    }
    if (sparse) {
      // Resistance is estimated only at load transients: show estimates as points,
      // without implying a continuous interpolated trace between them.
      Object.assign(datasets[0], { pointRadius: 2.5, pointHoverRadius: 4, pointBackgroundColor: color, showLine: false, spanGaps: false, fill: false });
    }

    return {
      type: 'line',
      data: {
        labels: labels,
        datasets: datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: {
            display: true,
            labels: { color: '#94A3B8', font: { size: 11 } },
          },
          tooltip: {
            mode: 'index',
            intersect: false,
            callbacks: {
              title: (items) => items.length ? `${items[0].parsed.x} s` : '',
              label: function (context) {
                const datasetLabel = context.dataset.label || '';
                const val = context.parsed.y !== null ? context.parsed.y : '--';
                if (context.dataset.yAxisID === 'y1') {
                  return ` ${datasetLabel}: ${val} ${secondaryUnit || 'A'}`;
                }
                return ` ${datasetLabel}: ${val} ${unit || ''}`;
              },
            },
          },
        },
        scales: {
          x: {
            type: 'linear',
            grid: { color: '#334155' },
            ticks: { color: '#64748B', maxTicksLimit: 8 },
            title: { display: true, text: 'Time (s)', color: '#64748B', font: { size: 11 } },
            ...(Number.isFinite(xMin) ? { min: xMin } : {}),
            ...(Number.isFinite(xMax) ? { max: xMax } : {}),
          },
          y: {
            grid: { color: '#334155' },
            ticks: { color: '#94A3B8' },
            title: { display: true, text: unit || '', color: '#94A3B8', font: { size: 11 } },
          },
          ...(secondaryData && secondaryData.length > 0
            ? {
                y1: {
                  position: 'right',
                  grid: { drawOnChartArea: false },
                  ticks: { color: secondaryColor || '#94A3B8' },
                  title: {
                    display: true,
                    text: secondaryUnit || 'Amps (A)',
                    color: secondaryColor || '#94A3B8',
                    font: { size: 11 },
                  },
                },
              }
            : {}),
        },
      },
    };

}
