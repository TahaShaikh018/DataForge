import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  ChartData
} from 'chart.js';
import { Bar, Line, Scatter } from 'react-chartjs-2';
import { ChartPayload } from '../../types/api';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

interface ChartRendererProps {
  payload: ChartPayload | any;
}

export const ChartRenderer: React.FC<ChartRendererProps> = ({ payload }) => {
  if (!payload) {
    return (
      <div style={{ padding: '20px', textAlign: 'center', color: 'var(--text-dim)', fontSize: '12px' }}>
        No visualization payload available.
      </div>
    );
  }

  // Handle array of chart payloads seamlessly
  if (Array.isArray(payload)) {
    if (payload.length === 0) {
      return (
        <div style={{ padding: '20px', textAlign: 'center', color: 'var(--text-dim)', fontSize: '12px' }}>
          No visualization items in array.
        </div>
      );
    }
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', width: '100%' }}>
        {payload.map((item: any, idx: number) => (
          <ChartRenderer key={item.column || item.title || idx} payload={item} />
        ))}
      </div>
    );
  }

  // Auto-infer chart_type if missing or undefined
  let chart_type = payload.chart_type || payload.type;
  if (!chart_type) {
    if (payload.bins || payload.bin_edges || payload.num_bins) chart_type = 'histogram';
    else if (payload.categories) chart_type = 'bar_chart';
    else if (payload.points || (payload.feature_x && payload.feature_y)) chart_type = 'scatter_plot';
    else if (payload.matrix || payload.labels) chart_type = 'correlation_heatmap';
    else if (payload.iqr !== undefined || payload.lower_whisker !== undefined || payload.q1 !== undefined) chart_type = 'boxplot';
    else if (payload.values && (payload.dates || payload.timestamps)) chart_type = 'time_series_line';
  }

  const title = payload.title || payload.column || '';
  const x_label = payload.x_label || payload.feature_x || '';
  const y_label = payload.y_label || payload.feature_y || '';
  const data = payload.data || payload;

  const baseOptions: any = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        display: false,
        labels: { color: '#94a3b8' }
      },
      title: {
        display: !!title,
        text: title || '',
        color: '#f1f5f9',
        font: { size: 13, weight: 'bold' }
      },
      tooltip: {
        backgroundColor: '#131924',
        titleColor: '#f1f5f9',
        bodyColor: '#cbd5e1',
        borderColor: '#273246',
        borderWidth: 1,
        padding: 8
      }
    },
    scales: {
      x: {
        title: { display: !!x_label, text: x_label || '', color: '#94a3b8', font: { size: 11 } },
        ticks: { color: '#64748b', font: { size: 10 } },
        grid: { color: '#1e283a' }
      },
      y: {
        title: { display: !!y_label, text: y_label || '', color: '#94a3b8', font: { size: 11 } },
        ticks: { color: '#64748b', font: { size: 10 } },
        grid: { color: '#1e283a' }
      }
    }
  };

  // 1. Histogram
  if (chart_type === 'histogram') {
    const binsList = data?.bins || payload.bins || [];
    let labels: string[] = [];
    let counts: number[] = [];

    if (Array.isArray(binsList) && binsList.length > 0 && typeof binsList[0] === 'object') {
      labels = binsList.map((b: any) => `[${Number(b.bin_start).toFixed(1)}, ${Number(b.bin_end).toFixed(1)})`);
      counts = binsList.map((b: any) => Number(b.count || 0));
    } else {
      const bins = data?.bin_edges || data?.bins || payload.bin_edges || [];
      counts = data?.counts || data?.frequencies || payload.counts || [];
      labels = bins.length > 1
        ? counts.map((_: any, i: number) => `[${Number(bins[i]).toFixed(1)}, ${Number(bins[i+1]).toFixed(1)})`)
        : counts.map((_: any, i: number) => `Bin ${i + 1}`);
    }

    const chartData: ChartData<'bar'> = {
      labels,
      datasets: [
        {
          label: 'Frequency',
          data: counts,
          backgroundColor: 'rgba(37, 99, 235, 0.75)',
          borderColor: '#3b82f6',
          borderWidth: 1
        }
      ]
    };

    return (
      <div style={{ height: '240px', width: '100%' }}>
        <Bar data={chartData} options={baseOptions} />
      </div>
    );
  }

  // 2. Bar Chart
  if (chart_type === 'bar_chart') {
    const catList = data?.categories || payload.categories || [];
    let labels: string[] = [];
    let counts: number[] = [];

    if (Array.isArray(catList) && catList.length > 0 && typeof catList[0] === 'object') {
      labels = catList.map((c: any) => String(c.category));
      counts = catList.map((c: any) => Number(c.count || 0));
    } else {
      labels = data?.categories || data?.labels || payload.labels || [];
      counts = data?.counts || data?.values || payload.values || [];
    }

    const chartData: ChartData<'bar'> = {
      labels,
      datasets: [
        {
          label: 'Count',
          data: counts,
          backgroundColor: 'rgba(2, 132, 199, 0.75)',
          borderColor: '#38bdf8',
          borderWidth: 1
        }
      ]
    };

    return (
      <div style={{ height: '240px', width: '100%' }}>
        <Bar data={chartData} options={baseOptions} />
      </div>
    );
  }

  // 3. Scatter Plot
  if (chart_type === 'scatter_plot') {
    const ptsList = data?.points || payload.points;
    let points: { x: number; y: number }[] = [];

    if (Array.isArray(ptsList)) {
      points = ptsList.map((p: any) => ({ x: Number(p.x), y: Number(p.y) }));
    } else {
      const xArr = data?.x || payload.x || [];
      const yArr = data?.y || payload.y || [];
      points = xArr.map((xVal: number, idx: number) => ({
        x: Number(xVal),
        y: Number(yArr[idx] || 0)
      }));
    }

    const chartData: ChartData<'scatter'> = {
      datasets: [
        {
          label: 'Samples',
          data: points,
          backgroundColor: '#38bdf8'
        }
      ]
    };

    return (
      <div style={{ height: '240px', width: '100%' }}>
        <Scatter data={chartData} options={baseOptions} />
      </div>
    );
  }

  // 4. Time Series Line
  if (chart_type === 'time_series_line') {
    const labels = data?.dates || data?.timestamps || payload.dates || [];
    const values = data?.values || payload.values || [];

    const chartData: ChartData<'line'> = {
      labels,
      datasets: [
        {
          label: 'Value',
          data: values,
          borderColor: '#2563eb',
          backgroundColor: 'rgba(37, 99, 235, 0.1)',
          fill: true,
          tension: 0.2
        }
      ]
    };

    return (
      <div style={{ height: '240px', width: '100%' }}>
        <Line data={chartData} options={baseOptions} />
      </div>
    );
  }

  // 5. Correlation Heatmap (Styled Visual Grid Matrix)
  if (chart_type === 'correlation_heatmap') {
    const features: string[] = payload.labels || payload.features || data?.labels || data?.features || [];
    const matrix: number[][] = payload.matrix || data?.matrix || [];

    if (features.length === 0) {
      return (
        <div style={{ padding: '16px', color: 'var(--text-muted)', fontSize: '12px' }}>
          No correlation matrix data available.
        </div>
      );
    }

    return (
      <div style={{ padding: '8px' }}>
        {title && <h4 style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-main)', marginBottom: '8px' }}>{title}</h4>}
        
        {/* Heatmap Legend */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: '8px', marginBottom: '8px', fontSize: '10px', color: 'var(--text-muted)' }}>
          <span>-1.0 (Negative)</span>
          <div style={{ width: '80px', height: '8px', borderRadius: '4px', background: 'linear-gradient(to right, rgba(239, 68, 68, 0.8), rgba(30, 41, 59, 0.5), rgba(59, 130, 246, 0.8))' }} />
          <span>+1.0 (Positive)</span>
        </div>

        <div className="table-container" style={{ maxHeight: '360px', overflow: 'auto' }}>
          <table className="workstation-table" style={{ fontSize: '11px', borderCollapse: 'separate', borderSpacing: '2px' }}>
            <thead>
              <tr>
                <th style={{ background: 'var(--bg-card)' }}>Feature</th>
                {features.map((f: string) => (
                  <th key={f} className="font-mono" style={{ fontSize: '10px', padding: '6px' }}>{f}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {features.map((f1: string, rowIdx: number) => (
                <tr key={f1}>
                  <td className="font-mono" style={{ fontWeight: 600, color: 'var(--text-muted)', padding: '6px' }}>{f1}</td>
                  {features.map((f2: string, colIdx: number) => {
                    const val = matrix[rowIdx]?.[colIdx] ?? (rowIdx === colIdx ? 1.0 : 0.0);
                    const absVal = Math.abs(val);
                    const isPositive = val >= 0;
                    
                    // Dynamic HSL tinting for heat visualization
                    const bgColor = isPositive
                      ? `rgba(59, 130, 246, ${Math.max(0.1, absVal * 0.85)})`
                      : `rgba(239, 68, 68, ${Math.max(0.1, absVal * 0.85)})`;
                    const textColor = absVal > 0.4 ? '#ffffff' : '#94a3b8';

                    return (
                      <td
                        key={f2}
                        className="font-mono"
                        style={{
                          backgroundColor: bgColor,
                          color: textColor,
                          textAlign: 'center',
                          fontWeight: absVal > 0.6 ? 700 : 500,
                          padding: '6px',
                          borderRadius: '2px',
                          transition: 'transform 0.15s ease'
                        }}
                        title={`${f1} vs ${f2}: r = ${val.toFixed(4)}`}
                      >
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  // 6. Boxplot (Graphical SVG diagram + 5-number summary metrics)
  if (chart_type === 'boxplot') {
    const minVal = Number(payload.lower_whisker ?? payload.min ?? data?.min ?? 0);
    const q1Val = Number(payload.q1 ?? data?.q1 ?? 0);
    const medVal = Number(payload.median ?? data?.median ?? 0);
    const q3Val = Number(payload.q3 ?? data?.q3 ?? 0);
    const maxVal = Number(payload.upper_whisker ?? payload.max ?? data?.max ?? 0);
    const outliersCount = payload.outlier_count ?? 0;

    // Calculate relative horizontal positions (0% to 100%)
    const range = (maxVal - minVal) || 1.0;
    const getPct = (val: number) => Math.min(100, Math.max(0, ((val - minVal) / range) * 100));

    const pMin = getPct(minVal);
    const pQ1 = getPct(q1Val);
    const pMed = getPct(medVal);
    const pQ3 = getPct(q3Val);
    const pMax = getPct(maxVal);

    return (
      <div style={{ padding: '14px', background: 'var(--bg-app)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)', display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h4 style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-main)' }}>{title || payload.column || 'Boxplot Distribution'}</h4>
          {outliersCount > 0 && (
            <span style={{ fontSize: '10px', background: 'var(--status-review-bg)', color: 'var(--status-review)', border: '1px solid var(--status-review-border)', padding: '2px 6px', borderRadius: '4px', fontWeight: 600 }}>
              {outliersCount} Outliers Detected
            </span>
          )}
        </div>

        {/* Graphical SVG Box-and-Whisker Visualization */}
        <div style={{ position: 'relative', width: '100%', height: '44px', background: 'var(--bg-card)', borderRadius: '4px', border: '1px solid var(--border-color)', padding: '0 12px', boxSizing: 'border-box' }}>
          <svg width="100%" height="100%" style={{ overflow: 'visible' }}>
            {/* Center Whisker Line */}
            <line x1={`${pMin}%`} y1="50%" x2={`${pMax}%`} y2="50%" stroke="#475569" strokeWidth="2" />
            
            {/* Left Whisker End Cap */}
            <line x1={`${pMin}%`} y1="25%" x2={`${pMin}%`} y2="75%" stroke="#64748b" strokeWidth="2" />
            
            {/* Right Whisker End Cap */}
            <line x1={`${pMax}%`} y1="25%" x2={`${pMax}%`} y2="75%" stroke="#64748b" strokeWidth="2" />

            {/* Q1 to Q3 Box */}
            <rect
              x={`${pQ1}%`}
              y="20%"
              width={`${Math.max(2, pQ3 - pQ1)}%`}
              height="60%"
              fill="rgba(37, 99, 235, 0.4)"
              stroke="#3b82f6"
              strokeWidth="2"
              rx="2"
            />

            {/* Median Line */}
            <line x1={`${pMed}%`} y1="15%" x2={`${pMed}%`} y2="85%" stroke="#38bdf8" strokeWidth="3" />
          </svg>
        </div>

        {/* Five-Number Summary Metrics */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: '6px', textAlign: 'center', fontSize: '10px' }}>
          <div style={{ background: 'var(--bg-card)', padding: '6px', borderRadius: '4px', border: '1px solid var(--border-color)' }}>
            <div style={{ color: 'var(--text-dim)', fontSize: '9px', fontWeight: 600 }}>MIN</div>
            <div className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)', marginTop: '2px' }}>{minVal.toFixed(2)}</div>
          </div>
          <div style={{ background: 'var(--bg-card)', padding: '6px', borderRadius: '4px', border: '1px solid var(--border-color)' }}>
            <div style={{ color: 'var(--text-dim)', fontSize: '9px', fontWeight: 600 }}>Q1 (25%)</div>
            <div className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)', marginTop: '2px' }}>{q1Val.toFixed(2)}</div>
          </div>
          <div style={{ background: 'var(--bg-card)', padding: '6px', borderRadius: '4px', border: '1px solid var(--border-color)' }}>
            <div style={{ color: 'var(--accent-primary)', fontSize: '9px', fontWeight: 700 }}>MEDIAN</div>
            <div className="font-mono" style={{ fontWeight: 700, color: 'var(--accent-primary)', marginTop: '2px' }}>{medVal.toFixed(2)}</div>
          </div>
          <div style={{ background: 'var(--bg-card)', padding: '6px', borderRadius: '4px', border: '1px solid var(--border-color)' }}>
            <div style={{ color: 'var(--text-dim)', fontSize: '9px', fontWeight: 600 }}>Q3 (75%)</div>
            <div className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)', marginTop: '2px' }}>{q3Val.toFixed(2)}</div>
          </div>
          <div style={{ background: 'var(--bg-card)', padding: '6px', borderRadius: '4px', border: '1px solid var(--border-color)' }}>
            <div style={{ color: 'var(--text-dim)', fontSize: '9px', fontWeight: 600 }}>MAX</div>
            <div className="font-mono" style={{ fontWeight: 600, color: 'var(--text-main)', marginTop: '2px' }}>{maxVal.toFixed(2)}</div>
          </div>
        </div>
      </div>
    );
  }

  // Fallback for custom or summary objects
  return (
    <div style={{ padding: '12px', background: 'var(--bg-app)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)', fontSize: '11px' }}>
      <strong style={{ color: 'var(--text-main)', display: 'block', marginBottom: '4px' }}>
        {title || 'Visualization Summary'} ({chart_type || 'Custom'})
      </strong>
      <pre className="font-mono" style={{ fontSize: '10px', color: 'var(--text-muted)', overflowX: 'auto', background: 'var(--bg-card)', padding: '8px', borderRadius: '4px' }}>
        {JSON.stringify(payload, null, 2)}
      </pre>
    </div>
  );
};

