import React from 'react';

interface WaveformChartProps {
  samples: number[];
  spectrum: number[];
  isPoor: boolean;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({ samples, spectrum, isPoor }) => {
  const width = 640;
  const height = 120;

  const pathD = React.useMemo(() => {
    if (samples.length < 2) return '';
    const min = -3;
    const max = 3;
    return samples
      .map((v, i) => {
        const x = (i / (samples.length - 1)) * width;
        const clamped = Math.max(min, Math.min(max, v));
        const y = height - ((clamped - min) / (max - min)) * (height - 16) - 8;
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
  }, [samples]);

  const stroke = isPoor ? '#f59e0b' : '#22d3ee';

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-8 rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4 shadow-lg shadow-cyan-950/10">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
            <span className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-cyan-300/80">
              Photoplethysmogram (BVP)
            </span>
          </div>
          <span className="text-xs font-mono text-slate-400">
            {samples.length > 0 ? `${samples.length} samples` : 'Awaiting pulse lock...'}
          </span>
        </div>
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-28 overflow-visible">
          <line
            x1={0}
            y1={height / 2}
            x2={width}
            y2={height / 2}
            stroke="currentColor"
            className="text-slate-200 dark:text-slate-800"
            strokeDasharray="4 4"
          />
          {pathD && (
            <path
              d={pathD}
              fill="none"
              stroke={stroke}
              strokeWidth={2.4}
              strokeLinecap="round"
              strokeLinejoin="round"
              style={{ filter: `drop-shadow(0 0 6px ${stroke})` }}
            />
          )}
        </svg>
      </div>

      <div className="lg:col-span-4 rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4 shadow-lg shadow-cyan-950/10 flex flex-col justify-between">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-cyan-300/80">
            PSD Spectrum (0.75–2.5 Hz)
          </span>
          <span className="text-[10px] font-mono text-slate-400">45–150 BPM</span>
        </div>
        <div className="h-28 flex items-end gap-1 pt-2">
          {(spectrum.length > 0 ? spectrum : Array.from({ length: 24 }, () => 0.06)).map(
            (val, idx) => (
              <div
                key={idx}
                className="flex-1 rounded-t transition-all duration-300"
                style={{
                  height: `${Math.max(6, Math.round(val * 100))}%`,
                  background:
                    val > 0.75
                      ? 'linear-gradient(to top, #06b6d4, #34d399)'
                      : 'rgba(34, 211, 238, 0.35)',
                  boxShadow: val > 0.75 ? '0 0 8px rgba(52, 211, 153, 0.6)' : 'none',
                }}
              />
            ),
          )}
        </div>
      </div>
    </div>
  );
};
