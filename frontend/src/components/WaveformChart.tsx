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

  const stroke = isPoor ? '#f59e0b' : '#38bdf8';

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-8 rounded-2xl border border-sky-400/30 bg-white/90 dark:bg-[#06152e]/80 backdrop-blur-md p-4 shadow-[0_0_25px_rgba(56,189,248,0.14)]">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-sky-400 animate-pulse shadow-[0_0_8px_#38bdf8]" />
            <span className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-sky-300/90">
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

      <div className="lg:col-span-4 rounded-2xl border border-sky-400/30 bg-white/90 dark:bg-[#06152e]/80 backdrop-blur-md p-4 shadow-[0_0_25px_rgba(56,189,248,0.14)] flex flex-col justify-between">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-sky-300/90">
            PSD Spectrum (0.75–2.5 Hz)
          </span>
          <span className="text-[10px] font-mono text-sky-300/70">45–150 BPM</span>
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
                      ? 'linear-gradient(to top, #0284c7, #38bdf8, #7dd3fc)'
                      : 'rgba(56, 189, 248, 0.32)',
                  boxShadow: val > 0.75 ? '0 0 10px rgba(56, 189, 248, 0.7)' : 'none',
                }}
              />
            ),
          )}
        </div>
      </div>
    </div>
  );
};
