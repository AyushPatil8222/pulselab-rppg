import React from 'react';

interface WaveformChartProps {
  samples: number[];
  isPoor: boolean;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({ samples, isPoor }) => {
  const width = 640;
  const height = 140;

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

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          Scrolling Pulse Waveform (BVP)
        </span>
        <span className="text-xs text-slate-400">
          {samples.length > 0 ? `${samples.length} samples` : 'Waiting for signal...'}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-36 overflow-visible">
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
            stroke={isPoor ? '#f59e0b' : '#10b981'}
            strokeWidth={2.2}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}
      </svg>
    </div>
  );
};
