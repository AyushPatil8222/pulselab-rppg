import React from 'react';

interface WaveformChartProps {
  samples: number[];
  isPoor: boolean;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({ samples, isPoor }) => {
  const width = 640;
  const height = 130;

  const { linePath, areaPath } = React.useMemo(() => {
    if (samples.length < 2) return { linePath: '', areaPath: '' };
    const min = -3;
    const max = 3;
    const coords = samples.map((v, i) => {
      const x = (i / (samples.length - 1)) * width;
      const clamped = Math.max(min, Math.min(max, v));
      const y = height - ((clamped - min) / (max - min)) * (height - 18) - 9;
      return [x, y] as const;
    });
    const line = coords
      .map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`)
      .join(' ');
    const area = `${line} L ${width} ${height} L 0 ${height} Z`;
    return { linePath: line, areaPath: area };
  }, [samples]);

  const strokeColor = isPoor ? '#f59e0b' : '#22d3ee';

  return (
    <div className="rounded-xl border border-slate-200 dark:border-cyan-500/20 bg-white dark:bg-slate-900/90 backdrop-blur p-4 shadow-sm">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-cyan-300/80">
          Scrolling Pulse Waveform (BVP)
        </span>
        <span className="text-xs font-mono text-slate-400">
          {samples.length > 0 ? `${samples.length} samples` : 'Waiting for signal...'}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-32 overflow-visible">
        <defs>
          <linearGradient id="pulseFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={strokeColor} stopOpacity="0.28" />
            <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
          </linearGradient>
        </defs>
        <line
          x1={0}
          y1={height / 2}
          x2={width}
          y2={height / 2}
          stroke="currentColor"
          className="text-slate-200 dark:text-slate-800"
          strokeDasharray="4 4"
        />
        {areaPath && <path d={areaPath} fill="url(#pulseFill)" />}
        {linePath && (
          <path
            d={linePath}
            fill="none"
            stroke={strokeColor}
            strokeWidth={2.2}
            strokeLinecap="round"
            strokeLinejoin="round"
            style={{ filter: `drop-shadow(0 0 6px ${strokeColor})` }}
          />
        )}
      </svg>
    </div>
  );
};
