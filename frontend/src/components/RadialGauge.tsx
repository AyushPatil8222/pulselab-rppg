import React from 'react';

interface RadialGaugeProps {
  value: number;
  max?: number;
  label: string;
  sublabel: string;
  colorClass: string;
  strokeColor: string;
}

export const RadialGauge: React.FC<RadialGaugeProps> = ({
  value,
  max = 100,
  label,
  sublabel,
  colorClass,
  strokeColor,
}) => {
  const radius = 44;
  const circumference = 2 * Math.PI * radius;
  const pct = Math.max(0, Math.min(1, value / max));
  const offset = circumference * (1 - pct);

  return (
    <div className="relative flex items-center justify-center w-28 h-28 shrink-0">
      <svg viewBox="0 0 110 110" className="w-full h-full -rotate-90">
        <circle
          cx="55"
          cy="55"
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth="6"
          className="text-slate-200 dark:text-slate-800/90"
        />
        <circle
          cx="55"
          cy="55"
          r={radius + 6}
          fill="none"
          stroke={strokeColor}
          strokeWidth="1"
          strokeDasharray="3 5"
          opacity={0.35}
        />
        <circle
          cx="55"
          cy="55"
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          style={{ transition: 'stroke-dashoffset 0.35s ease', filter: `drop-shadow(0 0 6px ${strokeColor})` }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className={`text-xl font-bold tracking-tight tabular-nums ${colorClass}`}>
          {label}
        </span>
        <span className="text-[10px] uppercase tracking-widest text-slate-400">{sublabel}</span>
      </div>
    </div>
  );
};
