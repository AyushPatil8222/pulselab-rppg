import React, { useEffect, useState } from 'react';
import type { CalibrationEntry } from '../types';

interface CalibrationViewProps {
  currentCameraBpm: number | null;
}

export const CalibrationView: React.FC<CalibrationViewProps> = ({ currentCameraBpm }) => {
  const [entries, setEntries] = useState<CalibrationEntry[]>([]);
  const [refBpm, setRefBpm] = useState('');
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);

  const loadEntries = async () => {
    try {
      const res = await fetch('/api/calibration');
      if (res.ok) setEntries(await res.json());
    } catch {
      // ignore when backend offline
    }
  };

  useEffect(() => {
    void loadEntries();
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const val = parseFloat(refBpm);
    if (Number.isNaN(val) || val < 25 || val > 240) return;
    setSaving(true);
    try {
      const res = await fetch('/api/calibration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          reference_bpm: val,
          camera_bpm: currentCameraBpm,
          note,
        }),
      });
      if (res.ok) {
        setRefBpm('');
        setNote('');
        await loadEntries();
      }
    } finally {
      setSaving(false);
    }
  };

  const handleClear = async () => {
    await fetch('/api/calibration', { method: 'DELETE' });
    setEntries([]);
  };

  const errors = entries.filter((e) => e.error_bpm !== null).map((e) => e.error_bpm as number);
  const mae =
    errors.length > 0
      ? (errors.reduce((acc, v) => acc + Math.abs(v), 0) / errors.length).toFixed(2)
      : '--';

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
        <h2 className="text-lg font-semibold mb-1">Pulse Oximeter Calibration</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400 mb-4">
          Enter a reference reading from a finger pulse oximeter to log error against the live
          camera estimate ({currentCameraBpm !== null ? `${currentCameraBpm} BPM` : 'no active BPM'}).
        </p>

        <form onSubmit={handleSubmit} className="flex flex-wrap gap-3 items-end">
          <div>
            <label className="block text-xs font-medium mb-1">Reference BPM</label>
            <input
              type="number"
              step="0.1"
              min={25}
              max={240}
              required
              value={refBpm}
              onChange={(e) => setRefBpm(e.target.value)}
              placeholder="e.g. 72"
              className="w-36 rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent px-3 py-2 text-sm"
            />
          </div>
          <div className="flex-1 min-w-48">
            <label className="block text-xs font-medium mb-1">Note (optional)</label>
            <input
              type="text"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="e.g. resting, dim light"
              className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent px-3 py-2 text-sm"
            />
          </div>
          <button
            type="submit"
            disabled={saving}
            className="rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 text-sm font-medium disabled:opacity-50"
          >
            Log Reading
          </button>
          {entries.length > 0 && (
            <button
              type="button"
              onClick={handleClear}
              className="rounded-lg border border-slate-300 dark:border-slate-700 px-3 py-2 text-sm"
            >
              Clear
            </button>
          )}
        </form>
      </div>

      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-semibold">Error Over Time</h3>
          <span className="text-sm text-slate-500 dark:text-slate-400">
            Session MAE: <strong className="text-slate-900 dark:text-white">{mae} BPM</strong>
          </span>
        </div>

        {entries.length === 0 ? (
          <p className="text-sm text-slate-500">No calibration readings logged yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="py-2 pr-4">#</th>
                  <th className="py-2 pr-4">Time</th>
                  <th className="py-2 pr-4">Camera (BPM)</th>
                  <th className="py-2 pr-4">Reference (BPM)</th>
                  <th className="py-2 pr-4">Error (BPM)</th>
                  <th className="py-2">Note</th>
                </tr>
              </thead>
              <tbody>
                {entries.map((row) => (
                  <tr key={row.id} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-2 pr-4">{row.id}</td>
                    <td className="py-2 pr-4">{new Date(row.timestamp).toLocaleTimeString()}</td>
                    <td className="py-2 pr-4">{row.camera_bpm ?? '--'}</td>
                    <td className="py-2 pr-4">{row.reference_bpm}</td>
                    <td className="py-2 pr-4 font-mono">
                      {row.error_bpm !== null ? `${row.error_bpm > 0 ? '+' : ''}${row.error_bpm}` : '--'}
                    </td>
                    <td className="py-2 text-slate-500">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
