import { useEffect, useRef, useState } from 'react';
import { CalibrationView } from './components/CalibrationView';
import { RadialGauge } from './components/RadialGauge';
import { WaveformChart } from './components/WaveformChart';
import type { TelemetryPayload } from './types';

const INITIAL_TELEMETRY: TelemetryPayload = {
  bpm: null,
  rmssd_ms: null,
  sdnn_ms: null,
  respiration_rpm: null,
  sqi: { score: 0, label: 'POOR', reasons: ['Camera stopped'] },
  waveform: [],
  spectrum: [],
  roi_polygons: [],
  mesh_points: [],
  face_detected: false,
  buffer_seconds: 0,
  recording: false,
};

// Clean 24-node geometric constellation matching sci-fi biometric HUDs
const HUD_EDGES: [number, number][] = [
  // Forehead & brow arch
  [109, 10], [10, 338], [338, 297], [109, 67], [67, 70], [70, 9], [9, 300], [300, 297],
  [10, 9], [109, 9], [338, 9],
  // Eyes & temples
  [70, 33], [33, 133], [133, 9], [9, 362], [362, 263], [263, 300],
  [33, 234], [234, 127], [127, 70], [263, 454], [454, 356], [356, 300],
  // Nose bridge & cheeks
  [9, 1], [133, 1], [362, 1], [33, 50], [50, 1], [263, 280], [280, 1],
  [234, 50], [454, 280],
  // Jawline & mouth
  [234, 172], [172, 152], [152, 397], [397, 454],
  [50, 61], [61, 1], [280, 291], [291, 1], [61, 172], [291, 397], [61, 152], [291, 152],
  [61, 291],
];

const HUD_NODES = [10, 109, 338, 67, 297, 70, 9, 300, 33, 133, 362, 263, 234, 454, 50, 1, 280, 61, 291, 172, 397, 152];

export function App() {
  const [dark, setDark] = useState(true);
  const [tab, setTab] = useState<'live' | 'calibration'>('live');
  const [running, setRunning] = useState(false);
  const [recording, setRecording] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryPayload>(INITIAL_TELEMETRY);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const useHttpFallbackRef = useRef(false);

  const stopCamera = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext('2d');
      ctx?.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    }
    inFlightRef.current = false;
    setRunning(false);
    setTelemetry(INITIAL_TELEMETRY);
  };

  const startCamera = async () => {
    stopCamera();
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, frameRate: { ideal: 30 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        try {
          await videoRef.current.play();
        } catch (playErr) {
          if (!(playErr instanceof DOMException && playErr.name === 'AbortError')) {
            throw playErr;
          }
        }
      }

      useHttpFallbackRef.current = false;
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
      wsRef.current = ws;

      ws.onmessage = (evt) => {
        inFlightRef.current = false;
        const data: TelemetryPayload = JSON.parse(evt.data);
        setTelemetry(data);
        setRecording(data.recording);
      };
      ws.onerror = () => {
        inFlightRef.current = false;
        useHttpFallbackRef.current = true;
      };
      ws.onclose = () => {
        inFlightRef.current = false;
      };

      const capCanvas = document.createElement('canvas');
      capCanvas.width = 320;
      capCanvas.height = 240;
      captureCanvasRef.current = capCanvas;

      inFlightRef.current = false;
      timerRef.current = window.setInterval(async () => {
        const v = videoRef.current;
        if (!v || inFlightRef.current) return;
        const ctx = capCanvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(v, 0, 0, capCanvas.width, capCanvas.height);
        const image = capCanvas.toDataURL('image/png');
        const ts = performance.now() / 1000;

        if (!useHttpFallbackRef.current && wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          inFlightRef.current = true;
          wsRef.current.send(JSON.stringify({ image, ts }));
          return;
        }

        if (useHttpFallbackRef.current || !wsRef.current || wsRef.current.readyState === WebSocket.CLOSED) {
          inFlightRef.current = true;
          try {
            const res = await fetch('/api/frame', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ image, ts }),
            });
            if (res.ok) {
              const data: TelemetryPayload = await res.json();
              setTelemetry(data);
              setRecording(data.recording);
            }
          } catch {
            setErrorMsg('Connection lost. Is the PulseLab backend running?');
          } finally {
            inFlightRef.current = false;
          }
        }
      }, 66);

      setRunning(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to access webcam.');
    }
  };

  useEffect(() => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    canvas.width = video.clientWidth || 640;
    canvas.height = video.clientHeight || 480;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const pts = telemetry.mesh_points ?? [];
    if (pts.length === 0) return;

    const isPoorColor = telemetry.sqi.label === 'POOR' && telemetry.buffer_seconds >= 4.0;
    const lineColor = isPoorColor ? 'rgba(245, 158, 11, 0.75)' : 'rgba(103, 232, 249, 0.72)';
    const nodeColor = isPoorColor ? '#fbbf24' : '#a5f3fc';

    // Geometric biometric constellation lines
    ctx.save();
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.25;
    ctx.shadowColor = isPoorColor ? '#f59e0b' : '#06b6d4';
    ctx.shadowBlur = 6;
    ctx.beginPath();
    for (const [i, j] of HUD_EDGES) {
      const p1 = pts[i];
      const p2 = pts[j];
      if (!p1 || !p2) continue;
      ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
      ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
    }
    ctx.stroke();

    // Glowing geometric nodes
    ctx.fillStyle = nodeColor;
    for (const idx of HUD_NODES) {
      const p = pts[idx];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }

    // Corner HUD brackets
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const [nx, ny] of pts) {
      if (nx < minX) minX = nx;
      if (ny < minY) minY = ny;
      if (nx > maxX) maxX = nx;
      if (ny > maxY) maxY = ny;
    }
    const x0 = minX * canvas.width - 14;
    const y0 = minY * canvas.height - 14;
    const x1 = maxX * canvas.width + 14;
    const y1 = maxY * canvas.height + 14;
    const b = 22;
    ctx.strokeStyle = isPoorColor ? '#f59e0b' : '#34d399';
    ctx.lineWidth = 2.5;
    ctx.shadowColor = isPoorColor ? '#f59e0b' : '#10b981';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(x0, y0 + b); ctx.lineTo(x0, y0); ctx.lineTo(x0 + b, y0);
    ctx.moveTo(x1 - b, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + b);
    ctx.moveTo(x0, y1 - b); ctx.lineTo(x0, y1); ctx.lineTo(x0 + b, y1);
    ctx.moveTo(x1 - b, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - b);
    ctx.stroke();
    ctx.restore();
  }, [telemetry]);

  useEffect(() => () => stopCamera(), []);

  const toggleRecord = async () => {
    if (!recording) {
      setSavedPath(null);
      await fetch('/api/record/start', { method: 'POST' });
      setRecording(true);
    } else {
      const res = await fetch('/api/record/stop', { method: 'POST' });
      const data = await res.json();
      setRecording(false);
      if (data.saved_path) setSavedPath(data.saved_path);
    }
  };

  const bufSec = Math.max(0, telemetry.buffer_seconds);
  const isBuffering = running && bufSec < 4.0;
  const isPoor = !isBuffering && telemetry.sqi.label === 'POOR';
  const sqiStroke = isBuffering
    ? '#38bdf8'
    : telemetry.sqi.label === 'GOOD'
      ? '#10b981'
      : telemetry.sqi.label === 'FAIR'
        ? '#f59e0b'
        : '#f43f5e';

  return (
    <div className={dark ? 'dark' : ''}>
      <div className="min-h-screen flex flex-col bg-slate-100 dark:bg-[#050b16] text-slate-900 dark:text-slate-100 selection:bg-cyan-500/30">
        <header className="border-b border-cyan-500/20 bg-white/80 dark:bg-slate-950/80 backdrop-blur-md sticky top-0 z-20">
          <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-cyan-400 to-emerald-500 flex items-center justify-center text-slate-950 font-black text-sm shadow-md shadow-cyan-500/30">
                P
              </div>
              <div>
                <span className="text-lg font-bold tracking-tight bg-gradient-to-r from-cyan-400 to-emerald-400 bg-clip-text text-transparent">
                  PulseLab
                </span>
                <span className="ml-2.5 text-[11px] font-mono px-2 py-0.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 text-cyan-600 dark:text-cyan-300">
                  ON-DEVICE • ZERO UPLOAD
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setTab('live')}
                className={`px-3.5 py-1.5 rounded-lg text-sm font-medium transition ${
                  tab === 'live'
                    ? 'bg-gradient-to-r from-cyan-500 to-emerald-500 text-slate-950 font-semibold shadow-md shadow-cyan-500/25'
                    : 'hover:bg-slate-200 dark:hover:bg-slate-800/80'
                }`}
              >
                Live HUD
              </button>
              <button
                onClick={() => setTab('calibration')}
                className={`px-3.5 py-1.5 rounded-lg text-sm font-medium transition ${
                  tab === 'calibration'
                    ? 'bg-gradient-to-r from-cyan-500 to-emerald-500 text-slate-950 font-semibold shadow-md shadow-cyan-500/25'
                    : 'hover:bg-slate-200 dark:hover:bg-slate-800/80'
                }`}
              >
                Calibration
              </button>
              <button
                onClick={() => setDark((d) => !d)}
                className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-cyan-500/25 text-sm hover:bg-slate-200 dark:hover:bg-slate-800/80"
              >
                {dark ? 'Light' : 'Dark'}
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-5 space-y-4">
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-700 dark:text-emerald-300 flex items-center justify-between">
            <span>
              Privacy: All video processing runs locally on your machine. Nothing is uploaded or
              stored unless you press Record.
            </span>
            <span className="font-mono opacity-80 hidden sm:inline">
              {running ? `BUFFER ${bufSec.toFixed(1)}s` : 'STANDBY'}
            </span>
          </div>

          {errorMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-400">
              {errorMsg}
            </div>
          )}

          {tab === 'calibration' ? (
            <CalibrationView currentCameraBpm={isPoor || isBuffering ? null : telemetry.bpm} />
          ) : (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                <div className="lg:col-span-7 rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4 space-y-3 shadow-lg shadow-cyan-950/10">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span
                        className={`h-2 w-2 rounded-full ${
                          running ? 'bg-emerald-400 animate-pulse' : 'bg-slate-500'
                        }`}
                      />
                      <span className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-cyan-300/80">
                        Biometric Face Mesh Feed
                      </span>
                    </div>
                    <div className="flex gap-2">
                      {!running ? (
                        <button
                          onClick={startCamera}
                          className="rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 hover:brightness-110 text-slate-950 px-4 py-1.5 text-sm font-semibold shadow-md shadow-cyan-500/20"
                        >
                          Start Camera
                        </button>
                      ) : (
                        <button
                          onClick={stopCamera}
                          className="rounded-lg bg-slate-700 hover:bg-slate-600 text-white px-4 py-1.5 text-sm font-medium"
                        >
                          Stop Camera
                        </button>
                      )}
                      <button
                        onClick={toggleRecord}
                        disabled={!running}
                        className={`rounded-lg px-3.5 py-1.5 text-sm font-medium disabled:opacity-40 ${
                          recording
                            ? 'bg-rose-600 text-white animate-pulse'
                            : 'border border-cyan-500/30 hover:bg-cyan-500/10'
                        }`}
                      >
                        {recording ? 'Stop Record' : 'Record'}
                      </button>
                    </div>
                  </div>

                  <div className="relative aspect-video bg-slate-950 rounded-xl overflow-hidden border border-cyan-500/20">
                    <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
                    <canvas
                      ref={overlayRef}
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    />
                  </div>
                  {savedPath && (
                    <p className="text-xs font-mono text-emerald-400">
                      Saved local recording: {savedPath}
                    </p>
                  )}
                </div>

                <div className="lg:col-span-5 flex flex-col gap-4">
                  <div className="rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-5 shadow-lg shadow-cyan-950/10 flex items-center justify-between gap-4">
                    <div className="flex-1 min-w-0">
                      <div className="text-xs font-semibold uppercase tracking-widest text-slate-500 dark:text-cyan-300/80 mb-2">
                        Cardiac Telemetry
                      </div>

                      {!running ? (
                        <div className="text-sm text-slate-400">
                          Click <strong>Start Camera</strong> to begin local pulse estimation.
                        </div>
                      ) : isBuffering ? (
                        <div>
                          <div className="text-lg font-semibold text-sky-400">
                            Calibrating Signal...
                          </div>
                          <p className="text-xs text-slate-400 mt-1">
                            Collecting frames ({bufSec.toFixed(1)}s / 4.0s). Hold still.
                          </p>
                        </div>
                      ) : isPoor ? (
                        <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 text-rose-400">
                          <div className="text-sm font-bold">Unreliable Signal (POOR)</div>
                          <p className="text-xs mt-0.5">
                            Hold still, face front light. Reading suppressed.
                          </p>
                          {telemetry.sqi.reasons.length > 0 && (
                            <p className="text-[11px] mt-1 opacity-80">
                              {telemetry.sqi.reasons.join(' • ')}
                            </p>
                          )}
                        </div>
                      ) : (
                        <div>
                          <div className="text-5xl font-bold tracking-tight tabular-nums bg-gradient-to-r from-cyan-400 to-emerald-400 bg-clip-text text-transparent">
                            {telemetry.bpm ?? '--'}
                            <span className="text-base font-normal text-slate-400 ml-1.5">BPM</span>
                          </div>
                          <div className="text-xs text-emerald-400 mt-1 font-mono">
                            SQI {telemetry.sqi.label} • LOCKED
                          </div>
                        </div>
                      )}
                    </div>

                    <RadialGauge
                      value={
                        isBuffering
                          ? Math.round((bufSec / 4.0) * 100)
                          : Math.round(telemetry.sqi.score)
                      }
                      label={
                        isBuffering
                          ? `${Math.min(100, Math.round((bufSec / 4.0) * 100))}%`
                          : `${Math.round(telemetry.sqi.score)}%`
                      }
                      sublabel={isBuffering ? 'BUFFER' : telemetry.sqi.label}
                      colorClass={
                        isBuffering
                          ? 'text-sky-400'
                          : isPoor
                            ? 'text-rose-400'
                            : 'text-emerald-400'
                      }
                      strokeColor={sqiStroke}
                    />
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div className="rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4">
                      <div className="text-[11px] uppercase tracking-wider text-slate-400">
                        RMSSD
                      </div>
                      <div className="text-2xl font-bold mt-1 tabular-nums text-cyan-400">
                        {isPoor || isBuffering || telemetry.rmssd_ms === null
                          ? '--'
                          : `${telemetry.rmssd_ms}`}
                        <span className="text-xs font-normal text-slate-400 ml-1">ms</span>
                      </div>
                    </div>
                    <div className="rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4">
                      <div className="text-[11px] uppercase tracking-wider text-slate-400">
                        SDNN
                      </div>
                      <div className="text-2xl font-bold mt-1 tabular-nums text-cyan-400">
                        {isPoor || isBuffering || telemetry.sdnn_ms === null
                          ? '--'
                          : `${telemetry.sdnn_ms}`}
                        <span className="text-xs font-normal text-slate-400 ml-1">ms</span>
                      </div>
                    </div>
                    <div className="rounded-2xl border border-cyan-500/20 bg-white/90 dark:bg-slate-900/75 backdrop-blur-md p-4">
                      <div className="text-[11px] uppercase tracking-wider text-slate-400">
                        Resp. Rate
                      </div>
                      <div className="text-2xl font-bold mt-1 tabular-nums text-emerald-400">
                        {isPoor || isBuffering || telemetry.respiration_rpm === null
                          ? '--'
                          : `${telemetry.respiration_rpm}`}
                        <span className="text-xs font-normal text-slate-400 ml-1">rpm</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <WaveformChart
                samples={telemetry.waveform}
                spectrum={telemetry.spectrum ?? []}
                isPoor={isPoor || isBuffering}
              />
            </>
          )}
        </main>

        <footer className="border-t border-cyan-500/15 py-2.5 text-center text-xs text-slate-500">
          Wellness estimate only, not a medical device.
        </footer>
      </div>
    </div>
  );
}

export default App;
